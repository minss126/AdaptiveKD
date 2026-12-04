import copy
import csv
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

KEYS = ("dataset", "partition", "seed", "probe_round", "checkpoint_completed_rounds",
        "client", "selected_for_training", "branch", "level", "n_k", "temperature")
STATS = KEYS + ("r", "b_direct", "b_bound", "bound_ratio", "mean_norm_sq",
                "sample_mean_norm_sq", "c_hat", "n_hat", "s_unclipped", "s_hat",
                "u_hat", "mean_to_sample_energy")
RESAMPLES = KEYS + ("m", "repeats", "empirical_error_mean", "empirical_error_sd",
                    "estimated_noise_mean", "estimated_noise_fpc_mean",
                    "full_pool_noise_fpc", "estimated_u_mean", "estimated_u_sd",
                    "signal_clipped_fraction")
UTILITY = ("dataset", "partition", "seed", "probe_round", "checkpoint_completed_rounds",
           "client", "n_k", "r", "logit_u", "classifier_weight_u",
           "logit_snr", "classifier_weight_snr", "logit_b_direct", "logit_b_bound",
           "classifier_weight_b_direct", "classifier_weight_b_bound", "lambda", "lr",
           "validation_n", "validation_ce_pre", "validation_acc_pre",
           "validation_ce_ce_only", "validation_ce_ce_plus_kd", "utility_ce",
           "validation_acc_ce_only", "validation_acc_ce_plus_kd", "utility_acc_pp")
UTILITY_SUMMARY = ("dataset", "partition", "seed", "probe_round", "n_clients", "feature",
                   "mean_utility_ce", "positive_utility_fraction", "spearman_utility",
                   "partial_spearman_given_r_log_n", "auc_positive_utility")

class _PartitionSubset(Subset):
    def __init__(self, dataset, indices):
        super().__init__(dataset, indices)
        self.targets = np.asarray(dataset.target, dtype=np.int64)[indices]
        self.num_classes = len(np.unique(self.targets))

def _without_augmentation(dataset, transform):
    if isinstance(dataset, _PartitionSubset):
        return Subset(_without_augmentation(dataset.dataset, transform), dataset.indices)
    clean = copy.copy(dataset)
    clean.transform = transform
    return clean

def split_utility_validation(train, transform, per_class, split_seed):
    labels = np.asarray(train.target, dtype=np.int64)
    rng = np.random.default_rng(split_seed)
    held = []
    for c in np.unique(labels):
        pool = np.flatnonzero(labels == c)
        if len(pool) <= per_class:
            raise ValueError(f"Cannot hold out {per_class} samples from class {c}.")
        held.extend(rng.choice(pool, size=per_class, replace=False))
    validation = np.sort(np.asarray(held, dtype=np.int64))
    private = np.setdiff1d(np.arange(len(train)), validation, assume_unique=True)
    return _PartitionSubset(train, private), Subset(_without_augmentation(train, transform), validation)

def _ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]

def _correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / scale) if scale > 1e-10 else None

def summarize_utility(rows):
    utility = np.array([r["utility_ce"] for r in rows])
    positive = utility > 0
    ranks = _ranks(utility)
    n = len(rows)
    out = []
    controls = np.column_stack((np.ones(n), _ranks([r["r"] for r in rows]),
                                _ranks(np.log([r["n_k"] for r in rows]))))
    residual_utility = ranks - controls @ np.linalg.lstsq(controls, ranks, rcond=None)[0]
    for name in ("r", "n_k", "logit_u", "classifier_weight_u", "logit_b_direct",
                 "logit_b_bound", "classifier_weight_b_direct", "classifier_weight_b_bound"):
        xr = _ranks([r[name] for r in rows])
        cases = xr[positive]
        k = len(cases)
        auc = ((cases.sum() - k * (k + 1) / 2) / (k * (n - k))) if 0 < k < n else None
        partial = None
        if name in ("logit_u", "classifier_weight_u") and n > np.linalg.matrix_rank(controls) + 1:
            residual_x = xr - controls @ np.linalg.lstsq(controls, xr, rcond=None)[0]
            partial = _correlation(residual_x, residual_utility)
        out.append({
            **{key: rows[0][key] for key in ("dataset", "partition", "seed", "probe_round")},
            "n_clients": n, "feature": name, "mean_utility_ce": float(utility.mean()),
            "positive_utility_fraction": k / n, "spearman_utility": _correlation(xr, ranks),
            "partial_spearman_given_r_log_n": partial, "auc_positive_utility": auc,
        })
    return out

def grad_moments(residual, features=None):
    if features is None:
        return residual.mean(dim=-2), residual.square().sum(dim=-1)
    count = residual.shape[-2]
    return (
        (residual.transpose(-1, -2) @ features) / count,
        residual.square().sum(dim=-1) * features.square().sum(dim=-1),
    )

def _gradient_energy(mean, norms, has_features):
    axes = (-2, -1) if has_features else -1
    return mean.square().sum(dim=axes), norms.mean(dim=-1)

def _noise_components(mean_sq, sample_energy, n, epsilon):

    cov = (sample_energy - mean_sq).clamp_min(0) * (n / (n - 1))
    noise = cov / n
    signal_raw = mean_sq - noise
    signal = signal_raw.clamp_min(0)
    return cov, noise, signal_raw, signal, signal / (signal + noise + epsilon)

SNR_ADAPTIVE_FIELDS = (
    "kd_grad_mean_norm_sq", "kd_grad_cov_trace", "kd_grad_noise", "kd_grad_signal",
    "kd_grad_u", "kd_grad_snr",
    *(f"kd_grad_{metric}_b{b}" for b in (1, 2, 3)
      for metric in ("mean_norm_sq", "cov_trace", "noise")),
)

class ClassifierKDSNR:

    def __init__(self, device):
        self.gradient_sums = [None] * 3
        self.norm_sums = torch.zeros(3, device=device, dtype=torch.float64)

    def update(self, branch, residual, feature):
        h = feature.flatten(1).float()

        batch_sum = (residual.T @ h).double()
        if self.gradient_sums[branch] is None:
            self.gradient_sums[branch] = batch_sum
        else:
            self.gradient_sums[branch] += batch_sum
        self.norm_sums[branch] += (
            residual.square().sum(dim=1) * h.square().sum(dim=1)
        ).sum(dtype=torch.float64)

    def finalize(self, count, epsilon):
        if count < 2:
            raise ValueError("KD SNR requires at least two observed reliability samples.")
        means_sq = torch.stack([(g / count).square().sum() for g in self.gradient_sums])
        energy = self.norm_sums / count
        cov, noise, _, _, _ = _noise_components(means_sq, energy, count, epsilon)
        mean_sq, noise_total = means_sq.sum(), noise.sum()
        signal = (mean_sq - noise_total).clamp_min(0)
        u = signal / (signal + noise_total + epsilon)
        keys = ("kd_grad_mean_norm_sq", "kd_grad_cov_trace", "kd_grad_noise",
                "kd_grad_signal", "kd_grad_u", "kd_grad_snr")
        stats = dict(zip(keys, torch.stack((
            mean_sq, cov.sum(), noise_total, signal, u, signal / (noise_total + epsilon)
        )).tolist()))
        for branch, values in enumerate(torch.stack((means_sq, cov, noise), dim=1).tolist(), 1):
            for metric, value in zip(("mean_norm_sq", "cov_trace", "noise"), values):
                stats[f"kd_grad_{metric}_b{branch}"] = value
        if not all(math.isfinite(value) for value in stats.values()):
            raise FloatingPointError("Non-finite pre-local KD signal statistics.")
        return stats

def full_statistics(bias, kd, true_prob, features=None, epsilon=1e-12):
    n = kd.shape[0]
    if n < 2:
        raise ValueError("At least two local samples are needed for sample covariance.")
    r = true_prob.mean()
    b_mean, _ = grad_moments(bias, features)
    direct = torch.linalg.vector_norm(b_mean)
    wrong_mass = 1 - true_prob
    bound = math.sqrt(2) * (
        wrong_mass.mean() if features is None
        else (torch.linalg.vector_norm(features, dim=1) * wrong_mass).mean()
    )
    kd_mean, norms = grad_moments(kd, features)
    mean_sq, energy = _gradient_energy(kd_mean, norms, features is not None)
    cov, noise, raw, signal, utility = _noise_components(mean_sq, energy, n, epsilon)
    keys = ("r", "b_direct", "b_bound", "mean_norm_sq", "sample_mean_norm_sq",
            "c_hat", "n_hat", "s_unclipped", "s_hat", "u_hat")
    values = (r, direct, bound, mean_sq, energy, cov, noise, raw, signal, utility)
    row = dict(zip(keys, torch.stack(values).cpu().tolist()))
    row["bound_ratio"] = row["b_direct"] / row["b_bound"] if row["b_bound"] > epsilon else None
    row["mean_to_sample_energy"] = (
        row["mean_norm_sq"] / row["sample_mean_norm_sq"]
        if row["sample_mean_norm_sq"] > epsilon else None
    )
    return row, kd_mean

def resampling_statistics(kd, features, full_mean, full_cov, draws, epsilon=1e-12):
    n = kd.shape[0]

    idx = torch.as_tensor(draws, device=kd.device, dtype=torch.long)
    m = idx.shape[1]
    means, norms = grad_moments(kd[idx], features[idx] if features is not None else None)
    mean_sq, energy = _gradient_energy(means, norms, features is not None)
    _, noise, raw, _, utility = _noise_components(mean_sq, energy, m, epsilon)
    error = (means - full_mean).flatten(1).square().sum(dim=1)
    correction = 1 - m / n
    return {
        "m": m, "repeats": len(draws),
        "empirical_error_mean": float(error.mean()),
        "empirical_error_sd": float(error.std(unbiased=False)),
        "estimated_noise_mean": float(noise.mean()),
        "estimated_noise_fpc_mean": float(noise.mean()) * correction,
        "full_pool_noise_fpc": full_cov * correction / m,
        "estimated_u_mean": float(utility.mean()),
        "estimated_u_sd": float(utility.std(unbiased=False)),
        "signal_clipped_fraction": float((raw < 0).float().mean()),
    }

def validate_kd_snr_args(args):
    if (args.train_file != "train" or args.alg != "fedbyot"
            or args.model != "resnet18_byot" or args.dataset not in {"cifar100", "tinyimagenet"}):
        raise ValueError("KD SNR pilot requires standard ResNet18-BYOT on CIFAR-100 or TinyImageNet.")
    teacher_temp = args.byot_branch_kd_teacher_temperature
    student_temp = args.byot_branch_kd_student_temperature
    effective_student_temp = student_temp if student_temp > 0 else args.temperature
    variability_temp = args.byot_supervision_variability_temperature
    temperatures = (
        args.byot_proxy_temperature,
        teacher_temp if teacher_temp > 0 else args.temperature,
        effective_student_temp,
        variability_temp if variability_temp > 0 else effective_student_temp,
    )
    if (temperatures != (1.0,) * 4 or args.byot_teacher_source != "local"
            or args.byot_proxy_teacher_source not in {"same", "local"}
            or args.byot_branch_kd_target_mode != "full_teacher"
            or args.byot_branch_kd_loss_scale_mode != "native_t2"
            or args.byot_branch_kd_filter != "none"):
        raise ValueError("KD SNR requires unfiltered full local teacher/student probabilities at T=1.")
    if (args.byot_branch_objective != "kd_only" or args.byot_beta != 0
            or args.byot_active_branches != "1,2,3" or args.byot_branch_loss_reduction != "sum"
            or args.byot_branch_loss_scale != 1 or args.byot_branch_gradient_mode != "attached"):
        raise ValueError("KD SNR requires three attached branches, summed KD-only loss and no feature loss.")
    if (args.byot_round_lambda_schedule != "linear" or args.byot_round_lambda_min != 0
            or not 1 <= args.byot_round_lambda_warmup <= args.round
            or not math.isfinite(args.byot_alpha) or args.byot_alpha <= 0):
        raise ValueError("KD SNR requires positive lambda_max and an explicit linear warm-up from zero.")
    other_modes = ("byot_class_proxy", "byot_branch_gate", "byot_lambda_gate_mode")
    other_switches = ("byot_branch_alphas", "adaptive_byot_alpha", "beta_aware_byot_alpha",
                      "use_fedlc", "use_fedgkd", "use_fedprox", "use_moon",
                      "use_scaffold", "use_fedrcl", "use_sd", "use_adaptive", "use_norm_agg",
                      "analyze_kd_signal")
    if (any(getattr(args, k, "none") != "none" for k in other_modes)
            or any(getattr(args, k, False) for k in other_switches)):
        raise ValueError("KD SNR pilot cannot be combined with additional weighting, FL mechanisms, or Fixed KD probes.")

def validate_probe_args(args):
    if args.model != "resnet18_byot" or args.dataset not in {"cifar100", "tinyimagenet"} or args.alg != "fedbyot":
        raise ValueError("KD signal probe requires CIFAR-100 or TinyImageNet ResNet18-BYOT Fixed KD.")
    if args.byot_branch_objective != "kd_only" or args.byot_beta != 0:
        raise ValueError("KD signal probe requires KD-only branch supervision and no feature loss.")
    if args.byot_active_branches != "1,2,3" or args.byot_branch_loss_reduction != "sum":
        raise ValueError("KD signal probe requires the canonical B1/B2/B3 sum.")
    if args.byot_teacher_source != "local" or args.byot_branch_kd_target_mode != "full_teacher":
        raise ValueError("KD signal probe requires the native local final head as full KD target.")
    temperatures = (args.temperature,
                    args.byot_branch_kd_teacher_temperature or args.temperature,
                    args.byot_branch_kd_student_temperature or args.temperature)
    if temperatures != (1.0, 1.0, 1.0):
        raise ValueError("KD signal probe requires T=1 so the stated probability formulas "
                         "equal the implemented KD logit gradients without rescaling.")
    if args.byot_branch_kd_loss_scale_mode != "native_t2" or args.byot_branch_kd_filter != "none":
        raise ValueError("KD signal probe requires native KD with no sample filter.")
    prohibited = (
        "use_fedlc", "byot_branch_alphas", "beta_aware_byot_alpha", "adaptive_byot_alpha",
        "byot_reliability_dispersion_mode", "byot_supervision_variability_mode",
        "byot_kd_snr_mode",
    )
    modes = (
        "byot_round_lambda_schedule", "byot_alpha_proxy", "byot_sample_proxy", "byot_client_proxy",
        "byot_client_skew_proxy", "byot_branch_need_proxy", "byot_lambda_gate_mode",
        "byot_class_proxy",
    )
    if any(getattr(args, k, False) not in (False, None, "", "none") for k in prohibited) or any(
        getattr(args, k, "none") != "none" for k in modes
    ):
        raise ValueError("KD signal probe is a diagnostic of Fixed KD, not an adaptive run.")

def _write_csv(path, fields, rows):
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temp.open("w", newline="", encoding="utf-8") as handle:
            w = csv.DictWriter(handle, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

class KDSignalProbe:
    def __init__(self, args, log_file_name, train, evaluation_transform, data_map, device,
                 completed_rounds=0, utility_validation=None):
        validate_probe_args(args)
        self.args, self.device = args, device
        self.rounds = {int(r) for r in args.kd_signal_probe_rounds.split(",")}
        if not self.rounds or min(self.rounds) <= completed_rounds or max(self.rounds) > args.round:
            raise ValueError("KD signal probe rounds are one-based and must be in the executed run.")
        self.sizes = sorted({int(v) for v in args.kd_signal_probe_sample_sizes.split(",")})
        if min(self.sizes) < 2 or args.kd_signal_probe_repeats < 1 or args.kd_signal_probe_batch_size < 1:
            raise ValueError("Invalid KD signal probe batch size or resampling settings.")
        if args.kd_signal_probe_clients < 1:
            raise ValueError("KD signal probe client count must be positive.")
        eligible = sorted(int(i) for i, indices in data_map.items() if len(indices) >= 2)
        if len(eligible) < args.kd_signal_probe_clients:
            raise ValueError("Not enough clients with at least two samples for the KD signal probe.")
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, 4038]))
        self.clients = sorted(rng.choice(eligible, size=args.kd_signal_probe_clients, replace=False))
        self.data_map = data_map
        self.dataset = _without_augmentation(train, evaluation_transform)
        self.utility_validation = None
        if utility_validation is not None:
            if args.optimizer != "sgd":
                raise ValueError("The paired KD utility diagnostic requires the canonical SGD optimizer.")
            self.utility_validation = DataLoader(
                utility_validation, batch_size=args.test_batch_size, shuffle=False, num_workers=0,
                generator=torch.Generator().manual_seed(1707), pin_memory=device.type == "cuda",
            )
        self.out = Path(args.logdir) / (log_file_name + "_kd_signal")
        self.out.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def _collect(self, model, client):
        rng = torch.Generator().manual_seed(int(self.args.seed) + 7100 + int(client))
        loader = DataLoader(
            Subset(self.dataset, self.data_map[client]),
            batch_size=self.args.kd_signal_probe_batch_size,
            shuffle=False, drop_last=False, num_workers=0, generator=rng,
            pin_memory=self.device.type == "cuda",
        )
        true_prob, bias = [], []
        kd = [[], [], []]
        features = [[], [], []]
        for x, labels in loader:
            x = x.to(self.device, non_blocking=True)
            labels = labels.to(self.device, dtype=torch.long, non_blocking=True)
            outputs = model(x)
            if not isinstance(outputs, tuple) or len(outputs) != 8:
                raise RuntimeError("KD signal probe expected the standard ResNet18-BYOT outputs.")
            teacher = outputs[0].float().softmax(dim=1)
            true_prob.append(teacher.gather(1, labels[:, None]).squeeze(1))
            residual = teacher.clone()
            residual.scatter_add_(1, labels[:, None], -torch.ones_like(labels[:, None], dtype=teacher.dtype))
            bias.append(residual)
            for branch in range(3):
                kd[branch].append(outputs[1 + branch].float().softmax(dim=1) - teacher)
                features[branch].append(outputs[5 + branch].flatten(1).float())
        return torch.cat(true_prob), torch.cat(bias), [torch.cat(v) for v in kd], [torch.cat(v) for v in features]

    @torch.inference_mode()
    def _validation_metrics(self, net):
        net.eval()
        ce, correct, n = 0.0, 0, 0
        for x, y in self.utility_validation:
            x, y = x.to(self.device), y.to(self.device, dtype=torch.long)
            _, output = net.forward_teacher(x)
            ce += float(F.cross_entropy(output, y, reduction="sum"))
            correct += int((output.argmax(1) == y).sum())
            n += y.numel()
        return ce / n, 100 * correct / n, n

    def _paired_utility(self, model, client, round_number, lr):

        seed = np.random.SeedSequence([self.args.seed, int(client), round_number, 4937])
        indices = np.random.default_rng(seed).permutation(self.data_map[client])
        loader = DataLoader(
            Subset(self.dataset, indices), batch_size=self.args.batch_size,
            shuffle=False, drop_last=False, num_workers=0,
            generator=torch.Generator().manual_seed(1917), pin_memory=self.device.type == "cuda",
        )
        net = copy.deepcopy(model)
        net.requires_grad_(True)
        results = []
        for use_kd in (False, True):
            net.load_state_dict(model.state_dict())
            net.train()
            optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=self.args.momentum,
                                        weight_decay=self.args.reg)
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                if use_kd:
                    logits, *heads = net(x)
                    teacher = logits.detach().softmax(1)
                    kd = sum(F.kl_div(head.log_softmax(1), teacher, reduction="batchmean")
                             for head in heads[:3])
                    loss = F.cross_entropy(logits, y) + self.args.byot_alpha * kd
                else:
                    _, logits = net.forward_teacher(x)
                    loss = F.cross_entropy(logits, y)
                loss.backward()
                optimizer.step()
            results.append(self._validation_metrics(net))
        return results

    @torch.inference_mode()
    def _client_statistics(self, model, client, selected, round_number):
        rows, resamples = [], []
        prob, bias, kd, features = self._collect(model, client)
        n = len(prob)
        rng = np.random.default_rng(np.random.SeedSequence([self.args.seed, int(client), 9567]))
        draws = [np.stack([rng.choice(n, size=m, replace=False)
                           for _ in range(self.args.kd_signal_probe_repeats)])
                 for m in self.sizes if m < n]
        for index in range(3):
            for level, h in (("logit", None), ("classifier_weight", features[index])):
                fields = {
                    "dataset": self.args.dataset,
                    "partition": "iid" if self.args.partition == "iid" else f"beta_{self.args.beta:g}",
                    "seed": self.args.seed, "probe_round": round_number,
                    "checkpoint_completed_rounds": round_number - 1,
                    "client": int(client), "selected_for_training": int(client) in selected,
                    "branch": f"B{index + 1}", "level": level, "n_k": n, "temperature": 1.0,
                }
                record, full_mean = full_statistics(bias, kd[index], prob, h)
                rows.append({**fields, **record})
                for draw in draws:
                    repeat = resampling_statistics(kd[index], h, full_mean, record["c_hat"], draw)
                    resamples.append({**fields, **repeat})
        return rows, resamples

    @staticmethod
    def _combined_signals(rows):
        first = rows[0]
        values = {key: first[key] for key in ("dataset", "partition", "seed", "probe_round",
                                              "checkpoint_completed_rounds", "client", "n_k", "r")}
        for level in ("logit", "classifier_weight"):
            branch_rows = [row for row in rows if row["level"] == level]

            noise = sum(row["n_hat"] for row in branch_rows)
            signal = max(sum(row["mean_norm_sq"] for row in branch_rows) - noise, 0.0)
            values[f"{level}_snr"] = signal / (noise + 1e-12)
            values[f"{level}_u"] = signal / (signal + noise + 1e-12)
            for key in ("b_direct", "b_bound"):
                values[f"{level}_{key}"] = math.sqrt(sum(row[key] ** 2 for row in branch_rows))
        return values

    def measure(self, model, round_number, selected_clients, lr=None):
        if model.training:
            raise ValueError("The round-start model must be in eval mode for the KD signal probe.")
        rows, resamples, utility = [], [], []
        selected = {int(i) for i in selected_clients}
        if self.utility_validation is not None:
            before_ce, before_acc, val_n = self._validation_metrics(model)
        for client in self.clients:
            client_rows, client_resamples = self._client_statistics(model, client, selected, round_number)
            rows.extend(client_rows)
            resamples.extend(client_resamples)
            if self.utility_validation is not None:
                (ce_a, acc_a, _), (ce_b, acc_b, _) = self._paired_utility(model, client, round_number, lr)
                utility.append({
                    **self._combined_signals(client_rows), "lambda": self.args.byot_alpha, "lr": lr,
                    "validation_n": val_n, "validation_ce_pre": before_ce, "validation_acc_pre": before_acc,
                    "validation_ce_ce_only": ce_a, "validation_ce_ce_plus_kd": ce_b, "utility_ce": ce_a - ce_b,
                    "validation_acc_ce_only": acc_a, "validation_acc_ce_plus_kd": acc_b,
                    "utility_acc_pp": acc_b - acc_a,
                })
        name = f"round_{round_number:04d}"
        _write_csv(self.out / f"{name}.csv", STATS, rows)
        _write_csv(self.out / f"{name}_resampling.csv", RESAMPLES, resamples)
        if utility:
            _write_csv(self.out / f"{name}_utility.csv", UTILITY, utility)
            _write_csv(self.out / f"{name}_utility_summary.csv", UTILITY_SUMMARY, summarize_utility(utility))
