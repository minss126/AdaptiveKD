import torch
import argparse
import copy
import time
import pickle
import random
import os
import json
import hashlib
import math
import csv
import numpy as np
from contextlib import contextmanager

import sys
sys.path.append('./models')

from utils import init_logger, init_seed, shuffle_clients, compute_accuracy, avg_last_n, init_net
from data_utils import get_global_dataset, partition_data, get_client_datasets, get_global_dataloader, get_client_dataloaders
import importlib
import torch.optim as optim
import torch.nn.functional as F
from algs.sam import SAM
from utils import update_ema_model

from models.resnet_byot import multi_resnet18_kd
from models.resnet_cifar import ResNet18_cifar10

import fl_utils
from algs import fedacl

LAYERWISE_UPDATE_GROUPS = (
    "stem",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
    "branch_private",
    "teacher_head",
    "other",
)

POSTLOCAL_REF_GROUPS = ("low", "mid", "high")
POSTLOCAL_REF_HEADS = ("teacher", "b1", "b2", "b3")
POSTLOCAL_REF_METRICS = (
    "sample_count",
    "divergence_sample_count",
    "client_count_mean",
    "entropy_norm",
    "true_label_prob",
    "confidence",
    "acc",
    "js_to_mean",
    "prob_l2_var",
)
POSTLOCAL_REF_KEYS = [
    f"postlocal_ref_{group}_{head}_{metric}"
    for group in POSTLOCAL_REF_GROUPS
    for head in POSTLOCAL_REF_HEADS
    for metric in POSTLOCAL_REF_METRICS
]

ADAPTIVE_SIGNAL_CSV_FIELDS = (
    "round", "client_id", "signal_family", "variant", "sample_count",
    "teacher_reliability", "reliability_variance",
    "reliability_normalized_dispersion", "reliability_consistency",
    "ce_variability_b1", "ce_variability_b2", "ce_variability_b3",
    "kd_variability_b1", "kd_variability_b2", "kd_variability_b3",
    "ce_variability_mean", "kd_variability_mean",
    "relative_supervision_stability", "proxy_temperature",
    "variability_temperature", "base_lambda", "signal_scale", "final_lambda",
)

def _write_adaptive_signal_csv(path, round_records, include_snr=False):
    path = str(path or "").strip()
    if not path:
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fields = ADAPTIVE_SIGNAL_CSV_FIELDS
    if include_snr:
        from kd_signal_probe import SNR_ADAPTIVE_FIELDS

        fields += SNR_ADAPTIVE_FIELDS
    temporary_path = f"{path}.tmp.{os.getpid()}"
    with open(temporary_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for fallback_round, client_records in enumerate(round_records, start=1):
            for client_id, stats in sorted(
                (client_records or {}).items(), key=lambda item: int(item[0])
            ):
                row = {field: stats.get(field, "") for field in fields}
                row["round"] = int(stats.get("round", fallback_round))
                row["client_id"] = int(client_id)
                writer.writerow(row)
    os.replace(temporary_path, path)

@contextmanager
def _preserve_analysis_rng():

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

def _args_snapshot(args):
    return {
        key: value
        for key, value in vars(args).items()
        if not key.startswith("_")
    }

def _capture_training_rng_state(device):

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        state["torch_cuda_active_device"] = torch.cuda.get_rng_state(device)
    return state

def _restore_training_rng_state(state, device):

    if not isinstance(state, dict):
        raise ValueError("Resume checkpoint does not contain a valid RNG state.")
    required = {"python", "numpy", "torch_cpu"}
    missing = sorted(required.difference(state))
    if missing:
        raise ValueError(f"Resume checkpoint RNG state is missing: {missing}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        cuda_state = state.get("torch_cuda_active_device")
        if cuda_state is None:
            raise ValueError(
                "Resume checkpoint is missing the active-device CUDA RNG state."
            )
        torch.cuda.set_rng_state(cuda_state, device=device)

def _clone_state_dict_to_cpu(state_dict):
    return {
        name: value.detach().cpu().clone()
        for name, value in state_dict.items()
    }

def _append_fedgkd_history(history, state_dict, max_length):
    history.append(_clone_state_dict_to_cpu(state_dict))
    del history[:-int(max_length)]

def _build_fedgkd_teacher(global_model, history, device):
    if not history:
        return None

    averaged_state = {}
    newest = history[-1]
    count = float(len(history))
    for name, newest_value in newest.items():
        if newest_value.is_floating_point() or newest_value.is_complex():
            averaged = torch.zeros_like(newest_value)
            for state in history:
                averaged.add_(state[name], alpha=1.0 / count)
            averaged_state[name] = averaged
        else:
            averaged_state[name] = newest_value.clone()

    teacher = copy.deepcopy(global_model).to("cpu")
    teacher.load_state_dict(averaged_state, strict=True)
    teacher.to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    return teacher

def _should_probe_postlocal_reference(args, completed_round):
    if not getattr(args, "log_postlocal_branch_distribution_stats", False):
        return False
    raw_rounds = str(getattr(args, "postlocal_ref_probe_rounds", "") or "").strip()
    if raw_rounds:
        requested = {
            int(token.strip()) for token in raw_rounds.split(",") if token.strip()
        }
        return int(completed_round) in requested
    interval = int(getattr(args, "postlocal_ref_probe_interval", 0))
    return interval > 0 and int(completed_round) % interval == 0

def _compute_postlocal_reference_distribution_stats(
    nets_this_round,
    dataloaders_this_round,
    reference_dataloader,
    device,
    args,
    train_module,
    capture_full_logits=False,
):

    max_per_class = int(getattr(args, "postlocal_ref_samples_per_class", 8))
    client_ids = list(nets_this_round)
    num_classes = int(getattr(args, "num_classes", 0))
    if (
        reference_dataloader is None
        or max_per_class <= 0
        or len(client_ids) < 2
        or num_classes <= 1
    ):
        return {}, None

    low_ratio = float(getattr(args, "train_branch_freq_low_ratio", 0.5))
    high_ratio = float(getattr(args, "train_branch_freq_high_ratio", 1.5))
    temperature = float(getattr(args, "temperature", 1.0))
    client_groups = {}
    for client_id in client_ids:
        class_counts, _, expected = train_module.get_local_class_counts(
            dataloaders_this_round.get(client_id), args, device
        )
        if class_counts is None or expected is None or expected <= 0.0:
            continue
        ratios = (class_counts / max(float(expected), 1e-12)).detach().cpu().numpy()
        groups = np.full(num_classes, 1, dtype=np.int8)
        groups[ratios < low_ratio] = 0
        groups[ratios > high_ratio] = 2
        client_groups[client_id] = groups
    client_ids = [client_id for client_id in client_ids if client_id in client_groups]
    if len(client_ids) < 2:
        return {}, None

    accum = {
        group: {
            head: {metric: 0.0 for metric in POSTLOCAL_REF_METRICS}
            for head in POSTLOCAL_REF_HEADS
        }
        for group in POSTLOCAL_REF_GROUPS
    }
    per_class_seen = np.zeros(num_classes, dtype=np.int64)
    raw_logits = None
    raw_labels = []
    raw_reference_positions = []
    if capture_full_logits:
        raw_logits = {
            client_id: {head: [] for head in POSTLOCAL_REF_HEADS}
            for client_id in client_ids
        }
    reference_position = 0
    was_training = {
        client_id: nets_this_round[client_id].training for client_id in client_ids
    }
    for client_id in client_ids:
        nets_this_round[client_id].eval()

    try:
        with _preserve_analysis_rng(), torch.no_grad():
            for x, target in reference_dataloader:
                batch_positions = torch.arange(
                    reference_position,
                    reference_position + x.size(0),
                    dtype=torch.long,
                )
                reference_position += x.size(0)
                selected = []
                for sample_idx, label in enumerate(target.detach().cpu().long().tolist()):
                    if 0 <= label < num_classes and per_class_seen[label] < max_per_class:
                        selected.append(sample_idx)
                        per_class_seen[label] += 1
                if not selected:
                    if np.all(per_class_seen >= max_per_class):
                        break
                    continue

                index = torch.tensor(selected, dtype=torch.long)
                x_selected = x.index_select(0, index).to(device, non_blocking=True)
                target_selected = target.index_select(0, index).to(
                    device, non_blocking=True
                ).long()
                probs_by_head = {head: [] for head in POSTLOCAL_REF_HEADS}
                for client_id in client_ids:
                    outputs = nets_this_round[client_id](x_selected)
                    if not (isinstance(outputs, tuple) and len(outputs) == 8):
                        raise ValueError(
                            "Post-local branch analysis requires the ResNet18-BYOT "
                            "8-tuple output."
                        )
                    final_logits, b1_logits, b2_logits, b3_logits = outputs[:4]
                    for head, logits in zip(
                        POSTLOCAL_REF_HEADS,
                        (final_logits, b1_logits, b2_logits, b3_logits),
                    ):
                        probs_by_head[head].append(F.softmax(logits / temperature, dim=1))
                        if capture_full_logits:
                            raw_logits[client_id][head].append(
                                logits.detach().cpu().to(torch.float16)
                            )

                if capture_full_logits:
                    raw_labels.append(target_selected.detach().cpu())
                    raw_reference_positions.append(batch_positions.index_select(0, index))

                for head in POSTLOCAL_REF_HEADS:
                    probs_by_head[head] = torch.stack(probs_by_head[head], dim=0)
                for sample_idx, label in enumerate(target_selected.tolist()):
                    for group_idx, group in enumerate(POSTLOCAL_REF_GROUPS):
                        model_indices = [
                            idx
                            for idx, client_id in enumerate(client_ids)
                            if client_groups[client_id][label] == group_idx
                        ]
                        if not model_indices:
                            continue
                        model_index = torch.tensor(
                            model_indices, device=device, dtype=torch.long
                        )
                        for head in POSTLOCAL_REF_HEADS:
                            probs = probs_by_head[head].index_select(0, model_index)[
                                :, sample_idx, :
                            ]
                            mean_prob = probs.mean(dim=0, keepdim=True)
                            entropy = -(
                                probs * torch.log(probs.clamp_min(1e-8))
                            ).sum(dim=1) / math.log(num_classes)
                            true_prob = probs[:, label]
                            confidence, prediction = probs.max(dim=1)
                            metric = accum[group][head]
                            metric["entropy_norm"] += float(entropy.sum().item())
                            metric["true_label_prob"] += float(true_prob.sum().item())
                            metric["confidence"] += float(confidence.sum().item())
                            metric["acc"] += float(
                                (prediction == label).float().sum().item()
                            )
                            metric["client_count_mean"] += float(len(model_indices))
                            metric["sample_count"] += 1.0
                            if len(model_indices) >= 2:
                                js = (
                                    probs
                                    * (
                                        torch.log(probs.clamp_min(1e-8))
                                        - torch.log(mean_prob.clamp_min(1e-8))
                                    )
                                ).sum(dim=1)
                                metric["js_to_mean"] += float(
                                    (js / math.log(num_classes)).mean().item()
                                )
                                metric["prob_l2_var"] += float(
                                    ((probs - mean_prob) ** 2)
                                    .sum(dim=1)
                                    .mean()
                                    .item()
                                )
                                metric["divergence_sample_count"] += 1.0
                if np.all(per_class_seen >= max_per_class):
                    break
    finally:
        for client_id in client_ids:
            nets_this_round[client_id].train(was_training[client_id])

    result = {}
    for group in POSTLOCAL_REF_GROUPS:
        for head in POSTLOCAL_REF_HEADS:
            metric = accum[group][head]
            sample_count = metric["sample_count"]
            client_count = metric["client_count_mean"]
            divergence_count = metric["divergence_sample_count"]
            prefix = f"postlocal_ref_{group}_{head}"
            result[f"{prefix}_sample_count"] = int(sample_count)
            result[f"{prefix}_divergence_sample_count"] = int(divergence_count)
            result[f"{prefix}_client_count_mean"] = (
                client_count / sample_count if sample_count else None
            )
            for name in ("entropy_norm", "true_label_prob", "confidence", "acc"):
                result[f"{prefix}_{name}"] = (
                    metric[name] / client_count if client_count else None
                )
            for name in ("js_to_mean", "prob_l2_var"):
                result[f"{prefix}_{name}"] = (
                    metric[name] / divergence_count if divergence_count else None
                )

    raw_snapshot = None
    if capture_full_logits and raw_labels:
        head_logits = []
        for client_id in client_ids:
            head_logits.append(
                torch.stack(
                    [
                        torch.cat(raw_logits[client_id][head], dim=0)
                        for head in POSTLOCAL_REF_HEADS
                    ],
                    dim=0,
                )
            )
        raw_snapshot = {
            "format": "postlocal_full_logits_v2_completed_round",
            "head_order": list(POSTLOCAL_REF_HEADS),
            "client_ids": torch.tensor(client_ids, dtype=torch.long),
            "reference_positions": torch.cat(raw_reference_positions, dim=0),
            "reference_labels": torch.cat(raw_labels, dim=0),
            "local_frequency_groups": torch.tensor(
                np.stack([client_groups[client_id] for client_id in client_ids]),
                dtype=torch.int8,
            ),
            "group_order": list(POSTLOCAL_REF_GROUPS),
            "logits": torch.stack(head_logits, dim=0),
        }
    return result, raw_snapshot

def _save_postlocal_full_logits(raw_snapshot, args, completed_round):
    if raw_snapshot is None:
        return None
    output_dir = os.path.join(args.logdir, f"{args.log_file_name}_full_logits")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"round_{int(completed_round):04d}.pt")
    temp_path = f"{output_path}.tmp.{os.getpid()}"
    try:
        torch.save(raw_snapshot, temp_path)
        os.replace(temp_path, output_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return output_path

def _initialize_paired_resnet_shared_path(model, seed):
    shared_prefixes = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc")
    for module_name, module in model.named_modules():
        if not any(
            module_name == prefix or module_name.startswith(prefix + ".")
            for prefix in shared_prefixes
        ):
            continue
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            digest = hashlib.sha256(
                f"dxfl-paired-resnet|{int(seed)}|{module_name}".encode("utf-8")
            ).digest()
            module_seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
            generator = torch.Generator(device=module.weight.device)
            generator.manual_seed(module_seed)
            torch.nn.init.kaiming_normal_(
                module.weight, mode="fan_in", nonlinearity="relu", generator=generator
            )
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, (torch.nn.BatchNorm2d, torch.nn.GroupNorm)):
            if module.weight is not None:
                torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

def _extract_dataset_targets(dataset):
    if hasattr(dataset, 'indices') and hasattr(dataset, 'dataset'):
        parent_targets = _extract_dataset_targets(dataset.dataset)
        if parent_targets is not None:
            return parent_targets[np.asarray(dataset.indices, dtype=np.int64)]

    for attr in ('targets', 'target', 'labels'):
        if hasattr(dataset, attr):
            values = getattr(dataset, attr)
            if isinstance(values, torch.Tensor):
                return values.detach().cpu().numpy()
            return np.asarray(values)
    return None

def _limit_client_data_map(client_data_map, samples_per_client, seed):
    samples_per_client = int(samples_per_client)
    if samples_per_client <= 0:
        return client_data_map, {}

    limited, provenance = {}, {}
    for client_id in sorted(client_data_map):
        base_indices = np.asarray(client_data_map[client_id], dtype=np.int64)
        if samples_per_client > len(base_indices):
            raise ValueError(
                f"--client_samples_per_client={samples_per_client} exceeds "
                f"client {client_id}'s base pool size {len(base_indices)}."
            )
        subset_seed = int(seed) * 1_000_003 + int(client_id) * 97_409 + 17
        rng = np.random.default_rng(subset_seed)
        order = rng.permutation(len(base_indices))
        selected = np.ascontiguousarray(
            base_indices[order[:samples_per_client]], dtype=np.int64
        )
        limited[int(client_id)] = selected
        provenance[int(client_id)] = {
            "base_samples": int(len(base_indices)),
            "selected_samples": int(len(selected)),
            "subset_seed": int(subset_seed),
            "indices_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        }
    return limited, provenance

def _layerwise_update_group(key):
    if key.startswith(("conv1.", "bn1.")):
        return "stem"
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        if key.startswith(f"{layer_name}."):
            return layer_name
    if key.startswith("fc."):
        return "teacher_head"
    if any(token in key for token in ("bottleneck", "middle_fc", "downsample")):
        return "branch_private"
    return "other"

def _compute_update_drift_for_keys(old_w, nets_this_round, fed_avg_freqs, keys, eps=1e-12):
    client_ids = list(nets_this_round.keys())
    if not client_ids or not keys:
        return None

    mean_update = {}
    for key in keys:
        mean = torch.zeros_like(old_w[key], device='cpu')
        old_value = old_w[key].detach().cpu()
        for idx, client_id in enumerate(client_ids):
            local_value = nets_this_round[client_id].state_dict()[key].detach().cpu()
            mean += float(fed_avg_freqs[idx]) * (local_value - old_value)
        mean_update[key] = mean

    mean_norm_sq = sum(
        float(torch.sum(update * update).item()) for update in mean_update.values()
    )
    mean_norm = mean_norm_sq ** 0.5
    update_norm = 0.0
    update_norm_sq = 0.0
    divergence = 0.0
    cosine_sum = 0.0

    for idx, client_id in enumerate(client_ids):
        weight = float(fed_avg_freqs[idx])
        state = nets_this_round[client_id].state_dict()
        client_norm_sq = 0.0
        client_dot_mean = 0.0
        client_divergence = 0.0
        for key in keys:
            update = state[key].detach().cpu() - old_w[key].detach().cpu()
            centered = update - mean_update[key]
            client_norm_sq += float(torch.sum(update * update).item())
            client_dot_mean += float(torch.sum(update * mean_update[key]).item())
            client_divergence += float(torch.sum(centered * centered).item())

        client_norm = client_norm_sq ** 0.5
        update_norm += weight * client_norm
        update_norm_sq += weight * client_norm_sq
        divergence += weight * client_divergence
        if client_norm > 0.0 and mean_norm > 0.0:
            cosine_sum += weight * (client_dot_mean / (client_norm * mean_norm + eps))

    return {
        "norm": update_norm,
        "norm_sq": update_norm_sq,
        "mean_norm": mean_norm,
        "divergence": divergence,
        "relative_drift": divergence / (mean_norm_sq + eps),
        "cosine": cosine_sum,
    }

def compute_client_update_drift(old_w, nets_this_round, fed_avg_freqs, layerwise=False, eps=1e-12):
    float_keys = [key for key, value in old_w.items() if torch.is_floating_point(value)]
    if not float_keys:
        return {}

    with torch.no_grad():
        total_stats = _compute_update_drift_for_keys(
            old_w, nets_this_round, fed_avg_freqs, float_keys, eps
        )
        if total_stats is None:
            return {}
        metrics = {
            "client_update_norm": total_stats["norm"],
            "client_update_norm_sq": total_stats["norm_sq"],
            "client_mean_update_norm": total_stats["mean_norm"],
            "client_update_divergence": total_stats["divergence"],
            "client_relative_drift": total_stats["relative_drift"],
            "client_update_cosine": total_stats["cosine"],
        }
        if not layerwise:
            return metrics

        for group in LAYERWISE_UPDATE_GROUPS:
            group_keys = [key for key in float_keys if _layerwise_update_group(key) == group]
            stats = _compute_update_drift_for_keys(
                old_w, nets_this_round, fed_avg_freqs, group_keys, eps
            )
            for stat_name in ("norm", "norm_sq", "mean_norm", "divergence", "relative_drift", "cosine"):
                metrics[f"layer_update_{group}_{stat_name}"] = (
                    None if stats is None else stats[stat_name]
                )
        return metrics

def summarize_update_step_records(round_index, records):
    if not records:
        return None

    step_indices = sorted({int(record["local_step"]) for record in records})
    step_summaries = []
    for local_step in step_indices:
        current = [
            record for record in records
            if int(record["local_step"]) == local_step
        ]
        group_names = sorted({
            group
            for record in current
            for group in record.get("groups", {})
        })
        groups = {}
        for group in group_names:
            metric_names = sorted({
                metric
                for record in current
                for metric in record.get("groups", {}).get(group, {})
                if metric != "parameter_tensors"
            })
            metrics = {}
            for metric in metric_names:
                values = np.asarray([
                    record["groups"][group][metric]
                    for record in current
                    if group in record.get("groups", {})
                    and metric in record["groups"][group]
                ], dtype=np.float64)
                if values.size:
                    metrics[metric] = {
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                        "count": int(values.size),
                    }
            groups[group] = metrics

        learning_rates = np.asarray([record["lr"] for record in current], dtype=np.float64)
        step_summaries.append({
            "local_step": int(local_step),
            "client_count": int(len(current)),
            "lr_mean": float(learning_rates.mean()),
            "groups": groups,
        })

    first_to_last = {}
    if step_summaries:
        first = step_summaries[0]["groups"]
        last = step_summaries[-1]["groups"]
        for group in sorted(set(first).intersection(last)):
            first_to_last[group] = {}
            for metric in sorted(set(first[group]).intersection(last[group])):
                first_value = float(first[group][metric]["mean"])
                last_value = float(last[group][metric]["mean"])
                first_to_last[group][metric] = {
                    "first": first_value,
                    "last": last_value,
                    "ratio": float(first_value / max(last_value, 1e-12)),
                    "delta": float(first_value - last_value),
                }

    return {
        "round": int(round_index),
        "client_ids": sorted({int(record["client_id"]) for record in records}),
        "client_count": int(len({int(record["client_id"]) for record in records})),
        "local_step_count_max": int(max(step_indices) + 1),
        "step_summaries": step_summaries,
        "first_to_last": first_to_last,
    }

def _flatten_current_grads(model):
    grads = []
    for param in model.parameters():
        if param.grad is None:
            grads.append(torch.zeros_like(param, device='cpu').flatten())
        else:
            grads.append(param.grad.detach().cpu().flatten())
    if not grads:
        return torch.empty(0)
    return torch.cat(grads)

def _gradient_probe_losses(model, x, target, temperature):
    out = model(x)
    if isinstance(out, tuple) and len(out) == 8:
        output, m1, m2, m3, _, _, _, _ = out
        ce_loss = (
            F.cross_entropy(output, target)
            + F.cross_entropy(m1, target)
            + F.cross_entropy(m2, target)
            + F.cross_entropy(m3, target)
        )
        with torch.no_grad():
            teacher_prob = F.softmax(output / temperature, dim=1)
        kd_loss = (
            F.kl_div(F.log_softmax(m1 / temperature, dim=1), teacher_prob, reduction='batchmean')
            + F.kl_div(F.log_softmax(m2 / temperature, dim=1), teacher_prob, reduction='batchmean')
            + F.kl_div(F.log_softmax(m3 / temperature, dim=1), teacher_prob, reduction='batchmean')
        ) * (temperature ** 2)
        return ce_loss, kd_loss

    if isinstance(out, tuple):
        output = out[-1]
    else:
        output = out
    return F.cross_entropy(output, target), None

def _average_probe_gradient(model, dataloader, device, args, loss_kind, max_batches):
    grads = []
    temperature = float(getattr(args, 'temperature', 0.5))
    for batch_idx, (x, target) in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        x, target = x.to(device), target.to(device).long()
        model.zero_grad(set_to_none=True)
        ce_loss, kd_loss = _gradient_probe_losses(model, x, target, temperature)
        if loss_kind == 'ce':
            loss = ce_loss
        elif loss_kind == 'kd':
            if kd_loss is None:
                continue
            loss = kd_loss
        else:
            raise ValueError(f"Unknown probe loss kind: {loss_kind}")
        loss.backward()
        grads.append(_flatten_current_grads(model))
    model.zero_grad(set_to_none=True)
    if not grads:
        return None
    return torch.stack(grads, dim=0).mean(dim=0)

def _weighted_gradient_stats(gradients, weights, eps=1e-12):
    valid = [(grad, float(weight)) for grad, weight in zip(gradients, weights) if grad is not None]
    if not valid:
        return None

    total_weight = sum(weight for _, weight in valid)
    if total_weight <= 0:
        return None
    normalized = [(grad, weight / total_weight) for grad, weight in valid]

    mean_grad = torch.zeros_like(normalized[0][0])
    for grad, weight in normalized:
        mean_grad += weight * grad

    divergence = 0.0
    norm = 0.0
    norm_sq = 0.0
    cosine = 0.0
    mean_norm_sq = float(torch.sum(mean_grad * mean_grad).item())
    mean_norm = mean_norm_sq ** 0.5

    for grad, weight in normalized:
        centered = grad - mean_grad
        grad_norm_sq = float(torch.sum(grad * grad).item())
        grad_norm = grad_norm_sq ** 0.5
        divergence += weight * float(torch.sum(centered * centered).item())
        norm += weight * grad_norm
        norm_sq += weight * grad_norm_sq
        if grad_norm > 0.0 and mean_norm > 0.0:
            dot = float(torch.sum(grad * mean_grad).item())
            cosine += weight * (dot / (grad_norm * mean_norm + eps))

    return {
        "divergence": divergence,
        "relative": divergence / (mean_norm_sq + eps),
        "norm": norm,
        "norm_sq": norm_sq,
        "mean_norm": mean_norm,
        "cosine": cosine,
    }

def _weighted_centered_cross_stats(left_gradients, right_gradients, weights, eps=1e-12):
    valid = [
        (left, right, float(weight))
        for left, right, weight in zip(left_gradients, right_gradients, weights)
        if left is not None and right is not None
    ]
    if not valid:
        return None

    total_weight = sum(weight for _, _, weight in valid)
    if total_weight <= 0:
        return None
    normalized = [(left, right, weight / total_weight) for left, right, weight in valid]

    mean_left = torch.zeros_like(normalized[0][0])
    mean_right = torch.zeros_like(normalized[0][1])
    for left, right, weight in normalized:
        mean_left += weight * left
        mean_right += weight * right

    cross = 0.0
    left_divergence = 0.0
    right_divergence = 0.0
    for left, right, weight in normalized:
        centered_left = left - mean_left
        centered_right = right - mean_right
        cross += weight * float(torch.sum(centered_left * centered_right).item())
        left_divergence += weight * float(torch.sum(centered_left * centered_left).item())
        right_divergence += weight * float(torch.sum(centered_right * centered_right).item())

    corr = cross / ((left_divergence * right_divergence) ** 0.5 + eps)
    return {
        "cross": cross,
        "corr": corr,
    }

def compute_gradient_drift_probe(nets_this_round, dataloaders_this_round, fed_avg_freqs, device, args):
    max_batches = max(1, int(getattr(args, 'gradient_probe_batches', 1)))
    alpha = float(getattr(args, 'byot_alpha', 0.0))
    ce_gradients = []
    kd_gradients = []
    used_weights = []

    for idx, client_id in enumerate(nets_this_round.keys()):
        dataloader = dataloaders_this_round.get(client_id)
        if dataloader is None:
            continue
        model = nets_this_round[client_id]
        was_training = model.training
        model.eval()
        ce_grad = _average_probe_gradient(model, dataloader, device, args, 'ce', max_batches)
        kd_grad = _average_probe_gradient(model, dataloader, device, args, 'kd', max_batches)
        if was_training:
            model.train()
        if ce_grad is None:
            continue
        if kd_grad is None:
            kd_grad = torch.zeros_like(ce_grad)
        ce_gradients.append(ce_grad)
        kd_gradients.append(kd_grad)
        used_weights.append(float(fed_avg_freqs[idx]))

    ce_stats = _weighted_gradient_stats(ce_gradients, used_weights)
    kd_stats = _weighted_gradient_stats(kd_gradients, used_weights)
    combined = [ce_grad + alpha * kd_grad for ce_grad, kd_grad in zip(ce_gradients, kd_gradients)]
    combined_stats = _weighted_gradient_stats(combined, used_weights)
    cross_stats = _weighted_centered_cross_stats(ce_gradients, kd_gradients, used_weights)

    if ce_stats is None or kd_stats is None or combined_stats is None:
        return {}

    metrics = {"gradient_probe_clients": len(ce_gradients)}
    for prefix, stats in [
        ("gradient_ce", ce_stats),
        ("gradient_kd", kd_stats),
        ("gradient_combined", combined_stats),
    ]:
        for key, value in stats.items():
            metrics[f"{prefix}_{key}"] = value
    if cross_stats is not None:
        metrics["gradient_ce_kd_cross"] = cross_stats["cross"]
        metrics["gradient_ce_kd_corr"] = cross_stats["corr"]
    return metrics

def _gradient_vector_for_prefixes(model, loss, prefixes):
    params = [
        parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith(prefixes)
    ]
    if not params:
        return None
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    flat = [
        (torch.zeros_like(parameter) if grad is None else grad).detach().flatten()
        for parameter, grad in zip(params, grads)
    ]
    return torch.cat(flat)

def _branch_teacher_gradient_alignment_for_model(model, dataloader, device, max_batches):
    prefixes = {
        "b1": ("conv1.", "bn1.", "layer1."),
        "b2": ("conv1.", "bn1.", "layer1.", "layer2."),
        "b3": ("conv1.", "bn1.", "layer1.", "layer2.", "layer3."),
    }
    sums = {
        name: {
            "ce_cosine": 0.0, "ce_norm_ratio": 0.0,
            "kd_cosine": 0.0, "kd_norm_ratio": 0.0,
            "count": 0,
        }
        for name in prefixes
    }
    temperature = float(getattr(model, "_gradient_probe_temperature", 0.5))
    for batch_idx, (x, target) in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        x, target = x.to(device), target.to(device).long()
        out = model(x)
        if not (isinstance(out, tuple) and len(out) == 8):
            continue
        teacher_logits, m1, m2, m3, _, _, _, _ = out
        teacher_loss = F.cross_entropy(teacher_logits, target)
        with torch.no_grad():
            teacher_prob = F.softmax(teacher_logits / temperature, dim=1)
        for name, branch_logits in zip(("b1", "b2", "b3"), (m1, m2, m3)):
            teacher_grad = _gradient_vector_for_prefixes(model, teacher_loss, prefixes[name])
            branch_ce_grad = _gradient_vector_for_prefixes(
                model, F.cross_entropy(branch_logits, target), prefixes[name]
            )
            branch_kd_loss = F.kl_div(
                F.log_softmax(branch_logits / temperature, dim=1),
                teacher_prob,
                reduction='batchmean',
            ) * (temperature ** 2)
            branch_kd_grad = _gradient_vector_for_prefixes(model, branch_kd_loss, prefixes[name])
            if teacher_grad is None or branch_ce_grad is None or branch_kd_grad is None:
                continue
            teacher_norm = float(torch.linalg.vector_norm(teacher_grad).item())
            branch_ce_norm = float(torch.linalg.vector_norm(branch_ce_grad).item())
            branch_kd_norm = float(torch.linalg.vector_norm(branch_kd_grad).item())
            ce_cosine = 0.0
            kd_cosine = 0.0
            if teacher_norm > 0.0 and branch_ce_norm > 0.0:
                ce_cosine = float(torch.dot(teacher_grad, branch_ce_grad).item() / (teacher_norm * branch_ce_norm))
            if teacher_norm > 0.0 and branch_kd_norm > 0.0:
                kd_cosine = float(torch.dot(teacher_grad, branch_kd_grad).item() / (teacher_norm * branch_kd_norm))
            sums[name]["ce_cosine"] += ce_cosine
            sums[name]["ce_norm_ratio"] += branch_ce_norm / max(teacher_norm, 1e-12)
            sums[name]["kd_cosine"] += kd_cosine
            sums[name]["kd_norm_ratio"] += branch_kd_norm / max(teacher_norm, 1e-12)
            sums[name]["count"] += 1
    return {
        name: {
            "ce_cosine": values["ce_cosine"] / values["count"],
            "ce_norm_ratio": values["ce_norm_ratio"] / values["count"],
            "kd_cosine": values["kd_cosine"] / values["count"],
            "kd_norm_ratio": values["kd_norm_ratio"] / values["count"],
        }
        for name, values in sums.items() if values["count"] > 0
    }

def compute_branch_teacher_gradient_alignment_probe(nets_this_round, dataloaders_this_round, fed_avg_freqs, device, args):
    max_batches = max(1, int(getattr(args, "branch_gradient_probe_batches", 1)))
    weighted = {
        name: {
            "ce_cosine": 0.0, "ce_norm_ratio": 0.0,
            "kd_cosine": 0.0, "kd_norm_ratio": 0.0,
            "weight": 0.0,
        }
        for name in ("b1", "b2", "b3")
    }
    used_clients = 0
    for idx, client_id in enumerate(nets_this_round.keys()):
        dataloader = dataloaders_this_round.get(client_id)
        if dataloader is None:
            continue
        model = nets_this_round[client_id]
        was_training = model.training
        model._gradient_probe_temperature = float(getattr(args, "temperature", 0.5))
        model.eval()
        stats = _branch_teacher_gradient_alignment_for_model(model, dataloader, device, max_batches)
        if was_training:
            model.train()
        if not stats:
            continue
        used_clients += 1
        weight = float(fed_avg_freqs[idx])
        for name, values in stats.items():
            for metric in ("ce_cosine", "ce_norm_ratio", "kd_cosine", "kd_norm_ratio"):
                weighted[name][metric] += weight * values[metric]
            weighted[name]["weight"] += weight

    metrics = {"branch_gradient_probe_clients": used_clients}
    for name, values in weighted.items():
        if values["weight"] > 0:
            metrics[f"branch_gradient_{name}_teacher_ce_cosine"] = values["ce_cosine"] / values["weight"]
            metrics[f"branch_gradient_{name}_teacher_ce_norm_ratio"] = values["ce_norm_ratio"] / values["weight"]
            metrics[f"branch_gradient_{name}_teacher_kd_cosine"] = values["kd_cosine"] / values["weight"]
            metrics[f"branch_gradient_{name}_teacher_kd_norm_ratio"] = values["kd_norm_ratio"] / values["weight"]
    return metrics

def _active_branch_indices_for_probe(args):
    raw = str(getattr(args, "byot_active_branches", "1,2,3") or "1,2,3").strip().lower()
    if raw in {"", "none", "off", "0"}:
        return []
    indices = []
    for token in raw.split(","):
        branch_id = int(token.strip())
        if branch_id not in (1, 2, 3):
            raise ValueError("--byot_active_branches only supports 1,2,3 for this probe.")
        if branch_id - 1 not in indices:
            indices.append(branch_id - 1)
    return indices

def _branch_shared_trunk_parameters(model):
    prefixes = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.")
    return [
        parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith(prefixes)
    ]

def _branch_kd_probe_target(teacher_prob, target, args):
    mode = getattr(args, "byot_branch_kd_target_mode", "full_teacher")
    if mode == "full_teacher":
        return teacher_prob
    if mode not in ("teacher_mass_uniform", "teacher_mass_uniform_batchmean"):
        raise ValueError(f"Unknown --byot_branch_kd_target_mode: {mode}")
    num_classes = teacher_prob.size(1)
    if num_classes <= 1:
        return teacher_prob
    target_prob = teacher_prob.gather(1, target.unsqueeze(1))
    if mode == "teacher_mass_uniform_batchmean":
        target_prob = target_prob.mean(dim=0, keepdim=True).expand_as(target_prob)
    uniform_non_target = (1.0 - target_prob) / float(num_classes - 1)
    target_distribution = uniform_non_target.expand_as(teacher_prob).clone()
    target_distribution.scatter_(1, target.unsqueeze(1), target_prob)
    return target_distribution

def _branch_shared_probe_loss(output, branch_logits, target, args, loss_kind):
    active_indices = _active_branch_indices_for_probe(args)
    if not active_indices:
        return None
    default_temperature = float(getattr(args, "temperature", 0.5))
    teacher_temperature = float(getattr(args, "byot_branch_kd_teacher_temperature", 0.0))
    student_temperature = float(getattr(args, "byot_branch_kd_student_temperature", 0.0))
    teacher_temperature = teacher_temperature if teacher_temperature > 0.0 else default_temperature
    student_temperature = student_temperature if student_temperature > 0.0 else default_temperature
    if loss_kind == "ce":
        smoothing = float(getattr(args, "byot_branch_ce_label_smoothing", 0.0))
        weight = float(getattr(args, "byot_branch_ce_weight", 1.0))
        losses = [
            weight * F.cross_entropy(branch_logits[idx], target, label_smoothing=smoothing)
            for idx in active_indices
        ]
    elif loss_kind == "kd":
        with torch.no_grad():
            teacher_prob = F.softmax(output / teacher_temperature, dim=1)
            kd_target = _branch_kd_probe_target(teacher_prob, target, args)
        scale_mode = getattr(args, "byot_branch_kd_loss_scale_mode", "native_t2")
        if scale_mode == "native_t2":
            loss_scale = student_temperature ** 2
        elif scale_mode == "gradient_prefactor_one":
            loss_scale = student_temperature
        else:
            raise ValueError(f"Unknown --byot_branch_kd_loss_scale_mode: {scale_mode}")
        losses = [
            F.kl_div(
                F.log_softmax(branch_logits[idx] / student_temperature, dim=1),
                kd_target,
                reduction="batchmean",
            ) * loss_scale
            for idx in active_indices
        ]
    else:
        raise ValueError(f"Unknown branch shared-gradient loss kind: {loss_kind}")
    total = sum(losses)
    if getattr(args, "byot_branch_loss_reduction", "sum") == "mean":
        total = total / len(active_indices)
    return total

def _average_branch_shared_gradient(model, dataloader, device, args, loss_kind, max_batches):
    params = _branch_shared_trunk_parameters(model)
    if not params:
        return None
    gradients = []
    for batch_idx, (x, target) in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        x, target = x.to(device), target.to(device).long()
        if getattr(args, "byot_branch_gradient_mode", "attached") == "detach_shared":

            out = model(x, detach_branch_inputs=True)
        else:
            out = model(x)
        if not (isinstance(out, tuple) and len(out) == 8):
            continue
        output, m1, m2, m3 = out[:4]
        loss = _branch_shared_probe_loss(output, (m1, m2, m3), target, args, loss_kind)
        if loss is None:
            continue
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        flat = [
            (torch.zeros_like(parameter) if grad is None else grad).detach().cpu().flatten()
            for parameter, grad in zip(params, grads)
        ]
        gradients.append(torch.cat(flat))
    if not gradients:
        return None
    return torch.stack(gradients, dim=0).mean(dim=0)

def compute_branch_shared_gradient_dispersion_probe(
    nets_this_round, dataloaders_this_round, fed_avg_freqs, device, args
):
    max_batches = max(1, int(getattr(args, "branch_shared_gradient_probe_batches", 1)))
    ce_gradients, kd_gradients, used_weights = [], [], []
    for idx, client_id in enumerate(nets_this_round.keys()):
        dataloader = dataloaders_this_round.get(client_id)
        if dataloader is None:
            continue
        model = nets_this_round[client_id]
        was_training = model.training
        model.eval()
        ce_grad = _average_branch_shared_gradient(model, dataloader, device, args, "ce", max_batches)
        kd_grad = _average_branch_shared_gradient(model, dataloader, device, args, "kd", max_batches)
        if was_training:
            model.train()
        if ce_grad is None and kd_grad is None:
            continue
        if ce_grad is not None:
            ce_gradients.append(ce_grad)
        else:
            ce_gradients.append(torch.zeros_like(kd_grad))
        if kd_grad is not None:
            kd_gradients.append(kd_grad)
        else:
            kd_gradients.append(torch.zeros_like(ce_grad))
        used_weights.append(float(fed_avg_freqs[idx]))

    ce_stats = _weighted_gradient_stats(ce_gradients, used_weights)
    kd_stats = _weighted_gradient_stats(kd_gradients, used_weights)
    if ce_stats is None or kd_stats is None:
        return {}
    metrics = {"branch_shared_gradient_probe_clients": len(used_weights)}
    for name, stats in (("ce", ce_stats), ("kd", kd_stats)):
        for key, value in stats.items():
            metrics[f"branch_shared_gradient_{name}_{key}"] = value
    return metrics

def _collect_reference_representations(model, dataloader, device, max_batches):
    features = {name: [] for name in ("b1", "b2", "b3", "teacher")}
    targets = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch_idx, (x, target) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            x = x.to(device)
            out = model(x)
            if not (isinstance(out, tuple) and len(out) == 8):
                continue
            _, _, _, _, final_fea, f1, f2, f3 = out
            for name, feature in zip(("b1", "b2", "b3", "teacher"), (f1, f2, f3, final_fea)):
                features[name].append(feature.detach().flatten(1).cpu())
            targets.append(target.detach().cpu().long())
    if was_training:
        model.train()
    if not targets:
        return None
    return {
        "targets": torch.cat(targets, dim=0),
        "features": {name: torch.cat(values, dim=0) for name, values in features.items() if values},
    }

def _fisher_feature_ratio(features, targets, eps=1e-12):
    classes = torch.unique(targets)
    if features.size(0) < 2 or classes.numel() < 2:
        return None
    overall_mean = features.mean(dim=0)
    between = features.new_zeros(())
    within = features.new_zeros(())
    for class_id in classes:
        selected = features[targets == class_id]
        if selected.numel() == 0:
            continue
        class_mean = selected.mean(dim=0)
        between += selected.size(0) * torch.sum((class_mean - overall_mean) ** 2)
        within += torch.sum((selected - class_mean) ** 2)
    return float((between / (within + eps)).item())

POSTLOCAL_GEOMETRY_DEPTHS = ("b1", "b2", "b3", "final")
POSTLOCAL_GEOMETRY_SCALARS = (
    "within_class_variance",
    "between_class_variance",
    "total_variance",
    "between_within_ratio",
    "raw_feature_norm_mean",
    "raw_feature_norm_std",
)

def _raw_trunk_features(model, x):
    required = ("conv1", "bn1", "relu", "layer1", "layer2", "layer3", "layer4")
    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise ValueError(
            "--log_postlocal_feature_geometry currently requires a ResNet-style "
            f"trunk; missing modules: {missing}"
        )
    x = model.relu(model.bn1(model.conv1(x)))
    x = model.layer1(x)
    b1 = F.adaptive_avg_pool2d(x, 1).flatten(1)
    x = model.layer2(x)
    b2 = F.adaptive_avg_pool2d(x, 1).flatten(1)
    x = model.layer3(x)
    b3 = F.adaptive_avg_pool2d(x, 1).flatten(1)
    x = model.layer4(x)
    final = F.adaptive_avg_pool2d(x, 1).flatten(1)
    return {"b1": b1, "b2": b2, "b3": b3, "final": final}

def _balanced_feature_geometry(features, targets, eps=1e-12):
    result = {}
    classes = torch.unique(targets, sorted=True)
    if classes.numel() < 2:
        raise ValueError("Feature geometry requires at least two reference classes.")
    for depth in POSTLOCAL_GEOMETRY_DEPTHS:
        raw = features[depth].float()
        normalized = F.normalize(raw, dim=1, eps=eps)
        class_means, within_per_class, class_counts = [], [], []
        for class_id in classes:
            class_features = normalized[targets == class_id]
            class_mean = class_features.mean(dim=0)
            class_means.append(class_mean)
            within_per_class.append(
                ((class_features - class_mean) ** 2).sum(dim=1).mean()
            )
            class_counts.append(int(class_features.size(0)))
        class_means = torch.stack(class_means, dim=0)
        global_mean = class_means.mean(dim=0)
        within = torch.stack(within_per_class).mean()
        between = ((class_means - global_mean) ** 2).sum(dim=1).mean()
        total = ((normalized - global_mean) ** 2).sum(dim=1).mean()
        raw_norm = torch.linalg.vector_norm(raw, dim=1)
        result[depth] = {
            "feature_dim": int(raw.size(1)),
            "samples": int(raw.size(0)),
            "classes": int(classes.numel()),
            "samples_per_class_min": int(min(class_counts)),
            "samples_per_class_max": int(max(class_counts)),
            "within_class_variance": float(within.item()),
            "between_class_variance": float(between.item()),
            "total_variance": float(total.item()),
            "between_within_ratio": float((between / within.clamp_min(eps)).item()),
            "raw_feature_norm_mean": float(raw_norm.mean().item()),
            "raw_feature_norm_std": float(raw_norm.std(unbiased=False).item()),
        }
    return result

def compute_reference_feature_geometry(model, dataloader, device, max_batches=0):
    features, targets = collect_reference_raw_features(
        model, dataloader, device, max_batches=max_batches
    )
    return _balanced_feature_geometry(features, targets)

def collect_reference_raw_features(model, dataloader, device, max_batches=0):
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = None
    if device.type == "cuda":
        cuda_rng_state = torch.cuda.get_rng_state(device)
    try:
        original_device = next(model.parameters()).device
    except StopIteration:
        original_device = torch.device("cpu")
    was_training = model.training
    model.to(device)
    model.eval()
    collected = {depth: [] for depth in POSTLOCAL_GEOMETRY_DEPTHS}
    targets = []
    with torch.no_grad():
        for batch_index, (x, target) in enumerate(dataloader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            batch_features = _raw_trunk_features(model, x)
            for depth in POSTLOCAL_GEOMETRY_DEPTHS:
                collected[depth].append(batch_features[depth].detach().cpu())
            targets.append(target.detach().long().cpu())
    if was_training:
        model.train()
    if original_device != device:
        model.to(original_device)
    torch.set_rng_state(cpu_rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state(cuda_rng_state, device)
    if not targets:
        raise ValueError("The post-local feature-geometry reference loader was empty.")
    features = {
        depth: torch.cat(chunks, dim=0) for depth, chunks in collected.items()
    }
    return features, torch.cat(targets, dim=0)

def _class_balanced_subset(dataset, samples_per_class, num_classes, seed):
    if int(samples_per_class) <= 0:
        return dataset
    targets = _extract_dataset_targets(dataset)
    if targets is None:
        raise ValueError("The logit-probe dataset does not expose class targets.")
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    rng = np.random.default_rng(int(seed))
    selected = []
    for class_id in range(int(num_classes)):
        indices = np.flatnonzero(targets == class_id)
        if len(indices) < int(samples_per_class):
            raise ValueError(
                f"Probe class {class_id} has {len(indices)} samples, fewer than "
                f"requested {samples_per_class}."
            )
        indices = indices.copy()
        rng.shuffle(indices)
        selected.extend(indices[:int(samples_per_class)].tolist())
    rng.shuffle(selected)
    return torch.utils.data.Subset(dataset, selected)

def build_postlocal_logit_probe_loader(
    global_train_dataset, global_test_dataset, args, device
):
    probe_base = copy.copy(global_train_dataset)
    if not hasattr(probe_base, "transform") or not hasattr(global_test_dataset, "transform"):
        raise ValueError("Round-wise logit probes require datasets with a transform attribute.")
    probe_base.transform = global_test_dataset.transform
    probe_dataset = _class_balanced_subset(
        probe_base,
        int(getattr(args, "postlocal_logit_probe_samples_per_class", 0)),
        int(args.num_classes),
        int(args.seed) + 7001,
    )
    loader = torch.utils.data.DataLoader(
        probe_dataset,
        batch_size=max(1, int(getattr(args, "postlocal_logit_probe_batch_size", 512))),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
    )
    return loader, len(probe_dataset)

def fit_round_start_logit_probes(model, dataloader, device, args, round_index):
    features, targets = collect_reference_raw_features(model, dataloader, device)
    dimensions = {depth: int(features[depth].size(1)) for depth in POSTLOCAL_GEOMETRY_DEPTHS}
    probe_seed = int(args.seed) * 1_000_003 + int(round_index) * 97_409 + 31
    fork_devices = []
    if device.type == "cuda":
        fork_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(probe_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(probe_seed)
        heads = torch.nn.ModuleDict({
            depth: torch.nn.Linear(dimensions[depth], int(args.num_classes))
            for depth in POSTLOCAL_GEOMETRY_DEPTHS
        }).to(device)
        feature_dataset = torch.utils.data.TensorDataset(
            *(features[depth] for depth in POSTLOCAL_GEOMETRY_DEPTHS), targets
        )
        generator = torch.Generator()
        generator.manual_seed(probe_seed + 1)
        feature_loader = torch.utils.data.DataLoader(
            feature_dataset,
            batch_size=max(1, int(getattr(args, "postlocal_logit_probe_batch_size", 512))),
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            generator=generator,
        )
        optimizer = torch.optim.SGD(
            heads.parameters(),
            lr=float(getattr(args, "postlocal_logit_probe_lr", 0.1)),
            momentum=0.9,
            weight_decay=float(getattr(args, "postlocal_logit_probe_weight_decay", 5e-4)),
        )
        epochs = max(1, int(getattr(args, "postlocal_logit_probe_epochs", 30)))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        final_loss, seen = 0.0, 0
        for _ in range(epochs):
            heads.train()
            loss_sum, seen = 0.0, 0
            for batch in feature_loader:
                batch_features = {
                    depth: batch[index].to(device, non_blocking=True)
                    for index, depth in enumerate(POSTLOCAL_GEOMETRY_DEPTHS)
                }
                target = batch[-1].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = sum(
                    F.cross_entropy(heads[depth](batch_features[depth]), target)
                    for depth in POSTLOCAL_GEOMETRY_DEPTHS
                ) / float(len(POSTLOCAL_GEOMETRY_DEPTHS))
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item()) * int(target.numel())
                seen += int(target.numel())
            scheduler.step()
            final_loss = loss_sum / max(seen, 1)
        heads.eval()
        for parameter in heads.parameters():
            parameter.requires_grad = False
    del features, targets
    return heads, {
        "definition": "per-round depth-specific linear probes fitted on frozen round-start global raw trunk features",
        "seed": int(probe_seed),
        "train_samples": int(len(dataloader.dataset)),
        "epochs": int(epochs),
        "final_train_loss": float(final_loss),
        "feature_dimensions": dimensions,
    }

def _softmax_js_divergence(left, right, eps=1e-12):
    left = left.clamp_min(eps)
    right = right.clamp_min(eps)
    midpoint = 0.5 * (left + right)
    return 0.5 * (
        (left * (left.log() - midpoint.log())).sum(dim=-1)
        + (right * (right.log() - midpoint.log())).sum(dim=-1)
    )

def compute_depth_logit_metrics(features, targets, heads, device, num_classes):
    logits = {}
    with torch.no_grad():
        for depth in POSTLOCAL_GEOMETRY_DEPTHS:
            chunks = [
                heads[depth](chunk.to(device, non_blocking=True)).cpu()
                for chunk in features[depth].split(2048)
            ]
            logits[depth] = torch.cat(chunks, dim=0).float()
    probabilities = {depth: F.softmax(logits[depth], dim=1) for depth in logits}
    centered = {
        depth: logits[depth] - logits[depth].mean(dim=1, keepdim=True)
        for depth in logits
    }
    directions = {
        depth: F.normalize(centered[depth], dim=1, eps=1e-12) for depth in logits
    }
    sanity = {}
    for depth in POSTLOCAL_GEOMETRY_DEPTHS:
        probs = probabilities[depth]
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1) / np.log(num_classes)
        centered_norm = torch.linalg.vector_norm(centered[depth], dim=1)
        sanity[depth] = {
            "accuracy_pct": float(
                100.0 * logits[depth].argmax(dim=1).eq(targets).float().mean().item()
            ),
            "nll": float(F.cross_entropy(logits[depth], targets).item()),
            "entropy_normalized_mean": float(entropy.mean().item()),
            "max_probability_mean": float(probs.max(dim=1).values.mean().item()),
            "centered_logit_norm_mean": float(centered_norm.mean().item()),
            "near_zero_centered_logit_fraction": float(
                centered_norm.lt(1e-8).float().mean().item()
            ),
        }
    pairwise, pair_cosines, pair_js = {}, [], []
    depths = POSTLOCAL_GEOMETRY_DEPTHS
    for left_index in range(len(depths)):
        for right_index in range(left_index + 1, len(depths)):
            left, right = depths[left_index], depths[right_index]
            cosine = (directions[left] * directions[right]).sum(dim=1).clamp(-1.0, 1.0)
            js = _softmax_js_divergence(probabilities[left], probabilities[right])
            pairwise[f"{left}-{right}"] = {
                "centered_logit_cosine_mean": float(cosine.mean().item()),
                "centered_logit_cosine_std": float(cosine.std(unbiased=False).item()),
                "softmax_js_divergence_mean": float(js.mean().item()),
                "softmax_js_divergence_std": float(js.std(unbiased=False).item()),
            }
            pair_cosines.append(cosine)
            pair_js.append(js)
    stacked = torch.stack([directions[depth] for depth in depths], dim=1)
    mean_direction = stacked.mean(dim=1, keepdim=True)
    directional_variance = ((stacked - mean_direction) ** 2).sum(dim=2).mean(dim=1)
    per_sample_cosine = torch.stack(pair_cosines, dim=1).mean(dim=1)
    per_sample_js = torch.stack(pair_js, dim=1).mean(dim=1)
    return {
        "sanity": sanity,
        "pairwise": pairwise,
        "depth_summary": {
            "directional_variance_mean": float(directional_variance.mean().item()),
            "directional_variance_std": float(directional_variance.std(unbiased=False).item()),
            "off_diagonal_centered_cosine_mean": float(per_sample_cosine.mean().item()),
            "depth_semantic_inconsistency_mean": float((1.0 - per_sample_cosine).mean().item()),
            "off_diagonal_softmax_js_mean": float(per_sample_js.mean().item()),
        },
    }

def compute_cross_depth_cka_metrics(features, device, eps=1e-12):
    centered, self_norm_sq = {}, {}
    for depth in POSTLOCAL_GEOMETRY_DEPTHS:
        value = features[depth].to(device=device, dtype=torch.float32)
        value = value - value.mean(dim=0, keepdim=True)
        centered[depth] = value
        self_norm_sq[depth] = torch.sum((value.T @ value) ** 2)

    pairwise, values = {}, []
    depths = POSTLOCAL_GEOMETRY_DEPTHS
    for left_index in range(len(depths)):
        for right_index in range(left_index + 1, len(depths)):
            left, right = depths[left_index], depths[right_index]
            cross_norm_sq = torch.sum((centered[left].T @ centered[right]) ** 2)
            value = float(
                (
                    cross_norm_sq
                    / torch.sqrt(
                        self_norm_sq[left] * self_norm_sq[right]
                    ).clamp_min(eps)
                ).item()
            )
            pairwise[f"{left}-{right}"] = {"linear_cka": value}
            values.append(value)
    return {
        "definition": (
            "centered linear CKA on GAP raw-trunk features over the common "
            "official-test reference samples"
        ),
        "pairwise": pairwise,
        "depth_summary": {
            "off_diagonal_linear_cka_mean": float(np.mean(values)),
        },
    }

def _macro_postlocal_geometry(client_geometries, global_geometry):
    postlocal_macro, delta_macro = {}, {}
    for depth in POSTLOCAL_GEOMETRY_DEPTHS:
        postlocal_macro[depth], delta_macro[depth] = {}, {}
        for metric in POSTLOCAL_GEOMETRY_SCALARS:
            values = np.asarray([
                item["geometry"][depth][metric] for item in client_geometries
            ], dtype=np.float64)
            deltas = values - float(global_geometry[depth][metric])
            for destination, array in ((postlocal_macro[depth], values), (delta_macro[depth], deltas)):
                destination[f"{metric}_mean"] = float(array.mean())
                destination[f"{metric}_std"] = float(array.std(ddof=0))
                destination[f"{metric}_min"] = float(array.min())
                destination[f"{metric}_max"] = float(array.max())
    return postlocal_macro, delta_macro

def _nested_numeric_client_macro(client_values, baseline):
    if isinstance(baseline, dict):
        macro, delta = {}, {}
        for key, baseline_value in baseline.items():
            values = [item[key] for item in client_values if key in item]
            if not values:
                continue
            child_macro, child_delta = _nested_numeric_client_macro(values, baseline_value)
            if child_macro is not None:
                macro[key], delta[key] = child_macro, child_delta
        return macro, delta
    if isinstance(baseline, (int, float)) and not isinstance(baseline, bool):
        array = np.asarray(client_values, dtype=np.float64)
        deltas = array - float(baseline)

        def stats(values):
            return {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
                "min": float(values.min()),
                "max": float(values.max()),
            }

        return stats(array), stats(deltas)
    return None, None

def compute_postlocal_feature_geometry_record(
    round_index, global_geometry, nets_this_round, reference_loader, device,
    client_count, max_batches=0, probe_heads=None, global_logits=None,
    global_cka=None, probe_metadata=None, num_classes=None,
):
    available_ids = sorted(int(client_id) for client_id in nets_this_round)
    requested_count = int(client_count)
    count = (
        len(available_ids)
        if requested_count <= 0
        else min(requested_count, len(available_ids))
    )
    positions = np.linspace(0, len(available_ids) - 1, num=count, dtype=np.int64)
    selected_ids = list(dict.fromkeys(available_ids[int(position)] for position in positions))
    client_geometries = []
    for client_id in selected_ids:
        features, targets = collect_reference_raw_features(
            nets_this_round[client_id], reference_loader, device, max_batches=max_batches
        )
        client_result = {
            "client_id": client_id,
            "geometry": _balanced_feature_geometry(features, targets),
            "cka": compute_cross_depth_cka_metrics(features, device),
        }
        if probe_heads is not None:
            client_result["logits"] = compute_depth_logit_metrics(
                features, targets, probe_heads, device, int(num_classes)
            )
        client_geometries.append(client_result)
        del features, targets
    postlocal_macro, delta_macro = _macro_postlocal_geometry(
        client_geometries, global_geometry
    )
    record = {
        "round": int(round_index),
        "measurement_point": "post_local_pre_aggregation",
        "selected_client_ids": selected_ids,
        "measured_client_count": len(selected_ids),
        "round_start_global": global_geometry,
        "clients": client_geometries,
        "postlocal_client_macro": postlocal_macro,
        "delta_from_round_start_global_macro": delta_macro,
        "round_start_global_cka": global_cka,
    }
    if global_cka is not None:
        cka_macro, cka_delta = _nested_numeric_client_macro(
            [item["cka"] for item in client_geometries], global_cka
        )
        record.update({
            "postlocal_cka_client_macro": cka_macro,
            "delta_from_round_start_global_cka_macro": cka_delta,
        })
    if probe_heads is not None:
        logit_macro, logit_delta = _nested_numeric_client_macro(
            [item["logits"] for item in client_geometries], global_logits
        )
        record.update({
            "logit_probe": probe_metadata,
            "round_start_global_logits": global_logits,
            "postlocal_logit_client_macro": logit_macro,
            "delta_from_round_start_global_logit_macro": logit_delta,
        })
    return record

def _linear_cka(left, right, eps=1e-12):
    left = left - left.mean(dim=0, keepdim=True)
    right = right - right.mean(dim=0, keepdim=True)
    cross_sq = torch.sum((left.T @ right) ** 2)
    left_sq = torch.sum((left.T @ left) ** 2)
    right_sq = torch.sum((right.T @ right) ** 2)
    return float((cross_sq / (torch.sqrt(left_sq * right_sq) + eps)).item())

def compute_post_aggregation_representation_change(pre, post, eps=1e-12):
    if pre is None or post is None:
        return {}
    metrics = {}
    targets = pre["targets"]
    if not torch.equal(targets, post["targets"]):
        raise ValueError("Representation probe reference samples changed within a round.")
    for name in ("b1", "b2", "b3", "teacher"):
        before, after = pre["features"].get(name), post["features"].get(name)
        if before is None or after is None or before.shape != after.shape:
            continue
        cosine = F.cosine_similarity(before, after, dim=1).mean()
        relative_delta = torch.linalg.vector_norm(after - before) / (torch.linalg.vector_norm(before) + eps)
        pre_fisher = _fisher_feature_ratio(before, targets, eps)
        post_fisher = _fisher_feature_ratio(after, targets, eps)
        metrics[f"representation_{name}_cosine_pre_post"] = float(cosine.item())
        metrics[f"representation_{name}_relative_delta"] = float(relative_delta.item())
        metrics[f"representation_{name}_linear_cka"] = _linear_cka(before, after, eps)
        metrics[f"representation_{name}_pre_fisher"] = pre_fisher
        metrics[f"representation_{name}_post_fisher"] = post_fisher
        metrics[f"representation_{name}_fisher_delta"] = (
            None if pre_fisher is None or post_fisher is None else post_fisher - pre_fisher
        )
    return metrics

def norm_based_classwise_aggregation(global_model, nets_this_round, clients_this_round, client_data_sizes=None):
    global_w = global_model.state_dict()
    new_global_w = copy.deepcopy(global_w)

    num_clients = len(nets_this_round)
    if client_data_sizes is None:
        weights = {k: 1.0 / num_clients for k in nets_this_round.keys()}
    else:
        total_data = sum([client_data_sizes[k] for k in nets_this_round.keys()])
        weights = {k: client_data_sizes[k] / total_data for k in nets_this_round.keys()}

    for key in global_w.keys():
        if 'fc' not in key and 'classifier' not in key:
            new_global_w[key] = sum(weights[k] * nets_this_round[k].state_dict()[key] for k in nets_this_round.keys())

    fc_weight_key = 'fc.weight'
    fc_bias_key = 'fc.bias'

    if fc_weight_key in global_w:
        num_classes = global_w[fc_weight_key].shape[0]

        class_norms = {k: torch.zeros(num_classes, device=global_w[fc_weight_key].device) for k in nets_this_round.keys()}

        for k, net in nets_this_round.items():
            local_w = net.state_dict()

            delta_w = local_w[fc_weight_key] - global_w[fc_weight_key]

            norms = torch.norm(delta_w, p=2, dim=1)
            class_norms[k] = norms

        sum_norms = torch.zeros(num_classes, device=global_w[fc_weight_key].device)
        for k in nets_this_round.keys():
            sum_norms += class_norms[k]

        sum_norms[sum_norms == 0] = 1e-8

        new_fc_weight = torch.zeros_like(global_w[fc_weight_key])
        has_bias = fc_bias_key in global_w
        if has_bias:
            new_fc_bias = torch.zeros_like(global_w[fc_bias_key])

        for c in range(num_classes):
            for k, net in nets_this_round.items():
                local_w = net.state_dict()

                weight_c = class_norms[k][c] / sum_norms[c]

                new_fc_weight[c] += weight_c * local_w[fc_weight_key][c]
                if has_bias:
                    new_fc_bias[c] += weight_c * local_w[fc_bias_key][c]

        new_global_w[fc_weight_key] = new_fc_weight
        if has_bias:
            new_global_w[fc_bias_key] = new_fc_bias

    return new_global_w

def compute_ece(preds, labels, n_bins=15):
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    confidences, predictions = torch.max(preds, 1)
    accuracies = predictions.eq(labels)

    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)

def test(model, test_loader, device, args):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss().to(device)

    total_loss = 0.0
    total = 0
    correct = 0

    all_preds = []
    all_targets = []

    correct_branches = None

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)

            final_output = None
            branch_outputs = []

            if isinstance(outputs, tuple):
                if len(outputs) == 8:
                    branch_outputs = [outputs[1], outputs[2], outputs[3], outputs[0]]

                    if getattr(args, 'use_ensemble', False):
                        final_output = (outputs[0] + outputs[1] + outputs[2] + outputs[3]) / 4.0
                    else:
                        final_output = outputs[0]

                elif isinstance(outputs[0], list):
                    branch_outputs = outputs[0]
                    if getattr(args, 'use_ensemble', False):
                        final_output = sum(branch_outputs) / len(branch_outputs)
                    else:
                        final_output = branch_outputs[-1]
                else:
                    final_output = outputs[1]
                    branch_outputs = [final_output]
            elif isinstance(outputs, list):
                branch_outputs = outputs
                if getattr(args, 'use_ensemble', False):
                    final_output = sum(branch_outputs) / len(branch_outputs)
                else:
                    final_output = branch_outputs[-1]
            else:
                final_output = outputs
                branch_outputs = [final_output]

            if final_output.dim() > 2:
                final_output = final_output.view(final_output.size(0), -1)
            for i in range(len(branch_outputs)):
                if branch_outputs[i].dim() > 2:
                    branch_outputs[i] = branch_outputs[i].view(branch_outputs[i].size(0), -1)

            if correct_branches is None:
                correct_branches = [0] * len(branch_outputs)

            loss = criterion(final_output, target)
            total_loss += loss.item() * data.size(0)

            _, pred = final_output.max(1)
            correct += pred.eq(target).sum().item()
            total += data.size(0)

            for i, out in enumerate(branch_outputs):
                _, b_pred = out.max(1)
                correct_branches[i] += b_pred.eq(target).sum().item()

            prob = torch.nn.functional.softmax(final_output, dim=1)
            all_preds.append(prob)
            all_targets.append(target)

    avg_loss = total_loss / total
    final_acc = 100. * correct / total

    branch_accs = [100. * c / total for c in correct_branches]

    if len(all_preds) > 0:
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        ece_score = compute_ece(all_preds, all_targets)
    else:
        ece_score = 0.0

    return avg_loss, final_acc, ece_score, branch_accs

def get_args(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0, help="Random seed")

    parser.add_argument('--datadir', default="./data/", help="Data directory")
    parser.add_argument('--logdir', default="./logs/", help='Log directory path')
    parser.add_argument('--log_file_name', default=None, help='log file name')
    parser.add_argument('--log_client_group_lambda', action='store_true',
                        help='Compatibility flag for lambda experiment scripts.')
    parser.add_argument('--device', default='cuda:0', help='The device to run the program')

    parser.add_argument('--num_workers', default=0, type=int, help='the number of workers for each dataloader')

    parser.add_argument('--dataset', default='cifar10', help='dataset used for training', choices=('cifar10', 'cifar100', 'tinyimagenet', 'imagenet100_64'))
    parser.add_argument('--model', default='resnet50', help='neural network used in training', choices=('resnet18', 'resnet18_byot', 'resnet34', 'resnet34_byot', 'resnet50', 'resnet50_byot'))
    parser.add_argument('--group_norm', action='store_true', help='replace batch_norm with group_norm')
    parser.add_argument('--paired_resnet_init', action='store_true',
                        help='Initialize the common ResNet stem/layers/fc identically by name across '
                             'plain FedMLB and BYOT-shaped models for paired method comparisons.')
    parser.add_argument('--paired_execution_rng', action='store_true',
                        help='Reset Python/NumPy/Torch RNGs after method-specific model construction so '
                             'paired methods begin client sampling and dataloader iteration identically.')

    parser.add_argument('--num_groups', type=int, default=8, help='num of groups in group_norm')

    parser.add_argument('--in_channels', type=int, default=3)

    parser.add_argument('--num_classes', type=int, default=100,
                        help='Classifier output dimension; dataset setup may override this value.')

    parser.add_argument('--optimizer', default='sgd', help='the optimizer')

    parser.add_argument('--momentum', type=float, default=0.9, help='momentum for the optimizer')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training')
    parser.add_argument('--test_batch_size', type=int, default=512, help='batch size for validation or test')
    parser.add_argument('--lr', type=float, default=0.1, help='learning rate')
    parser.add_argument('--scheduler', default='round', help='scheduler for rounds [round, linear, cosine]')

    parser.add_argument('--schedule_round', type=int, default=1)

    parser.add_argument('--lr_gamma', type=float, default=0.998)

    parser.add_argument('--eta_min', type=float, default=0.0, help='minimum learning rate for cosine')

    parser.add_argument('--epochs', type=int, default=10, help='number of local epochs')
    parser.add_argument('--reg', type=float, default=1e-3, help="L2 regularization strength")

    parser.add_argument('--partition', default='noniid', help='iid, noniid, noniid-balanced, noniid-grouping')

    parser.add_argument('--group_ratios', nargs='+', type=float, default=[0.2, 0.5, 0.3], help='Ratios for Group A, B, C')
    parser.add_argument('--group_betas', nargs='+', type=float, default=[5.0, 0.5, 0.1], help='Betas for Group A, B, C')

    parser.add_argument('--alg', default='fedavg', help='communication strategy: fedavg/fedprox/...', choices=('fedavg', 'fedbyot', 'fedlc', 'fedprox', 'moon', 'scaffold'))
    parser.add_argument('--round', type=int, default=500, help='number of maximum communication round')
    parser.add_argument(
        '--resume_global_ckpt', default='',
        help=(
            'Resume the aggregated global model from a round checkpoint and '
            'continue until --round. Intended for controlled checkpoint '
            'rollouts; the checkpoint must contain completed_rounds.'
        ),
    )
    parser.add_argument(
        '--resume_restore_rng', action='store_true',
        help=(
            'Restore Python/NumPy/PyTorch RNG states saved in '
            '--resume_global_ckpt. This keeps future clients, data order, and '
            'augmentations paired across rollout arms.'
        ),
    )
    parser.add_argument('--n_clients', type=int, default=100, help='number of workers in a distributed cluster')

    parser.add_argument(
        '--client_samples_per_client', type=int, default=0,
        help=(
            'After the ordinary client partition is created, retain this many '
            'samples in every client using deterministic nested prefixes. '
            'Zero keeps each full client pool.'
        ),
    )
    parser.add_argument(
        '--local_steps_per_round', type=int, default=0,
        help=(
            'FedAvg-only diagnostic override: use exactly this many optimizer '
            'steps per selected client and round, cycling its dataloader as '
            'needed. Zero uses --epochs.'
        ),
    )
    parser.add_argument('--beta', type=float, default=0.3, help='The parameter for the dirichlet distribution for data partitioning')

    parser.add_argument(
        '--min_require_size', type=int, default=64,
        help=(
            'Minimum client sample count accepted by non-IID Dirichlet '
            'partitioning. The partition is redrawn until every client meets '
            'this value; failed draws are never repaired by redistribution.'
        ),
    )
    parser.add_argument(
        '--partition_max_attempts', type=int, default=2000,
        help=(
            'Maximum redraw attempts for non-IID Dirichlet partitioning. '
            'Increase only for unusually restrictive combinations such as '
            'CIFAR-10 beta=0.1 with --min_require_size 64.'
        ),
    )

    parser.add_argument('--unavailability', default='stationary', help='stationary, non-stationary, non-stationary-failure')

    parser.add_argument('--sample_fraction', type=float, default=0.1, help='how many clients are sampled in each round')

    parser.add_argument(
        '--sequential_client_execution', action='store_true',
        help='Keep selected client models on CPU and move them to the training device one at a time. '
             'This is required for memory-safe full participation with many clients.',
    )
    parser.add_argument(
        '--transient_client_models', action='store_true',
        help=(
            'Allocate local models only for clients selected in the current round, '
            'then release them after aggregation. This is mathematically equivalent '
            'for FedAvg/FedBYOT runs that reset every selected client from the global '
            'model, but is incompatible with MOON and final local-client checkpoints.'
        ),
    )
    parser.add_argument(
        '--client_keep_last_batch', action='store_true',
        help='Use incomplete final client batches instead of dropping them. '
             'Useful for exact full-data client-count controls.',
    )
    parser.add_argument('--time', type=int, default=0)
    parser.add_argument('--no_init', action='store_true', help='Kaiming init is not performed')

    parser.add_argument('--init', default='normal', help='normal, kaiming_uniform, kaiming_orthogonal, orthogonal')

    parser.add_argument('--fan', default='fan_out')

    parser.add_argument('--linit', action='store_true')

    parser.add_argument('--fedrs_alpha', type=float, default=0.5, help='FedRS scaling alpha for missing classes')

    parser.add_argument('--calibration_temp', type=float, default=1.0, help='FedLC margin calibration temperature')
    parser.add_argument(
        '--use_fedlc', action='store_true',
        help=(
            'Apply the FedLC client-frequency logit margin inside the canonical '
            'FedBYOT objective. The adaptive reliability/JS proxies continue to '
            'use native logits; the margin is applied to final CE and KD logits.'
        ),
    )

    parser.add_argument(
        '--use_fedgkd', action='store_true',
        help=(
            'Add official-style FedGKD final-logit distillation from the '
            'parameter-averaged historical global-model buffer. This is '
            'separate from the local-final-to-branch BYOT objective.'
        ),
    )
    parser.add_argument(
        '--fedgkd_distillation_coefficient', type=float, default=0.1,
        help=(
            'Multiplier on the mean FedGKD KL term. This is gamma/2 in the '
            'paper objective, so 0.1 corresponds to paper gamma=0.2.'
        ),
    )
    parser.add_argument(
        '--fedgkd_buffer_length', type=int, default=5,
        help='Number of aggregated global models retained by FedGKD (official M=5).',
    )
    parser.add_argument(
        '--fedgkd_temperature', type=float, default=1.0,
        help='Temperature of FedGKD final-logit KL distillation.',
    )
    parser.add_argument(
        '--fedgkd_uniform_aggregation', action='store_true',
        help=(
            'Use the public repository\'s participating-client uniform '
            'aggregation. By default FedGKD uses the same fed_avg_freqs as '
            'the other main-table rows (normalized processed local batches, '
            'i.e. processed-sample weighting with the common batch size).'
        ),
    )
    parser.add_argument(
        '--fedgkd_skip_first_round_kd', action='store_true',
        help=(
            'Match the public worker code by omitting FedGKD in communication '
            'round 1. By default the initial global model w0 is inserted into '
            'the buffer and used as the first-round teacher, following the '
            'paper algorithm.'
        ),
    )

    parser.add_argument('--mu', type=float, default=1.0, help='the mu parameter for fedprox, moon, or fedrcl')
    parser.add_argument('--temperature', type=float, default=0.5, help='the temperature parameter for contrastive loss')

    parser.add_argument('--server_momentum', type=float, default=0, help='the server momentum (FedAvgM)')

    parser.add_argument('--server_momentum_second', type=float, default=0, help='the server momentum (FedAG, FedAdam)')
    parser.add_argument('--tau_optim', type=float, default=0.001, help='the server momentum (FedAG, FedAdam)')
    parser.add_argument('--server_lr', type=float, default=1)

    parser.add_argument('--feddecorr', action='store_true')
    parser.add_argument('--feddecorr_coef', type=float, default=0.1)

    parser.add_argument('--fedmlb_main_ce_weight', type=float, default=1.0,
                        help='FedMLB weight for the ordinary all-local final CE loss.')
    parser.add_argument('--fedmlb_hybrid_ce_weight', type=float, default=1.0,
                        help='FedMLB weight for the mean hybrid-path CE loss.')
    parser.add_argument('--fedmlb_hybrid_kd_weight', type=float, default=1.0,
                        help='FedMLB weight for the mean hybrid-to-local KL loss.')
    parser.add_argument('--fedmlb_temperature', type=float, default=1.0,
                        help='Temperature in the FedMLB hybrid/local KL term.')
    parser.add_argument('--fedmlb_select_level', type=int, default=-1,
                        help='Use one FedMLB hybrid level in [0,4]; -1 uses all five levels.')
    parser.add_argument('--fedmlb_grad_clip', type=float, default=10.0,
                        help='FedMLB local gradient-norm clipping threshold; <=0 disables clipping.')

    parser.add_argument('--tau_rcl', default=0.05, type=float)
    parser.add_argument('--threshold_rcl', default=0.7, type=float)
    parser.add_argument('--beta_rcl', default=1, type=float)

    parser.add_argument('--rho', default=0.5, type=float)
    parser.add_argument('--adaptive', help='adaptive rho', action='store_true')

    parser.add_argument('--lambda_acg', type=float, default=0.85, help='lookahead gradient coefficient')
    parser.add_argument('--beta_acg', type=float, default=0.01)

    parser.add_argument('--eps_exp', type=float, default=0.1)

    parser.add_argument('--lora_r', type=int, default=8, help='Rank for LoRA')
    parser.add_argument('--lora_alpha', type=int, default=16, help='Alpha for LoRA')

    parser.add_argument(
        '--fedacl_alpha', type=float, default=0.7,
        help=(
            'CE coefficient for the FedACL local self-distillation baseline. '
            'The branch-KD coefficient is exactly 1-alpha.'
        ),
    )
    parser.add_argument(
        '--fedacl_temperature', type=float, default=1.0,
        help='Temperature used by the detached final-to-branch FedACL KD term.',
    )
    parser.add_argument(
        '--fedacl_branch_loss_reduction', default='sum',
        choices=['sum', 'mean'],
        help='Reduction over the three FedACL auxiliary-branch KD losses.',
    )

    parser.add_argument('--byot_alpha', type=float, default=0.15, help='Weight for KD Loss in BYOT')
    parser.add_argument('--byot_branch_alphas', type=str, default='',
                        help='Optional comma-separated KD weights for BYOT branches B1,B2,B3. '
                             'Example: "1.0,0.7,0.5". Overrides --byot_alpha inside fedbyot.')
    parser.add_argument('--byot_active_branches', type=str, default='1,2,3',
                        help='Comma-separated BYOT branches whose CE/KD/feature losses are used. '
                             'Use 1-based branch ids, e.g. "3", "2,3", or "1,2,3".')
    parser.add_argument('--byot_branch_loss_reduction', default='sum',
                        choices=['sum', 'mean'],
                        help='How active BYOT branch losses are reduced. '
                             'sum preserves the original behavior; mean divides by the number of active branches.')
    parser.add_argument(
        '--byot_branch_loss_scale', type=float, default=1.0,
        help=(
            'Global multiplier applied after reducing the active branch losses. '
            'The default 1.0 preserves ordinary training; controlled rollout '
            'analyses can use values such as 2/3 for a matched nominal budget.'
        ),
    )
    parser.add_argument('--byot_branch_objective', default='blend',
                        choices=['blend', 'ce_only', 'kd_only', 'feature_only', 'fedacl_local'],
                        help='BYOT branch objective. blend uses (1-alpha)*CE + alpha*KD; '
                             'ce_only removes branch KD and uses alpha as an unrestricted branch-CE coefficient; '
                             'kd_only removes branch CE and uses alpha as an unrestricted KD coefficient; '
                             'feature_only retains only feature imitation in branches; '
                             'fedacl_local uses the FedACL local loss with FedAvg communication.')
    parser.add_argument('--byot_blend_kd_adaptive', action='store_true',
                        help='In BYOT blend mode, apply r-prime times branch JS to KD only. '
                             'Keep the original (1 - byot_alpha) branch CE coefficient.')
    parser.add_argument('--fedacl_local_adaptive', action='store_true',
                        help='For fedacl_local, change only branch KD weights to alpha times r-prime times JS.')
    parser.add_argument(
        '--byot_teacher_source', default='local', choices=['local', 'global'],
        help=(
            'Teacher used by BYOT branch KD and its reliability/skew/branch-need '
            'proxies. local uses the concurrently trained local final classifier; '
            'global uses the frozen round-start global final classifier. Feature '
            'imitation remains local-final-to-local-branch in both modes.'
        ),
    )
    parser.add_argument(
        '--byot_proxy_teacher_source', default='same',
        choices=['same', 'local', 'global'],
        help=(
            'Teacher used only by adaptive reliability/skew/branch-need proxies. '
            'same preserves the historical behavior by following '
            '--byot_teacher_source; local/global permit analysis-only separation '
            'of the KD target source from the adaptive gates.'
        ),
    )
    parser.add_argument('--byot_branch_ce_label_smoothing', type=float, default=0.0,
                        help='Label-smoothing epsilon applied only to branch CE; the final teacher CE remains hard-label CE.')
    parser.add_argument('--byot_branch_ce_weight', type=float, default=1.0,
                        help='Multiplicative coefficient applied only to branch CE; teacher CE is unchanged.')
    parser.add_argument('--byot_branch_kd_filter', default='none',
                        choices=['none', 'teacher_correct', 'teacher_correct_confident'],
                        help='Optional target-quality ablation for branch KD. teacher_correct keeps only samples '
                             'whose detached teacher prediction matches the label; teacher_correct_confident also '
                             'requires teacher confidence >= --byot_branch_kd_conf_threshold.')
    parser.add_argument('--byot_branch_kd_target_mode', default='full_teacher',
                        choices=['full_teacher', 'teacher_mass_uniform', 'teacher_mass_uniform_batchmean'],
                        help='Branch-KD target construction. full_teacher uses the complete teacher distribution; '
                             'teacher_mass_uniform preserves the teacher probability of the true label but spreads '
                             'all remaining probability uniformly over non-target classes; '
                             'teacher_mass_uniform_batchmean additionally replaces per-sample true-label mass '
                             'with its batch mean.')
    parser.add_argument('--byot_branch_kd_teacher_temperature', type=float, default=0.0,
                        help='Optional teacher temperature for branch KD. A non-positive value uses --temperature.')
    parser.add_argument('--byot_branch_kd_student_temperature', type=float, default=0.0,
                        help='Optional student temperature for branch KD. A non-positive value uses --temperature.')
    parser.add_argument('--byot_branch_kd_loss_scale_mode', default='native_t2',
                        choices=['native_t2', 'gradient_prefactor_one', 'no_t2'],
                        help='Branch-KD KL multiplier: native_t2 uses T_student^2; '
                             'gradient_prefactor_one uses T_student; no_t2 is for the FedACL local objective.')
    parser.add_argument('--byot_branch_kd_conf_threshold', type=float, default=0.8,
                        help='Confidence threshold for --byot_branch_kd_filter teacher_correct_confident. '
                             'Confidence is computed from the same temperature-scaled teacher distribution used by KD.')
    parser.add_argument('--byot_branch_gradient_mode', default='attached',
                        choices=['attached', 'detach_shared'],
                        help='Analysis-only intervention for BYOT branches. detach_shared trains branch-private '
                             'modules but blocks every branch-side loss from updating the shared trunk.')
    parser.add_argument('--byot_branch_gate', default='none',
                        choices=['none', 'entropy_3stage', 'entropy_no_off'],
                        help='Client-label-entropy based BYOT branch gate. '
                             'entropy_3stage: off/B1/all, entropy_no_off: B1/all.')
    parser.add_argument('--branch_entropy_off_threshold', type=float, default=0.2,
                        help='Normalized label entropy threshold below which entropy_3stage disables branch losses.')
    parser.add_argument('--branch_entropy_b1_threshold', type=float, default=0.5,
                        help='Normalized label entropy threshold below which branch gate uses B1 only.')
    parser.add_argument('--byot_beta', type=float, default=0.05, help='Weight for Feature Loss in BYOT')
    parser.add_argument('--beta_aware_byot_alpha', action='store_true',
                        help='Scale BYOT KD alpha by global Dirichlet beta for non-IID partitions.')
    parser.add_argument('--alpha_beta_ref', type=float, default=0.5,
                        help='Dirichlet beta where beta-aware alpha reaches the base byot_alpha.')
    parser.add_argument('--adaptive_byot_alpha', action='store_true',
                        help='Scale BYOT KD alpha by each client label entropy.')
    parser.add_argument('--alpha_min_scale', type=float, default=0.2,
                        help='Minimum alpha scale when client label entropy is near zero.')
    parser.add_argument('--alpha_entropy_power', type=float, default=1.0,
                        help='Power applied to normalized label entropy for adaptive alpha.')
    parser.add_argument('--byot_alpha_proxy', default='none',
                        choices=['none', 'teacher_conf', 'teacher_entropy', 'branch_agreement',
                                 'branch_soft_kl', 'branch_js', 'teacher_correctness'],
                        help='Batch-level proxy used to scale BYOT KD alpha.')
    parser.add_argument('--byot_sample_proxy', default='none',
                        choices=['none', 'teacher_conf', 'teacher_entropy', 'teacher_margin',
                                 'teacher_label_prob', 'teacher_label_prob_entropy',
                                 'teacher_label_prob_branch_js', 'teacher_label_prob_entropy_branch_js',
                                 'teacher_correctness', 'branch_agreement', 'branch_soft_kl', 'branch_js'],
                        help='Sample-level reliability proxy used to weight BYOT KD loss.')
    parser.add_argument('--byot_client_proxy', default='none',
                        choices=['none', 'teacher_conf', 'teacher_entropy', 'teacher_margin',
                                 'teacher_label_prob', 'teacher_label_prob_entropy',
                                 'teacher_label_prob_branch_js', 'teacher_label_prob_entropy_branch_js',
                                 'teacher_correctness', 'branch_agreement', 'branch_soft_kl', 'branch_js'],
                        help='Client-level reliability proxy used to choose one BYOT KD alpha per client.')
    parser.add_argument('--byot_client_alpha_min', type=float, default=0.01,
                        help='Minimum client-wise BYOT alpha when --byot_client_proxy is enabled.')
    parser.add_argument('--byot_client_alpha_max', type=float, default=0.30,
                        help='Maximum client-wise BYOT alpha when --byot_client_proxy is enabled.')
    parser.add_argument('--byot_client_alpha_mode', default='map', choices=['map', 'multiply'],
                        help='map: use the client alpha directly; multiply: scale the round-wise lambda by it.')
    parser.add_argument('--byot_client_reliability_power', type=float, default=1.0,
                        help='Power applied to the client reliability proxy before mapping it to lambda.')
    parser.add_argument('--byot_client_reliability_calibration', default='none',
                        choices=['none', 'chance'],
                        help='chance subtracts the label/prediction marginal agreement from '
                             'teacher_label_prob on the same pre-local samples.')
    parser.add_argument('--byot_client_lambda_cutoff', type=float, default=0.0,
                        help='From round 1, zero all branch KD coefficients of a client if their '
                             'post-discrepancy mean is below this value; 0 disables it.')
    parser.add_argument(
        '--byot_reliability_dispersion_mode', default='none',
        choices=['none', 'mean_only', 'mean_dispersion'],
        help=(
            'Prototype client reliability signal. mean_dispersion additionally '
            'multiplies mean reliability by normalized consistency.'
        ),
    )
    parser.add_argument(
        '--byot_supervision_variability_mode', default='none',
        choices=['none', 'reliability_only', 'reliability_variability'],
        help=(
            'Prototype supervision-stability signal. reliability_variability '
            'multiplies mean reliability by relative CE-vs-KD stability.'
        ),
    )
    parser.add_argument(
        '--byot_supervision_variability_temperature', type=float, default=0.0,
        help=(
            'Temperature for KD logit-gradient variability; <=0 reuses the '
            'branch KD student temperature. CE remains native T=1.'
        ),
    )
    parser.add_argument(
        '--byot_kd_snr_mode', default='none',
        choices=['none', 'reliability_only', 'snr_only', 'reliability_snr'],
        help='Pre-local classifier-gradient SNR pilot: multiply warm-up lambda by r, u, or r*u.',
    )
    parser.add_argument('--byot_adaptive_signal_epsilon', type=float, default=1e-12,
                        help='Numerical epsilon for prototype signal ratios.')
    parser.add_argument('--byot_adaptive_signal_csv', type=str, default='',
                        help='Optional client-round CSV for prototype adaptive signals.')
    parser.add_argument('--byot_proxy_temperature', type=float, default=1.0,
                        help='Temperature used only to measure BYOT reliability/skew proxies. '
                             'It is independent of branch-KD and MOON temperatures; 1.0 uses native logits.')
    parser.add_argument(
        '--byot_branch_need_proxy', default='none',
        choices=['none', 'constant', 'js', 'js_client', 'l2', 'advantage', 'combined'],
        help=(
            'Pre-local client-level, branch-specific KD-necessity gate. '
            'constant is a strength-matched non-adaptive control; js uses '
            'one normalized branch-teacher JS gate per branch; js_client '
            'averages the three JS values into one shared client-wise gate; '
            'l2 uses the RMS distance between branch and teacher probabilities divided by sqrt(2); '
            'advantage uses the '
            'positive teacher true-label probability advantage; combined '
            'multiplies both. The gate is applied on top of the existing '
            'teacher-reliability and client-distribution adaptive lambda.'
        ),
    )
    parser.add_argument(
        '--byot_branch_need_gain', type=float, default=1.0,
        help='Non-negative calibration gain applied to a branch-need score before clipping to one.',
    )
    parser.add_argument(
        '--byot_branch_need_min_gate', type=float, default=0.0,
        help='Lower bound in [0,1] for each calibrated branch-need gate.',
    )
    parser.add_argument(
        '--byot_branch_need_temperature', type=float, default=0.0,
        help='Temperature for branch-need measurement; <=0 reuses --byot_proxy_temperature.',
    )
    parser.add_argument('--preserve_byot_proxy_rng', action='store_true',
                        help='Restore dataloader/augmentation RNG state after BYOT reliability proxy passes, '
                             'keeping the subsequent optimizer-batch stream paired with baselines.')
    parser.add_argument('--byot_client_skew_proxy', default='none',
                        choices=['none', 'prediction_entropy', 'prediction_mutual_info', 'prediction_js_global',
                                 'label_entropy', 'label_js_global', 'max_concentration'],
                        help='Client-distribution signal used to scale BYOT lambda.')
    parser.add_argument('--byot_log_prediction_entropy_components', action='store_true',
                        help='For prediction-entropy skew proxies, log marginal entropy b, mean sample entropy u, '
                             'and their difference d=b-u for every selected client.')
    parser.add_argument('--byot_client_skew_power', type=float, default=1.0,
                        help='Power p applied to the client skew reliability b before lambda scaling.')
    parser.add_argument('--byot_client_skew_min_scale', type=float, default=0.0,
                        help='Lower bound for the client skew lambda scale.')
    parser.add_argument('--byot_client_skew_max_scale', type=float, default=10.0,
                        help='Upper bound for the client skew lambda scale.')
    parser.add_argument('--byot_client_skew_correction_mode', default='multiply',
                        choices=['multiply', 'normalize', 'residual', 'soft_relax'],
                        help='How client skew reliability is converted to a lambda scale.')
    parser.add_argument('--byot_client_skew_norm_value', type=float, default=1.0,
                        help='Normalization constant for --byot_client_skew_correction_mode normalize.')
    parser.add_argument('--byot_client_skew_center', type=float, default=1.0,
                        help='Center value for --byot_client_skew_correction_mode residual.')
    parser.add_argument('--byot_client_skew_gamma', type=float, default=1.0,
                        help='Residual strength for --byot_client_skew_correction_mode residual.')
    parser.add_argument('--byot_client_skew_soft_tau', type=float, default=0.80,
                        help='Reliability threshold where soft_relax starts removing the skew penalty.')
    parser.add_argument('--byot_client_skew_soft_temperature', type=float, default=0.05,
                        help='Transition temperature for --byot_client_skew_correction_mode soft_relax.')
    parser.add_argument('--byot_client_skew_label_smoothing', type=float, default=0.0,
                        help='Additive class-count smoothing for label-based client skew proxies.')
    parser.add_argument('--byot_lambda_gate_mode', default='none', choices=['none', 'hard', 'soft'],
                        help='Optional gate between sample-wise and client-wise BYOT lambda.')
    parser.add_argument('--byot_lambda_gate_scope', default='client', choices=['client', 'round'],
                        help='Use an individual-client or round-level skew signal for the lambda gate.')
    parser.add_argument('--byot_lambda_gate_tau', type=float, default=0.75,
                        help='Skew-reliability threshold for the lambda gate.')
    parser.add_argument('--byot_lambda_gate_temperature', type=float, default=0.05,
                        help='Transition temperature for a soft lambda gate.')
    parser.add_argument('--byot_lambda_gate_warmup', type=int, default=0,
                        help='Optional rounds over which to ramp the lambda gate from zero.')
    parser.add_argument('--byot_round_lambda_schedule', default='none',
                        choices=['none', 'linear', 'cosine'],
                        help='Round-wise schedule for BYOT alpha/lambda. '
                             'Useful with --byot_branch_objective kd_only, where byot_alpha is lambda_max.')
    parser.add_argument('--byot_round_lambda_min', type=float, default=0.0,
                        help='Minimum round-wise BYOT alpha/lambda at the beginning of training.')
    parser.add_argument('--byot_round_lambda_warmup', type=int, default=0,
                        help='Number of communication rounds used to ramp BYOT alpha/lambda from min to max. '
                             'If 0, args.round is used.')

    parser.add_argument('--warmup_rounds', type=int, default=0, help='Number of rounds for warmup (Teacher only training)')
    parser.add_argument('--amp', action='store_true', help='Use PyTorch AMP (mixed precision)')

    parser.add_argument('--kd_conf_threshold', type=float, default=0.0,
                    help='Selective KD: keep samples with teacher confidence >= threshold (0 disables)')
    parser.add_argument('--kd_min_keep_ratio', type=float, default=0.0,
                        help='Selective KD fallback: if none kept, keep top-k ratio (0 disables)')

    parser.add_argument('--use_ema_teacher', action='store_true', help='Maintain EMA of global model and save it')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='EMA decay for server teacher')
    parser.add_argument('--save_best_ckpt', action='store_true', help='Save best checkpoint (global + ema if enabled)')
    parser.add_argument('--save_final_ckpt', action='store_true',
                        help='Save the final global-model checkpoint after the last communication round.')
    parser.add_argument(
        '--save_global_ckpt_rounds', default='',
        help='Comma-separated completed-round counts at which to save the global model. '
             'For example, 0,10,50,100 saves initialization and the models after '
             '10, 50, and 100 aggregations.',
    )
    parser.add_argument(
        '--save_final_client_ckpts', action='store_true',
        help='Save a deterministic subset of post-local client models from the final round for offline probes.',
    )
    parser.add_argument(
        '--final_client_ckpt_count', type=int, default=10,
        help='Maximum number of final post-local client checkpoints to save.',
    )
    parser.add_argument('--ckpt_dir', default=None, help='Checkpoint directory (default: logdir)')
    parser.add_argument(
        '--best_by_ema',
        action='store_true',
        help='If set, use EMA test accuracy as the metric for best/acc curves (requires --use_ema_teacher).'
    )

    parser.add_argument('--use_sd', action='store_true', help='Combine Self-Distillation with the selected algorithm')

    parser.add_argument('--train_file', type=str, default='train',
                        help='python file name for training (e.g., train, train_feat)')

    parser.add_argument('--use_adaptive', action='store_true', help='Use Truth-based Adaptive KD (Correctness Gating)')
    parser.add_argument('--use_orthogonal', action='store_true', help='Use Orthogonal Feature Loss instead of MSE')

    parser.add_argument('--use_ensemble', action='store_true', help='Use Ensemble of all branches for prediction')
    parser.add_argument('--use_cosine', action='store_true', help='Use Cosine Similarity for Feature Distillation instead of MSE')

    parser.add_argument('--use_norm_agg', action='store_true', help='Use norm-based class-wise aggregation')

    parser.add_argument('--tau', type=float, default=1.0, help='tau for logit adjustment')
    parser.add_argument('--alpha_t', type=float, default=2.0, help='sensitivity for dynamic temperature')
    parser.add_argument('--gamma', type=float, default=2.0, help='gamma for focal loss')

    parser.add_argument('--use_fedprox', action='store_true', help='BYOT 학습 시 FedProx 근접항 추가')
    parser.add_argument('--use_moon', action='store_true', help='BYOT 학습 시 MOON 대조 학습 추가')
    parser.add_argument('--use_scaffold', action='store_true', help='BYOT 학습 시 SCAFFOLD 추가'
)
    parser.add_argument('--use_fedrcl', action='store_true', help='BYOT 학습 시 FedRCL 추가')
    parser.add_argument('--log_client_drift', action='store_true',
                        help='Log client update drift before aggregation.')
    parser.add_argument('--log_layerwise_client_update_drift', action='store_true',
                        help='Also log pre-aggregation client update drift separately for trunk blocks, '
                             'branch-private modules, and the teacher head.')
    parser.add_argument('--drift_log_interval', type=int, default=1,
                        help='Log client drift every N rounds when --log_client_drift is enabled.')
    parser.add_argument(
        '--log_update_step_size', action='store_true',
        help=(
            'Record every local optimizer-step displacement. Stores the '
            'FedPart-style sum of per-tensor L2 norms plus conventional L2, '
            'relative L2, gradient L2, and per-block controls.'
        ),
    )
    parser.add_argument(
        '--log_update_step_common_ce', action='store_true',
        help=(
            'With --log_update_step_size, additionally measure the shared '
            'Final-CE gradient at every local state. This common-objective '
            'control separates layer compatibility from KD loss scaling.'
        ),
    )
    parser.add_argument('--log_gradient_probe', action='store_true',
                        help='Probe CE/KD/combined gradient dissimilarity before local training.')
    parser.add_argument('--gradient_probe_interval', type=int, default=50,
                        help='Probe gradient dissimilarity every N rounds when --log_gradient_probe is enabled.')
    parser.add_argument('--gradient_probe_batches', type=int, default=1,
                        help='Number of local batches per sampled client used for gradient probing.')
    parser.add_argument('--log_branch_gradient_alignment', action='store_true',
                        help='Probe cosine/norm-ratio between branch CE and teacher CE gradients on shared prefixes.')
    parser.add_argument('--branch_gradient_probe_interval', type=int, default=50,
                        help='Probe branch-to-teacher CE gradient alignment every N rounds when enabled.')
    parser.add_argument('--branch_gradient_probe_batches', type=int, default=1,
                        help='Number of local batches per client used for branch-to-teacher gradient probing.')
    parser.add_argument('--log_branch_shared_gradient_dispersion', action='store_true',
                        help='Log client dispersion of branch CE/KD gradients restricted to the shared trunk.')
    parser.add_argument('--branch_shared_gradient_probe_interval', type=int, default=50,
                        help='Round interval for --log_branch_shared_gradient_dispersion.')
    parser.add_argument('--branch_shared_gradient_probe_batches', type=int, default=1,
                        help='Local batches per selected client for shared-trunk branch-gradient dispersion.')
    parser.add_argument(
        '--log_postlocal_branch_distribution_stats', action='store_true',
        help=(
            'After local training and before aggregation, evaluate every selected '
            'BYOT client model on a shared class-balanced official-test reference set.'
        ),
    )
    parser.add_argument(
        '--postlocal_ref_probe_rounds', default='',
        help=(
            'Optional comma-separated one-based completed rounds for the post-local '
            'reference probe; overrides --postlocal_ref_probe_interval.'
        ),
    )
    parser.add_argument(
        '--postlocal_ref_probe_interval', type=int, default=0,
        help='Fallback completed-round interval for the post-local reference probe.',
    )
    parser.add_argument(
        '--postlocal_ref_samples_per_class', type=int, default=8,
        help='Fixed official-test reference samples retained per class.',
    )
    parser.add_argument(
        '--save_postlocal_full_logits', action='store_true',
        help='Save float16 logits for every selected client/head/reference sample.',
    )
    parser.add_argument(
        '--train_branch_freq_low_ratio', type=float, default=0.5,
        help='A local class-count/expected-count ratio below this is rare (low).',
    )
    parser.add_argument(
        '--train_branch_freq_high_ratio', type=float, default=1.5,
        help='A local class-count/expected-count ratio above this is frequent (high).',
    )
    parser.add_argument('--log_post_aggregation_representation', action='store_true',
                        help='Log common-reference representation change caused by each sampled FedAvg aggregation.')
    parser.add_argument('--representation_probe_interval', type=int, default=50,
                        help='Round interval for --log_post_aggregation_representation.')
    parser.add_argument('--representation_probe_batches', type=int, default=8,
                        help='Fixed test batches used before and after aggregation for representation geometry.')
    parser.add_argument('--analyze_kd_signal', action='store_true',
                        help='Measure teacher bias and KD signal/noise before local updates.')
    parser.add_argument('--kd_signal_probe_rounds', default='50,250,500')
    parser.add_argument('--kd_signal_probe_clients', type=int, default=20)
    parser.add_argument('--kd_signal_probe_batch_size', type=int, default=128)
    parser.add_argument('--kd_signal_probe_sample_sizes', default='32,64,128')
    parser.add_argument('--kd_signal_probe_repeats', type=int, default=32)
    parser.add_argument('--kd_signal_utility_val_per_class', type=int, default=0,
                        help='Enable paired CE vs CE+KD local updates on probe rounds; '
                             'reserve this many validation examples per class from official train.')
    parser.add_argument('--kd_signal_utility_val_seed', type=int, default=7319,
                        help='Fixed held-out split seed, independent of training and partition seeds.')
    parser.add_argument('--log_postlocal_feature_geometry', action='store_true',
                        help='Measure client-internal raw-trunk W/B geometry after local training and before aggregation.')
    parser.add_argument('--postlocal_geometry_interval', type=int, default=5,
                        help='Measure post-local feature geometry every N rounds (the final round is always included).')
    parser.add_argument('--postlocal_geometry_client_count', type=int, default=0,
                        help='Maximum participating clients measured at each geometry round; 0 measures all.')
    parser.add_argument('--postlocal_geometry_reference_batches', type=int, default=0,
                        help='Official test batches per measurement; 0 uses the full test set.')
    parser.add_argument('--log_postlocal_logit_geometry', action='store_true',
                        help='Fit round-start frozen linear probes and measure post-local cross-depth logits.')
    parser.add_argument('--postlocal_logit_probe_epochs', type=int, default=30,
                        help='Linear-probe epochs at each measured round.')
    parser.add_argument('--postlocal_logit_probe_lr', type=float, default=0.1,
                        help='Learning rate for round-wise analysis-only linear probes.')
    parser.add_argument('--postlocal_logit_probe_weight_decay', type=float, default=5e-4,
                        help='Weight decay for round-wise analysis-only linear probes.')
    parser.add_argument('--postlocal_logit_probe_batch_size', type=int, default=512,
                        help='Batch size for probe feature extraction and linear-head fitting.')
    parser.add_argument('--postlocal_logit_probe_samples_per_class', type=int, default=500,
                        help='Augmentation-free train samples/class for fitting probes; 0 uses all.')

    parser.add_argument('--min_threshold', type=float, default=0.8, help='시작 임계값 (Dynamic Threshold용)')
    parser.add_argument('--warmup_epochs', type=int, default=1, help='전체 데이터를 학습할 워밍업 에폭 수')

    parser.add_argument('--partition_groups', type=int, default=8, help='Number of groups for noniid_grouping')
    parser.add_argument('--imbalance_factor', type=float, default=100.0, help='Imbalance factor for noniid_longtail')
    parser.add_argument('--cifar100_class_count', type=int, default=0,
                        help='For the controlled CIFAR-100 class-count study, use a deterministic nested subset '
                             'of this many classes (0 keeps all 100 classes).')
    parser.add_argument('--cifar100_subset_seed', type=int, default=0,
                        help='Seed defining the nested CIFAR-100 class subset used with --cifar100_class_count.')

    parser.add_argument("--byot_oracle_weight", choices=("none", "exact", "lower_bound"), default="none")
    parser.add_argument("--byot_oracle_reference_ckpt", default="")
    parser.add_argument("--save_checkpoint_client_indices", action="store_true",
                        help="Include the actual client partition in saved round checkpoints.")
    args = parser.parse_args(argv)
    if args.byot_branch_objective == 'fedacl_local' or args.fedacl_local_adaptive:
        try:
            fedacl.validate_fedavg_local(args)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.byot_branch_kd_loss_scale_mode == 'no_t2':
        parser.error("--byot_branch_kd_loss_scale_mode no_t2 is only supported with fedacl_local")
    if args.byot_oracle_weight != "none" or args.byot_oracle_reference_ckpt:
        from kd_oracle import validate_training_args
        try:
            validate_training_args(args)
        except ValueError as exc:
            parser.error(str(exc))
    if args.byot_blend_kd_adaptive:
        blend_protocol = {
            'alg': 'fedbyot', 'byot_branch_objective': 'blend',
            'byot_client_proxy': 'teacher_label_prob',
            'byot_client_reliability_calibration': 'chance',
            'byot_client_alpha_mode': 'multiply', 'byot_client_alpha_min': 0.0,
            'byot_client_alpha_max': 1.0, 'byot_client_reliability_power': 1.0,
            'byot_proxy_temperature': 1.0, 'byot_branch_need_proxy': 'js',
            'byot_branch_need_temperature': 1.0, 'byot_branch_need_gain': 1.0,
            'byot_branch_need_min_gate': 0.0, 'byot_round_lambda_schedule': 'none',
            'byot_round_lambda_warmup': 0, 'byot_client_lambda_cutoff': 0.0,
            'adaptive_byot_alpha': False, 'beta_aware_byot_alpha': False,
            'byot_branch_alphas': '', 'byot_active_branches': '1,2,3', 'byot_branch_gate': 'none',
            'byot_alpha_proxy': 'none', 'byot_sample_proxy': 'none',
            'byot_client_skew_proxy': 'none',
            'byot_lambda_gate_mode': 'none', 'preserve_byot_proxy_rng': True,
        }
        conflicts = [f'--{name} must be {value!r}' for name, value in blend_protocol.items()
                     if getattr(args, name) != value]
        if not 0.0 <= args.byot_alpha <= 1.0:
            conflicts.append('--byot_alpha must be in [0, 1]')
        if conflicts:
            parser.error('--byot_blend_kd_adaptive: ' + '; '.join(conflicts))
    if args.byot_client_reliability_calibration == 'chance':
        if args.byot_client_proxy != 'teacher_label_prob':
            parser.error("Chance reliability requires --byot_client_proxy teacher_label_prob.")
        if any(mode != 'none' for mode in (
            args.byot_reliability_dispersion_mode, args.byot_supervision_variability_mode, args.byot_kd_snr_mode,
        )):
            parser.error("Chance reliability cannot be combined with prototype adaptive signals.")
    if not 0.0 <= args.byot_client_lambda_cutoff <= 1.0:
        parser.error("--byot_client_lambda_cutoff must be finite and in [0, 1].")
    if args.byot_client_lambda_cutoff > 0.0 and not (
        args.alg == 'fedbyot'
        and args.byot_branch_objective == 'kd_only'
        and args.byot_round_lambda_schedule == 'none'
        and args.byot_round_lambda_warmup == 0
        and args.byot_client_proxy == 'teacher_label_prob'
        and args.byot_client_reliability_calibration in {'none', 'chance'}
        and args.byot_client_skew_proxy == 'none'
        and args.byot_branch_need_proxy in {'none', 'js_client', 'js'}
        and args.byot_alpha_proxy == args.byot_sample_proxy == getattr(args, 'byot_class_proxy', 'none') == 'none'
        and args.byot_reliability_dispersion_mode == args.byot_supervision_variability_mode == args.byot_kd_snr_mode == 'none'
    ):
        parser.error("Client lambda cutoff requires KD-only FedBYOT, no warm-up or skew, "
                     "raw or chance-corrected teacher-label reliability, optional JS, and no other adaptive proxies.")
    return args

def main():

    args = get_args()
    if args.kd_signal_utility_val_per_class < 0:
        raise ValueError("--kd_signal_utility_val_per_class cannot be negative.")
    if args.kd_signal_utility_val_per_class:
        if not args.analyze_kd_signal or args.dataset not in {"cifar100", "tinyimagenet"} or args.alg != "fedbyot":
            raise ValueError("Paired KD utility requires --analyze_kd_signal on CIFAR-100 or TinyImageNet Fixed KD.")
        if args.resume_global_ckpt:
            raise ValueError("Paired KD utility requires starting with the held-out split, not a resume checkpoint.")
        if args.kd_signal_utility_val_seed < 0:
            raise ValueError("--kd_signal_utility_val_seed cannot be negative.")

    use_scaffold = (
        args.alg == 'scaffold'
        or getattr(args, 'use_scaffold', False)
    )

    if getattr(args, 'use_scaffold', False) and args.alg != 'fedbyot':
        raise ValueError(
            "--use_scaffold is only supported with --alg fedbyot. "
            "For plain SCAFFOLD, use --alg scaffold."
        )

    if use_scaffold and getattr(args, 'use_norm_agg', False):
        raise ValueError(
            "SCAFFOLD cannot be combined with --use_norm_agg."
        )

    if use_scaffold and args.optimizer.lower() != 'sgd':
        raise ValueError(
            "SCAFFOLD requires --optimizer sgd."
        )

    if use_scaffold and float(getattr(args, 'server_momentum', 0.0)) != 0.0:
        raise ValueError(
            "SCAFFOLD requires --server_momentum 0."
        )

    if use_scaffold and float(getattr(args, 'momentum', 0.0)) != 0.0:
        raise ValueError(
            "SCAFFOLD requires --momentum 0."
        )

    if getattr(args, 'use_fedgkd', False):
        if args.alg not in {'fedavg', 'fedbyot'}:
            raise ValueError(
                '--use_fedgkd is supported with --alg fedavg (FedGKD Plain) '
                'or --alg fedbyot (FedGKD + Fixed/Adaptive branch KD).'
            )
        if float(args.fedgkd_distillation_coefficient) < 0.0:
            raise ValueError(
                '--fedgkd_distillation_coefficient must be non-negative.'
            )
        if int(args.fedgkd_buffer_length) < 1:
            raise ValueError('--fedgkd_buffer_length must be at least 1.')
        if float(args.fedgkd_temperature) <= 0.0:
            raise ValueError('--fedgkd_temperature must be positive.')

    dispersion_mode = str(getattr(args, 'byot_reliability_dispersion_mode', 'none'))
    variability_mode = str(getattr(args, 'byot_supervision_variability_mode', 'none'))
    snr_enabled = args.byot_kd_snr_mode != 'none'
    enabled_prototypes = sum(mode != 'none' for mode in
                             (dispersion_mode, variability_mode, args.byot_kd_snr_mode))
    if enabled_prototypes > 1:
        raise ValueError(
            'Reliability dispersion, supervision variability, and KD SNR are mutually exclusive.'
        )
    if enabled_prototypes:
        if args.alg != 'fedbyot':
            raise ValueError('Prototype adaptive signals require --alg fedbyot.')
        incompatible = {
            '--byot_client_proxy': getattr(args, 'byot_client_proxy', 'none'),
            '--byot_client_skew_proxy': getattr(args, 'byot_client_skew_proxy', 'none'),
            '--byot_branch_need_proxy': getattr(args, 'byot_branch_need_proxy', 'none'),
            '--byot_alpha_proxy': getattr(args, 'byot_alpha_proxy', 'none'),
            '--byot_sample_proxy': getattr(args, 'byot_sample_proxy', 'none'),
        }
        enabled = [name for name, value in incompatible.items() if value != 'none']
        if enabled:
            raise ValueError(
                'Prototype adaptive signals replace existing adaptive gates; disable: '
                + ', '.join(enabled)
            )
        if not math.isfinite(args.byot_adaptive_signal_epsilon) or args.byot_adaptive_signal_epsilon <= 0:
            raise ValueError('--byot_adaptive_signal_epsilon must be finite and positive.')
    if snr_enabled:
        from kd_signal_probe import validate_kd_snr_args

        validate_kd_snr_args(args)

    if args.time > 0:
        time.sleep(args.time)
    device = torch.device(args.device)
    logger, log_file_name = init_logger(args)

    init_seed(args)
    if args.byot_oracle_weight != "none":
        from kd_oracle import load_reference
        args._byot_oracle_reference = load_reference(args.byot_oracle_reference_ckpt, device)
        logger.info("Oracle reference frozen for weighting only: %s", args.byot_oracle_reference_ckpt)

    try:
        train_module = importlib.import_module(args.train_file)
        logger.info(f"Loaded training module: {args.train_file}.py")
    except ImportError as exc:
        raise RuntimeError(f"Could not import training module {args.train_file!r}.") from exc

    best_accuracy = 0.0

    global_train_dataset, global_val_dataset, global_test_dataset = get_global_dataset(args)

    kd_utility_validation = None
    if args.kd_signal_utility_val_per_class:
        from kd_signal_probe import split_utility_validation

        global_train_dataset, kd_utility_validation = split_utility_validation(
            global_train_dataset, global_test_dataset.transform,
            args.kd_signal_utility_val_per_class, args.kd_signal_utility_val_seed,
        )
        logger.info(f"KD utility holdout: {len(kd_utility_validation)} official-train samples "
                    f"excluded before partition; {len(global_train_dataset)} private samples.")

    client_data_map = partition_data(global_train_dataset, args, logger)

    client_subset_provenance = {}
    if int(getattr(args, 'client_samples_per_client', 0)) > 0:
        client_data_map, client_subset_provenance = _limit_client_data_map(
            client_data_map,
            int(args.client_samples_per_client),
            int(args.seed),
        )
        args.client_subset_provenance = client_subset_provenance
        logger.info(
            'Applied deterministic nested client-data limit: '
            f'n={args.client_samples_per_client}, clients={args.n_clients}, '
            f'total_unique={sum(len(indices) for indices in client_data_map.values())}'
        )

    client_datasets = get_client_datasets(global_train_dataset, client_data_map, args)

    client_dataloaders = get_client_dataloaders(client_datasets, args)

    global_train_dataloader, global_val_dataloader, global_test_dataloader = get_global_dataloader(global_train_dataset, global_val_dataset, global_test_dataset, args)

    if args.dataset == 'tinyimagenet':
        args.num_classes = 200
    elif args.dataset == 'cifar100':
        requested_class_count = int(getattr(args, 'cifar100_class_count', 0))
        args.num_classes = requested_class_count if requested_class_count > 0 else 100
    elif args.dataset == 'emnist':
        args.num_classes = 47
        args.in_channels = 1
    elif args.dataset == 'cifar10':
        args.num_classes = 10

    print(f"🔥 [Auto Setup] Dataset: {args.dataset} | Classes: {args.num_classes} | Channels: {args.in_channels}")

    global_targets = _extract_dataset_targets(global_train_dataset)
    if global_targets is not None:
        if isinstance(global_targets, torch.Tensor):
            global_targets = global_targets.detach().cpu().numpy()
        global_targets = np.asarray(global_targets, dtype=np.int64).reshape(-1)
        global_counts = np.bincount(global_targets, minlength=args.num_classes).astype(np.float64)
        if float(global_counts.sum()) > 0.0:
            args.byot_client_skew_global_label_probs = (global_counts / global_counts.sum()).tolist()

    postlocal_logit_probe_loader = None
    postlocal_logit_probe_samples = 0
    if getattr(args, "log_postlocal_logit_geometry", False):
        postlocal_logit_probe_loader, postlocal_logit_probe_samples = (
            build_postlocal_logit_probe_loader(
                global_train_dataset, global_test_dataset, args, device
            )
        )
        logger.info(
            "Prepared augmentation-free logit-probe train reference: "
            f"samples={postlocal_logit_probe_samples}"
        )

    if args.model == 'resnet18':

        print(f"🛡️ Loading Base Model: ResNet18_Cifar (Stride=1, No MaxPool)")
        base_global_model = ResNet18_cifar10(num_classes=args.num_classes, in_channels=args.in_channels).to(device)
        global_model = ResNet18_cifar10(num_classes=args.num_classes, in_channels=args.in_channels).to(device)

    elif args.model == 'resnet18_byot':

        print(f"🚀 Loading Ours Model: ResNet18_BYOT (With Branches)")
        base_global_model = multi_resnet18_kd(num_classes=args.num_classes, in_channels=args.in_channels).to(device)
        global_model = multi_resnet18_kd(num_classes=args.num_classes, in_channels=args.in_channels).to(device)

    else:

        base_global_model = init_net(global_train_dataset, 1, args, device, True)[0]
        global_model = init_net(global_train_dataset, 1, args, device)[0]

    if getattr(args, "paired_resnet_init", False):
        if args.model not in ("resnet18", "resnet18_byot"):
            raise ValueError("--paired_resnet_init supports resnet18 and resnet18_byot only.")
        _initialize_paired_resnet_shared_path(base_global_model, args.seed)
        logger.info("Applied deterministic name-paired initialization to the shared ResNet path.")

    global_model.load_state_dict(base_global_model.state_dict())

    resume_checkpoint = None
    resume_completed_rounds = 0
    resume_path = str(getattr(args, 'resume_global_ckpt', '') or '').strip()
    if resume_path:
        try:
            resume_checkpoint = torch.load(
                resume_path, map_location='cpu', weights_only=False
            )
        except TypeError:
            resume_checkpoint = torch.load(resume_path, map_location='cpu')
        if not isinstance(resume_checkpoint, dict) or 'global_model' not in resume_checkpoint:
            raise ValueError(
                '--resume_global_ckpt must contain a checkpoint dictionary '
                'with global_model.'
            )
        resume_completed_rounds = int(
            resume_checkpoint.get('completed_rounds', -1)
        )
        if resume_completed_rounds < 0:
            raise ValueError(
                '--resume_global_ckpt must record completed_rounds; legacy '
                'final/best checkpoints are not accepted for controlled rollouts.'
            )
        if resume_completed_rounds >= int(args.round):
            raise ValueError(
                'Resume checkpoint must precede --round: '
                f'completed_rounds={resume_completed_rounds}, round={args.round}.'
            )
        checkpoint_args = resume_checkpoint.get('args', {})
        for key in (
            'dataset', 'model', 'partition', 'beta', 'seed', 'n_clients',
            'sample_fraction', 'epochs', 'batch_size', 'optimizer', 'lr',
            'scheduler', 'schedule_round', 'lr_gamma', 'reg',
            'use_fedgkd', 'fedgkd_distillation_coefficient',
            'fedgkd_buffer_length', 'fedgkd_temperature',
            'fedgkd_uniform_aggregation',
            'fedgkd_skip_first_round_kd',
        ):
            if key in checkpoint_args and getattr(args, key, None) != checkpoint_args[key]:
                raise ValueError(
                    f'Resume setting mismatch for {key}: checkpoint='
                    f'{checkpoint_args[key]!r}, '
                    f'runtime={getattr(args, key, None)!r}.'
                )
        global_model.load_state_dict(resume_checkpoint['global_model'], strict=True)
        base_global_model.load_state_dict(resume_checkpoint['global_model'], strict=True)
        logger.info(
            f'Loaded global rollout checkpoint after {resume_completed_rounds} '
            f'completed rounds: {resume_path}'
        )

    if getattr(args, "paired_execution_rng", False):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        logger.info("Reset execution RNGs after model construction for paired method comparison.")

    kd_signal_probe = None
    if args.analyze_kd_signal:
        from kd_signal_probe import KDSignalProbe

        kd_signal_probe = KDSignalProbe(
            args, log_file_name, global_train_dataset, global_test_dataset.transform,
            client_data_map, device, completed_rounds=resume_completed_rounds,
            utility_validation=kd_utility_validation,
        )
        logger.info(f"KD signal probe: pre-local rounds={sorted(kd_signal_probe.rounds)}, "
                    f"clients={list(kd_signal_probe.clients)}, output={kd_signal_probe.out}")

    fedgkd_model_buffer = []
    if getattr(args, 'use_fedgkd', False):
        if resume_checkpoint is not None:
            saved_buffer = resume_checkpoint.get('fedgkd_model_buffer')
            if not isinstance(saved_buffer, list):
                raise ValueError(
                    'A FedGKD resume checkpoint must contain '
                    'fedgkd_model_buffer.'
                )
            fedgkd_model_buffer = [
                _clone_state_dict_to_cpu(state) for state in saved_buffer
            ]
            if len(fedgkd_model_buffer) > int(args.fedgkd_buffer_length):
                fedgkd_model_buffer = fedgkd_model_buffer[
                    -int(args.fedgkd_buffer_length):
                ]
        elif not getattr(args, 'fedgkd_skip_first_round_kd', False):

            _append_fedgkd_history(
                fedgkd_model_buffer,
                global_model.state_dict(),
                int(args.fedgkd_buffer_length),
            )
        logger.info(
            'FedGKD enabled: historical global teacher, '
            f'M={int(args.fedgkd_buffer_length)}, '
            f'coefficient={float(args.fedgkd_distillation_coefficient):.6g}, '
            f'T={float(args.fedgkd_temperature):.6g}, '
            f'aggregation={"uniform" if args.fedgkd_uniform_aggregation else "fed_avg_freqs"}, '
            f'skip_first_round_kd={bool(args.fedgkd_skip_first_round_kd)}, '
            f'restored_models={len(fedgkd_model_buffer)}.'
        )

    checkpoint_rounds = set()
    raw_checkpoint_rounds = str(
        getattr(args, 'save_global_ckpt_rounds', '') or ''
    ).strip()
    if raw_checkpoint_rounds:
        for token in raw_checkpoint_rounds.split(','):
            completed_rounds = int(token.strip())
            if completed_rounds < 0 or completed_rounds > int(args.round):
                raise ValueError(
                    '--save_global_ckpt_rounds values must be between 0 and '
                    f'--round={args.round}; got {completed_rounds}.'
                )
            checkpoint_rounds.add(completed_rounds)

    def save_global_round_checkpoint(completed_rounds, accuracy=None):
        ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else args.logdir
        checkpoint_path = os.path.join(
            ckpt_dir, f'{log_file_name}_round{int(completed_rounds):04d}.pt'
        )
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        checkpoint = {

            'round': int(completed_rounds) - 1,
            'completed_rounds': int(completed_rounds),
            'accuracy': None if accuracy is None else float(accuracy),
            'checkpoint_role': 'aggregated_global_after_completed_rounds',
            'args': _args_snapshot(args),
            'global_model': global_model.state_dict(),
            'training_rng_state': _capture_training_rng_state(device),
            'fedgkd_model_buffer': fedgkd_model_buffer,
        }
        if args.save_checkpoint_client_indices:
            checkpoint['client_data_map'] = {
                int(client): [int(index) for index in indices]
                for client, indices in client_data_map.items()
            }
        torch.save(checkpoint, checkpoint_path)
        logger.info(
            f'Saved global checkpoint after {completed_rounds} completed rounds: '
            f'{checkpoint_path}'
        )

    if 0 in checkpoint_rounds:
        save_global_round_checkpoint(0)

    ema_model = None
    if getattr(args, "use_ema_teacher", False):
        ema_model = copy.deepcopy(global_model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad = False

    transient_client_models = bool(getattr(args, 'transient_client_models', False))
    if transient_client_models:
        if args.alg not in {'fedavg', 'fedbyot', 'fedacl', 'scaffold'}:
            raise ValueError(
                '--transient_client_models is restricted to alg=fedavg, '
                'alg=fedbyot, alg=fedacl, or alg=scaffold.'
            )
        if getattr(args, 'use_moon', False):
            raise ValueError(
                '--transient_client_models cannot be combined with --use_moon: '
                'MOON requires each client previous local model.'
            )
        if getattr(args, 'save_final_client_ckpts', False):
            raise ValueError(
                '--transient_client_models cannot be combined with '
                '--save_final_client_ckpts.'
            )
        client_nets = {}
        logger.info(
            'Transient client models enabled: only clients selected in the '
            'current round are materialized.'
        )
    else:
        client_nets = {
            i: copy.deepcopy(global_model).to('cpu')
            for i in range(args.n_clients)
        }

    moment_first, moment_second = fl_utils.init_server_optimizers(global_model)

    global_control = None
    client_controls = None

    if use_scaffold:
        control_template = {
            name: torch.zeros_like(param.detach(), device='cpu')
            for name, param in global_model.named_parameters()
            if param.requires_grad
        }

        global_control = {
            name: value.clone()
            for name, value in control_template.items()
        }

        client_controls = {
            client_id: {
                name: value.clone()
                for name, value in control_template.items()
            }
            for client_id in range(args.n_clients)
        }

    model_parameter_count = int(
        sum(parameter.numel() for parameter in global_model.parameters())
    )

    model_parameter_count = int(sum(parameter.numel() for parameter in global_model.parameters()))
    model_trainable_parameter_count = int(
        sum(parameter.numel() for parameter in global_model.parameters() if parameter.requires_grad)
    )
    model_state_bytes = int(
        sum(tensor.numel() * tensor.element_size() for tensor in global_model.state_dict().values())
    )
    selected_clients_per_round = max(int(args.sample_fraction * args.n_clients), 1)

    communication_bytes_per_round = int(
        2 * selected_clients_per_round * model_state_bytes
    )
    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == 'cuda' and torch.cuda.is_available()
        else str(device)
    )
    logger.info(
        "Cost metadata: "
        f"params={model_parameter_count}, state_bytes={model_state_bytes}, "
        f"selected_clients={selected_clients_per_round}, "
        f"bidirectional_bytes_per_round={communication_bytes_per_round}"
    )

    pkl_dict = {
        'args': _args_snapshot(args),
        'start_completed_rounds': int(resume_completed_rounds),
        'evaluated_completed_rounds': [],
        'model_parameter_count': model_parameter_count,
        'model_trainable_parameter_count': model_trainable_parameter_count,
        'model_state_bytes': model_state_bytes,
        'selected_clients_per_round': selected_clients_per_round,
        'communication_bytes_per_round': communication_bytes_per_round,
        'device_name': device_name,
        'avg_train_loss': [],
        'test_loss': [],
        'efficiency': [],
        'acc': [],
        'acc_global': [],
        'acc_ema': [],
        'ece': [],
        'branch_acc': [],
        'round_time': [],
        'peak_gpu_memory_bytes': [],
        'client_update_norm': [],
        'client_update_norm_sq': [],
        'client_mean_update_norm': [],
        'client_update_divergence': [],
        'client_relative_drift': [],
        'client_update_cosine': [],
        'gradient_probe_clients': [],
        'gradient_ce_divergence': [],
        'gradient_ce_relative': [],
        'gradient_ce_norm': [],
        'gradient_ce_norm_sq': [],
        'gradient_ce_mean_norm': [],
        'gradient_ce_cosine': [],
        'gradient_kd_divergence': [],
        'gradient_kd_relative': [],
        'gradient_kd_norm': [],
        'gradient_kd_norm_sq': [],
        'gradient_kd_mean_norm': [],
        'gradient_kd_cosine': [],
        'gradient_combined_divergence': [],
        'gradient_combined_relative': [],
        'gradient_combined_norm': [],
        'gradient_combined_norm_sq': [],
        'gradient_combined_mean_norm': [],
        'gradient_combined_cosine': [],
        'gradient_ce_kd_cross': [],
        'gradient_ce_kd_corr': [],
        'branch_gradient_probe_clients': [],
        'branch_gradient_b1_teacher_ce_cosine': [],
        'branch_gradient_b1_teacher_ce_norm_ratio': [],
        'branch_gradient_b1_teacher_kd_cosine': [],
        'branch_gradient_b1_teacher_kd_norm_ratio': [],
        'branch_gradient_b2_teacher_ce_cosine': [],
        'branch_gradient_b2_teacher_ce_norm_ratio': [],
        'branch_gradient_b2_teacher_kd_cosine': [],
        'branch_gradient_b2_teacher_kd_norm_ratio': [],
        'branch_gradient_b3_teacher_ce_cosine': [],
        'branch_gradient_b3_teacher_ce_norm_ratio': [],
        'branch_gradient_b3_teacher_kd_cosine': [],
        'branch_gradient_b3_teacher_kd_norm_ratio': [],
        'byot_effective_alpha_mean': [],
        'byot_effective_alpha_min': [],
        'byot_effective_alpha_max': [],

        'byot_effective_alpha_client_stats': [],
        'byot_client_reliability_stats': [],

        'byot_prediction_entropy_client_stats': [],

        'byot_branch_need_client_stats': [],

        'byot_adaptive_signal_client_stats': [],
        'byot_prediction_entropy_mean': [],
        'byot_sample_entropy_mean': [],
        'byot_prediction_mutual_info_mean': [],
        'byot_prediction_entropy_mutual_info_corr': [],

        'postlocal_feature_geometry': [],

        'update_step_size_rounds': [],
        'max': 0, 'avg_10': 0, 'avg_30': 0, 'avg_50': 0
    }
    for group in LAYERWISE_UPDATE_GROUPS:
        for stat_name in ("norm", "norm_sq", "mean_norm", "divergence", "relative_drift", "cosine"):
            pkl_dict[f"layer_update_{group}_{stat_name}"] = []
    for loss_name in ("ce", "kd"):
        for stat_name in ("divergence", "relative", "norm", "norm_sq", "mean_norm", "cosine"):
            pkl_dict[f"branch_shared_gradient_{loss_name}_{stat_name}"] = []
    pkl_dict["branch_shared_gradient_probe_clients"] = []
    for feature_name in ("b1", "b2", "b3", "teacher"):
        for stat_name in (
            "cosine_pre_post", "relative_delta", "linear_cka",
            "pre_fisher", "post_fisher", "fisher_delta",
        ):
            pkl_dict[f"representation_{feature_name}_{stat_name}"] = []
    if getattr(args, "log_postlocal_branch_distribution_stats", False):
        for postlocal_key in POSTLOCAL_REF_KEYS:
            pkl_dict[postlocal_key] = []
    last_10 = []
    lr = args.lr

    for completed_round in range(int(resume_completed_rounds)):
        lr = train_module.adjust_lr(completed_round, lr, args)

    if resume_checkpoint is not None and getattr(args, 'resume_restore_rng', False):
        _restore_training_rng_state(
            resume_checkpoint.get('training_rng_state'), device
        )
        logger.info(
            'Restored checkpoint RNG stream for paired continuation: '
            f'next_round={resume_completed_rounds + 1}, lr={lr:.10f}'
        )

    m = max(int(args.sample_fraction * args.n_clients), 1)

    for round in range(int(resume_completed_rounds), args.round):
        args.current_round = round
        logger.info(f'round:{round}')
        if device.type == 'cuda' and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()

        clients_this_round = np.random.choice(range(args.n_clients), m, replace=False)

        if transient_client_models:

            round_template = copy.deepcopy(global_model).to('cpu')
            for parameter in round_template.parameters():
                parameter.requires_grad = True
            nets_this_round = {
                int(i): copy.deepcopy(round_template)
                for i in clients_this_round
            }
            del round_template
            if not getattr(args, 'sequential_client_execution', False):
                nets_this_round = {
                    i: net.to(device) for i, net in nets_this_round.items()
                }
        elif getattr(args, 'sequential_client_execution', False):

            nets_this_round = {i: client_nets[i] for i in clients_this_round}
        else:
            nets_this_round = {i: client_nets[i].to(device) for i in clients_this_round}

        dataloaders_this_round = {i: client_dataloaders[i] for i in clients_this_round}

        global_model.eval()
        for param in global_model.parameters():
            param.requires_grad = False
        global_w = global_model.state_dict()

        fedgkd_teacher = None
        if getattr(args, 'use_fedgkd', False):
            fedgkd_teacher = _build_fedgkd_teacher(
                global_model,
                fedgkd_model_buffer,
                device,
            )
            if fedgkd_teacher is None:
                logger.info(
                    'FedGKD teacher unavailable in the first communication '
                    'round; using supervised loss only.'
                )

        prev_nets = None
        prev_global_model = None
        if args.alg == 'fedacg':
            prev_global_model = copy.deepcopy(global_model)
        if args.alg == 'moon' or getattr(args, 'use_moon', False):
            prev_nets = copy.deepcopy(nets_this_round)
            for _, net in prev_nets.items():
                net.eval()
                for param in net.parameters():
                    param.requires_grad = False

        for client_idx, net in nets_this_round.items():
            net.load_state_dict(global_w)

        communication_round = int(round) + 1
        if kd_signal_probe is not None and communication_round in kd_signal_probe.rounds:
            rng_state = _capture_training_rng_state(device)
            try:
                kd_signal_probe.measure(global_model, communication_round, clients_this_round, lr=lr)
            finally:
                _restore_training_rng_state(rng_state, device)
            logger.info(f"KD signal probe saved for pre-local round {communication_round}.")

        total_batches = sum([len(dataloaders_this_round[j]) for j in dataloaders_this_round if dataloaders_this_round[j] is not None])
        fed_avg_freqs = [len(dataloaders_this_round[j]) / total_batches if dataloaders_this_round[j] is not None else 0.0 for j in dataloaders_this_round]
        gradient_probe_metrics = {}
        should_probe_gradient = (
            getattr(args, 'log_gradient_probe', False)
            and getattr(args, 'gradient_probe_interval', 1) > 0
            and round % getattr(args, 'gradient_probe_interval', 1) == 0
        )
        if should_probe_gradient:
            gradient_probe_metrics = compute_gradient_drift_probe(
                nets_this_round, dataloaders_this_round, fed_avg_freqs, device, args
            )
            if gradient_probe_metrics:
                logger.info(
                    "Gradient probe: "
                    f"CE={gradient_probe_metrics['gradient_ce_divergence']:.6f}, "
                    f"KD={gradient_probe_metrics['gradient_kd_divergence']:.6f}, "
                    f"Combined={gradient_probe_metrics['gradient_combined_divergence']:.6f}, "
                    f"RelCombined={gradient_probe_metrics['gradient_combined_relative']:.6f}"
                )

        branch_gradient_alignment_metrics = {}
        should_probe_branch_gradient = (
            getattr(args, 'log_branch_gradient_alignment', False)
            and getattr(args, 'branch_gradient_probe_interval', 1) > 0
            and round % getattr(args, 'branch_gradient_probe_interval', 1) == 0
        )
        if should_probe_branch_gradient:
            branch_gradient_alignment_metrics = compute_branch_teacher_gradient_alignment_probe(
                nets_this_round, dataloaders_this_round, fed_avg_freqs, device, args
            )
            if branch_gradient_alignment_metrics:
                logger.info(
                    "Branch gradient alignment: "
                    f"B1(CE/KD)={branch_gradient_alignment_metrics.get('branch_gradient_b1_teacher_ce_cosine', float('nan')):.4f}/"
                    f"{branch_gradient_alignment_metrics.get('branch_gradient_b1_teacher_kd_cosine', float('nan')):.4f}, "
                    f"B2(CE/KD)={branch_gradient_alignment_metrics.get('branch_gradient_b2_teacher_ce_cosine', float('nan')):.4f}/"
                    f"{branch_gradient_alignment_metrics.get('branch_gradient_b2_teacher_kd_cosine', float('nan')):.4f}, "
                    f"B3(CE/KD)={branch_gradient_alignment_metrics.get('branch_gradient_b3_teacher_ce_cosine', float('nan')):.4f}/"
                    f"{branch_gradient_alignment_metrics.get('branch_gradient_b3_teacher_kd_cosine', float('nan')):.4f}"
                )

        branch_shared_gradient_metrics = {}
        should_probe_branch_shared_gradient = (
            getattr(args, 'log_branch_shared_gradient_dispersion', False)
            and getattr(args, 'branch_shared_gradient_probe_interval', 1) > 0
            and round % getattr(args, 'branch_shared_gradient_probe_interval', 1) == 0
        )
        if should_probe_branch_shared_gradient:
            branch_shared_gradient_metrics = compute_branch_shared_gradient_dispersion_probe(
                nets_this_round, dataloaders_this_round, fed_avg_freqs, device, args
            )
            if branch_shared_gradient_metrics:
                logger.info(
                    "Branch shared-gradient dispersion: "
                    f"CE(div/rel/cos)={branch_shared_gradient_metrics['branch_shared_gradient_ce_divergence']:.6f}/"
                    f"{branch_shared_gradient_metrics['branch_shared_gradient_ce_relative']:.6f}/"
                    f"{branch_shared_gradient_metrics['branch_shared_gradient_ce_cosine']:.4f}, "
                    f"KD(div/rel/cos)={branch_shared_gradient_metrics['branch_shared_gradient_kd_divergence']:.6f}/"
                    f"{branch_shared_gradient_metrics['branch_shared_gradient_kd_relative']:.6f}/"
                    f"{branch_shared_gradient_metrics['branch_shared_gradient_kd_cosine']:.4f}"
                )

        representation_pre = None
        should_probe_representation = (
            getattr(args, 'log_post_aggregation_representation', False)
            and getattr(args, 'representation_probe_interval', 1) > 0
            and round % getattr(args, 'representation_probe_interval', 1) == 0
        )
        if should_probe_representation:
            representation_pre = _collect_reference_representations(
                global_model,
                global_test_dataloader,
                device,
                max(1, int(getattr(args, 'representation_probe_batches', 8))),
            )

        should_measure_postlocal_geometry = (
            (
                getattr(args, 'log_postlocal_feature_geometry', False)
                or getattr(args, 'log_postlocal_logit_geometry', False)
            )
            and int(getattr(args, 'postlocal_geometry_interval', 0)) > 0
            and (
                round == 0
                or (round + 1) % int(getattr(args, 'postlocal_geometry_interval', 5)) == 0
                or round == int(args.round) - 1
            )
        )
        round_start_global_geometry = None
        round_start_global_logits = None
        round_start_global_cka = None
        round_logit_probe_heads = None
        round_logit_probe_metadata = None
        if should_measure_postlocal_geometry:
            reference_batches = max(
                0, int(getattr(args, 'postlocal_geometry_reference_batches', 0))
            )
            if getattr(args, 'log_postlocal_logit_geometry', False):
                round_logit_probe_heads, round_logit_probe_metadata = (
                    fit_round_start_logit_probes(
                        global_model,
                        postlocal_logit_probe_loader,
                        device,
                        args,
                        round,
                    )
                )
                global_features, global_feature_targets = collect_reference_raw_features(
                    global_model,
                    global_test_dataloader,
                    device,
                    max_batches=reference_batches,
                )
                round_start_global_geometry = _balanced_feature_geometry(
                    global_features, global_feature_targets
                )
                round_start_global_cka = compute_cross_depth_cka_metrics(
                    global_features, device
                )
                round_start_global_logits = compute_depth_logit_metrics(
                    global_features,
                    global_feature_targets,
                    round_logit_probe_heads,
                    device,
                    int(args.num_classes),
                )
                del global_features, global_feature_targets
                round_logit_probe_metadata["reference_test_samples"] = int(
                    round_start_global_geometry["final"]["samples"]
                )
                round_logit_probe_metadata["global_probe_accuracy_pct"] = {
                    depth: round_start_global_logits["sanity"][depth]["accuracy_pct"]
                    for depth in POSTLOCAL_GEOMETRY_DEPTHS
                }
                logger.info(
                    "Round-start logit probes: "
                    + ", ".join(
                        f"{depth}={accuracy:.2f}%"
                        for depth, accuracy in round_logit_probe_metadata[
                            "global_probe_accuracy_pct"
                        ].items()
                    )
                )
            else:
                round_start_global_geometry = compute_reference_feature_geometry(
                    global_model,
                    global_test_dataloader,
                    device,
                    max_batches=reference_batches,
                )

        old_w = copy.deepcopy(global_model.state_dict())

        args.current_round = round + 1

        scaffold_results = {}

        local_results = train_module.train_local_net(
            dataloaders=dataloaders_this_round,
            nets=nets_this_round,
            global_model=global_model,
            prev_nets=prev_nets,
            prev_global_model=prev_global_model,
            device=device,
            round=round,
            lr=lr,
            args=args,
            logger=logger,
            global_control=global_control,
            client_controls=client_controls,
            scaffold_results=scaffold_results,
            fedgkd_teacher=fedgkd_teacher,
        )

        if fedgkd_teacher is not None:
            del fedgkd_teacher

        if use_scaffold:
            new_controls = scaffold_results['new_client_controls']
            control_deltas = scaffold_results['client_control_deltas']

            for client_id, new_control in new_controls.items():
                client_controls[client_id] = new_control

            with torch.no_grad():
                for name in global_control:
                    delta_sum = torch.zeros_like(global_control[name])

                    for client_id in control_deltas:
                        delta_sum += control_deltas[client_id][name]

                    global_control[name] += (
                        delta_sum / float(args.n_clients)
                    )

        if len(local_results) == 8:
            (
                avg_loss, lr, avg_ratio, avg_rfd, avg_feat_ratio,
                avg_byot_alpha_mean, avg_byot_alpha_min, avg_byot_alpha_max,
            ) = local_results
        elif len(local_results) == 5:
            avg_loss, lr, avg_ratio, avg_rfd, avg_feat_ratio = local_results
            avg_byot_alpha_mean = float(getattr(args, "byot_alpha", 0.0))
            avg_byot_alpha_min = avg_byot_alpha_mean
            avg_byot_alpha_max = avg_byot_alpha_mean
        elif len(local_results) == 3:
            avg_loss, lr, avg_ratio = local_results
            avg_rfd, avg_feat_ratio = 0.0, 1.0
            avg_byot_alpha_mean = float(getattr(args, "byot_alpha", 0.0))
            avg_byot_alpha_min = avg_byot_alpha_mean
            avg_byot_alpha_max = avg_byot_alpha_mean
        else:
            avg_loss, lr = local_results
            avg_ratio, avg_rfd, avg_feat_ratio = 1.0, 0.0, 1.0
            avg_byot_alpha_mean = float(getattr(args, "byot_alpha", 0.0))
            avg_byot_alpha_min = avg_byot_alpha_mean
            avg_byot_alpha_max = avg_byot_alpha_mean

        completed_round = int(round) + 1

        postlocal_reference_stats = {}
        if _should_probe_postlocal_reference(args, completed_round):
            postlocal_reference_stats, postlocal_raw_logits = (
                _compute_postlocal_reference_distribution_stats(
                    nets_this_round=nets_this_round,
                    dataloaders_this_round=dataloaders_this_round,
                    reference_dataloader=global_test_dataloader,
                    device=device,
                    args=args,
                    train_module=train_module,
                    capture_full_logits=getattr(
                        args, "save_postlocal_full_logits", False
                    ),
                )
            )
            postlocal_path = None
            if getattr(args, "save_postlocal_full_logits", False):
                postlocal_path = _save_postlocal_full_logits(
                    postlocal_raw_logits, args, completed_round
                )
            logger.info(
                "Post-local common-reference probe: "
                f"completed_round={completed_round}, "
                "rare/B3 client-JS="
                f"{postlocal_reference_stats.get('postlocal_ref_low_b3_js_to_mean')}"
            )
            if postlocal_path:
                logger.info(f"Saved full post-local logits: {postlocal_path}")

        if getattr(args, "log_update_step_size", False):
            step_record = summarize_update_step_records(
                round,
                getattr(args, "_last_round_update_step_records", []),
            )
            if step_record is not None:
                pkl_dict["update_step_size_rounds"].append(step_record)
                primary = (
                    step_record.get("first_to_last", {})
                    .get("shared_teacher", {})
                    .get("fedpart_l2sum", {})
                )
                logger.info(
                    "Update-step size (shared teacher, FedPart L2-sum): "
                    f"first={primary.get('first', float('nan')):.6f}, "
                    f"last={primary.get('last', float('nan')):.6f}, "
                    f"first/last={primary.get('ratio', float('nan')):.4f}"
                )

        if should_measure_postlocal_geometry:
            geometry_record = compute_postlocal_feature_geometry_record(
                round,
                round_start_global_geometry,
                nets_this_round,
                global_test_dataloader,
                device,
                client_count=int(getattr(args, 'postlocal_geometry_client_count', 0)),
                max_batches=max(0, int(getattr(args, 'postlocal_geometry_reference_batches', 0))),
                probe_heads=round_logit_probe_heads,
                global_logits=round_start_global_logits,
                global_cka=round_start_global_cka,
                probe_metadata=round_logit_probe_metadata,
                num_classes=int(args.num_classes),
            )
            pkl_dict['postlocal_feature_geometry'].append(geometry_record)
            final_geometry = geometry_record['postlocal_client_macro']['final']
            logger.info(
                "Post-local feature geometry: "
                f"clients={geometry_record['measured_client_count']}, "
                f"final W={final_geometry['within_class_variance_mean']:.6f}, "
                f"B={final_geometry['between_class_variance_mean']:.6f}"
            )
            if round_logit_probe_heads is not None:
                logit_summary = geometry_record[
                    'postlocal_logit_client_macro'
                ]['depth_summary']
                logger.info(
                    "Post-local logit geometry: "
                    f"cos={logit_summary['off_diagonal_centered_cosine_mean']['mean']:.6f}, "
                    f"var={logit_summary['directional_variance_mean']['mean']:.6f}"
                )
                del round_logit_probe_heads
                torch.cuda.empty_cache()

        pkl_dict['avg_train_loss'].append(avg_loss)
        pkl_dict['efficiency'].append(avg_ratio)
        if 'rfd' not in pkl_dict: pkl_dict['rfd'] = []
        pkl_dict['rfd'].append(avg_rfd)
        if 'feat_ratio' not in pkl_dict: pkl_dict['feat_ratio'] = []
        pkl_dict['feat_ratio'].append(avg_feat_ratio)
        pkl_dict['byot_effective_alpha_mean'].append(avg_byot_alpha_mean)
        pkl_dict['byot_effective_alpha_min'].append(avg_byot_alpha_min)
        pkl_dict['byot_effective_alpha_max'].append(avg_byot_alpha_max)
        pkl_dict['byot_effective_alpha_client_stats'].append(
            getattr(args, "_last_client_byot_alpha_stats", {})
        )
        pkl_dict['byot_client_reliability_stats'].append(
            getattr(args, "_last_round_client_reliability_proxy_stats", {})
        )
        client_proxy_stats = getattr(args, "_last_round_client_skew_proxy_stats", {})
        pkl_dict['byot_prediction_entropy_client_stats'].append(client_proxy_stats)
        pkl_dict['byot_branch_need_client_stats'].append(
            getattr(args, "_last_round_client_branch_need_stats", {})
        )
        adaptive_signal_stats = getattr(
            args, "_last_round_client_adaptive_signal_stats", {}
        )
        pkl_dict['byot_adaptive_signal_client_stats'].append(adaptive_signal_stats)
        _write_adaptive_signal_csv(
            getattr(args, "byot_adaptive_signal_csv", ""),
            pkl_dict['byot_adaptive_signal_client_stats'],
            include_snr=snr_enabled,
        )
        if client_proxy_stats:
            b_values = np.asarray([
                stats['prediction_entropy'] for stats in client_proxy_stats.values()
                if 'prediction_entropy' in stats
            ], dtype=np.float64)
            u_values = np.asarray([
                stats['sample_entropy'] for stats in client_proxy_stats.values()
                if 'sample_entropy' in stats
            ], dtype=np.float64)
            d_values = np.asarray([
                stats['prediction_mutual_info'] for stats in client_proxy_stats.values()
                if 'prediction_mutual_info' in stats
            ], dtype=np.float64)
            pkl_dict['byot_prediction_entropy_mean'].append(
                float(b_values.mean()) if b_values.size else None
            )
            pkl_dict['byot_sample_entropy_mean'].append(
                float(u_values.mean()) if u_values.size else None
            )
            pkl_dict['byot_prediction_mutual_info_mean'].append(
                float(d_values.mean()) if d_values.size else None
            )
            if b_values.size >= 2 and b_values.size == d_values.size:
                pkl_dict['byot_prediction_entropy_mutual_info_corr'].append(
                    float(np.corrcoef(b_values, d_values)[0, 1])
                )
            else:
                pkl_dict['byot_prediction_entropy_mutual_info_corr'].append(None)
        else:
            pkl_dict['byot_prediction_entropy_mean'].append(None)
            pkl_dict['byot_sample_entropy_mean'].append(None)
            pkl_dict['byot_prediction_mutual_info_mean'].append(None)
            pkl_dict['byot_prediction_entropy_mutual_info_corr'].append(None)
        for gradient_key in [
            'gradient_probe_clients',
            'gradient_ce_divergence',
            'gradient_ce_relative',
            'gradient_ce_norm',
            'gradient_ce_norm_sq',
            'gradient_ce_mean_norm',
            'gradient_ce_cosine',
            'gradient_kd_divergence',
            'gradient_kd_relative',
            'gradient_kd_norm',
            'gradient_kd_norm_sq',
            'gradient_kd_mean_norm',
            'gradient_kd_cosine',
            'gradient_combined_divergence',
            'gradient_combined_relative',
            'gradient_combined_norm',
            'gradient_combined_norm_sq',
            'gradient_combined_mean_norm',
            'gradient_combined_cosine',
            'gradient_ce_kd_cross',
            'gradient_ce_kd_corr',
            'branch_gradient_probe_clients',
            'branch_gradient_b1_teacher_ce_cosine',
            'branch_gradient_b1_teacher_ce_norm_ratio',
            'branch_gradient_b1_teacher_kd_cosine',
            'branch_gradient_b1_teacher_kd_norm_ratio',
            'branch_gradient_b2_teacher_ce_cosine',
            'branch_gradient_b2_teacher_ce_norm_ratio',
            'branch_gradient_b2_teacher_kd_cosine',
            'branch_gradient_b2_teacher_kd_norm_ratio',
            'branch_gradient_b3_teacher_ce_cosine',
            'branch_gradient_b3_teacher_ce_norm_ratio',
            'branch_gradient_b3_teacher_kd_cosine',
            'branch_gradient_b3_teacher_kd_norm_ratio',
        ]:
            pkl_dict[gradient_key].append(
                gradient_probe_metrics.get(gradient_key, branch_gradient_alignment_metrics.get(gradient_key))
            )
        for gradient_key in [
            'branch_shared_gradient_probe_clients',
            'branch_shared_gradient_ce_divergence',
            'branch_shared_gradient_ce_relative',
            'branch_shared_gradient_ce_norm',
            'branch_shared_gradient_ce_norm_sq',
            'branch_shared_gradient_ce_mean_norm',
            'branch_shared_gradient_ce_cosine',
            'branch_shared_gradient_kd_divergence',
            'branch_shared_gradient_kd_relative',
            'branch_shared_gradient_kd_norm',
            'branch_shared_gradient_kd_norm_sq',
            'branch_shared_gradient_kd_mean_norm',
            'branch_shared_gradient_kd_cosine',
        ]:
            pkl_dict[gradient_key].append(branch_shared_gradient_metrics.get(gradient_key))
        if getattr(args, "log_postlocal_branch_distribution_stats", False):
            for postlocal_key in POSTLOCAL_REF_KEYS:
                pkl_dict[postlocal_key].append(
                    postlocal_reference_stats.get(postlocal_key)
                )

        drift_metrics = {}
        should_log_drift = (
            (
                getattr(args, 'log_client_drift', False)
                or getattr(args, 'log_layerwise_client_update_drift', False)
            )
            and getattr(args, 'drift_log_interval', 1) > 0
            and (
                round % getattr(args, 'drift_log_interval', 1) == 0
                or round == int(args.round) - 1
            )
        )
        if should_log_drift:
            drift_metrics = compute_client_update_drift(
                old_w,
                nets_this_round,
                fed_avg_freqs,
                layerwise=getattr(args, 'log_layerwise_client_update_drift', False),
            )

        for drift_key in [
            'client_update_norm',
            'client_update_norm_sq',
            'client_mean_update_norm',
            'client_update_divergence',
            'client_relative_drift',
            'client_update_cosine',
        ]:
            pkl_dict[drift_key].append(drift_metrics.get(drift_key))
        for group in LAYERWISE_UPDATE_GROUPS:
            for stat_name in ("norm", "norm_sq", "mean_norm", "divergence", "relative_drift", "cosine"):
                drift_key = f"layer_update_{group}_{stat_name}"
                pkl_dict[drift_key].append(drift_metrics.get(drift_key))

        if drift_metrics:
            logger.info(
                "Client drift: "
                f"div={drift_metrics['client_update_divergence']:.6f}, "
                f"rel={drift_metrics['client_relative_drift']:.6f}, "
                f"norm={drift_metrics['client_update_norm']:.6f}, "
                f"cos={drift_metrics['client_update_cosine']:.6f}"
            )

        if (
            use_scaffold
            or (
                getattr(args, 'use_fedgkd', False)
                and getattr(args, 'fedgkd_uniform_aggregation', False)
            )
        ):

            aggregation_freqs = [
                1.0 / len(nets_this_round)
                for _ in nets_this_round
            ]
        else:
            aggregation_freqs = fed_avg_freqs

        if getattr(args, 'use_norm_agg', False):
            global_w = norm_based_classwise_aggregation(
                global_model, nets_this_round, fed_avg_freqs
            )
        else:
            global_w = fl_utils.aggregate_models(
                args,
                nets_this_round,
                aggregation_freqs,
                global_w,
            )

        global_w, moment_first, moment_second = fl_utils.apply_server_side_optimization(
            args, global_w, old_w, nets_this_round, fed_avg_freqs,
            moment_first, moment_second
        )

        t1 = time.time()
        logger.info(f'1 Round train time: {t1 -t0} | Efficiency: {avg_ratio:.4f}')
        pkl_dict['round_time'].append(t1 - t0)
        if device.type == 'cuda' and torch.cuda.is_available():
            peak_gpu_memory_bytes = int(torch.cuda.max_memory_allocated(device))
        else:
            peak_gpu_memory_bytes = 0
        pkl_dict['peak_gpu_memory_bytes'].append(peak_gpu_memory_bytes)

        global_model.load_state_dict(global_w)

        if getattr(args, 'use_fedgkd', False):
            _append_fedgkd_history(
                fedgkd_model_buffer,
                global_model.state_dict(),
                int(args.fedgkd_buffer_length),
            )

        completed_rounds = int(round) + 1

        representation_metrics = {}
        if should_probe_representation:
            representation_post = _collect_reference_representations(
                global_model,
                global_test_dataloader,
                device,
                max(1, int(getattr(args, 'representation_probe_batches', 8))),
            )
            representation_metrics = compute_post_aggregation_representation_change(
                representation_pre, representation_post
            )
            if representation_metrics:
                logger.info(
                    "Post-aggregation representation: "
                    f"teacher(cos/delta/fisher)="
                    f"{representation_metrics.get('representation_teacher_cosine_pre_post', float('nan')):.6f}/"
                    f"{representation_metrics.get('representation_teacher_relative_delta', float('nan')):.6f}/"
                    f"{representation_metrics.get('representation_teacher_fisher_delta', float('nan')):.6f}"
                )
        for feature_name in ("b1", "b2", "b3", "teacher"):
            for stat_name in (
                "cosine_pre_post", "relative_delta", "linear_cka",
                "pre_fisher", "post_fisher", "fisher_delta",
            ):
                key = f"representation_{feature_name}_{stat_name}"
                pkl_dict[key].append(representation_metrics.get(key))

        if ema_model is not None:
            update_ema_model(ema_model, global_model, decay=float(args.ema_decay))

        test_loss, test_acc_global, test_ece, test_branches = test(global_model, global_test_dataloader, device, args)

        pkl_dict['acc_global'].append(test_acc_global)
        pkl_dict['test_loss'].append(test_loss)
        pkl_dict['ece'].append(test_ece)
        pkl_dict['branch_acc'].append(test_branches)
        pkl_dict['evaluated_completed_rounds'].append(int(round) + 1)

        if test_acc_global > best_accuracy:
             best_accuracy = test_acc_global
             if getattr(args, "save_best_ckpt", False):
                ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else args.logdir
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt = {
                    "round": round,
                    "best_accuracy": best_accuracy,
                    "args": _args_snapshot(args),
                    "global_model": global_model.state_dict(),
                }
                torch.save(ckpt, os.path.join(ckpt_dir, f"{log_file_name}_best.pt"))

        logger.info(f"Round {round} result: Acc={test_acc_global:.2f}, Loss={test_loss:.4f}, Best={best_accuracy:.2f}")

        completed_rounds = int(round) + 1
        if completed_rounds in checkpoint_rounds:
            save_global_round_checkpoint(completed_rounds, test_acc_global)

        if len(test_branches) > 1:
            logger.info(f" └─ [Branch Acc] B1(Shallow):{test_branches[0]:.2f}% | B2:{test_branches[1]:.2f}% | B3:{test_branches[2]:.2f}% | Teacher:{test_branches[3]:.2f}%")

        for i in clients_this_round:
            nets_this_round[int(i)].to('cpu')

        if transient_client_models:

            del nets_this_round

        if prev_nets is not None:
            del prev_nets

        torch.cuda.empty_cache()

    if getattr(args, "save_final_ckpt", False):
        ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else args.logdir
        final_ckpt_path = os.path.join(ckpt_dir, f"{log_file_name}_final.pt")
        os.makedirs(os.path.dirname(final_ckpt_path), exist_ok=True)
        final_ckpt = {
            "round": max(int(args.round) - 1, 0),
            "final_accuracy": float(test_acc_global) if args.round > 0 else None,
            "args": _args_snapshot(args),
            "global_model": global_model.state_dict(),
        }
        torch.save(final_ckpt, final_ckpt_path)
        logger.info(f"Saved final checkpoint: {final_ckpt_path}")

    if getattr(args, "save_final_client_ckpts", False):
        ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else args.logdir
        client_ckpt_dir = os.path.join(ckpt_dir, f"{log_file_name}_final_clients")
        os.makedirs(client_ckpt_dir, exist_ok=True)
        requested_count = max(1, int(getattr(args, "final_client_ckpt_count", 10)))
        saved_count = min(requested_count, int(args.n_clients))

        selected_ids = np.linspace(
            0, max(int(args.n_clients) - 1, 0), num=saved_count, dtype=np.int64
        ).tolist()
        selected_ids = list(dict.fromkeys(int(client_id) for client_id in selected_ids))
        saved_files = []
        for client_id in selected_ids:
            client_path = os.path.join(client_ckpt_dir, f"client_{client_id:05d}.pt")
            client_ckpt = {
                "round": max(int(args.round) - 1, 0),
                "client_id": client_id,
                "args": _args_snapshot(args),
                "client_model": client_nets[client_id].state_dict(),
            }
            torch.save(client_ckpt, client_path)
            saved_files.append(os.path.basename(client_path))
        manifest = {
            "round": max(int(args.round) - 1, 0),
            "n_clients": int(args.n_clients),
            "saved_client_ids": selected_ids,
            "files": saved_files,
            "checkpoint_role": "post_local_pre_aggregation_final_round",
        }
        with open(os.path.join(client_ckpt_dir, "manifest.json"), "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
        logger.info(
            f"Saved {len(selected_ids)} final post-local client checkpoints: {client_ckpt_dir}"
        )

    result_path = os.path.join(args.logdir, log_file_name + '.pkl')
    temp_result_path = f"{result_path}.tmp.{os.getpid()}"
    try:
        with open(temp_result_path, 'wb') as f:
            pickle.dump(pkl_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temp_result_path, result_path)
    finally:
        if os.path.exists(temp_result_path):
            os.remove(temp_result_path)

    if (
        getattr(args, "log_postlocal_feature_geometry", False)
        or getattr(args, "log_postlocal_logit_geometry", False)
    ):
        geometry_suffix = (
            '_postlocal_internal_geometry.json'
            if getattr(args, "log_postlocal_logit_geometry", False)
            else '_postlocal_feature_geometry.json'
        )
        geometry_result_path = os.path.join(
            args.logdir, log_file_name + geometry_suffix
        )
        geometry_temp_path = f"{geometry_result_path}.tmp.{os.getpid()}"
        if isinstance(client_datasets, dict):
            geometry_client_datasets = [
                client_datasets[client_id]
                for client_id in sorted(client_datasets)
            ]
        else:
            geometry_client_datasets = list(client_datasets)
        geometry_payload = {
            "experiment": (
                "multi_round_within_client_postlocal_internal_geometry"
                if getattr(args, "log_postlocal_logit_geometry", False)
                else "multi_round_within_client_postlocal_feature_geometry"
            ),
            "args": _args_snapshot(args),
            "global_train_samples": int(len(global_train_dataset)),
            "client_train_sizes": [
                int(len(dataset)) for dataset in geometry_client_datasets
            ],
            "active_client_train_samples": int(
                sum(len(dataset) for dataset in geometry_client_datasets)
            ),
            "client_data_overlap": "disjoint_across_clients",
            "client_data_nesting": (
                "deterministic_nested_prefix_across_sample_size_conditions"
                if int(getattr(args, "client_samples_per_client", 0)) > 0
                else None
            ),
            "reference_set": "official_test_set",
            "feature_definition": "raw_trunk_gap_then_samplewise_l2_normalization",
            "cka_definition": (
                "centered linear CKA on raw-trunk GAP features over the same "
                "official-test samples"
                if getattr(args, "log_postlocal_logit_geometry", False)
                else None
            ),
            "logit_definition": (
                "per-round frozen global linear probes; per-sample class-centered "
                "and L2-normalized logit directions"
                if getattr(args, "log_postlocal_logit_geometry", False)
                else None
            ),
            "probe_train_split": (
                "augmentation-free official training split"
                if getattr(args, "log_postlocal_logit_geometry", False)
                else None
            ),
            "probe_train_samples": int(postlocal_logit_probe_samples),
            "client_aggregation": "macro_mean_over_measured_postlocal_clients",
            "records": pkl_dict['postlocal_feature_geometry'],
        }
        try:
            with open(geometry_temp_path, 'w', encoding='utf-8') as file:
                json.dump(geometry_payload, file, indent=2, ensure_ascii=False)
            os.replace(geometry_temp_path, geometry_result_path)
        finally:
            if os.path.exists(geometry_temp_path):
                os.remove(geometry_temp_path)
        logger.info(f"Saved post-local internal geometry: {geometry_result_path}")

if __name__ == '__main__':
    main()
