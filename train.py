import torch
import torch.optim as optim
import torch.nn as nn
import math
import numpy as np
import torch.nn.functional as F
import copy
import time
import random
from torch.cuda.amp import autocast, GradScaler

UPDATE_STEP_GROUPS = (
    "all",
    "shared_teacher",
    "stem",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
    "teacher_head",
    "branch_private",
)

def _update_step_parameter_groups(name):
    groups = ["all"]
    if name.startswith(("conv1.", "bn1.")):
        groups.extend(("shared_teacher", "stem"))
    elif name.startswith("layer1."):
        groups.extend(("shared_teacher", "layer1"))
    elif name.startswith("layer2."):
        groups.extend(("shared_teacher", "layer2"))
    elif name.startswith("layer3."):
        groups.extend(("shared_teacher", "layer3"))
    elif name.startswith("layer4."):
        groups.extend(("shared_teacher", "layer4"))
    elif name.startswith("fc."):
        groups.extend(("shared_teacher", "teacher_head"))
    elif any(token in name for token in ("bottleneck", "middle_fc", "downsample")):
        groups.append("branch_private")
    return groups

def _install_update_step_tracker(optimizer, model, client_id, args):
    if not getattr(args, "log_update_step_size", False):
        return None

    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    original_step = optimizer.step
    records = []
    pending_common_ce = None

    def stage_common_ce(loss):
        nonlocal pending_common_ce
        if not getattr(args, "log_update_step_common_ce", False):
            return
        shared = [
            (name, parameter)
            for name, parameter in named_parameters
            if "shared_teacher" in _update_step_parameter_groups(name)
        ]
        gradients = torch.autograd.grad(
            loss,
            [parameter for _, parameter in shared],
            retain_graph=True,
            allow_unused=True,
        )
        accumulators = {
            group: {"l2_sq": 0.0, "l2sum": 0.0}
            for group in UPDATE_STEP_GROUPS
        }
        for (name, _), gradient in zip(shared, gradients):
            if gradient is None:
                continue
            tensor_l2 = float(torch.linalg.vector_norm(gradient.detach().float()).item())
            for group in _update_step_parameter_groups(name):
                accumulators[group]["l2_sq"] += tensor_l2 * tensor_l2
                accumulators[group]["l2sum"] += tensor_l2
        pending_common_ce = {
            group: {
                "common_ce_gradient_l2": float(math.sqrt(max(0.0, values["l2_sq"]))),
                "common_ce_gradient_l2sum": float(values["l2sum"]),
            }
            for group, values in accumulators.items()
            if values["l2_sq"] > 0.0
        }

    optimizer._stage_update_step_common_ce = stage_common_ce

    def tracked_step(*step_args, **step_kwargs):
        nonlocal pending_common_ce
        active = [
            (name, parameter, parameter.detach().clone())
            for name, parameter in named_parameters
            if parameter.grad is not None
        ]
        accumulators = {
            group: {
                "fedpart_l2sum": 0.0,
                "l2_sq": 0.0,
                "parameter_l2_sq": 0.0,
                "gradient_l2_sq": 0.0,
                "parameter_tensors": 0,
            }
            for group in UPDATE_STEP_GROUPS
        }

        for name, parameter, before in active:
            parameter_sq = float(torch.sum(before.float() * before.float()).item())
            gradient = parameter.grad.detach()
            gradient_sq = float(torch.sum(gradient.float() * gradient.float()).item())
            for group in _update_step_parameter_groups(name):
                stats = accumulators[group]
                stats["parameter_l2_sq"] += parameter_sq
                stats["gradient_l2_sq"] += gradient_sq
                stats["parameter_tensors"] += 1

        result = original_step(*step_args, **step_kwargs)

        with torch.no_grad():
            for name, parameter, before in active:
                delta = parameter.detach() - before
                tensor_l2 = float(torch.linalg.vector_norm(delta.float()).item())
                delta_sq = tensor_l2 * tensor_l2
                for group in _update_step_parameter_groups(name):
                    stats = accumulators[group]
                    stats["fedpart_l2sum"] += tensor_l2
                    stats["l2_sq"] += delta_sq

        finalized = {}
        for group, stats in accumulators.items():
            if stats["parameter_tensors"] == 0:
                continue
            l2 = math.sqrt(max(0.0, stats["l2_sq"]))
            parameter_l2 = math.sqrt(max(0.0, stats["parameter_l2_sq"]))
            gradient_l2 = math.sqrt(max(0.0, stats["gradient_l2_sq"]))
            finalized[group] = {
                "fedpart_l2sum": float(stats["fedpart_l2sum"]),
                "l2": float(l2),
                "relative_l2": float(l2 / max(parameter_l2, 1e-12)),
                "gradient_l2": float(gradient_l2),
                "parameter_l2": float(parameter_l2),
                "parameter_tensors": int(stats["parameter_tensors"]),
            }
            if pending_common_ce is not None and group in pending_common_ce:
                finalized[group].update(pending_common_ce[group])

        records.append({
            "client_id": int(client_id),
            "local_step": int(len(records)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "groups": finalized,
        })
        pending_common_ce = None
        return result

    optimizer.step = tracked_step
    return records

def _stage_update_step_common_ce(optimizer, loss):
    stage = getattr(optimizer, "_stage_update_step_common_ce", None)
    if stage is not None:
        stage(loss)

from algs.decorr import FedDecorrLoss
from algs.fedrcl import RCLloss
from algs.fedsol import *

from torch.cuda.amp import autocast, GradScaler

def unpack_model_output(out):
    if isinstance(out, tuple) and len(out) == 8:

        return out[4], out[0]
    elif isinstance(out, tuple) and len(out) == 2:

        return out[0], out[1]
    else:

        return None, out

def prepare_scaffold_correction(net, global_control, local_control):
    if global_control is None or local_control is None:
        return None

    correction = {}
    with torch.no_grad():
        for name, param in net.named_parameters():
            if (
                param.requires_grad
                and name in global_control
                and name in local_control
            ):
                c_global = global_control[name].to(
                    device=param.device,
                    dtype=param.dtype,
                )
                c_local = local_control[name].to(
                    device=param.device,
                    dtype=param.dtype,
                )
                correction[name] = c_global - c_local

    return correction

def apply_scaffold_correction(net, correction):
    if correction is None:
        return

    with torch.no_grad():
        for name, param in net.named_parameters():
            if param.grad is not None and name in correction:
                param.grad.add_(correction[name])

def _byot_proxy_temperature(args):
    return max(float(getattr(args, "byot_proxy_temperature", 1.0)), 1e-8)

def compute_sd_loss(out, target, device, args):
    if not getattr(args, 'use_sd', False):
        return 0.0

    temperature = getattr(args, 'temperature', 3.0)
    alpha = getattr(args, 'byot_alpha', 0.3)
    beta = getattr(args, 'byot_beta', 0.1)

    use_adaptive = getattr(args, 'use_adaptive', False)
    use_orthogonal = getattr(args, 'use_orthogonal', False)

    criterion_ce = nn.CrossEntropyLoss().to(device)

    criterion_kl = nn.KLDivLoss(reduction='none').to(device)
    criterion_mse = nn.MSELoss().to(device)

    if isinstance(out, tuple) and len(out) == 8:
        (output, m1, m2, m3, final_fea, f1, f2, f3) = out

        loss_ce = (criterion_ce(m1, target) +
                   criterion_ce(m2, target) +
                   criterion_ce(m3, target))

        loss_kd = 0.0
        if alpha > 0:
            with torch.no_grad():
                teacher_prob = F.softmax(output / temperature, dim=1)

                teacher_pred = output.argmax(dim=1)

            kl_1 = criterion_kl(F.log_softmax(m1 / temperature, dim=1), teacher_prob).sum(dim=1)
            kl_2 = criterion_kl(F.log_softmax(m2 / temperature, dim=1), teacher_prob).sum(dim=1)
            kl_3 = criterion_kl(F.log_softmax(m3 / temperature, dim=1), teacher_prob).sum(dim=1)

            raw_kd_loss = (kl_1 + kl_2 + kl_3) * (temperature ** 2)

            if use_adaptive:

                correct_mask = (teacher_pred == target).float()

                if correct_mask.sum() > 0:
                    loss_kd = (raw_kd_loss * correct_mask).sum() / correct_mask.sum()
                else:
                    loss_kd = 0.0
            else:

                loss_kd = raw_kd_loss.mean()

        loss_feat = 0.0
        if beta > 0:
            student_feats = [f1, f2, f3]
            teacher_feat = final_fea.detach()

            use_cosine = getattr(args, 'use_cosine', False)

            if use_orthogonal:

                t_flat = teacher_feat.view(teacher_feat.size(0), -1)
                for s_feat in student_feats:
                    s_flat = s_feat.view(s_feat.size(0), -1)
                    cos_sim = F.cosine_similarity(s_flat, t_flat, dim=1)
                    loss_feat += torch.abs(cos_sim).mean()

            elif use_cosine:

                t_flat = teacher_feat.view(teacher_feat.size(0), -1)
                for s_feat in student_feats:
                    s_flat = s_feat.view(s_feat.size(0), -1)
                    cos_sim = F.cosine_similarity(s_flat, t_flat, dim=1)

                    loss_feat += (1.0 - cos_sim).mean()

            else:

                for s_feat in student_feats:
                    loss_feat += criterion_mse(s_feat, teacher_feat)

        return (1 - alpha) * loss_ce + alpha * loss_kd + beta * loss_feat

    return 0.0

def compute_fl_regularization(net, global_model, prev_net, x, final_fea, device, args, target=None):
    reg_loss = 0.0

    if getattr(args, 'use_fedprox', False) and global_model is not None:
        proximal_term = 0.0
        for w_local, w_global in zip(net.parameters(), global_model.parameters()):
            proximal_term += (w_local - w_global).pow(2).sum()
        reg_loss += (args.mu / 2) * proximal_term

    if getattr(args, 'use_moon', False) and global_model is not None and prev_net is not None:
        cos = torch.nn.CosineSimilarity(dim=-1)
        feat_s = final_fea.view(final_fea.size(0), -1)
        with torch.no_grad():
            out_g = global_model(x)
            feat_g = out_g[4].view(out_g[4].size(0), -1) if isinstance(out_g, tuple) and len(out_g) == 8 else (out_g[0].view(out_g[0].size(0), -1) if isinstance(out_g, tuple) else out_g.view(out_g.size(0), -1))
            out_p = prev_net(x)
            feat_p = out_p[4].view(out_p[4].size(0), -1) if isinstance(out_p, tuple) and len(out_p) == 8 else (out_p[0].view(out_p[0].size(0), -1) if isinstance(out_p, tuple) else out_p.view(out_p.size(0), -1))
        posi = cos(feat_s, feat_g).reshape(-1, 1)
        nega = cos(feat_s, feat_p).reshape(-1, 1)
        logits_moon = torch.cat((posi, nega), dim=1) / getattr(args, "temperature", 0.5)
        labels_moon = torch.zeros(x.size(0)).long().to(device)
        import torch.nn as nn
        reg_loss += args.mu * nn.CrossEntropyLoss()(logits_moon, labels_moon)

    if getattr(args, 'use_fedrcl', False) and final_fea is not None and target is not None:
        from algs.fedrcl import RCLloss
        criterion_rcl = RCLloss()
        features_norm = F.normalize(final_fea.view(final_fea.size(0), -1), p=2, dim=1)
        cosine_sim_matrix = torch.mm(features_norm, features_norm.t())
        reg_loss += args.mu * criterion_rcl(cosine_sim_matrix=cosine_sim_matrix, x=x, target=target, args=args)

    if getattr(args, 'feddecorr', False) and final_fea is not None:
        from algs.decorr import FedDecorrLoss
        feddecorr = FedDecorrLoss()
        feat_flat = final_fea.view(final_fea.size(0), -1)
        reg_loss += args.feddecorr_coef * feddecorr(feat_flat)

    return reg_loss

def _extract_dataset_targets(dataset):
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        parent_targets = _extract_dataset_targets(dataset.dataset)
        if parent_targets is not None:
            return parent_targets[dataset.indices]

    for attr in ("targets", "target", "labels"):
        if hasattr(dataset, attr):
            targets = getattr(dataset, attr)
            if isinstance(targets, torch.Tensor):
                return targets.detach().cpu().numpy()
            return np.asarray(targets)

    if hasattr(dataset, "samples"):
        return np.asarray([sample[1] for sample in dataset.samples])

    return None

def _clamp_unit(value):
    return min(max(float(value), 0.0), 1.0)

def _normalized_js_divergence(first, second):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.size == 0 or second.size == 0 or first.shape != second.shape:
        return 0.0

    first = np.clip(first, 0.0, None)
    second = np.clip(second, 0.0, None)
    first_total = float(first.sum())
    second_total = float(second.sum())
    if first_total <= 0.0 or second_total <= 0.0:
        return 0.0

    first /= first_total
    second /= second_total
    mixture = 0.5 * (first + second)
    kl_first = np.sum(first * np.log((first + 1e-12) / (mixture + 1e-12)))
    kl_second = np.sum(second * np.log((second + 1e-12) / (mixture + 1e-12)))
    return _clamp_unit(0.5 * (kl_first + kl_second) / math.log(2.0))

def _get_client_label_distribution(train_dataloader, args, num_classes):
    targets = _extract_dataset_targets(train_dataloader.dataset)
    if targets is None or len(targets) == 0:
        return None

    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    smoothing = max(float(getattr(args, "byot_client_skew_label_smoothing", 0.0)), 0.0)
    if smoothing > 0.0:
        counts += smoothing
    total = float(counts.sum())
    return None if total <= 0.0 else counts / total

def _get_global_label_distribution(args, num_classes):
    values = getattr(args, "byot_client_skew_global_label_probs", None)
    if values is None:
        return None
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size != num_classes:
        return None
    total = float(values.sum())
    return None if total <= 0.0 else values / total

def _infer_num_classes_from_targets(targets, args):
    configured = getattr(args, "num_classes", None)
    if configured is not None:
        try:
            configured = int(configured)
            if configured > 0:
                return configured
        except (TypeError, ValueError):
            pass

    if targets is None or len(targets) == 0:
        return 1
    return max(int(np.max(targets)) + 1, 1)

def get_effective_byot_alpha(train_dataloader, args):
    base_alpha = float(getattr(args, "byot_alpha", 0.15))
    alpha = base_alpha

    schedule = getattr(args, "byot_round_lambda_schedule", "none")
    if schedule != "none":
        total_rounds = max(int(getattr(args, "round", 1)), 1)
        warmup_rounds = int(getattr(args, "byot_round_lambda_warmup", 0))
        if warmup_rounds <= 0:
            warmup_rounds = total_rounds

        current_round = int(getattr(args, "current_round", 0))
        progress = _clamp_unit(current_round / max(1, warmup_rounds))

        if schedule == "linear":
            schedule_scale = progress
        elif schedule == "cosine":
            schedule_scale = 0.5 - 0.5 * np.cos(np.pi * progress)
        else:
            schedule_scale = 1.0

        min_alpha = float(getattr(args, "byot_round_lambda_min", 0.0))
        alpha = min_alpha + (base_alpha - min_alpha) * schedule_scale

    if getattr(args, "beta_aware_byot_alpha", False):
        partition = getattr(args, "partition", "")
        if partition == "iid":
            beta_scale = 1.0
        elif partition == "noniid":
            beta = max(float(getattr(args, "beta", 0.0)), 0.0)
            beta_ref = max(float(getattr(args, "alpha_beta_ref", 0.5)), 1e-8)
            min_scale = _clamp_unit(getattr(args, "alpha_min_scale", 0.2))
            beta_scale = max(min_scale, min(1.0, beta / beta_ref))
        else:
            beta_scale = 1.0
        alpha *= beta_scale

    if getattr(args, "adaptive_byot_alpha", False):
        targets = _extract_dataset_targets(train_dataloader.dataset)
        if targets is None or len(targets) == 0:
            return alpha

        targets = np.asarray(targets, dtype=np.int64).reshape(-1)
        num_classes = _infer_num_classes_from_targets(targets, args)
        counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
        probs = counts[counts > 0] / max(1.0, counts.sum())

        if num_classes <= 1 or len(probs) == 0:
            entropy_norm = 0.0
        else:
            entropy = -np.sum(probs * np.log(probs + 1e-12))
            entropy_norm = float(entropy / np.log(num_classes))
            entropy_norm = _clamp_unit(entropy_norm)

        min_scale = _clamp_unit(getattr(args, "alpha_min_scale", 0.2))
        power = max(float(getattr(args, "alpha_entropy_power", 1.0)), 1e-8)
        entropy_scale = min_scale + (1.0 - min_scale) * (entropy_norm ** power)
        alpha *= entropy_scale

    alpha *= float(getattr(args, "byot_server_lambda_scale", 1.0))

    return alpha

def _forward_teacher_logits(model, x):
    if hasattr(model, "forward_teacher"):
        out = model.forward_teacher(x)
        return out[-1] if isinstance(out, tuple) else out
    out = model(x)
    if isinstance(out, tuple) and len(out) == 8:
        return out[0]
    if isinstance(out, tuple):
        return out[-1]
    return out

def fedgkd_distillation_loss(student_logits, x, teacher_model, args):
    if teacher_model is None:
        return student_logits.new_zeros(())

    coefficient = float(
        getattr(args, "fedgkd_distillation_coefficient", 0.1)
    )
    if coefficient == 0.0:
        return student_logits.new_zeros(())

    temperature = float(getattr(args, "fedgkd_temperature", 1.0))
    with torch.no_grad():
        teacher_logits = _forward_teacher_logits(teacher_model, x)

    return coefficient * (temperature ** 2) * F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    )

def estimate_client_skew_reliability(net, train_dataloader, device, args, teacher_net=None):
    proxy = getattr(args, "byot_client_skew_proxy", "none")
    if proxy == "none":
        return 1.0

    if proxy in {"prediction_entropy", "prediction_mutual_info", "prediction_js_global"}:
        source_net = teacher_net if teacher_net is not None else net
        temperature = _byot_proxy_temperature(args)
        log_entropy_components = bool(
            getattr(args, "byot_log_prediction_entropy_components", False)
        )
        need_entropy_components = log_entropy_components or proxy == "prediction_mutual_info"
        was_training = source_net.training
        source_net.eval()
        prob_sum = None
        total = 0
        sample_entropy_sum = 0.0
        with torch.no_grad():
            for x, _ in train_dataloader:
                x = x.to(device, non_blocking=True)
                logits = _forward_teacher_logits(source_net, x)
                probs = F.softmax(logits / temperature, dim=1)
                batch_sum = probs.sum(dim=0)
                prob_sum = batch_sum if prob_sum is None else prob_sum + batch_sum
                total += int(probs.size(0))
                if need_entropy_components:
                    sample_entropy_sum += float(
                        (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)).sum().item()
                    )
        if was_training:
            source_net.train()
        if prob_sum is None or total <= 0:
            return 1.0

        mean_prob = (prob_sum / float(total)).detach().cpu().numpy().astype(np.float64)
        num_classes = max(int(prob_sum.numel()), 2)
        if proxy in {"prediction_entropy", "prediction_mutual_info"}:
            nonzero_prob = mean_prob[mean_prob > 0]
            entropy = -np.sum(nonzero_prob * np.log(nonzero_prob + 1e-12))
            marginal_entropy = _clamp_unit(entropy / np.log(num_classes))
            mean_sample_entropy = _clamp_unit(
                sample_entropy_sum / float(total) / np.log(num_classes)
            )
            prediction_mutual_info = _clamp_unit(marginal_entropy - mean_sample_entropy)
            reliability = (
                prediction_mutual_info if proxy == "prediction_mutual_info" else marginal_entropy
            )
            if log_entropy_components:
                args._last_client_skew_proxy_stats = {
                    "proxy_temperature": temperature,
                    "prediction_entropy": marginal_entropy,
                    "sample_entropy": _clamp_unit(mean_sample_entropy),
                    "prediction_mutual_info": prediction_mutual_info,
                }
        else:
            global_prob = _get_global_label_distribution(args, int(prob_sum.numel()))
            if global_prob is None:
                return 1.0
            reliability = 1.0 - _normalized_js_divergence(mean_prob, global_prob)
    else:
        targets = _extract_dataset_targets(train_dataloader.dataset)
        if targets is None or len(targets) == 0:
            return 1.0

        targets = np.asarray(targets, dtype=np.int64).reshape(-1)
        num_classes = _infer_num_classes_from_targets(targets, args)
        counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
        total = counts.sum()
        if total <= 0.0:
            return 1.0

        probs = counts[counts > 0] / total
        if proxy == "label_entropy":
            if num_classes <= 1 or len(probs) == 0:
                reliability = 0.0
            else:
                entropy = -np.sum(probs * np.log(probs + 1e-12))
                reliability = entropy / np.log(num_classes)
        elif proxy == "label_js_global":
            local_prob = _get_client_label_distribution(train_dataloader, args, num_classes)
            global_prob = _get_global_label_distribution(args, num_classes)
            if local_prob is None or global_prob is None:
                return 1.0
            reliability = 1.0 - _normalized_js_divergence(local_prob, global_prob)
        elif proxy == "max_concentration":
            reliability = 1.0 - float(counts.max() / total)
            if num_classes > 1:
                reliability = reliability / (1.0 - 1.0 / num_classes)
        else:
            return 1.0

    return _clamp_unit(reliability)

def get_client_skew_scale_from_reliability(reliability, args):
    reliability = _clamp_unit(reliability)
    power = max(float(getattr(args, "byot_client_skew_power", 1.0)), 1e-8)
    min_scale = _clamp_unit(getattr(args, "byot_client_skew_min_scale", 0.0))
    max_scale = max(float(getattr(args, "byot_client_skew_max_scale", 10.0)), min_scale)
    powered = reliability ** power

    correction_mode = getattr(args, "byot_client_skew_correction_mode", "multiply")
    if correction_mode == "normalize":
        norm_value = max(float(getattr(args, "byot_client_skew_norm_value", 1.0)), 1e-8)
        scale = powered / norm_value
    elif correction_mode == "residual":
        center = float(getattr(args, "byot_client_skew_center", 1.0))
        gamma = float(getattr(args, "byot_client_skew_gamma", 1.0))
        scale = 1.0 + gamma * (powered - center)
    elif correction_mode == "soft_relax":

        tau = _clamp_unit(getattr(args, "byot_client_skew_soft_tau", 0.80))
        temperature = max(float(getattr(args, "byot_client_skew_soft_temperature", 0.05)), 1e-8)
        logit = max(min((reliability - tau) / temperature, 60.0), -60.0)
        gate = 1.0 / (1.0 + math.exp(-logit))
        scale = (1.0 - gate) * powered + gate
    else:
        scale = min_scale + (1.0 - min_scale) * powered

    return min(max(scale, min_scale), max_scale)

def get_client_skew_scale(net, train_dataloader, device, args):
    reliability = estimate_client_skew_reliability(net, train_dataloader, device, args)
    return get_client_skew_scale_from_reliability(reliability, args)

def estimate_client_branch_need_gates(
    net, train_dataloader, device, args, teacher_net=None
):
    proxy = str(getattr(args, "byot_branch_need_proxy", "none") or "none")
    if proxy == "none":
        args._last_client_branch_need_stats = None
        return None
    if proxy not in {"constant", "js", "js_client", "l2", "advantage", "combined"}:
        raise ValueError(f"Unknown --byot_branch_need_proxy: {proxy}")

    temperature = float(getattr(args, "byot_branch_need_temperature", 0.0))
    if temperature <= 0.0:
        temperature = _byot_proxy_temperature(args)
    gain = max(float(getattr(args, "byot_branch_need_gain", 1.0)), 0.0)
    min_gate = _clamp_unit(getattr(args, "byot_branch_need_min_gate", 0.0))
    if proxy == "constant":
        gate_value = min(max(gain, min_gate), 1.0)
        gates = torch.full((3,), gate_value, dtype=torch.float32, device=device)
        args._last_client_branch_need_stats = {
            "proxy": proxy,
            "temperature": float(temperature),
            "gain": float(gain),
            "min_gate": float(min_gate),
            "sample_count": 0,
            **{f"raw_B{index + 1}": 1.0 for index in range(3)},
            **{f"gate_B{index + 1}": float(gate_value) for index in range(3)},
        }
        return gates
    teacher_net = teacher_net if teacher_net is not None else net
    was_training = bool(net.training)
    teacher_was_training = bool(teacher_net.training)
    net.eval()
    teacher_net.eval()
    score_sums = torch.zeros(3, dtype=torch.float64, device=device)
    total = 0

    try:
        with torch.no_grad():
            for x, target in train_dataloader:
                x = x.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True).long()
                out = net(x)
                if not (isinstance(out, tuple) and len(out) == 8):
                    raise ValueError(
                        "--byot_branch_need_proxy requires a BYOT model with "
                        "final/B1/B2/B3 logits."
                    )
                teacher_logits = (
                    out[0]
                    if teacher_net is net
                    else _forward_teacher_logits(teacher_net, x)
                )
                teacher_prob = F.softmax(teacher_logits.float() / temperature, dim=1)
                if proxy in {"js", "js_client", "combined"}:
                    teacher_log = teacher_prob.clamp_min(1e-12).log()
                if proxy in {"advantage", "combined"}:
                    teacher_y = teacher_prob.gather(1, target[:, None]).squeeze(1)
                branch_scores = []
                for branch_logits in out[1:4]:
                    branch_prob = F.softmax(
                        branch_logits.float() / temperature, dim=1
                    )
                    if proxy in {"js", "js_client", "combined"}:
                        branch_log = branch_prob.clamp_min(1e-12).log()
                        midpoint = 0.5 * (teacher_prob + branch_prob)
                        midpoint_log = midpoint.clamp_min(1e-12).log()
                        js = 0.5 * (
                            (teacher_prob * (teacher_log - midpoint_log)).sum(dim=1)
                            + (branch_prob * (branch_log - midpoint_log)).sum(dim=1)
                        ) / math.log(2.0)
                        js = js.clamp(0.0, 1.0)
                    if proxy in {"advantage", "combined"}:
                        branch_y = branch_prob.gather(
                            1, target[:, None]
                        ).squeeze(1)
                        advantage = (teacher_y - branch_y).clamp_min(0.0)

                    if proxy in {"js", "js_client"}:
                        score = js
                    elif proxy == "l2":
                        score = 0.5 * (branch_prob - teacher_prob).square().sum(dim=1)
                    elif proxy == "advantage":
                        score = advantage
                    else:
                        score = js * advantage
                    branch_scores.append(score)

                score_sums += torch.stack(
                    [score.double().sum() for score in branch_scores]
                )
                total += int(target.numel())
    finally:
        net.train(was_training)
        if teacher_net is not net:
            teacher_net.train(teacher_was_training)

    if total <= 0:
        args._last_client_branch_need_stats = None
        return None

    raw_scores = (score_sums / float(total)).float()
    if proxy == "l2":

        raw_scores = raw_scores.clamp(0.0, 1.0).sqrt()
    if proxy == "js_client":

        client_raw_score = raw_scores.mean()
        client_gate = (gain * client_raw_score).clamp(min=min_gate, max=1.0)
        gates = client_gate.expand_as(raw_scores).clone()
    else:
        client_raw_score = None
        client_gate = None
        gates = (gain * raw_scores).clamp(min=min_gate, max=1.0)
    args._last_client_branch_need_stats = {
        "proxy": proxy,
        "temperature": float(temperature),
        "gain": float(gain),
        "min_gate": float(min_gate),
        "sample_count": int(total),
        **{
            f"raw_B{index + 1}": float(raw_scores[index].item())
            for index in range(3)
        },
        **{
            f"gate_B{index + 1}": float(gates[index].item())
            for index in range(3)
        },
    }
    if client_raw_score is not None:
        args._last_client_branch_need_stats.update({
            "raw_client_mean": float(client_raw_score.item()),
            "gate_client": float(client_gate.item()),
        })
    return gates.to(device)

def get_byot_lambda_granularity_gate(skew_reliability, args):
    mode = getattr(args, "byot_lambda_gate_mode", "none")
    if mode == "none":
        return 0.0

    if getattr(args, "byot_lambda_gate_scope", "client") == "round":
        skew_reliability = float(getattr(args, "byot_lambda_gate_global_reliability", skew_reliability))

    tau = _clamp_unit(getattr(args, "byot_lambda_gate_tau", 0.75))

    if mode == "hard":
        gate = 1.0 if float(skew_reliability) < tau else 0.0
    elif mode == "soft":
        temperature = max(float(getattr(args, "byot_lambda_gate_temperature", 0.05)), 1e-8)
        gate = 1.0 / (1.0 + math.exp((float(skew_reliability) - tau) / temperature))
    else:
        return 0.0

    warmup = int(getattr(args, "byot_lambda_gate_warmup", 0))
    if warmup > 0:
        current_round = int(getattr(args, "current_round", 0))
        gate *= _clamp_unit(current_round / max(1, warmup))
    return _clamp_unit(gate)

def get_byot_branch_alphas(args, device):
    raw = str(getattr(args, "byot_branch_alphas", "") or "").strip()
    if not raw:
        return None

    values = [v.strip() for v in raw.split(",") if v.strip()]
    if len(values) != 3:
        raise ValueError("--byot_branch_alphas must contain exactly three comma-separated values for B1,B2,B3.")

    alphas = torch.tensor([_clamp_unit(float(v)) for v in values], dtype=torch.float32, device=device)
    return alphas

def get_byot_active_branch_indices(args):
    raw = str(getattr(args, "byot_active_branches", "1,2,3") or "1,2,3").strip()
    if raw.lower() in {"none", "off", "0"}:

        return []
    values = [v.strip() for v in raw.split(",") if v.strip()]
    if not values:
        raise ValueError("--byot_active_branches must contain at least one branch id from 1,2,3.")

    indices = []
    for value in values:
        branch_id = int(value)
        if branch_id < 1 or branch_id > 3:
            raise ValueError("--byot_active_branches only supports branch ids 1,2,3.")
        idx = branch_id - 1
        if idx not in indices:
            indices.append(idx)
    return indices

def get_label_entropy_norm(train_dataloader, args):
    targets = _extract_dataset_targets(train_dataloader.dataset)
    if targets is None or len(targets) == 0:
        return 1.0

    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    num_classes = int(getattr(args, "num_classes", max(int(targets.max()) + 1, 1)))
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    probs = counts[counts > 0] / max(1.0, counts.sum())

    if num_classes <= 1 or len(probs) == 0:
        return 0.0

    entropy = -np.sum(probs * np.log(probs + 1e-12))
    return _clamp_unit(entropy / np.log(num_classes))

def get_byot_gated_active_branch_indices(train_dataloader, args):
    gate = getattr(args, "byot_branch_gate", "none")
    if gate == "none":
        return get_byot_active_branch_indices(args), None

    entropy_norm = get_label_entropy_norm(train_dataloader, args)
    b1_threshold = _clamp_unit(getattr(args, "branch_entropy_b1_threshold", 0.5))

    if gate == "entropy_no_off":
        if entropy_norm < b1_threshold:
            return [0], entropy_norm
        return [0, 1, 2], entropy_norm

    if gate == "entropy_3stage":
        off_threshold = _clamp_unit(getattr(args, "branch_entropy_off_threshold", 0.2))
        if entropy_norm < off_threshold:
            return [], entropy_norm
        if entropy_norm < b1_threshold:
            return [0], entropy_norm
        return [0, 1, 2], entropy_norm

    return get_byot_active_branch_indices(args), entropy_norm

def branch_weighted_byot_loss(ce_losses, kd_losses, branch_alphas):
    loss = 0.0
    for ce_loss, kd_loss, branch_alpha in zip(ce_losses, kd_losses, branch_alphas):
        loss = loss + (1.0 - branch_alpha) * ce_loss + branch_alpha * kd_loss
    return loss

def reduce_active_branch_loss(loss, active_branch_indices, args):
    if getattr(args, "byot_branch_loss_reduction", "sum") == "mean":
        loss = loss / max(1, len(active_branch_indices))

    scale = getattr(
        args,
        "_byot_branch_loss_scale",
        getattr(args, "byot_branch_loss_scale", 1.0),
    )
    return loss * float(scale)

TRAIN_BRANCH_FREQ_GROUPS = ("low", "mid", "high")
TRAIN_BRANCH_FREQ_METRICS = (
    "true_label_prob",
    "entropy_norm",
    "confidence",
    "acc",
    "teacher_js",
    "prob_mass_low",
    "prob_mass_mid",
    "prob_mass_high",
    "high_low_mass_ratio",
    "local_count",
    "local_ratio",
)

def _dataset_targets_array(dataset):
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        return np.asarray(targets, dtype=np.int64)
    if hasattr(dataset, "target"):
        targets = dataset.target
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        return np.asarray(targets, dtype=np.int64)
    if hasattr(dataset, "samples"):
        return np.asarray([sample[1] for sample in dataset.samples], dtype=np.int64)
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base_targets = _dataset_targets_array(dataset.dataset)
        return base_targets[np.asarray(dataset.indices, dtype=np.int64)]
    if hasattr(dataset, "dataset") and hasattr(dataset, "dataidxs"):
        base_targets = _dataset_targets_array(dataset.dataset)
        return base_targets[np.asarray(dataset.dataidxs, dtype=np.int64)]
    return np.asarray([int(dataset[idx][1]) for idx in range(len(dataset))], dtype=np.int64)

def get_local_class_counts(train_dataloader, args, device):
    if train_dataloader is None or getattr(train_dataloader, "dataset", None) is None:
        return None, None, None
    num_classes = int(getattr(args, "num_classes", 0) or 0)
    if num_classes <= 0:
        return None, None, None
    targets = _dataset_targets_array(train_dataloader.dataset)
    if targets.size == 0:
        return None, None, None
    counts_np = np.bincount(targets, minlength=num_classes).astype(np.float32)
    counts = torch.tensor(counts_np, device=device)
    total = float(counts.sum().detach().item())
    expected = total / max(float(num_classes), 1.0)
    return counts, total, expected

def init_train_branch_freq_stats():
    stats = {}
    for group in TRAIN_BRANCH_FREQ_GROUPS:
        for branch_idx in (1, 2, 3):
            prefix = f"train_branch_freq_{group}_b{branch_idx}"
            stats[f"{prefix}_count"] = 0.0
            for metric in TRAIN_BRANCH_FREQ_METRICS:
                stats[f"{prefix}_{metric}"] = 0.0
    return stats

def update_train_branch_freq_stats(
    stats, branch_logits, teacher_prob, target, class_counts, expected_count, args
):
    if stats is None or class_counts is None or expected_count is None or expected_count <= 0.0:
        return
    low_ratio = float(getattr(args, "train_branch_freq_low_ratio", 0.5))
    high_ratio = float(getattr(args, "train_branch_freq_high_ratio", 1.5))
    temperature = float(getattr(args, "temperature", 0.5))
    num_classes = max(int(teacher_prob.size(1)), 2)
    log_c = math.log(num_classes)

    with torch.no_grad():
        target_counts = class_counts[target].float()
        local_ratio = target_counts / max(float(expected_count), 1e-12)
        group_masks = {
            "low": local_ratio < low_ratio,
            "mid": (local_ratio >= low_ratio) & (local_ratio <= high_ratio),
            "high": local_ratio > high_ratio,
        }
        class_ratio = class_counts.float() / max(float(expected_count), 1e-12)
        class_group_masks = {
            "low": class_ratio < low_ratio,
            "mid": (class_ratio >= low_ratio) & (class_ratio <= high_ratio),
            "high": class_ratio > high_ratio,
        }

        for branch_idx, logits in enumerate(branch_logits, start=1):
            branch_prob = F.softmax(logits / temperature, dim=1)
            entropy_norm = -(branch_prob * torch.log(branch_prob + 1e-8)).sum(dim=1) / log_c
            true_label_prob = branch_prob.gather(1, target.view(-1, 1)).squeeze(1).clamp(0.0, 1.0)
            confidence, pred = branch_prob.max(dim=1)
            mix = 0.5 * (teacher_prob + branch_prob)
            kl_teacher = (
                teacher_prob * (torch.log(teacher_prob + 1e-8) - torch.log(mix + 1e-8))
            ).sum(dim=1)
            kl_branch = (
                branch_prob * (torch.log(branch_prob + 1e-8) - torch.log(mix + 1e-8))
            ).sum(dim=1)
            teacher_js = 0.5 * (kl_teacher + kl_branch) / log_c
            acc = (pred == target).float()
            prob_mass = {}
            for group, class_mask in class_group_masks.items():
                if class_mask.any():
                    prob_mass[group] = branch_prob[:, class_mask].sum(dim=1)
                else:
                    prob_mass[group] = torch.zeros_like(true_label_prob)
            high_low_mass_ratio = prob_mass["high"] / (prob_mass["low"] + 1e-8)

            values = {
                "true_label_prob": true_label_prob,
                "entropy_norm": entropy_norm,
                "confidence": confidence,
                "acc": acc,
                "teacher_js": teacher_js,
                "prob_mass_low": prob_mass["low"],
                "prob_mass_mid": prob_mass["mid"],
                "prob_mass_high": prob_mass["high"],
                "high_low_mass_ratio": high_low_mass_ratio,
                "local_count": target_counts,
                "local_ratio": local_ratio,
            }
            for group, mask in group_masks.items():
                if not mask.any():
                    continue
                prefix = f"train_branch_freq_{group}_b{branch_idx}"
                count = float(mask.float().sum().detach().item())
                stats[f"{prefix}_count"] += count
                for metric, tensor in values.items():
                    stats[f"{prefix}_{metric}"] += float(tensor[mask].sum().detach().item())

def finalize_train_branch_freq_stats(stats):
    if not stats:
        return {}
    finalized = {}
    for group in TRAIN_BRANCH_FREQ_GROUPS:
        for branch_idx in (1, 2, 3):
            prefix = f"train_branch_freq_{group}_b{branch_idx}"
            count = float(stats.get(f"{prefix}_count", 0.0))
            finalized[f"{prefix}_count"] = count
            for metric in TRAIN_BRANCH_FREQ_METRICS:
                key = f"{prefix}_{metric}"
                finalized[key] = (stats.get(key, 0.0) / count) if count > 0 else None
    return finalized

def merge_train_branch_freq_stats(total, update):
    if not update:
        return
    for group in TRAIN_BRANCH_FREQ_GROUPS:
        for branch_idx in (1, 2, 3):
            prefix = f"train_branch_freq_{group}_b{branch_idx}"
            count_key = f"{prefix}_count"
            count = float(update.get(count_key, 0.0) or 0.0)
            total[count_key] = total.get(count_key, 0.0) + count
            for metric in TRAIN_BRANCH_FREQ_METRICS:
                key = f"{prefix}_{metric}"
                value = update.get(key)
                if value is not None:
                    total[key] = total.get(key, 0.0) + float(value) * count

def get_batch_byot_alpha(alpha, output, branch_outputs, target, args):
    proxy = getattr(args, "byot_alpha_proxy", "none")
    if proxy == "none":
        return alpha

    min_scale = _clamp_unit(getattr(args, "alpha_min_scale", 0.2))

    with torch.no_grad():
        teacher_prob = F.softmax(output / _byot_proxy_temperature(args), dim=1)
        teacher_conf, teacher_pred = teacher_prob.max(dim=1)

        if proxy == "teacher_conf":
            proxy_score = teacher_conf.mean()
        elif proxy == "teacher_entropy":
            num_classes = max(output.size(1), 2)
            entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1)
            certainty = 1.0 - entropy / math.log(num_classes)
            proxy_score = certainty.clamp(0.0, 1.0).mean()
        elif proxy == "branch_agreement":
            agreements = []
            for branch_out in branch_outputs:
                branch_pred = branch_out.argmax(dim=1)
                agreements.append((branch_pred == teacher_pred).float())
            proxy_score = torch.stack(agreements, dim=0).mean()
        elif proxy == "branch_soft_kl":
            scores = []
            log_c = math.log(max(output.size(1), 2))
            for branch_out in branch_outputs:
                branch_prob = F.softmax(branch_out, dim=1)
                kl = (teacher_prob * (torch.log(teacher_prob + 1e-8) - torch.log(branch_prob + 1e-8))).sum(dim=1)
                scores.append((1.0 - kl / log_c).clamp(0.0, 1.0))
            proxy_score = torch.stack(scores, dim=0).mean()
        elif proxy == "branch_js":
            scores = []
            log_c = math.log(max(output.size(1), 2))
            for branch_out in branch_outputs:
                branch_prob = F.softmax(branch_out, dim=1)
                mix = 0.5 * (teacher_prob + branch_prob)
                kl_teacher = (teacher_prob * (torch.log(teacher_prob + 1e-8) - torch.log(mix + 1e-8))).sum(dim=1)
                kl_branch = (branch_prob * (torch.log(branch_prob + 1e-8) - torch.log(mix + 1e-8))).sum(dim=1)
                js = 0.5 * (kl_teacher + kl_branch)
                scores.append((1.0 - js / log_c).clamp(0.0, 1.0))
            proxy_score = torch.stack(scores, dim=0).mean()
        elif proxy == "teacher_correctness":
            proxy_score = (teacher_pred == target).float().mean()
        else:
            return alpha

        scale = min_scale + (1.0 - min_scale) * proxy_score.clamp(0.0, 1.0)

    return alpha * scale

def get_sample_byot_alpha(alpha, teacher_prob, branch_outputs, target, args, proxy_override=None):
    proxy = proxy_override if proxy_override is not None else getattr(args, "byot_sample_proxy", "none")
    if proxy == "none":
        return None

    min_scale = _clamp_unit(getattr(args, "alpha_min_scale", 0.2))

    with torch.no_grad():
        teacher_conf, teacher_pred = teacher_prob.max(dim=1)

        if proxy == "teacher_conf":
            proxy_score = teacher_conf
        elif proxy == "teacher_entropy":
            num_classes = max(teacher_prob.size(1), 2)
            entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1)
            proxy_score = (1.0 - entropy / math.log(num_classes)).clamp(0.0, 1.0)
        elif proxy == "teacher_margin":
            top2 = teacher_prob.topk(k=min(2, teacher_prob.size(1)), dim=1).values
            if top2.size(1) == 1:
                proxy_score = torch.ones_like(top2[:, 0])
            else:
                proxy_score = (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)
        elif proxy == "teacher_label_prob":
            proxy_score = teacher_prob.gather(1, target.view(-1, 1)).squeeze(1).clamp(0.0, 1.0)
        elif proxy == "teacher_label_prob_entropy":
            num_classes = max(teacher_prob.size(1), 2)
            label_prob = teacher_prob.gather(1, target.view(-1, 1)).squeeze(1).clamp(0.0, 1.0)
            entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1)
            confidence = (1.0 - entropy / math.log(num_classes)).clamp(0.0, 1.0)
            proxy_score = label_prob * confidence
        elif proxy in {"teacher_label_prob_branch_js", "teacher_label_prob_entropy_branch_js"}:
            num_classes = max(teacher_prob.size(1), 2)
            log_c = math.log(num_classes)
            label_prob = teacher_prob.gather(1, target.view(-1, 1)).squeeze(1).clamp(0.0, 1.0)
            if proxy == "teacher_label_prob_entropy_branch_js":
                entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1)
                label_prob = label_prob * (1.0 - entropy / log_c).clamp(0.0, 1.0)

            js_scores = []
            for branch_out in branch_outputs:
                branch_prob = F.softmax(branch_out, dim=1)
                mix = 0.5 * (teacher_prob + branch_prob)
                kl_teacher = (teacher_prob * (torch.log(teacher_prob + 1e-8) - torch.log(mix + 1e-8))).sum(dim=1)
                kl_branch = (branch_prob * (torch.log(branch_prob + 1e-8) - torch.log(mix + 1e-8))).sum(dim=1)
                js = 0.5 * (kl_teacher + kl_branch)
                js_scores.append((1.0 - js / log_c).clamp(0.0, 1.0))
            branch_agreement = torch.stack(js_scores, dim=0).mean(dim=0)
            proxy_score = (label_prob * branch_agreement).clamp(0.0, 1.0)
        elif proxy == "teacher_correctness":
            proxy_score = (teacher_pred == target).float()
        elif proxy == "branch_agreement":
            scores = []
            for branch_out in branch_outputs:
                scores.append((branch_out.argmax(dim=1) == teacher_pred).float())
            proxy_score = torch.stack(scores, dim=0).mean(dim=0)
        elif proxy == "branch_soft_kl":
            scores = []
            log_c = math.log(max(teacher_prob.size(1), 2))
            for branch_out in branch_outputs:
                branch_prob = F.softmax(branch_out, dim=1)
                kl = (teacher_prob * (torch.log(teacher_prob + 1e-8) - torch.log(branch_prob + 1e-8))).sum(dim=1)
                scores.append((1.0 - kl / log_c).clamp(0.0, 1.0))
            proxy_score = torch.stack(scores, dim=0).mean(dim=0)
        elif proxy == "branch_js":
            scores = []
            log_c = math.log(max(teacher_prob.size(1), 2))
            for branch_out in branch_outputs:
                branch_prob = F.softmax(branch_out, dim=1)
                mix = 0.5 * (teacher_prob + branch_prob)
                kl_teacher = (teacher_prob * (torch.log(teacher_prob + 1e-8) - torch.log(mix + 1e-8))).sum(dim=1)
                kl_branch = (branch_prob * (torch.log(branch_prob + 1e-8) - torch.log(mix + 1e-8))).sum(dim=1)
                js = 0.5 * (kl_teacher + kl_branch)
                scores.append((1.0 - js / log_c).clamp(0.0, 1.0))
            proxy_score = torch.stack(scores, dim=0).mean(dim=0)
        else:
            return None

        scale = min_scale + (1.0 - min_scale) * proxy_score.clamp(0.0, 1.0)

    return alpha * scale

def weighted_byot_kd_loss(student_logits, teacher_prob, sample_alpha, temperature):
    logp = F.log_softmax(student_logits / temperature, dim=1)
    kl_per_sample = F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1)
    return (sample_alpha * kl_per_sample).mean()

def estimate_client_byot_alpha(
    net, train_dataloader, device, args, fallback_alpha, teacher_net=None
):
    proxy = getattr(args, "byot_client_proxy", "none")
    chance_calibration = getattr(args, "byot_client_reliability_calibration", "none") == "chance"
    if chance_calibration and proxy != "teacher_label_prob":
        raise ValueError("Chance reliability requires the teacher_label_prob client proxy.")
    if proxy == "none":
        args._last_client_reliability_proxy_stats = None
        return fallback_alpha

    alpha_min = float(getattr(args, "byot_client_alpha_min", 0.01))
    alpha_max = float(getattr(args, "byot_client_alpha_max", 0.30))
    if alpha_max < alpha_min:
        alpha_min, alpha_max = alpha_max, alpha_min

    temperature = _byot_proxy_temperature(args)
    teacher_net = teacher_net if teacher_net is not None else net
    was_training = net.training
    teacher_was_training = teacher_net.training
    net.eval()
    teacher_net.eval()

    total_score = 0.0
    total_count = 0
    prediction_sum = None
    label_counts = None
    with torch.no_grad():
        for x, target in train_dataloader:
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True).long()
            out = net(x)
            if not (isinstance(out, tuple) and len(out) == 8):
                continue

            m1, m2, m3 = out[1], out[2], out[3]
            teacher_logits = (
                out[0]
                if teacher_net is net
                else _forward_teacher_logits(teacher_net, x)
            )
            teacher_prob = F.softmax(teacher_logits / temperature, dim=1)

            if chance_calibration:

                sample_alpha = teacher_prob.gather(1, target.reshape(-1, 1))
                batch_prediction_sum = teacher_prob.sum(dim=0, dtype=torch.float64)
                batch_label_counts = F.one_hot(target.reshape(-1), teacher_prob.size(1)).sum(dim=0)
                if prediction_sum is None:
                    prediction_sum, label_counts = batch_prediction_sum, batch_label_counts
                else:
                    prediction_sum.add_(batch_prediction_sum)
                    label_counts.add_(batch_label_counts)
                total_score += float(sample_alpha.sum(dtype=torch.float64).item())
            else:
                sample_alpha = get_sample_byot_alpha(1.0, teacher_prob, [m1, m2, m3], target, args, proxy_override=proxy)
                if sample_alpha is None:
                    continue
                total_score += float(sample_alpha.sum().detach().item())
            total_count += int(sample_alpha.numel())

    if was_training:
        net.train()
    if teacher_net is not net:
        teacher_net.train(teacher_was_training)

    if total_count == 0:
        args._last_client_reliability_proxy_stats = None
        if chance_calibration:
            raise RuntimeError("Chance reliability received no samples from the pre-local loader.")
        return fallback_alpha

    raw_reliability = _clamp_unit(total_score / total_count)
    score = raw_reliability
    chance_stats = {}
    if chance_calibration:
        chance_baseline = _clamp_unit(
            ((prediction_sum / total_count) * (label_counts.to(torch.float64) / total_count)).sum().item()
        )
        classes_observed = int(label_counts.count_nonzero().item())
        degenerate = classes_observed <= 1 or 1.0 - chance_baseline <= 1e-12
        score = 0.0 if degenerate else min(raw_reliability, _clamp_unit(
            (raw_reliability - chance_baseline) / (1.0 - chance_baseline)
        ))
        chance_stats = {
            "chance_baseline": chance_baseline,
            "chance_corrected_reliability": score,
            "chance_degenerate": degenerate,
            "classes_observed": classes_observed,
        }
    reliability_power = max(float(getattr(args, "byot_client_reliability_power", 1.0)), 1e-8)
    reliability = score ** reliability_power
    client_alpha = alpha_min + (alpha_max - alpha_min) * reliability
    args._last_client_reliability_proxy_stats = {
        "proxy": proxy,
        "raw_reliability": float(raw_reliability),
        "reliability": float(reliability),
        "mapped_scale": float(client_alpha),
        "sample_count": int(total_count),
        **chance_stats,
    }
    if getattr(args, "byot_client_alpha_mode", "map") == "multiply":
        return fallback_alpha * client_alpha
    return client_alpha

def _client_prelocal_adaptive_statistics(
    net,
    train_dataloader,
    device,
    args,
    teacher_net=None,
    include_supervision_variability=False,
    include_classifier_snr=False,
):
    include_supervision_variability = include_supervision_variability or include_classifier_snr
    teacher_net = teacher_net if teacher_net is not None else net
    proxy_temperature = _byot_proxy_temperature(args)
    variability_temperature = float(
        getattr(args, "byot_supervision_variability_temperature", 0.0)
    )
    if variability_temperature <= 0.0:
        variability_temperature = _branch_kd_temperature(
            args, "byot_branch_kd_student_temperature"
        )

    active_indices = get_byot_active_branch_indices(args)
    if include_supervision_variability and not active_indices:
        raise ValueError(
            "Supervision variability requires at least one active BYOT branch."
        )

    was_training = bool(net.training)
    teacher_was_training = bool(teacher_net.training)
    net.eval()
    teacher_net.eval()

    sample_count = 0
    q_sum = 0.0
    q_sq_sum = 0.0
    ce_vector_sums = {}
    kd_vector_sums = {}
    ce_squared_norm_sums = {}
    kd_squared_norm_sums = {}
    classifier_snr = None
    if include_classifier_snr:
        from kd_signal_probe import ClassifierKDSNR

        classifier_snr = ClassifierKDSNR(device)

    try:
        with torch.no_grad():
            for x, target in train_dataloader:
                x = x.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True).long()
                out = net(x)
                if not (isinstance(out, tuple) and len(out) == 8):
                    raise ValueError(
                        "Client adaptive signals require a BYOT model with "
                        "final/B1/B2/B3 logits."
                    )

                final_logits = (
                    out[0]
                    if teacher_net is net
                    else _forward_teacher_logits(teacher_net, x)
                )
                reliability_prob = F.softmax(
                    final_logits.float() / proxy_temperature, dim=1
                )
                q = reliability_prob.gather(1, target[:, None]).squeeze(1)
                q_sum += float(q.double().sum().item())
                q_sq_sum += float(q.double().square().sum().item())
                sample_count += int(target.numel())

                if not include_supervision_variability:
                    continue

                kd_teacher_prob = F.softmax(
                    final_logits.float() / variability_temperature, dim=1
                )
                for branch_index in active_indices:
                    branch_logits = out[1 + branch_index].float()
                    ce_gradient = F.softmax(branch_logits, dim=1).clone()
                    ce_gradient.scatter_add_(
                        1,
                        target[:, None],
                        -torch.ones(
                            (target.numel(), 1),
                            dtype=ce_gradient.dtype,
                            device=ce_gradient.device,
                        ),
                    )
                    kd_gradient = (
                        F.softmax(
                            branch_logits / variability_temperature, dim=1
                        )
                        - kd_teacher_prob
                    )
                    if classifier_snr is not None:
                        classifier_snr.update(branch_index, kd_gradient, out[5 + branch_index])

                    ce_batch_sum = ce_gradient.double().sum(dim=0).cpu()
                    kd_batch_sum = kd_gradient.double().sum(dim=0).cpu()
                    if branch_index not in ce_vector_sums:
                        ce_vector_sums[branch_index] = ce_batch_sum
                        kd_vector_sums[branch_index] = kd_batch_sum
                        ce_squared_norm_sums[branch_index] = float(
                            ce_gradient.double().square().sum().item()
                        )
                        kd_squared_norm_sums[branch_index] = float(
                            kd_gradient.double().square().sum().item()
                        )
                    else:
                        ce_vector_sums[branch_index] += ce_batch_sum
                        kd_vector_sums[branch_index] += kd_batch_sum
                        ce_squared_norm_sums[branch_index] += float(
                            ce_gradient.double().square().sum().item()
                        )
                        kd_squared_norm_sums[branch_index] += float(
                            kd_gradient.double().square().sum().item()
                        )
    finally:
        net.train(was_training)
        if teacher_net is not net:
            teacher_net.train(teacher_was_training)

    if sample_count <= 0:
        raise ValueError("Cannot estimate adaptive signals from an empty client loader.")

    mean_reliability = _clamp_unit(q_sum / float(sample_count))
    reliability_variance = max(
        0.0,
        q_sq_sum / float(sample_count) - mean_reliability * mean_reliability,
    )
    variance_upper_bound = mean_reliability * (1.0 - mean_reliability)
    epsilon = max(
        float(getattr(args, "byot_adaptive_signal_epsilon", 1e-12)), 1e-16
    )
    if variance_upper_bound <= epsilon and reliability_variance <= epsilon:
        normalized_dispersion = 0.0
        reliability_consistency = 1.0
    else:
        normalized_dispersion = _clamp_unit(
            reliability_variance / (variance_upper_bound + epsilon)
        )
        reliability_consistency = _clamp_unit(1.0 - normalized_dispersion)

    stats = {
        "sample_count": int(sample_count),
        "teacher_reliability": float(mean_reliability),
        "reliability_variance": float(reliability_variance),
        "reliability_normalized_dispersion": float(normalized_dispersion),
        "reliability_consistency": float(reliability_consistency),
        "proxy_temperature": float(proxy_temperature),
    }

    if include_supervision_variability:
        ce_variabilities = []
        kd_variabilities = []
        inv_count = 1.0 / float(sample_count)
        for branch_index in active_indices:
            ce_mean = ce_vector_sums[branch_index] * inv_count
            kd_mean = kd_vector_sums[branch_index] * inv_count
            ce_variability = max(
                0.0,
                ce_squared_norm_sums[branch_index] * inv_count
                - float(ce_mean.square().sum().item()),
            )
            kd_variability = max(
                0.0,
                kd_squared_norm_sums[branch_index] * inv_count
                - float(kd_mean.square().sum().item()),
            )
            ce_variabilities.append(ce_variability)
            kd_variabilities.append(kd_variability)
            stats[f"ce_variability_b{branch_index + 1}"] = float(ce_variability)
            stats[f"kd_variability_b{branch_index + 1}"] = float(kd_variability)

        mean_ce_variability = float(np.mean(ce_variabilities))
        mean_kd_variability = float(np.mean(kd_variabilities))
        variability_total = mean_ce_variability + mean_kd_variability
        relative_stability = (
            0.5
            if variability_total <= epsilon
            else _clamp_unit(
                mean_ce_variability / (variability_total + epsilon)
            )
        )
        stats.update({
            "ce_variability_mean": mean_ce_variability,
            "kd_variability_mean": mean_kd_variability,
            "relative_supervision_stability": float(relative_stability),
            "variability_temperature": float(variability_temperature),
            "active_branches": ",".join(
                str(branch_index + 1) for branch_index in active_indices
            ),
        })

    if classifier_snr is not None:

        stats.update(classifier_snr.finalize(sample_count, epsilon))

    return stats

def estimate_client_prototype_adaptive_alpha(
    net, train_dataloader, device, args, base_alpha, teacher_net=None
):
    dispersion_mode = str(
        getattr(args, "byot_reliability_dispersion_mode", "none") or "none"
    )
    variability_mode = str(
        getattr(args, "byot_supervision_variability_mode", "none") or "none"
    )
    snr_mode = getattr(args, "byot_kd_snr_mode", "none")
    if sum(mode != "none" for mode in (dispersion_mode, variability_mode, snr_mode)) > 1:
        raise ValueError(
            "Enable only one of reliability dispersion, supervision variability, or KD SNR."
        )
    if dispersion_mode == "none" and variability_mode == "none" and snr_mode == "none":
        return None, None

    stats = _client_prelocal_adaptive_statistics(
        net,
        train_dataloader,
        device,
        args,
        teacher_net=teacher_net,
        include_supervision_variability=variability_mode != "none" or snr_mode != "none",
        include_classifier_snr=snr_mode in {"snr_only", "reliability_snr"},
    )
    reliability = stats["teacher_reliability"]
    if snr_mode != "none":
        signal_scale = reliability if snr_mode != "snr_only" else 1.0
        if snr_mode != "reliability_only":
            signal_scale *= stats["kd_grad_u"]
        variant = snr_mode
        signal_family = "kd_gradient_snr"
    elif dispersion_mode == "mean_only":
        signal_scale = reliability
        variant = "mean_only"
        signal_family = "reliability_dispersion"
    elif dispersion_mode == "mean_dispersion":
        signal_scale = reliability * stats["reliability_consistency"]
        variant = "mean_dispersion"
        signal_family = "reliability_dispersion"
    elif variability_mode == "reliability_only":
        signal_scale = reliability
        variant = "reliability_only"
        signal_family = "supervision_variability"
    elif variability_mode == "reliability_variability":
        signal_scale = reliability * stats["relative_supervision_stability"]
        variant = "reliability_variability"
        signal_family = "supervision_variability"
    else:
        raise ValueError(
            "Unknown prototype adaptive signal mode: "
            f"dispersion={dispersion_mode}, variability={variability_mode}."
        )

    final_alpha = float(base_alpha) * float(signal_scale)
    stats.update({
        "round": int(getattr(args, "current_round", 0)),
        "signal_family": signal_family,
        "variant": variant,
        "base_lambda": float(base_alpha),
        "signal_scale": float(signal_scale),
        "final_lambda": float(final_alpha),
    })
    args._last_client_adaptive_signal_stats = stats
    args._last_client_reliability_proxy_stats = {
        "proxy": "teacher_label_prob",
        "raw_reliability": float(reliability),
        "reliability": float(reliability),
        "mapped_scale": float(final_alpha),
        "sample_count": int(stats["sample_count"]),
    }
    return final_alpha, stats

def estimate_class_byot_alpha(net, train_dataloader, device, args, fallback_alpha):
    proxy = getattr(args, "byot_class_proxy", "none")
    if proxy == "none":
        return None

    alpha_min = float(getattr(args, "byot_class_alpha_min", 0.0))
    alpha_max = float(getattr(args, "byot_class_alpha_max", 1.0))
    if alpha_max < alpha_min:
        alpha_min, alpha_max = alpha_max, alpha_min

    num_classes = int(getattr(args, "num_classes", 100))
    smoothing = max(float(getattr(args, "byot_class_count_smoothing", 1.0)), 0.0)
    temperature = _byot_proxy_temperature(args)

    counts = torch.zeros(num_classes, device=device)
    score_sums = torch.zeros(num_classes, device=device)

    was_training = net.training
    net.eval()

    with torch.no_grad():
        for x, target in train_dataloader:
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True).long()
            out = net(x)
            if not (isinstance(out, tuple) and len(out) == 8):
                continue

            output = out[0]
            teacher_prob = F.softmax(output / temperature, dim=1)
            bincount = torch.bincount(target, minlength=num_classes).float()
            counts += bincount

            if proxy in {"teacher_label_prob", "teacher_label_prob_count"}:
                label_prob = teacher_prob.gather(1, target.view(-1, 1)).squeeze(1).clamp(0.0, 1.0)
                score_sums.scatter_add_(0, target, label_prob)
            elif proxy == "teacher_correctness":
                teacher_pred = teacher_prob.argmax(dim=1)
                correctness = (teacher_pred == target).float()
                score_sums.scatter_add_(0, target, correctness)

    if was_training:
        net.train()

    if counts.sum().item() <= 0:
        return None

    count_reliability = (counts + smoothing) / (counts.max().clamp_min(1.0) + smoothing)
    count_reliability = count_reliability.clamp(0.0, 1.0)

    if proxy == "label_count":
        reliability = count_reliability
    elif proxy in {"teacher_label_prob", "teacher_correctness"}:
        reliability = torch.where(counts > 0, score_sums / counts.clamp_min(1.0), torch.zeros_like(counts))
        reliability = reliability.clamp(0.0, 1.0)
    elif proxy == "teacher_label_prob_count":
        label_reliability = torch.where(counts > 0, score_sums / counts.clamp_min(1.0), torch.zeros_like(counts))
        reliability = (label_reliability.clamp(0.0, 1.0) * count_reliability).clamp(0.0, 1.0)
    else:
        return None

    class_alpha = alpha_min + (alpha_max - alpha_min) * reliability
    if getattr(args, "byot_class_alpha_mode", "map") == "multiply":
        class_alpha = fallback_alpha * class_alpha
    return class_alpha.detach()

def fedavg(
    net,
    train_dataloader,
    optimizer,
    device,
    args,
    fedgkd_teacher=None,
):
    criterion = nn.CrossEntropyLoss()
    feddecorr = FedDecorrLoss()

    total_loss = 0.0
    completed_steps = 0

    def update(batch):
        nonlocal total_loss, completed_steps
        x, target = batch
        x, target = x.to(device), target.to(device)
        optimizer.zero_grad()
        target = target.long()

        if hasattr(net, "forward_teacher") and not getattr(args, 'use_sd', False):
            features, out = net.forward_teacher(x)
            raw_out = (features, out)
        else:
            raw_out = net(x)
            features, out = unpack_model_output(raw_out)

        loss = criterion(out, target)
        _stage_update_step_common_ce(optimizer, loss)

        if getattr(args, "use_fedgkd", False):
            loss = loss + fedgkd_distillation_loss(
                out, x, fedgkd_teacher, args
            )

        if getattr(args, 'use_sd', False):
            loss += compute_sd_loss(raw_out, target, device, args)

        total_loss += loss.item()

        if args.feddecorr and features is not None:
            loss_feddecorr = feddecorr(features)
            loss = loss + args.feddecorr_coef * loss_feddecorr

        loss.backward()
        optimizer.step()

        completed_steps += 1

    requested_steps = int(getattr(args, 'local_steps_per_round', 0))
    if requested_steps > 0:
        iterator = iter(train_dataloader)
        while completed_steps < requested_steps:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_dataloader)
                batch = next(iterator)
            update(batch)
    else:
        for epoch in range(args.epochs):
            for batch in train_dataloader:
                update(batch)

    net.zero_grad()

    return total_loss / max(1, completed_steps)

def fedmlb(net, global_model, train_dataloader, optimizer, device, args):
    required = ("forward_fedmlb_features", "forward_fedmlb_suffix")
    if any(not hasattr(net, name) for name in required):
        raise ValueError("--alg fedmlb requires --model resnet18.")
    if any(not hasattr(global_model, name) for name in required):
        raise ValueError("FedMLB global model does not expose the required suffix forward.")

    main_weight = float(getattr(args, "fedmlb_main_ce_weight", 1.0))
    hybrid_ce_weight = float(getattr(args, "fedmlb_hybrid_ce_weight", 1.0))
    hybrid_kd_weight = float(getattr(args, "fedmlb_hybrid_kd_weight", 1.0))
    temperature = float(getattr(args, "fedmlb_temperature", 1.0))
    select_level = int(getattr(args, "fedmlb_select_level", -1))
    grad_clip = float(getattr(args, "fedmlb_grad_clip", 10.0))
    if temperature <= 0.0:
        raise ValueError("--fedmlb_temperature must be positive.")
    if select_level < -1 or select_level > 4:
        raise ValueError("--fedmlb_select_level must be -1 or one of 0,1,2,3,4.")

    criterion = nn.CrossEntropyLoss().to(device)
    total_loss = 0.0
    completed_steps = 0
    net.train()
    global_model.eval()

    for _ in range(args.epochs):
        for x, target in train_dataloader:
            x, target = x.to(device), target.to(device).long()
            optimizer.zero_grad()

            local_features, local_logits = net.forward_fedmlb_features(x)
            hybrid_logits = []
            for level_index, local_feature in enumerate(local_features):
                if select_level != -1 and select_level != level_index:
                    continue
                hybrid_logits.append(
                    global_model.forward_fedmlb_suffix(local_feature, level_index + 1)
                )

            if not hybrid_logits:
                raise RuntimeError("FedMLB produced no active hybrid pathway.")

            main_ce = criterion(local_logits, target)
            _stage_update_step_common_ce(optimizer, main_ce)
            hybrid_ce = sum(criterion(logits, target) for logits in hybrid_logits)
            hybrid_ce = hybrid_ce / len(hybrid_logits)

            hybrid_kd = sum(
                F.kl_div(
                    F.log_softmax(local_logits / temperature, dim=1),
                    F.log_softmax(logits / temperature, dim=1),
                    reduction="batchmean",
                    log_target=True,
                )
                for logits in hybrid_logits
            ) / len(hybrid_logits)

            loss = (
                main_weight * main_ce
                + hybrid_ce_weight * hybrid_ce
                + hybrid_kd_weight * hybrid_kd
            )
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), grad_clip, error_if_nonfinite=True
                )
            elif not all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in net.parameters()
            ):
                raise FloatingPointError(
                    "FedMLB produced a non-finite gradient with gradient clipping disabled."
                )
            optimizer.step()

            total_loss += float(loss.item())
            completed_steps += 1

    net.zero_grad()
    return total_loss / max(1, completed_steps)

def fedrs(net, train_dataloader, optimizer, device, args):
    criterion = nn.CrossEntropyLoss()
    from algs.decorr import FedDecorrLoss
    feddecorr = FedDecorrLoss()

    subset_dataset = train_dataloader.dataset
    if hasattr(subset_dataset, 'dataset'):
        num_classes = subset_dataset.dataset.num_classes
        subset_targets = np.array(subset_dataset.dataset.target)[subset_dataset.indices] if hasattr(subset_dataset, 'indices') else np.array(subset_dataset.dataset.target)
    else:
        num_classes = 100
        subset_targets = np.array(subset_dataset.target)

    class_counts = torch.zeros(num_classes).to(device)
    uniq_val, uniq_count = np.unique(subset_targets, return_counts=True)
    for i, c in enumerate(uniq_val.tolist()): class_counts[c] = uniq_count[i]

    rs_alpha = getattr(args, 'fedrs_alpha', 0.5)
    missing_mask = (class_counts == 0).unsqueeze(0).float()
    scaling_factor = 1.0 - missing_mask * (1.0 - rs_alpha)

    total_loss = 0.0
    for epoch in range(args.epochs):
        for step, (x, target) in enumerate(train_dataloader):
            x, target = x.to(device), target.to(device).long()
            optimizer.zero_grad()

            raw_out = net(x)
            features, out = unpack_model_output(raw_out)

            out = out * scaling_factor
            loss = criterion(out, target)
            total_loss += loss.item()

            if getattr(args, 'feddecorr', False) and features is not None:
                loss_feddecorr = feddecorr(features)
                loss = loss + args.feddecorr_coef * loss_feddecorr

            loss.backward()
            optimizer.step()

    net.zero_grad()
    return total_loss / max(1, len(train_dataloader)) / args.epochs

def fedlc(net, train_dataloader, optimizer, device, args):
    criterion = nn.CrossEntropyLoss()
    from algs.decorr import FedDecorrLoss
    feddecorr = FedDecorrLoss()

    margin = _fedlc_client_margin(train_dataloader, args, device, force=True)

    total_loss = 0.0
    for epoch in range(args.epochs):
        for step, (x, target) in enumerate(train_dataloader):
            x, target = x.to(device), target.to(device).long()
            optimizer.zero_grad()

            raw_out = net(x)
            features, out = unpack_model_output(raw_out)

            out = out - margin
            loss = criterion(out, target)
            total_loss += loss.item()

            if getattr(args, 'feddecorr', False) and features is not None:
                loss_feddecorr = feddecorr(features)
                loss = loss + args.feddecorr_coef * loss_feddecorr

            loss.backward()
            optimizer.step()

    net.zero_grad()
    return total_loss / max(1, len(train_dataloader)) / args.epochs

def fedprox(net, global_model, train_dataloader, optimizer, device, args):
    total_loss = 0.
    total_correct_conf = 0.0
    valid_conf_batches = 0
    total_entropy = 0.0

    net.train()
    criterion = nn.CrossEntropyLoss()
    feddecorr = FedDecorrLoss()
    global_weight_collector = list(global_model.parameters())

    for epoch in range(args.epochs):
        for step, (x, target) in enumerate(train_dataloader):
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            target = target.long()

            raw_out = net(x)
            features, out = unpack_model_output(raw_out)

            loss = criterion(out, target)

            with torch.no_grad():
                prob = F.softmax(out, dim=1)
                entropy = -(prob * torch.log(prob + 1e-8)).sum(dim=1).mean().item()
                total_entropy += entropy

                conf, pred = prob.max(dim=1)
                correct_mask = (pred == target)
                if correct_mask.any():
                    total_correct_conf += conf[correct_mask].mean().item()
                    valid_conf_batches += 1

            if getattr(args, 'use_sd', False):
                loss += compute_sd_loss(raw_out, target, device, args)

            if args.feddecorr and features is not None:
                loss_feddecorr = feddecorr(features)
                loss = loss + args.feddecorr_coef * loss_feddecorr

            fed_prox_reg = 0.0
            for param_index, param in enumerate(net.parameters()):
                fed_prox_reg += ((args.mu / 2) * torch.norm((param - global_weight_collector[param_index])) ** 2)
            loss += fed_prox_reg
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

    net.zero_grad()

    denom = max(1, len(train_dataloader) * getattr(args, "epochs", 1))
    avg_loss = total_loss / denom
    avg_correct_conf = total_correct_conf / max(1, valid_conf_batches)
    avg_entropy = total_entropy / denom

    return avg_loss, avg_correct_conf, avg_entropy

def moon(net, global_model, previous_net, train_dataloader, optimizer, device, args):
    total_loss = 0.
    total_correct_conf = 0.0
    valid_conf_batches = 0
    total_entropy = 0.0

    net.train()
    criterion = nn.CrossEntropyLoss()
    feddecorr = FedDecorrLoss()
    cos = torch.nn.CosineSimilarity(dim=-1)

    for epoch in range(args.epochs):
        for step, (x, target) in enumerate(train_dataloader):
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            target = target.long()

            raw_out1 = net(x)
            features1, out = unpack_model_output(raw_out1)

            with torch.no_grad():
                prob = F.softmax(out, dim=1)
                entropy = -(prob * torch.log(prob + 1e-8)).sum(dim=1).mean().item()
                total_entropy += entropy

                conf, pred = prob.max(dim=1)
                correct_mask = (pred == target)
                if correct_mask.any():
                    total_correct_conf += conf[correct_mask].mean().item()
                    valid_conf_batches += 1

            if features1.dim() > 2:
                features1 = features1.view(features1.size(0), -1)

            with torch.no_grad():
                raw_out2 = global_model(x)
                features2, _ = unpack_model_output(raw_out2)
                if features2.dim() > 2:
                    features2 = features2.view(features2.size(0), -1)

            posi = cos(features1, features2)
            logits = posi.reshape(-1,1)

            with torch.no_grad():
                raw_out3 = previous_net(x)
                features3, _ = unpack_model_output(raw_out3)
                if features3.dim() > 2:
                    features3 = features3.view(features3.size(0), -1)

            nega = cos(features1, features3)
            logits = torch.cat((logits, nega.reshape(-1,1)), dim=1)

            logits /= args.temperature
            labels = torch.zeros(x.size(0)).long().to(device)

            loss2 = args.mu * criterion(logits, labels)
            loss1 = criterion(out, target)
            loss = loss1 + loss2

            if getattr(args, 'use_sd', False):
                loss += compute_sd_loss(raw_out1, target, device, args)

            if args.feddecorr and features1 is not None:
                loss_feddecorr = feddecorr(features1)
                loss = loss + args.feddecorr_coef * loss_feddecorr

            total_loss += loss.item()

            loss.backward()
            optimizer.step()

    net.zero_grad()

    denom = max(1, len(train_dataloader) * getattr(args, "epochs", 1))
    avg_loss = total_loss / denom
    avg_correct_conf = total_correct_conf / max(1, valid_conf_batches)
    avg_entropy = total_entropy / denom

    return avg_loss, avg_correct_conf, avg_entropy

def scaffold(
    net,
    global_model,
    global_control,
    local_control,
    train_dataloader,
    optimizer,
    device,
    args,
):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    completed_steps = 0

    net.train()
    scaffold_correction = prepare_scaffold_correction(
        net,
        global_control,
        local_control,
    )

    for epoch in range(args.epochs):
        for x, target in train_dataloader:
            x = x.to(device)
            target = target.to(device).long()

            optimizer.zero_grad()

            raw_out = net(x)
            _, logits = unpack_model_output(raw_out)

            loss = criterion(logits, target)
            total_loss += float(loss.item())

            loss.backward()

            apply_scaffold_correction(
                net,
                scaffold_correction,
            )

            optimizer.step()
            completed_steps += 1

    net.zero_grad()
    del scaffold_correction

    return total_loss / max(1, completed_steps)

def fedrcl(net, train_dataloader, optimizer, device, args):
    total_loss = 0.
    net.train()
    criterion = nn.CrossEntropyLoss()
    feddecorr = FedDecorrLoss()
    criterion_rcl = RCLloss()

    for epoch in range(args.epochs):
        for step, (x, target) in enumerate(train_dataloader):
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            target = target.long()
            features, out = net(x)
            CEloss = criterion(out, target)

            features_norm = F.normalize(features, p=2, dim=1)
            cosine_sim_matrix = torch.mm(features_norm, features_norm.t())

            rcl_loss = criterion_rcl(cosine_sim_matrix=cosine_sim_matrix, x=x, target=target, args=args)
            loss = CEloss + args.mu * rcl_loss

            total_loss += loss.item()

            if args.feddecorr:
                loss_feddecorr = feddecorr(features)
                loss = loss + args.feddecorr_coef * loss_feddecorr

            loss.backward()
            optimizer.step()

    net.zero_grad()
    return total_loss / max(1, len(train_dataloader)) / args.epochs

def adjust_lr(round, current_lr, args):
    if args.scheduler == 'linear':
        new_lr = args.eta_min + (args.lr - args.eta_min) * (1 - round / args.round)
    elif args.scheduler == 'cosine':
        new_lr = args.eta_min + (args.lr - args.eta_min) * 0.5 * (1 + math.cos(math.pi * round / args.round))
    elif args.scheduler == 'round':
        if (round + 1) % args.schedule_round == 0:
            new_lr = current_lr * args.lr_gamma
        else:
            new_lr = current_lr

    else:
        new_lr = current_lr
    return new_lr

def fedsol(net, global_model, train_dataloader, optimizer, device, args):
    total_loss = 0.
    net.train()
    criterion = nn.CrossEntropyLoss()
    feddecorr = FedDecorrLoss()
    KLDiv = nn.KLDivLoss(reduction="batchmean")
    perturb_head = True
    perturb_body = True

    dg_model = copy.deepcopy(global_model)
    dg_model.to(device)
    for params in dg_model.parameters():
        params.requires_grad = False

    if args.adaptive:
        sam_optimizer = get_sam_optimizer_adaptive(net, dg_model, optimizer, args)
    else:
        sam_optimizer = get_sam_optimizer_fixed(net, optimizer, args)

    for epoch in range(args.epochs):
        for step, (x, target) in enumerate(train_dataloader):
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            target = target.long()

            enable_running_stats(net)

            if not perturb_head:
                freeze_head(net)

            if not perturb_body:
                freeze_body(net)

            _, logits = net(x)
            _, dg_logits = dg_model(x)

            with torch.no_grad():
                dg_probs = torch.softmax(dg_logits / 3, dim=1)
            pred_probs = F.log_softmax(logits / 3, dim=1)

            loss = KLDiv(pred_probs, dg_probs)
            grads = torch.autograd.grad(
                loss,
                net.parameters(),
                create_graph=True
            )
            for p, g in zip(net.parameters(), grads):
                p.grad = g

            if not perturb_head:
                zerograd_head(net)

            if not perturb_body:
                zerograd_body(net)

            sam_optimizer.first_step(zero_grad=True)

            unfreeze(net)

            disable_running_stats(net)
            _, logits_perturbed = net(x)
            sam_loss = criterion(logits_perturbed, target)
            sam_loss.backward()
            sam_optimizer.second_step(zero_grad=True)

            total_loss += (loss.item() + sam_loss.item())

    net.zero_grad()
    return total_loss / max(1, len(train_dataloader)) / args.epochs

def fedacg(net, global_model, prev_global_model, train_dataloader, optimizer, device, args):
    total_loss = 0.0
    net.train()
    criterion = nn.CrossEntropyLoss()

    lookahead = copy.deepcopy(global_model)
    if prev_global_model is not None:
        for p_la, p_old in zip(lookahead.parameters(), prev_global_model.parameters()):
            p_la.data = p_la.data + args.lambda_acg * (p_la.data - p_old.data)

    for epoch in range(args.epochs):
        for x, target in train_dataloader:
            x, target = x.to(device), target.to(device).long()
            optimizer.zero_grad()

            features, out = net(x)
            loss = criterion(out, target)

            reg = 0.0
            for p, p_la in zip(net.parameters(), lookahead.parameters()):
                reg += torch.norm(p - p_la)**2
            loss = loss + args.beta_acg / 2 * reg

            total_loss += loss.item()
            loss.backward()
            optimizer.step()

    net.zero_grad()
    return total_loss / max(1, len(train_dataloader)) / args.epochs

def _branch_kd_keep_mask(teacher_prob, target, args):
    mode = getattr(args, "byot_branch_kd_filter", "none")
    if mode == "none":
        return torch.ones(target.size(0), dtype=torch.bool, device=target.device)

    confidence, prediction = teacher_prob.max(dim=1)
    keep_mask = prediction.eq(target)
    if mode == "teacher_correct_confident":
        threshold = float(getattr(args, "byot_branch_kd_conf_threshold", 0.8))
        keep_mask = keep_mask & confidence.ge(threshold)
    return keep_mask

def _branch_kd_target_distribution(teacher_prob, target, args):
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
    kd_target = uniform_non_target.expand_as(teacher_prob).clone()
    kd_target.scatter_(1, target.unsqueeze(1), target_prob)
    return kd_target

def _branch_kd_temperature(args, name):
    value = float(getattr(args, name, 0.0))
    return value if value > 0.0 else float(args.temperature)

def _branch_kd_loss_scale(student_temperature, args):
    mode = getattr(args, "byot_branch_kd_loss_scale_mode", "native_t2")
    if mode == "native_t2":
        return student_temperature ** 2
    if mode == "gradient_prefactor_one":
        return student_temperature
    raise ValueError(f"Unknown --byot_branch_kd_loss_scale_mode: {mode}")

def _filtered_branch_kd_loss(student_logits, teacher_prob, keep_mask, student_temperature, loss_scale):
    if not keep_mask.any():

        return student_logits.sum() * 0.0
    return F.kl_div(
        F.log_softmax(student_logits[keep_mask] / student_temperature, dim=1),
        teacher_prob[keep_mask],
        reduction='batchmean',
    ) * loss_scale

def _fedlc_client_margin(train_dataloader, args, device, force=False):
    if not force and not bool(getattr(args, "use_fedlc", False)):
        return None
    tau = float(getattr(args, "calibration_temp", 1.0))
    if tau < 0.0:
        raise ValueError("--calibration_temp must be non-negative.")
    class_counts, _, _ = get_local_class_counts(train_dataloader, args, device)
    if class_counts is None:
        raise ValueError("FedLC requires local class counts for every client.")
    margin = torch.zeros_like(class_counts)
    present = class_counts > 0
    margin[present] = tau * class_counts[present].pow(-0.25)
    return margin.unsqueeze(0)

def fedacl(net, train_dataloader, optimizer, device, args):
    alpha = float(getattr(args, "fedacl_alpha", 0.7))
    temperature = float(getattr(args, "fedacl_temperature", 1.0))
    reduction = str(getattr(args, "fedacl_branch_loss_reduction", "sum"))
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"--fedacl_alpha must be in [0, 1], got {alpha}.")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(
            f"--fedacl_temperature must be finite and positive, got {temperature}."
        )
    if reduction not in {"sum", "mean"}:
        raise ValueError(
            "--fedacl_branch_loss_reduction must be either sum or mean."
        )

    criterion_ce = nn.CrossEntropyLoss().to(device)
    criterion_kl = nn.KLDivLoss(reduction="batchmean").to(device)
    total_loss = 0.0
    num_batches = 0
    net.train()

    for _ in range(args.epochs):
        for x, target in train_dataloader:
            x = x.to(device)
            target = target.to(device).long()
            optimizer.zero_grad()

            out = net(x)
            if not (isinstance(out, tuple) and len(out) == 8):
                raise ValueError(
                    "FedACL requires a BYOT model returning final logits, "
                    "three branch logits, and four feature tensors."
                )
            output, m1, m2, m3, _, _, _, _ = out
            loss_ce = criterion_ce(output, target)
            with torch.no_grad():
                teacher_prob = F.softmax(output / temperature, dim=1)
            branch_kd_losses = [
                criterion_kl(
                    F.log_softmax(branch_logits / temperature, dim=1),
                    teacher_prob,
                ) * (temperature ** 2)
                for branch_logits in (m1, m2, m3)
            ]
            loss_kd = sum(branch_kd_losses)
            if reduction == "mean":
                loss_kd = loss_kd / len(branch_kd_losses)

            loss = alpha * loss_ce + (1.0 - alpha) * loss_kd
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().item())
            num_batches += 1

    return total_loss / max(1, num_batches)

def apply_byot_client_lambda_cutoff(alpha, branch_need_gates, active_branch_indices, threshold):
    if not active_branch_indices:
        raise ValueError("Client lambda cutoff requires active KD branches.")
    if branch_need_gates is None:

        pre_mean = float(alpha)
    else:
        pre_mean = float((alpha * branch_need_gates[active_branch_indices]).mean().item())
    zeroed = 0.0 < pre_mean < threshold
    return (0.0 if zeroed else alpha), {
        "cutoff_threshold": float(threshold),
        "cutoff_pre_lambda_mean": pre_mean,
        "cutoff_post_lambda_mean": 0.0 if zeroed else pre_mean,
        "cutoff_zeroed": zeroed,
    }

def fedbyot(
    net,
    global_model,
    prev_net,
    train_dataloader,
    optimizer,
    device,
    args,
    scaffold_global_control=None,
    scaffold_local_control=None,
    fedgkd_teacher=None,
):
    if getattr(args, "byot_branch_objective", "blend") == "fedacl_local":
        from algs.fedacl import fedavg_local_update

        return fedavg_local_update(net, train_dataloader, optimizer, device, args)
    temperature = args.temperature
    teacher_source = str(getattr(args, "byot_teacher_source", "local") or "local")
    if teacher_source not in {"local", "global"}:
        raise ValueError(f"Unknown --byot_teacher_source: {teacher_source}")
    if teacher_source == "global" and global_model is None:
        raise ValueError("--byot_teacher_source global requires a round-start global model.")
    kd_teacher_net = global_model if teacher_source == "global" else net
    proxy_teacher_source = str(
        getattr(args, "byot_proxy_teacher_source", "same") or "same"
    )
    if proxy_teacher_source == "same":
        proxy_teacher_source = teacher_source
    if proxy_teacher_source not in {"local", "global"}:
        raise ValueError(
            f"Unknown --byot_proxy_teacher_source: {proxy_teacher_source}"
        )
    if proxy_teacher_source == "global" and global_model is None:
        raise ValueError(
            "--byot_proxy_teacher_source global requires a round-start global model."
        )
    proxy_teacher_net = global_model if proxy_teacher_source == "global" else net
    branch_objective = getattr(args, "byot_branch_objective", "blend")
    branch_need_proxy = str(
        getattr(args, "byot_branch_need_proxy", "none") or "none"
    )
    blend_kd_adaptive = bool(getattr(args, "byot_blend_kd_adaptive", False))
    if blend_kd_adaptive and (branch_objective != "blend" or branch_need_proxy != "js"):
        raise ValueError("Adaptive blend requires the blend objective and branch-wise JS gates.")
    if branch_need_proxy != "none" and branch_objective != "kd_only" and not blend_kd_adaptive:
        raise ValueError(
            "--byot_branch_need_proxy currently requires "
            "--byot_branch_objective kd_only or --byot_blend_kd_adaptive."
        )
    teacher_temperature = _branch_kd_temperature(args, "byot_branch_kd_teacher_temperature")
    student_temperature = _branch_kd_temperature(args, "byot_branch_kd_student_temperature")
    proxy_temperature = _byot_proxy_temperature(args)
    kd_loss_scale = _branch_kd_loss_scale(student_temperature, args)
    fedlc_margin = _fedlc_client_margin(train_dataloader, args, device)
    preserve_proxy_rng = bool(getattr(args, "preserve_byot_proxy_rng", False))
    if preserve_proxy_rng:
        python_rng_state = random.getstate()
        numpy_rng_state = np.random.get_state()
        torch_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state(device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )
    try:
        base_alpha = get_effective_byot_alpha(train_dataloader, args)
        prototype_alpha, _ = estimate_client_prototype_adaptive_alpha(
            net,
            train_dataloader,
            device,
            args,
            base_alpha,
            teacher_net=proxy_teacher_net,
        )
        alpha = (
            prototype_alpha
            if prototype_alpha is not None
            else estimate_client_byot_alpha(
                net, train_dataloader, device, args, base_alpha,
                teacher_net=proxy_teacher_net,
            )
        )
        skew_reliability = estimate_client_skew_reliability(
            net, train_dataloader, device, args, teacher_net=proxy_teacher_net
        )
        alpha *= get_client_skew_scale_from_reliability(skew_reliability, args)
        oracle_mode = getattr(args, "byot_oracle_weight", "none")
        if oracle_mode != "none":
            from kd_oracle import client_oracle_gates
            branch_need_gates, args._last_client_branch_need_stats = client_oracle_gates(
                net, args._byot_oracle_reference, train_dataloader, device, oracle_mode
            )
        else:
            branch_need_gates = estimate_client_branch_need_gates(
                net, train_dataloader, device, args, teacher_net=proxy_teacher_net
            )
        if blend_kd_adaptive and branch_need_gates is None:
            raise RuntimeError("Adaptive blend has no pre-local branch-wise JS estimates.")
        lambda_gate = get_byot_lambda_granularity_gate(skew_reliability, args)
        lambda_gate_enabled = getattr(args, "byot_lambda_gate_mode", "none") != "none"
        class_alpha = estimate_class_byot_alpha(net, train_dataloader, device, args, alpha)
        active_branch_indices, branch_entropy_norm = get_byot_gated_active_branch_indices(
            train_dataloader, args
        )
    finally:
        if preserve_proxy_rng:
            random.setstate(python_rng_state)
            np.random.set_state(numpy_rng_state)
            torch.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, device)

    branch_gradient_mode = getattr(args, "byot_branch_gradient_mode", "attached")
    branch_alphas = get_byot_branch_alphas(args, device)
    if branch_objective in {"ce_only", "kd_only"} and branch_alphas is not None:
        raise ValueError(
            "--byot_branch_alphas is not supported with "
            f"--byot_branch_objective {branch_objective}."
        )
    beta = args.byot_beta
    branch_need_stats = getattr(args, "_last_client_branch_need_stats", None)
    cutoff_threshold = float(getattr(args, "byot_client_lambda_cutoff", 0.0))
    if cutoff_threshold > 0.0:
        if branch_need_stats is None:
            if branch_need_proxy != "none" or branch_need_gates is not None:
                raise RuntimeError("Client lambda cutoff cannot run without the requested branch-need measurements.")
            branch_need_stats = {"proxy": "none", "sample_count": 0}
            args._last_client_branch_need_stats = branch_need_stats
        alpha, cutoff_stats = apply_byot_client_lambda_cutoff(
            alpha, branch_need_gates, active_branch_indices, cutoff_threshold
        )
        branch_need_stats.update(cutoff_stats)
    if branch_need_stats is not None:
        branch_need_stats["teacher_source"] = teacher_source
        branch_need_stats["base_effective_lambda"] = float(alpha)
        for branch_index in range(3):
            gate = 1.0 if branch_need_gates is None else branch_need_gates[branch_index].item()
            branch_need_stats[f"effective_lambda_B{branch_index + 1}"] = float(
                alpha * gate
            )

    criterion_ce = nn.CrossEntropyLoss().to(device)
    branch_label_smoothing = float(getattr(args, "byot_branch_ce_label_smoothing", 0.0))
    if not 0.0 <= branch_label_smoothing < 1.0:
        raise ValueError("--byot_branch_ce_label_smoothing must be in [0, 1).")
    branch_ce_weight = float(getattr(args, "byot_branch_ce_weight", 1.0))
    if branch_ce_weight < 0.0:
        raise ValueError("--byot_branch_ce_weight must be non-negative.")
    criterion_branch_ce = nn.CrossEntropyLoss(label_smoothing=branch_label_smoothing).to(device)
    criterion_kl = nn.KLDivLoss(reduction='batchmean').to(device)
    criterion_mse = nn.MSELoss().to(device)

    total_loss = 0.0
    total_correct_conf = 0.0
    valid_conf_batches = 0
    total_entropy = 0.0
    total_effective_alpha = 0.0
    total_alpha_batches = 0
    min_effective_alpha = None
    max_effective_alpha = None
    total_kd_kept = 0
    total_kd_candidates = 0
    branch_freq_stats = init_train_branch_freq_stats() if getattr(args, "log_train_branch_frequency_stats", False) else None
    class_counts, _, expected_class_count = get_local_class_counts(
        train_dataloader, args, device
    ) if branch_freq_stats is not None else (None, None, None)
    net.train()
    scaffold_correction = prepare_scaffold_correction(
        net,
        scaffold_global_control,
        scaffold_local_control,
    )

    for epoch in range(args.epochs):
        for step, (x, target) in enumerate(train_dataloader):
            x, target = x.to(device), target.to(device).long()
            optimizer.zero_grad()

            if branch_gradient_mode == "detach_shared":

                try:
                    out = net(x, detach_branch_inputs=True)
                except TypeError as error:
                    raise ValueError(
                        "--byot_branch_gradient_mode detach_shared currently "
                        "requires a BYOT model that supports detach_branch_inputs."
                    ) from error
            else:
                out = net(x)
            final_features = None

            if isinstance(out, tuple) and len(out) == 8:
                (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                final_features = final_fea
                if fedlc_margin is None:
                    calibrated_output = output
                    calibrated_branches = [m1, m2, m3]
                else:
                    calibrated_output = output - fedlc_margin
                    calibrated_branches = [
                        m1 - fedlc_margin,
                        m2 - fedlc_margin,
                        m3 - fedlc_margin,
                    ]

                loss_main = criterion_ce(calibrated_output, target)
                _stage_update_step_common_ce(optimizer, loss_main)

                ce_branch_losses = [
                    branch_ce_weight * criterion_branch_ce(calibrated_branches[0], target),
                    branch_ce_weight * criterion_branch_ce(calibrated_branches[1], target),
                    branch_ce_weight * criterion_branch_ce(calibrated_branches[2], target),
                ]
                loss_ce_students = sum(ce_branch_losses[i] for i in active_branch_indices)
                loss_ce_students = reduce_active_branch_loss(
                    loss_ce_students, active_branch_indices, args
                )

                with torch.no_grad():
                    raw_teacher_logits = (
                        output
                        if teacher_source == "local"
                        else _forward_teacher_logits(kd_teacher_net, x)
                    )
                    if proxy_teacher_source == teacher_source:
                        raw_proxy_teacher_logits = raw_teacher_logits
                    else:
                        raw_proxy_teacher_logits = (
                            output
                            if proxy_teacher_source == "local"
                            else _forward_teacher_logits(proxy_teacher_net, x)
                        )
                    teacher_logits = (
                        raw_teacher_logits
                        if fedlc_margin is None
                        else raw_teacher_logits - fedlc_margin
                    )
                    teacher_prob = F.softmax(teacher_logits / teacher_temperature, dim=1)

                    proxy_teacher_prob = F.softmax(
                        raw_proxy_teacher_logits / proxy_temperature, dim=1
                    )
                    kd_target_prob = _branch_kd_target_distribution(teacher_prob, target, args)

                    entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                    total_entropy += entropy

                    teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                    correct_mask = (teacher_pred == target)
                    if correct_mask.any():
                        total_correct_conf += teacher_conf[correct_mask].mean().item()
                        valid_conf_batches += 1
                    kd_keep_mask = _branch_kd_keep_mask(teacher_prob, target, args)
                    total_kd_kept += int(kd_keep_mask.sum().item())
                    total_kd_candidates += int(kd_keep_mask.numel())

                if branch_freq_stats is not None:
                    update_train_branch_freq_stats(
                        branch_freq_stats,
                        calibrated_branches,
                        teacher_prob,
                        target,
                        class_counts,
                        expected_class_count,
                        args,
                    )

                if beta != 0.0 and active_branch_indices:
                    feat_branch_losses = [
                        criterion_mse(f1, final_fea.detach()),
                        criterion_mse(f2, final_fea.detach()),
                        criterion_mse(f3, final_fea.detach()),
                    ]
                    loss_feat_students = sum(
                        feat_branch_losses[i] for i in active_branch_indices
                    )
                    loss_feat_students = reduce_active_branch_loss(
                        loss_feat_students, active_branch_indices, args
                    )
                else:
                    loss_feat_students = output.new_zeros(())

                if branch_alphas is not None:
                    sample_alpha = None
                elif class_alpha is not None:
                    sample_alpha = class_alpha[target].to(device)
                else:
                    if lambda_gate_enabled:
                        sample_alpha = get_sample_byot_alpha(base_alpha, proxy_teacher_prob, [m1, m2, m3], target, args)
                        if sample_alpha is not None:
                            sample_alpha = (1.0 - lambda_gate) * sample_alpha + lambda_gate * alpha
                    else:
                        sample_alpha = get_sample_byot_alpha(alpha, proxy_teacher_prob, [m1, m2, m3], target, args)
                if not active_branch_indices:
                    alpha_mean = 0.0
                    alpha_min = 0.0
                    alpha_max = 0.0
                    loss = loss_main
                elif branch_objective == "feature_only":

                    alpha_mean = 0.0
                    alpha_min = 0.0
                    alpha_max = 0.0
                    loss = loss_main + beta * loss_feat_students
                elif branch_objective == "ce_only":
                    if sample_alpha is not None:
                        raise ValueError(
                            "--byot_branch_objective ce_only currently supports "
                            "a scalar or batch-wise coefficient, not sample/class-wise alpha proxies."
                        )

                    batch_alpha = get_batch_byot_alpha(
                        alpha, calibrated_output, calibrated_branches, target, args
                    )
                    alpha_mean = float(
                        batch_alpha.detach().item()
                        if torch.is_tensor(batch_alpha)
                        else batch_alpha
                    )
                    alpha_min = alpha_mean
                    alpha_max = alpha_mean
                    loss = (
                        loss_main
                        + batch_alpha * loss_ce_students
                        + beta * loss_feat_students
                    )
                elif sample_alpha is None:
                    kd_branch_losses = [
                        _filtered_branch_kd_loss(calibrated_branches[0], kd_target_prob, kd_keep_mask, student_temperature, kd_loss_scale),
                        _filtered_branch_kd_loss(calibrated_branches[1], kd_target_prob, kd_keep_mask, student_temperature, kd_loss_scale),
                        _filtered_branch_kd_loss(calibrated_branches[2], kd_target_prob, kd_keep_mask, student_temperature, kd_loss_scale),
                    ]
                    loss_kd_students = sum(kd_branch_losses[i] for i in active_branch_indices)
                    loss_kd_students = reduce_active_branch_loss(
                        loss_kd_students, active_branch_indices, args
                    )
                    if branch_objective == "kd_only":
                        batch_alpha = get_batch_byot_alpha(alpha, calibrated_output, calibrated_branches, target, args)
                        if branch_need_gates is None:
                            alpha_mean = float(batch_alpha.detach().item() if torch.is_tensor(batch_alpha) else batch_alpha)
                            alpha_min = alpha_mean
                            alpha_max = alpha_mean
                            weighted_kd_students = batch_alpha * loss_kd_students
                        else:
                            active_need_gates = branch_need_gates[active_branch_indices]
                            active_alphas = batch_alpha * active_need_gates
                            alpha_mean = float(active_alphas.mean().detach().item())
                            alpha_min = float(active_alphas.min().detach().item())
                            alpha_max = float(active_alphas.max().detach().item())
                            weighted_kd_students = sum(
                                active_alphas[position] * kd_branch_losses[branch_index]
                                for position, branch_index in enumerate(active_branch_indices)
                            )
                            weighted_kd_students = reduce_active_branch_loss(
                                weighted_kd_students, active_branch_indices, args
                            )
                        loss = loss_main + weighted_kd_students + beta * loss_feat_students
                    elif blend_kd_adaptive:

                        active_alphas = alpha * branch_need_gates[active_branch_indices]
                        alpha_mean = float(active_alphas.mean().item())
                        alpha_min = float(active_alphas.min().item())
                        alpha_max = float(active_alphas.max().item())
                        weighted_kd_students = reduce_active_branch_loss(
                            sum(weight * kd_branch_losses[i]
                                for weight, i in zip(active_alphas, active_branch_indices)),
                            active_branch_indices, args,
                        )
                        loss = (loss_main + (1 - args.byot_alpha) * loss_ce_students
                                + weighted_kd_students + beta * loss_feat_students)
                    elif branch_alphas is not None:
                        active_alphas = branch_alphas[active_branch_indices]
                        alpha_mean = float(active_alphas.mean().detach().item())
                        alpha_min = float(active_alphas.min().detach().item())
                        alpha_max = float(active_alphas.max().detach().item())
                        loss_students = branch_weighted_byot_loss(
                            [ce_branch_losses[i] for i in active_branch_indices],
                            [kd_branch_losses[i] for i in active_branch_indices],
                            active_alphas,
                        )
                        loss_students = reduce_active_branch_loss(
                            loss_students, active_branch_indices, args
                        )
                        loss = loss_main + loss_students + beta * loss_feat_students
                    else:
                        batch_alpha = get_batch_byot_alpha(alpha, calibrated_output, calibrated_branches, target, args)
                        alpha_mean = float(batch_alpha.detach().item() if torch.is_tensor(batch_alpha) else batch_alpha)
                        alpha_min = alpha_mean
                        alpha_max = alpha_mean
                        loss = loss_main + (1 - batch_alpha) * loss_ce_students + batch_alpha * loss_kd_students + beta * loss_feat_students
                else:
                    if getattr(args, "byot_branch_kd_filter", "none") != "none":
                        raise ValueError(
                            "--byot_branch_kd_filter is an unweighted target ablation and cannot be combined "
                            "with sample-wise BYOT alpha proxies."
                        )
                    branch_logits = calibrated_branches
                    loss_kd_students = sum(
                        weighted_byot_kd_loss(
                            branch_logits[i],
                            kd_target_prob,
                            sample_alpha if branch_need_gates is None else sample_alpha * branch_need_gates[i],
                            student_temperature,
                        )
                        for i in active_branch_indices
                    ) * kd_loss_scale
                    loss_kd_students = reduce_active_branch_loss(
                        loss_kd_students, active_branch_indices, args
                    )
                    if branch_need_gates is None:
                        effective_sample_alphas = sample_alpha.reshape(-1, 1)
                    else:
                        effective_sample_alphas = sample_alpha.reshape(-1, 1) * branch_need_gates[
                            active_branch_indices
                        ].reshape(1, -1)
                    mean_alpha = effective_sample_alphas.mean()
                    alpha_mean = float(mean_alpha.detach().item())
                    alpha_min = float(effective_sample_alphas.min().detach().item())
                    alpha_max = float(effective_sample_alphas.max().detach().item())
                    if branch_objective == "kd_only":
                        loss = loss_main + loss_kd_students + beta * loss_feat_students
                    else:
                        loss = loss_main + (1 - mean_alpha) * loss_ce_students + loss_kd_students + beta * loss_feat_students

                total_effective_alpha += alpha_mean
                total_alpha_batches += 1
                min_effective_alpha = alpha_min if min_effective_alpha is None else min(min_effective_alpha, alpha_min)
                max_effective_alpha = alpha_max if max_effective_alpha is None else max(max_effective_alpha, alpha_max)

            else:
                if isinstance(out, tuple): _, output = out
                else: output = out
                loss = criterion_ce(
                    output if fedlc_margin is None else output - fedlc_margin,
                    target,
                )

            loss += compute_fl_regularization(net, global_model, prev_net, x, final_features, device, args)
            if getattr(args, "use_fedgkd", False):
                loss += fedgkd_distillation_loss(
                    output, x, fedgkd_teacher, args
                )

            total_loss += loss.item()
            loss.backward()

            if scaffold_correction is not None:
                apply_scaffold_correction(
                    net,
                    scaffold_correction,
                )

            optimizer.step()

    del scaffold_correction
    denom = max(1, len(train_dataloader) * max(1, getattr(args, "epochs", 1)))
    avg_correct_conf = total_correct_conf / max(1, valid_conf_batches)
    avg_entropy = total_entropy / max(1, len(train_dataloader))
    avg_effective_alpha = total_effective_alpha / max(1, total_alpha_batches)
    if min_effective_alpha is None:
        min_effective_alpha = alpha
    if max_effective_alpha is None:
        max_effective_alpha = alpha
    kd_keep_ratio = total_kd_kept / max(1, total_kd_candidates)

    reported_ratio = kd_keep_ratio if getattr(args, "byot_branch_kd_filter", "none") != "none" else 1.0
    result = (
        total_loss / denom, reported_ratio, 0.0, 1.0, avg_correct_conf, 0, 0.0, avg_entropy,
        avg_effective_alpha, min_effective_alpha, max_effective_alpha,
    )
    if branch_freq_stats is not None:
        return result + (finalize_train_branch_freq_stats(branch_freq_stats),)
    return result

def fedbyot_lc(net, train_dataloader, optimizer, device, args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))
    tau = float(getattr(args, "calibration_temp", 1.0))

    criterion_ce = nn.CrossEntropyLoss().to(device)
    criterion_kl = nn.KLDivLoss(reduction='batchmean').to(device)
    criterion_mse = nn.MSELoss().to(device)

    subset_dataset = train_dataloader.dataset
    if hasattr(subset_dataset, 'dataset'):
        num_classes = subset_dataset.dataset.num_classes
        subset_targets = np.array(subset_dataset.dataset.target)[subset_dataset.indices] if hasattr(subset_dataset, 'indices') else np.array(subset_dataset.dataset.target)
    else:
        num_classes = 100
        subset_targets = np.array(subset_dataset.target)

    class_counts = torch.zeros(num_classes).to(device)
    uniq_val, uniq_count = np.unique(subset_targets, return_counts=True)
    for i, c in enumerate(uniq_val.tolist()): class_counts[c] = uniq_count[i]

    margin = tau * (class_counts ** -0.25).unsqueeze(dim=0).to(device)
    margin[margin == float('inf')] = 0

    total_loss, total_correct_conf, total_entropy = 0.0, 0.0, 0.0
    valid_conf_batches = 0
    net.train()

    for epoch in range(getattr(args, "epochs", 1)):
        for x, target in train_dataloader:
            x, target = x.to(device), target.to(device).long()
            optimizer.zero_grad()
            out = net(x)

            if isinstance(out, tuple) and len(out) == 8:
                (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                loss_main = criterion_ce(output, target)

                cal_output = output - margin
                cal_m1, cal_m2, cal_m3 = m1 - margin, m2 - margin, m3 - margin
                loss_ce_students = criterion_ce(cal_m1, target) + criterion_ce(cal_m2, target) + criterion_ce(cal_m3, target)

                with torch.no_grad():
                    teacher_prob = F.softmax(cal_output / temperature, dim=1)
                    entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                    total_entropy += entropy
                    teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                    correct_mask = (teacher_pred == target)
                    if correct_mask.any():
                        total_correct_conf += teacher_conf[correct_mask].mean().item()
                        valid_conf_batches += 1

                loss_kd_students = (
                    criterion_kl(F.log_softmax(cal_m1 / temperature, dim=1), teacher_prob) +
                    criterion_kl(F.log_softmax(cal_m2 / temperature, dim=1), teacher_prob) +
                    criterion_kl(F.log_softmax(cal_m3 / temperature, dim=1), teacher_prob)
                ) * (temperature ** 2)

                loss_feat_students = criterion_mse(f1, final_fea.detach()) + criterion_mse(f2, final_fea.detach()) + criterion_mse(f3, final_fea.detach())

                loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
            else:
                output = out[-1] if isinstance(out, tuple) else out
                loss = criterion_ce(output - margin, target)

            total_loss += float(loss.item())
            loss.backward()
            optimizer.step()

    denom = max(1, len(train_dataloader) * max(1, getattr(args, "epochs", 1)))
    return total_loss / denom, 1.0, 0.0, 1.0, total_correct_conf / max(1, valid_conf_batches), 0, 0.0, total_entropy / max(1, len(train_dataloader))

def fedbyot_rs(net, train_dataloader, optimizer, device, args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))
    rs_alpha = getattr(args, 'fedrs_alpha', 0.5)

    criterion_ce = nn.CrossEntropyLoss().to(device)
    criterion_kl = nn.KLDivLoss(reduction='batchmean').to(device)
    criterion_mse = nn.MSELoss().to(device)

    subset_dataset = train_dataloader.dataset
    if hasattr(subset_dataset, 'dataset'):
        num_classes = subset_dataset.dataset.num_classes
        subset_targets = np.array(subset_dataset.dataset.target)[subset_dataset.indices] if hasattr(subset_dataset, 'indices') else np.array(subset_dataset.dataset.target)
    else:
        num_classes = 100
        subset_targets = np.array(subset_dataset.target)

    class_counts = torch.zeros(num_classes).to(device)
    uniq_val, uniq_count = np.unique(subset_targets, return_counts=True)
    for i, c in enumerate(uniq_val.tolist()): class_counts[c] = uniq_count[i]

    missing_mask = (class_counts == 0).unsqueeze(0).float()
    scaling_factor = 1.0 - missing_mask * (1.0 - rs_alpha)

    total_loss, total_correct_conf, total_entropy = 0.0, 0.0, 0.0
    valid_conf_batches = 0
    net.train()

    for epoch in range(getattr(args, "epochs", 1)):
        for x, target in train_dataloader:
            x, target = x.to(device), target.to(device).long()
            optimizer.zero_grad()
            out = net(x)

            if isinstance(out, tuple) and len(out) == 8:
                (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                loss_main = criterion_ce(output, target)

                restricted_output = output * scaling_factor
                res_m1, res_m2, res_m3 = m1 * scaling_factor, m2 * scaling_factor, m3 * scaling_factor
                loss_ce_students = criterion_ce(res_m1, target) + criterion_ce(res_m2, target) + criterion_ce(res_m3, target)

                with torch.no_grad():
                    teacher_prob = F.softmax(restricted_output / temperature, dim=1)
                    entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                    total_entropy += entropy
                    teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                    correct_mask = (teacher_pred == target)
                    if correct_mask.any():
                        total_correct_conf += teacher_conf[correct_mask].mean().item()
                        valid_conf_batches += 1

                loss_kd_students = (
                    criterion_kl(F.log_softmax(res_m1 / temperature, dim=1), teacher_prob) +
                    criterion_kl(F.log_softmax(res_m2 / temperature, dim=1), teacher_prob) +
                    criterion_kl(F.log_softmax(res_m3 / temperature, dim=1), teacher_prob)
                ) * (temperature ** 2)

                loss_feat_students = criterion_mse(f1, final_fea.detach()) + criterion_mse(f2, final_fea.detach()) + criterion_mse(f3, final_fea.detach())

                loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
            else:
                output = out[-1] if isinstance(out, tuple) else out
                loss = criterion_ce(output, target)

            total_loss += float(loss.item())
            loss.backward()
            optimizer.step()

    denom = max(1, len(train_dataloader) * max(1, getattr(args, "epochs", 1)))
    return total_loss / denom, 1.0, 0.0, 1.0, total_correct_conf / max(1, valid_conf_batches), 0, 0.0, total_entropy / max(1, len(train_dataloader))

def fedbyot_selective(net, global_model, prev_net, train_dataloader, optimizer, device, args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.cuda.amp import autocast, GradScaler

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))
    threshold = float(getattr(args, "kd_conf_threshold", 0.8))

    use_amp = bool(getattr(args, "amp", False))
    scaler = GradScaler(enabled=use_amp)

    ce_loss = nn.CrossEntropyLoss().to(device)
    feat_loss = nn.MSELoss().to(device)

    total_loss = 0.0
    total_keep_ratio = 0.0
    total_rfd = 0.0
    total_feat_ratio = 0.0
    total_correct_conf = 0.0
    valid_conf_batches = 0
    total_entropy = 0.0
    class_kd_counts = torch.zeros(100, device=device)

    net.train()

    for _ in range(getattr(args, "epochs", 1)):
        for x, target in train_dataloader:
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                out = net(x)
                final_features = None

                if isinstance(out, tuple) and len(out) == 8:
                    (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                    final_features = final_fea

                    if output.dim() > 2: output = output.view(output.size(0), -1)
                    if m1.dim() > 2: m1 = m1.view(m1.size(0), -1)
                    if m2.dim() > 2: m2 = m2.view(m2.size(0), -1)
                    if m3.dim() > 2: m3 = m3.view(m3.size(0), -1)

                    loss_main = ce_loss(output, target)
                    loss_ce_students = ce_loss(m1, target) + ce_loss(m2, target) + ce_loss(m3, target)

                    with torch.no_grad():
                        teacher_prob = F.softmax(output / temperature, dim=1)

                        entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                        total_entropy += entropy

                        teacher_conf, teacher_pred = teacher_prob.max(dim=1)

                        correct_mask = (teacher_pred == target)
                        if correct_mask.any():
                            total_correct_conf += teacher_conf[correct_mask].mean().item()
                            valid_conf_batches += 1

                        mask = (teacher_conf >= threshold)
                        if mask.any():
                            passed_targets = target[mask]
                            class_kd_counts += torch.bincount(passed_targets, minlength=100)

                    total_keep_ratio += mask.float().mean().item()

                    def masked_kd(student_logits):
                        if not mask.any():
                            return torch.zeros((), device=device)
                        logp = F.log_softmax(student_logits / temperature, dim=1)
                        kl_per = F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1)
                        return kl_per[mask].sum() / student_logits.size(0)

                    loss_kd_students = (masked_kd(m1) + masked_kd(m2) + masked_kd(m3)) * (temperature ** 2)
                    loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                    with torch.no_grad():
                        total_feat_ratio += 1.0
                        rejected_mask = ~mask
                        if rejected_mask.any():
                            total_rfd += F.mse_loss(f1[rejected_mask].detach(), final_fea[rejected_mask].detach()).item()

                    loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                else:
                    if isinstance(out, tuple):
                        final_features = out[4] if len(out) > 4 else out[0]
                        output = out[-1]
                    else:
                        output = out

                    loss = ce_loss(output, target)
                    total_keep_ratio += 1.0
                    total_feat_ratio += 1.0

                loss += compute_fl_regularization(net, global_model, prev_net, x, final_features, device, args)

            total_loss += float(loss.item())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    denom = max(1, len(train_dataloader) * max(1, getattr(args, "epochs", 1)))
    avg_correct_conf = total_correct_conf / max(1, valid_conf_batches)
    avg_entropy = total_entropy / max(1, len(train_dataloader))
    zero_kd_classes = (class_kd_counts == 0).sum().item()
    kd_std = class_kd_counts.std().item()

    return total_loss / denom, total_keep_ratio / denom, total_rfd / denom, total_feat_ratio / denom, avg_correct_conf, zero_kd_classes, kd_std, avg_entropy

def fedbyot_selective_ce_fallback(net, global_model, prev_net, train_dataloader, optimizer, device, args):
    temperature = float(getattr(args, "temperature", 0.5))
    alpha = get_effective_byot_alpha(train_dataloader, args)
    alpha = estimate_client_byot_alpha(net, train_dataloader, device, args, alpha)
    alpha *= get_client_skew_scale(net, train_dataloader, device, args)
    beta = float(getattr(args, "byot_beta", 0.05))
    threshold = float(getattr(args, "kd_conf_threshold", 0.8))
    proxy = getattr(args, "byot_sample_proxy", "none")
    active_branch_indices = get_byot_active_branch_indices(args)

    ce_loss = nn.CrossEntropyLoss(reduction="none").to(device)
    main_ce_loss = nn.CrossEntropyLoss().to(device)
    feat_loss = nn.MSELoss().to(device)

    total_loss = 0.0
    total_keep_ratio = 0.0
    total_rfd = 0.0
    total_feat_ratio = 0.0
    total_correct_conf = 0.0
    valid_conf_batches = 0
    total_entropy = 0.0
    total_effective_alpha = 0.0
    total_alpha_batches = 0
    min_effective_alpha = None
    max_effective_alpha = None
    class_kd_counts = torch.zeros(int(getattr(args, "num_classes", 100)), device=device)
    branch_freq_stats = None

    net.train()

    for _ in range(getattr(args, "epochs", 1)):
        for x, target in train_dataloader:
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)

            out = net(x)
            final_features = None

            if isinstance(out, tuple) and len(out) == 8:
                output, m1, m2, m3, final_fea, f1, f2, f3 = out
                final_features = final_fea
                branch_logits = [m1, m2, m3]
                branch_features = [f1, f2, f3]
                active_branch_logits = [branch_logits[i] for i in active_branch_indices]

                loss_main = main_ce_loss(output, target)

                with torch.no_grad():
                    teacher_prob = F.softmax(output / temperature, dim=1)
                    entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                    total_entropy += entropy

                    teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                    correct_mask = teacher_pred == target
                    if correct_mask.any():
                        total_correct_conf += teacher_conf[correct_mask].mean().item()
                        valid_conf_batches += 1

                if branch_freq_stats is not None:
                    update_train_branch_freq_stats(
                        branch_freq_stats,
                        [m1, m2, m3],
                        teacher_prob,
                        target,
                        class_counts,
                        expected_class_count,
                        args,
                    )

                if proxy == "none":
                    reliability = (teacher_conf >= threshold).float()
                else:
                    reliability = get_sample_byot_alpha(1.0, teacher_prob, active_branch_logits, target, args)
                    if reliability is None:
                        reliability = (teacher_conf >= threshold).float()

                sample_alpha = (alpha * reliability).clamp(0.0, 1.0)
                hard_keep = sample_alpha > 0.5 * max(alpha, 1e-8)
                if hard_keep.any():
                    class_kd_counts += torch.bincount(target[hard_keep], minlength=class_kd_counts.numel())

                def mixed_branch_loss(student_logits):
                    ce_per = ce_loss(student_logits, target)
                    logp = F.log_softmax(student_logits / temperature, dim=1)
                    kd_per = F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1) * (temperature ** 2)
                    return ((1.0 - sample_alpha) * ce_per + sample_alpha * kd_per).mean()

                loss_students = sum(mixed_branch_loss(branch_logits[i]) for i in active_branch_indices)
                loss_feat_students = sum(feat_loss(branch_features[i], final_fea.detach()) for i in active_branch_indices)
                loss = loss_main + loss_students + beta * loss_feat_students

                alpha_mean = float(sample_alpha.mean().detach().item())
                alpha_min = float(sample_alpha.min().detach().item())
                alpha_max = float(sample_alpha.max().detach().item())
                total_effective_alpha += alpha_mean
                total_alpha_batches += 1
                min_effective_alpha = alpha_min if min_effective_alpha is None else min(min_effective_alpha, alpha_min)
                max_effective_alpha = alpha_max if max_effective_alpha is None else max(max_effective_alpha, alpha_max)
                total_keep_ratio += reliability.mean().detach().item()
                total_feat_ratio += 1.0

                with torch.no_grad():
                    rejected_mask = sample_alpha <= 0.5 * max(alpha, 1e-8)
                    if rejected_mask.any():
                        total_rfd += F.mse_loss(f1[rejected_mask].detach(), final_fea[rejected_mask].detach()).item()
            else:
                if isinstance(out, tuple):
                    final_features = out[4] if len(out) > 4 else out[0]
                    output = out[-1]
                else:
                    output = out
                loss = main_ce_loss(output, target)
                total_keep_ratio += 1.0
                total_feat_ratio += 1.0

            loss += compute_fl_regularization(net, global_model, prev_net, x, final_features, device, args)

            total_loss += float(loss.item())
            loss.backward()
            optimizer.step()

    denom = max(1, len(train_dataloader) * max(1, getattr(args, "epochs", 1)))
    avg_correct_conf = total_correct_conf / max(1, valid_conf_batches)
    avg_entropy = total_entropy / max(1, len(train_dataloader))
    zero_kd_classes = (class_kd_counts == 0).sum().item()
    kd_std = class_kd_counts.std().item()
    avg_effective_alpha = total_effective_alpha / max(1, total_alpha_batches)
    if min_effective_alpha is None:
        min_effective_alpha = alpha
    if max_effective_alpha is None:
        max_effective_alpha = alpha

    return (
        total_loss / denom, total_keep_ratio / denom, total_rfd / denom, total_feat_ratio / denom,
        avg_correct_conf, zero_kd_classes, kd_std, avg_entropy,
        avg_effective_alpha, min_effective_alpha, max_effective_alpha,
    )

def fedbyot_lc_selective(net, global_model, prev_net, train_dataloader, optimizer, device, args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    from torch.cuda.amp import autocast, GradScaler

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))
    threshold = float(getattr(args, "kd_conf_threshold", 0.8))
    tau = float(getattr(args, "calibration_temp", 1.0))

    use_amp = bool(getattr(args, "amp", False))
    scaler = GradScaler(enabled=use_amp)
    ce_loss = nn.CrossEntropyLoss().to(device)
    feat_loss = nn.MSELoss().to(device)

    subset_dataset = train_dataloader.dataset
    if hasattr(subset_dataset, 'dataset'):
        num_classes = subset_dataset.dataset.num_classes
        subset_targets = np.array(subset_dataset.dataset.target)[subset_dataset.indices] if hasattr(subset_dataset, 'indices') else np.array(subset_dataset.dataset.target)
    else:
        num_classes = 100
        subset_targets = np.array(subset_dataset.target)

    class_counts = torch.zeros(num_classes).to(device)
    uniq_val, uniq_count = np.unique(subset_targets, return_counts=True)
    for i, c in enumerate(uniq_val.tolist()): class_counts[c] = uniq_count[i]
    margin = tau * (class_counts ** -0.25).unsqueeze(dim=0).to(device)
    margin[margin == float('inf')] = 0

    total_loss, total_keep_ratio, total_rfd, total_feat_ratio = 0.0, 0.0, 0.0, 0.0
    total_correct_conf, valid_conf_batches, total_entropy = 0.0, 0, 0.0
    class_kd_counts = torch.zeros(100, device=device)
    net.train()

    for _ in range(getattr(args, "epochs", 1)):
        for x, target in train_dataloader:
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                out = net(x)
                if isinstance(out, tuple) and len(out) == 8:
                    (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                    loss_main = ce_loss(output, target)

                    cal_output = output - margin
                    cal_m1, cal_m2, cal_m3 = m1 - margin, m2 - margin, m3 - margin
                    loss_ce_students = ce_loss(cal_m1, target) + ce_loss(cal_m2, target) + ce_loss(cal_m3, target)

                    with torch.no_grad():
                        teacher_prob = F.softmax(cal_output / temperature, dim=1)
                        entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                        total_entropy += entropy

                        teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                        correct_mask = (teacher_pred == target)
                        if correct_mask.any():
                            total_correct_conf += teacher_conf[correct_mask].mean().item()
                            valid_conf_batches += 1

                        mask = (teacher_conf >= threshold)
                        if mask.any():
                            class_kd_counts += torch.bincount(target[mask], minlength=100)

                    total_keep_ratio += mask.float().mean().item()

                    def masked_kd(student_logits):
                        if not mask.any(): return torch.zeros((), device=device)
                        logp = F.log_softmax(student_logits / temperature, dim=1)
                        return F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1)[mask].sum() / student_logits.size(0)

                    loss_kd_students = (masked_kd(cal_m1) + masked_kd(cal_m2) + masked_kd(cal_m3)) * (temperature ** 2)
                    loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                    with torch.no_grad():
                        total_feat_ratio += 1.0
                        if (~mask).any(): total_rfd += F.mse_loss(f1[~mask].detach(), final_fea[~mask].detach()).item()

                    loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                else:
                    output = out[-1] if isinstance(out, tuple) else out
                    loss = ce_loss(output - margin, target)
                    total_keep_ratio += 1.0
                    total_feat_ratio += 1.0

            total_loss += float(loss.item())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    denom = max(1, len(train_dataloader) * max(1, getattr(args, "epochs", 1)))
    return total_loss / denom, total_keep_ratio / denom, total_rfd / denom, total_feat_ratio / denom, total_correct_conf / max(1, valid_conf_batches), (class_kd_counts == 0).sum().item(), class_kd_counts.std().item(), total_entropy / max(1, len(train_dataloader))

def fedbyot_rs_selective(net, global_model, prev_net, train_dataloader, optimizer, device, args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    from torch.cuda.amp import autocast, GradScaler

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))
    threshold = float(getattr(args, "kd_conf_threshold", 0.8))
    rs_alpha = getattr(args, 'fedrs_alpha', 0.5)

    use_amp = bool(getattr(args, "amp", False))
    scaler = GradScaler(enabled=use_amp)
    ce_loss = nn.CrossEntropyLoss().to(device)
    feat_loss = nn.MSELoss().to(device)

    subset_dataset = train_dataloader.dataset
    if hasattr(subset_dataset, 'dataset'):
        num_classes = subset_dataset.dataset.num_classes
        subset_targets = np.array(subset_dataset.dataset.target)[subset_dataset.indices] if hasattr(subset_dataset, 'indices') else np.array(subset_dataset.dataset.target)
    else:
        num_classes = 100
        subset_targets = np.array(subset_dataset.target)

    class_counts = torch.zeros(num_classes).to(device)
    uniq_val, uniq_count = np.unique(subset_targets, return_counts=True)
    for i, c in enumerate(uniq_val.tolist()): class_counts[c] = uniq_count[i]
    missing_mask = (class_counts == 0).unsqueeze(0).float()
    scaling_factor = 1.0 - missing_mask * (1.0 - rs_alpha)

    total_loss, total_keep_ratio, total_rfd, total_feat_ratio = 0.0, 0.0, 0.0, 0.0
    total_correct_conf, valid_conf_batches, total_entropy = 0.0, 0, 0.0
    class_kd_counts = torch.zeros(100, device=device)
    net.train()

    for _ in range(getattr(args, "epochs", 1)):
        for x, target in train_dataloader:
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                out = net(x)
                if isinstance(out, tuple) and len(out) == 8:
                    (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                    loss_main = ce_loss(output, target)

                    res_output = output * scaling_factor
                    res_m1, res_m2, res_m3 = m1 * scaling_factor, m2 * scaling_factor, m3 * scaling_factor
                    loss_ce_students = ce_loss(res_m1, target) + ce_loss(res_m2, target) + ce_loss(res_m3, target)

                    with torch.no_grad():
                        teacher_prob = F.softmax(res_output / temperature, dim=1)
                        entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                        total_entropy += entropy

                        teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                        correct_mask = (teacher_pred == target)
                        if correct_mask.any():
                            total_correct_conf += teacher_conf[correct_mask].mean().item()
                            valid_conf_batches += 1

                        mask = (teacher_conf >= threshold)
                        if mask.any():
                            class_kd_counts += torch.bincount(target[mask], minlength=100)

                    total_keep_ratio += mask.float().mean().item()

                    def masked_kd(student_logits):
                        if not mask.any(): return torch.zeros((), device=device)
                        logp = F.log_softmax(student_logits / temperature, dim=1)
                        return F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1)[mask].sum() / student_logits.size(0)

                    loss_kd_students = (masked_kd(res_m1) + masked_kd(res_m2) + masked_kd(res_m3)) * (temperature ** 2)
                    loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                    with torch.no_grad():
                        total_feat_ratio += 1.0
                        if (~mask).any(): total_rfd += F.mse_loss(f1[~mask].detach(), final_fea[~mask].detach()).item()

                    loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                else:
                    output = out[-1] if isinstance(out, tuple) else out
                    loss = ce_loss(output, target)
                    total_keep_ratio += 1.0
                    total_feat_ratio += 1.0

            total_loss += float(loss.item())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    denom = max(1, len(train_dataloader) * max(1, getattr(args, "epochs", 1)))
    return total_loss / denom, total_keep_ratio / denom, total_rfd / denom, total_feat_ratio / denom, total_correct_conf / max(1, valid_conf_batches), (class_kd_counts == 0).sum().item(), class_kd_counts.std().item(), total_entropy / max(1, len(train_dataloader))

def fedbyot_selective_greedy(net, global_model, prev_net, train_dataloader, optimizer, device, args):
    import time
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.cuda.amp import autocast, GradScaler

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))

    max_threshold = float(getattr(args, "kd_conf_threshold", 0.8))
    min_threshold = float(getattr(args, "min_threshold", 0.3))
    total_rounds = float(getattr(args, "round", 500))
    current_round = float(getattr(args, "current_round", 0))

    progress = current_round / max(1.0, total_rounds - 1.0)
    threshold = min_threshold + (max_threshold - min_threshold) * progress

    epochs = getattr(args, "epochs", 5)
    warmup_epochs = int(getattr(args, "warmup_epochs", 2))
    warmup_epochs = min(warmup_epochs, epochs - 1)
    if warmup_epochs < 1: warmup_epochs = 1

    use_amp = bool(getattr(args, "amp", False))
    scaler = GradScaler(enabled=use_amp)

    ce_loss = nn.CrossEntropyLoss().to(device)
    feat_loss = nn.MSELoss().to(device)

    total_loss = 0.0
    num_batches = 0

    start_time = time.time()
    total_original_samples = 0
    total_processed_samples = 0

    cached_x = []
    cached_t = []
    new_batches = []

    total_correct_conf = 0.0
    valid_conf_batches = 0
    total_entropy = 0.0
    class_kd_counts = torch.zeros(100, device=device)

    net.train()
    bsz = getattr(train_dataloader, 'batch_size', 64)

    for epoch in range(epochs):
        if epoch < warmup_epochs:
            for x, target in train_dataloader:
                batch_size = x.size(0)
                total_original_samples += batch_size
                total_processed_samples += batch_size

                x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True).long()
                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=use_amp):
                    out = net(x)
                    if isinstance(out, tuple) and len(out) == 8:
                        (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                        loss_main = ce_loss(output, target)
                        loss_ce_students = ce_loss(m1, target) + ce_loss(m2, target) + ce_loss(m3, target)

                        with torch.no_grad():
                            teacher_prob = F.softmax(output / temperature, dim=1)

                            entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                            total_entropy += entropy

                            teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                            correct_mask = (teacher_pred == target)
                            if correct_mask.any():
                                total_correct_conf += teacher_conf[correct_mask].mean().item()
                                valid_conf_batches += 1

                            mask = (teacher_conf >= threshold)
                            if mask.any():
                                passed_targets = target[mask]
                                class_kd_counts += torch.bincount(passed_targets, minlength=100)

                        if epoch == (warmup_epochs - 1) and mask.any() and epochs > warmup_epochs:
                            cached_x.append(x[mask].detach().cpu())
                            cached_t.append(target[mask].detach().cpu())

                        def masked_kd(student_logits):
                            if not mask.any(): return torch.zeros((), device=device)
                            logp = F.log_softmax(student_logits / temperature, dim=1)

                            return F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1)[mask].sum() / student_logits.size(0)

                        loss_kd_students = (masked_kd(m1) + masked_kd(m2) + masked_kd(m3)) * (temperature ** 2)
                        loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                        loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                        loss += compute_fl_regularization(net, global_model, prev_net, x, final_fea, device, args, target=target)
                    else:
                        output = out[-1] if isinstance(out, tuple) else out
                        loss = ce_loss(output, target)
                        loss += compute_fl_regularization(net, global_model, prev_net, x, None, device, args, target=target)

                total_loss += float(loss.item())
                num_batches += 1
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if epoch == (warmup_epochs - 1) and epochs > warmup_epochs:
                if len(cached_x) > 0:
                    cat_x = torch.cat(cached_x, dim=0)
                    cat_t = torch.cat(cached_t, dim=0)

                    if cat_x.size(0) >= bsz:
                        indices = torch.randperm(cat_x.size(0))
                        cat_x = cat_x[indices]
                        cat_t = cat_t[indices]

                        for i in range(0, cat_x.size(0), bsz):
                            bx = cat_x[i:i+bsz]
                            bt = cat_t[i:i+bsz]
                            if bx.size(0) >= 16:
                                new_batches.append((bx, bt))

        else:

            if not new_batches:
                break

            for x_sel, target_sel in new_batches:
                batch_size = x_sel.size(0)
                total_original_samples += bsz
                total_processed_samples += batch_size

                x_sel, target_sel = x_sel.to(device, non_blocking=True), target_sel.to(device, non_blocking=True).long()
                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=use_amp):
                    out = net(x_sel)
                    if isinstance(out, tuple) and len(out) == 8:
                        (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                        loss_main = ce_loss(output, target_sel)
                        loss_ce_students = ce_loss(m1, target_sel) + ce_loss(m2, target_sel) + ce_loss(m3, target_sel)

                        with torch.no_grad():
                            teacher_prob = F.softmax(output / temperature, dim=1)

                        def full_kd(student_logits):
                            logp = F.log_softmax(student_logits / temperature, dim=1)
                            return F.kl_div(logp, teacher_prob, reduction="batchmean")

                        loss_kd_students = (full_kd(m1) + full_kd(m2) + full_kd(m3)) * (temperature ** 2)
                        loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                        loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                        loss += compute_fl_regularization(net, global_model, prev_net, x_sel, final_fea, device, args, target=target_sel)
                    else:
                        output = out[-1] if isinstance(out, tuple) else out
                        loss = ce_loss(output, target_sel)
                        loss += compute_fl_regularization(net, global_model, prev_net, x_sel, None, device, args, target=target_sel)

                total_loss += float(loss.item())
                num_batches += 1
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

    net.train()

    end_time = time.time()
    wall_clock_time = end_time - start_time
    compute_efficiency = total_processed_samples / max(1, total_original_samples)

    denom = max(1, num_batches)
    avg_correct_conf = total_correct_conf / max(1, valid_conf_batches)
    avg_entropy = total_entropy / denom
    zero_kd_classes = (class_kd_counts == 0).sum().item()
    kd_std = class_kd_counts.std().item()

    return total_loss / denom, wall_clock_time, compute_efficiency, avg_correct_conf, zero_kd_classes, kd_std, avg_entropy

def fedbyot_lc_greedy(net, global_model, prev_net, train_dataloader, optimizer, device, args):
    import time
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    from torch.cuda.amp import autocast, GradScaler

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))
    tau = float(getattr(args, "calibration_temp", 1.0))

    max_threshold = float(getattr(args, "kd_conf_threshold", 0.8))
    min_threshold = float(getattr(args, "min_threshold", 0.3))
    total_rounds = float(getattr(args, "round", 500))
    current_round = float(getattr(args, "current_round", 0))
    progress = current_round / max(1.0, total_rounds - 1.0)
    threshold = min_threshold + (max_threshold - min_threshold) * progress

    epochs = getattr(args, "epochs", 5)
    warmup_epochs = max(1, min(int(getattr(args, "warmup_epochs", 2)), epochs - 1))

    use_amp = bool(getattr(args, "amp", False))
    scaler = GradScaler(enabled=use_amp)
    ce_loss = nn.CrossEntropyLoss().to(device)
    feat_loss = nn.MSELoss().to(device)

    subset_dataset = train_dataloader.dataset
    if hasattr(subset_dataset, 'dataset'):
        original_dataset = subset_dataset.dataset
        num_classes = original_dataset.num_classes
        subset_targets = np.array(original_dataset.target)[subset_dataset.indices] if hasattr(subset_dataset, 'indices') else np.array(original_dataset.target)
    else:
        num_classes = 100
        subset_targets = np.array(subset_dataset.target)

    class_counts = torch.zeros(num_classes).to(device)
    uniq_val, uniq_count = np.unique(subset_targets, return_counts=True)
    for i, c in enumerate(uniq_val.tolist()): class_counts[c] = uniq_count[i]

    margin = tau * (class_counts ** -0.25)
    margin = margin.unsqueeze(dim=0).to(device)
    margin[margin == float('inf')] = 0

    total_loss, total_correct_conf, valid_conf_batches, total_entropy = 0.0, 0.0, 0, 0.0
    num_batches, total_original_samples, total_processed_samples = 0, 0, 0
    cached_x, cached_t, new_batches = [], [], []
    class_kd_counts = torch.zeros(100, device=device)

    start_time = time.time()
    net.train()
    bsz = getattr(train_dataloader, 'batch_size', 64)

    for epoch in range(epochs):
        if epoch < warmup_epochs:
            for x, target in train_dataloader:
                batch_size = x.size(0)
                total_original_samples += batch_size
                total_processed_samples += batch_size

                x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True).long()
                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=use_amp):
                    out = net(x)
                    if isinstance(out, tuple) and len(out) == 8:
                        (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                        loss_main = ce_loss(output, target)

                        calibrated_output = output - margin
                        cal_m1, cal_m2, cal_m3 = m1 - margin, m2 - margin, m3 - margin
                        loss_ce_students = ce_loss(cal_m1, target) + ce_loss(cal_m2, target) + ce_loss(cal_m3, target)

                        with torch.no_grad():
                            teacher_prob = F.softmax(calibrated_output / temperature, dim=1)
                            entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                            total_entropy += entropy

                            teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                            correct_mask = (teacher_pred == target)
                            if correct_mask.any():
                                total_correct_conf += teacher_conf[correct_mask].mean().item()
                                valid_conf_batches += 1

                            mask = (teacher_conf >= threshold)
                            if mask.any():
                                passed_targets = target[mask]
                                class_kd_counts += torch.bincount(passed_targets, minlength=100)

                        if epoch == (warmup_epochs - 1) and mask.any() and epochs > warmup_epochs:
                            cached_x.append(x[mask].detach().cpu())
                            cached_t.append(target[mask].detach().cpu())

                        def masked_kd(student_logits):
                            if not mask.any(): return torch.zeros((), device=device)
                            logp = F.log_softmax(student_logits / temperature, dim=1)
                            return F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1)[mask].sum() / student_logits.size(0)

                        loss_kd_students = (masked_kd(cal_m1) + masked_kd(cal_m2) + masked_kd(cal_m3)) * (temperature ** 2)
                        loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                        loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                    else:
                        output = out[-1] if isinstance(out, tuple) else out
                        loss = ce_loss(output - margin, target)

                total_loss += float(loss.item())
                num_batches += 1
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if epoch == (warmup_epochs - 1) and epochs > warmup_epochs and len(cached_x) > 0:
                cat_x, cat_t = torch.cat(cached_x, dim=0), torch.cat(cached_t, dim=0)
                if cat_x.size(0) >= bsz:
                    indices = torch.randperm(cat_x.size(0))
                    cat_x, cat_t = cat_x[indices], cat_t[indices]
                    for i in range(0, cat_x.size(0), bsz):
                        bx, bt = cat_x[i:i+bsz], cat_t[i:i+bsz]
                        if bx.size(0) >= 16: new_batches.append((bx, bt))
        else:
            if not new_batches: break
            for x_sel, target_sel in new_batches:
                batch_size = x_sel.size(0)
                total_original_samples += bsz
                total_processed_samples += batch_size

                x_sel, target_sel = x_sel.to(device, non_blocking=True), target_sel.to(device, non_blocking=True).long()
                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=use_amp):
                    out = net(x_sel)
                    if isinstance(out, tuple) and len(out) == 8:
                        (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                        loss_main = ce_loss(output, target_sel)

                        calibrated_output = output - margin
                        cal_m1, cal_m2, cal_m3 = m1 - margin, m2 - margin, m3 - margin
                        loss_ce_students = ce_loss(cal_m1, target_sel) + ce_loss(cal_m2, target_sel) + ce_loss(cal_m3, target_sel)

                        with torch.no_grad():
                            teacher_prob = F.softmax(calibrated_output / temperature, dim=1)

                        def full_kd(student_logits):
                            logp = F.log_softmax(student_logits / temperature, dim=1)
                            return F.kl_div(logp, teacher_prob, reduction="batchmean")

                        loss_kd_students = (full_kd(cal_m1) + full_kd(cal_m2) + full_kd(cal_m3)) * (temperature ** 2)
                        loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                        loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                    else:
                        output = out[-1] if isinstance(out, tuple) else out
                        loss = ce_loss(output - margin, target_sel)

                total_loss += float(loss.item())
                num_batches += 1
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

    compute_efficiency = total_processed_samples / max(1, total_original_samples)
    denom = max(1, num_batches)
    return total_loss / denom, time.time() - start_time, compute_efficiency, total_correct_conf / max(1, valid_conf_batches), (class_kd_counts == 0).sum().item(), class_kd_counts.std().item(), total_entropy / denom

def fedbyot_rs_greedy(net, global_model, prev_net, train_dataloader, optimizer, device, args):
    import time
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    from torch.cuda.amp import autocast, GradScaler

    temperature = float(getattr(args, "temperature", 0.5))
    alpha = float(getattr(args, "byot_alpha", 0.15))
    beta = float(getattr(args, "byot_beta", 0.05))
    rs_alpha = getattr(args, 'fedrs_alpha', 0.5)

    max_threshold = float(getattr(args, "kd_conf_threshold", 0.8))
    min_threshold = float(getattr(args, "min_threshold", 0.3))
    total_rounds = float(getattr(args, "round", 500))
    current_round = float(getattr(args, "current_round", 0))
    progress = current_round / max(1.0, total_rounds - 1.0)
    threshold = min_threshold + (max_threshold - min_threshold) * progress

    epochs = getattr(args, "epochs", 5)
    warmup_epochs = max(1, min(int(getattr(args, "warmup_epochs", 2)), epochs - 1))

    use_amp = bool(getattr(args, "amp", False))
    scaler = GradScaler(enabled=use_amp)
    ce_loss = nn.CrossEntropyLoss().to(device)
    feat_loss = nn.MSELoss().to(device)

    subset_dataset = train_dataloader.dataset
    if hasattr(subset_dataset, 'dataset'):
        original_dataset = subset_dataset.dataset
        num_classes = original_dataset.num_classes
        subset_targets = np.array(original_dataset.target)[subset_dataset.indices] if hasattr(subset_dataset, 'indices') else np.array(original_dataset.target)
    else:
        num_classes = 100
        subset_targets = np.array(subset_dataset.target)

    class_counts = torch.zeros(num_classes).to(device)
    uniq_val, uniq_count = np.unique(subset_targets, return_counts=True)
    for i, c in enumerate(uniq_val.tolist()): class_counts[c] = uniq_count[i]

    missing_mask = (class_counts == 0).unsqueeze(0).float()
    scaling_factor = 1.0 - missing_mask * (1.0 - rs_alpha)

    total_loss, total_correct_conf, valid_conf_batches, total_entropy = 0.0, 0.0, 0, 0.0
    num_batches, total_original_samples, total_processed_samples = 0, 0, 0
    cached_x, cached_t, new_batches = [], [], []
    class_kd_counts = torch.zeros(100, device=device)

    start_time = time.time()
    net.train()
    bsz = getattr(train_dataloader, 'batch_size', 64)

    for epoch in range(epochs):
        if epoch < warmup_epochs:
            for x, target in train_dataloader:
                batch_size = x.size(0)
                total_original_samples += batch_size
                total_processed_samples += batch_size

                x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True).long()
                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=use_amp):
                    out = net(x)
                    if isinstance(out, tuple) and len(out) == 8:
                        (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                        loss_main = ce_loss(output, target)

                        restricted_output = output * scaling_factor
                        res_m1, res_m2, res_m3 = m1 * scaling_factor, m2 * scaling_factor, m3 * scaling_factor
                        loss_ce_students = ce_loss(res_m1, target) + ce_loss(res_m2, target) + ce_loss(res_m3, target)

                        with torch.no_grad():
                            teacher_prob = F.softmax(restricted_output / temperature, dim=1)
                            entropy = -(teacher_prob * torch.log(teacher_prob + 1e-8)).sum(dim=1).mean().item()
                            total_entropy += entropy

                            teacher_conf, teacher_pred = teacher_prob.max(dim=1)
                            correct_mask = (teacher_pred == target)
                            if correct_mask.any():
                                total_correct_conf += teacher_conf[correct_mask].mean().item()
                                valid_conf_batches += 1

                            mask = (teacher_conf >= threshold)
                            if mask.any():
                                passed_targets = target[mask]
                                class_kd_counts += torch.bincount(passed_targets, minlength=100)

                        if epoch == (warmup_epochs - 1) and mask.any() and epochs > warmup_epochs:
                            cached_x.append(x[mask].detach().cpu())
                            cached_t.append(target[mask].detach().cpu())

                        def masked_kd(student_logits):
                            if not mask.any(): return torch.zeros((), device=device)
                            logp = F.log_softmax(student_logits / temperature, dim=1)
                            return F.kl_div(logp, teacher_prob, reduction="none").sum(dim=1)[mask].sum() / student_logits.size(0)

                        loss_kd_students = (masked_kd(res_m1) + masked_kd(res_m2) + masked_kd(res_m3)) * (temperature ** 2)
                        loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                        loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                    else:
                        output = out[-1] if isinstance(out, tuple) else out
                        loss = ce_loss(output, target)

                total_loss += float(loss.item())
                num_batches += 1
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if epoch == (warmup_epochs - 1) and epochs > warmup_epochs and len(cached_x) > 0:
                cat_x, cat_t = torch.cat(cached_x, dim=0), torch.cat(cached_t, dim=0)
                if cat_x.size(0) >= bsz:
                    indices = torch.randperm(cat_x.size(0))
                    cat_x, cat_t = cat_x[indices], cat_t[indices]
                    for i in range(0, cat_x.size(0), bsz):
                        bx, bt = cat_x[i:i+bsz], cat_t[i:i+bsz]
                        if bx.size(0) >= 16: new_batches.append((bx, bt))
        else:
            if not new_batches: break
            for x_sel, target_sel in new_batches:
                batch_size = x_sel.size(0)
                total_original_samples += bsz
                total_processed_samples += batch_size

                x_sel, target_sel = x_sel.to(device, non_blocking=True), target_sel.to(device, non_blocking=True).long()
                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=use_amp):
                    out = net(x_sel)
                    if isinstance(out, tuple) and len(out) == 8:
                        (output, m1, m2, m3, final_fea, f1, f2, f3) = out
                        loss_main = ce_loss(output, target_sel)

                        restricted_output = output * scaling_factor
                        res_m1, res_m2, res_m3 = m1 * scaling_factor, m2 * scaling_factor, m3 * scaling_factor
                        loss_ce_students = ce_loss(res_m1, target_sel) + ce_loss(res_m2, target_sel) + ce_loss(res_m3, target_sel)

                        with torch.no_grad():
                            teacher_prob = F.softmax(restricted_output / temperature, dim=1)

                        def full_kd(student_logits):
                            logp = F.log_softmax(student_logits / temperature, dim=1)
                            return F.kl_div(logp, teacher_prob, reduction="batchmean")

                        loss_kd_students = (full_kd(res_m1) + full_kd(res_m2) + full_kd(res_m3)) * (temperature ** 2)
                        loss_feat_students = feat_loss(f1, final_fea.detach()) + feat_loss(f2, final_fea.detach()) + feat_loss(f3, final_fea.detach())

                        loss = loss_main + (1 - alpha) * loss_ce_students + alpha * loss_kd_students + beta * loss_feat_students
                    else:
                        output = out[-1] if isinstance(out, tuple) else out
                        loss = ce_loss(output, target_sel)

                total_loss += float(loss.item())
                num_batches += 1
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

    compute_efficiency = total_processed_samples / max(1, total_original_samples)
    denom = max(1, num_batches)
    return total_loss / denom, time.time() - start_time, compute_efficiency, total_correct_conf / max(1, valid_conf_batches), (class_kd_counts == 0).sum().item(), class_kd_counts.std().item(), total_entropy / denom

def dataloader_batch_size_estimate(dataloader):

    return dataloader.batch_size if hasattr(dataloader, 'batch_size') else 64

def update_scaffold_local_control(
    net,
    global_model,
    global_control,
    local_control,
    lr,
    local_steps,
):
    if local_steps <= 0 or lr <= 0:
        new_control = {
            name: value.clone()
            for name, value in local_control.items()
        }
        delta_control = {
            name: torch.zeros_like(value)
            for name, value in local_control.items()
        }
        return new_control, delta_control

    coeff = 1.0 / (local_steps * lr)

    global_params = {
        name: param.detach().cpu()
        for name, param in global_model.named_parameters()
    }

    local_params = {
        name: param.detach().cpu()
        for name, param in net.named_parameters()
    }

    new_control = {}
    delta_control = {}

    for name in local_control:
        new_value = (
            local_control[name]
            - global_control[name]
            + coeff * (
                global_params[name]
                - local_params[name]
            )
        )

        new_control[name] = new_value
        delta_control[name] = new_value - local_control[name]

    return new_control, delta_control

def train_local_net(
    dataloaders,
    nets,
    global_model,
    prev_nets,
    prev_global_model,
    device,
    round,
    lr,
    args,
    logger,
    global_control=None,
    client_controls=None,
    scaffold_results=None,
    fedgkd_teacher=None,
):
    total_loss = 0.0
    total_ratio = 0.0
    total_entropy = 0.0
    total_rfd = 0.0
    total_feat_ratio = 0.0
    total_byot_alpha_mean = 0.0
    total_byot_alpha_min = 0.0
    total_byot_alpha_max = 0.0
    client_byot_alpha_stats = {}
    client_reliability_proxy_stats = {}
    client_skew_proxy_stats = {}
    client_branch_need_stats = {}
    client_adaptive_signal_stats = {}
    total_correct_conf = 0.0
    total_zero_kd = 0.0
    total_kd_std = 0.0
    total_branch_freq_stats = init_train_branch_freq_stats() if getattr(args, "log_train_branch_frequency_stats", False) else {}
    args._last_round_update_step_records = []
    use_scaffold = (
        args.alg == 'scaffold'
        or getattr(args, 'use_scaffold', False)
    )
    new_client_controls = {}
    client_control_deltas = {}

    total_time = 0.0
    total_efficiency = 0.0

    args._last_round_client_skew_proxy_stats = {}

    for net_id, net in nets.items():
        sequential_client_execution = bool(
            getattr(args, "sequential_client_execution", False)
        )
        prev_net = None
        if prev_nets is not None and net_id in prev_nets:
            prev_net = prev_nets[net_id]

        if sequential_client_execution:
            net.to(device)

            if prev_net is not None:
                prev_net.to(device)

        args._last_client_skew_proxy_stats = None
        args._last_client_reliability_proxy_stats = None
        args._last_client_branch_need_stats = None
        args._last_client_adaptive_signal_stats = None
        start_time = time.time()
        net.train()

        if args.optimizer == 'adam':
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()),
                                   lr=lr, weight_decay=args.reg)
        elif args.optimizer == 'amsgrad':
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()),
                                   lr=lr, weight_decay=args.reg, amsgrad=True)
        elif args.optimizer == 'sgd':
            local_momentum = 0.0 if use_scaffold else args.momentum

            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, net.parameters()),
                lr=lr,
                momentum=local_momentum,
                weight_decay=args.reg,
            )

        update_step_records = _install_update_step_tracker(
            optimizer, net, net_id, args
        )

        ratio, rfd, feat_ratio, entropy = 1.0, 0.0, 1.0, 0.0
        byot_alpha_mean = float(getattr(args, "byot_alpha", 0.0))
        byot_alpha_min = byot_alpha_mean
        byot_alpha_max = byot_alpha_mean
        correct_conf, zero_kd_classes, kd_std = 0.0, 0, 0.0
        wall_clock_time = 0.0
        compute_efficiency = 1.0

        if args.alg == 'fedbyot_selective_greedy':
            if dataloaders[net_id] is None:
                print(f"[-] Client {net_id} has no data. Skipping BYOT training.")

                loss, wall_clock_time, compute_efficiency, correct_conf, zero_kd_classes, kd_std, entropy = 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0
                ratio = compute_efficiency
            else:
                loss, wall_clock_time, compute_efficiency, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_selective_greedy(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
                ratio = compute_efficiency

        elif args.alg == 'fedbyot_logit_adj_greedy':
            loss, wall_clock_time, compute_efficiency, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_logit_adj_greedy(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            ratio = compute_efficiency

        elif args.alg == 'fedbyot_lc':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_lc(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_rs':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_rs(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_selective':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_selective(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_selective_ce_fallback':
            result = fedbyot_selective_ce_fallback(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            (
                loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes,
                kd_std, entropy, byot_alpha_mean, byot_alpha_min, byot_alpha_max,
            ) = result
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_lc_selective':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_lc_selective(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_rs_selective':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_rs_selective(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_lc_greedy':
            loss, wall_clock_time, compute_efficiency, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_lc_greedy(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            ratio = compute_efficiency

        elif args.alg == 'fedbyot_rs_greedy':
            loss, wall_clock_time, compute_efficiency, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_rs_greedy(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            ratio = compute_efficiency

        elif args.alg == 'fedmlb':
            if dataloaders[net_id] is None:
                print(f"[-] Client {net_id} has no data. Skipping FedMLB training.")
                loss = 0.0
            else:
                loss = fedmlb(
                    net, global_model, dataloaders[net_id], optimizer, device, args
                )
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedavg' or args.alg == 'fedavgM' or args.alg == 'fedag' or args.alg == 'fedadam' or args.alg == 'fedexp' or args.alg == 'flocora':
            if dataloaders[net_id] is None:
                print(f"[-] Client {net_id} has no data. Skipping local training.")
                loss = 0.0
            else:
                loss = fedavg(
                    net,
                    dataloaders[net_id],
                    optimizer,
                    device,
                    args,
                    fedgkd_teacher=fedgkd_teacher,
                )
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedrs':
            loss = fedrs(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedlc':
            loss = fedlc(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedacl':
            loss = fedacl(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedprox':
            loss, correct_conf, entropy = fedprox(net, global_model, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'moon':
            loss, correct_conf, entropy = moon(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'scaffold':
            loss = scaffold(
                net,
                global_model,
                global_control,
                client_controls[net_id],
                dataloaders[net_id],
                optimizer,
                device,
                args,
            )
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedrcl':
            loss = fedrcl(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedsol':
            loss = fedsol(net, global_model, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedacg':
            loss = fedacg(net, global_model, prev_global_model, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot':
            fedbyot_result = fedbyot(
                net,
                global_model,
                prev_net,
                dataloaders[net_id],
                optimizer,
                device,
                args,
                scaffold_global_control=(
                    global_control if use_scaffold else None
                ),
                scaffold_local_control=(
                    client_controls[net_id]
                    if use_scaffold else None
                ),
                fedgkd_teacher=fedgkd_teacher,
            )
            branch_freq_stats = None
            if len(fedbyot_result) == 12:
                (
                    loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy,
                    byot_alpha_mean, byot_alpha_min, byot_alpha_max, branch_freq_stats,
                ) = fedbyot_result
            elif len(fedbyot_result) == 11:
                (
                    loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy,
                    byot_alpha_mean, byot_alpha_min, byot_alpha_max,
                ) = fedbyot_result
            else:
                loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_result
            merge_train_branch_freq_stats(total_branch_freq_stats, branch_freq_stats)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_logit_adj':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_logit_adj(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_dynamic_temp':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std, entropy = fedbyot_dynamic_temp(net, global_model, prev_net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_flexmatch':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std = fedbyot_flexmatch(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_freematch':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std = fedbyot_freematch(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_percentile':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std = fedbyot_percentile(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_round_aware':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std = fedbyot_round_aware(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        elif args.alg == 'fedbyot_focal':
            loss, ratio, rfd, feat_ratio, correct_conf, zero_kd_classes, kd_std = fedbyot_focal(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        else:
            loss = fedavg(net, dataloaders[net_id], optimizer, device, args)
            wall_clock_time = time.time() - start_time

        if use_scaffold:
            local_steps = args.epochs * len(dataloaders[net_id])

            new_c, delta_c = update_scaffold_local_control(
                net=net,
                global_model=global_model,
                global_control=global_control,
                local_control=client_controls[net_id],
                lr=lr,
                local_steps=local_steps,
            )

            new_client_controls[net_id] = new_c
            client_control_deltas[net_id] = delta_c

        total_loss += loss
        total_entropy += entropy
        total_ratio += ratio
        total_rfd += rfd
        total_feat_ratio += feat_ratio
        total_byot_alpha_mean += byot_alpha_mean
        total_byot_alpha_min += byot_alpha_min
        total_byot_alpha_max += byot_alpha_max
        client_byot_alpha_stats[int(net_id)] = {
            "mean": float(byot_alpha_mean),
            "min": float(byot_alpha_min),
            "max": float(byot_alpha_max),
        }
        reliability_stats = getattr(args, "_last_client_reliability_proxy_stats", None)
        if reliability_stats is not None:
            client_reliability_proxy_stats[int(net_id)] = dict(reliability_stats)
        proxy_stats = getattr(args, "_last_client_skew_proxy_stats", None)
        if proxy_stats is not None:
            client_skew_proxy_stats[int(net_id)] = dict(proxy_stats)
        branch_need_stats = getattr(args, "_last_client_branch_need_stats", None)
        if branch_need_stats is not None:
            client_branch_need_stats[int(net_id)] = dict(branch_need_stats)
        adaptive_signal_stats = getattr(args, "_last_client_adaptive_signal_stats", None)
        if adaptive_signal_stats is not None:
            client_adaptive_signal_stats[int(net_id)] = dict(adaptive_signal_stats)
        total_correct_conf += correct_conf
        total_zero_kd += zero_kd_classes
        total_kd_std += kd_std

        total_time += wall_clock_time
        total_efficiency += compute_efficiency

        if sequential_client_execution:

            net.to('cpu')
            if prev_net is not None:
                prev_net.to('cpu')

        if update_step_records is not None:
            args._last_round_update_step_records.extend(update_step_records)

    if use_scaffold and scaffold_results is not None:
        scaffold_results['new_client_controls'] = new_client_controls
        scaffold_results['client_control_deltas'] = client_control_deltas

    num_clients = len(nets)
    avg_loss = total_loss / num_clients
    avg_ratio = total_ratio / num_clients
    avg_correct_conf = total_correct_conf / num_clients
    avg_zero_kd = total_zero_kd / num_clients
    avg_kd_std = total_kd_std / num_clients
    avg_rfd = total_rfd / num_clients
    avg_feat_ratio = total_feat_ratio / num_clients
    avg_byot_alpha_mean = total_byot_alpha_mean / num_clients
    avg_byot_alpha_min = total_byot_alpha_min / num_clients
    avg_byot_alpha_max = total_byot_alpha_max / num_clients
    avg_entropy = total_entropy / num_clients
    args._last_client_byot_alpha_stats = client_byot_alpha_stats
    args._last_round_client_reliability_proxy_stats = client_reliability_proxy_stats
    args._last_round_client_skew_proxy_stats = client_skew_proxy_stats
    args._last_round_client_branch_need_stats = client_branch_need_stats
    args._last_round_client_adaptive_signal_stats = client_adaptive_signal_stats
    args._last_client_reliability_proxy_stats = None
    args._last_client_skew_proxy_stats = None
    args._last_client_branch_need_stats = None
    args._last_client_adaptive_signal_stats = None
    args._last_train_branch_frequency_stats = finalize_train_branch_freq_stats(total_branch_freq_stats)

    avg_time = total_time / num_clients
    avg_efficiency = total_efficiency / num_clients

    status = "[Warmup]" if getattr(args, 'alg', '') == 'fedbyot' and round < getattr(args, 'warmup_rounds', 0) else "[Distill]"
    logger.info(
        f'At round: {round}, avg_loss: {avg_loss:.4f}, KD%: {avg_ratio*100:.1f}%, '
        f'EffAlpha(mean/min/max): {avg_byot_alpha_mean:.4f}/{avg_byot_alpha_min:.4f}/{avg_byot_alpha_max:.4f}, '
        f'Conf: {avg_correct_conf:.4f}, Entropy: {avg_entropy:.4f}, ZeroKD: {avg_zero_kd:.1f}, '
        f'Time: {avg_time:.2f}s, Processed: {avg_efficiency*100:.1f}%'
    )

    lr = adjust_lr(round, lr, args)

    return avg_loss, lr, avg_ratio, avg_rfd, avg_feat_ratio, avg_byot_alpha_mean, avg_byot_alpha_min, avg_byot_alpha_max
