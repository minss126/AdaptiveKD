import math

import torch

def validate_training_args(args):
    mode = args.byot_oracle_weight
    if mode == "none":
        if args.byot_oracle_reference_ckpt:
            raise ValueError("A reference checkpoint is only used with an oracle mode")
        return
    fixed = {
        "dataset": "cifar100", "model": "resnet18_byot", "alg": "fedbyot",
        "num_classes": 100, "in_channels": 3,
        "byot_branch_objective": "kd_only", "byot_beta": 0,
        "byot_active_branches": "1,2,3", "byot_branch_loss_reduction": "sum",
        "byot_branch_loss_scale": 1, "byot_teacher_source": "local",
        "byot_proxy_teacher_source": "same", "byot_branch_kd_target_mode": "full_teacher",
        "byot_branch_kd_filter": "none", "byot_branch_kd_loss_scale_mode": "native_t2",
        "byot_round_lambda_schedule": "none", "byot_client_proxy": "none",
        "byot_client_skew_proxy": "none", "byot_branch_need_proxy": "none",
        "byot_client_lambda_cutoff": 0, "byot_branch_gate": "none",
        "byot_lambda_gate_mode": "none", "byot_alpha_proxy": "none", "byot_sample_proxy": "none",
        "byot_reliability_dispersion_mode": "none", "byot_supervision_variability_mode": "none",
        "byot_kd_snr_mode": "none", "byot_branch_alphas": "",
        "adaptive_byot_alpha": False, "beta_aware_byot_alpha": False,
        "preserve_byot_proxy_rng": True, "train_file": "train", "cifar100_class_count": 0,
        "byot_blend_kd_adaptive": False, "use_fedlc": False,
        "use_fedgkd": False, "use_moon": False, "use_fedprox": False, "use_scaffold": False,
    }
    wrong = [f"--{k} must be {v!r}" for k, v in fixed.items() if getattr(args, k) != v]
    for name in ("teacher", "student"):
        if (getattr(args, f"byot_branch_kd_{name}_temperature") or args.temperature) != 1:
            wrong.append(f"{name} KD temperature must be 1")
    if not args.byot_oracle_reference_ckpt:
        wrong.append("--byot_oracle_reference_ckpt is required")
    if not math.isfinite(args.byot_alpha) or not args.byot_alpha > 0:
        wrong.append("--byot_alpha (lambda*) must be finite and positive")
    if wrong:
        raise ValueError("; ".join(wrong))

def moments(final_logits, branch_logits, reference_prob):
    teacher = final_logits.double().softmax(dim=-1)
    ref = reference_prob.double()
    error = (teacher - ref).square().sum(dim=-1)
    values = [error]
    for logits in branch_logits:
        branch = logits.double().softmax(dim=-1)
        discrepancy = branch - teacher
        values.extend((discrepancy.square().sum(dim=-1),
                       ((branch - ref) * discrepancy).sum(dim=-1)))
    return torch.stack(values, dim=-1)

def coefficients(mean_moments, min_d2=1e-12):
    if not math.isfinite(min_d2) or min_d2 <= 0:
        raise ValueError("min_d2 must be finite and positive")
    if not torch.isfinite(mean_moments).all():
        raise ValueError("Non-finite KD oracle moments")
    e = mean_moments[..., 0, None].clamp_min(0).sqrt()
    d2 = mean_moments[..., 1::2]
    g = mean_moments[..., 2::2]
    valid = d2 > min_d2
    safe = torch.where(valid, d2, torch.ones_like(d2))
    zero = torch.zeros_like(d2)
    exact = torch.where(valid, (g / safe).clamp_min(0), zero)
    lb = torch.where(valid, (1 - e / safe.sqrt()).clamp_min(0), zero)
    return e, d2, g, exact, lb, ~valid

def load_reference(path, device):
    from models.resnet_byot import multi_resnet18_kd

    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved.get("args", {})
    if (saved.get("checkpoint_role") != "centralized_teacher_only_final"
            or meta.get("dataset") != "cifar100"
            or meta.get("model") != "resnet18_byot"
            or meta.get("num_classes") != 100
            or meta.get("cifar100_class_count", 0)):
        raise ValueError("Use a full-CIFAR-100 centralized_teacher_only_final ResNet18-BYOT checkpoint")

    with torch.random.fork_rng(devices=[]):
        model = multi_resnet18_kd(num_classes=100, in_channels=3)
        model.load_state_dict(saved["global_model"], strict=True)
    return model.to(device).eval().requires_grad_(False)

@torch.no_grad()
def client_oracle_gates(model, reference, loader, device, mode):
    if mode not in {"exact", "lower_bound"} or reference is None:
        raise ValueError("An oracle mode and a loaded reference model are required")
    was_training = model.training
    model.eval()
    total = None
    n = 0
    try:
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            out = model(x)
            q = reference.forward_teacher(x)[1].double().softmax(dim=-1)
            batch = moments(out[0], out[1:4], q).sum(dim=0)
            total = batch if total is None else total + batch
            n += x.shape[0]
    finally:
        model.train(was_training)
    if n == 0:
        raise ValueError("No samples in the pre-local oracle pass")
    e, d2, g, exact, lb, degenerate = coefficients(total / n)
    gates = exact if mode == "exact" else lb
    stats = {"proxy": "oracle_" + mode, "sample_count": n, "E": float(e.item())}
    for b in range(3):
        stats.update({f"D2_B{b+1}": float(d2[b]), f"G_B{b+1}": float(g[b]),
                      f"exact_B{b+1}": float(exact[b]), f"lb_B{b+1}": float(lb[b]),
                      f"degenerate_B{b+1}": bool(degenerate[b]), f"gate_B{b+1}": float(gates[b])})
    return gates.float(), stats
