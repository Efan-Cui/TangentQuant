import logging
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union
import time # DEBUG_ONLY
import math

logger = logging.getLogger(__name__)


def asymmetric_per_channel_apq(weight: torch.Tensor, n_bits: int, candidate_ratio: float):
    """Apply APQ row-by-row following method/APQ.txt."""
    assert weight.dim() >= 2, "APQ expects at least 2D weight tensors"
    weight_2d = weight.reshape(weight.shape[0], -1)
    q_min = 0
    q_max = (2 ** n_bits) - 1
    top_k = max(1, int(weight_2d.shape[1] * candidate_ratio))

    q_opt = torch.zeros_like(weight_2d)
    delta = torch.zeros(weight_2d.shape[0], device=weight.device, dtype=weight.dtype)
    zero_point = torch.zeros(weight_2d.shape[0], device=weight.device, dtype=weight.dtype)

    eps = 1.0e-6
    for i in range(weight_2d.shape[0]):
        w_i = weight_2d[i]
        w_max = w_i.max()
        w_min = w_i.min()

        scale = (w_max - w_min) / q_max
        scale = torch.clamp(scale, min=eps)
        zp = torch.clamp(torch.round(-w_min / scale), q_min, q_max)
        v_cont = w_i / scale + zp

        q_base = torch.clamp(torch.round(v_cont), q_min, q_max)
        q_best = q_base.clone()
        cos_best = F.cosine_similarity(w_i, q_base - zp, dim=0, eps=eps)

        err = v_cont - q_base
        _, candidate_idx = torch.topk(err.abs(), k=top_k, largest=True, sorted=False)

        for idx in candidate_idx:
            idx = int(idx.item())
            if err[idx] == 0:
                continue
            step = 1.0 if err[idx] > 0 else -1.0
            q_temp = q_best.clone()
            q_temp[idx] = torch.clamp(q_best[idx] + step, q_min, q_max)
            cos_temp = F.cosine_similarity(w_i, q_temp - zp, dim=0, eps=eps)
            if cos_temp > cos_best:
                q_best = q_temp
                cos_best = cos_temp

        q_opt[i] = q_best
        delta[i] = scale
        zero_point[i] = zp

    return q_opt.reshape_as(weight), delta, zero_point


def quantize_channel_asymmetric(w: torch.Tensor, lower: float, upper: float, n_bits: int):
    q_max = float((2 ** n_bits) - 1)
    lower = float(lower)
    upper = float(upper)
    if upper <= lower:
        upper = lower + 1e-8
    scale = max((upper - lower) / q_max, 1e-8)
    zero_point = round(-lower / scale)
    zero_point = max(0, min(int(q_max), zero_point))
    q = torch.round(w / scale) + zero_point
    q = torch.clamp(q, 0, q_max)
    w_q = (q - zero_point) * scale
    return w_q, scale, zero_point


def compute_dst_svd_residual(
    weight: torch.Tensor,
    covariance: torch.Tensor,
    rank: int,
    damping: float,
):
    if weight.dim() != 2:
        raise NotImplementedError("DST-SVD currently supports 2D Linear weights only")
    weight_fp64 = torch.nan_to_num(
        weight.detach().to(device=weight.device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    covariance = torch.nan_to_num(
        covariance.to(device=weight.device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    c_in = weight_fp64.shape[1]
    if covariance.shape != (c_in, c_in):
        raise ValueError(f"DST-SVD covariance shape mismatch: expected {(c_in, c_in)}, got {tuple(covariance.shape)}")

    eye = torch.eye(c_in, device=weight.device, dtype=torch.float64)
    stable_cov = covariance + float(damping) * eye
    cholesky = None
    cur_damping = max(float(damping), 1e-6)
    for _ in range(5):
        try:
            cholesky = torch.linalg.cholesky(stable_cov)
            break
        except RuntimeError:
            cur_damping *= 10.0
            stable_cov = covariance + cur_damping * eye
    if cholesky is None:
        raise RuntimeError("DST-SVD failed to build a positive-definite covariance matrix")

    diag_mean = torch.diagonal(stable_cov).abs().mean().item()
    if diag_mean > 0:
        stable_cov = stable_cov / diag_mean
        cholesky = cholesky / math.sqrt(diag_mean)

    weight_tilde = weight_fp64 @ cholesky
    if not torch.isfinite(weight_tilde).all():
        weight_tilde = torch.nan_to_num(weight_tilde, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        u, s, vh = torch.linalg.svd(weight_tilde, full_matrices=False)
    except RuntimeError as err:
        logger.warning(
            "DST-SVD SVD failed on %s, fallback to CPU float64: %s",
            tuple(weight_tilde.shape),
            err,
        )
        weight_tilde_cpu = weight_tilde.detach().cpu()
        u_cpu, s_cpu, vh_cpu = torch.linalg.svd(weight_tilde_cpu, full_matrices=False)
        u = u_cpu.to(weight.device, dtype=torch.float64)
        s = s_cpu.to(weight.device, dtype=torch.float64)
        vh = vh_cpu.to(weight.device, dtype=torch.float64)
    rank = max(1, min(int(rank), u.shape[1], vh.shape[0]))
    u_r = u[:, :rank]
    s_r = s[:rank]
    vh_r = vh[:rank, :]

    l1 = u_r * s_r.unsqueeze(0)
    identity = torch.eye(cholesky.shape[0], device=weight.device, dtype=torch.float64)
    h_inv = torch.linalg.solve_triangular(cholesky, identity, upper=False)
    l2 = vh_r @ h_inv
    residual = weight_fp64 - (l1 @ l2)
    return residual.to(weight.dtype), l1.to(weight.dtype), l2.to(weight.dtype)


def compute_fat_quant_residual(
    weight: torch.Tensor,
    base_max: torch.Tensor,
    motion_ratio: torch.Tensor,
    rank: int,
    alpha: float,
    gamma: float,
):
    if weight.dim() != 2:
        raise NotImplementedError("FAT-Quant currently supports 2D Linear weights only")
    weight_fp64 = torch.nan_to_num(
        weight.detach().to(device=weight.device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    c_in = weight_fp64.shape[1]
    base_max = torch.nan_to_num(
        base_max.reshape(-1).to(device=weight.device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    motion_ratio = torch.nan_to_num(
        motion_ratio.reshape(-1).to(device=weight.device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if base_max.numel() != c_in or motion_ratio.numel() != c_in:
        raise ValueError(
            f"FAT-Quant stats shape mismatch: expected channel dim {c_in}, got "
            f"base={tuple(base_max.shape)}, motion={tuple(motion_ratio.shape)}"
        )

    eps = 1e-6
    weight_absmax = weight_fp64.abs().amax(dim=0).clamp_min(eps)
    modulated_max = base_max.clamp_min(eps) * (1.0 + float(gamma) * motion_ratio.clamp_min(0.0))
    lambda_vec = (modulated_max.clamp_min(eps).pow(float(alpha))) / (
        weight_absmax.pow(max(1.0 - float(alpha), 0.0))
    )
    lambda_vec = torch.nan_to_num(lambda_vec, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(eps)

    smoothed_weight = weight_fp64 * lambda_vec.unsqueeze(0)
    try:
        u, s, vh = torch.linalg.svd(smoothed_weight, full_matrices=False)
    except RuntimeError as err:
        logger.warning(
            "FAT-Quant SVD failed on %s, fallback to CPU float64: %s",
            tuple(smoothed_weight.shape),
            err,
        )
        smoothed_weight_cpu = smoothed_weight.detach().cpu()
        u_cpu, s_cpu, vh_cpu = torch.linalg.svd(smoothed_weight_cpu, full_matrices=False)
        u = u_cpu.to(weight.device, dtype=torch.float64)
        s = s_cpu.to(weight.device, dtype=torch.float64)
        vh = vh_cpu.to(weight.device, dtype=torch.float64)

    rank = max(1, min(int(rank), u.shape[1], vh.shape[0]))
    u_r = u[:, :rank]
    s_r = s[:rank]
    vh_r = vh[:rank, :]
    l1 = u_r * s_r.unsqueeze(0)
    l2 = vh_r
    residual = smoothed_weight - (l1 @ l2)
    return (
        residual.to(weight.dtype),
        l1.to(weight.dtype),
        l2.to(weight.dtype),
        lambda_vec.to(weight.dtype),
    )


def quantize_weight_with_importance_bits(
    weight: torch.Tensor,
    importance_score: torch.Tensor,
    bitwidths,
    ratios,
    assignment_axis: int = 1,
    sym: bool = False,
    scale_method: str = "min_max",
    quant_channel_dim: int = 0,
):
    if weight.dim() != 2:
        raise NotImplementedError("FAT dynamic-bit quantization currently supports 2D Linear weights only")
    if int(assignment_axis) not in (0, 1):
        raise NotImplementedError(f"FAT dynamic-bit quantization only supports assignment_axis in {{0,1}}, got {assignment_axis}")
    weight_fp32 = torch.nan_to_num(weight.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    importance_score = torch.nan_to_num(
        importance_score.reshape(-1).to(device=weight.device, dtype=torch.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    n_channel = weight_fp32.shape[int(assignment_axis)]
    if importance_score.numel() != n_channel:
        raise ValueError(
            f"FAT dynamic-bit score shape mismatch: expected {n_channel}, got {importance_score.numel()}"
        )
    if len(bitwidths) != len(ratios):
        raise ValueError("FAT-Dynamic-Bit bitwidths and ratios must have the same length")

    ratios = [float(v) for v in ratios]
    ratio_sum = sum(ratios)
    if ratio_sum <= 0:
        raise ValueError("FAT-Dynamic-Bit ratios must sum to a positive value")
    ratios = [v / ratio_sum for v in ratios]

    order = torch.argsort(importance_score, descending=True)
    counts = [int(n_channel * ratio) for ratio in ratios]
    assigned = sum(counts)
    if assigned < n_channel:
        counts[-1] += n_channel - assigned
    elif assigned > n_channel:
        counts[-1] -= assigned - n_channel

    bit_assignment = torch.empty(n_channel, dtype=torch.long, device=weight.device)
    start = 0
    for bit, count in zip(bitwidths, counts):
        end = min(start + max(int(count), 0), n_channel)
        if end > start:
            bit_assignment[order[start:end]] = int(bit)
        start = end
    if start < n_channel:
        bit_assignment[order[start:]] = int(bitwidths[-1])

    def _quantize_like_base_quantizer(tensor_2d: torch.Tensor, n_bits: int):
        if scale_method != "min_max":
            raise NotImplementedError(
                f"FAT-Dynamic-Bitv2 currently only supports scale_method=min_max, got {scale_method}"
            )
        if int(quant_channel_dim) not in (0, 1):
            raise NotImplementedError(
                f"FAT-Dynamic-Bitv2 currently only supports quant_channel_dim in {{0,1}}, got {quant_channel_dim}"
            )
        reduce_dim = 1 if int(quant_channel_dim) == 0 else 0
        x_min = tensor_2d.amin(dim=reduce_dim, keepdim=True)
        x_max = tensor_2d.amax(dim=reduce_dim, keepdim=True)
        x_min = torch.where(x_min > 0, torch.zeros_like(x_min), x_min)
        x_max = torch.where(x_max < 0, torch.zeros_like(x_max), x_max)

        if sym:
            n_levels = max((2 ** (int(n_bits) - 1)) - 1, 1)
            delta = torch.maximum(x_min.abs(), x_max.abs()) / float(n_levels)
            delta = delta.clamp_min(1.0e-6)
            zero_point = torch.zeros_like(delta, device=delta.device)
            x_int = torch.round(tensor_2d / delta) + zero_point
            x_quant = torch.clamp(x_int, -float(n_levels) - 1.0, float(n_levels))
            return (x_quant - zero_point) * delta

        n_levels = 2 ** int(n_bits)
        delta = (x_max - x_min) / float(n_levels - 1)
        delta = delta.clamp_min(1.0e-6)
        zero_point = torch.round(-x_min / delta)
        x_int = torch.round(tensor_2d / delta) + zero_point
        x_quant = torch.clamp(x_int, 0.0, float(n_levels - 1))
        return (x_quant - zero_point) * delta

    quantized = torch.zeros_like(weight_fp32)
    for bit in sorted({int(v) for v in bitwidths}, reverse=True):
        selected = torch.nonzero(bit_assignment == bit, as_tuple=False).reshape(-1)
        if selected.numel() == 0:
            continue
        if int(assignment_axis) == 1:
            w_slice = weight_fp32[:, selected]
            quantized[:, selected] = _quantize_like_base_quantizer(w_slice, int(bit))
        else:
            w_slice = weight_fp32[selected, :]
            quantized[selected, :] = _quantize_like_base_quantizer(w_slice, int(bit))

    return quantized.to(weight.dtype), bit_assignment


def assign_bits_by_importance_score(
    importance_score: torch.Tensor,
    c_in: int,
    bitwidths,
    ratios,
    device,
):
    if len(bitwidths) != len(ratios):
        raise ValueError("FAT-Dynamic-Bit bitwidths and ratios must have the same length")

    ratios = [float(v) for v in ratios]
    ratio_sum = sum(ratios)
    if ratio_sum <= 0:
        raise ValueError("FAT-Dynamic-Bit ratios must sum to a positive value")
    ratios = [v / ratio_sum for v in ratios]

    order = torch.argsort(importance_score, descending=True)
    counts = [int(c_in * ratio) for ratio in ratios]
    assigned = sum(counts)
    if assigned < c_in:
        counts[-1] += c_in - assigned
    elif assigned > c_in:
        counts[-1] -= assigned - c_in

    bit_assignment = torch.empty(c_in, dtype=torch.long, device=device)
    start = 0
    for bit, count in zip(bitwidths, counts):
        end = min(start + max(int(count), 0), c_in)
        if end > start:
            bit_assignment[order[start:end]] = int(bit)
        start = end
    if start < c_in:
        bit_assignment[order[start:]] = int(bitwidths[-1])
    return bit_assignment


def quantize_weight_with_dynamic_bits(
    weight: torch.Tensor,
    motion_ratio: torch.Tensor,
    bitwidths,
    ratios,
):
    return quantize_weight_with_importance_bits(weight, motion_ratio, bitwidths, ratios)


def pseudo_quantize_tensor_asymmetric(tensor: torch.Tensor, n_bits: int, channel_dim: int = -1):
    if tensor.numel() == 0:
        return tensor
    tensor = torch.nan_to_num(tensor.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_min = 0.0
    q_max = float((2 ** int(n_bits)) - 1)
    reduce_dim = channel_dim if channel_dim >= 0 else tensor.dim() + channel_dim
    lowers = tensor.amin(dim=reduce_dim, keepdim=True)
    uppers = tensor.amax(dim=reduce_dim, keepdim=True)
    uppers = torch.maximum(uppers, lowers + 1e-5)
    scale = ((uppers - lowers) / q_max).clamp_min(1e-6)
    q = torch.round((tensor - lowers) / scale)
    q = torch.clamp(q, q_min, q_max)
    return q * scale + lowers


def pseudo_quantize_tensor_asymmetric_ste(tensor: torch.Tensor, n_bits: int, channel_dim: int = -1):
    if tensor.numel() == 0:
        return tensor
    tensor = torch.nan_to_num(tensor.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_min = 0.0
    q_max = float((2 ** int(n_bits)) - 1)
    reduce_dim = channel_dim if channel_dim >= 0 else tensor.dim() + channel_dim
    lowers = tensor.amin(dim=reduce_dim, keepdim=True)
    uppers = tensor.amax(dim=reduce_dim, keepdim=True)
    uppers = torch.maximum(uppers, lowers + 1e-5)
    scale = ((uppers - lowers) / q_max).clamp_min(1e-6)
    q = round_ste((tensor - lowers) / scale)
    q = torch.clamp(q, q_min, q_max)
    return q * scale + lowers


def allocate_bits_by_score(
    score: torch.Tensor,
    target_avg_bit: float = 4.0,
    min_bit: int = 3,
    max_bit: int = 6,
):
    score = torch.nan_to_num(score.reshape(-1).float(), nan=0.0, posinf=0.0, neginf=0.0)
    c_in = int(score.numel())
    if c_in <= 0:
        return torch.zeros(0, dtype=torch.long, device=score.device)
    total_budget = int(round(c_in * float(target_avg_bit)))
    min_total = c_in * int(min_bit)
    max_total = c_in * int(max_bit)
    total_budget = max(min_total, min(max_total, total_budget))

    bits = torch.full((c_in,), int(min_bit), dtype=torch.long, device=score.device)
    remaining_budget = total_budget - min_total
    if remaining_budget <= 0:
        return bits

    score_sum = float(score.sum().item())
    if score_sum > 0:
        extra_bits = torch.round((score / score_sum) * float(remaining_budget)).long()
        bits = torch.clamp(bits + extra_bits, min=int(min_bit), max=int(max_bit))

    current_used = int(bits.sum().item())
    budget_diff = total_budget - current_used
    if budget_diff > 0:
        order = torch.argsort(score, descending=True)
        for idx in order:
            if budget_diff <= 0:
                break
            idx = int(idx.item())
            if bits[idx] < int(max_bit):
                bits[idx] += 1
                budget_diff -= 1
    elif budget_diff < 0:
        order = torch.argsort(score, descending=False)
        for idx in order:
            if budget_diff >= 0:
                break
            idx = int(idx.item())
            if bits[idx] > int(min_bit):
                bits[idx] -= 1
                budget_diff += 1
    return bits


def quantize_weight_with_mixed_precision_bits(
    weight: torch.Tensor,
    bit_assignment: torch.Tensor,
    assignment_axis: int = 1,
    ste: bool = False,
):
    if weight.dim() != 2:
        raise NotImplementedError("Mixed-precision quantization currently supports 2D Linear weights only")
    if int(assignment_axis) not in (0, 1):
        raise NotImplementedError(f"Mixed-precision quantization only supports assignment_axis in {{0,1}}, got {assignment_axis}")
    weight_src = weight.float() if ste else weight.detach().float()
    weight_fp32 = torch.nan_to_num(weight_src, nan=0.0, posinf=0.0, neginf=0.0)
    bit_assignment = torch.nan_to_num(
        bit_assignment.reshape(-1).to(device=weight.device, dtype=torch.long),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    n_channel = weight_fp32.shape[int(assignment_axis)]
    if bit_assignment.numel() != n_channel:
        raise ValueError(f"Mixed-precision bit assignment mismatch: expected {n_channel}, got {bit_assignment.numel()}")
    quantized = torch.zeros_like(weight_fp32)
    quantize_fn = pseudo_quantize_tensor_asymmetric_ste if ste else pseudo_quantize_tensor_asymmetric
    for bit in sorted({int(v) for v in bit_assignment.tolist()}, reverse=True):
        selected = torch.nonzero(bit_assignment == bit, as_tuple=False).reshape(-1)
        if selected.numel() == 0:
            continue
        if int(assignment_axis) == 1:
            w_slice = weight_fp32[:, selected]
            quantized[:, selected] = quantize_fn(w_slice, int(bit), channel_dim=1)
        else:
            w_slice = weight_fp32[selected, :]
            quantized[selected, :] = quantize_fn(w_slice, int(bit), channel_dim=1)
    return quantized.to(weight.dtype), bit_assignment


def quantize_weight_with_channel_probe(
    weight: torch.Tensor,
    selected_cols: torch.Tensor,
    base_bit: int,
    probe_bit: int,
    assignment_axis: int = 1,
):
    if weight.dim() != 2:
        raise NotImplementedError("FAT channel probe currently supports 2D Linear weights only")
    if int(assignment_axis) not in (0, 1):
        raise NotImplementedError(f"FAT channel probe only supports assignment_axis in {{0,1}}, got {assignment_axis}")
    weight_fp32 = torch.nan_to_num(weight.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    n_channel = weight_fp32.shape[int(assignment_axis)]
    selected_cols = selected_cols.reshape(-1).to(device=weight.device, dtype=torch.long)
    selected_mask = torch.zeros(n_channel, dtype=torch.bool, device=weight.device)
    if selected_cols.numel() > 0:
        selected_mask[selected_cols.clamp(0, n_channel - 1)] = True

    bit_assignment = torch.full((n_channel,), int(base_bit), dtype=torch.long, device=weight.device)
    bit_assignment[selected_mask] = int(probe_bit)

    quantized = torch.zeros_like(weight_fp32)
    eps = 1e-6
    for bit in sorted({int(base_bit), int(probe_bit)}, reverse=True):
        selected = torch.nonzero(bit_assignment == bit, as_tuple=False).reshape(-1)
        if selected.numel() == 0:
            continue
        if int(assignment_axis) == 1:
            w_slice = weight_fp32[:, selected]
        else:
            w_slice = weight_fp32[selected, :]
        q_max = max((2 ** (bit - 1)) - 1, 1)
        scale = w_slice.abs().amax(dim=1, keepdim=True).clamp_min(eps) / float(q_max)
        q = torch.round(w_slice / scale).clamp(-q_max, q_max)
        if int(assignment_axis) == 1:
            quantized[:, selected] = q * scale
        else:
            quantized[selected, :] = q * scale

    return quantized.to(weight.dtype), bit_assignment


def asymmetric_per_channel_nsaq(
    weight: torch.Tensor,
    n_bits: int,
    v_by_timestep: dict,
    low_percentiles,
    high_percentiles,
    timestep_weights=None,
):
    assert weight.dim() >= 2, "NSAQ expects at least 2D weight tensors"
    weight_2d = weight.reshape(weight.shape[0], -1).float()
    v_by_timestep = {int(t): v.reshape(-1).float().to(weight_2d.device) for t, v in v_by_timestep.items()}
    timesteps = sorted(v_by_timestep.keys())
    if len(timesteps) == 0:
        raise ValueError("NSAQ requires non-empty timestep statistics")

    if timestep_weights is None:
        timestep_weights = {t: 1.0 / len(timesteps) for t in timesteps}
    else:
        total = sum(float(v) for v in timestep_weights.values())
        timestep_weights = {int(t): float(v) / max(total, 1e-8) for t, v in timestep_weights.items()}

    cout = weight_2d.shape[0]
    delta = torch.zeros(cout, dtype=weight_2d.dtype, device=weight_2d.device)
    zero_point = torch.zeros(cout, dtype=weight_2d.dtype, device=weight_2d.device)
    lowers = torch.zeros(cout, dtype=weight_2d.dtype, device=weight_2d.device)
    uppers = torch.zeros(cout, dtype=weight_2d.dtype, device=weight_2d.device)
    best_scores = torch.zeros(cout, dtype=weight_2d.dtype, device=weight_2d.device)

    for j in range(cout):
        w = weight_2d[j]
        best = None
        for p_low in low_percentiles:
            for p_high in high_percentiles:
                if p_low >= p_high:
                    continue
                lower = torch.quantile(w, float(p_low) / 100.0).item()
                upper = torch.quantile(w, float(p_high) / 100.0).item()
                if upper <= lower:
                    continue
                w_q, scale, zp = quantize_channel_asymmetric(w, lower, upper, n_bits=n_bits)
                delta_w = (w - w_q).float()
                score = 0.0
                for t in timesteps:
                    lam = timestep_weights[t]
                    score_t = ((delta_w * delta_w) * v_by_timestep[t]).sum().item()
                    score += lam * score_t
                if best is None or score < best["score"]:
                    best = {
                        "score": score,
                        "scale": scale,
                        "zero_point": zp,
                        "lower": lower,
                        "upper": upper,
                    }
        if best is None:
            lower = w.min().item()
            upper = w.max().item()
            _, scale, zp = quantize_channel_asymmetric(w, lower, upper, n_bits=n_bits)
            delta_w = (w - ((torch.clamp(torch.round(w / scale) + zp, 0, (2 ** n_bits) - 1) - zp) * scale)).float()
            score = 0.0
            for t in timesteps:
                lam = timestep_weights[t]
                score_t = ((delta_w * delta_w) * v_by_timestep[t]).sum().item()
                score += lam * score_t
            best = {
                "score": score,
                "scale": scale,
                "zero_point": zp,
                "lower": lower,
                "upper": upper,
            }
        delta[j] = best["scale"]
        zero_point[j] = best["zero_point"]
        lowers[j] = best["lower"]
        uppers[j] = best["upper"]
        best_scores[j] = best["score"]
    return delta, zero_point, lowers, uppers, best_scores


def asymmetric_per_channel_fg_bgr(
    weight: torch.Tensor,
    n_bits: int,
    hessian: torch.Tensor,
    n_search: int = 5,
    max_iter: int = 3,
    tol: float = 1e-6,
    eps: float = 1e-9,
):
    if weight.dim() != 2:
        raise NotImplementedError("FG-BGR currently supports 2D Linear weights only")
    weight_fp64 = torch.nan_to_num(
        weight.detach().to(device=weight.device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    hessian = torch.nan_to_num(
        hessian.to(device=weight.device, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    cout, cin = weight_fp64.shape
    if hessian.shape != (cin, cin):
        raise ValueError(f"FG-BGR hessian shape mismatch: expected {(cin, cin)}, got {tuple(hessian.shape)}")

    hessian = 0.5 * (hessian + hessian.transpose(0, 1))
    if not torch.isfinite(hessian).all():
        raise ValueError("FG-BGR hessian contains non-finite values")
    q_max = float((2 ** int(n_bits)) - 1)
    if q_max <= 0:
        raise ValueError(f"Invalid FG-BGR bitwidth: {n_bits}")

    ones_vec = torch.ones((cin, 1), device=weight.device, dtype=torch.float64)
    v_h = hessian @ ones_vec
    s_h = float((ones_vec.transpose(0, 1) @ v_h).item())
    s_h = max(s_h, float(eps))

    e_w = (weight_fp64 @ v_h) / s_h
    w_h = weight_fp64 @ hessian
    w_min = weight_fp64.amin(dim=1, keepdim=True)
    w_max = weight_fp64.amax(dim=1, keepdim=True)
    delta_step = 0.005 * (w_max - w_min)

    best_loss = torch.full((cout, 1), float("inf"), device=weight.device, dtype=torch.float64)
    best_delta = torch.zeros((cout, 1), device=weight.device, dtype=torch.float64)
    best_zero_point = torch.zeros((cout, 1), device=weight.device, dtype=torch.float64)

    for i in range(1, int(n_search) + 1):
        lower = w_min + float(i) * delta_step
        upper = w_max - float(i) * delta_step
        upper = torch.maximum(upper, lower + float(eps))

        w_c = torch.clamp(weight_fp64, lower, upper)
        w_c_min = w_c.amin(dim=1, keepdim=True)
        w_c_max = w_c.amax(dim=1, keepdim=True)
        delta = ((w_c_max - w_c_min) / q_max).clamp_min(float(eps))
        zero_point = torch.clamp(torch.round(-w_c_min / delta), 0.0, q_max)
        w_q = torch.clamp(torch.round(weight_fp64 / delta) + zero_point, 0.0, q_max)

        prev_global_loss = float("inf")
        for _ in range(int(max_iter)):
            w_int = w_q - zero_point
            num = torch.sum(w_h * w_int, dim=1, keepdim=True)
            den = torch.sum((w_int @ hessian) * w_int, dim=1, keepdim=True)
            delta = torch.clamp(num / (den + float(eps)), min=float(eps))
            delta = torch.nan_to_num(delta, nan=float(eps), posinf=1.0, neginf=float(eps)).clamp_min(float(eps))

            e_wq = (w_q @ v_h) / s_h
            zero_point = torch.clamp(torch.round(e_wq - (e_w / delta)), 0.0, q_max)
            zero_point = torch.nan_to_num(zero_point, nan=0.0, posinf=q_max, neginf=0.0)
            w_q = torch.clamp(torch.round(weight_fp64 / delta) + zero_point, 0.0, q_max)

            error = weight_fp64 - delta * (w_q - zero_point)
            global_loss = float(torch.sum((error @ hessian) * error).item())
            if abs(prev_global_loss - global_loss) < float(tol):
                break
            prev_global_loss = global_loss

        error = weight_fp64 - delta * (w_q - zero_point)
        channel_loss = torch.sum((error @ hessian) * error, dim=1, keepdim=True)
        update_mask = channel_loss < best_loss
        best_loss = torch.where(update_mask, channel_loss, best_loss)
        best_delta = torch.where(update_mask, delta, best_delta)
        best_zero_point = torch.where(update_mask, zero_point, best_zero_point)

    best_delta = best_delta.reshape(-1)
    best_zero_point = best_zero_point.reshape(-1)
    best_w_q = torch.clamp(
        torch.round(weight_fp64 / best_delta.reshape(-1, 1)) + best_zero_point.reshape(-1, 1),
        0.0,
        q_max,
    )
    if (not torch.isfinite(best_delta).all()) or (not torch.isfinite(best_zero_point).all()) or (not torch.isfinite(best_w_q).all()):
        raise ValueError("FG-BGR produced non-finite quantization parameters")
    return best_delta.to(weight.dtype), best_zero_point.to(weight.dtype), best_w_q.to(weight.dtype)

# ---------- the quantizers ------------------
class BaseQuantizer(nn.Module):
    """
    PyTorch Function that can be used for asymmetric quantization (also called uniform affine
    quantization). Quantizes its argument in the forward pass, passes the gradient 'straight
    through' on the backward pass, ignoring the quantization that occurred.
    Based on https://arxiv.org/abs/1806.08342.

    :param n_bits: number of bit for quantization
    :param symmetric: if True, the zero_point should always be 0
    :param per_group: if True, compute scale and zero_point in each channel
    :param scale_method: determines the quantization scale and zero point
    """
    def __init__(self, quant_config):
        super(BaseQuantizer, self).__init__()
        # --> Unpack the quant configurations
        # --> the MUST configs
        self.n_bits = quant_config.n_bits
        self.mixed_precision = quant_config.get('mixed_precision')
        self.timestep_wise = quant_config.get("timestep_wise")
        if self.mixed_precision is not None:
            # generate idx for list of quant parameters
            self.bit_idx = self.mixed_precision.index(self.n_bits)
        else:
            self.bit_idx = 0
        # INFO: support timestep-wise quant_params for act
        self.cur_timestep_id = 0  # assigned outside, in solver, should be [0~1000]

        self.per_group = quant_config.per_group
        self.channel_dim = quant_config.get("channel_dim", 0)
        self.scale_method = quant_config.scale_method
        self.round_mode = quant_config.round_mode
        # --> the optional configs
        self.sym = quant_config.get('sym', False)
        self.running_stat = quant_config.get('running_stat',False)  # INFO: use running_stat to accmulate quant_params, used in activation
        self.momentum = 0.95 if self.running_stat else None
        # INFO: seemingly always_zero means x_min should be 0, used in softmax quant, maybe rermove later, or a better name?
        self.always_zero = quant_config.get('always_zero', False)

        # quant parameters: [bitwidth, timestep]
        if self.mixed_precision is not None:
            self.n_bitwidth = len(self.mixed_precision)
        else:
            self.n_bitwidth = 1
        if self.timestep_wise:
            self.n_timestep = 1000  # the complete space
        else:
            self.n_timestep = 1

        # self.register_buffer('delta_list', torch.zeros([n_bitwidth, n_timestep]).fill_(-1.))
        # self.register_buffer('zero_point_list', torch.zeros([n_bitwidth, n_timestep]).fill_(-1.))
        self.register_buffer('delta_list', None)
        self.register_buffer('zero_point_list', None)
        self.register_buffer('delta', None)
        self.register_buffer('zero_point', None)

        # quant specs
        self.init_done = False

        # ---- attr for rounding ----
        self.register_buffer('alpha', None)
        self.soft_targets = quant_config.get('soft_targets', True)
        if self.round_mode == 'learned_hard_sigmoid':
            # params for sigmoid function
            self.gamma, self.zeta = -0.1, 1.1
            self.beta = 2/3

    def rounding(self, x: torch.Tensor):
        '''The Rounding Function: use delta & zero_point, get x_quant
        '''
        if self.round_mode == 'nearest':
            x_int = torch.round(x / self.delta)
        elif self.round_mode == 'nearest_ste':
            x_int = round_ste(x / self.delta)
        elif self.round_mode == 'stochastic':
            x_floor = torch.floor(x / self.delta)
            rest = (x / self.delta) - x_floor  # rest of rounding
            x_int = x_floor + torch.bernoulli(rest)
            logger.info('Draw stochastic sample')
        elif self.round_mode == 'learned_hard_sigmoid':
            x_floor = torch.floor(x / self.delta)
            if self.soft_targets:
                soft_targets = torch.clamp(torch.sigmoid(self.alpha) * (self.zeta - self.gamma) + self.gamma, 0, 1)
                x_int = x_floor + soft_targets
                if x_floor.dtype == torch.float16:
                    x_int = x_int.to(torch.float16)
            else:
                if self.alpha.dtype == torch.bool:
                    round_mask = self.alpha
                else:
                    round_mask = self.alpha >= 0
                x_int = x_floor + round_mask.to(device=x_floor.device, dtype=x_floor.dtype)
        else:
            raise ValueError('Wrong rounding mode')

        if self.sym:
            x_quant = torch.clamp(x_int, -self.n_levels - 1, self.n_levels)
        else:
            x_quant = torch.clamp(x_int + self.zero_point, 0, self.n_levels - 1)
        return x_quant

    def get_soft_targets(self):
        soft_targets = torch.clamp(torch.sigmoid(self.alpha) * (self.zeta - self.gamma) + self.gamma, 0, 1)
        return soft_targets

    def _map_runtime_timestep_to_buffer_id(self, timestep_id: int):
        if not self.timestep_wise:
            return 0
        if 0 <= timestep_id < int(self.n_timestep):
            return timestep_id

        timerange = getattr(self, "timerange", None)
        if timerange is not None:
            try:
                for idx, interval in enumerate(timerange):
                    if int(interval[0]) <= timestep_id <= int(interval[1]):
                        return idx
            except Exception:
                pass

        timestep_map = getattr(self, "timestep_to_buffer_id", None)
        if isinstance(timestep_map, dict) and timestep_id in timestep_map:
            return int(timestep_map[timestep_id])
        return None

    def _buffer_timestep_id(self):
        if not self.timestep_wise:
            return 0
        timestep_id = int(self.cur_timestep_id)
        mapped_timestep_id = self._map_runtime_timestep_to_buffer_id(timestep_id)
        if mapped_timestep_id is not None:
            return mapped_timestep_id
        logger.warning(
            "Quantizer %s received out-of-range timestep id %s for n_timestep=%s; "
            "falling back to buffer index 0. This usually means timestep-wise buffers "
            "were not rebuilt after switching timerange mode.",
            getattr(self, "module_name", self.__class__.__name__),
            timestep_id,
            self.n_timestep,
        )
        return 0

    def forward(self, x: torch.Tensor):

        if self.init_done is not True:
            if self.mixed_precision is not None:
                # save the n_bits, bit_idx to avoid overwrite
                for i_bitwidth, n_bits in enumerate(self.mixed_precision):
                    assert 2 <= n_bits <= 16, 'bitwidth not supported'
                    self.init_quant_params(x, self.per_group, momentum=self.running_stat, n_bits=n_bits)
                    # logging.warning('forwarding qnn without initialize quant params, the data is used for init')
            else:
                self.init_quant_params(x, self.per_group, momentum=self.running_stat)

            # INFO: the mixed precision, online choosing self.alpha
            # does not fit with the q-diffusion optimization (replacing a nn.Parameter)
            buffer_timestep_id = self._buffer_timestep_id()
            self.delta = self.delta_list[self.bit_idx, buffer_timestep_id]
            self.zero_point = self.zero_point_list[self.bit_idx, buffer_timestep_id]
        elif self.delta is None or self.zero_point is None:
            buffer_timestep_id = self._buffer_timestep_id()
            self.delta = self.delta_list[self.bit_idx, buffer_timestep_id]
            self.zero_point = self.zero_point_list[self.bit_idx, buffer_timestep_id]

        assert not torch.all(self.delta == -1) # check if not -1

        self.n_levels = 2 ** self.n_bits if not self.sym else 2 ** (self.n_bits - 1) - 1
        # start quantization
        # print(f"x shape {x.shape} delta shape {self.delta.shape} zero shape {self.zero_point.shape}")
        x_quant = self.rounding(x)
        if self.sym:
            x_dequant = x_quant * self.delta
        else:
            x_dequant = (x_quant - self.zero_point) * self.delta
        # import ipdb; ipdb.set_trace()
        # x_quant_ = self.rounding(x)
        return x_dequant

    def init_quant_params(self, x: torch.Tensor, per_group: bool = False, momentum=False, n_bits=None):
        '''
        - could take different input shapes(both W and A): \
                    - [B,C,H,W] (acitvation)
                    - [C1,C2,K,K] (conv weight)
                    - [C1,C2] (linear weight)
        - support different init scale: 'min-max' and 'min_lq_loss'
        '''
        # default use self.n_bits, specified for mixed_precision
        if self.mixed_precision is not None:
            i_bitwidth = self.mixed_precision.index(n_bits)
        else:
            i_bitwidth = 0
        if n_bits is None:
            n_bits = self.n_bits
        n_levels = 2 ** n_bits if not self.sym else 2 ** (n_bits - 1) - 1
        # grid_search_lp calls self.quantize() before forward() assigns self.n_levels.
        self.n_levels = n_levels

        delta, zero_point = None, None
        x_shape = x.shape
        if isinstance(x, nn.Parameter):  # some input weight is parameter, process the tensor
            x = x.data.clone()
        # the min-max quantization parameter init
        if per_group: # apply channel-wise scaling
            if per_group == 'channel':
                if self.channel_dim == 0:
                    n_channel = x.shape[0]  # n_groups = n_channel
                    x = x.reshape([n_channel,-1])
                elif self.channel_dim == 1:
                    n_channel = x.shape[1]
                    x.permute(1, 0, *range(2, x.dim()))
                    x = x.reshape([n_channel,-1])
            elif per_group == 'token':
                assert isinstance(self,ActQuantizer)
                if len(x.shape) < 2:
                    raise ValueError(
                        f"per-token activation quantization expects input dim >= 2, got shape {tuple(x.shape)} "
                        f"for module {getattr(self, 'module_name', 'unknown')}"
                    )
                if len(x.shape) == 2:
                    token_axis = 0
                else:
                    token_axis = x.dim() - 2
                n_token = x.shape[token_axis]
                permute_order = [token_axis] + [dim for dim in range(x.dim()) if dim != token_axis]
                x = x.permute(permute_order).reshape([n_token, -1])
            else:
                raise NotImplementedError
        else: # apply tensor-wise scaling, return a singular value
            x = x.reshape(-1)

        x_min = x.min(dim=-1)[0]
        x_min[x_min>0] = 0.
        x_max = x.max(dim=-1)[0] # INFO: used for some meaningless range
        x_max[x_max<0] = 0.

        if self.momentum:
            if not hasattr(self,'x_min'):
                # for the 1st time, save as x_min & x_max
                assert not hasattr(self, 'x_max') # both haven't initialized
                self.x_min = x_min
                self.x_max = x_max
            else:
                # momentum update of the x_min & x_max (from 2nd iteration)
                self.x_min = self.x_min*self.momentum + x_min*(1-self.momentum)
                self.x_max = self.x_max*self.momentum + x_max*(1-self.momentum)
                x_min = self.x_min
                x_max = self.x_max

        # DIRTY: fix some legacy checkpoints, where 'min_max' is 'max'
        if self.scale_method == 'max':
            self.scale_method = 'min_max'

        if self.scale_method == 'min_max':
            x_absmax = torch.maximum(x_min.abs(),x_max.abs())
            # x_absmax = torch.maximum(x.min(dim=-1)[0].abs(),x.max(dim=-1)[0].abs())  # ???: donnot know why not using x_min
            if self.sym: # symmetric_quant
                delta = x_absmax/n_levels
            else:
                delta = (x_max - x_min)/(n_levels-1)
            eps = 1.e-6
            if delta.min() < eps:  # if contain small range
                delta = delta.fill_(eps)
                warnings.warn('For layer "{}", quant stept size close to zero, set as EPS:{}'.format(self.module_name, eps))

            if self.always_zero or self.sym: # always set zero_point as 0, no clue what it is
                zero_point = torch.zeros_like(delta, device=delta.device)
            else:
                zero_point = torch.round(-x_min/delta)  # ???: why -x_min, save as unsigned int

        elif self.scale_method == 'grid_search_lp':

            eps=1.e-5
            step_size = 0.01
            range_scaling = torch.arange(0,1,step_size).to(x.device)
            x_candidate = x.unsqueeze(0)
            lp_scores = []
            for scale in range_scaling:
                scaled_max_i = (x_max * scale).unsqueeze(0)
                scaled_min_i = (x_min * scale).unsqueeze(0)
                x_q = self.quantize(x_candidate, scaled_max_i, scaled_min_i, n_batch=1)
                lp_scores.append(lp_loss(x_candidate, x_q, p=2., reduction='none', n_batch=1).squeeze(0))
            lp_loss_ranged = torch.stack(lp_scores)
            min_idx = torch.argmin(lp_loss_ranged) # the min idx 
            scaled_max = x_max * range_scaling[min_idx]
            scaled_min = x_min * range_scaling[min_idx]
            if not self.always_zero:
                delta = (scaled_max-scaled_min)/(2**n_bits-1)
                # DEBUG: delta seems to could be all-zero, is it right though?
                zero_point = (-scaled_min/delta+eps).round()
            else:
                delta = scaled_max/(2**n_bits-1)
                zero_point = torch.zeros_like(delta)
        else:
            # import ipdb; ipdb.set_trace()
            raise NotImplementedError

        # init the rounding parameters
        if self.round_mode == 'learned_hard_sigmoid':
            # logger.info('Init alpha to be FP32')
            delta_shape = [1]*len(x.shape)  # temporarily reshape self.delta to fit current x shape, x is reshaped into 2-dim, note that the x_shape are longer than x.shape
            delta_shape[:len(delta.shape)] = delta.shape
            delta_ = delta.reshape(delta_shape)
            x_floor = torch.floor(x / delta_)
            rest = (x / delta_) - x_floor  # rest of rounding [0, 1)
            alpha = -torch.log((self.zeta - self.gamma) / (rest - self.gamma) - 1)  # => sigmoid(alpha) = rest
            # reshape alpha to fit original x_shape, should be the same
            self.alpha = alpha.reshape(x_shape)

        # INFO: align the shape of the delta & zero_point
        # whether delta is single-value (tensor-wise) or of shape [C] (channel-wise)
        assert delta.shape == zero_point.shape
        if per_group == 'token':
            shape_ = [1] * len(x_shape)
            shape_[token_axis] = n_token
            delta = delta.reshape(shape_)
            zero_point = zero_point.reshape(shape_)
        else:
            shape_ = [1]*len(x_shape)  # note that the x.shape is not same with x_shape
            shape_[:len(delta.shape)] = delta.shape
            delta = delta.reshape(shape_)
            assert isinstance(delta, torch.Tensor), "during init, delta should be a tensor, instead of type: {}".format(type(self.delta))
            zero_point = zero_point.reshape(shape_)
            if self.channel_dim == 1:
                self.delta = self.delta.permute(1, 0, *range(2, x.dim()))
                self.zero_point = self.zero_point.permute(1, 0, *range(2, x.dim()))

        # INFO: asssign delta and zp to self.delta/zp
        # DIRTY: since delta could be [C], [C,1], [C,1,1,1], the len could not be determined when init delta_list (by x)
        target_timestep_id = self._buffer_timestep_id()
        if (
            self.delta_list is None
            or self.delta_list.shape[1] != self.n_timestep
        ): # init the delta_list according to actual delta/zp shape
            self.delta_list = torch.zeros([self.n_bitwidth, self.n_timestep]+list(delta.shape), dtype=delta.dtype).fill_(-1.).to(x.device)
            self.zero_point_list = torch.zeros([self.n_bitwidth, self.n_timestep]+list(zero_point.shape), dtype=zero_point.dtype).fill_(-1.).to(x.device)
        self.delta_list[i_bitwidth, target_timestep_id] = delta
        self.zero_point_list[i_bitwidth, target_timestep_id] = zero_point

    def quantize(self, x, x_max, x_min, n_batch=None):
        '''quantizing with given x_max, x_min, instead using delta and zero_point'''
        # when max, min has shape [N_bs], x has [N_bs, x_shape]
        # x would have multiple possible shapes
        if n_batch is not None:
            assert x_max.shape[0] == n_batch
            assert x_min.shape[0] == n_batch
            assert x.shape[0] == n_batch

        # quantize with given max and min values
        eps=1.e-4
        delta = (x_max - x_min) / (2 ** self.n_bits - 1) if not self.always_zero else x_max / (2 ** self.n_bits - 1)
        zero_point = (- x_min / (delta + eps)).round() if not self.always_zero else 0
        if n_batch is not None:
            delta = delta.reshape(list(delta.shape)+[1]*(len(x.shape) - len(delta.shape)))
            zero_point = zero_point.reshape(list(zero_point.shape)+[1]*(len(x.shape) - len(zero_point.shape)))
        # we assume weight quantization is always signed
        x_int = torch.round(x / (delta + eps))
        x_quant = torch.clamp(x_int + zero_point, 0, self.n_levels - 1)
        x_dequant = (x_quant - zero_point) * delta

        # check nan
        if torch.isnan(x_dequant).any() > 0:
            raise ValueError('nan exist in x_q')
        return x_dequant


    def bitwidth_refactor(self, refactored_bit: int):
        assert 2 <= refactored_bit <= 16, 'bitwidth not supported'
        self.n_bits = refactored_bit
        if self.mixed_precision is not None:
            # self.bit_idx = int(math.log2(self.n_bits))-1 # only used for mixed precision
            # i_bitwidth = self.mixed_precision.index(self.n_bits)
            self.bit_idx = self.mixed_precision.index(self.n_bits)


    def extra_repr(self):
        s = 'bit={n_bits}, scale_method={scale_method}, symmetric={sym}, per_group={per_group}, round_mode={round_mode}'
        return s.format(**self.__dict__)

class WeightQuantizer(BaseQuantizer):
    """
    :param n_bits: number of bit for quantization
    :param symmetric: if True, the zero_point should always be 0
    :param per_group: if True, compute scale and zero_point in each channel
    :param scale_method: determines the quantization scale and zero point
    """
    def __init__(self, quant_config):
        super(WeightQuantizer, self).__init__(quant_config)
        lwc_config = quant_config.get('lwc', {})
        if isinstance(lwc_config, bool):
            self.lwc_enable = bool(lwc_config)
            self.lwc_init_value = 4.0
        else:
            self.lwc_enable = bool(lwc_config.get('enable', False))
            self.lwc_init_value = float(lwc_config.get('init_value', 4.0))
        self.sigmoid = nn.Sigmoid()
        self.register_parameter('upbound_factor', None)
        self.register_parameter('lowbound_factor', None)
        fg_bgr_config = quant_config.get('fg_bgr', {})
        self.fg_bgr_enable = fg_bgr_config.get('enable', False)
        self.fg_bgr_n_search = int(fg_bgr_config.get('n_search', 5))
        self.fg_bgr_max_iter = int(fg_bgr_config.get('max_iter', 3))
        self.fg_bgr_tol = float(fg_bgr_config.get('tol', 1e-6))
        self.fg_bgr_eps = float(fg_bgr_config.get('eps', 1e-9))
        self.fg_bgr_stats = None
        self.fg_bgr_layer_name = None
        fat_dynamic_bit_v3_config = quant_config.get('fat_dynamic_bit_v3', {})
        self.fat_dynamic_bit_v3_enable = fat_dynamic_bit_v3_config.get('enable', False)
        fat_dynamic_bit_v2_config = quant_config.get('fat_dynamic_bit_v2', {})
        self.fat_dynamic_bit_v2_enable = fat_dynamic_bit_v2_config.get('enable', False)
        fat_channel_probe_config = quant_config.get('fat_channel_probe', {})
        self.fat_channel_probe_enable = fat_channel_probe_config.get('enable', False)
        fat_dynamic_bit_config = quant_config.get('fat_dynamic_bit', {})
        self.fat_dynamic_bit_enable = fat_dynamic_bit_config.get('enable', False)
        fat_quant_config = quant_config.get('fat_quant', {})
        self.fat_quant_enable = fat_quant_config.get('enable', False)
        fat_svd_config = quant_config.get('fat_svd', {})
        self.fat_svd_enable = fat_svd_config.get('enable', False)
        ta_lrc_config = quant_config.get('ta_lrc', {})
        self.ta_lrc_enable = ta_lrc_config.get('enable', False)
        svdquant_config = quant_config.get('svdquant', {})
        self.svdquant_enable = svdquant_config.get('enable', False)
        dst_svd_config = quant_config.get('dst_svd', {})
        self.dst_svd_enable = dst_svd_config.get('enable', False)
        lowrank_config = (
            fat_svd_config if self.fat_svd_enable else
            (fat_quant_config if self.fat_quant_enable else
            (ta_lrc_config if self.ta_lrc_enable else
            (dst_svd_config if self.dst_svd_enable else svdquant_config))
        ))
        self.lowrank_svd_enable = self.fat_svd_enable or self.fat_quant_enable or self.ta_lrc_enable or self.dst_svd_enable or self.svdquant_enable
        self.lowrank_svd_name = (
            'FAT-SVD' if self.fat_svd_enable else
            ('FAT-Quant' if self.fat_quant_enable else
            ('TA-LRC' if self.ta_lrc_enable else
            ('DST-SVD' if self.dst_svd_enable else ('SVDQuant' if self.svdquant_enable else None))
            ))
        )
        self.fat_dynamic_bit_runtime_name = (
            'FAT-Dynamic-Bitv3' if self.fat_dynamic_bit_v3_enable else
            'FAT-Dynamic-Bitv2' if self.fat_dynamic_bit_v2_enable else
            ('FAT-Dynamic-Bit' if self.fat_dynamic_bit_enable else None)
        )
        self.fat_dynamic_bit_name = 'FAT-Dynamic-Bit' if self.fat_dynamic_bit_enable else None
        self.dst_svd_rank = lowrank_config.get('rank', 32)
        self.dst_svd_damping = lowrank_config.get('damping', 1e-5)
        self.dst_svd_covariance = None
        self.dst_svd_layer_name = None
        fat_svd_like_config = fat_svd_config if self.fat_svd_enable else fat_quant_config
        self.fat_quant_alpha = fat_svd_like_config.get('alpha', 0.5)
        self.fat_quant_gamma = fat_svd_like_config.get('gamma', 2.0)
        self.fat_quant_layer_name = None
        self.fat_quant_stats = None
        self.fat_dynamic_bit_layer_name = None
        self.fat_dynamic_bit_stats = None
        self.fat_dynamic_bit_v3_layer_name = None
        self.fat_dynamic_bit_v3_stats = None
        self.fat_dynamic_bit_v2_layer_name = None
        self.fat_dynamic_bit_v2_stats = None
        self.fat_dynamic_bit_bitwidths = fat_dynamic_bit_config.get('bitwidths', [6, 5, 4, 3])
        self.fat_dynamic_bit_ratios = fat_dynamic_bit_config.get('ratios', [0.1, 0.2, 0.3, 0.4])
        self.fat_dynamic_bit_v3_target_avg_bit = float(fat_dynamic_bit_v3_config.get('target_avg_bit', 4.0))
        self.fat_dynamic_bit_v3_min_bit = int(fat_dynamic_bit_v3_config.get('min_bit', 3))
        self.fat_dynamic_bit_v3_max_bit = int(fat_dynamic_bit_v3_config.get('max_bit', 6))
        self.fat_dynamic_bit_v2_bitwidths = fat_dynamic_bit_v2_config.get('bitwidths', [6, 5, 4, 3])
        self.fat_dynamic_bit_v2_ratios = fat_dynamic_bit_v2_config.get('ratios', [0.1, 0.2, 0.3, 0.4])
        self.fat_dynamic_bit_v2_assignment_axis = str(
            fat_dynamic_bit_v2_config.get('assignment_axis', 'channel_dim')
        ).lower()
        self.fat_channel_probe_source = fat_channel_probe_config.get('source', 'fat_dynamic_bit_v2')
        self.fat_channel_probe_selection = fat_channel_probe_config.get('selection', 'top')
        self.fat_channel_probe_ratio = float(fat_channel_probe_config.get('probe_ratio', 0.1))
        self.fat_channel_probe_base_bit = int(fat_channel_probe_config.get('base_bit', self.n_bits))
        self.fat_channel_probe_probe_bit = int(fat_channel_probe_config.get('probe_bit', max(2, self.n_bits - 1)))
        self.fat_channel_probe_seed = int(fat_channel_probe_config.get('seed', 42))
        self.register_buffer('dst_svd_l1_list', None)
        self.register_buffer('dst_svd_l2_list', None)
        self.register_buffer('dst_svd_factor_mask', None)
        self.register_buffer('dst_svd_skip_mask', None)
        self.register_buffer('fat_quant_lambda_list', None)
        self.register_buffer('fat_dynamic_bit_weight_list', None)
        self.register_buffer('fat_dynamic_bit_assignment_list', None)
        self.register_buffer('fat_dynamic_bit_mask', None)
        self.register_buffer('fat_channel_probe_weight_list', None)
        self.register_buffer('fat_channel_probe_assignment_list', None)
        self.register_buffer('fat_channel_probe_mask', None)
        apq_config = quant_config.get('apq', {})
        self.apq_enable = apq_config.get('enable', False)
        self.apq_candidate_ratio = apq_config.get('candidate_ratio', 0.1)
        self.register_buffer('apq_q_list', None)
        nsaq_config = quant_config.get('nsaq', {})
        self.nsaq_enable = nsaq_config.get('enable', False)
        self.nsaq_stats_path = nsaq_config.get('stats_path')
        self.nsaq_low_percentiles = nsaq_config.get('low_percentiles', [0.0, 0.1, 0.5, 1.0, 2.0])
        self.nsaq_high_percentiles = nsaq_config.get('high_percentiles', [98.0, 99.0, 99.5, 99.9, 100.0])
        self.nsaq_timestep_weights = nsaq_config.get('timestep_weights', None)
        self.nsaq_stats_by_timestep = None
        self.nsaq_layer_name = None
        self.register_buffer('nsaq_lower_bounds', None)
        self.register_buffer('nsaq_upper_bounds', None)
        self.register_buffer('nsaq_best_scores', None)

        enabled_advanced = sum([
            1 if self.lowrank_svd_enable else 0,
            1 if self.fg_bgr_enable else 0,
            1 if self.fat_channel_probe_enable else 0,
            1 if self.fat_dynamic_bit_v3_enable else 0,
            1 if self.fat_dynamic_bit_v2_enable else 0,
            1 if self.fat_dynamic_bit_enable else 0,
            1 if self.apq_enable else 0,
            1 if self.nsaq_enable else 0,
        ])
        if enabled_advanced > 1:
            raise ValueError("FG-BGR/FAT-Channel-Probe/FAT-Dynamic-Bitv3/FAT-Dynamic-Bitv2/FAT-Dynamic-Bit/FAT-SVD/FAT-Quant/TA-LRC/SVDQuant/DST-SVD/APQ/NSAQ are mutually exclusive in WeightQuantizer")
        lwc_compatible_advanced = int(self.fat_dynamic_bit_v2_enable)
        if self.lwc_enable and (enabled_advanced - lwc_compatible_advanced) > 0:
            raise ValueError("LWC currently can only be combined with FAT-Dynamic-Bitv2 in WeightQuantizer")

    def _reshape_weight_for_lwc(self, x: torch.Tensor):
        x_shape = x.shape
        if self.per_group == 'channel':
            if self.channel_dim != 0:
                raise NotImplementedError('LWC currently only supports per-channel quantization on channel_dim=0')
            x_2d = x.reshape(x.shape[0], -1)
        elif not self.per_group:
            x_2d = x.reshape(1, -1)
        else:
            raise NotImplementedError(f"LWC does not support per_group={self.per_group}")
        return x_2d, x_shape

    def _ensure_lwc_parameters(self, x: torch.Tensor):
        if not self.lwc_enable:
            return
        x_2d, _ = self._reshape_weight_for_lwc(x.detach())
        n_group = x_2d.shape[0]
        need_init = (
            self.upbound_factor is None
            or self.lowbound_factor is None
            or self.upbound_factor.shape[0] != n_group
            or self.lowbound_factor.shape[0] != n_group
        )
        if not need_init:
            return
        upbound_factor = torch.ones((n_group, 1), device=x.device, dtype=torch.float32) * self.lwc_init_value
        lowbound_factor = torch.ones((n_group, 1), device=x.device, dtype=torch.float32) * self.lwc_init_value
        self.upbound_factor = nn.Parameter(upbound_factor)
        self.lowbound_factor = nn.Parameter(lowbound_factor)

    def _apply_lwc(self, x: torch.Tensor):
        self._ensure_lwc_parameters(x)
        if not self.lwc_enable:
            return x
        x_2d, x_shape = self._reshape_weight_for_lwc(x)
        x_min = x_2d.amin(dim=-1, keepdim=True)
        x_max = x_2d.amax(dim=-1, keepdim=True)
        x_max = self.sigmoid(self.upbound_factor).to(dtype=x_2d.dtype, device=x_2d.device) * x_max
        x_min = self.sigmoid(self.lowbound_factor).to(dtype=x_2d.dtype, device=x_2d.device) * x_min
        x_clipped = torch.max(torch.min(x_2d, x_max), x_min)
        return x_clipped.reshape(x_shape)

    def _compute_minmax_qparams_no_store(self, x: torch.Tensor, n_bits=None):
        if n_bits is None:
            n_bits = self.n_bits
        n_levels = 2 ** n_bits if not self.sym else 2 ** (n_bits - 1) - 1
        if self.per_group == 'channel':
            if self.channel_dim != 0:
                raise NotImplementedError('LWC currently only supports per-channel quantization on channel_dim=0')
            x_view = x.reshape([x.shape[0], -1])
        elif not self.per_group:
            x_view = x.reshape(1, -1)
        else:
            raise NotImplementedError(f"LWC does not support per_group={self.per_group}")

        x_min = x_view.amin(dim=-1)
        x_max = x_view.amax(dim=-1)
        x_min = torch.where(x_min > 0, torch.zeros_like(x_min), x_min)
        x_max = torch.where(x_max < 0, torch.zeros_like(x_max), x_max)

        if self.scale_method != 'min_max':
            raise NotImplementedError(
                f"PTQ reconstruction safe mode currently only supports min_max for LWC, got {self.scale_method}"
            )

        if self.sym:
            delta = torch.maximum(x_min.abs(), x_max.abs()) / n_levels
        else:
            delta = (x_max - x_min) / (n_levels - 1)
        delta = delta.clamp_min(1.0e-6)

        if self.always_zero or self.sym:
            zero_point = torch.zeros_like(delta, device=delta.device)
        else:
            zero_point = torch.round(-x_min / delta)

        shape_ = [1] * len(x.shape)
        shape_[0] = delta.shape[0]
        return delta.reshape(shape_), zero_point.reshape(shape_)

    def _get_fat_assignment_axis(self):
        if self.fat_dynamic_bit_v2_enable:
            if self.fat_dynamic_bit_v2_assignment_axis in ('channel_dim', 'auto'):
                if int(self.channel_dim) not in (0, 1):
                    raise NotImplementedError(
                        f"FAT-Dynamic-Bitv2 only supports channel_dim in {{0,1}}, got {self.channel_dim}"
                    )
                return int(self.channel_dim)
            if self.fat_dynamic_bit_v2_assignment_axis in ('input', 'in', 'in_channel', 'in_channels'):
                return 1
            if self.fat_dynamic_bit_v2_assignment_axis in ('output', 'out', 'out_channel', 'out_channels'):
                return 0
            raise ValueError(
                f"Unknown FAT-Dynamic-Bitv2 assignment_axis: {self.fat_dynamic_bit_v2_assignment_axis}"
            )
        return 1

    def _get_fat_assignment_size(self, x: torch.Tensor, assignment_axis: int):
        if x.dim() != 2:
            raise NotImplementedError("FAT assignment storage currently supports 2D Linear weights only")
        return int(x.shape[int(assignment_axis)])

    def _ensure_fat_dynamic_bit_storage(self, x: torch.Tensor):
        assignment_axis = self._get_fat_assignment_axis()
        assignment_size = self._get_fat_assignment_size(x, assignment_axis)
        if self.fat_dynamic_bit_mask is None:
            self.fat_dynamic_bit_mask = torch.zeros([self.n_timestep], dtype=torch.bool, device=x.device)
        if self.fat_dynamic_bit_weight_list is None or self.fat_dynamic_bit_weight_list.shape[1:] != x.shape:
            self.fat_dynamic_bit_weight_list = torch.zeros(
                [self.n_timestep, x.shape[0], x.shape[1]], dtype=x.dtype, device=x.device
            )
        if (
            self.fat_dynamic_bit_assignment_list is None
            or self.fat_dynamic_bit_assignment_list.shape[1] != assignment_size
        ):
            self.fat_dynamic_bit_assignment_list = torch.zeros(
                [self.n_timestep, assignment_size], dtype=torch.long, device=x.device
            )

    def _should_log_fat_dynamic_bit_init(self, buffer_timestep_id: int) -> bool:
        logged_slots = getattr(self, "_fat_dynamic_bit_logged_slots", None)
        if logged_slots is None:
            logged_slots = set()
            self._fat_dynamic_bit_logged_slots = logged_slots
        slot = int(buffer_timestep_id)
        if slot in logged_slots:
            return False
        logged_slots.add(slot)
        return True

    def _prepare_fat_dynamic_bit_weight(self, x: torch.Tensor):
        if not (self.fat_dynamic_bit_enable or self.fat_dynamic_bit_v2_enable or self.fat_dynamic_bit_v3_enable):
            return None
        bypass_cache_for_lwc = bool(self.lwc_enable and self.fat_dynamic_bit_v2_enable and torch.is_grad_enabled())
        buffer_timestep_id = self._buffer_timestep_id()
        if (not bypass_cache_for_lwc) and self.fat_dynamic_bit_mask is not None and bool(self.fat_dynamic_bit_mask[buffer_timestep_id].item()):
            return self.fat_dynamic_bit_weight_list[buffer_timestep_id]
        if self.fat_dynamic_bit_v3_enable:
            if self.fat_dynamic_bit_v3_stats is None:
                return None
            channel_order = self.fat_dynamic_bit_v3_stats["channel_order"]
            bit_assignment = self.fat_dynamic_bit_v3_stats["bit_assignment"]
            if isinstance(x, nn.Parameter):
                x = x.data.clone()
            try:
                x_fp32 = torch.nan_to_num(x.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                channel_order = channel_order.to(device=x.device, dtype=torch.long).reshape(-1)
                bit_assignment = bit_assignment.to(device=x.device, dtype=torch.long).reshape(-1)
                transformed = x_fp32.index_select(dim=1, index=channel_order)
                reordered_bits = bit_assignment.index_select(dim=0, index=channel_order)
                quantized_weight, bit_assignment = quantize_weight_with_mixed_precision_bits(
                    transformed,
                    reordered_bits,
                )
            except Exception as err:
                logger.warning(
                    "%s disabled for %s at timestep slot %s due to failure: %s",
                    self.fat_dynamic_bit_runtime_name,
                    getattr(self, "module_name", "unknown"),
                    self.cur_timestep_id,
                    err,
                )
                return None
            self._ensure_fat_dynamic_bit_storage(x)
            self.fat_dynamic_bit_weight_list[buffer_timestep_id] = quantized_weight.to(x.device, dtype=x.dtype)
            self.fat_dynamic_bit_assignment_list[buffer_timestep_id] = bit_assignment.to(x.device)
            self.fat_dynamic_bit_mask[buffer_timestep_id] = True
            if self._should_log_fat_dynamic_bit_init(buffer_timestep_id):
                logger.debug(
                    "%s weights initialized for %s at timestep slot %s with avg_bit=%.4f",
                    self.fat_dynamic_bit_runtime_name,
                    getattr(self, "module_name", "unknown"),
                    buffer_timestep_id,
                    float(bit_assignment.float().mean().item()) if bit_assignment.numel() > 0 else 0.0,
                )
            return self.fat_dynamic_bit_weight_list[buffer_timestep_id]
        if self.fat_dynamic_bit_v2_enable:
            if self.fat_dynamic_bit_v2_stats is None:
                return None
            importance_score = self.fat_dynamic_bit_v2_stats["joint_score"]
            bitwidths = self.fat_dynamic_bit_v2_bitwidths
            ratios = self.fat_dynamic_bit_v2_ratios
        else:
            if self.fat_dynamic_bit_stats is None:
                return None
            importance_score = self.fat_dynamic_bit_stats["motion_ratio"]
            bitwidths = self.fat_dynamic_bit_bitwidths
            ratios = self.fat_dynamic_bit_ratios
        if importance_score is None:
            return None
        preserve_lwc_graph = bool(self.fat_dynamic_bit_v2_enable and self.lwc_enable and torch.is_grad_enabled())
        if isinstance(x, nn.Parameter) and not preserve_lwc_graph:
            x = x.data.clone()
        try:
            assignment_axis = self._get_fat_assignment_axis()
            if self.fat_dynamic_bit_v2_enable and self.lwc_enable:
                bit_assignment = assign_bits_by_importance_score(
                    importance_score=importance_score,
                    c_in=self._get_fat_assignment_size(x, assignment_axis),
                    bitwidths=bitwidths,
                    ratios=ratios,
                    device=x.device,
                )
                x_lwc = self._apply_lwc(x)
                quantized_weight, bit_assignment = quantize_weight_with_mixed_precision_bits(
                    x_lwc,
                    bit_assignment,
                    assignment_axis=assignment_axis,
                    ste=bool(torch.is_grad_enabled()),
                )
            else:
                quantized_weight, bit_assignment = quantize_weight_with_importance_bits(
                    x,
                    importance_score=importance_score,
                    bitwidths=bitwidths,
                    ratios=ratios,
                    assignment_axis=assignment_axis,
                    sym=bool(self.sym),
                    scale_method=str(self.scale_method),
                    quant_channel_dim=int(self.channel_dim),
                )
        except Exception as err:
            logger.warning(
                "%s disabled for %s at timestep slot %s due to failure: %s",
                self.fat_dynamic_bit_runtime_name,
                getattr(self, "module_name", "unknown"),
                self.cur_timestep_id,
                err,
            )
            return None
        quantized_weight = quantized_weight.to(x.device, dtype=x.dtype)
        if not bypass_cache_for_lwc:
            self._ensure_fat_dynamic_bit_storage(x)
            self.fat_dynamic_bit_weight_list[buffer_timestep_id] = quantized_weight
            self.fat_dynamic_bit_assignment_list[buffer_timestep_id] = bit_assignment.to(x.device)
            self.fat_dynamic_bit_mask[buffer_timestep_id] = True
        if self._should_log_fat_dynamic_bit_init(buffer_timestep_id):
            logger.debug(
                "%s weights initialized for %s at timestep slot %s with bitwidths=%s ratios=%s",
                self.fat_dynamic_bit_runtime_name,
                getattr(self, "module_name", "unknown"),
                buffer_timestep_id,
                bitwidths,
                ratios,
            )
        return quantized_weight

    def _ensure_fat_channel_probe_storage(self, x: torch.Tensor):
        assignment_axis = int(self.channel_dim) if int(self.channel_dim) in (0, 1) else 1
        assignment_size = self._get_fat_assignment_size(x, assignment_axis)
        if self.fat_channel_probe_mask is None:
            self.fat_channel_probe_mask = torch.zeros([self.n_timestep], dtype=torch.bool, device=x.device)
        if self.fat_channel_probe_weight_list is None or self.fat_channel_probe_weight_list.shape[1:] != x.shape:
            self.fat_channel_probe_weight_list = torch.zeros(
                [self.n_timestep, x.shape[0], x.shape[1]], dtype=x.dtype, device=x.device
            )
        if (
            self.fat_channel_probe_assignment_list is None
            or self.fat_channel_probe_assignment_list.shape[1] != assignment_size
        ):
            self.fat_channel_probe_assignment_list = torch.zeros(
                [self.n_timestep, assignment_size], dtype=torch.long, device=x.device
            )

    def _prepare_fat_channel_probe_weight(self, x: torch.Tensor):
        if not self.fat_channel_probe_enable:
            return None
        if self.fat_channel_probe_mask is not None and bool(self.fat_channel_probe_mask[self.cur_timestep_id].item()):
            return self.fat_channel_probe_weight_list[self.cur_timestep_id]

        if self.fat_channel_probe_source == 'fat_dynamic_bit_v2':
            stats = self.fat_dynamic_bit_v2_stats
            if stats is None:
                return None
            importance_score = stats["joint_score"]
        else:
            raise ValueError(f"Unsupported fat_channel_probe source: {self.fat_channel_probe_source}")

        if importance_score is None:
            return None
        if isinstance(x, nn.Parameter):
            x = x.data.clone()

        assignment_axis = int(self.channel_dim) if int(self.channel_dim) in (0, 1) else 1
        n_channel = self._get_fat_assignment_size(x, assignment_axis)
        k = max(1, int(round(n_channel * self.fat_channel_probe_ratio)))
        selection = str(self.fat_channel_probe_selection).lower()
        importance_score = importance_score.reshape(-1).to(x.device)
        if selection == 'top':
            order = torch.argsort(importance_score, descending=True)
        elif selection == 'bottom':
            order = torch.argsort(importance_score, descending=False)
        elif selection == 'random':
            generator = torch.Generator(device=x.device)
            module_seed = sum(ord(ch) for ch in getattr(self, "module_name", ""))
            generator.manual_seed(int(self.fat_channel_probe_seed + module_seed))
            order = torch.randperm(c_in, device=x.device, generator=generator)
        else:
            raise ValueError(f"Unsupported fat_channel_probe selection: {self.fat_channel_probe_selection}")

        selected_cols = order[:k]
        quantized_weight, bit_assignment = quantize_weight_with_channel_probe(
            x,
            selected_cols=selected_cols,
            base_bit=self.fat_channel_probe_base_bit,
            probe_bit=self.fat_channel_probe_probe_bit,
            assignment_axis=assignment_axis,
        )
        self._ensure_fat_channel_probe_storage(x)
        self.fat_channel_probe_weight_list[self.cur_timestep_id] = quantized_weight.to(x.device, dtype=x.dtype)
        self.fat_channel_probe_assignment_list[self.cur_timestep_id] = bit_assignment.to(x.device)
        self.fat_channel_probe_mask[self.cur_timestep_id] = True
        logger.info(
            "FAT-Channel-Probe weights initialized for %s at timestep slot %s with selection=%s ratio=%.4f base_bit=%s probe_bit=%s",
            getattr(self, "module_name", "unknown"),
            self.cur_timestep_id,
            self.fat_channel_probe_selection,
            self.fat_channel_probe_ratio,
            self.fat_channel_probe_base_bit,
            self.fat_channel_probe_probe_bit,
        )
        return self.fat_channel_probe_weight_list[self.cur_timestep_id]

    def _ensure_dst_svd_storage(self, x: torch.Tensor, rank: int):
        if self.dst_svd_factor_mask is None:
            self.dst_svd_factor_mask = torch.zeros([self.n_timestep], dtype=torch.bool, device=x.device)
        if self.dst_svd_skip_mask is None:
            self.dst_svd_skip_mask = torch.zeros([self.n_timestep], dtype=torch.bool, device=x.device)
        if self.dst_svd_l1_list is None:
            self.dst_svd_l1_list = torch.zeros(
                [self.n_timestep, x.shape[0], rank], dtype=x.dtype, device=x.device
            )
        if self.dst_svd_l2_list is None:
            self.dst_svd_l2_list = torch.zeros(
                [self.n_timestep, rank, x.shape[1]], dtype=x.dtype, device=x.device
            )
        if self.fat_quant_enable and self.fat_quant_lambda_list is None:
            self.fat_quant_lambda_list = torch.ones(
                [self.n_timestep, x.shape[1]], dtype=x.dtype, device=x.device
            )

    def _get_dst_svd_factors(self):
        if self.dst_svd_factor_mask is None:
            return None, None
        if not bool(self.dst_svd_factor_mask[self.cur_timestep_id].item()):
            return None, None
        return (
            self.dst_svd_l1_list[self.cur_timestep_id],
            self.dst_svd_l2_list[self.cur_timestep_id],
        )

    def _prepare_dst_svd_residual(self, x: torch.Tensor):
        if not self.lowrank_svd_enable:
            return x, None, None
        if self.dst_svd_skip_mask is not None and bool(self.dst_svd_skip_mask[self.cur_timestep_id].item()):
            return x, None, None
        l1, l2 = self._get_dst_svd_factors()
        if l1 is None or l2 is None:
            if self.fat_quant_enable:
                if self.fat_quant_stats is None:
                    return x, None, None
            elif self.dst_svd_covariance is None:
                return x, None, None
            if isinstance(x, nn.Parameter):
                x = x.data.clone()
            try:
                if self.fat_quant_enable:
                    residual, l1, l2, lambda_vec = compute_fat_quant_residual(
                        x,
                        base_max=self.fat_quant_stats["base_max"],
                        motion_ratio=self.fat_quant_stats["motion_ratio"],
                        rank=self.dst_svd_rank,
                        alpha=self.fat_quant_alpha,
                        gamma=self.fat_quant_gamma,
                    )
                else:
                    residual, l1, l2 = compute_dst_svd_residual(
                        x,
                        covariance=self.dst_svd_covariance,
                        rank=self.dst_svd_rank,
                        damping=self.dst_svd_damping,
                    )
            except Exception as err:
                if self.dst_svd_skip_mask is None:
                    self.dst_svd_skip_mask = torch.zeros([self.n_timestep], dtype=torch.bool, device=x.device)
                self.dst_svd_skip_mask[self.cur_timestep_id] = True
                logger.warning(
                    "%s disabled for %s at timestep slot %s due to failure: %s",
                    self.lowrank_svd_name,
                    getattr(self, "module_name", "unknown"),
                    self.cur_timestep_id,
                    err,
                )
                return x, None, None
            if (not torch.isfinite(residual).all()) or (not torch.isfinite(l1).all()) or (not torch.isfinite(l2).all()):
                if self.dst_svd_skip_mask is None:
                    self.dst_svd_skip_mask = torch.zeros([self.n_timestep], dtype=torch.bool, device=x.device)
                self.dst_svd_skip_mask[self.cur_timestep_id] = True
                logger.warning(
                    "%s disabled for %s at timestep slot %s due to non-finite factors",
                    self.lowrank_svd_name,
                    getattr(self, "module_name", "unknown"),
                    self.cur_timestep_id,
                )
                return x, None, None
            self._ensure_dst_svd_storage(x, l1.shape[1])
            self.dst_svd_l1_list[self.cur_timestep_id] = l1.to(x.device, dtype=x.dtype)
            self.dst_svd_l2_list[self.cur_timestep_id] = l2.to(x.device, dtype=x.dtype)
            if self.fat_quant_enable:
                self.fat_quant_lambda_list[self.cur_timestep_id] = lambda_vec.to(x.device, dtype=x.dtype)
            self.dst_svd_factor_mask[self.cur_timestep_id] = True
            logger.info(
                "%s factors initialized for %s at timestep slot %s with rank=%s",
                self.lowrank_svd_name,
                getattr(self, "module_name", "unknown"),
                self.cur_timestep_id,
                l1.shape[1],
            )
            return residual, l1, l2
        residual = x
        if isinstance(residual, nn.Parameter):
            residual = residual.data.clone()
        if self.fat_quant_enable:
            lambda_vec = self.fat_quant_lambda_list[self.cur_timestep_id].to(residual.device, dtype=residual.dtype)
            residual = residual * lambda_vec.unsqueeze(0)
        residual = residual - (l1 @ l2).to(residual.device, dtype=residual.dtype)
        if not torch.isfinite(residual).all():
            if self.dst_svd_skip_mask is None:
                self.dst_svd_skip_mask = torch.zeros([self.n_timestep], dtype=torch.bool, device=residual.device)
            self.dst_svd_skip_mask[self.cur_timestep_id] = True
            logger.warning(
                "%s disabled for %s at timestep slot %s due to non-finite residual",
                self.lowrank_svd_name,
                getattr(self, "module_name", "unknown"),
                self.cur_timestep_id,
            )
            return x, None, None
        return residual, l1, l2

    def init_quant_params(self, x: torch.Tensor, per_group: bool = False, momentum=False, n_bits=None):
        if self.fg_bgr_enable:
            if self.sym:
                raise NotImplementedError('FG-BGR only supports asymmetric quantization')
            if per_group != 'channel' or self.channel_dim != 0:
                raise NotImplementedError('FG-BGR only supports per-channel quantization on channel_dim=0')
            if self.fg_bgr_stats is None or self.fg_bgr_stats.get("hessian") is None:
                raise ValueError(f"FG-BGR stats are missing for {getattr(self, 'module_name', 'unknown')}")

            if self.mixed_precision is not None:
                i_bitwidth = self.mixed_precision.index(n_bits)
            else:
                i_bitwidth = 0
            if n_bits is None:
                n_bits = self.n_bits

            if isinstance(x, nn.Parameter):
                x = x.data.clone()
            delta_vec, zero_point_vec, _ = asymmetric_per_channel_fg_bgr(
                x,
                n_bits=n_bits,
                hessian=self.fg_bgr_stats["hessian"],
                n_search=self.fg_bgr_n_search,
                max_iter=self.fg_bgr_max_iter,
                tol=self.fg_bgr_tol,
                eps=self.fg_bgr_eps,
            )
            shape_ = [1] * len(x.shape)
            shape_[:1] = [delta_vec.shape[0]]
            delta = delta_vec.reshape(shape_).to(x.device, dtype=x.dtype)
            zero_point = zero_point_vec.reshape(shape_).to(x.device, dtype=x.dtype)
            buffer_timestep_id = self._buffer_timestep_id()
            if self.delta_list is None or self.delta_list.shape[1] != self.n_timestep:
                self.delta_list = torch.zeros(
                    [self.n_bitwidth, self.n_timestep] + list(delta.shape),
                    dtype=delta.dtype,
                    device=x.device,
                ).fill_(-1.)
                self.zero_point_list = torch.zeros(
                    [self.n_bitwidth, self.n_timestep] + list(zero_point.shape),
                    dtype=zero_point.dtype,
                    device=x.device,
                ).fill_(-1.)
            self.delta_list[i_bitwidth, buffer_timestep_id] = delta
            self.zero_point_list[i_bitwidth, buffer_timestep_id] = zero_point
            return

        if self.fat_dynamic_bit_enable or self.fat_dynamic_bit_v2_enable or self.fat_dynamic_bit_v3_enable:
            _ = self._prepare_fat_dynamic_bit_weight(x)
            return
        if self.lowrank_svd_enable:
            residual, _, _ = self._prepare_dst_svd_residual(x)
            return BaseQuantizer.init_quant_params(self, residual, per_group, momentum, n_bits)
        super().init_quant_params(x, per_group, momentum, n_bits)
        if self.nsaq_enable and self.nsaq_stats_by_timestep is not None:
            if self.sym:
                raise NotImplementedError('NSAQ only supports asymmetric quantization')
            if per_group != 'channel' or self.channel_dim != 0:
                raise NotImplementedError('NSAQ only supports per-channel quantization on channel_dim=0')

            if self.mixed_precision is not None:
                i_bitwidth = self.mixed_precision.index(n_bits)
            else:
                i_bitwidth = 0
            if n_bits is None:
                n_bits = self.n_bits

            if isinstance(x, nn.Parameter):
                x = x.data.clone()

            delta_vec, zero_point_vec, lowers, uppers, best_scores = asymmetric_per_channel_nsaq(
                x,
                n_bits=n_bits,
                v_by_timestep=self.nsaq_stats_by_timestep,
                low_percentiles=self.nsaq_low_percentiles,
                high_percentiles=self.nsaq_high_percentiles,
                timestep_weights=self.nsaq_timestep_weights,
            )
            x_shape = x.shape
            shape_ = [1] * len(x_shape)
            shape_[:1] = [delta_vec.shape[0]]
            delta = delta_vec.reshape(shape_).to(x.device, dtype=x.dtype)
            zero_point = zero_point_vec.reshape(shape_).to(x.device, dtype=x.dtype)
            buffer_timestep_id = self._buffer_timestep_id()
            self.delta_list[i_bitwidth, buffer_timestep_id] = delta
            self.zero_point_list[i_bitwidth, buffer_timestep_id] = zero_point

            if self.nsaq_lower_bounds is None:
                self.nsaq_lower_bounds = torch.zeros([self.n_bitwidth, self.n_timestep, lowers.shape[0]], dtype=lowers.dtype, device=x.device)
                self.nsaq_upper_bounds = torch.zeros([self.n_bitwidth, self.n_timestep, uppers.shape[0]], dtype=uppers.dtype, device=x.device)
                self.nsaq_best_scores = torch.zeros([self.n_bitwidth, self.n_timestep, best_scores.shape[0]], dtype=best_scores.dtype, device=x.device)
            self.nsaq_lower_bounds[i_bitwidth, buffer_timestep_id] = lowers.to(x.device, dtype=x.dtype)
            self.nsaq_upper_bounds[i_bitwidth, buffer_timestep_id] = uppers.to(x.device, dtype=x.dtype)
            self.nsaq_best_scores[i_bitwidth, buffer_timestep_id] = best_scores.to(x.device, dtype=x.dtype)
            return

        if not self.apq_enable:
            return

        if self.sym:
            raise NotImplementedError('APQ only supports asymmetric quantization')
        if per_group != 'channel' or self.channel_dim != 0:
            raise NotImplementedError('APQ only supports per-channel quantization on channel_dim=0')

        if self.mixed_precision is not None:
            i_bitwidth = self.mixed_precision.index(n_bits)
        else:
            i_bitwidth = 0
        if n_bits is None:
            n_bits = self.n_bits

        if isinstance(x, nn.Parameter):
            x = x.data.clone()
        q_opt, _, _ = asymmetric_per_channel_apq(x, n_bits=n_bits, candidate_ratio=self.apq_candidate_ratio)
        q_opt = q_opt.to(x.device, dtype=x.dtype)
        buffer_timestep_id = self._buffer_timestep_id()
        if self.apq_q_list is None or self.apq_q_list.shape[1] != self.n_timestep:
            self.apq_q_list = torch.zeros(
                [self.n_bitwidth, self.n_timestep] + list(q_opt.shape),
                dtype=q_opt.dtype,
                device=q_opt.device,
            )
        self.apq_q_list[i_bitwidth, buffer_timestep_id] = q_opt

    def forward(self, x: torch.Tensor):
        if self.lwc_enable and self.fat_dynamic_bit_v2_enable:
            quantized_weight = self._prepare_fat_dynamic_bit_weight(x)
            if quantized_weight is not None:
                return quantized_weight
            if not hasattr(self, "_warned_missing_fat_dynamic_bit_v2_stats"):
                logger.warning(
                    "FAT-Dynamic-Bitv2 stats missing for %s; keep FP weight instead of falling back to clipping-only.",
                    getattr(self, "module_name", "unknown"),
                )
                self._warned_missing_fat_dynamic_bit_v2_stats = True
            return x
        if self.lwc_enable:
            if isinstance(x, nn.Parameter):
                x = x
            x_clipped = self._apply_lwc(x)
            recon_safe_mode = bool(getattr(self, "_ptq_recon_safe_mode", False))
            if self.mixed_precision is not None:
                current_n_bits = self.mixed_precision[self.bit_idx]
            else:
                current_n_bits = self.n_bits

            if recon_safe_mode:
                if self.init_done is not True:
                    if self.mixed_precision is not None:
                        for n_bits in self.mixed_precision:
                            assert 2 <= n_bits <= 16, 'bitwidth not supported'
                            self.init_quant_params(x_clipped.detach(), self.per_group, momentum=self.running_stat, n_bits=n_bits)
                    else:
                        self.init_quant_params(x_clipped.detach(), self.per_group, momentum=self.running_stat)
                else:
                    self.init_quant_params(x_clipped.detach(), self.per_group, momentum=self.running_stat, n_bits=current_n_bits)
                delta, zero_point = self._compute_minmax_qparams_no_store(x_clipped, n_bits=current_n_bits)
                self.delta = delta.detach()
                self.zero_point = zero_point.detach()
            else:
                if self.init_done is not True:
                    if self.mixed_precision is not None:
                        for n_bits in self.mixed_precision:
                            assert 2 <= n_bits <= 16, 'bitwidth not supported'
                            self.init_quant_params(x_clipped, self.per_group, momentum=self.running_stat, n_bits=n_bits)
                    else:
                        self.init_quant_params(x_clipped, self.per_group, momentum=self.running_stat)
                else:
                    self.init_quant_params(x_clipped, self.per_group, momentum=self.running_stat, n_bits=current_n_bits)

                buffer_timestep_id = self._buffer_timestep_id()
                delta = self.delta_list[self.bit_idx, buffer_timestep_id]
                zero_point = self.zero_point_list[self.bit_idx, buffer_timestep_id]
                self.delta = delta
                self.zero_point = zero_point

            assert not torch.all(delta == -1)
            self.n_levels = 2 ** self.n_bits if not self.sym else 2 ** (self.n_bits - 1) - 1
            x_int = round_ste(x_clipped / delta) + zero_point
            if self.sym:
                x_quant = torch.clamp(x_int, -self.n_levels - 1, self.n_levels)
            else:
                x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
            return (x_quant - zero_point) * delta

        if self.fat_channel_probe_enable:
            quantized_weight = self._prepare_fat_channel_probe_weight(x)
            if quantized_weight is not None:
                return quantized_weight
            return x if not isinstance(x, nn.Parameter) else x.data.clone()

        if self.fat_dynamic_bit_enable or self.fat_dynamic_bit_v2_enable or self.fat_dynamic_bit_v3_enable:
            quantized_weight = self._prepare_fat_dynamic_bit_weight(x)
            if quantized_weight is not None:
                return quantized_weight
            return x if not isinstance(x, nn.Parameter) else x.data.clone()

        if self.lowrank_svd_enable:
            residual, l1, l2 = self._prepare_dst_svd_residual(x)
            if self.init_done is not True:
                if self.mixed_precision is not None:
                    for n_bits in self.mixed_precision:
                        assert 2 <= n_bits <= 16, 'bitwidth not supported'
                        self.init_quant_params(x, self.per_group, momentum=self.running_stat, n_bits=n_bits)
                else:
                    self.init_quant_params(x, self.per_group, momentum=self.running_stat)
            buffer_timestep_id = self._buffer_timestep_id()
            self.delta = self.delta_list[self.bit_idx, buffer_timestep_id]
            self.zero_point = self.zero_point_list[self.bit_idx, buffer_timestep_id]

            assert not torch.all(self.delta == -1)
            self.n_levels = 2 ** self.n_bits if not self.sym else 2 ** (self.n_bits - 1) - 1
            x_int = round_ste(residual / self.delta) + self.zero_point
            if self.sym:
                x_quant = torch.clamp(x_int, -self.n_levels - 1, self.n_levels)
            else:
                x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
            residual_dequant = (x_quant - self.zero_point) * self.delta
            if l1 is None or l2 is None:
                return residual_dequant
            output = residual_dequant + (l1 @ l2).to(residual_dequant.device, dtype=residual_dequant.dtype)
            if self.fat_quant_enable:
                lambda_vec = self.fat_quant_lambda_list[self.cur_timestep_id].to(
                    residual_dequant.device, dtype=residual_dequant.dtype
                ).clamp_min(1e-6)
                output = output / lambda_vec.unsqueeze(0)
            return output

        if not self.apq_enable:
            return super().forward(x)

        if self.init_done is not True:
            if self.mixed_precision is not None:
                for n_bits in self.mixed_precision:
                    assert 2 <= n_bits <= 16, 'bitwidth not supported'
                    self.init_quant_params(x, self.per_group, momentum=self.running_stat, n_bits=n_bits)
            else:
                self.init_quant_params(x, self.per_group, momentum=self.running_stat)

            buffer_timestep_id = self._buffer_timestep_id()
            self.delta = self.delta_list[self.bit_idx, buffer_timestep_id]
            self.zero_point = self.zero_point_list[self.bit_idx, buffer_timestep_id]

        buffer_timestep_id = self._buffer_timestep_id()
        q_int = self.apq_q_list[self.bit_idx, buffer_timestep_id]
        self.delta = self.delta_list[self.bit_idx, buffer_timestep_id]
        self.zero_point = self.zero_point_list[self.bit_idx, buffer_timestep_id]
        return (q_int - self.zero_point) * self.delta

class ActQuantizer(BaseQuantizer):
    """
    :param n_bits: number of bit for quantization
    :param symmetric: if True, the zero_point should always be 0
    :param per_group: if True, compute scale and zero_point in each channel
    :param scale_method: determines the quantization scale and zero point
    """
    def __init__(self, quant_config):
        super(ActQuantizer, self).__init__(quant_config)


# ---------- some quantizer util funcs ------------------
class StraightThrough(nn.Module):
    def __init__(self, channel_num: int = 1):
        super().__init__()

    def forward(self, input):
        return input

def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x

def lp_loss(pred, tgt, p=2, reduction='none', n_batch=None):
    """
    loss function measured in L_p Norm
    """
    # INFO: add support for n_batch
    # reduce 'none means restricted to L2 norm, and reduce the dimension (more sum)
    # the input x could be [A,B],[A,B,C],[A,B,C,D], when has batch [N_bs,A,B]
    # ---------------------------------------------------------------------------
    # INFO: the original lp_loss func only sums on the 2nd dim, which is confusing
    # modify to sum all elements
    assert pred.shape == tgt.shape
    reduce_dims_except_0 = tuple(range(1,len(pred.shape)))
    reduce_dims_except_1 = tuple(range(2,len(pred.shape)))
    if n_batch is not None:
        assert pred.shape[0] == n_batch
        assert tgt.shape[0] == n_batch
        if reduction == 'none':
            # INFO: if tensor-wsie & none reduction, reduce_dim_except_1 is ()
            if len(reduce_dims_except_1) == 0:
                return ((pred-tgt).abs()**2).sum(dim=1)
            else:
                return ((pred-tgt).abs()**2).sum(dim=reduce_dims_except_1).mean(dim=1)
        elif reduction == 'all':
            return (pred-tgt).abs().pow(p).mean(dim=reduce_dims_except_0)
        else:
            raise NotImplementedError
    else:
        if reduction == 'none':
            return ((pred-tgt).abs()**2).sum(dim=reduce_dims_except_0).mean()
        elif reduction == 'all':
            return (pred-tgt).abs().pow(p).mean()
        else:
            raise NotImplementedError
