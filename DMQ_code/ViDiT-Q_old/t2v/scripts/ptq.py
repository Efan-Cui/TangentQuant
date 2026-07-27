import os
import sys
# sys.path.append(".")

import argparse, datetime, gc, yaml
import json
import logging
import numpy as np
import torch.nn.functional as F
import subprocess
import tempfile
from tqdm import tqdm, trange
from omegaconf import OmegaConf, ListConfig
import torch
import shutil
import fnmatch
import re
from mmengine.runner import set_random_seed
from pytorch_lightning import seed_everything

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import parse_configs
from opensora.utils.build_model import build_models
from opensora.utils.misc import to_torch_dtype

from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_layer import QuantLayer, find_interval
from qdiff.quantizer.base_quantizer import BaseQuantizer, WeightQuantizer, ActQuantizer, allocate_bits_by_score
from qdiff.utils import get_quant_calib_data
from qdiff.optimization.model_recon import model_reconstruction


logger = logging.getLogger(__name__)


_TSLWC_FISHER_WORKER_ARGS = {
    "--tslwc-fisher-worker": 0,
    "--tslwc-fisher-layer": 1,
    "--tslwc-fisher-result": 1,
    "--tslwc-fisher-selected-timesteps": 1,
    "--tslwc-fisher-batch-size": 1,
    "--tslwc-fisher-tau": 1,
    "--tslwc-fisher-max-in-features": 1,
}


def _strip_tslwc_fisher_worker_args(argv):
    filtered = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in _TSLWC_FISHER_WORKER_ARGS:
            i += 1 + _TSLWC_FISHER_WORKER_ARGS[arg]
            continue
        filtered.append(arg)
        i += 1
    return filtered


def _parse_tslwc_fisher_worker_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tslwc-fisher-worker", action="store_true")
    parser.add_argument("--tslwc-fisher-layer", type=str, default=None)
    parser.add_argument("--tslwc-fisher-result", type=str, default=None)
    parser.add_argument("--tslwc-fisher-selected-timesteps", type=str, default="[]")
    parser.add_argument("--tslwc-fisher-batch-size", type=int, default=1)
    parser.add_argument("--tslwc-fisher-tau", type=float, default=2.0)
    parser.add_argument("--tslwc-fisher-max-in-features", type=int, default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def _extract_opensora_block_idx_from_name(module_name):
    if module_name is None:
        return None
    match = re.search(r"(?:^|\.)blocks\.(\d+)\.", str(module_name))
    if match is None:
        return None
    return int(match.group(1))


def _normalize_opensora_block_name(module_name):
    block_idx = _extract_opensora_block_idx_from_name(module_name)
    if block_idx is None:
        return None
    return f"model.blocks.{block_idx}"


def _normalize_ta_sq_scores(payload):
    if payload is None:
        return {}
    if isinstance(payload, torch.Tensor):
        payload = payload.detach().cpu().tolist()
    if isinstance(payload, list):
        return {int(idx): float(value) for idx, value in enumerate(payload)}
    if isinstance(payload, dict):
        for key in ("scores", "timestep_scores", "per_timestep_mse"):
            if key in payload and isinstance(payload[key], (dict, list, torch.Tensor)):
                return _normalize_ta_sq_scores(payload[key])
        normalized = {}
        for key, value in payload.items():
            try:
                normalized[int(key)] = float(value)
            except (TypeError, ValueError):
                continue
        return normalized
    return {}


def load_ta_sq_scores(score_path):
    if score_path is None:
        raise ValueError("TA-SQ is enabled but `sensitivity_path` is not set.")
    if not os.path.exists(score_path):
        raise FileNotFoundError(f"TA-SQ sensitivity file not found: {score_path}")
    if score_path.endswith(".json"):
        with open(score_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    elif score_path.endswith((".pt", ".pth")):
        payload = torch.load(score_path, map_location="cpu")
    else:
        raise ValueError(f"Unsupported TA-SQ sensitivity file: {score_path}")
    scores = _normalize_ta_sq_scores(payload)
    if len(scores) == 0:
        raise ValueError(f"No valid timestep sensitivity scores found in {score_path}")
    return scores


def resolve_ta_sq_timesteps(available_timesteps, ta_sq_cfg):
    available_timesteps = [int(t) for t in available_timesteps]
    if ta_sq_cfg is None or not ta_sq_cfg.get("enable", False):
        return None, None

    selected_timesteps = ta_sq_cfg.get("selected_timesteps", None)
    source = "selected_timesteps"
    if selected_timesteps is not None:
        ranked_timesteps = [int(t) for t in selected_timesteps]
        ranked_scores = None
    else:
        scores = load_ta_sq_scores(ta_sq_cfg.get("sensitivity_path", None))
        overlap = [(timestep, scores[timestep]) for timestep in available_timesteps if timestep in scores]
        if len(overlap) == 0:
            raise ValueError(
                "TA-SQ did not find overlapping timesteps between calibration data and sensitivity file."
            )
        overlap.sort(key=lambda item: item[1], reverse=True)
        topk = ta_sq_cfg.get("topk", None)
        top_ratio = ta_sq_cfg.get("top_ratio", None)
        if topk is None:
            if top_ratio is None:
                raise ValueError("TA-SQ requires either `topk` or `top_ratio`.")
            topk = max(1, int(np.ceil(len(overlap) * float(top_ratio))))
        topk = min(int(topk), len(overlap))
        ranked_timesteps = [int(item[0]) for item in overlap[:topk]]
        ranked_scores = {int(item[0]): float(item[1]) for item in overlap[:topk]}
        source = "sensitivity_path"


def log_lwc_param_update_summary(qnn, logger, init_value: float = 4.0):
    total_tensors = 0
    updated_tensors = 0
    max_abs_dev = 0.0
    max_dev_tensor = None
    sample_updates = []

    for module_name, module_ in qnn.named_modules():
        weight_quantizer = getattr(module_, "weight_quantizer", None)
        if weight_quantizer is None:
            continue
        for param_name in ("upbound_factor", "lowbound_factor"):
            param = getattr(weight_quantizer, param_name, None)
            if param is None or not torch.is_tensor(param):
                continue
            total_tensors += 1
            dev = (param.detach().float() - float(init_value)).abs().max().item()
            if dev > 1e-7:
                updated_tensors += 1
                if len(sample_updates) < 10:
                    sample_updates.append(
                        f"{module_name}.{param_name}:max_dev={dev:.6g},mean={float(param.detach().float().mean().item()):.6g}"
                    )
            if dev > max_abs_dev:
                max_abs_dev = dev
                max_dev_tensor = f"{module_name}.{param_name}"

    logger.info(
        "LWC param update summary | total_tensors=%d | updated_tensors=%d | max_abs_dev_from_%.4f=%.6g | max_dev_tensor=%s",
        total_tensors,
        updated_tensors,
        float(init_value),
        max_abs_dev,
        max_dev_tensor,
    )
    if sample_updates:
        logger.info("LWC updated tensor examples | %s", " | ".join(sample_updates))


def build_calib_data_from_selected_timesteps(sample_data, selected_timesteps, num_samples, model_type='opensora'):
    selected_timesteps = [int(t) for t in selected_timesteps]
    if len(selected_timesteps) == 0:
        raise ValueError("selected_timesteps must not be empty")

    raw_timesteps = []
    for i in range(len(sample_data["ts"])):
        ts_item = sample_data["ts"][i]
        if len(ts_item.shape) == 0:
            ts_item = ts_item[None]
        raw_timesteps.append(int(ts_item[0].item()))
    timestep_to_raw_idx = {timestep: idx for idx, timestep in enumerate(raw_timesteps)}

    missing_timesteps = [t for t in selected_timesteps if t not in timestep_to_raw_idx]
    if missing_timesteps:
        raise ValueError(f"Selected TA-SQ timesteps are missing in calibration data: {missing_timesteps}")

    xs_lst = [sample_data["xs"][timestep_to_raw_idx[t]][:num_samples * 2] for t in selected_timesteps]
    ts_lst = [sample_data["ts"][timestep_to_raw_idx[t]][:num_samples * 2] for t in selected_timesteps]
    cond_emb_lst = [sample_data["cond_emb"][timestep_to_raw_idx[t]][:num_samples * 2] for t in selected_timesteps]
    mask_lst = [sample_data["mask"][timestep_to_raw_idx[t]][:num_samples * 2] for t in selected_timesteps]

    xs = torch.cat(xs_lst, dim=0)
    ts = torch.cat(ts_lst, dim=0)
    cond_embs = torch.cat(cond_emb_lst, dim=0)
    masks = torch.cat(mask_lst, dim=0)

    if model_type == 'opensora' or model_type == 'pixart':
        return xs, ts, cond_embs, masks
    raise NotImplementedError


def compute_tslwc_alpha_t(qnn, calib_xs, calib_ts, calib_cs, calib_masks, calib_batch_size, tslwc_cfg, logger):
    unique_timesteps = sorted({int(t.item()) for t in calib_ts.reshape(-1)})
    if len(unique_timesteps) == 0:
        raise ValueError("TSLWC did not find any timesteps in calibration data.")

    reconstruction_mode = str(tslwc_cfg.get("reconstruction_mode", "block")).lower()
    use_layerwise_alpha = reconstruction_mode == "layer"
    eps = float(tslwc_cfg.get("eps", 1e-8))
    lambda_smooth = float(tslwc_cfg.get("lambda_smooth", 0.1))
    tau = float(tslwc_cfg.get("tau", 1.0))
    rho = float(tslwc_cfg.get("rho", 0.05))
    max_batches_per_timestep = int(tslwc_cfg.get("alpha_max_batches_per_timestep", 1 if use_layerwise_alpha else 0))

    prev_weight_quant, prev_act_quant = qnn.get_quant_state()
    raw_scores = {}
    per_block_raw_scores = None
    per_layer_raw_scores = None

    block_modules = []
    if (not use_layerwise_alpha) and hasattr(qnn, "model") and hasattr(qnn.model, "blocks"):
        for i, block in enumerate(qnn.model.blocks):
            block_name = getattr(block, "module_name", f"model.blocks.{i}")
            block_modules.append((block_name, block))
    if len(block_modules) > 0:
        per_block_raw_scores = {block_name: {} for block_name, _ in block_modules}

    target_keywords = [str(keyword) for keyword in tslwc_cfg.get("target_layer_keywords", [])]
    if tslwc_cfg.get("max_blocks", None) is not None:
        max_blocks = int(tslwc_cfg.get("max_blocks"))
    elif hasattr(qnn, "model") and hasattr(qnn.model, "blocks"):
        max_blocks = int(len(qnn.model.blocks))
    else:
        max_blocks = 10**9
    fp_layer_list = getattr(qnn, "fp_layer_list", [])
    layer_modules = []
    for module_name, module in qnn.named_modules():
        if not isinstance(module, QuantLayer):
            continue
        quant_module_name = getattr(getattr(module, "weight_quantizer", None), "module_name", module_name)
        block_idx = _extract_opensora_block_idx_from_name(quant_module_name)
        if block_idx is not None and block_idx >= max_blocks:
            continue
        if getattr(module, "ignore_reconstruction", False):
            continue
        if quant_module_name.split(".")[0] in fp_layer_list:
            continue
        if "kv_linear" in quant_module_name:
            continue
        if len(target_keywords) > 0 and not any(keyword in quant_module_name for keyword in target_keywords):
            continue
        layer_modules.append((quant_module_name, module))
    if len(layer_modules) > 0:
        per_layer_raw_scores = {layer_name: {} for layer_name, _ in layer_modules}

    def _run_with_hooks(quant_weight_enabled, batch_x, batch_t, batch_c, batch_mask):
        block_outputs = {}
        layer_outputs = {}
        handles = []

        def _make_hook(store_dict, name):
            def _hook(_module, _inputs, output):
                if torch.is_tensor(output):
                    store_dict[name] = output.detach().to(device="cpu", dtype=torch.float32)
                elif isinstance(output, tuple) and len(output) > 0 and torch.is_tensor(output[0]):
                    store_dict[name] = output[0].detach().to(device="cpu", dtype=torch.float32)
            return _hook

        for block_name, block in block_modules:
            handles.append(block.register_forward_hook(_make_hook(block_outputs, block_name)))
        for layer_name, layer in layer_modules:
            handles.append(layer.register_forward_hook(_make_hook(layer_outputs, layer_name)))
        try:
            qnn.set_quant_state(quant_weight_enabled, False)
            _ = qnn(batch_x, batch_t, batch_c, mask=batch_mask)
        finally:
            for handle in handles:
                handle.remove()
        return block_outputs, layer_outputs

    def _run_single_layer_score(layer, batch_x, batch_t, batch_c, batch_mask):
        captured = {}

        def _hook(_module, _inputs, output):
            if torch.is_tensor(output):
                captured["out"] = output.detach().float()
            elif isinstance(output, tuple) and len(output) > 0 and torch.is_tensor(output[0]):
                captured["out"] = output[0].detach().float()

        handle = layer.register_forward_hook(_hook)
        try:
            qnn.set_quant_state(False, False)
            _ = qnn(batch_x, batch_t, batch_c, mask=batch_mask)
            fp_layer = captured.pop("out", None)

            qnn.set_quant_state(True, False)
            _ = qnn(batch_x, batch_t, batch_c, mask=batch_mask)
            q_layer = captured.pop("out", None)
        finally:
            handle.remove()

        if fp_layer is None or q_layer is None:
            if fp_layer is not None:
                del fp_layer
            if q_layer is not None:
                del q_layer
            return None

        diff = (fp_layer - q_layer).pow(2).mean()
        denom = fp_layer.pow(2).mean().clamp_min(eps)
        score = float((diff / denom).item())
        del fp_layer, q_layer, diff, denom
        return score

    def _finalize_alpha_scores(score_dict):
        ordered_scores = [float(score_dict.get(t, 0.0)) for t in unique_timesteps]
        smoothed_scores = []
        for idx, score in enumerate(ordered_scores):
            left = ordered_scores[max(idx - 1, 0)]
            right = ordered_scores[min(idx + 1, len(ordered_scores) - 1)]
            smoothed_scores.append(lambda_smooth * left + (1.0 - 2.0 * lambda_smooth) * score + lambda_smooth * right)
        smoothed_scores_tensor = torch.tensor(smoothed_scores, dtype=torch.float32)
        alpha_vec = torch.softmax(smoothed_scores_tensor / max(tau, 1e-6), dim=0)
        alpha_vec = (1.0 - rho) * alpha_vec + rho * torch.full_like(alpha_vec, 1.0 / alpha_vec.numel())
        return {
            "raw_scores": {int(t): float(score_dict.get(t, 0.0)) for t in unique_timesteps},
            "smoothed_scores": {int(t): float(smoothed_scores_tensor[i].item()) for i, t in enumerate(unique_timesteps)},
            "alpha_t": {int(t): float(alpha_vec[i].item()) for i, t in enumerate(unique_timesteps)},
        }

    qnn.eval()
    qnn.set_quant_state(False, False)
    if max_batches_per_timestep > 0:
        logger.info(
            "TSLWC alpha estimation uses at most %d batch(es) per timestep",
            max_batches_per_timestep,
        )
    with torch.no_grad():
        for timestep in tqdm(unique_timesteps, desc="TSLWC timesteps", leave=True):
            idx = torch.nonzero(calib_ts.reshape(-1) == timestep, as_tuple=False).reshape(-1)
            if idx.numel() == 0:
                continue
            step_errors = []
            batch_starts = list(range(0, idx.numel(), calib_batch_size))
            if max_batches_per_timestep > 0:
                batch_starts = batch_starts[:max_batches_per_timestep]
            for start in tqdm(
                batch_starts,
                desc=f"t={int(timestep)}",
                leave=False,
            ):
                batch_idx = idx[start:start + calib_batch_size]
                batch_x = calib_xs[batch_idx].cuda()
                batch_t = calib_ts[batch_idx].cuda()
                batch_c = calib_cs[batch_idx].cuda()
                batch_mask = calib_masks[batch_idx][::2].cuda()

                if per_block_raw_scores is None and per_layer_raw_scores is None:
                    qnn.set_quant_state(False, False)
                    fp_out = qnn(batch_x, batch_t, batch_c, mask=batch_mask)
                    qnn.set_quant_state(True, False)
                    q_out = qnn(batch_x, batch_t, batch_c, mask=batch_mask)
                elif use_layerwise_alpha and per_layer_raw_scores is not None:
                    layer_step_scores = []
                    for layer_name, layer in layer_modules:
                        score = _run_single_layer_score(layer, batch_x, batch_t, batch_c, batch_mask)
                        if score is None:
                            continue
                        per_layer_raw_scores[layer_name].setdefault(int(timestep), []).append(score)
                        layer_step_scores.append(score)
                    if len(layer_step_scores) > 0:
                        step_errors.append(float(np.mean(layer_step_scores)))
                else:
                    fp_block_outs, fp_layer_outs = _run_with_hooks(False, batch_x, batch_t, batch_c, batch_mask)
                    q_block_outs, q_layer_outs = _run_with_hooks(True, batch_x, batch_t, batch_c, batch_mask)

                if per_block_raw_scores is None and per_layer_raw_scores is None:
                    diff = (fp_out.float() - q_out.float()).pow(2).mean()
                    denom = fp_out.float().pow(2).mean().clamp_min(eps)
                    step_errors.append(float((diff / denom).item()))
                elif not (use_layerwise_alpha and per_layer_raw_scores is not None):
                    if per_block_raw_scores is not None:
                        for block_name, _ in block_modules:
                            if block_name not in fp_block_outs or block_name not in q_block_outs:
                                continue
                            fp_block = fp_block_outs[block_name]
                            q_block = q_block_outs[block_name]
                            diff = (fp_block - q_block).pow(2).mean()
                            denom = fp_block.pow(2).mean().clamp_min(eps)
                            per_block_raw_scores[block_name].setdefault(int(timestep), []).append(float((diff / denom).item()))
                    if per_layer_raw_scores is not None:
                        layer_step_scores = []
                        for layer_name, _ in layer_modules:
                            if layer_name not in fp_layer_outs or layer_name not in q_layer_outs:
                                continue
                            fp_layer = fp_layer_outs[layer_name]
                            q_layer = q_layer_outs[layer_name]
                            diff = (fp_layer - q_layer).pow(2).mean()
                            denom = fp_layer.pow(2).mean().clamp_min(eps)
                            score = float((diff / denom).item())
                            per_layer_raw_scores[layer_name].setdefault(int(timestep), []).append(score)
                            layer_step_scores.append(score)
                        if len(layer_step_scores) > 0:
                            step_errors.append(float(np.mean(layer_step_scores)))
                    elif per_block_raw_scores is not None:
                        block_step_scores = []
                        for block_name, _ in block_modules:
                            if block_name not in fp_block_outs or block_name not in q_block_outs:
                                continue
                            fp_block = fp_block_outs[block_name]
                            q_block = q_block_outs[block_name]
                            diff = (fp_block - q_block).pow(2).mean()
                            denom = fp_block.pow(2).mean().clamp_min(eps)
                            block_step_scores.append(float((diff / denom).item()))
                        if len(block_step_scores) > 0:
                            step_errors.append(float(np.mean(block_step_scores)))
                    del fp_block_outs, fp_layer_outs, q_block_outs, q_layer_outs
                del batch_x, batch_t, batch_c, batch_mask
                torch.cuda.empty_cache()
            raw_scores[int(timestep)] = float(np.mean(step_errors)) if step_errors else 0.0

    global_payload = _finalize_alpha_scores(raw_scores)
    per_block_payload = {}
    if per_block_raw_scores is not None:
        for block_name, block_scores in per_block_raw_scores.items():
            reduced_scores = {int(t): float(np.mean(scores)) for t, scores in block_scores.items() if len(scores) > 0}
            per_block_payload[block_name] = _finalize_alpha_scores(reduced_scores)
    per_layer_payload = {}
    if per_layer_raw_scores is not None:
        for layer_name, layer_scores in per_layer_raw_scores.items():
            reduced_scores = {int(t): float(np.mean(scores)) for t, scores in layer_scores.items() if len(scores) > 0}
            per_layer_payload[layer_name] = _finalize_alpha_scores(reduced_scores)

    qnn.set_quant_state(prev_weight_quant, prev_act_quant)

    logger.info("TSLWC timestep weights computed for %d timesteps", len(global_payload["alpha_t"]))
    payload = {
        "backend": "reconstruction",
        "timesteps": unique_timesteps,
        "raw_scores": global_payload["raw_scores"],
        "smoothed_scores": global_payload["smoothed_scores"],
        "alpha_t": global_payload["alpha_t"],
    }
    if len(per_block_payload) > 0:
        payload["per_block"] = per_block_payload
    if len(per_layer_payload) > 0:
        payload["per_layer"] = per_layer_payload
    return payload


def compute_tslwc_alpha_t_fisher(
    qnn,
    scheduler,
    calib_data_ckpt,
    selected_timesteps,
    tslwc_cfg,
    logger,
):
    print("[TSLWC_FISHER_TRACE] enter compute_tslwc_alpha_t_fisher", flush=True)
    logger.info("[TSLWC_FISHER_TRACE] enter compute_tslwc_alpha_t_fisher")
    tau = float(tslwc_cfg.get("tau", 1.0))
    fisher_loss_scale = float(tslwc_cfg.get("fisher_loss_scale", 65536.0))
    target_keywords = [str(keyword) for keyword in tslwc_cfg.get("target_layer_keywords", [])]
    fisher_batch_size = int(tslwc_cfg.get("fisher_batch_size", 1))
    if tslwc_cfg.get("max_blocks", None) is not None:
        max_blocks = int(tslwc_cfg.get("max_blocks"))
    elif hasattr(qnn, "model") and hasattr(qnn.model, "blocks"):
        max_blocks = int(len(qnn.model.blocks))
    else:
        max_blocks = 10**9

    layer_patterns = [f"blocks.{block_idx}.*" for block_idx in range(max_blocks)]
    if len(layer_patterns) == 0 and hasattr(qnn, "model") and hasattr(qnn.model, "blocks"):
        layer_patterns = [f"blocks.{block_idx}.*" for block_idx in range(len(qnn.model.blocks))]

    print(
        f"[TSLWC_FISHER_TRACE] prepared layer_patterns count={len(layer_patterns)} batch_size={fisher_batch_size} max_blocks={max_blocks}",
        flush=True,
    )
    logger.info(
        "[TSLWC_FISHER_TRACE] prepared layer_patterns count=%d batch_size=%d max_blocks=%d",
        len(layer_patterns),
        fisher_batch_size,
        max_blocks,
    )
    logger.info(
        "Begin collecting TSLWC Fisher timestep weights (batch_size=%d, max_blocks=%d, keywords=%s, loss_scale=%.1f)",
        fisher_batch_size,
        max_blocks,
        target_keywords,
        fisher_loss_scale,
    )
    prev_grad_ckpt = getattr(qnn, "grad_checkpoint", None)
    if prev_grad_ckpt is not None:
        logger.info(
            "Keep grad checkpointing=%s for TSLWC Fisher alpha collection to control backward memory",
            prev_grad_ckpt,
        )
    print("[TSLWC_FISHER_TRACE] before collect_fg_bgr_fisher", flush=True)
    logger.info("[TSLWC_FISHER_TRACE] before collect_fg_bgr_fisher")
    fisher_scores_by_layer, effective_timesteps = collect_fg_bgr_fisher(
        qnn=qnn,
        scheduler=scheduler,
        calib_data_ckpt=calib_data_ckpt,
        selected_timesteps=selected_timesteps,
        fisher_batch_size=fisher_batch_size,
        layer_patterns=layer_patterns,
        max_in_features=tslwc_cfg.get("max_in_features", None),
        tau=tau,
        target_keywords=target_keywords,
        loss_scale=fisher_loss_scale,
    )
    print("[TSLWC_FISHER_TRACE] after collect_fg_bgr_fisher", flush=True)
    logger.info("[TSLWC_FISHER_TRACE] after collect_fg_bgr_fisher")
    if prev_grad_ckpt is not None:
        logger.info("TSLWC Fisher alpha collection finished with grad checkpointing=%s", prev_grad_ckpt)
    logger.info(
        "Collected raw TSLWC Fisher scores for %d layers over %d timesteps",
        len(fisher_scores_by_layer),
        len(effective_timesteps),
    )

    fisher_debias_mode = str(tslwc_cfg.get("fisher_debias_mode", "global_mean_div")).lower()

    def _fisher_scores_to_alpha(score_dict, timestep_reference_scores=None):
        raw_ordered_scores = torch.tensor(
            [float(score_dict.get(t, 0.0)) for t in effective_timesteps],
            dtype=torch.float32,
        )
        if timestep_reference_scores is not None:
            ref_scores = torch.tensor(
                [float(timestep_reference_scores.get(int(t), 0.0)) for t in effective_timesteps],
                dtype=torch.float32,
            ).clamp_min(1e-30)
            ordered_scores = raw_ordered_scores / ref_scores
        else:
            ordered_scores = raw_ordered_scores
        # Fisher scores can span many orders of magnitude across timesteps.
        # Compress in log-space before layer-wise standardization so the
        # resulting alpha does not collapse to a single end timestep.
        log_scores = torch.log10(ordered_scores.clamp_min(1e-30))
        mean_score = log_scores.mean()
        std_score = log_scores.std(unbiased=False)
        if torch.isfinite(std_score) and float(std_score.item()) > 0.0:
            normalized_scores = (log_scores - mean_score) / std_score.clamp_min(1e-12)
        else:
            normalized_scores = log_scores - mean_score
        alpha_vec = torch.softmax(normalized_scores / max(tau, 1e-6), dim=0)
        return {
            "fisher_scores": {int(t): float(raw_ordered_scores[i].item()) for i, t in enumerate(effective_timesteps)},
            "raw_scores": {int(t): float(raw_ordered_scores[i].item()) for i, t in enumerate(effective_timesteps)},
            "debiased_scores": {int(t): float(ordered_scores[i].item()) for i, t in enumerate(effective_timesteps)},
            "normalized_scores": {int(t): float(normalized_scores[i].item()) for i, t in enumerate(effective_timesteps)},
            "smoothed_scores": {int(t): float(ordered_scores[i].item()) for i, t in enumerate(effective_timesteps)},
            "alpha_t": {int(t): float(alpha_vec[i].item()) for i, t in enumerate(effective_timesteps)},
        }

    per_layer_payload = {}
    global_scores_accum = {int(t): [] for t in effective_timesteps}
    for layer_name, fisher_scores in fisher_scores_by_layer.items():
        raw_scores = {int(t): float(fisher_scores[idx].item()) for idx, t in enumerate(effective_timesteps)}
        for t, value in raw_scores.items():
            global_scores_accum[int(t)].append(float(value))

    global_raw_scores = {
        int(t): (float(np.mean(scores)) if len(scores) > 0 else 0.0)
        for t, scores in global_scores_accum.items()
    }
    global_payload = _fisher_scores_to_alpha(global_raw_scores)

    timestep_reference_scores = None
    if fisher_debias_mode == "global_mean_div":
        timestep_reference_scores = global_raw_scores
        for layer_name, fisher_scores in fisher_scores_by_layer.items():
            raw_scores = {int(t): float(fisher_scores[idx].item()) for idx, t in enumerate(effective_timesteps)}
            per_layer_payload[layer_name] = _fisher_scores_to_alpha(raw_scores, timestep_reference_scores)
    else:
        for layer_name, fisher_scores in fisher_scores_by_layer.items():
            raw_scores = {int(t): float(fisher_scores[idx].item()) for idx, t in enumerate(effective_timesteps)}
            per_layer_payload[layer_name] = _fisher_scores_to_alpha(raw_scores)
    payload = {
        "backend": "fisher",
        "fisher_definition": "E[(dL/dW_l)^2] over calibration samples at each timestep",
        "fisher_debias_mode": fisher_debias_mode,
        "timestep_reference_scores": (
            {int(t): float(v) for t, v in global_raw_scores.items()}
            if timestep_reference_scores is not None
            else None
        ),
        "alpha_definition": (
            "softmax(zscore_t(I_{t,l} / mean_l(I_{t,l}))/tau) over timesteps for each layer"
            if timestep_reference_scores is not None
            else "softmax(zscore_t(I_{t,l})/tau) over timesteps for each layer"
        ),
        "timesteps": [int(t) for t in effective_timesteps],
        "fisher_scores": global_payload["fisher_scores"],
        "raw_scores": global_payload["raw_scores"],
        "debiased_scores": global_payload.get("debiased_scores", global_payload["raw_scores"]),
        "normalized_scores": global_payload["normalized_scores"],
        "smoothed_scores": global_payload["smoothed_scores"],
        "alpha_t": global_payload["alpha_t"],
        "per_layer": per_layer_payload,
    }
    return payload


def _parse_base_ptq_cfg_without_worker_args():
    filtered_argv = [sys.argv[0]] + _strip_tslwc_fisher_worker_args(sys.argv[1:])
    original_argv = sys.argv[:]
    try:
        sys.argv = filtered_argv
        cfg = parse_configs(training=False, mode="ptq")
    finally:
        sys.argv = original_argv
    return cfg


def _build_fisher_worker_runtime(logger):
    cfg = _parse_base_ptq_cfg_without_worker_args()
    config = OmegaConf.load(f"{cfg.ptq_config}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpus = [int(d) for d in cfg.gpu.split(",")]
    torch.cuda.set_device(gpus[0])
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        caption_channels=4096,
        model_max_length=cfg.text_encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=False,
    )
    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    wq_params = config.quant.weight.quantizer
    aq_params = config.quant.activation.quantizer
    if config.get('mixed_precision', False):
        wq_params['mixed_precision'] = config.mixed_precision
    if config.get('timestep_wise', False):
        aq_params['timestep_wise'] = config.timestep_wise

    qnn = QuantModel(
        model=model,
        weight_quant_params=wq_params,
        act_quant_params=aq_params,
    )
    qnn.cuda()
    qnn.eval()
    qnn.cfg_split = config.get('cfg_split', False)
    if not config.quant.grad_checkpoint:
        qnn.set_grad_ckpt(False)

    if hasattr(cfg, "calib_data") and cfg.calib_data is not None:
        config.calib_data.path = cfg.calib_data
    calib_data_raw = torch.load(config.calib_data.path, map_location='cpu')
    return cfg, config, scheduler, qnn, calib_data_raw


def _run_tslwc_fisher_worker():
    worker_args = _parse_tslwc_fisher_worker_args(sys.argv[1:])
    if not worker_args.tslwc_fisher_worker:
        return False

    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        handlers=[logging.StreamHandler()],
    )
    worker_logger = logging.getLogger(__name__)
    selected_timesteps = [int(t) for t in json.loads(worker_args.tslwc_fisher_selected_timesteps)]

    _, _, scheduler, qnn, calib_data_raw = _build_fisher_worker_runtime(worker_logger)
    alpha_by_layer, effective_timesteps = _collect_fg_bgr_fisher_inprocess(
        qnn=qnn,
        scheduler=scheduler,
        calib_data_ckpt=calib_data_raw,
        selected_timesteps=selected_timesteps,
        fisher_batch_size=int(worker_args.tslwc_fisher_batch_size),
        layer_patterns=[worker_args.tslwc_fisher_layer],
        max_in_features=worker_args.tslwc_fisher_max_in_features,
        tau=float(worker_args.tslwc_fisher_tau),
    )
    alpha = alpha_by_layer.get(worker_args.tslwc_fisher_layer, None)
    if alpha is None:
        raise KeyError(f"Fisher worker did not find target layer {worker_args.tslwc_fisher_layer}")
    payload = {
        "layer_name": worker_args.tslwc_fisher_layer,
        "timesteps": [int(t) for t in effective_timesteps],
        "alpha": [float(v) for v in alpha.detach().cpu().tolist()],
    }
    with open(worker_args.tslwc_fisher_result, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return True


def load_tslwc_alpha_t(alpha_path):
    with open(alpha_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    alpha_src = payload.get("alpha_t", payload)
    alpha_t = {int(k): float(v) for k, v in alpha_src.items()}
    payload["alpha_t"] = alpha_t
    fisher_src = payload.get("fisher_scores", payload.get("raw_scores", {}))
    if isinstance(fisher_src, dict):
        payload["fisher_scores"] = {int(k): float(v) for k, v in fisher_src.items()}
    normalized_src = payload.get("normalized_scores", payload.get("smoothed_scores", {}))
    if isinstance(normalized_src, dict):
        payload["normalized_scores"] = {int(k): float(v) for k, v in normalized_src.items()}
    per_block_src = payload.get("per_block", None)
    if isinstance(per_block_src, dict):
        normalized_per_block = {}
        for block_name, block_payload in per_block_src.items():
            if not isinstance(block_payload, dict):
                continue
            block_alpha_src = block_payload.get("alpha_t", {})
            block_fisher_src = block_payload.get("fisher_scores", block_payload.get("raw_scores", {}))
            block_raw_src = block_payload.get("raw_scores", {})
            block_normalized_src = block_payload.get("normalized_scores", block_payload.get("smoothed_scores", {}))
            block_smoothed_src = block_payload.get("smoothed_scores", {})
            normalized_per_block[block_name] = {
                "fisher_scores": {int(k): float(v) for k, v in block_fisher_src.items()},
                "raw_scores": {int(k): float(v) for k, v in block_raw_src.items()},
                "normalized_scores": {int(k): float(v) for k, v in block_normalized_src.items()},
                "smoothed_scores": {int(k): float(v) for k, v in block_smoothed_src.items()},
                "alpha_t": {int(k): float(v) for k, v in block_alpha_src.items()},
            }
        payload["per_block"] = normalized_per_block
    per_layer_src = payload.get("per_layer", None)
    if isinstance(per_layer_src, dict):
        normalized_per_layer = {}
        for layer_name, layer_payload in per_layer_src.items():
            if not isinstance(layer_payload, dict):
                continue
            layer_alpha_src = layer_payload.get("alpha_t", {})
            layer_fisher_src = layer_payload.get("fisher_scores", layer_payload.get("raw_scores", {}))
            layer_raw_src = layer_payload.get("raw_scores", {})
            layer_normalized_src = layer_payload.get("normalized_scores", layer_payload.get("smoothed_scores", {}))
            layer_smoothed_src = layer_payload.get("smoothed_scores", {})
            normalized_per_layer[layer_name] = {
                "fisher_scores": {int(k): float(v) for k, v in layer_fisher_src.items()},
                "raw_scores": {int(k): float(v) for k, v in layer_raw_src.items()},
                "normalized_scores": {int(k): float(v) for k, v in layer_normalized_src.items()},
                "smoothed_scores": {int(k): float(v) for k, v in layer_smoothed_src.items()},
                "alpha_t": {int(k): float(v) for k, v in layer_alpha_src.items()},
            }
        payload["per_layer"] = normalized_per_layer
    return payload


def save_meg_bs_stats(qnn, outdir, logger):
    if not hasattr(qnn, "get_meg_bs_stats"):
        return
    stats = qnn.get_meg_bs_stats()
    summary = stats.get("summary", {}) if isinstance(stats, dict) else {}
    if not summary or int(summary.get("num_meg_bs_modules", 0)) == 0:
        return

    save_dir = os.path.join(outdir, "generated_videos_opensora")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "meg_bs_stats.json")
    payload = {
        "stats_type": "ptq_calibration",
        "note": "This file is generated by t2v/scripts/ptq.py and reflects MEG-BS routing statistics during PTQ/calibration passes, not final video sampling.",
        "summary": summary,
        "per_module": stats.get("per_module", {}),
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Saved MEG-BS stats to %s", save_path)


class DSTSVDCovarianceCollector:
    def __init__(self, layer_patterns=None, max_in_features=None, routing_mode='dst', gamma=0.0):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.routing_mode = routing_mode
        self.gamma = float(gamma)
        self.stats = {}
        self.handles = []

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    def _mode(self, layer_name):
        if self.routing_mode == 'static':
            return 'static'
        if 'attn_temp' in layer_name:
            return 'dynamic'
        return 'static'

    def _extract_features(self, x, mode, module=None):
        if x is None or x.dim() < 2:
            return None
        x = x.detach().float()
        if mode == 'hybrid':
            static_features = x.reshape(-1, x.shape[-1])
            dynamic_features = self._extract_dynamic_features(x, module)
            return static_features, dynamic_features
        if mode == 'dynamic':
            x = self._extract_dynamic_features(x, module)
            if x is None:
                return None
            return x
        return x.reshape(-1, x.shape[-1])

    def _extract_dynamic_features(self, x, module=None):
        if x.dim() != 3:
            return None
        quantizer = getattr(module, 'weight_quantizer', None) if module is not None else None
        module_name = getattr(quantizer, 'module_name', '') if quantizer is not None else ''
        if x.shape[1] >= 2 and ('attn_temp' in module_name or module.__class__.__name__ == 'QuantTemporalAttnLinear'):
            dyn = x[:, 1:, :] - x[:, :-1, :]
            return dyn.reshape(-1, x.shape[-1])
        act_quant_params = getattr(module, 'act_quant_params', {}) if module is not None else {}
        n_temporal_token = act_quant_params.get('n_temporal_token')
        if n_temporal_token is not None and x.shape[0] % int(n_temporal_token) == 0:
            batch = x.shape[0] // int(n_temporal_token)
            reshaped = x.reshape(batch, int(n_temporal_token), x.shape[1], x.shape[2])
            if reshaped.shape[1] >= 2:
                dyn = reshaped[:, 1:, :, :] - reshaped[:, :-1, :, :]
                return dyn.reshape(-1, x.shape[-1])
        return None

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        mode = self._mode(layer_name)

        def hook(module, inputs, output):
            if not inputs:
                return
            features = self._extract_features(inputs[0], mode, module=module)
            if mode == 'hybrid':
                if features is None:
                    return
                static_features, dynamic_features = features
                if static_features is None or static_features.numel() == 0:
                    return
                gram = static_features.transpose(0, 1) @ static_features
                count = int(static_features.shape[0])
                if dynamic_features is not None and dynamic_features.numel() > 0:
                    gram = gram / max(count, 1) + self.gamma * (
                        (dynamic_features.transpose(0, 1) @ dynamic_features) / max(int(dynamic_features.shape[0]), 1)
                    )
                    count = 1
                else:
                    gram = gram / max(count, 1)
                    count = 1
            else:
                if features is None or features.numel() == 0:
                    return
                gram = features.transpose(0, 1) @ features
                count = int(features.shape[0])
            if layer_name not in self.stats:
                self.stats[layer_name] = {
                    "gram": gram.cpu(),
                    "count": count,
                }
            else:
                self.stats[layer_name]["gram"] += gram.cpu()
                self.stats[layer_name]["count"] += count

        return hook

    def finalize(self):
        output = {}
        for layer_name, item in self.stats.items():
            count = max(int(item["count"]), 1)
            output[layer_name] = (item["gram"] / count).float()
        return output

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class FGBGRCollector:
    def __init__(self, layer_patterns=None, max_in_features=None):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.stats = {}
        self.handles = []

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    def _extract_features(self, x):
        if x is None or x.dim() < 2:
            return None
        x = x.detach().float()
        return x.reshape(-1, x.shape[-1])

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            if not inputs:
                return
            features = self._extract_features(inputs[0])
            if features is None or features.numel() == 0:
                return
            timestep = int(getattr(module, "cur_timestep_id", 0))
            gram = features.transpose(0, 1) @ features
            count = int(features.shape[0])
            if layer_name not in self.stats:
                self.stats[layer_name] = {}
            if timestep not in self.stats[layer_name]:
                self.stats[layer_name][timestep] = {
                    "gram": gram.cpu(),
                    "count": count,
                }
            else:
                self.stats[layer_name][timestep]["gram"] += gram.cpu()
                self.stats[layer_name][timestep]["count"] += count

        return hook

    def finalize(self, alpha_by_layer=None, selected_timesteps=None):
        output = {}
        for layer_name, stats_by_timestep in self.stats.items():
            timesteps = sorted(stats_by_timestep.keys())
            if selected_timesteps is not None:
                selected_set = {int(t) for t in selected_timesteps}
                timesteps = [int(t) for t in timesteps if int(t) in selected_set]
            if len(timesteps) == 0:
                continue
            if alpha_by_layer is not None and layer_name in alpha_by_layer:
                alpha_src = alpha_by_layer[layer_name].reshape(-1).float()
                if alpha_src.numel() != len(timesteps):
                    raise ValueError(
                        f"FG-BGR alpha size mismatch for {layer_name}: expected {len(timesteps)}, got {alpha_src.numel()}"
                    )
                alpha = alpha_src / alpha_src.sum().clamp_min(1e-8)
            else:
                alpha = torch.full((len(timesteps),), 1.0 / len(timesteps), dtype=torch.float32)
            hessian = None
            for idx, timestep in enumerate(timesteps):
                item = stats_by_timestep[timestep]
                count = max(int(item["count"]), 1)
                gram = (item["gram"] / count).float()
                weighted_gram = gram * float(alpha[idx].item())
                hessian = weighted_gram if hessian is None else (hessian + weighted_gram)
            output[layer_name] = {
                "hessian": hessian.float(),
                "timesteps": torch.tensor(timesteps, dtype=torch.long),
                "alpha": alpha.float(),
            }
        return output

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _build_fg_bgr_target_layers(model, layer_patterns=None, max_in_features=None):
    from qdiff.models.quant_layer import QuantLayer
    from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

    target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
    output = []
    for layer_name, module in model.named_modules():
        if not isinstance(module, target_types):
            continue
        in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
        if in_features is None:
            continue
        if max_in_features is not None and int(in_features) > int(max_in_features):
            continue
        if layer_patterns and not any(fnmatch.fnmatch(layer_name, pattern) for pattern in layer_patterns):
            continue
        output.append((layer_name, module))
    return output


def _match_tslwc_target_layer_name(layer_name, target_keywords):
    if not target_keywords:
        return True
    layer_name = str(layer_name)
    suffix = layer_name.split("model.", 1)[-1] if layer_name.startswith("model.") else layer_name
    layer_parts = suffix.split(".")
    for keyword in target_keywords:
        keyword_parts = str(keyword).split(".")
        if len(keyword_parts) > len(layer_parts):
            continue
        if layer_parts[-len(keyword_parts):] == keyword_parts:
            return True
    return False


class FATQuantActivationCollector:
    def __init__(self, layer_patterns=None, max_in_features=None):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.stats = {}
        self.handles = []

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    def _to_bt_lc(self, x, module=None):
        if x is None or x.dim() != 3:
            return None
        x = x.detach().float()
        quantizer = getattr(module, 'weight_quantizer', None) if module is not None else None
        module_name = getattr(quantizer, 'module_name', '') if quantizer is not None else ''
        if 'attn_temp' in module_name or module.__class__.__name__ == 'QuantTemporalAttnLinear':
            return x.unsqueeze(2)  # [B_like, T, 1, C]

        act_quant_params = getattr(module, 'act_quant_params', {}) if module is not None else {}
        n_temporal_token = act_quant_params.get('n_temporal_token')
        if n_temporal_token is None:
            return None
        n_temporal_token = int(n_temporal_token)
        if n_temporal_token <= 1 or x.shape[0] % n_temporal_token != 0:
            return None
        batch = x.shape[0] // n_temporal_token
        return x.reshape(batch, n_temporal_token, x.shape[1], x.shape[2])

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            if not inputs:
                return
            bt_lc = self._to_bt_lc(inputs[0], module=module)
            if bt_lc is None:
                return
            base_max = bt_lc.abs().amax(dim=(0, 1, 2))
            x_fft = torch.fft.rfft(bt_lc, dim=1, norm="forward")
            x_mag = torch.abs(x_fft)
            static_amp = x_mag[:, 0, :, :]
            if x_mag.shape[1] > 1:
                motion_amp = x_mag[:, 1:, :, :].amax(dim=1)
            else:
                motion_amp = torch.zeros_like(static_amp)
            max_static = static_amp.amax(dim=(0, 1))
            max_motion = motion_amp.amax(dim=(0, 1))
            motion_ratio = max_motion / (max_static + 1e-5)

            if layer_name not in self.stats:
                self.stats[layer_name] = {
                    "base_max": base_max.cpu(),
                    "motion_ratio": motion_ratio.cpu(),
                }
            else:
                self.stats[layer_name]["base_max"] = torch.maximum(
                    self.stats[layer_name]["base_max"], base_max.cpu()
                )
                self.stats[layer_name]["motion_ratio"] = torch.maximum(
                    self.stats[layer_name]["motion_ratio"], motion_ratio.cpu()
                )

        return hook

    def finalize(self):
        return {
            layer_name: {
                "base_max": item["base_max"].float(),
                "motion_ratio": item["motion_ratio"].float(),
            }
            for layer_name, item in self.stats.items()
        }

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class FATDynamicBitV2Collector:
    def __init__(
        self,
        layer_patterns=None,
        max_in_features=None,
        joint_alpha=0.5,
        ablation_mode='legacy_joint',
        beta=(0.5, 0.35, 0.15),
        score_source='input',
    ):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.joint_alpha = float(joint_alpha)
        self.ablation_mode = str(ablation_mode)
        self.beta = tuple(float(v) for v in beta)
        self.score_source = str(score_source).lower()
        self.stats = {}
        self.handles = []

    @staticmethod
    def _zero_like_score(reference: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(reference, dtype=torch.float32)

    @staticmethod
    def _normalize_score(score: torch.Tensor) -> torch.Tensor:
        score = score.float()
        score_min = score.amin()
        score_max = score.amax()
        if float((score_max - score_min).abs().item()) < 1e-8:
            return torch.zeros_like(score)
        return (score - score_min) / (score_max - score_min + 1e-5)

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    def _to_bt_lc(self, x, module=None):
        if x is None or x.dim() != 3:
            return None
        x = x.detach().float()
        quantizer = getattr(module, 'weight_quantizer', None) if module is not None else None
        module_name = getattr(quantizer, 'module_name', '') if quantizer is not None else ''
        if 'attn_temp' in module_name or module.__class__.__name__ == 'QuantTemporalAttnLinear':
            return x.unsqueeze(2)

        act_quant_params = getattr(module, 'act_quant_params', {}) if module is not None else {}
        n_temporal_token = act_quant_params.get('n_temporal_token')
        n_spatial_token = act_quant_params.get('n_spatial_token')
        n_prompt = act_quant_params.get('n_prompt')
        if n_temporal_token is None:
            return x.unsqueeze(1)
        n_temporal_token = int(n_temporal_token)
        n_spatial_token = int(n_spatial_token) if n_spatial_token is not None else None
        n_prompt = int(n_prompt) if n_prompt is not None else None

        if (
            n_temporal_token > 1
            and n_spatial_token is not None
            and n_spatial_token > 0
            and x.shape[1] == n_temporal_token * n_spatial_token
        ):
            return x.reshape(x.shape[0], n_temporal_token, n_spatial_token, x.shape[2])

        if (
            n_temporal_token > 1
            and n_spatial_token is not None
            and x.shape[1] == n_spatial_token
            and x.shape[0] % n_temporal_token == 0
        ):
            batch = x.shape[0] // n_temporal_token
            return x.reshape(batch, n_temporal_token, x.shape[1], x.shape[2])

        if n_prompt is not None and x.shape[1] == n_prompt:
            return x.unsqueeze(1)

        return x.unsqueeze(1)

    def _resolve_weight_assignment_axis(self, module) -> int:
        quantizer = getattr(module, 'weight_quantizer', None) if module is not None else None
        if quantizer is not None and hasattr(quantizer, '_get_fat_assignment_axis'):
            try:
                return int(quantizer._get_fat_assignment_axis())
            except Exception:
                pass
        channel_dim = int(getattr(quantizer, 'channel_dim', 0)) if quantizer is not None else 0
        return 0 if channel_dim == 0 else 1

    def _get_cur_timerange_id(self, module) -> int:
        if not hasattr(module, "timerange"):
            return 0
        return int(find_interval(module.timerange, module.cur_timestep_id))

    def _compute_sq_weight_scale(self, module, weight: torch.Tensor):
        if not getattr(module, "smooth_quant", False):
            return None
        if getattr(module, "smooth_quant_running_stat", False):
            return None
        if getattr(module, "f_sqr", False):
            return None
        act_scale = getattr(module.act_quantizer, "act_scale", None)
        if act_scale is None:
            return None
        cur_timerange_id = self._get_cur_timerange_id(module)
        if cur_timerange_id >= len(act_scale) or act_scale[cur_timerange_id] is None:
            return None
        alpha = (
            module.smooth_quant_alpha[cur_timerange_id]
            if isinstance(module.smooth_quant_alpha, (list, ListConfig))
            else module.smooth_quant_alpha
        )
        weight_absmax = weight.abs().amax(dim=0).clamp_min(1e-6)
        act_stat = act_scale[cur_timerange_id].to(weight.device, dtype=weight.dtype).clamp_min(1e-6)
        return act_stat.pow(alpha) / weight_absmax.pow(1 - alpha)

    def _get_transformed_weight_for_scoring(self, module):
        weight = getattr(module, "weight", None)
        if weight is None or weight.dim() != 2:
            if hasattr(module, "org_weight"):
                weight = getattr(module, "org_weight", None)
        if weight is None or weight.dim() != 2:
            if hasattr(module, "org_module"):
                weight = getattr(module.org_module, "weight", None)
        if weight is None or weight.dim() != 2:
            return None

        transformed = weight.detach()
        weight_scale = self._compute_sq_weight_scale(module, transformed)
        if weight_scale is not None:
            weight_scale = module._weight_scale_1d(weight_scale).to(device=transformed.device, dtype=transformed.dtype)
            transformed = transformed * weight_scale
        transformed = module._transform_weight_fat_guided(transformed)
        transformed = module._transform_weight_tla_whiprot(transformed)
        transformed = module._rotate_weight_sqqua(transformed)
        return torch.nan_to_num(
            transformed.float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    def _compute_weight_channel_scores(self, module, axis: int):
        weight_fp = self._get_transformed_weight_for_scoring(module)
        if weight_fp is None:
            return None
        reduce_dim = 1 if int(axis) == 0 else 0
        outlier_raw = weight_fp.amax(dim=reduce_dim) - weight_fp.amin(dim=reduce_dim)
        outlier_score = self._normalize_score(outlier_raw)
        zero_score = self._zero_like_score(outlier_score)
        return outlier_score, zero_score, zero_score

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            weight_quantizer = getattr(module, 'weight_quantizer', None)
            channel_dim = int(getattr(weight_quantizer, 'channel_dim', 0)) if weight_quantizer is not None else 0
            output_tensor = output[0] if isinstance(output, (tuple, list)) and len(output) > 0 else output
            input_tensor = inputs[0] if inputs else None
            if self.score_source in ('input', 'in', 'in_channel', 'in_channels'):
                source_tensor = input_tensor
                bt_lc = self._to_bt_lc(source_tensor, module=module)
                if bt_lc is None and inputs:
                    bt_lc = self._to_bt_lc(inputs[0], module=module)
                if bt_lc is None:
                    return
                x_max = bt_lc.amax(dim=(0, 1, 2))
                x_min = bt_lc.amin(dim=(0, 1, 2))
                outlier_raw = x_max - x_min
                outlier_score = self._normalize_score(outlier_raw)

                spatial_var = bt_lc.var(dim=2, unbiased=False)
                spatial_max = spatial_var.amax(dim=(0, 1))
                spatial_score = self._normalize_score(spatial_max)

                x_fft = torch.fft.rfft(bt_lc, dim=1, norm="forward")
                x_mag = torch.abs(x_fft)
                static_amp = x_mag[:, 0, :, :]
                static_max = static_amp.amax(dim=(0, 1))
                if x_mag.shape[1] > 1:
                    motion_energy = x_mag[:, 1:, :, :].sum(dim=1)
                    motion_max = motion_energy.amax(dim=(0, 1))
                else:
                    motion_max = torch.zeros_like(static_max)
                motion_ratio = motion_max / (static_max + 1e-5)
                temporal_score = self._normalize_score(motion_ratio)
            elif self.score_source in ('act_output', 'activation_output', 'activation_out', 'act_out'):
                source_tensor = output_tensor
                bt_lc = self._to_bt_lc(source_tensor, module=module)
                if bt_lc is None and inputs:
                    bt_lc = self._to_bt_lc(inputs[0], module=module)
                if bt_lc is None:
                    return
                x_max = bt_lc.amax(dim=(0, 1, 2))
                x_min = bt_lc.amin(dim=(0, 1, 2))
                outlier_raw = x_max - x_min
                outlier_score = self._normalize_score(outlier_raw)

                spatial_var = bt_lc.var(dim=2, unbiased=False)
                spatial_max = spatial_var.amax(dim=(0, 1))
                spatial_score = self._normalize_score(spatial_max)

                x_fft = torch.fft.rfft(bt_lc, dim=1, norm="forward")
                x_mag = torch.abs(x_fft)
                static_amp = x_mag[:, 0, :, :]
                static_max = static_amp.amax(dim=(0, 1))
                if x_mag.shape[1] > 1:
                    motion_energy = x_mag[:, 1:, :, :].sum(dim=1)
                    motion_max = motion_energy.amax(dim=(0, 1))
                else:
                    motion_max = torch.zeros_like(static_max)
                motion_ratio = motion_max / (static_max + 1e-5)
                temporal_score = self._normalize_score(motion_ratio)
            elif self.score_source in ('output', 'out', 'out_channel', 'out_channels'):
                weight_scores = self._compute_weight_channel_scores(module, axis=0)
                if weight_scores is None:
                    return
                outlier_score, _, _ = weight_scores

                source_tensor = output_tensor
                bt_lc = self._to_bt_lc(source_tensor, module=module)
                if bt_lc is None and inputs:
                    bt_lc = self._to_bt_lc(inputs[0], module=module)
                if bt_lc is None:
                    return

                spatial_var = bt_lc.var(dim=2, unbiased=False)
                spatial_max = spatial_var.amax(dim=(0, 1))
                spatial_score = self._normalize_score(spatial_max)

                x_fft = torch.fft.rfft(bt_lc, dim=1, norm="forward")
                x_mag = torch.abs(x_fft)
                static_amp = x_mag[:, 0, :, :]
                static_max = static_amp.amax(dim=(0, 1))
                if x_mag.shape[1] > 1:
                    motion_energy = x_mag[:, 1:, :, :].sum(dim=1)
                    motion_max = motion_energy.amax(dim=(0, 1))
                else:
                    motion_max = torch.zeros_like(static_max)
                motion_ratio = motion_max / (static_max + 1e-5)
                temporal_score = self._normalize_score(motion_ratio)
            elif self.score_source in (
                'weight_output',
                'weight_out',
                'weight_out_channel',
                'weight_out_channels',
            ):
                scores = self._compute_weight_channel_scores(module, axis=0)
                if scores is None:
                    return
                outlier_score, spatial_score, temporal_score = scores
            elif self.score_source in ('weight', 'weight_auto', 'weight_channel'):
                scores = self._compute_weight_channel_scores(
                    module,
                    axis=self._resolve_weight_assignment_axis(module),
                )
                if scores is None:
                    return
                outlier_score, spatial_score, temporal_score = scores
            elif self.score_source in ('weight_input', 'weight_in', 'weight_in_channel', 'weight_in_channels'):
                scores = self._compute_weight_channel_scores(module, axis=1)
                if scores is None:
                    return
                outlier_score, spatial_score, temporal_score = scores
            else:
                source_tensor = output_tensor if channel_dim == 0 else input_tensor
                bt_lc = self._to_bt_lc(source_tensor, module=module)
                if bt_lc is None and inputs:
                    bt_lc = self._to_bt_lc(inputs[0], module=module)
                if bt_lc is None:
                    return

                x_max = bt_lc.amax(dim=(0, 1, 2))
                x_min = bt_lc.amin(dim=(0, 1, 2))
                outlier_raw = x_max - x_min
                outlier_score = self._normalize_score(outlier_raw)

                spatial_var = bt_lc.var(dim=2, unbiased=False)
                spatial_max = spatial_var.amax(dim=(0, 1))
                spatial_score = self._normalize_score(spatial_max)

                x_fft = torch.fft.rfft(bt_lc, dim=1, norm="forward")
                x_mag = torch.abs(x_fft)
                static_amp = x_mag[:, 0, :, :]
                static_max = static_amp.amax(dim=(0, 1))
                if x_mag.shape[1] > 1:
                    motion_energy = x_mag[:, 1:, :, :].sum(dim=1)
                    motion_max = motion_energy.amax(dim=(0, 1))
                else:
                    motion_max = torch.zeros_like(static_max)
                motion_ratio = motion_max / (static_max + 1e-5)
                temporal_score = self._normalize_score(motion_ratio)

            if self.ablation_mode == 'outlier':
                joint_score = outlier_score
            elif self.ablation_mode == 'temporal':
                joint_score = temporal_score
            elif self.ablation_mode == 'spatial':
                joint_score = spatial_score
            elif self.ablation_mode == 'joint':
                beta_outlier, beta_temporal, beta_spatial = self.beta
                joint_score = (
                    beta_outlier * outlier_score
                    + beta_temporal * temporal_score
                    + beta_spatial * spatial_score
                )
            elif self.ablation_mode == 'legacy_joint':
                joint_score = self.joint_alpha * temporal_score + (1.0 - self.joint_alpha) * spatial_score
            else:
                raise ValueError(f"Unknown FAT-Dynamic-Bitv2 ablation_mode: {self.ablation_mode}")

            if layer_name not in self.stats:
                self.stats[layer_name] = {
                    "outlier_score": outlier_score.cpu(),
                    "spatial_score": spatial_score.cpu(),
                    "temporal_score": temporal_score.cpu(),
                    "joint_score": joint_score.cpu(),
                }
            else:
                self.stats[layer_name]["outlier_score"] = torch.maximum(
                    self.stats[layer_name]["outlier_score"], outlier_score.cpu()
                )
                self.stats[layer_name]["spatial_score"] = torch.maximum(
                    self.stats[layer_name]["spatial_score"], spatial_score.cpu()
                )
                self.stats[layer_name]["temporal_score"] = torch.maximum(
                    self.stats[layer_name]["temporal_score"], temporal_score.cpu()
                )
                self.stats[layer_name]["joint_score"] = torch.maximum(
                    self.stats[layer_name]["joint_score"], joint_score.cpu()
                )

        return hook

    def finalize(self):
        return {
            layer_name: {
                "outlier_score": item["outlier_score"].float(),
                "spatial_score": item["spatial_score"].float(),
                "temporal_score": item["temporal_score"].float(),
                "joint_score": item["joint_score"].float(),
            }
            for layer_name, item in self.stats.items()
        }

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class FATDynamicBitV3Collector:
    def __init__(
        self,
        layer_patterns=None,
        max_in_features=None,
        joint_alpha=0.5,
        probe_bits=3,
        target_avg_bit=4.0,
        min_bit=3,
        max_bit=6,
        final_score_alpha=0.5,
        smooth_scale_alpha=0.5,
        smooth_scale_min=0.25,
        smooth_scale_max=4.0,
    ):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.joint_alpha = float(joint_alpha)
        self.probe_bits = int(probe_bits)
        self.target_avg_bit = float(target_avg_bit)
        self.min_bit = int(min_bit)
        self.max_bit = int(max_bit)
        self.final_score_alpha = float(final_score_alpha)
        self.smooth_scale_alpha = float(smooth_scale_alpha)
        self.smooth_scale_min = float(smooth_scale_min)
        self.smooth_scale_max = float(smooth_scale_max)
        self.stats = {}
        self.handles = []

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    def _to_bt_lc(self, x, module=None):
        if x is None or x.dim() != 3:
            return None
        x = x.detach().float()
        quantizer = getattr(module, 'weight_quantizer', None) if module is not None else None
        module_name = getattr(quantizer, 'module_name', '') if quantizer is not None else ''
        if 'attn_temp' in module_name or module.__class__.__name__ == 'QuantTemporalAttnLinear':
            return x.unsqueeze(2)

        act_quant_params = getattr(module, 'act_quant_params', {}) if module is not None else {}
        n_temporal_token = act_quant_params.get('n_temporal_token')
        if n_temporal_token is None:
            return None
        n_temporal_token = int(n_temporal_token)
        if n_temporal_token <= 1 or x.shape[0] % n_temporal_token != 0:
            return None
        batch = x.shape[0] // n_temporal_token
        return x.reshape(batch, n_temporal_token, x.shape[1], x.shape[2])

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            if not inputs:
                return
            bt_lc = self._to_bt_lc(inputs[0], module=module)
            if bt_lc is None:
                return

            weight = getattr(module, 'weight', None)
            if weight is None:
                weight = getattr(module, 'org_weight', None)
            if weight is None or weight.dim() != 2:
                return
            weight = weight.detach().float()

            act_max = bt_lc.abs().amax(dim=(0, 1, 2))
            weight_max = weight.abs().amax(dim=0)
            smooth_scale = torch.ones_like(act_max)

            x_sq = bt_lc
            w_sq = weight

            spatial_var = x_sq.var(dim=2, unbiased=False)
            spatial_max = spatial_var.amax(dim=(0, 1))
            spatial_score = spatial_max / (spatial_max.max() + 1e-5)

            x_fft = torch.fft.rfft(x_sq, dim=1, norm="forward")
            x_mag = torch.abs(x_fft)
            static_amp = x_mag[:, 0, :, :]
            static_max = static_amp.amax(dim=(0, 1))
            if x_mag.shape[1] > 1:
                motion_energy = x_mag[:, 1:, :, :].sum(dim=1)
                motion_max = motion_energy.amax(dim=(0, 1))
            else:
                motion_max = torch.zeros_like(static_max)
            motion_ratio = motion_max / (static_max + 1e-5)
            temporal_score = motion_ratio / (motion_ratio.max() + 1e-5)
            semantic_score = self.joint_alpha * temporal_score + (1.0 - self.joint_alpha) * spatial_score

            q_max = float((2 ** self.probe_bits) - 1)
            c_min = w_sq.amin(dim=0, keepdim=True)
            c_max = w_sq.amax(dim=0, keepdim=True)
            c_max = torch.maximum(c_max, c_min + 1e-5)
            scale = (c_max - c_min) / q_max
            q_weight = torch.round((w_sq - c_min) / scale)
            q_weight = torch.clamp(q_weight, 0.0, q_max)
            dq_weight = q_weight * scale + c_min
            mse_error = (w_sq - dq_weight).pow(2).mean(dim=0)
            quant_error_score = mse_error / (mse_error.max() + 1e-5)

            final_score = self.final_score_alpha * semantic_score + (1.0 - self.final_score_alpha) * torch.maximum(semantic_score, quant_error_score)
            bit_assignment = allocate_bits_by_score(
                final_score,
                target_avg_bit=self.target_avg_bit,
                min_bit=self.min_bit,
                max_bit=self.max_bit,
            )
            channel_order = torch.argsort(final_score, descending=True)

            self.stats[layer_name] = {
                "smooth_scale": smooth_scale.cpu(),
                "spatial_score": spatial_score.cpu(),
                "temporal_score": temporal_score.cpu(),
                "semantic_score": semantic_score.cpu(),
                "quant_error_score": quant_error_score.cpu(),
                "final_score": final_score.cpu(),
                "channel_order": channel_order.cpu(),
                "bit_assignment": bit_assignment.cpu(),
            }

        return hook

    def finalize(self):
        return {
            layer_name: {
                "smooth_scale": item["smooth_scale"].float(),
                "spatial_score": item["spatial_score"].float(),
                "temporal_score": item["temporal_score"].float(),
                "semantic_score": item["semantic_score"].float(),
                "quant_error_score": item["quant_error_score"].float(),
                "final_score": item["final_score"].float(),
                "channel_order": item["channel_order"].long(),
                "bit_assignment": item["bit_assignment"].long(),
            }
            for layer_name, item in self.stats.items()
        }

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class FATAIGQCollector:
    def __init__(self, layer_patterns=None, max_in_features=None, joint_alpha=0.5, high_percentile=70.0, low_percentile=30.0):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.joint_alpha = float(joint_alpha)
        self.high_percentile = float(high_percentile)
        self.low_percentile = float(low_percentile)
        self.stats = {}
        self.handles = []

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    def _to_bt_lc(self, x, module=None):
        if x is None or x.dim() != 3:
            return None
        x = x.detach().float()
        quantizer = getattr(module, 'weight_quantizer', None) if module is not None else None
        module_name = getattr(quantizer, 'module_name', '') if quantizer is not None else ''
        if 'attn_temp' in module_name or module.__class__.__name__ == 'QuantTemporalAttnLinear':
            return x.unsqueeze(2)

        act_quant_params = getattr(module, 'act_quant_params', {}) if module is not None else {}
        n_temporal_token = act_quant_params.get('n_temporal_token')
        if n_temporal_token is None:
            return None
        n_temporal_token = int(n_temporal_token)
        if n_temporal_token <= 1 or x.shape[0] % n_temporal_token != 0:
            return None
        batch = x.shape[0] // n_temporal_token
        return x.reshape(batch, n_temporal_token, x.shape[1], x.shape[2])

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            if not inputs:
                return
            bt_lc = self._to_bt_lc(inputs[0], module=module)
            if bt_lc is None:
                return

            spatial_var = bt_lc.var(dim=2, unbiased=False)
            spatial_max = spatial_var.amax(dim=(0, 1))
            spatial_score = spatial_max / (spatial_max.max() + 1e-5)

            x_fft = torch.fft.rfft(bt_lc, dim=1, norm="forward")
            x_mag = torch.abs(x_fft)
            static_amp = x_mag[:, 0, :, :]
            static_max = static_amp.amax(dim=(0, 1))
            if x_mag.shape[1] > 1:
                motion_energy = x_mag[:, 1:, :, :].sum(dim=1)
                motion_max = motion_energy.amax(dim=(0, 1))
            else:
                motion_max = torch.zeros_like(static_max)
            motion_ratio = motion_max / (static_max + 1e-5)
            temporal_score = motion_ratio / (motion_ratio.max() + 1e-5)
            joint_score = self.joint_alpha * temporal_score + (1.0 - self.joint_alpha) * spatial_score

            timestep = int(getattr(module, "cur_timestep_id", -1))
            fingerprint = bt_lc.mean(dim=2).mean(dim=(0, 1)).cpu()

            if layer_name not in self.stats:
                self.stats[layer_name] = {
                    "spatial_score": spatial_score.cpu(),
                    "temporal_score": temporal_score.cpu(),
                    "joint_score": joint_score.cpu(),
                    "fingerprint_sum": {},
                    "fingerprint_count": {},
                }
            else:
                self.stats[layer_name]["spatial_score"] = torch.maximum(
                    self.stats[layer_name]["spatial_score"], spatial_score.cpu()
                )
                self.stats[layer_name]["temporal_score"] = torch.maximum(
                    self.stats[layer_name]["temporal_score"], temporal_score.cpu()
                )
                self.stats[layer_name]["joint_score"] = torch.maximum(
                    self.stats[layer_name]["joint_score"], joint_score.cpu()
                )

            if timestep not in self.stats[layer_name]["fingerprint_sum"]:
                self.stats[layer_name]["fingerprint_sum"][timestep] = fingerprint
                self.stats[layer_name]["fingerprint_count"][timestep] = 1
            else:
                self.stats[layer_name]["fingerprint_sum"][timestep] += fingerprint
                self.stats[layer_name]["fingerprint_count"][timestep] += 1

        return hook

    def finalize(self):
        output = {}
        for layer_name, item in self.stats.items():
            fingerprints = {}
            for timestep, fp_sum in item["fingerprint_sum"].items():
                count = max(int(item["fingerprint_count"][timestep]), 1)
                fingerprints[int(timestep)] = fp_sum.float() / count

            ordered_timesteps = sorted(fingerprints.keys(), reverse=True)
            divergences = []
            prev_fp = None
            for timestep in ordered_timesteps:
                fp = fingerprints[timestep]
                if prev_fp is not None:
                    divergences.append(float(F.mse_loss(fp, prev_fp).item()))
                prev_fp = fp

            if len(divergences) > 2:
                valid = np.array(divergences[:-1], dtype=np.float32)
            else:
                valid = np.array(divergences, dtype=np.float32)

            if valid.size == 0:
                theta_high = 0.05
                theta_low = 0.01
            else:
                theta_high = float(np.percentile(valid, self.high_percentile))
                theta_low = float(np.percentile(valid, self.low_percentile))

            output[layer_name] = {
                "spatial_score": item["spatial_score"].float(),
                "temporal_score": item["temporal_score"].float(),
                "joint_score": item["joint_score"].float(),
                "theta_high": theta_high,
                "theta_low": theta_low,
            }
        return output

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class FATGuidedCollector:
    def __init__(
        self,
        layer_patterns=None,
        max_in_features=None,
        semantic_alpha=0.5,
        protect_ratio=0.7,
        pair_ratio=0.05,
        num_pairs=None,
    ):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.semantic_alpha = float(semantic_alpha)
        self.protect_ratio = float(protect_ratio)
        self.pair_ratio = float(pair_ratio)
        self.num_pairs = None if num_pairs is None else int(num_pairs)
        self.stats = {}
        self.handles = []

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    @staticmethod
    def _normalize_score(score: torch.Tensor) -> torch.Tensor:
        score = score.float()
        score_min = score.amin()
        score_max = score.amax()
        if float((score_max - score_min).abs().item()) < 1e-8:
            return torch.zeros_like(score)
        return (score - score_min) / (score_max - score_min + 1e-5)

    def _to_bt_lc(self, x, module=None):
        if x is None or x.dim() != 3:
            return None
        x = x.detach().float()
        quantizer = getattr(module, 'weight_quantizer', None) if module is not None else None
        module_name = getattr(quantizer, 'module_name', '') if quantizer is not None else ''
        if 'attn_temp' in module_name or module.__class__.__name__ == 'QuantTemporalAttnLinear':
            return x.unsqueeze(2)

        act_quant_params = getattr(module, 'act_quant_params', {}) if module is not None else {}
        n_temporal_token = act_quant_params.get('n_temporal_token')
        if n_temporal_token is None:
            return None
        n_temporal_token = int(n_temporal_token)
        if n_temporal_token <= 1 or x.shape[0] % n_temporal_token != 0:
            return None
        batch = x.shape[0] // n_temporal_token
        return x.reshape(batch, n_temporal_token, x.shape[1], x.shape[2])

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            if not inputs:
                return
            bt_lc = self._to_bt_lc(inputs[0], module=module)
            if bt_lc is None:
                return

            x_max = bt_lc.amax(dim=(0, 1, 2))
            x_min = bt_lc.amin(dim=(0, 1, 2))
            outlier_score = self._normalize_score(x_max - x_min)

            spatial_var = bt_lc.var(dim=2, unbiased=False)
            spatial_score = self._normalize_score(spatial_var.amax(dim=(0, 1)))

            x_fft = torch.fft.rfft(bt_lc, dim=1, norm="forward")
            x_mag = torch.abs(x_fft)
            static_amp = x_mag[:, 0, :, :]
            static_max = static_amp.amax(dim=(0, 1))
            if x_mag.shape[1] > 1:
                motion_energy = x_mag[:, 1:, :, :].sum(dim=1)
                motion_max = motion_energy.amax(dim=(0, 1))
            else:
                motion_max = torch.zeros_like(static_max)
            temporal_score = self._normalize_score(motion_max / (static_max + 1e-5))
            semantic_score = (
                self.semantic_alpha * temporal_score
                + (1.0 - self.semantic_alpha) * spatial_score
            )

            if layer_name not in self.stats:
                self.stats[layer_name] = {
                    "outlier_score": outlier_score.cpu(),
                    "spatial_score": spatial_score.cpu(),
                    "temporal_score": temporal_score.cpu(),
                    "semantic_score": semantic_score.cpu(),
                }
            else:
                self.stats[layer_name]["outlier_score"] = torch.maximum(
                    self.stats[layer_name]["outlier_score"], outlier_score.cpu()
                )
                self.stats[layer_name]["spatial_score"] = torch.maximum(
                    self.stats[layer_name]["spatial_score"], spatial_score.cpu()
                )
                self.stats[layer_name]["temporal_score"] = torch.maximum(
                    self.stats[layer_name]["temporal_score"], temporal_score.cpu()
                )
                self.stats[layer_name]["semantic_score"] = torch.maximum(
                    self.stats[layer_name]["semantic_score"], semantic_score.cpu()
                )

        return hook

    def finalize(self):
        output = {}
        for layer_name, item in self.stats.items():
            outlier_score = item["outlier_score"].float()
            spatial_score = item["spatial_score"].float()
            temporal_score = item["temporal_score"].float()
            semantic_score = item["semantic_score"].float()
            channels = int(outlier_score.numel())
            protect_count = min(channels, max(0, int(round(channels * self.protect_ratio))))
            safe_count = max(0, channels - protect_count)

            if self.num_pairs is not None:
                requested_pairs = max(0, int(self.num_pairs))
            else:
                requested_pairs = max(0, int(round(channels * self.pair_ratio)))
            requested_pairs = min(requested_pairs, safe_count)

            safe_candidates = torch.argsort(semantic_score, descending=False)
            safe_set = set(safe_candidates[:safe_count].tolist())
            available_sponges = safe_candidates[:safe_count].tolist()

            outlier_pairs = []
            sponge_pairs = []
            used_channels = set()
            for outlier_idx in torch.argsort(outlier_score, descending=True).tolist():
                if len(outlier_pairs) >= requested_pairs:
                    break
                if outlier_idx in safe_set or outlier_idx in used_channels:
                    continue
                while available_sponges and available_sponges[0] in used_channels:
                    available_sponges.pop(0)
                if not available_sponges:
                    break
                sponge_idx = available_sponges.pop(0)
                if sponge_idx == outlier_idx:
                    continue
                outlier_pairs.append(outlier_idx)
                sponge_pairs.append(sponge_idx)
                used_channels.add(outlier_idx)
                used_channels.add(sponge_idx)

            output[layer_name] = {
                "outlier_score": outlier_score,
                "spatial_score": spatial_score,
                "temporal_score": temporal_score,
                "semantic_score": semantic_score,
                "outlier_idx": torch.tensor(outlier_pairs, dtype=torch.long),
                "sponge_idx": torch.tensor(sponge_pairs, dtype=torch.long),
            }
        return output

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class SQReDiTQCollector:
    def __init__(self, k_interval=4, bits_key=6, bits_res=3):
        self.k_interval = int(k_interval)
        self.bits_key = int(bits_key)
        self.bits_res = int(bits_res)
        self.stats = {}
        self.handles = []

    def _reshape_input(self, x, module=None):
        if x is None or x.dim() != 3:
            return None, None
        x = x.detach().float()
        module_name = getattr(getattr(module, 'weight_quantizer', None), 'module_name', '') if module is not None else ''
        if 'attn_temp' in module_name or module.__class__.__name__ == 'QuantTemporalAttnLinear':
            return x.unsqueeze(2), "temporal"
        act_quant_params = getattr(module, 'act_quant_params', {}) if module is not None else {}
        n_temporal_token = act_quant_params.get('n_temporal_token')
        n_spatial_token = act_quant_params.get('n_spatial_token')
        if n_temporal_token is None:
            return None, None
        n_temporal_token = int(n_temporal_token)
        if 'cross_attn.q_linear' in module_name and n_spatial_token is not None and x.shape[1] == int(n_temporal_token) * int(n_spatial_token):
            return x.reshape(x.shape[0], int(n_temporal_token), int(n_spatial_token), x.shape[2]), "cross_q"
        if n_temporal_token <= 1 or x.shape[0] % n_temporal_token != 0:
            return None, None
        batch = x.shape[0] // n_temporal_token
        return x.reshape(batch, n_temporal_token, x.shape[1], x.shape[2]), "spatial"

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            if not getattr(module, "sq_redit_q", False):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            if not inputs:
                return
            x = inputs[0]
            if not getattr(module, "smooth_quant", False):
                return
            cur_timerange_id = find_interval(module.timerange, module.cur_timestep_id) if hasattr(module, "timerange") else 0
            alpha = module.smooth_quant_alpha[cur_timerange_id] if isinstance(module.smooth_quant_alpha, (list, ListConfig)) else module.smooth_quant_alpha
            act_scale = module.act_quantizer.act_scale[cur_timerange_id]
            if act_scale is None:
                return
            weight_absmax = module.weight.abs().max(dim=0)[0].clamp_min(1e-6)
            channel_wise_scale = act_scale.pow(alpha) / weight_absmax.pow(1 - alpha)
            x_smoothed = x.detach().float() / channel_wise_scale
            bt_lc, _ = self._reshape_input(x_smoothed, module=module)
            if bt_lc is None:
                return
            batch, frames, tokens, channels = bt_lc.shape
            if frames < self.k_interval:
                return
            main_frames = (frames // self.k_interval) * self.k_interval
            if main_frames == 0:
                return
            head = bt_lc[:, :main_frames, :, :].reshape(batch, main_frames // self.k_interval, self.k_interval, tokens, channels)
            key = head[:, :, 0, :, :]
            rest = head[:, :, 1:, :, :]
            key_max = key.abs().amax()
            if rest.numel() == 0:
                res_max = torch.zeros_like(key_max)
            else:
                key_anchor = key.unsqueeze(2).expand(-1, -1, self.k_interval - 1, -1, -1)
                delta = rest - key_anchor
                res_max = delta.abs().amax()
            key_scale = (key_max / max((2 ** (self.bits_key - 1)) - 1, 1)).reshape(1)
            res_scale = (res_max / max((2 ** (self.bits_res - 1)) - 1, 1)).reshape(1)
            key_scale = key_scale.clamp_min(1e-6)
            res_scale = res_scale.clamp_min(1e-6)

            if layer_name not in self.stats:
                self.stats[layer_name] = {
                    "key_scale": key_scale.cpu(),
                    "res_scale": res_scale.cpu(),
                }
            else:
                self.stats[layer_name]["key_scale"] = torch.maximum(self.stats[layer_name]["key_scale"], key_scale.cpu())
                self.stats[layer_name]["res_scale"] = torch.maximum(self.stats[layer_name]["res_scale"], res_scale.cpu())

        return hook

    def finalize(self):
        return {
            layer_name: {
                "key_scale": item["key_scale"].float(),
                "res_scale": item["res_scale"].float(),
            }
            for layer_name, item in self.stats.items()
        }

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class TLAWhipRotActivationCollector:
    def __init__(self, layer_patterns=None, max_in_features=None, max_tokens_per_step=4096):
        self.layer_patterns = list(layer_patterns or [])
        self.max_in_features = max_in_features
        self.max_tokens_per_step = int(max_tokens_per_step)
        self.cache = {}
        self.handles = []

    def _match(self, layer_name):
        if not self.layer_patterns:
            return True
        return any(fnmatch.fnmatch(layer_name, pattern) for pattern in self.layer_patterns)

    def _to_2d(self, x):
        if x is None or x.dim() < 2:
            return None
        return x.reshape(-1, x.shape[-1])

    def _smooth_input(self, module, x):
        if x is None or not getattr(module, "smooth_quant", False):
            return x
        if getattr(module, "smooth_quant_running_stat", False):
            return x
        if not hasattr(module, "timerange"):
            cur_timerange_id = 0
        else:
            cur_timerange_id = find_interval(module.timerange, module.cur_timestep_id)
        if cur_timerange_id is None:
            return x
        act_scale = getattr(module.act_quantizer, "act_scale", None)
        if act_scale is None or act_scale[cur_timerange_id] is None:
            return x
        alpha = module.smooth_quant_alpha[cur_timerange_id] if isinstance(module.smooth_quant_alpha, (list, ListConfig)) else module.smooth_quant_alpha
        weight_absmax = module.weight.abs().amax(dim=0).clamp_min(1e-6)
        channel_wise_scale = act_scale[cur_timerange_id].to(x.device, dtype=x.dtype).pow(alpha) / weight_absmax.to(x.device, dtype=x.dtype).pow(1 - alpha)
        channel_wise_scale = channel_wise_scale.clamp_min(1e-6)
        return x / channel_wise_scale

    def register(self, model):
        from qdiff.models.quant_layer import QuantLayer
        from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

        target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
        for layer_name, module in model.named_modules():
            if not isinstance(module, target_types):
                continue
            if not getattr(module, "tla_whiprot", False):
                continue
            in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
            if in_features is None:
                continue
            if self.max_in_features is not None and int(in_features) > int(self.max_in_features):
                continue
            if not self._match(layer_name):
                continue
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            if not inputs:
                return
            x = inputs[0].detach().float()
            x = self._smooth_input(module, x)
            x_2d = self._to_2d(x)
            if x_2d is None or x_2d.numel() == 0:
                return
            timestep = int(getattr(module, "cur_timestep_id", 0))
            if x_2d.shape[0] > self.max_tokens_per_step:
                perm = torch.randperm(x_2d.shape[0], device=x_2d.device)[: self.max_tokens_per_step]
                x_2d = x_2d.index_select(0, perm)
            x_2d = x_2d.cpu().to(torch.float16)
            self.cache.setdefault(layer_name, {}).setdefault(timestep, []).append(x_2d)

        return hook

    def finalize(self):
        output = {}
        for layer_name, by_timestep in self.cache.items():
            output[layer_name] = {}
            for timestep, tensors in by_timestep.items():
                merged = torch.cat(tensors, dim=0)
                if merged.shape[0] > self.max_tokens_per_step:
                    perm = torch.randperm(merged.shape[0])[: self.max_tokens_per_step]
                    merged = merged.index_select(0, perm)
                output[layer_name][int(timestep)] = merged.float()
        return output

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _build_tla_whiprot_target_layers(model, layer_patterns=None, max_in_features=None):
    from qdiff.models.quant_layer import QuantLayer
    from qdiff.models.stdit_quant_layer import QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear

    target_types = (QuantLayer, QuantSpatialAttnLinear, QuantTemporalAttnLinear, QuantCrossAttnLinear)
    output = []
    for layer_name, module in model.named_modules():
        if not isinstance(module, target_types):
            continue
        if not getattr(module, "tla_whiprot", False):
            continue
        in_features = getattr(module, 'in_features', getattr(module.org_module, 'in_features', None))
        if in_features is None:
            continue
        if max_in_features is not None and int(in_features) > int(max_in_features):
            continue
        if layer_patterns and not any(fnmatch.fnmatch(layer_name, pattern) for pattern in layer_patterns):
            continue
        output.append((layer_name, module))
    return output


def _random_orthogonal_matrix(size, device, dtype=torch.float32):
    q, r = torch.linalg.qr(torch.randn(size, size, device=device, dtype=torch.float32))
    q = q * torch.sign(torch.diag(r)).unsqueeze(0)
    return q.to(dtype=dtype)


def _random_hadamard_like_matrix(size, device, dtype=torch.float32):
    if size > 0 and (size & (size - 1)) == 0:
        from qdiff.models.quant_layer import get_hadamard_matrix

        signs = torch.randint(0, 2, (size,), device=device, dtype=torch.int64).float() * 2 - 1
        h = get_hadamard_matrix(size, device=device, dtype=torch.float32)
        return torch.diag(signs) @ h
    return _random_orthogonal_matrix(size, device=device, dtype=dtype)


class _TLAWhipRotLossModel:
    def __init__(self, qnn):
        self.qnn = qnn

    def __call__(self, x, t, y=None, **kwargs):
        out = self.qnn(x, t, y, **kwargs)
        if isinstance(out, dict):
            out = out["x"]
        return out


def collect_tla_whiprot_fisher(
    qnn,
    scheduler,
    calib_data_ckpt,
    selected_timesteps,
    fisher_batch_size,
    layer_patterns=None,
    max_in_features=None,
    tau=2.0,
):
    target_layers = _build_tla_whiprot_target_layers(qnn.model, layer_patterns=layer_patterns, max_in_features=max_in_features)
    if not target_layers:
        return {}, []

    if "x0" not in calib_data_ckpt:
        raise ValueError(
            "TLA-WhipRot requires clean latent x0 in calib_data.pt. "
            "Please regenerate calibration data with the updated get_calib_data.py."
        )

    device = qnn.device if hasattr(qnn, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x0 = calib_data_ckpt["x0"].float()
    cond_emb = calib_data_ckpt["cond_emb"][0][::2].float()
    mask = calib_data_ckpt["mask"][0][::2]
    if x0.shape[0] != cond_emb.shape[0]:
        max_n = min(x0.shape[0], cond_emb.shape[0])
        x0 = x0[:max_n]
        cond_emb = cond_emb[:max_n]
        mask = mask[:max_n]
    x0 = x0.to(device, non_blocking=True)
    cond_emb = cond_emb.to(device, non_blocking=True)
    mask = mask.to(device, non_blocking=True)
    logger.info(
        "FG-BGR Fisher tensor devices: qnn.device=%s | x0=%s | cond_emb=%s | mask=%s",
        str(device),
        str(x0.device),
        str(cond_emb.device),
        str(mask.device),
    )
    if device.type == "cuda":
        assert x0.is_cuda and cond_emb.is_cuda and mask.is_cuda, "FG-BGR Fisher expected CUDA tensors"

    timestep_map = list(getattr(scheduler, "timestep_map", []))
    if not timestep_map:
        raise ValueError("TLA-WhipRot requires a spaced diffusion scheduler with timestep_map.")
    selected_timesteps = sorted({int(t) for t in selected_timesteps}, reverse=True)
    spaced_to_original = {int(orig_t): idx for idx, orig_t in enumerate(timestep_map)}
    effective_timesteps = [t for t in selected_timesteps if t in spaced_to_original]
    fisher = {layer_name: torch.zeros(len(effective_timesteps), dtype=torch.float64) for layer_name, _ in target_layers}
    loss_model = _TLAWhipRotLossModel(qnn)
    original_requires_grad = {name: param.requires_grad for name, param in qnn.named_parameters()}

    qnn.set_quant_state(False, False)
    if any(getattr(module, "smooth_quant", False) for _, module in target_layers):
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)

    with torch.enable_grad():
        try:
            for _, param in qnn.named_parameters():
                param.requires_grad_(False)
            for layer_name, module in target_layers:
                logger.info("TLA-WhipRot Fisher collecting layer %s", layer_name)
                module.weight.requires_grad_(True)
                if getattr(module, "bias", None) is not None:
                    module.bias.requires_grad_(False)
                for t_idx, cur_timestep in enumerate(effective_timesteps):
                    spaced_idx = spaced_to_original[cur_timestep]
                    accum = 0.0
                    count = 0
                    for start in range(0, x0.shape[0], fisher_batch_size):
                        end = min(start + fisher_batch_size, x0.shape[0])
                        x0_batch = x0[start:end]
                        cond_batch = cond_emb[start:end]
                        mask_batch = mask[start:end]
                        t_batch = torch.full((x0_batch.shape[0],), int(spaced_idx), device=x0_batch.device, dtype=torch.long)
                        qnn.zero_grad(set_to_none=True)
                        terms = scheduler.training_losses(
                            loss_model,
                            x_start=x0_batch,
                            t=t_batch,
                            model_kwargs={"y": cond_batch, "mask": mask_batch},
                        )
                        loss = terms["loss"].mean()
                        loss.backward()
                        grad = getattr(module.weight, "grad", None)
                        if grad is not None:
                            accum += float(grad.detach().float().pow(2).mean().cpu().item())
                            count += 1
                        qnn.zero_grad(set_to_none=True)
                        del grad, terms, loss, t_batch, mask_batch, cond_batch, x0_batch
                        torch.cuda.empty_cache()
                    gc.collect()
                    if count > 0:
                        fisher[layer_name][t_idx] = accum / float(count)
                module.weight.requires_grad_(False)
                gc.collect()
        finally:
            qnn.zero_grad(set_to_none=True)
            for name, param in qnn.named_parameters():
                param.requires_grad_(original_requires_grad[name])
            torch.cuda.empty_cache()
            gc.collect()

    raw_scores_by_layer = {}
    for layer_name, values in fisher.items():
        raw_scores_by_layer[layer_name] = values.detach().clone()
    return raw_scores_by_layer, effective_timesteps


def _collect_fg_bgr_fisher_inprocess(
    qnn,
    scheduler,
    calib_data_ckpt,
    selected_timesteps,
    fisher_batch_size,
    layer_patterns=None,
    target_keywords=None,
    max_in_features=None,
    tau=2.0,
    loss_scale=65536.0,
):
    target_layers = _build_fg_bgr_target_layers(
        qnn.model,
        layer_patterns=layer_patterns,
        max_in_features=max_in_features,
    )
    if target_keywords:
        target_layers = [
            (layer_name, module)
            for layer_name, module in target_layers
            if _match_tslwc_target_layer_name(layer_name, target_keywords)
        ]
    if not target_layers:
        return {}, []

    if "x0" not in calib_data_ckpt:
        raise ValueError(
            "FG-BGR requires clean latent x0 in calib_data.pt. "
            "Please regenerate calibration data with the updated get_calib_data.py."
        )

    device = qnn.device if hasattr(qnn, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x0 = calib_data_ckpt["x0"].float()
    cond_emb = calib_data_ckpt["cond_emb"][0][::2].float()
    mask = calib_data_ckpt["mask"][0][::2]
    if x0.shape[0] != cond_emb.shape[0]:
        max_n = min(x0.shape[0], cond_emb.shape[0])
        x0 = x0[:max_n]
        cond_emb = cond_emb[:max_n]
        mask = mask[:max_n]
    x0 = x0.to(device, non_blocking=True)
    cond_emb = cond_emb.to(device, non_blocking=True)
    mask = mask.to(device, non_blocking=True)

    timestep_map = list(getattr(scheduler, "timestep_map", []))
    if not timestep_map:
        raise ValueError("FG-BGR Fisher weighting requires a spaced diffusion scheduler with timestep_map.")
    selected_timesteps = sorted({int(t) for t in selected_timesteps}, reverse=True)
    spaced_to_original = {int(orig_t): idx for idx, orig_t in enumerate(timestep_map)}
    effective_timesteps = [t for t in selected_timesteps if t in spaced_to_original]
    fisher = {layer_name: torch.zeros(len(effective_timesteps), dtype=torch.float64) for layer_name, _ in target_layers}
    loss_model = _TLAWhipRotLossModel(qnn)
    original_requires_grad = {name: param.requires_grad for name, param in qnn.named_parameters()}

    qnn.set_quant_state(False, False)
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
    with torch.enable_grad():
        try:
            for _, param in qnn.named_parameters():
                param.requires_grad_(False)
            for _, module in target_layers:
                module.weight.requires_grad_(True)
                if getattr(module, "bias", None) is not None:
                    module.bias.requires_grad_(False)
            logger.info(
                "FG-BGR Fisher collecting joint backward gradients for %d layer(s) over %d timestep(s)",
                len(target_layers),
                len(effective_timesteps),
            )
            for t_idx, cur_timestep in enumerate(effective_timesteps):
                spaced_idx = spaced_to_original[cur_timestep]
                accum = {layer_name: 0.0 for layer_name, _ in target_layers}
                count = {layer_name: 0 for layer_name, _ in target_layers}
                logger.info("FG-BGR Fisher collecting timestep %s (%d/%d)", cur_timestep, t_idx + 1, len(effective_timesteps))
                for start in range(0, x0.shape[0], fisher_batch_size):
                    end = min(start + fisher_batch_size, x0.shape[0])
                    x0_batch = x0[start:end]
                    cond_batch = cond_emb[start:end]
                    mask_batch = mask[start:end]
                    t_batch = torch.full((x0_batch.shape[0],), int(spaced_idx), device=x0_batch.device, dtype=torch.long)
                    if t_idx == 0 and start == 0:
                        logger.info(
                            "FG-BGR Fisher first batch devices: x0_batch=%s | cond_batch=%s | mask_batch=%s | t_batch=%s",
                            str(x0_batch.device),
                            str(cond_batch.device),
                            str(mask_batch.device),
                            str(t_batch.device),
                        )
                        if device.type == "cuda":
                            assert x0_batch.is_cuda and cond_batch.is_cuda and mask_batch.is_cuda and t_batch.is_cuda, \
                                "FG-BGR Fisher first batch expected CUDA tensors"
                    qnn.zero_grad(set_to_none=True)
                    terms = scheduler.training_losses(
                        loss_model,
                        x_start=x0_batch,
                        t=t_batch,
                        model_kwargs={"y": cond_batch, "mask": mask_batch},
                    )
                    loss = terms["loss"].mean()
                    scaled_loss = loss * float(loss_scale)
                    scaled_loss.backward()
                    for layer_name, module in target_layers:
                        grad = module.weight.grad
                        if grad is None:
                            continue
                        grad64 = grad.detach().to(torch.float64)
                        accum[layer_name] += float(grad64.pow(2).mean().item())
                        count[layer_name] += 1
                    qnn.zero_grad(set_to_none=True)
                    del terms, scaled_loss, loss, t_batch, mask_batch, cond_batch, x0_batch
                for layer_name, _ in target_layers:
                    if count[layer_name] > 0:
                        fisher[layer_name][t_idx] = accum[layer_name] / float(count[layer_name])
                gc.collect()
        finally:
            qnn.zero_grad(set_to_none=True)
            for name, param in qnn.named_parameters():
                param.requires_grad_(original_requires_grad[name])
            torch.cuda.empty_cache()
            gc.collect()

    raw_scores_by_layer = {}
    for layer_name, values in fisher.items():
        raw_scores_by_layer[layer_name] = values.detach().clone()
        zero_mask = values == 0
        zero_count = int(zero_mask.sum().item())
        nonzero_values = values[~zero_mask]
        if zero_count > 0:
            min_nonzero = float(nonzero_values.min().item()) if nonzero_values.numel() > 0 else 0.0
            max_value = float(values.max().item()) if values.numel() > 0 else 0.0
            logger.info(
                "FG-BGR Fisher zeros for %s: %d/%d timestep(s) are zero | min_nonzero=%.6e | max=%.6e",
                layer_name,
                zero_count,
                values.numel(),
                min_nonzero,
                max_value,
            )
    return raw_scores_by_layer, effective_timesteps


def _run_fg_bgr_fisher_worker(
    current_argv,
    layer_name,
    selected_timesteps,
    fisher_batch_size,
    tau,
    max_in_features,
):
    raise RuntimeError(
        "Per-layer subprocess Fisher worker has been disabled. "
        "collect_fg_bgr_fisher should run in-process with joint backward only."
    )


def collect_fg_bgr_fisher(
    qnn,
    scheduler,
    calib_data_ckpt,
    selected_timesteps,
    fisher_batch_size,
    layer_patterns=None,
    target_keywords=None,
    max_in_features=None,
    tau=2.0,
    loss_scale=65536.0,
    use_subprocess=False,
    current_argv=None,
):
    print("[TSLWC_FISHER_TRACE] enter collect_fg_bgr_fisher", flush=True)
    logger.info("[TSLWC_FISHER_TRACE] enter collect_fg_bgr_fisher")
    if use_subprocess:
        logger.warning("Ignoring deprecated subprocess Fisher path; use in-process joint Fisher collection instead.")
    target_layers = _build_fg_bgr_target_layers(
        qnn.model,
        layer_patterns=layer_patterns,
        max_in_features=max_in_features,
    )
    if target_keywords:
        target_layers = [
            (layer_name, module)
            for layer_name, module in target_layers
            if _match_tslwc_target_layer_name(layer_name, target_keywords)
        ]
    print(f"[TSLWC_FISHER_TRACE] target_layers={len(target_layers)}", flush=True)
    logger.info("[TSLWC_FISHER_TRACE] target_layers=%d", len(target_layers))
    if not target_layers:
        return {}, []
    return _collect_fg_bgr_fisher_inprocess(
        qnn=qnn,
        scheduler=scheduler,
        calib_data_ckpt=calib_data_ckpt,
        selected_timesteps=selected_timesteps,
        fisher_batch_size=fisher_batch_size,
        layer_patterns=layer_patterns,
        target_keywords=target_keywords,
        max_in_features=max_in_features,
        tau=tau,
        loss_scale=loss_scale,
    )


def optimize_tla_whiprot_rotations(
    qnn,
    activation_cache,
    alpha_by_layer,
    timesteps,
    init_mode="hadamard",
    epochs=20,
    lr=1e-3,
    optimizer_name="adam",
):
    layer_modules = dict(qnn.model.named_modules())
    output = {}
    device = qnn.device if hasattr(qnn, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for layer_name, alpha in alpha_by_layer.items():
        if layer_name not in activation_cache:
            continue
        layer_cache = activation_cache[layer_name]
        if not layer_cache:
            continue
        module = layer_modules.get(layer_name)
        if module is None:
            continue
        channels = getattr(module, "in_features", getattr(module.org_module, "in_features", None))
        if channels is None:
            continue
        channels = int(channels)
        init_fn = _random_hadamard_like_matrix if init_mode == "hadamard" else _random_orthogonal_matrix
        z = torch.nn.Parameter(init_fn(channels, device=device, dtype=torch.float32))
        if optimizer_name == "sgd":
            optimizer = torch.optim.SGD([z], lr=lr, momentum=0.9)
        else:
            optimizer = torch.optim.Adam([z], lr=lr)

        for _ in range(int(epochs)):
            optimizer.zero_grad()
            rot, _ = torch.linalg.qr(z, mode='complete')
            total_loss = None
            for t_idx, timestep in enumerate(timesteps):
                x = layer_cache.get(int(timestep))
                if x is None or x.numel() == 0:
                    continue
                x = x.to(device=device, dtype=torch.float32)
                o = torch.matmul(x, rot)
                whip_loss = torch.exp(-o.abs()).sum(dim=-1).mean()
                weighted = alpha[t_idx].to(device=device, dtype=torch.float32) * whip_loss
                total_loss = weighted if total_loss is None else total_loss + weighted
            if total_loss is None:
                break
            total_loss.backward()
            optimizer.step()

        rot, _ = torch.linalg.qr(z.detach(), mode='complete')
        output[layer_name] = {
            "alpha": alpha.float(),
            "rotation": rot.detach().cpu().float(),
        }
    return output

def main():
    if _run_tslwc_fisher_worker():
        return

    # ======================================================
    # 1. cfg and init distributed env
    # ======================================================
    cfg = parse_configs(training=False, mode="ptq")
    print(cfg)
    PRECOMPUTE_TEXT_EMBEDS = cfg.get('precompute_text_embeds', None)

    opt = cfg
    os.makedirs(opt.outdir, exist_ok=True)
    outpath = opt.outdir

    # INFO: add bakup file and bakup cfg into logpath for debug
    if os.path.exists(os.path.join(outpath,'config.yaml')):
        os.remove(os.path.join(outpath,'config.yaml'))
    shutil.copy(opt.ptq_config, os.path.join(outpath,'config.yaml'))
    shutil.copy(opt.config, os.path.join(outpath,'opensora_config.py'))
    if os.path.exists(os.path.join(outpath,'qdiff')): # if exist, overwrite
        shutil.rmtree(os.path.join(outpath,'qdiff'))
    shutil.copytree('./qdiff', os.path.join(outpath,'qdiff'))

    log_path = os.path.join(outpath, "run.log")
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        handlers=[
            logging.FileHandler(log_path, mode='w'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    config = OmegaConf.load(f"{opt.ptq_config}")
    logger.info("Conducting Command: %s", " ".join(sys.argv))

    # ======================================================
    # 2. runtime variables
    # ======================================================
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda" if torch.cuda.is_available() else "cpu"
    gpus = [int(d) for d in cfg.gpu.split(",")]
    torch.cuda.set_device(gpus[0])
    
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    # ======================================================
    # 3. build model & load weights
    # ======================================================
    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    # 3.2. build model
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        # caption_channels=text_encoder.output_dim,
        caption_channels=4096,  # DIRTY: for T5 only
        model_max_length=cfg.text_encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=False,
    )
    if PRECOMPUTE_TEXT_EMBEDS is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)  # T5 must be fp32
        text_encoder.y_embedder = model.y_embedder  # hack for classifier-free guidance
    # 3.3. move to device & eval
    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()
    # 3.4. support for multi-resolution
    model_args = dict()
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)

    # if PRECOMPUTE_TEXT_EMBEDS:
        # del cfg.text_encoder
        # text_encoder = None
        # scheduler, model, vae, model_args, latent_size = build_models(cfg, device, dtype, enable_sequence_parallelism=False)
        # import ipdb; ipdb.set_trace()
    # else:
        # scheduler, model, text_encoder, vae, model_args, latent_size = build_models(cfg, device, dtype, enable_sequence_parallelism=False)
        # assert(config.conditional)

    # ======================================================
    # 4. build quantized model
    # ======================================================
    # TODO: only feed part of the wq_params, since it is directly used for quantizer init
    wq_params = config.quant.weight.quantizer
    aq_params = config.quant.activation.quantizer
    use_weight_quant = True if wq_params else False
    use_act_quant = True if aq_params else False
    if opt.skip_quant_weight:
        use_weight_quant = False
    if opt.skip_quant_act:
        use_act_quant = False

    if config.get('mixed_precision', False):
        wq_params['mixed_precision'] = config.mixed_precision
        # aq_params['mixed_precision'] = config.mixed_precision
    if config.get('timestep_wise', False):
        aq_params['timestep_wise'] = config.timestep_wise
        assert config.calib_data.n_steps == cfg.scheduler.num_sampling_steps, "When PTQ, the scheduler steps should equal to timesteps to record"
    if opt.get('smooth_quant_alpha', None):
        assert aq_params.smooth_quant.enable
        aq_params.smooth_quant.alpha = opt.smooth_quant_alpha
        with open(os.path.join(outpath, 'config.yaml'), 'r') as file:
            quant_config_content = yaml.safe_load(file)
        old_smooth_quant_alpha = quant_config_content['quant']['activation']['quantizer']['smooth_quant']['alpha']
        if isinstance(old_smooth_quant_alpha, list):
            new_smooth_quant_alpha = opt.smooth_quant_alpha
        else:
            new_smooth_quant_alpha = opt.smooth_quant_alpha[0]  # single value
        quant_config_content['quant']['activation']['quantizer']['smooth_quant']['alpha'] = new_smooth_quant_alpha
        with open(os.path.join(outpath, 'config.yaml'), 'w') as file:
            yaml.dump(quant_config_content, file, default_flow_style=False)
        logger.info(f"replacing the original alpha {old_smooth_quant_alpha} with the alpha {new_smooth_quant_alpha} given in --arg")

    qnn = QuantModel(
        model=model, \
        weight_quant_params=wq_params,\
        act_quant_params=aq_params,\
    )
    qnn.cuda()
    qnn.eval()
    logger.info(qnn)

    # DIRTY: set the cfg_split as the attribute of the model
    # the cfg_split is configured in `opensora/schedulers/ippdm/__init__.py`
    cfg_split = config.get('cfg_split', False)
    qnn.cfg_split = cfg_split

    if not config.quant.grad_checkpoint:
        logger.info('Not use gradient checkpointing for transformer blocks')
        qnn.set_grad_ckpt(False)

    logger.info(f"Sampling data from {config.calib_data.n_steps} timesteps for calibration")
    # INFO: feed the calib_data path through argparse also, overwrite quant config
    if hasattr(cfg,"calib_data"):
        if cfg.calib_data is not None:
            config.calib_data.path = cfg.calib_data
    calib_data_raw = torch.load(config.calib_data.path, map_location='cpu')
    calib_data = get_quant_calib_data(config, calib_data_raw, config.calib_data.n_steps, model_type=config.model.model_type, repeat_interleave=cfg.get('timestep_wise',False))
    gc.collect()

    # ======================================================
    # 5. prepare data for init the model
    # ======================================================
    calib_added_kwargs = {}
    if config.model.model_type == "opensora":
        calib_batch_size = config.calib_data.batch_size*2  # INFO: used to support the CFG
        logger.info(f"Calibration data shape: {calib_data[0].shape} {calib_data[1].shape} {calib_data[2].shape}")
        calib_xs, calib_ts, calib_cs, calib_masks = calib_data
        calib_added_kwargs["mask"] = calib_masks
    else:
        raise NotImplementedError

    # ======================================================
    # 6. get the quant params (training-free), using the calibration data
    # ======================================================

    # for part quantization
    if opt.part_quant:
        quant_layer_list = list(torch.load(config.part_quant_list))
        quant_layer_list = quant_layer_list[:int(len(quant_layer_list) * opt.quant_ratio)]

    if opt.part_fp:
        with open(config.part_fp_list,'r') as f:
            lines = f.readlines()
        fp_layer_list = [line.strip() for line in lines]  # strip the '\n'
        if opt.get('fp_ratio',None) is not None:
            fp_layer_list = fp_layer_list[:int(len(fp_layer_list) * opt.fp_ratio)]
        logger.info("Set the following layers as FP: {}".format(fp_layer_list))
        qnn.fp_layer_list = fp_layer_list

    with torch.no_grad():
        # --- get temp kwargs -----
        if config.model.model_type == "opensora":
            # original model takes 2*bs 'y' and bs mask
            tmp_kwargs = {"mask": calib_added_kwargs["mask"][:calib_batch_size][::2].cuda()}
        else:
            tmp_kwargs = calib_added_kwargs

        qnn.set_module_name_for_quantizer(module=qnn.model)  # add the module name as attribute for each quantizer
        dst_svd_covariances = None
        fat_quant_stats = None
        fat_aigq_cfg = aq_params.get('fat_aigq', {})
        f_sqr_cfg = aq_params.get('f_sqr', {})
        st_budget_fat_cfg = aq_params.get('st_budget_fat', {})
        fat_guided_cfg = aq_params.get('fat_guided', {})
        tla_whiprot_cfg = aq_params.get('tla_whiprot', {})
        need_fat_dynamic_bit_v3_stats = use_weight_quant and wq_params.get('fat_dynamic_bit_v3', {}).get('enable', False)
        need_fat_dynamic_bit_v2_stats = (
            (use_weight_quant and wq_params.get('fat_dynamic_bit_v2', {}).get('enable', False))
            or (use_weight_quant and wq_params.get('fat_channel_probe', {}).get('enable', False))
            or st_budget_fat_cfg.get('enable', False)
        )
        if use_weight_quant and wq_params.get('fat_dynamic_bit_v2', {}).get('enable', False):
            fat_dynamic_bit_v2_cfg = wq_params.fat_dynamic_bit_v2
        elif use_weight_quant and wq_params.get('fat_channel_probe', {}).get('enable', False):
            fat_dynamic_bit_v2_cfg = wq_params.fat_channel_probe
        else:
            fat_dynamic_bit_v2_cfg = st_budget_fat_cfg
        fat_dynamic_bit_v2_score_source = str(
            fat_dynamic_bit_v2_cfg.get('score_source', 'input')
        ).lower() if need_fat_dynamic_bit_v2_stats else 'input'
        defer_fat_dynamic_bit_v2_stats = bool(
            need_fat_dynamic_bit_v2_stats
            and aq_params.smooth_quant.enable
            and (
                fat_dynamic_bit_v2_score_source.startswith('weight')
                or fat_dynamic_bit_v2_score_source in ('output', 'out', 'out_channel', 'out_channels')
            )
        )
        need_fg_bgr_stats = use_weight_quant and wq_params.get('fg_bgr', {}).get('enable', False)
        if fat_guided_cfg.get('enable', False):
            collector = FATGuidedCollector(
                layer_patterns=fat_guided_cfg.get('target_layer_patterns', []),
                max_in_features=fat_guided_cfg.get('max_in_features', None),
                semantic_alpha=fat_guided_cfg.get('semantic_alpha', 0.5),
                protect_ratio=fat_guided_cfg.get('protect_ratio', 0.7),
                pair_ratio=fat_guided_cfg.get('pair_ratio', 0.05),
                num_pairs=fat_guided_cfg.get('num_pairs', None),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting FAT-Guided activation stats")
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            fat_guided_stats = collector.finalize()
            collector.close()
            qnn.set_fat_guided_stats(fat_guided_stats)
            logger.info("Collected FAT-Guided stats for %d layers", len(fat_guided_stats))
        elif f_sqr_cfg.get('enable', False):
            collector = FATAIGQCollector(
                layer_patterns=f_sqr_cfg.get('target_layer_patterns', []),
                max_in_features=f_sqr_cfg.get('max_in_features', None),
                joint_alpha=f_sqr_cfg.get('joint_alpha', 0.5),
                high_percentile=f_sqr_cfg.get('high_percentile', 70.0),
                low_percentile=f_sqr_cfg.get('low_percentile', 30.0),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting F-SQR activation stats")
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            f_sqr_stats = collector.finalize()
            collector.close()
            qnn.set_f_sqr_stats(f_sqr_stats)
            logger.info("Collected F-SQR stats for %d layers", len(f_sqr_stats))
        elif fat_aigq_cfg.get('enable', False):
            collector = FATAIGQCollector(
                layer_patterns=fat_aigq_cfg.get('target_layer_patterns', []),
                max_in_features=fat_aigq_cfg.get('max_in_features', None),
                joint_alpha=fat_aigq_cfg.get('joint_alpha', 0.5),
                high_percentile=fat_aigq_cfg.get('high_percentile', 70.0),
                low_percentile=fat_aigq_cfg.get('low_percentile', 30.0),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting FAT-AIGQ activation stats")
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            fat_aigq_stats = collector.finalize()
            collector.close()
            qnn.set_fat_aigq_stats(fat_aigq_stats)
            logger.info("Collected FAT-AIGQ stats for %d layers", len(fat_aigq_stats))
        elif need_fat_dynamic_bit_v3_stats:
            lowrank_cfg = wq_params.fat_dynamic_bit_v3
            collector = FATDynamicBitV3Collector(
                layer_patterns=lowrank_cfg.get('target_layer_patterns', []),
                max_in_features=lowrank_cfg.get('max_in_features', None),
                joint_alpha=lowrank_cfg.get('joint_alpha', 0.5),
                probe_bits=lowrank_cfg.get('probe_bits', 3),
                target_avg_bit=lowrank_cfg.get('target_avg_bit', 4.0),
                min_bit=lowrank_cfg.get('min_bit', 3),
                max_bit=lowrank_cfg.get('max_bit', 6),
                final_score_alpha=lowrank_cfg.get('final_score_alpha', 0.5),
                smooth_scale_alpha=lowrank_cfg.get('smooth_scale_alpha', 0.5),
                smooth_scale_min=lowrank_cfg.get('smooth_scale_min', 0.25),
                smooth_scale_max=lowrank_cfg.get('smooth_scale_max', 4.0),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting FAT-Dynamic-Bitv3 activation and weight stats")
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            fat_quant_stats = collector.finalize()
            collector.close()
            qnn.set_fat_dynamic_bit_v3_stats(fat_quant_stats)
            logger.info("Collected FAT-Dynamic-Bitv3 stats for %d layers", len(fat_quant_stats))
        elif need_fg_bgr_stats:
            fg_bgr_cfg = wq_params.fg_bgr
            use_fisher_alpha = bool(fg_bgr_cfg.get('use_fisher_alpha', True))
            alpha_by_layer = None
            effective_timesteps = None
            if use_fisher_alpha:
                logger.info("Begin collecting FG-BGR Fisher timestep weights")
                alpha_by_layer, effective_timesteps = collect_fg_bgr_fisher(
                    qnn=qnn,
                    scheduler=scheduler,
                    calib_data_ckpt=calib_data_raw,
                    selected_timesteps=[int(t.item()) for t in torch.unique(calib_ts)],
                    fisher_batch_size=int(fg_bgr_cfg.get('fisher_batch_size', 1)),
                    layer_patterns=fg_bgr_cfg.get('target_layer_patterns', []),
                    max_in_features=fg_bgr_cfg.get('max_in_features', None),
                    tau=float(fg_bgr_cfg.get('fisher_tau', 2.0)),
                )
                logger.info(
                    "Collected FG-BGR Fisher timestep weights for %d layers over %d timesteps",
                    len(alpha_by_layer),
                    len(effective_timesteps),
                )
            collector = FGBGRCollector(
                layer_patterns=fg_bgr_cfg.get('target_layer_patterns', []),
                max_in_features=fg_bgr_cfg.get('max_in_features', None),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting FG-BGR Hessian statistics")
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            fg_bgr_stats = collector.finalize(
                alpha_by_layer=alpha_by_layer,
                selected_timesteps=effective_timesteps,
            )
            collector.close()
            qnn.set_fg_bgr_stats(fg_bgr_stats)
            logger.info("Collected FG-BGR stats for %d layers", len(fg_bgr_stats))
        elif need_fat_dynamic_bit_v2_stats and not defer_fat_dynamic_bit_v2_stats:
            lowrank_cfg = fat_dynamic_bit_v2_cfg
            lowrank_score_source = str(lowrank_cfg.get('score_source', 'input')).lower()
            use_transformed_weight_score = bool(
                lowrank_score_source.startswith('weight')
                or lowrank_score_source in ('output', 'out', 'out_channel', 'out_channels')
            )
            collector = FATDynamicBitV2Collector(
                layer_patterns=lowrank_cfg.get('target_layer_patterns', []),
                max_in_features=lowrank_cfg.get('max_in_features', None),
                joint_alpha=lowrank_cfg.get('joint_alpha', 0.5),
                ablation_mode=lowrank_cfg.get('ablation_mode', 'legacy_joint'),
                beta=lowrank_cfg.get('beta', (0.5, 0.35, 0.15)),
                score_source=lowrank_cfg.get('score_source', 'input'),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting FAT-Dynamic-Bitv2/ST-Budget-FAT activation stats")
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(
                    smooth_quant=use_transformed_weight_score,
                    smooth_quant_running_stat=False,
                )
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            fat_quant_stats = collector.finalize()
            collector.close()
            if use_weight_quant and wq_params.get('fat_dynamic_bit_v2', {}).get('enable', False):
                qnn.set_fat_dynamic_bit_v2_stats(fat_quant_stats)
                logger.info("Collected FAT-Dynamic-Bitv2 stats for %d layers", len(fat_quant_stats))
            if use_weight_quant and wq_params.get('fat_channel_probe', {}).get('enable', False):
                qnn.set_fat_dynamic_bit_v2_stats(fat_quant_stats)
                logger.info("Collected FAT-Channel-Probe stats for %d layers", len(fat_quant_stats))
            if st_budget_fat_cfg.get('enable', False):
                qnn.set_st_budget_fat_stats(fat_quant_stats)
                logger.info("Collected ST-Budget-FAT stats for %d layers", len(fat_quant_stats))
        elif use_weight_quant and (
            wq_params.get('fat_svd', {}).get('enable', False) or
            wq_params.get('fat_quant', {}).get('enable', False) or
            wq_params.get('fat_dynamic_bit', {}).get('enable', False)
        ):
            if wq_params.get('fat_dynamic_bit', {}).get('enable', False):
                lowrank_cfg = wq_params.fat_dynamic_bit
                algo_name = 'FAT-Dynamic-Bit'
            elif wq_params.get('fat_svd', {}).get('enable', False):
                lowrank_cfg = wq_params.fat_svd
                algo_name = 'FAT-SVD'
            else:
                lowrank_cfg = wq_params.fat_quant
                algo_name = 'FAT-Quant'
            collector = FATQuantActivationCollector(
                layer_patterns=lowrank_cfg.get('target_layer_patterns', []),
                max_in_features=lowrank_cfg.get('max_in_features', None),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting %s activation stats", algo_name)
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            fat_quant_stats = collector.finalize()
            collector.close()
            qnn.set_fat_quant_stats(fat_quant_stats)
            logger.info("Collected %s stats for %d layers", algo_name, len(fat_quant_stats))
        elif use_weight_quant and (
            wq_params.get('ta_lrc', {}).get('enable', False) or
            wq_params.get('dst_svd', {}).get('enable', False) or
            wq_params.get('svdquant', {}).get('enable', False)
        ):
            if wq_params.get('ta_lrc', {}).get('enable', False):
                lowrank_cfg = wq_params.ta_lrc
                routing_mode = 'hybrid'
                algo_name = 'TA-LRC'
            elif wq_params.get('dst_svd', {}).get('enable', False):
                lowrank_cfg = wq_params.dst_svd
                routing_mode = 'dst'
                algo_name = 'DST-SVD'
            else:
                lowrank_cfg = wq_params.svdquant
                routing_mode = 'static'
                algo_name = 'SVDQuant'
            collector = DSTSVDCovarianceCollector(
                layer_patterns=lowrank_cfg.get('target_layer_patterns', []),
                max_in_features=lowrank_cfg.get('max_in_features', None),
                routing_mode=routing_mode,
                gamma=lowrank_cfg.get('gamma', 0.0),
            )
            collector.register(qnn.model)
            logger.info("Begin collecting %s covariances", algo_name)
            qnn.set_quant_state(False, False)
            if aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            inds = np.arange(calib_xs.shape[0])
            rounds = int(calib_xs.size(0) / calib_batch_size)
            for i in trange(rounds):
                mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                _ = qnn(
                    calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                    mask=mask_,
                )
            dst_svd_covariances = collector.finalize()
            collector.close()
            qnn.set_dst_svd_covariances(dst_svd_covariances)
            logger.info("Collected %s covariances for %d layers", algo_name, len(dst_svd_covariances))

        if use_weight_quant and wq_params.get('nsaq', {}).get('enable', False):
            stats_path = wq_params.nsaq.get('stats_path', None)
            if stats_path is None:
                raise ValueError('NSAQ is enabled but quant.weight.quantizer.nsaq.stats_path is missing')
            qnn.set_nsaq_stats(stats_path)
        # _ = qnn(calib_xs[:calib_batch_size].cuda(), calib_ts[:calib_batch_size].cuda(), calib_cs[:calib_batch_size].cuda(), **tmp_kwargs)
        
        # for smooth quant
        if aq_params.smooth_quant.enable:
            calib_xs_save = calib_xs
            calib_ts_save = calib_ts
            calib_cs_save = calib_cs
            calib_masks_save = calib_masks
            logger.info("begin to calculate the statistic of activation for smooth quant!")
            # assert aq_params.get('dynamic',False)
            qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=True) # Now we use fp16 to save the statistic of activation
            qnn.set_quant_state(False, False)
            # The following code is the same as activation quantization, to calculate the statistic
            # Need to support different timestep, calib activation respectively, we have to split the time_steps
            ta_sq_cfg = aq_params.smooth_quant.get('ta_sq', {})
            if ta_sq_cfg.get('enable', False):
                raw_available_timestep_ids = []
                for i in range(len(calib_data_raw["ts"])):
                    ts_item = calib_data_raw["ts"][i]
                    if len(ts_item.shape) == 0:
                        ts_item = ts_item[None]
                    raw_available_timestep_ids.append(int(ts_item[0].item()))

                selected_topk = ta_sq_cfg.get('topk', config.calib_data.n_steps)
                if selected_topk is None:
                    selected_topk = config.calib_data.n_steps
                ta_sq_cfg = OmegaConf.create(OmegaConf.to_container(ta_sq_cfg, resolve=True))
                ta_sq_cfg["topk"] = int(selected_topk)
                ta_sq_cfg["top_ratio"] = None

                selected_timestep_ids, ta_sq_meta = resolve_ta_sq_timesteps(raw_available_timestep_ids, ta_sq_cfg)
                calib_xs, calib_ts, calib_cs, calib_masks = build_calib_data_from_selected_timesteps(
                    sample_data=calib_data_raw,
                    selected_timesteps=selected_timestep_ids,
                    num_samples=config.calib_data.n_samples,
                    model_type=config.model.model_type,
                )
                calib_n_samples = config.calib_data.n_samples * 2
                calib_ts = calib_ts.reshape([-1, calib_n_samples])
                calib_n_steps = calib_ts.shape[0]
                calib_xs = calib_xs.reshape([calib_n_steps, calib_n_samples] + list(calib_xs.shape[1:]))
                calib_cs = calib_cs.reshape([calib_n_steps, calib_n_samples] + list(calib_cs.shape[1:]))
                calib_masks = calib_masks.reshape([calib_n_steps, calib_n_samples] + list(calib_masks.shape[1:]))

                ta_sq_meta["mode"] = "smooth_quant_activation_stat"
                ta_sq_meta["num_total_timesteps"] = len(raw_available_timestep_ids)
                ta_sq_meta["num_selected_timesteps"] = len(selected_timestep_ids)
                ta_sq_meta["selection_ratio_in_calib"] = len(selected_timestep_ids) / max(len(raw_available_timestep_ids), 1)
                ta_sq_save_path = os.path.join(outpath, "ta_sq_selected_timesteps.json")
                with open(ta_sq_save_path, "w", encoding="utf-8") as f:
                    json.dump(ta_sq_meta, f, indent=2, ensure_ascii=False)
                logger.info(
                    "TA-SQ selected %d/%d candidate timesteps for SmoothQuant statistics: %s",
                    len(selected_timestep_ids),
                    len(raw_available_timestep_ids),
                    selected_timestep_ids,
                )
                logger.info("Saved TA-SQ timestep selection to %s", ta_sq_save_path)
            else:
                calib_n_samples = config.calib_data.n_samples*2
                calib_ts = calib_ts.reshape([-1,calib_n_samples])
                calib_n_steps = calib_ts.shape[0]
                calib_xs = calib_xs.reshape([calib_n_steps,calib_n_samples]+list(calib_xs.shape[1:])) # split the 1st dim (batch) into 2
                calib_cs = calib_cs.reshape([calib_n_steps,calib_n_samples]+list(calib_cs.shape[1:]))
                calib_masks = calib_masks.reshape([calib_n_steps,calib_n_samples]+list(calib_masks.shape[1:]))

            inds = np.arange(calib_xs.shape[1])
            np.random.shuffle(inds)
            step_batch_size = min(int(calib_batch_size), int(calib_xs.size(1)))
            rounds = max((int(calib_xs.size(1)) + step_batch_size - 1) // step_batch_size, 1)

            for i_ts in trange(calib_n_steps):
                assert torch.all(calib_ts[i_ts,:] == calib_ts[i_ts,0])  # ts have the same timestepe_id
                # qnn.set_timestep_for_quantizer(calib_ts[i_ts,0].item())
                for i in range(rounds):
                    cur_slice = inds[i * step_batch_size:(i + 1) * step_batch_size]
                    if len(cur_slice) == 0:
                        continue
                    if config.model.model_type == "opensora":
                        _ = qnn(\
                            calib_xs[i_ts, cur_slice,:].cuda(),\
                            calib_ts[i_ts, cur_slice].cuda(),\
                            calib_cs[i_ts, cur_slice,:].cuda(),\
                            mask=calib_masks[i_ts, cur_slice,:].cuda(),\
                        )
                    else:
                        raise NotImplementedError

            # assert aq_params.get('dynamic',False)
            qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False) # Now we use fp16 to save the statistic of activation
            qnn.set_layer_smooth_quant(model=qnn, module_name_list=fp_layer_list, smooth_quant=False, smooth_quant_running_stat=False)
            calib_xs = calib_xs_save
            calib_ts = calib_ts_save
            calib_cs = calib_cs_save
            calib_masks = calib_masks_save

            if defer_fat_dynamic_bit_v2_stats:
                lowrank_cfg = fat_dynamic_bit_v2_cfg
                lowrank_score_source = str(lowrank_cfg.get('score_source', 'input')).lower()
                use_transformed_weight_score = bool(
                    lowrank_score_source.startswith('weight')
                    or lowrank_score_source in ('output', 'out', 'out_channel', 'out_channels')
                )
                collector = FATDynamicBitV2Collector(
                    layer_patterns=lowrank_cfg.get('target_layer_patterns', []),
                    max_in_features=lowrank_cfg.get('max_in_features', None),
                    joint_alpha=lowrank_cfg.get('joint_alpha', 0.5),
                    ablation_mode=lowrank_cfg.get('ablation_mode', 'legacy_joint'),
                    beta=lowrank_cfg.get('beta', (0.5, 0.35, 0.15)),
                    score_source=lowrank_cfg.get('score_source', 'input'),
                )
                collector.register(qnn.model)
                logger.info("Begin collecting FAT-Dynamic-Bitv2/ST-Budget-FAT activation stats")
                qnn.set_quant_state(False, False)
                if aq_params.smooth_quant.enable:
                    qnn.set_smooth_quant(
                        smooth_quant=use_transformed_weight_score,
                        smooth_quant_running_stat=False,
                    )
                inds = np.arange(calib_xs.shape[0])
                rounds = int(calib_xs.size(0) / calib_batch_size)
                for i in trange(rounds):
                    mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                    _ = qnn(
                        calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        mask=mask_,
                    )
                fat_quant_stats = collector.finalize()
                collector.close()
                if use_weight_quant and wq_params.get('fat_dynamic_bit_v2', {}).get('enable', False):
                    qnn.set_fat_dynamic_bit_v2_stats(fat_quant_stats)
                    logger.info("Collected FAT-Dynamic-Bitv2 stats for %d layers", len(fat_quant_stats))
                if use_weight_quant and wq_params.get('fat_channel_probe', {}).get('enable', False):
                    qnn.set_fat_dynamic_bit_v2_stats(fat_quant_stats)
                    logger.info("Collected FAT-Channel-Probe stats for %d layers", len(fat_quant_stats))
                if st_budget_fat_cfg.get('enable', False):
                    qnn.set_st_budget_fat_stats(fat_quant_stats)
                    logger.info("Collected ST-Budget-FAT stats for %d layers", len(fat_quant_stats))

            sq_redit_cfg = aq_params.get('sq_redit_q', {})
            if sq_redit_cfg.get('enable', False):
                collector = SQReDiTQCollector(
                    k_interval=sq_redit_cfg.get('k_interval', 4),
                    bits_key=sq_redit_cfg.get('bits_key', 6),
                    bits_res=sq_redit_cfg.get('bits_res', 3),
                )
                collector.register(qnn.model)
                logger.info("Begin collecting SQ-ReDiT-Q activation stats")
                qnn.set_quant_state(False, False)
                inds = np.arange(calib_xs.shape[0])
                rounds = int(calib_xs.size(0) / calib_batch_size)
                for i in trange(rounds):
                    mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                    _ = qnn(
                        calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        mask=mask_,
                    )
                sq_redit_stats = collector.finalize()
                collector.close()
                qnn.set_sq_redit_q_stats(sq_redit_stats)
                logger.info("Collected SQ-ReDiT-Q stats for %d layers", len(sq_redit_stats))

            if tla_whiprot_cfg.get('enable', False):
                logger.info("Begin collecting TLA-WhipRot Fisher weights")
                alpha_by_layer, tla_timesteps = collect_tla_whiprot_fisher(
                    qnn=qnn,
                    scheduler=scheduler,
                    calib_data_ckpt=calib_data_raw,
                    selected_timesteps=[int(t.item()) for t in torch.unique(calib_ts)],
                    fisher_batch_size=int(tla_whiprot_cfg.get('fisher_batch_size', 1)),
                    layer_patterns=tla_whiprot_cfg.get('target_layer_patterns', []),
                    max_in_features=tla_whiprot_cfg.get('max_in_features', None),
                    tau=tla_whiprot_cfg.get('tau', 2.0),
                )
                logger.info("Collected TLA-WhipRot Fisher weights for %d layers over %d timesteps", len(alpha_by_layer), len(tla_timesteps))

                collector = TLAWhipRotActivationCollector(
                    layer_patterns=tla_whiprot_cfg.get('target_layer_patterns', []),
                    max_in_features=tla_whiprot_cfg.get('max_in_features', None),
                    max_tokens_per_step=tla_whiprot_cfg.get('max_tokens_per_step', 4096),
                )
                collector.register(qnn.model)
                logger.info("Begin collecting TLA-WhipRot activation cache")
                qnn.set_quant_state(False, False)
                qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
                inds = np.arange(calib_xs.shape[0])
                rounds = int(calib_xs.size(0) / calib_batch_size)
                for i in trange(rounds):
                    mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                    _ = qnn(
                        calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                        mask=mask_,
                    )
                activation_cache = collector.finalize()
                collector.close()
                logger.info("Collected TLA-WhipRot activation cache for %d layers", len(activation_cache))

                with torch.enable_grad():
                    tla_stats = optimize_tla_whiprot_rotations(
                        qnn=qnn,
                        activation_cache=activation_cache,
                        alpha_by_layer=alpha_by_layer,
                        timesteps=tla_timesteps,
                        init_mode=tla_whiprot_cfg.get('init_mode', 'hadamard'),
                        epochs=tla_whiprot_cfg.get('epochs', 20),
                        lr=tla_whiprot_cfg.get('lr', 1e-3),
                        optimizer_name=tla_whiprot_cfg.get('optim', 'adam'),
                    )
                qnn.set_tla_whiprot_stats(tla_stats)
                logger.info("Optimized and assigned TLA-WhipRot rotations for %d layers", len(tla_stats))

        def _select_homogeneous_timestep_batch(xs, ts, cs, masks, batch_size):
            if not isinstance(ts, torch.Tensor) or ts.numel() == 0:
                return xs[:batch_size], ts[:batch_size], cs[:batch_size], masks[:batch_size]
            flat_ts = ts.reshape(-1)
            first_t = flat_ts[0]
            same_t_idx = torch.nonzero(flat_ts == first_t, as_tuple=False).reshape(-1)
            if same_t_idx.numel() >= batch_size:
                sel = same_t_idx[:batch_size]
                return xs[sel], ts[sel], cs[sel], masks[sel]
            return xs[:batch_size], ts[:batch_size], cs[:batch_size], masks[:batch_size]

        # --- the weight quantization -----
        # enable part quantization
        if opt.part_quant:
            qnn.set_layer_quant(model=qnn, module_name_list=quant_layer_list, quant_level='per_layer', weight_quant=True, act_quant=False, prefix="")
        elif opt.part_fp:
            qnn.set_quant_state(True, False)
            qnn.set_layer_quant(model=qnn, module_name_list=fp_layer_list, quant_level='per_layer', weight_quant=False, act_quant=False, prefix="")
        else:
            qnn.set_quant_state(True, False) # enable weight quantization, disable act quantization

        # For smooth quant with multiple timerange, should save many weights
        init_xs, init_ts, init_cs, init_masks = _select_homogeneous_timestep_batch(
            calib_xs, calib_ts, calib_cs, calib_masks, calib_batch_size
        )
        if isinstance(init_ts, torch.Tensor) and init_ts.numel() > 0:
            init_t0 = int(init_ts.reshape(-1)[0].item())
            init_ts = init_ts.clone().fill_(init_t0)
            logger.info(
                "Use homogeneous timestep batch for quant weight initialization: timestep=%d batch=%d",
                init_t0,
                int(init_ts.numel()),
            )
        init_kwargs = dict(tmp_kwargs)
        if calib_masks is not None:
            init_kwargs["mask"] = init_masks[::2].cuda()

        if aq_params.smooth_quant.enable:
            if aq_params.smooth_quant.get('timerange', None) is not None:
                l_range_start = [cur_timerange[0] for cur_timerange in aq_params.smooth_quant.timerange]
                for range_start in l_range_start:
                    # run calib for each
                    _ = qnn(init_xs.cuda(),\
                            init_ts.clone().fill_(range_start).cuda(),\
                            init_cs.cuda(),\
                            **init_kwargs
                            )

            else:
                _ = qnn(init_xs.cuda(), init_ts.cuda(), init_cs.cuda(), **init_kwargs)
        else:
            _ = qnn(init_xs.cuda(), init_ts.cuda(), init_cs.cuda(), **init_kwargs)
        logger.info("weight initialization done!")
        qnn.set_quant_init_done('weight')
        torch.cuda.empty_cache()

        if hasattr(qnn.model, "blocks"):
            for i, block in enumerate(qnn.model.blocks):
                setattr(block, "module_name", f"model.blocks.{i}")

        tslwc_cfg = config.quant.weight.get('tslwc', None)
        lwc_cfg = wq_params.get('lwc', {})
        weight_opt_cfg = config.quant.weight.get("optimization", None)
        lwc_enabled = bool(lwc_cfg.get('enable', False) if not isinstance(lwc_cfg, bool) else lwc_cfg)
        tslwc_enabled = bool(tslwc_cfg.get('enable', False)) if tslwc_cfg is not None else False
        include_act_quant_in_weight_recon = bool(
            weight_opt_cfg.get("include_act_quant_in_reconstruction", False) if weight_opt_cfg is not None else False
        )
        if tslwc_cfg is not None and weight_opt_cfg is not None:
            if tslwc_cfg.get("max_blocks", None) is None and weight_opt_cfg.get("max_blocks", None) is not None:
                config.quant.weight.tslwc.max_blocks = int(weight_opt_cfg.max_blocks)

        if use_weight_quant and lwc_enabled:
            if tslwc_cfg is not None:
                config.quant.weight.tslwc.alpha_t = None
                config.quant.weight.tslwc.alpha_t_per_block = {}
                config.quant.weight.tslwc.alpha_t_per_layer = {}

            if include_act_quant_in_weight_recon:
                if aq_params.get('dynamic', False):
                    qnn.set_quant_init_done('activation')
                    logger.info(
                        "Enable activation quantization during weight reconstruction with dynamic act quantizer"
                    )
                else:
                    raise RuntimeError(
                        "include_act_quant_in_reconstruction=True currently requires "
                        "quant.activation.quantizer.dynamic=True, because static activation "
                        "quantizer params are calibrated only after weight reconstruction."
                    )

            if tslwc_enabled:
                tslwc_save_path = tslwc_cfg.get("alpha_t_path", None)
                if tslwc_save_path in (None, "", "None"):
                    tslwc_save_path = os.path.join(outpath, "tslwc_alpha_t.json")
                reuse_alpha_t = bool(tslwc_cfg.get("reuse_alpha_t", True))
                use_fisher_alpha = bool(tslwc_cfg.get("use_fisher_alpha", True))
                logger.info(
                    "TSLWC alpha config: use_fisher_alpha=%s | reconstruction_mode=%s | reuse_alpha_t=%s | alpha_t_path=%s",
                    use_fisher_alpha,
                    str(tslwc_cfg.get("reconstruction_mode", "block")).lower(),
                    reuse_alpha_t,
                    tslwc_save_path,
                )
                if reuse_alpha_t and os.path.exists(tslwc_save_path):
                    logger.info("Reuse cached TSLWC timestep weights from %s", tslwc_save_path)
                    tslwc_payload = load_tslwc_alpha_t(tslwc_save_path)
                    if (
                        str(tslwc_cfg.get("reconstruction_mode", "block")).lower() == "layer"
                        and not tslwc_payload.get("per_layer")
                    ):
                        logger.info(
                            "Cached TSLWC weights at %s do not contain per-layer alpha_t; recompute layer-wise weights.",
                            tslwc_save_path,
                        )
                        if use_fisher_alpha:
                            logger.info("TSLWC alpha backend selected: fisher")
                            tslwc_payload = compute_tslwc_alpha_t_fisher(
                                qnn=qnn,
                                scheduler=scheduler,
                                calib_data_ckpt=calib_data_raw,
                                selected_timesteps=[int(t.item()) for t in torch.unique(calib_ts)],
                                tslwc_cfg=tslwc_cfg,
                                logger=logger,
                            )
                        else:
                            logger.info("TSLWC alpha backend selected: reconstruction")
                            tslwc_payload = compute_tslwc_alpha_t(
                                qnn=qnn,
                                calib_xs=calib_xs,
                                calib_ts=calib_ts,
                                calib_cs=calib_cs,
                                calib_masks=calib_masks,
                                calib_batch_size=calib_batch_size,
                                tslwc_cfg=tslwc_cfg,
                                logger=logger,
                            )
                        with open(tslwc_save_path, "w", encoding="utf-8") as f:
                            json.dump(tslwc_payload, f, indent=2, ensure_ascii=False)
                        logger.info("Saved recomputed layer-wise TSLWC timestep weights to %s", tslwc_save_path)
                else:
                    logger.info("Begin computing TSLWC timestep weights")
                    if use_fisher_alpha:
                        logger.info("TSLWC alpha backend selected: fisher")
                        tslwc_payload = compute_tslwc_alpha_t_fisher(
                            qnn=qnn,
                            scheduler=scheduler,
                            calib_data_ckpt=calib_data_raw,
                            selected_timesteps=[int(t.item()) for t in torch.unique(calib_ts)],
                            tslwc_cfg=tslwc_cfg,
                            logger=logger,
                        )
                    else:
                        logger.info("TSLWC alpha backend selected: reconstruction")
                        tslwc_payload = compute_tslwc_alpha_t(
                            qnn=qnn,
                            calib_xs=calib_xs,
                            calib_ts=calib_ts,
                            calib_cs=calib_cs,
                            calib_masks=calib_masks,
                            calib_batch_size=calib_batch_size,
                            tslwc_cfg=tslwc_cfg,
                            logger=logger,
                        )
                    with open(tslwc_save_path, "w", encoding="utf-8") as f:
                        json.dump(tslwc_payload, f, indent=2, ensure_ascii=False)
                    logger.info("Saved TSLWC timestep weights to %s", tslwc_save_path)
                config.quant.weight.tslwc.alpha_t = tslwc_payload["alpha_t"]
                config.quant.weight.tslwc.alpha_t_per_block = tslwc_payload.get("per_block", {})
                config.quant.weight.tslwc.alpha_t_per_layer = tslwc_payload.get("per_layer", {})

            with torch.enable_grad():
                qnn.train()
                qnn.set_quant_state(True, include_act_quant_in_weight_recon)
                param_types = list(config.quant.weight.optimization.params.keys())
                logger.info(
                    "Weight reconstruction quant state: weight_quant=True | act_quant=%s",
                    include_act_quant_in_weight_recon,
                )
                recon_granularity = "layer-wise" if getattr(config.model, "model_type", None) == "opensora" else "block-wise"
                if tslwc_enabled:
                    logger.info("Begin TSLWC %s reconstruction with params %s", recon_granularity, param_types)
                else:
                    logger.info("Begin LWC %s reconstruction with params %s", recon_granularity, param_types)
                model_reconstruction(qnn, qnn, calib_data, config, param_types, opt_target='weight')
                qnn.eval()
            if tslwc_enabled:
                logger.info("Finished TSLWC %s reconstruction", recon_granularity)
            else:
                logger.info("Finished LWC %s reconstruction", recon_granularity)

        # --- the activation quantization -----
        # by default, use the running_mean of calibration data to determine activation quant params
        if opt.part_quant:
            qnn.set_layer_quant(model=qnn, module_name_list=quant_layer_list, quant_level='per_layer', weight_quant=True, act_quant=True, prefix="")
        elif opt.part_fp:
            qnn.set_quant_state(True, True)
            qnn.set_layer_quant(model=qnn, module_name_list=fp_layer_list, quant_level='per_layer', weight_quant=False, act_quant=False, prefix="")
        else:
            qnn.set_quant_state(True, True) # quantize activation with fixed quantized weight
        logger.info('Running stat for activation quantization')


        if aq_params.get('dynamic',False):
            logger.info('Adopting dynamic quant params, skip calculating fixed quant params')
        else:
            if not config.get('timestep_wise', False):
                # Normal activation calibration, walk through all calib data
                inds = np.arange(calib_xs.shape[0])
                # np.random.shuffle(inds)  # ERROR: using shuffle would make it mixed
                rounds = int(calib_xs.size(0) / calib_batch_size)

                for i in trange(rounds):
                    mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                    if config.model.model_type == "opensora":
                        _ = qnn(calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                            calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                            calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                            mask=mask_,  # INFO: original opensora model takes in 2*bs conds(y) and bs mask
                            # shape: [B, timestep, N_token], the mask are the same across timesteps, so using the 
                        )
                    else:
                        raise NotImplementedError
            else:
                # Need to support different timestep, calib activation respectively, we have to split the time_steps
                calib_n_samples = config.calib_data.n_samples*2
                calib_ts = calib_ts.reshape([-1,calib_n_samples])
                # INFO: when the calib_n_samples is smaller than calib data timestep size
                # e.g., 100 / 1000, the result would be [100,10] -> [990,...x10],[980,...,x10]
                calib_n_steps = calib_ts.shape[0]
                calib_xs = calib_xs.reshape([calib_n_steps,calib_n_samples]+list(calib_xs.shape[1:])) # split the 1st dim (batch) into 2
                calib_cs = calib_cs.reshape([calib_n_steps,calib_n_samples]+list(calib_cs.shape[1:]))
                calib_masks = calib_masks.reshape([calib_n_steps,calib_n_samples]+list(calib_masks.shape[1:]))

                inds = np.arange(calib_xs.shape[1])
                np.random.shuffle(inds)
                step_batch_size = min(int(calib_batch_size), int(calib_xs.size(1)))
                rounds = max((int(calib_xs.size(1)) + step_batch_size - 1) // step_batch_size, 1)

                for i_ts in trange(calib_n_steps):
                    assert torch.all(calib_ts[i_ts,:] == calib_ts[i_ts,0])  # ts have the same timestepe_id
                    qnn.set_timestep_for_quantizer(calib_ts[i_ts,0].item())
                    for i in range(rounds):
                        cur_slice = inds[i * step_batch_size:(i + 1) * step_batch_size]
                        if len(cur_slice) == 0:
                            continue
                        if config.model.model_type == "opensora":
                            _ = qnn(\
                                    calib_xs[i_ts, cur_slice,:].cuda(),\
                                    calib_ts[i_ts, cur_slice].cuda(),\
                                    calib_cs[i_ts, cur_slice,:].cuda(),\
                                    mask=calib_masks[i_ts, cur_slice,:].cuda(),\
                            )
                        else:
                            raise NotImplementedError

                # INFO: re-fill the 1000 timesteps quant params if timestep-wise 
                if config.get('timestep_wise', False):
                    qnn.repeat_timestep_wise_quant_params(calib_ts)

        qnn.set_quant_init_done('activation')
        logger.info("activation initialization done!")
        torch.cuda.empty_cache()

    # ----------------------- get the quant params (training opt), using the calibration data -------------------------------------
    # import ipdb; ipdb.set_trace()
    # weight_optimization = False
    # if config.quant.weight.optimization is not None:
        # if config.quant.weight.optimization.params is not None:
            # weight_optimization = True
    # act_optimization = False
    # if config.quant.activation.optimization is not None:
        # if config.quant.activation.optimization.params is not None:
            # act_optimization = True
    # use_optimization = any([weight_optimization, act_optimization])

    # if not use_optimization:  no need for optimization-based quantization
        # pass
    # else:
        # INFO: get the quant parameters
        # qnn.train()  setup the train_mode
        # opt_d = {}
        # if weight_optimization:
            # opt_d['weight'] = getattr(config.quant,'weight').optimization.params.keys()
        # else:
            # opt_d['weight'] = None
        # if act_optimization:
            # opt_d['activation'] = getattr(config.quant,'activation').optimization.params.keys()
        # else:
            # opt_d['activation'] = None
        # qnn.replace_quant_buffer_with_parameter(opt_d)

        # if config.quant.weight.optimization.joint_weight_act_opt:  INFO: optimize all quant params together
            # assert weight_optimization and act_optimization
            # qnn.set_quant_state(True, True)
            # opt_target = 'weight_and_activation'
            # param_types = {
                    # 'weight': list(config.quant.weight.optimization.params.keys()),
                    # 'activation': list(config.quant.activation.optimization.params.keys())
                    # }
            # if 'alpha' in param_types['weight']:
                # assert config.quant.weight.quantizer.round_mode == 'learned_hard_sigmoid'  check adaround stat
            # if 'alpha' in param_types['activation']:
                # assert config.quant.activation.quantizer.round_mode == 'learned_hard_sigmoid'  check adaround stat
            # model_reconstruction(qnn,qnn,calib_data,config,param_types,opt_target)
            # logger.info("Finished optimizing param {} for layer's {}, saving temporary checkpoint...".format(param_types,opt_target))
            # torch.save(qnn.get_quant_params_dict(), os.path.join(outpath, "ckpt.pth"))

        # else:  INFO: sequantially quantize weight and activation quant params

            # --- the weight quantization (with optimization) -----
            # if not weight_optimization:
                # logger.info("No quant parmas, skip optimizing weight quant parameters")
            # else:
                # qnn.set_quant_state(True, False)  use FP activation
                # opt_target = 'weight'
                # --- unpack the config ----
                # param_types = list(config.quant.weight.optimization.params.keys())
                # if 'alpha' in param_types:
                    # assert config.quant.weight.quantizer.round_mode == 'learned_hard_sigmoid'  check adaround stat
                # INFO: recursive iter through all quantizers, for weight/act quantizer, optimize the delta & alpha (if any) together
                # model_reconstruction(qnn,qnn,calib_data,config,param_types,opt_target)  DEBUG_ONLY
                # logger.info("Finished optimizing param {} for layer's {}, saving temporary checkpoint...".format(param_types, opt_target))
                # torch.save(qnn.get_quant_params_dict(), os.path.join(outpath, "ckpt.pth"))

            # --- the activation quantization (with optimization) -----
            # if not act_optimization:
                # logger.info("No quant parmas, skip optimizing activation quant parameters")
            # else:
                # qnn.set_quant_state(True, True)  use FP activation
                # opt_target = 'activation'
                # --- unpack the config ----
                # param_types = list(config.quant.activation.optimization.params.keys())
                # if 'alpha' in param_types:
                    # assert config.quant.weight.quantizer.round_mode == 'learned_hard_sigmoid'  check adaround stat
                # INFO: recursive iter through all quantizers, for weight/act quantizer, optimize the delta & alpha (if any) together
                # model_reconstruction(qnn,qnn,calib_data,config,param_types,opt_target)  DEBUG_ONLY
                # logger.info("Finished optimizing param {} for layer's {}, saving temporary checkpoint...".format(param_types, opt_target))
                # torch.save(qnn.get_quant_params_dict(), os.path.join(outpath, "ckpt.pth"))

        # qnn.replace_quant_parameter_with_buffers(opt_d)  replace back to buffer for saving



    # save the quant params
    logger.info("Saving calibrated quantized DiT model")
    log_lwc_param_update_summary(qnn, logger, init_value=4.0)
    quant_params_dict = qnn.get_quant_params_dict()
    torch.save(quant_params_dict, os.path.join(outpath, "ckpt.pth"))
    fat_dynamic_bit_v2_stats = getattr(qnn, "_fat_dynamic_bit_v2_stats_cache", None)
    if fat_dynamic_bit_v2_stats:
        fat_dynamic_bit_v2_stats_path = os.path.join(outpath, "fat_dynamic_bit_v2_stats.pth")
        torch.save(fat_dynamic_bit_v2_stats, fat_dynamic_bit_v2_stats_path)
        logger.info(
            "Saved FAT-Dynamic-Bitv2 stats for %d layers to %s",
            len(fat_dynamic_bit_v2_stats),
            fat_dynamic_bit_v2_stats_path,
        )
    save_meg_bs_stats(qnn, outpath, logger)

if __name__ == "__main__":
    main()
