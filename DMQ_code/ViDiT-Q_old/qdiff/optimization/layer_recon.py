import torch
# import linklink as link
import logging
from collections.abc import Mapping
import re
from tqdm import tqdm
from qdiff.quantizer.base_quantizer import lp_loss
from qdiff.models.quant_layer import QuantLayer
from qdiff.models.quant_model import QuantModel
from qdiff.quantizer.base_quantizer import StraightThrough
# from qdiff.quantizer.adaptive_rounding import AdaRoundQuantizer
from qdiff.utils import (
    save_grad_data,
    save_in_out_data,
    save_block_input_data,
    save_in_out_data_from_block_cache,
    save_in_out_data_from_block_cache_multi,
    get_layer_in_out_from_block_cache_batch,
    LossFunction,
)

import time

logger = logging.getLogger(__name__)


_OPENSORA_BLOCK_CACHE_KEY = None
_OPENSORA_BLOCK_CACHE = {}
_OPENSORA_SUBLAYER_CACHE_KEY = None
_OPENSORA_SUBLAYER_CACHE = {}
_HYBRID_CACHE_TAG = "__hybrid_cache__"


def _get_tslwc_cfg(config):
    return getattr(getattr(config.quant, "weight", None), "tslwc", None)


def _use_tslwc_group_timestep_loss(config):
    tslwc_cfg = _get_tslwc_cfg(config)
    if tslwc_cfg is None or not bool(tslwc_cfg.get("enable", False)):
        return False
    return bool(tslwc_cfg.get("group_timestep_loss", True))


def _get_cache_policy(config, cache_kind: str):
    tslwc_cfg = _get_tslwc_cfg(config)
    defaults = {
        "block_input": {
            "device_key": "block_input_cache_device",
            "device": "cuda",
            "bytes_key": "max_block_input_cache_bytes",
            "bytes": 12 * 1024 ** 3,
        },
        "layer": {
            "device_key": "layer_cache_device",
            "device": "cuda",
            "bytes_key": "max_layer_cache_bytes",
            "bytes": 16 * 1024 ** 3,
        },
        "subgroup": {
            "device_key": "subgroup_cache_device",
            "device": "cuda",
            "bytes_key": "max_shared_group_cache_bytes",
            "bytes": 36 * 1024 ** 3,
        },
    }
    if cache_kind not in defaults:
        raise KeyError(f"Unknown cache policy kind: {cache_kind}")
    policy = defaults[cache_kind]
    if tslwc_cfg is None:
        return {
            "device": policy["device"],
            "max_bytes": policy["bytes"],
            "gpu_margin_bytes": 6 * 1024 ** 3,
        }
    return {
        "device": str(tslwc_cfg.get(policy["device_key"], policy["device"])).lower(),
        "max_bytes": int(tslwc_cfg.get(policy["bytes_key"], policy["bytes"])),
        "gpu_margin_bytes": int(tslwc_cfg.get("gpu_cache_margin_bytes", 6 * 1024 ** 3)),
    }


def _get_model_runtime_device(model: QuantModel):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return model.device if isinstance(model.device, torch.device) else torch.device(model.device)


def _normalize_opensora_block_name(layer_name):
    if layer_name is None:
        return None
    match = re.search(r"(?:^|\.)blocks\.(\d+)\.", str(layer_name))
    if match is None:
        return None
    return f"model.blocks.{int(match.group(1))}"


def _opensora_attn_group_name(layer_name):
    if layer_name is None:
        return None
    layer_name = str(layer_name)
    if layer_name.endswith(".weight_quantizer"):
        layer_name = layer_name[: -len(".weight_quantizer")]
    if layer_name.endswith(".weight_quantizer_0"):
        layer_name = layer_name[: -len(".weight_quantizer_0")]
    if not any(layer_name.endswith(suffix) for suffix in [".attn.q", ".attn.k", ".attn.v", ".attn.proj"]):
        return None
    return layer_name.rsplit(".", 1)[0]


def _normalize_opensora_subgroup_name(layer_name):
    if layer_name is None:
        return None
    layer_name = str(layer_name)
    if layer_name.endswith(".weight_quantizer"):
        layer_name = layer_name[: -len(".weight_quantizer")]
    if layer_name.endswith(".weight_quantizer_0"):
        layer_name = layer_name[: -len(".weight_quantizer_0")]

    subgroup_suffixes = [
        ".attn.q",
        ".attn.k",
        ".attn.v",
        ".attn.proj",
        ".cross_attn.q_linear",
        ".cross_attn.kv_linear",
        ".cross_attn.proj",
        ".mlp.fc1",
        ".mlp.fc2",
        ".attn_temp.q",
        ".attn_temp.k",
        ".attn_temp.v",
        ".attn_temp.proj",
    ]
    for suffix in subgroup_suffixes:
        if layer_name.endswith(suffix):
            return layer_name[: -len(suffix)] + suffix.rsplit(".", 1)[0]
    return None


def _collect_opensora_block_module(model: QuantModel, block_name: str):
    for module in model.modules():
        if getattr(module, "module_name", None) == block_name:
            return module
    return None


def _clear_opensora_shared_caches():
    global _OPENSORA_BLOCK_CACHE_KEY, _OPENSORA_BLOCK_CACHE
    global _OPENSORA_SUBLAYER_CACHE_KEY, _OPENSORA_SUBLAYER_CACHE
    _OPENSORA_BLOCK_CACHE_KEY = None
    _OPENSORA_BLOCK_CACHE = {}
    _OPENSORA_SUBLAYER_CACHE_KEY = None
    _OPENSORA_SUBLAYER_CACHE = {}


def _is_hybrid_cached_obj(obj):
    return isinstance(obj, Mapping) and bool(obj.get(_HYBRID_CACHE_TAG, False))


def clear_opensora_shared_caches():
    _clear_opensora_shared_caches()


def _get_opensora_target_keywords(config):
    tslwc_cfg = getattr(getattr(config.quant, "weight", None), "tslwc", None)
    if tslwc_cfg is None:
        return ["mlp.fc1", "mlp.fc2"]
    return tslwc_cfg.get("target_layer_keywords", ["mlp.fc1", "mlp.fc2"])


def _match_module_keywords(module_name: str, target_keywords):
    module_parts = str(module_name).split(".")
    if module_parts and module_parts[-1] in {
        "weight_quantizer",
        "weight_quantizer_0",
        "act_quantizer",
        "act_quantizer_0",
    }:
        module_parts = module_parts[:-1]
    for keyword in target_keywords:
        keyword_parts = str(keyword).split(".")
        if len(keyword_parts) > len(module_parts):
            continue
        if module_parts[-len(keyword_parts):] == keyword_parts:
            return True
    return False


def _collect_opensora_subgroup_layers(block_module, subgroup_name: str, config):
    target_keywords = _get_opensora_target_keywords(config)
    subgroup_layers = []
    for child in block_module.modules():
        if not isinstance(child, QuantLayer):
            continue
        module_name = getattr(getattr(child, "weight_quantizer", None), "module_name", getattr(child, "module_name", None))
        if module_name is None:
            continue
        if not str(module_name).startswith(subgroup_name + "."):
            continue
        if not _match_module_keywords(module_name, target_keywords):
            continue
        if "kv_linear" in str(module_name):
            continue
        subgroup_layers.append(child)
    subgroup_layers.sort(
        key=lambda layer_module: getattr(
            getattr(layer_module, "weight_quantizer", None),
            "module_name",
            getattr(layer_module, "module_name", ""),
        )
    )
    return subgroup_layers


def _get_shared_opensora_block_cache(model, layer, calib_data, config):
    global _OPENSORA_BLOCK_CACHE_KEY, _OPENSORA_BLOCK_CACHE
    layer_name = getattr(layer, "module_name", None)
    if layer_name is None:
        layer_name = getattr(getattr(layer, "weight_quantizer", None), "module_name", None)
    block_name = _normalize_opensora_block_name(layer_name)
    if block_name is None:
        return None
    if _OPENSORA_BLOCK_CACHE_KEY != block_name:
        _OPENSORA_BLOCK_CACHE_KEY = None
        _OPENSORA_BLOCK_CACHE = {}
        block_module = _collect_opensora_block_module(model, block_name)
        if block_module is None:
            return None
        logger.info(
            "Build shared OpenSora block-input cache for %s",
            block_name,
        )
        cached_batches = save_block_input_data(model, block_module, calib_data, config, model_type='opensora')
        estimated_bytes = _estimate_block_cached_batches_bytes(cached_batches)
        cache_device = _resolve_cache_target_device(
            _get_model_runtime_device(model),
            config,
            "block_input",
            estimated_bytes,
            f"OpenSora block-input cache {block_name}",
        )
        if cache_device.type == "cuda":
            cached_batches = _move_block_cached_batches_to_device(cached_batches, cache_device)
        _OPENSORA_BLOCK_CACHE = {
            "block_name": block_name,
            "block_module": block_module,
            "cached_batches": cached_batches,
            "cache_device": cache_device,
        }
        _OPENSORA_BLOCK_CACHE_KEY = block_name
        logger.info(
            "Shared OpenSora block-input cache ready for %s with %d batches on %s",
            block_name,
            len(_OPENSORA_BLOCK_CACHE["cached_batches"]),
            str(cache_device),
        )
    logger.info(
        "Shared OpenSora block-input cache hit for %s via %s",
        layer_name,
        block_name,
    )
    return _OPENSORA_BLOCK_CACHE


def _get_shared_opensora_subgroup_cache(model, layer, calib_data, config, block_cache=None):
    global _OPENSORA_SUBLAYER_CACHE_KEY, _OPENSORA_SUBLAYER_CACHE
    layer_name = getattr(layer, "module_name", None)
    if layer_name is None:
        layer_name = getattr(getattr(layer, "weight_quantizer", None), "module_name", None)
    subgroup_name = _normalize_opensora_subgroup_name(layer_name)
    if subgroup_name is None:
        return None

    if block_cache is None:
        block_cache = _get_shared_opensora_block_cache(model, layer, calib_data, config)
    if block_cache is None:
        return None

    cache_key = (block_cache["block_name"], subgroup_name)
    if _OPENSORA_SUBLAYER_CACHE_KEY != cache_key:
        _OPENSORA_SUBLAYER_CACHE_KEY = None
        _OPENSORA_SUBLAYER_CACHE = {}
        subgroup_layers = _collect_opensora_subgroup_layers(
            block_cache["block_module"],
            subgroup_name,
            config,
        )
        if len(subgroup_layers) <= 1:
            return None
        logger.info(
            "Build shared OpenSora subgroup cache for %s with %d sibling layers",
            subgroup_name,
            len(subgroup_layers),
        )
        _OPENSORA_SUBLAYER_CACHE = {
            "cache_key": cache_key,
            "subgroup_name": subgroup_name,
            "layer_caches": save_in_out_data_from_block_cache_multi(
                block_cache["block_module"],
                subgroup_layers,
                block_cache["cached_batches"],
                model.device,
            ),
        }
        estimated_bytes = sum(
            _estimate_cached_obj_bytes(layer_cache)
            for layer_cache in _OPENSORA_SUBLAYER_CACHE["layer_caches"].values()
        )
        cache_device = _resolve_cache_target_device(
            _get_model_runtime_device(model),
            config,
            "subgroup",
            estimated_bytes,
            f"OpenSora subgroup cache {subgroup_name}",
        )
        if cache_device.type == "cuda":
            _OPENSORA_SUBLAYER_CACHE["layer_caches"] = {
                layer_module: _move_cached_obj_to_device(layer_cache, cache_device)
                for layer_module, layer_cache in _OPENSORA_SUBLAYER_CACHE["layer_caches"].items()
            }
        _OPENSORA_SUBLAYER_CACHE["cache_device"] = cache_device
        _OPENSORA_SUBLAYER_CACHE_KEY = cache_key
        logger.info(
            "Shared OpenSora subgroup cache ready for %s with %d cached layers on %s",
            subgroup_name,
            len(_OPENSORA_SUBLAYER_CACHE["layer_caches"]),
            str(cache_device),
        )
    logger.info(
        "Shared OpenSora subgroup cache hit for %s via %s",
        layer_name,
        subgroup_name,
    )
    return _OPENSORA_SUBLAYER_CACHE


def _build_timestep_sample_weight(config, cur_ts, device, layer_name=None):
    tslwc_cfg = getattr(getattr(config.quant, 'weight', None), 'tslwc', None)
    if tslwc_cfg is None or not tslwc_cfg.get('enable', False):
        return None
    alpha_t = None
    alpha_t_per_layer = tslwc_cfg.get('alpha_t_per_layer', None)
    if layer_name is not None and isinstance(alpha_t_per_layer, Mapping) and layer_name in alpha_t_per_layer:
        layer_payload = alpha_t_per_layer[layer_name]
        if isinstance(layer_payload, Mapping):
            alpha_t = layer_payload.get('alpha_t', None)
        else:
            alpha_t = layer_payload
    if alpha_t is None:
        alpha_t_per_block = tslwc_cfg.get('alpha_t_per_block', None)
        if layer_name is not None and isinstance(alpha_t_per_block, Mapping):
            block_name = _normalize_opensora_block_name(layer_name)
            if block_name in alpha_t_per_block:
                block_payload = alpha_t_per_block[block_name]
                if isinstance(block_payload, Mapping):
                    alpha_t = block_payload.get('alpha_t', None)
                else:
                    alpha_t = block_payload
    if alpha_t is None:
        alpha_t = tslwc_cfg.get('alpha_t', None)
    if alpha_t is None:
        return None
    cur_ts_flat = cur_ts.reshape(-1)
    if isinstance(alpha_t, Mapping):
        weights = [float(alpha_t.get(int(t.item()), 0.0)) for t in cur_ts_flat]
    else:
        alpha_seq = [float(v) for v in alpha_t]
        timestep_values = [int(t.item()) for t in cur_ts_flat]
        if len(alpha_seq) == 0:
            return None
        if max(timestep_values) < len(alpha_seq):
            weights = [float(alpha_seq[t_int]) for t_int in timestep_values]
        else:
            ordered_unique_ts = sorted({int(t.item()) for t in cur_ts_flat})
            if len(alpha_seq) == len(ordered_unique_ts):
                ts_to_weight = {
                    int(ts_value): float(alpha_seq[idx])
                    for idx, ts_value in enumerate(ordered_unique_ts)
                }
                weights = [float(ts_to_weight.get(t_int, 0.0)) for t_int in timestep_values]
            else:
                logger.warning(
                    "Sequence alpha_t length %d does not match sparse timestep ids %s for %s; fallback may zero some weights.",
                    len(alpha_seq),
                    ordered_unique_ts,
                    layer_name,
                )
                weights = []
                for t_int in timestep_values:
                    if 0 <= t_int < len(alpha_seq):
                        weights.append(float(alpha_seq[t_int]))
                    else:
                        weights.append(0.0)
    sample_weight = torch.tensor(weights, device=device, dtype=torch.float32)
    if float(sample_weight.sum().item()) <= 0:
        return None
    return sample_weight


def _use_tslwc_initial_timestep_loss_logging(config):
    tslwc_cfg = _get_tslwc_cfg(config)
    if tslwc_cfg is None:
        return False
    return bool(tslwc_cfg.get("log_initial_timestep_loss_breakdown", True))


def _use_tslwc_layer_progress_bar(config):
    tslwc_cfg = _get_tslwc_cfg(config)
    if tslwc_cfg is None:
        return False
    return bool(tslwc_cfg.get("show_layer_progress", False))


def _sample_lp_mean_chunked(pred_tensor, tgt_tensor, p_order: int, chunk_elems: int = 262144):
    pred_flat = pred_tensor.reshape(pred_tensor.shape[0], -1)
    tgt_flat = tgt_tensor.reshape(tgt_tensor.shape[0], -1)
    total = None
    for start in range(0, pred_flat.shape[1], chunk_elems):
        end = min(start + chunk_elems, pred_flat.shape[1])
        diff_chunk = (pred_flat[:, start:end].float() - tgt_flat[:, start:end].float()).abs().pow(p_order)
        chunk_sum = diff_chunk.sum(dim=1)
        total = chunk_sum if total is None else (total + chunk_sum)
    return total / max(pred_flat.shape[1], 1)


def _log_tslwc_initial_timestep_loss_breakdown(layer, pred, tgt, cur_ts, sample_weight, p_order):
    if pred is None or tgt is None or cur_ts is None:
        return
    try:
        sample_lp = _sample_lp_mean_chunked(pred.detach(), tgt.detach(), int(p_order)).detach()
        ts_flat = cur_ts.reshape(-1).detach().to(device=sample_lp.device)
        if ts_flat.numel() != sample_lp.numel():
            logger.warning(
                "Skip timestep loss breakdown for %s because sample count %d does not match timestep count %d",
                getattr(layer, "module_name", layer.__class__.__name__),
                int(sample_lp.numel()),
                int(ts_flat.numel()),
            )
            return

        if sample_weight is None:
            weight_flat = torch.ones_like(sample_lp, dtype=sample_lp.dtype)
        else:
            weight_flat = sample_weight.detach().reshape(-1).to(device=sample_lp.device, dtype=sample_lp.dtype)
            if weight_flat.numel() != sample_lp.numel():
                logger.warning(
                    "Skip timestep loss breakdown for %s because weight count %d does not match sample count %d",
                    getattr(layer, "module_name", layer.__class__.__name__),
                    int(weight_flat.numel()),
                    int(sample_lp.numel()),
                )
                return

        unique_groups = torch.unique(ts_flat)
        group_losses = []
        group_weights = []
        entries = []
        for group_id in unique_groups:
            group_mask = ts_flat == group_id
            if not torch.any(group_mask):
                continue
            group_loss = sample_lp[group_mask].mean()
            group_weight = weight_flat[group_mask].mean()
            group_count = int(group_mask.sum().item())
            group_losses.append(group_loss)
            group_weights.append(group_weight)
            entries.append(
                {
                    "timestep": int(group_id.item()),
                    "loss": float(group_loss.item()),
                    "alpha": float(group_weight.item()),
                    "count": group_count,
                }
            )

        if len(group_losses) == 0:
            return

        group_losses_tensor = torch.stack(group_losses)
        group_weights_tensor = torch.stack(group_weights).to(dtype=group_losses_tensor.dtype)
        normalized_weights = group_weights_tensor / group_weights_tensor.sum().clamp_min(1e-12)
        weighted_total = float(torch.sum(group_losses_tensor * normalized_weights).item())

        parts = []
        for idx, entry in enumerate(entries):
            parts.append(
                f"t={entry['timestep']}:loss={entry['loss']:.6f},alpha={entry['alpha']:.6f},w={float(normalized_weights[idx].item()):.4f},n={entry['count']}"
            )
        logger.info(
            "Initial timestep loss breakdown for %s | weighted_total=%.6f | %s",
            getattr(layer, "module_name", layer.__class__.__name__),
            weighted_total,
            " | ".join(parts),
        )
    except Exception as exc:
        logger.warning(
            "Failed to log timestep loss breakdown for %s: %s",
            getattr(layer, "module_name", layer.__class__.__name__),
            str(exc),
        )


def _move_cached_obj_to_device(obj, device):
    if _is_hybrid_cached_obj(obj):
        return {
            **obj,
            "full_obj": _move_cached_obj_to_device(obj["full_obj"], device),
            "gpu_obj": _move_cached_obj_to_device(obj["gpu_obj"], device) if obj.get("gpu_obj", None) is not None else None,
        }
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, list):
        return [_move_cached_obj_to_device(item, device) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_move_cached_obj_to_device(item, device) for item in obj)
    return obj


def _estimate_block_cached_batches_bytes(cached_batches):
    total_bytes = 0
    for batch in cached_batches:
        total_bytes += _estimate_cached_obj_bytes(batch["fp_inp"])
        total_bytes += _estimate_cached_obj_bytes(batch["quant_inp"])
        total_bytes += _estimate_cached_obj_bytes(batch["ts"])
    return total_bytes


def _move_block_cached_batches_to_device(cached_batches, device):
    moved_batches = []
    for batch in cached_batches:
        moved_batches.append(
            {
                "fp_inp": _move_cached_obj_to_device(batch["fp_inp"], device),
                "quant_inp": _move_cached_obj_to_device(batch["quant_inp"], device),
                "ts": _move_cached_obj_to_device(batch["ts"], device),
            }
        )
    return moved_batches


def _estimate_cached_obj_bytes(obj):
    if _is_hybrid_cached_obj(obj):
        total = _estimate_cached_obj_bytes(obj["full_obj"])
        if obj.get("gpu_obj", None) is not None:
            total += _estimate_cached_obj_bytes(obj["gpu_obj"])
        return total
    if torch.is_tensor(obj):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, list):
        return sum(_estimate_cached_obj_bytes(item) for item in obj)
    if isinstance(obj, tuple):
        return sum(_estimate_cached_obj_bytes(item) for item in obj)
    return 0


def _query_cache_budget(model_device, config, cache_kind: str):
    policy = _get_cache_policy(config, cache_kind)
    target_device = model_device if isinstance(model_device, torch.device) else torch.device(model_device)
    result = {
        "policy": policy,
        "target_device": target_device,
        "free_bytes": 0,
        "gpu_budget": 0,
        "available": False,
        "reason": None,
    }
    if str(policy["device"]).lower() == "cpu":
        result["reason"] = "policy_cpu"
        return result
    if target_device.type != "cuda":
        result["reason"] = f"runtime_device_{str(target_device)}"
        return result
    try:
        query_device = target_device.index if target_device.index is not None else torch.cuda.current_device()
        free_bytes, _ = torch.cuda.mem_get_info(query_device)
    except Exception as exc:
        result["reason"] = f"mem_get_info_failed:{str(exc)}"
        return result
    result["free_bytes"] = int(free_bytes)
    result["gpu_budget"] = min(int(policy["max_bytes"]), max(0, int(free_bytes) - int(policy["gpu_margin_bytes"])))
    result["available"] = result["gpu_budget"] > 0
    return result


def _resolve_cache_target_device(model_device, config, cache_kind: str, estimated_bytes: int, cache_name: str):
    budget_info = _query_cache_budget(model_device, config, cache_kind)
    policy = budget_info["policy"]
    target_device = budget_info["target_device"]
    if str(policy["device"]).lower() == "cpu":
        return torch.device("cpu")
    if target_device.type != "cuda":
        logger.info(
            "Keep %s on CPU because runtime device is %s, not cuda",
            cache_name,
            str(target_device),
        )
        return torch.device("cpu")
    if budget_info["reason"] is not None and not budget_info["available"]:
        logger.warning(
            "Fallback to CPU for %s because cache budget query failed on %s: %s",
            cache_name,
            str(target_device),
            str(budget_info["reason"]),
        )
        return torch.device("cpu")
    free_bytes = int(budget_info["free_bytes"])
    gpu_budget = int(budget_info["gpu_budget"])
    if estimated_bytes <= gpu_budget:
        logger.info(
            "Place %s on GPU: estimated %.2f GiB within budget %.2f GiB (free %.2f GiB, margin %.2f GiB)",
            cache_name,
            float(estimated_bytes) / float(1024 ** 3),
            float(gpu_budget) / float(1024 ** 3),
            float(free_bytes) / float(1024 ** 3),
            float(policy["gpu_margin_bytes"]) / float(1024 ** 3),
        )
        return target_device
    logger.info(
        "Keep %s on CPU: estimated %.2f GiB exceeds GPU budget %.2f GiB (free %.2f GiB, margin %.2f GiB)",
        cache_name,
        float(estimated_bytes) / float(1024 ** 3),
        float(gpu_budget) / float(1024 ** 3),
        float(free_bytes) / float(1024 ** 3),
        float(policy["gpu_margin_bytes"]) / float(1024 ** 3),
    )
    return torch.device("cpu")


def _cached_obj_primary_tensor(obj):
    if _is_hybrid_cached_obj(obj):
        primary = _cached_obj_primary_tensor(obj.get("gpu_obj", None))
        if primary is not None:
            return primary
        return _cached_obj_primary_tensor(obj.get("full_obj", None))
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (list, tuple)):
        for item in obj:
            primary = _cached_obj_primary_tensor(item)
            if primary is not None:
                return primary
    return None


def _cached_obj_total_rows(obj):
    if _is_hybrid_cached_obj(obj):
        return int(obj["total_rows"])
    primary = _cached_obj_primary_tensor(obj)
    if primary is None:
        return 0
    return int(primary.shape[0])


def _select_cached_obj_rows(obj, row_idx, device=None):
    if torch.is_tensor(obj):
        local_idx = row_idx
        if torch.is_tensor(local_idx) and local_idx.device != obj.device:
            local_idx = local_idx.to(obj.device)
        selected = obj.index_select(0, local_idx)
        if device is not None and selected.device != device:
            selected = selected.to(device)
        return selected
    if isinstance(obj, list):
        return [
            _select_cached_obj_rows(item, row_idx, device=device) if torch.is_tensor(item) or isinstance(item, (list, tuple)) else item
            for item in obj
        ]
    if isinstance(obj, tuple):
        return tuple(
            _select_cached_obj_rows(item, row_idx, device=device) if torch.is_tensor(item) or isinstance(item, (list, tuple)) else item
            for item in obj
        )
    return obj


def _build_evenly_spaced_row_indices(total_rows: int, selected_rows: int):
    if selected_rows <= 0 or total_rows <= 0:
        return torch.empty(0, dtype=torch.long)
    if selected_rows >= total_rows:
        return torch.arange(total_rows, dtype=torch.long)
    row_idx = torch.linspace(
        0,
        total_rows - 1,
        steps=selected_rows,
        dtype=torch.float64,
    ).round().to(dtype=torch.long)
    row_idx = torch.unique(row_idx, sorted=True)
    if int(row_idx.numel()) < selected_rows:
        remaining_mask = torch.ones(total_rows, dtype=torch.bool)
        remaining_mask[row_idx] = False
        extra = torch.nonzero(remaining_mask, as_tuple=False).reshape(-1)[: selected_rows - int(row_idx.numel())]
        row_idx = torch.cat([row_idx, extra]).sort().values
    elif int(row_idx.numel()) > selected_rows:
        row_idx = row_idx[:selected_rows]
    return row_idx


def _build_hybrid_cached_obj(obj, gpu_row_idx, gpu_device):
    total_rows = _cached_obj_total_rows(obj)
    gpu_row_idx = gpu_row_idx.detach().cpu().long()
    gpu_global_to_local = torch.full((total_rows,), -1, dtype=torch.long)
    if int(gpu_row_idx.numel()) > 0:
        gpu_global_to_local[gpu_row_idx] = torch.arange(int(gpu_row_idx.numel()), dtype=torch.long)
        gpu_obj = _select_cached_obj_rows(obj, gpu_row_idx, device=gpu_device)
    else:
        gpu_obj = None
    return {
        _HYBRID_CACHE_TAG: True,
        "total_rows": total_rows,
        "gpu_row_idx": gpu_row_idx,
        "gpu_global_to_local": gpu_global_to_local,
        "full_obj": obj,
        "gpu_obj": gpu_obj,
    }


def _merge_indexed_cached_obj(gpu_result, cpu_result, gpu_positions, cpu_positions, batch_size):
    exemplar = gpu_result if gpu_result is not None else cpu_result
    if exemplar is None:
        return None
    if torch.is_tensor(exemplar):
        out_device = exemplar.device
        out = torch.empty((batch_size, *exemplar.shape[1:]), dtype=exemplar.dtype, device=out_device)
        if gpu_result is not None and int(gpu_positions.numel()) > 0:
            out.index_copy_(0, gpu_positions.to(out_device), gpu_result.to(out_device))
        if cpu_result is not None and int(cpu_positions.numel()) > 0:
            out.index_copy_(0, cpu_positions.to(out_device), cpu_result.to(out_device))
        return out
    if isinstance(exemplar, list):
        return [
            _merge_indexed_cached_obj(
                gpu_result[item_idx] if gpu_result is not None else None,
                cpu_result[item_idx] if cpu_result is not None else None,
                gpu_positions,
                cpu_positions,
                batch_size,
            ) if torch.is_tensor(exemplar[item_idx]) or isinstance(exemplar[item_idx], (list, tuple)) else exemplar[item_idx]
            for item_idx in range(len(exemplar))
        ]
    if isinstance(exemplar, tuple):
        return tuple(
            _merge_indexed_cached_obj(
                gpu_result[item_idx] if gpu_result is not None else None,
                cpu_result[item_idx] if cpu_result is not None else None,
                gpu_positions,
                cpu_positions,
                batch_size,
            ) if torch.is_tensor(exemplar[item_idx]) or isinstance(exemplar[item_idx], (list, tuple)) else exemplar[item_idx]
            for item_idx in range(len(exemplar))
        )
    return exemplar


def _index_cached_obj(obj, idx):
    if _is_hybrid_cached_obj(obj):
        flat_idx = idx.reshape(-1).detach().cpu().long()
        gpu_global_to_local = obj["gpu_global_to_local"]
        gpu_local = gpu_global_to_local.index_select(0, flat_idx)
        gpu_mask = gpu_local >= 0
        cpu_mask = ~gpu_mask
        gpu_positions = torch.nonzero(gpu_mask, as_tuple=False).reshape(-1)
        cpu_positions = torch.nonzero(cpu_mask, as_tuple=False).reshape(-1)
        gpu_result = None
        cpu_result = None
        if int(gpu_positions.numel()) > 0 and obj.get("gpu_obj", None) is not None:
            gpu_result = _index_cached_obj(obj["gpu_obj"], gpu_local[gpu_mask])
        if int(cpu_positions.numel()) > 0:
            cpu_result = _index_cached_obj(obj["full_obj"], flat_idx[cpu_mask])
        return _merge_indexed_cached_obj(gpu_result, cpu_result, gpu_positions, cpu_positions, int(flat_idx.numel()))
    if torch.is_tensor(obj):
        local_idx = idx
        if torch.is_tensor(local_idx) and local_idx.device != obj.device:
            local_idx = local_idx.to(obj.device)
        return obj[local_idx]
    if isinstance(obj, list):
        return [_index_cached_obj(item, idx) if torch.is_tensor(item) or isinstance(item, (list, tuple)) else item for item in obj]
    if isinstance(obj, tuple):
        return tuple(_index_cached_obj(item, idx) if torch.is_tensor(item) or isinstance(item, (list, tuple)) else item for item in obj)
    return obj


def _snapshot_layer_lwc_parameters(layer):
    state = {}
    for quantizer_name in ["weight_quantizer", "weight_quantizer_0"]:
        quantizer = getattr(layer, quantizer_name, None)
        if quantizer is None:
            continue
        for param_name in ["upbound_factor", "lowbound_factor"]:
            param = getattr(quantizer, param_name, None)
            if param is not None:
                state[(quantizer_name, param_name)] = param.detach().clone()
    return state


def _restore_layer_lwc_parameters(layer, snapshot):
    for quantizer_name in ["weight_quantizer", "weight_quantizer_0"]:
        quantizer = getattr(layer, quantizer_name, None)
        if quantizer is None:
            continue
        for param_name in ["upbound_factor", "lowbound_factor"]:
            key = (quantizer_name, param_name)
            if key not in snapshot:
                continue
            param = getattr(quantizer, param_name, None)
            if param is not None:
                param.data.copy_(snapshot[key].to(device=param.device, dtype=param.dtype))


def _get_layer_lwc_clamp_bounds(config):
    weight_cfg = getattr(config.quant, "weight", None)
    opt_cfg = getattr(weight_cfg, "optimization", None) if weight_cfg is not None else None
    if opt_cfg is None:
        return None
    bounds = opt_cfg.get("lwc_param_bounds", None)
    if bounds in (None, "", "None"):
        return None
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"lwc_param_bounds must be a 2-element sequence, got {bounds!r}")
    lower, upper = float(bounds[0]), float(bounds[1])
    if lower > upper:
        raise ValueError(f"lwc_param_bounds must satisfy lower <= upper, got {bounds!r}")
    return lower, upper


def _clamp_layer_lwc_parameters(layer, clamp_bounds=None):
    if clamp_bounds is None:
        return
    min_value, max_value = clamp_bounds
    for quantizer_name in ["weight_quantizer", "weight_quantizer_0"]:
        quantizer = getattr(layer, quantizer_name, None)
        if quantizer is None:
            continue
        for param_name in ["upbound_factor", "lowbound_factor"]:
            param = getattr(quantizer, param_name, None)
            if param is not None:
                param.data.clamp_(min_value, max_value)


def _get_layer_recon_accept_cfg(config):
    weight_cfg = getattr(config.quant, "weight", None)
    tslwc_cfg = getattr(weight_cfg, "tslwc", None) if weight_cfg is not None else None
    max_skip_ratio = float(tslwc_cfg.get("max_skip_ratio", 0.5)) if tslwc_cfg is not None else 0.5
    min_valid_steps = int(tslwc_cfg.get("min_valid_steps", 3)) if tslwc_cfg is not None else 3
    min_improve_ratio = float(tslwc_cfg.get("min_improve_ratio", 0.0)) if tslwc_cfg is not None else 0.0
    initial_loss_threshold = float(tslwc_cfg.get("initial_loss_threshold", 0.0)) if tslwc_cfg is not None else 0.0
    return max_skip_ratio, min_valid_steps, min_improve_ratio, initial_loss_threshold


def _use_tslwc_balanced_timestep_sampling(config):
    tslwc_cfg = _get_tslwc_cfg(config)
    if tslwc_cfg is None or not bool(tslwc_cfg.get("enable", False)):
        return False
    return bool(tslwc_cfg.get("balanced_timestep_sampling", True))


def _build_cyclic_batch_indices(total_items, iters, batch_size, device):
    if total_items <= 0:
        raise RuntimeError("Cannot build sample indices from empty cached inputs")
    base = torch.arange(batch_size, device=device)
    starts = (torch.arange(iters, device=device) * batch_size) % total_items
    return (starts.unsqueeze(1) + base.unsqueeze(0)) % total_items


def _build_tslwc_balanced_batch_indices(layer, cached_ts, iters, batch_size, device, group_size=1):
    ts_flat = cached_ts.reshape(-1)
    if ts_flat.device != device:
        ts_flat = ts_flat.to(device)
    if group_size > 1:
        if ts_flat.numel() % group_size != 0:
            raise RuntimeError(
                f"Balanced timestep sampling requires cached timesteps to be divisible by group size: "
                f"{getattr(layer, 'module_name', layer.__class__.__name__)} has ts_rows={ts_flat.numel()}, group_size={group_size}"
            )
        ts_groups = ts_flat.view(-1, group_size)[:, 0]
    else:
        ts_groups = ts_flat

    unique_timesteps = sorted(int(t) for t in torch.unique(ts_groups).detach().cpu().tolist())
    if len(unique_timesteps) <= 1:
        total_items = int(ts_groups.shape[0])
        return _build_cyclic_batch_indices(total_items, iters, batch_size, device)

    num_timesteps = len(unique_timesteps)
    effective_batch_size = max(int(batch_size), num_timesteps)
    if effective_batch_size % num_timesteps != 0:
        effective_batch_size = ((effective_batch_size + num_timesteps - 1) // num_timesteps) * num_timesteps
    per_timestep_count = effective_batch_size // num_timesteps
    if effective_batch_size != int(batch_size):
        logger.info(
            "Override reconstruction batch size for %s from %d to %d so each iter covers all %d selected timesteps with prompt-aligned slots",
            getattr(layer, "module_name", layer.__class__.__name__),
            int(batch_size),
            int(effective_batch_size),
            num_timesteps,
        )

    timestep_group_indices_by_ts = {}
    expected_groups = None
    for timestep in unique_timesteps:
        timestep_group_indices = torch.nonzero(ts_groups == int(timestep), as_tuple=False).reshape(-1)
        if timestep_group_indices.numel() == 0:
            raise RuntimeError(
                f"Cannot find cached samples for timestep {timestep} in {getattr(layer, 'module_name', layer.__class__.__name__)}"
            )
        if expected_groups is None:
            expected_groups = int(timestep_group_indices.numel())
        elif int(timestep_group_indices.numel()) != int(expected_groups):
            raise RuntimeError(
                "Strict prompt-aligned timestep sampling requires the same number of cached samples per timestep for "
                f"{getattr(layer, 'module_name', layer.__class__.__name__)}: "
                f"expected {expected_groups}, got {int(timestep_group_indices.numel())} at timestep {timestep}"
            )
        timestep_group_indices_by_ts[timestep] = timestep_group_indices

    if expected_groups is None or expected_groups <= 0:
        raise RuntimeError(
            f"Cannot build prompt-aligned timestep samples for {getattr(layer, 'module_name', layer.__class__.__name__)}"
        )

    slot_offsets = torch.arange(per_timestep_count, device=device).view(1, -1)
    slot_starts = (torch.arange(iters, device=device).view(-1, 1) * per_timestep_count) % expected_groups
    aligned_slot_indices = (slot_starts + slot_offsets) % expected_groups
    timestep_chunks = [timestep_group_indices_by_ts[timestep][aligned_slot_indices] for timestep in unique_timesteps]

    first_iter_slots = aligned_slot_indices[0].detach().cpu().tolist()
    slot_summaries = []
    for local_slot_idx, global_slot in enumerate(first_iter_slots):
        per_ts_group_indices = []
        for timestep in unique_timesteps:
            per_ts_group_indices.append(
                f"t={timestep}->group_idx={int(timestep_group_indices_by_ts[timestep][int(global_slot)].item())}"
            )
        slot_summaries.append(
            f"slot={int(global_slot)}[" + ", ".join(per_ts_group_indices) + "]"
        )
    logger.info(
        "Prompt-aligned timestep slots for %s first iter: %s",
        getattr(layer, "module_name", layer.__class__.__name__),
        " | ".join(slot_summaries),
    )

    grouped_sample_indices = torch.cat(timestep_chunks, dim=1)
    if group_size <= 1:
        return grouped_sample_indices

    offsets = torch.arange(group_size, device=device)
    expanded_indices = grouped_sample_indices.unsqueeze(-1) * group_size + offsets.view(1, 1, group_size)
    return expanded_indices.reshape(iters, grouped_sample_indices.shape[1] * group_size)


def _build_layer_sample_indices(layer, cached_inps, cached_ts, iters, batch_size, device, config):
    layer_cls = layer.__class__.__name__
    act_params = getattr(layer, "act_quant_params", {}) or {}

    if layer_cls == "QuantSpatialAttnLinear":
        group_size = int(act_params.get("n_temporal_token", 1))
    elif layer_cls == "QuantTemporalAttnLinear":
        group_size = int(act_params.get("n_spatial_token", 1))
    else:
        group_size = 1

    total_rows = int(_cached_obj_total_rows(cached_inps))
    if _use_tslwc_balanced_timestep_sampling(config):
        return _build_tslwc_balanced_batch_indices(
            layer,
            cached_ts,
            iters,
            batch_size,
            device,
            group_size=group_size,
        )

    if group_size <= 1:
        return _build_cyclic_batch_indices(total_rows, iters, batch_size, device)

    if total_rows % group_size != 0:
        raise RuntimeError(
            f"Grouped layer reconstruction requires cached inputs to be divisible by group size: "
            f"{getattr(layer, 'module_name', layer_cls)} has total_rows={total_rows}, group_size={group_size}"
        )

    num_groups = total_rows // group_size
    group_idxs = _build_cyclic_batch_indices(num_groups, iters, batch_size, device)
    offsets = torch.arange(group_size, device=device)
    sample_idxs = group_idxs.unsqueeze(-1) * group_size + offsets.view(1, 1, group_size)
    return sample_idxs.reshape(iters, batch_size * group_size)

def layer_reconstruction(model: QuantModel, layer: QuantLayer, calib_data: torch.Tensor, config, param_types, opt_target):
                         # batch_size: int = 32, iters: int = 20000, weight: float = 0.001, opt_mode: str = 'mse',
                         # asym: bool = False, include_act_func: bool = True, b_range: tuple = (20, 2),
                         # warmup: float = 0.0, act_quant: bool = False, lr: float = 4e-5, p: float = 2.0,
                         # multi_gpu: bool = False, cond: bool = False, is_sm: bool = False):
    """
    Block reconstruction to optimize the output from each layer.

    :param model: QuantModel
    :param layer: QuantLayer that needs to be optimized
    :param calib_data: data for calibration, typically 1024 training images, as described in AdaRound
    :param batch_size: mini-batch size for reconstruction
    :param iters: optimization iterations for reconstruction,
    :param weight: the weight of rounding regularization term
    :param opt_mode: optimization mode
    :param asym: asymmetric optimization designed in AdaRound, use quant input to reconstruct fp output
    :param include_act_func: optimize the output after activation function
    :param b_range: temperature range
    :param warmup: proportion of iterations that no scheduling for temperature
    :param act_quant: use activation quantization or not.
    :param lr: learning rate for act delta learning
    :param p: L_p norm minimization
    :param multi_gpu: use multi-GPU or not, if enabled, we should sync the gradients
    :param cond: conditional generation or not
    :param is_sm: avoid OOM when caching n^2 attention matrix when n is large
    """

    device = model.device
    batch_size = config.calib_data.batch_size
    retain_graph = False
    cached_inps = None
    cached_outs = None
    cached_ts = None
    block_cache = None
    weight_quantizer = getattr(layer, "weight_quantizer", None)
    if (
        opt_target in ["weight", "weight_and_activation"]
        and weight_quantizer is not None
        and bool(getattr(weight_quantizer, "lwc_enable", False))
        and bool(getattr(weight_quantizer, "fat_dynamic_bit_v2_enable", False))
        and getattr(weight_quantizer, "fat_dynamic_bit_v2_stats", None) is None
    ):
        logger.info(
            "Skip weight reconstruction of layer %s because FAT-Dynamic-Bitv2 stats are missing; keep FP weight for this layer.",
            getattr(weight_quantizer, "module_name", getattr(layer, "module_name", "unknown")),
        )
        return
    if len(calib_data) ==4:
        if config.model.model_type == 'pixart':
            # pixart has {xs, t, condition, masks}
            cached_inps, cached_outs, cached_ts = save_in_out_data(model, layer, calib_data, config, model_type='pixart')
        elif config.model.model_type == 'sdxl':
           # INFO: sdxl has more input {latents, t, condition, +added_cond}
            cached_inps, cached_outs, cached_ts = save_in_out_data(model, layer, calib_data, config, model_type='sdxl')
        elif config.model.model_type == 'opensora':
            block_cache = _get_shared_opensora_block_cache(model, layer, calib_data, config)
            if block_cache is None:
                cached_inps, cached_outs, cached_ts = save_in_out_data(model, layer, calib_data, config, model_type='opensora')
        else:
            raise NotImplementedError
    else:
        assert config.model.model_type == 'sd'
        cached_inps, cached_outs, cached_ts = save_in_out_data(model, layer, calib_data, config, model_type='sd')
        # cached_inps, cached_outs = save_in_out_data(
            # model, layer, calib_data, asym, act_quant, batch_size, keep_gpu=False, cond=cond, is_sm=is_sm)

    # INFO: get the grad (not supported)
    if opt_target == 'weight_and_activation':
        use_grad = config.quant.weight.optimization.use_grad
    else:
        use_grad = getattr(config.quant, opt_target).optimization.use_grad
    assert not use_grad, "not supported for now"
    if not use_grad:
        cached_grads = None
    else:
        # INFO: does not support for now
        raise NotImplementedError
        cached_grads = save_grad_data(model, layer, calib_data, act_quant=False, batch_size=batch_size)  # TODO: reduce act_quant
        cached_grads = cached_grads.to(device)

    # INFO: set the quant states, moved within GetLayerInput
    # model_quant_weight, model_quant_act = model.get_quant_state()
    # layer_quant_weight, layer_quant_act = layer.get_quant_state()
    # model.set_quant_state(False, False)

    # INFO: setup quant_params and optimizer, use independent lr for each param group
    opt_params = []  # the param group
    param_group_names = []
    if opt_target == 'weight_and_activation':
        # INFO: should have both of the param groups
        for param_type in param_types['weight']:
            name_ = f"weight.{param_type}"
            param_group_names.append(name_)
            params_ = [getattr(layer.weight_quantizer, param_type)]
            if layer.split != 0:
                params_ += [getattr(layer.weight_quantizer_0, param_type)]
            opt_params += [{
                    'params': params_,
                    'lr': getattr(config.quant.weight.optimization.params, param_type).lr,
                    }]
        for param_type in param_types['activation']:
            name_ = f"activation.{param_type}"
            param_group_names.append(name_)
            params_ = [getattr(layer.act_quantizer, param_type)]
            if layer.split != 0:
                params_ = [getattr(layer.act_quantizer_0, param_type)]
            opt_params += [{
                    'params': params_,
                    'lr': getattr(config.quant.activation.optimization.params, param_type).lr,
                    }]
    elif opt_target in ['weight','activation']:
        for param_type in param_types:
            if opt_target == 'weight':
                name_ = f"weight.{param_type}"
                param_group_names.append(name_)
                params_ = [getattr(layer.weight_quantizer, param_type)]
                if layer.split != 0:
                    params_ += [getattr(layer.weight_quantizer_0, param_type)]
                opt_params += [{
                        'params': params_,
                        'lr': getattr(config.quant.weight.optimization.params, param_type).lr,
                        }]
            elif opt_target == 'activation':
                name_ = f"activation.{param_type}"
                param_group_names.append(name_)
                params_ = [getattr(layer.act_quantizer, param_type)]
                if layer.split != 0:
                    params_ = [getattr(layer.act_quantizer_0, param_type)]
                opt_params += [{
                        'params': params_,
                        'lr': getattr(config.quant.activation.optimization.params, param_type).lr,
                        }]
    else:
        raise NotImplementedError

    optimizer = torch.optim.Adam(opt_params)
    lwc_clamp_bounds = _get_layer_lwc_clamp_bounds(config)

    if opt_target == 'weight_and_activation':
        iters = config.quant.weight.optimization.iters
        assert config.quant.weight.optimization.iters == config.quant.activation.optimization.iters
    else:
        iters = getattr(config.quant,opt_target).optimization.iters
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=0.)
    scheduler = None

    # INFO: unpack the config for loss 
    if opt_target == 'weight_and_activation':
        logging.info("When joint optimization, use weight's quant config")
        config_loss = config.quant.weight.optimization.loss
        config_loss['iters'] = config.quant.weight.optimization.iters
    else:
        config_loss = getattr(config.quant, opt_target).optimization.loss
        config_loss['iters'] = getattr(config.quant, opt_target).optimization.iters
    config_loss['iters'] = config_loss['iters']*0.9  # INFO: anneal to minimum value with 0.7 iters
    config_loss['use_reconstruction_loss'] = any(param_type != 'alpha' for param_type in param_types)
    config_loss['use_round_loss'] = 'alpha' in param_types
    loss_func = LossFunction(layer,**config_loss)
    def _align_opensora_cached_ts(local_cached_inps, local_cached_ts):
        if config.model.model_type != 'opensora':
            return local_cached_ts
        inp_batch = int(_cached_obj_total_rows(local_cached_inps))
        if inp_batch <= 0:
            return local_cached_ts
        ts_batch = int(local_cached_ts.shape[0])
        if inp_batch == ts_batch:
            return local_cached_ts
        if ts_batch > 0 and inp_batch % ts_batch == 0:
            repeat_factor = inp_batch // ts_batch
            aligned_ts = local_cached_ts.repeat_interleave(repeat_factor, dim=0)
            logger.info(
                "Repeat cached timesteps for %s from %d to %d (factor=%d) to match cached inputs",
                getattr(layer, 'module_name', layer.__class__.__name__),
                ts_batch,
                inp_batch,
                repeat_factor,
            )
            return aligned_ts
        raise RuntimeError(
            f"OpenSora cached input/timestep size mismatch for "
            f"{getattr(layer, 'module_name', layer.__class__.__name__)}: "
            f"cached_inps.shape[0]={inp_batch}, cached_ts.shape[0]={ts_batch}"
        )

    # move to gpu device
    max_skip_ratio, min_valid_steps, min_improve_ratio, initial_loss_threshold = _get_layer_recon_accept_cfg(config)
    initial_snapshot = _snapshot_layer_lwc_parameters(layer)
    best_snapshot = initial_snapshot
    initial_err = None
    best_err = None
    last_err = None
    skipped_steps = 0
    valid_steps = 0
    skipped_by_threshold = False
    probe_inp = None
    probe_out = None
    probe_ts = None

    if (
        config.model.model_type == 'opensora'
        and block_cache is not None
        and len(block_cache["cached_batches"]) > 0
        and not _use_tslwc_balanced_timestep_sampling(config)
    ):
        probe_inp, probe_out, probe_ts = get_layer_in_out_from_block_cache_batch(
            block_cache["block_module"],
            layer,
            block_cache["cached_batches"][0],
            device,
        )
        probe_ts = _align_opensora_cached_ts(probe_inp, probe_ts)
        optimizer.zero_grad()
        probe_quant = layer(probe_inp.detach())
        if torch.isfinite(probe_quant).all() and torch.isfinite(probe_out).all():
            probe_weight = _build_timestep_sample_weight(
                config,
                probe_ts.detach(),
                probe_quant.device,
                layer_name=getattr(getattr(layer, "weight_quantizer", None), "module_name", getattr(layer, "module_name", None)),
            )
            probe_err = loss_func(
                probe_quant,
                probe_out.detach(),
                None,
                sample_weight=probe_weight,
                sample_group=probe_ts.detach(),
            )
            if torch.isfinite(probe_err):
                initial_err = float(probe_err.detach().item())
                if _use_tslwc_initial_timestep_loss_logging(config):
                    _log_tslwc_initial_timestep_loss_breakdown(
                        layer,
                        probe_quant,
                        probe_out.detach(),
                        probe_ts.detach(),
                        probe_weight,
                        loss_func.p,
                    )
                if initial_err < initial_loss_threshold:
                    skipped_by_threshold = True
                    logger.info(
                        "Skip layer reconstruction optimization for %s because initial loss %.6f is below threshold %.6f",
                        getattr(layer, 'module_name', layer.__class__.__name__),
                        initial_err,
                        initial_loss_threshold,
                    )
        del probe_quant
        if skipped_by_threshold:
            _restore_layer_lwc_parameters(layer, initial_snapshot)
            logger.info(
                "Finished layer reconstruction for %s with initial loss %.6f | best loss %.6f | final loss %.6f | valid %d/%d | skipped %.2f%%",
                getattr(layer, 'module_name', layer.__class__.__name__),
                initial_err,
                -1.0,
                -1.0,
                0,
                iters,
                0.0,
            )
            logger.info(
                "Layer reconstruction decision for %s: skip_low_initial_loss (min_valid_steps=%d, max_skip_ratio=%.2f, min_improve_ratio=%.4f, initial_loss_threshold=%.6f)",
                getattr(layer, 'module_name', layer.__class__.__name__),
                min_valid_steps,
                max_skip_ratio,
                min_improve_ratio,
                initial_loss_threshold,
            )
            layer.weight_quantizer.soft_targets = False
            if layer.split != 0:
                layer.weight_quantizer_0.soft_targets = False
            del probe_inp, probe_out, probe_ts
            torch.cuda.empty_cache()
            return None

    if cached_inps is None or cached_outs is None or cached_ts is None:
        if config.model.model_type == 'opensora' and block_cache is not None:
            subgroup_cache = None
            subgroup_name = _normalize_opensora_subgroup_name(
                getattr(getattr(layer, "weight_quantizer", None), "module_name", getattr(layer, "module_name", None))
            )
            subgroup_layers = _collect_opensora_subgroup_layers(block_cache["block_module"], subgroup_name, config) if subgroup_name is not None else []
            subgroup_policy = _get_cache_policy(config, "subgroup")
            max_shared_cache_bytes = int(subgroup_policy["max_bytes"])
            estimated_group_cache_bytes = 0
            if probe_inp is not None and probe_out is not None and len(subgroup_layers) > 1:
                estimated_single_layer_bytes = (
                    _estimate_cached_obj_bytes(probe_inp) + _estimate_cached_obj_bytes(probe_out)
                ) * max(len(block_cache["cached_batches"]), 1)
                estimated_group_cache_bytes = estimated_single_layer_bytes * len(subgroup_layers)
            if len(subgroup_layers) > 1 and 0 < estimated_group_cache_bytes <= max_shared_cache_bytes:
                subgroup_cache = _get_shared_opensora_subgroup_cache(
                    model,
                    layer,
                    calib_data,
                    config,
                    block_cache=block_cache,
                )
            elif len(subgroup_layers) > 1 and estimated_group_cache_bytes > max_shared_cache_bytes:
                logger.info(
                    "Skip shared OpenSora subgroup cache for %s because estimated cache size %.2f GiB exceeds limit %.2f GiB",
                    subgroup_name,
                    float(estimated_group_cache_bytes) / float(1024 ** 3),
                    float(max_shared_cache_bytes) / float(1024 ** 3),
                )
            if subgroup_cache is not None and layer in subgroup_cache["layer_caches"]:
                cached_inps, cached_outs, cached_ts = subgroup_cache["layer_caches"][layer]
            else:
                cached_inps, cached_outs, cached_ts = save_in_out_data_from_block_cache(
                    block_cache["block_module"],
                    layer,
                    block_cache["cached_batches"],
                    device,
                )
        else:
            raise RuntimeError(f"Layer cache is not initialized for {getattr(layer, 'module_name', layer.__class__.__name__)}")

    if probe_inp is not None:
        del probe_inp
    if probe_out is not None:
        del probe_out
    if probe_ts is not None:
        del probe_ts

    if config.model.model_type == 'opensora':
        cached_primary = _cached_obj_primary_tensor(cached_inps)
        if cached_primary is not None and cached_primary.device.type != "cuda":
            estimated_layer_cache_bytes = (
                _estimate_cached_obj_bytes(cached_inps)
                + _estimate_cached_obj_bytes(cached_outs)
                + _estimate_cached_obj_bytes(cached_ts)
            )
            layer_cache_device = _resolve_cache_target_device(
                _get_model_runtime_device(model),
                config,
                "layer",
                estimated_layer_cache_bytes,
                f"OpenSora layer cache {getattr(layer, 'module_name', layer.__class__.__name__)}",
            )
            if layer_cache_device.type == "cuda":
                cached_inps = _move_cached_obj_to_device(cached_inps, layer_cache_device)
                cached_outs = _move_cached_obj_to_device(cached_outs, layer_cache_device)
                cached_ts = _move_cached_obj_to_device(cached_ts, layer_cache_device)
            else:
                layer_budget_info = _query_cache_budget(_get_model_runtime_device(model), config, "layer")
                cached_payload_bytes = _estimate_cached_obj_bytes(cached_inps) + _estimate_cached_obj_bytes(cached_outs)
                total_rows = _cached_obj_total_rows(cached_inps)
                gpu_budget = int(layer_budget_info["gpu_budget"])
                if (
                    layer_budget_info["available"]
                    and layer_budget_info["target_device"].type == "cuda"
                    and total_rows > 1
                    and cached_payload_bytes > 0
                    and gpu_budget > 0
                ):
                    gpu_rows = int((float(gpu_budget) / float(cached_payload_bytes)) * float(total_rows))
                    gpu_rows = max(1, min(total_rows - 1, gpu_rows))
                    gpu_row_idx = _build_evenly_spaced_row_indices(total_rows, gpu_rows)
                    if int(gpu_row_idx.numel()) > 0:
                        cached_inps = _build_hybrid_cached_obj(
                            cached_inps,
                            gpu_row_idx,
                            layer_budget_info["target_device"],
                        )
                        cached_outs = _build_hybrid_cached_obj(
                            cached_outs,
                            gpu_row_idx,
                            layer_budget_info["target_device"],
                        )
                        hybrid_bytes = (
                            _estimate_cached_obj_bytes(cached_inps.get("gpu_obj", None))
                            + _estimate_cached_obj_bytes(cached_outs.get("gpu_obj", None))
                        )
                        logger.info(
                            "Partially place OpenSora layer cache %s on GPU: rows %d/%d (%.2f%%), gpu slice %.2f GiB within budget %.2f GiB (free %.2f GiB, margin %.2f GiB)",
                            getattr(layer, 'module_name', layer.__class__.__name__),
                            int(gpu_row_idx.numel()),
                            int(total_rows),
                            100.0 * float(gpu_row_idx.numel()) / float(total_rows),
                            float(hybrid_bytes) / float(1024 ** 3),
                            float(gpu_budget) / float(1024 ** 3),
                            float(layer_budget_info["free_bytes"]) / float(1024 ** 3),
                            float(layer_budget_info["policy"]["gpu_margin_bytes"]) / float(1024 ** 3),
                        )

    cached_ts = _align_opensora_cached_ts(cached_inps, cached_ts)
    if _cached_obj_total_rows(cached_inps) <= 0:
        raise RuntimeError(f"Cannot find tensor payload in cached inputs for {getattr(layer, 'module_name', layer.__class__.__name__)}")
    cache_storage_device = torch.device("cpu")
    sample_idxs = _build_layer_sample_indices(
        layer,
        cached_primary,
        cached_ts,
        iters,
        batch_size,
        cache_storage_device,
        config,
    )
    torch.set_grad_enabled(True)
    iter_range = range(iters)
    progress_bar = None
    if _use_tslwc_layer_progress_bar(config):
        progress_bar = tqdm(
            iter_range,
            desc=f"layer-opt:{getattr(layer, 'module_name', layer.__class__.__name__)}",
            leave=False,
        )
        iter_range = progress_bar
    for i in iter_range:
        # import time
        # t0 = time.time()
        # idx = torch.randperm(cached_inps.size(0))[:batch_size]
        idx = sample_idxs[i,:]
        cur_inp = _index_cached_obj(cached_inps, idx)
        cur_out = _index_cached_obj(cached_outs, idx)
        cur_ts = _index_cached_obj(cached_ts, idx)
        cur_inp = _move_cached_obj_to_device(cur_inp, device)
        cur_out = _move_cached_obj_to_device(cur_out, device)
        cur_ts = _move_cached_obj_to_device(cur_ts, device)
        if torch.is_tensor(cur_inp):
            cur_inp = cur_inp.detach()
        cur_out = cur_out.detach()
        cur_ts = cur_ts.detach()
        cur_grad = cached_grads[idx] if use_grad else None

        # t1 = time.time()
        # logger.info('data move time {}'.format(t1 - t0))
        optimizer.zero_grad()
        out_quant = layer(cur_inp)
        if not torch.isfinite(out_quant).all():
            logger.warning(
                "Non-finite layer output detected during reconstruction for %s; skip current batch.",
                getattr(layer, 'module_name', layer.__class__.__name__),
            )
            skipped_steps += 1
            continue
        if not torch.isfinite(cur_out).all():
            logger.warning(
                "Non-finite cached FP target detected during reconstruction for %s; skip current batch.",
                getattr(layer, 'module_name', layer.__class__.__name__),
            )
            skipped_steps += 1
            continue

        # t2 = time.time()
        # logger.info('infer time {}'.format(t2 - t1))
        sample_weight = _build_timestep_sample_weight(
            config,
            cur_ts,
            out_quant.device,
            layer_name=getattr(getattr(layer, "weight_quantizer", None), "module_name", getattr(layer, "module_name", None)),
        )
        sample_group = cur_ts if _use_tslwc_group_timestep_loss(config) else None
        err = loss_func(
            out_quant,
            cur_out,
            cur_grad,
            sample_weight=sample_weight,
            sample_group=sample_group,
        )
        # t3 = time.time()
        # logger.info('loss time {}'.format(t3 - t2))
        # check nan
        if not torch.isfinite(err):
            logger.warning(
                "Non-finite loss detected during layer reconstruction for %s; skip current batch.",
                getattr(layer, 'module_name', layer.__class__.__name__),
            )
            skipped_steps += 1
            continue
        err_value = float(err.detach().item())
        if initial_err is None:
            initial_err = err_value
            if _use_tslwc_initial_timestep_loss_logging(config):
                _log_tslwc_initial_timestep_loss_breakdown(
                    layer,
                    out_quant,
                    cur_out,
                    cur_ts,
                    sample_weight,
                    loss_func.p,
                )
            if initial_err < initial_loss_threshold:
                skipped_by_threshold = True
                logger.info(
                    "Skip layer reconstruction optimization for %s because initial loss %.6f is below threshold %.6f",
                    getattr(layer, 'module_name', layer.__class__.__name__),
                    initial_err,
                    initial_loss_threshold,
                )
                del cur_inp, cur_out, cur_ts, out_quant, err
                break
        if best_err is None or err_value < best_err:
            best_err = err_value
            best_snapshot = _snapshot_layer_lwc_parameters(layer)
        valid_steps += 1
        last_err = err_value
        err.backward(retain_graph=retain_graph)
        # t4  = time.time()
        # logger.info('backward time {}'.format(t4 - t3))

        # if multi_gpu:
            # raise NotImplementedError
            # for p in opt_params:
            #     link.allreduce(p.grad)

        optimizer.step()
        _clamp_layer_lwc_parameters(layer, lwc_clamp_bounds)
        if scheduler:
            scheduler.step()
        del cur_inp, cur_out, cur_ts, out_quant, err

    if progress_bar is not None:
        progress_bar.close()

    del sample_idxs, cached_inps, cached_outs, cached_ts
    torch.cuda.empty_cache()
    torch.set_grad_enabled(False)

    skip_ratio = float(skipped_steps) / float(max(iters, 1))
    improved_enough = (
        initial_err is not None
        and best_err is not None
        and best_err <= initial_err * (1.0 - min_improve_ratio)
    )
    accept_update = (
        not skipped_by_threshold
        and
        best_err is not None
        and valid_steps >= min_valid_steps
        and skip_ratio <= max_skip_ratio
        and improved_enough
    )
    if accept_update:
        _restore_layer_lwc_parameters(layer, best_snapshot)
    else:
        _restore_layer_lwc_parameters(layer, initial_snapshot)

    logger.info(
        "Finished layer reconstruction for %s with initial loss %.6f | best loss %.6f | final loss %.6f | valid %d/%d | skipped %.2f%%",
        getattr(layer, 'module_name', layer.__class__.__name__),
        -1.0 if initial_err is None else initial_err,
        -1.0 if best_err is None else best_err,
        -1.0 if last_err is None else last_err,
        valid_steps,
        iters,
        100.0 * skip_ratio,
    )
    logger.info(
        "Layer reconstruction decision for %s: %s (min_valid_steps=%d, max_skip_ratio=%.2f, min_improve_ratio=%.4f, initial_loss_threshold=%.6f)",
        getattr(layer, 'module_name', layer.__class__.__name__),
        "skip_low_initial_loss" if skipped_by_threshold else ("accept_best_state" if accept_update else "rollback_to_initial"),
        min_valid_steps,
        max_skip_ratio,
        min_improve_ratio,
        initial_loss_threshold,
    )

    # Finish optimization, use hard rounding.
    layer.weight_quantizer.soft_targets = False
    if layer.split != 0:
        layer.weight_quantizer_0.soft_targets = False

    return None

