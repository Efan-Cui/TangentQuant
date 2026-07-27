import argparse
import json
import logging
import os
from collections import defaultdict
from copy import deepcopy
from functools import partial

import torch
from mmengine.config import Config
from mmengine.runner import set_random_seed
from omegaconf import OmegaConf

from opensora.datasets import save_sample
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.misc import to_torch_dtype

from qdiff.models.quant_model import QuantModel
from qdiff.utils import load_quant_params

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="IBC experiment for Open-Sora quantized sampling.")
    parser.add_argument("config", help="Open-Sora inference config path")
    parser.add_argument("--ptq_config", required=True, help="PTQ yaml, e.g. quarot.yaml")
    parser.add_argument("--quant_ckpt", required=True, help="Quant checkpoint path")
    parser.add_argument("--ckpt_path", required=True, help="FP model checkpoint path")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--prompt_path", default=None, help="Prompt txt path")
    parser.add_argument("--precompute_text_embeds", default=None, help="Precomputed text embedding path")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_videos", type=int, default=8)
    parser.add_argument("--num_calib_prompts", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--sampler", default=None, choices=["ddim", "iddpm"])
    parser.add_argument("--num_sampling_steps", type=int, default=None)
    parser.add_argument("--cfg_scale", type=float, default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--mode", default="all", choices=["calibrate", "eval", "all"])
    parser.add_argument("--ibc_bias_path", default=None, help="IBC bias .pt path")
    parser.add_argument("--observe_blocks", default="auto", help="Comma-separated block ids, 'auto', or 'all'")
    parser.add_argument("--disable_smooth_quant", action="store_true")
    parser.add_argument("--skip_quant_weight", action="store_true")
    parser.add_argument("--skip_quant_act", action="store_true")
    parser.add_argument("--save_samples", action="store_true")
    parser.add_argument("--eval_mode", default="all", choices=["all", "ibc_only"])
    return parser.parse_args()


def load_prompts(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def tensor_l2_mean(a, b):
    diff = (a.float() - b.float()).reshape(a.shape[0], -1)
    return float(torch.linalg.norm(diff, dim=1).mean().item())


def summarize_series(values):
    if not values:
        return {"mean": 0.0, "max": 0.0, "min": 0.0}
    return {
        "mean": float(sum(values) / len(values)),
        "max": float(max(values)),
        "min": float(min(values)),
    }


def parse_block_spec(model, spec):
    depth = len(model.blocks)
    if spec == "all":
        return list(range(depth))
    if spec == "auto":
        return sorted({0, depth // 2, depth - 1})
    result = []
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        idx = int(item)
        if idx < 0 or idx >= depth:
            raise ValueError(f"Invalid block index {idx}, valid range is [0, {depth - 1}]")
        result.append(idx)
    return sorted(set(result))


def move_to_device(obj, device, dtype=None):
    if torch.is_tensor(obj):
        target_dtype = dtype
        if obj.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool):
            target_dtype = None
        if target_dtype is not None:
            return obj.to(device=device, dtype=target_dtype)
        return obj.to(device=device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device, dtype=dtype) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device, dtype=dtype) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device, dtype=dtype) for v in obj)
    return obj


class HiddenStateRecorder:
    def __init__(self, model, block_indices, expected_batch_size):
        self.model = model
        self.block_indices = list(block_indices)
        self.expected_batch_size = int(expected_batch_size)
        self.handles = []
        self.step_cache = {}

    def _extract_tensor(self, output):
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, dict):
            output = output.get("x", None)
        if not torch.is_tensor(output):
            return None
        if output.ndim == 0 or output.shape[0] == 0:
            return None
        if output.shape[0] >= self.expected_batch_size * 2:
            return output[: self.expected_batch_size].detach().to(torch.float32)
        if output.shape[0] >= self.expected_batch_size:
            return output[: self.expected_batch_size].detach().to(torch.float32)
        return output.detach().to(torch.float32)

    def set_expected_batch_size(self, expected_batch_size):
        self.expected_batch_size = int(expected_batch_size)

    def _hook(self, block_idx):
        def forward_hook(_module, _inputs, output):
            if block_idx in self.step_cache:
                return
            tensor = self._extract_tensor(output)
            if tensor is None:
                return
            self.step_cache[block_idx] = tensor

        return forward_hook

    def attach(self):
        for block_idx in self.block_indices:
            self.handles.append(self.model.blocks[block_idx].register_forward_hook(self._hook(block_idx)))

    def reset_step(self):
        self.step_cache = {}

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def build_cfg(args):
    cfg = Config.fromfile(args.config)
    cfg.model.from_pretrained = args.ckpt_path
    cfg.outdir = args.outdir
    cfg.gpu = str(args.gpu)
    cfg.seed = int(args.seed)
    if args.prompt_path is not None:
        cfg.prompt_path = args.prompt_path
    if args.batch_size is not None:
        cfg.batch_size = int(args.batch_size)
    if args.precompute_text_embeds is not None:
        cfg.precompute_text_embeds = args.precompute_text_embeds
    if args.num_sampling_steps is not None:
        cfg.scheduler.num_sampling_steps = int(args.num_sampling_steps)
    if args.cfg_scale is not None:
        cfg.scheduler.cfg_scale = float(args.cfg_scale)
    if args.sampler is not None:
        cfg.sampler = args.sampler
    if args.dtype is not None:
        cfg.dtype = args.dtype
    if not hasattr(cfg, "sampler"):
        cfg.sampler = "ddim"
    if not hasattr(cfg, "multi_resolution"):
        cfg.multi_resolution = False
    return cfg


def build_base_components(cfg, device, dtype):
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
    text_encoder = None
    if cfg.get("precompute_text_embeds", None) is None:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder

    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()
    return scheduler, vae, model, text_encoder, latent_size


def build_quant_model(model, quant_cfg, quant_ckpt, dtype, disable_smooth_quant=False, skip_quant_weight=False, skip_quant_act=False):
    wq_params = deepcopy(quant_cfg.quant.weight.quantizer)
    aq_params = deepcopy(quant_cfg.quant.activation.quantizer)
    use_weight_quant = not skip_quant_weight
    use_act_quant = not skip_quant_act
    fp_layer_list = []
    part_fp_list_path = quant_cfg.get("part_fp_list", None)
    if part_fp_list_path is not None and os.path.exists(part_fp_list_path):
        with open(part_fp_list_path, "r", encoding="utf-8") as f:
            fp_layer_list = [line.strip() for line in f.readlines() if line.strip()]

    qnn = QuantModel(
        model=model,
        weight_quant_params=wq_params,
        act_quant_params=aq_params,
        model_type=str(quant_cfg.model.model_type),
    )
    qnn.cuda().eval()
    qnn.cfg_split = bool(quant_cfg.get("cfg_split", False))
    qnn.set_quant_state(False, False)
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
    qnn.set_token_clipping(enabled=False, clip_config=None)

    smooth_quant_cfg = aq_params.get("smooth_quant", {})
    if smooth_quant_cfg.get("enable", False) and not disable_smooth_quant:
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        if fp_layer_list:
            qnn.set_layer_smooth_quant(
                model=qnn,
                module_name_list=fp_layer_list,
                smooth_quant=False,
                smooth_quant_running_stat=False,
            )

    qnn.set_quant_state(use_weight_quant, use_act_quant)
    if fp_layer_list:
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=fp_layer_list,
            quant_level="per_layer",
            weight_quant=False,
            act_quant=False,
            prefix="",
        )
    qnn.set_quant_init_done("activation")
    qnn.set_quant_init_done("weight")
    load_quant_params(qnn, quant_ckpt)
    qnn.cuda()
    qnn.to(dtype)
    return qnn


def prepare_model_args(cfg, prompts, start_idx, text_encoder, device, dtype, additional_args=None):
    n = len(prompts)
    if additional_args is None:
        additional_args = {}

    if cfg.get("precompute_text_embeds", None) is not None:
        choose_idx = torch.arange(start_idx, start_idx + n)
        precomputed = torch.load(cfg.precompute_text_embeds, map_location="cpu")
        model_args = precomputed.copy()
        text_embeds_shape = model_args["y"].shape
        if choose_idx.max() >= text_embeds_shape[0]:
            model_args["y"] = model_args["y"][choose_idx[0] :, :].permute([1, 0, 2, 3, 4]).reshape(
                [-1, text_embeds_shape[2], text_embeds_shape[3], text_embeds_shape[4]]
            )
            model_args["mask"] = model_args["mask"][choose_idx[0] :, :]
        else:
            model_args["y"] = model_args["y"][choose_idx, :].permute([1, 0, 2, 3, 4]).reshape(
                [len(choose_idx) * text_embeds_shape[1], text_embeds_shape[2], text_embeds_shape[3], text_embeds_shape[4]]
            )
            model_args["mask"] = model_args["mask"][choose_idx, :]
    else:
        model_args = text_encoder.encode(prompts)
        y_null = text_encoder.null(n)
        model_args["y"] = torch.cat([model_args["y"], y_null], dim=0)

    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(n, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(n, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)

    for key, value in additional_args.items():
        model_args[key] = value
    return move_to_device(model_args, device=device, dtype=dtype)


def _lookup_scale(table, timestep):
    if table is None:
        return None
    timestep = int(timestep)
    if timestep in table:
        return table[timestep]
    if str(timestep) in table:
        return table[str(timestep)]
    return None


def _apply_scale(eps, scale):
    if eps is None or scale is None:
        return eps
    scale = torch.as_tensor(scale, device=eps.device, dtype=eps.dtype).reshape(-1)
    if scale.numel() == 1:
        view_shape = [1, 1] + [1] * max(eps.dim() - 2, 0)
        return eps * scale.view(*view_shape)
    if scale.numel() != eps.shape[1]:
        return eps
    view_shape = [1, scale.numel()] + [1] * max(eps.dim() - 2, 0)
    return eps * scale.view(*view_shape)


def forward_with_cfg_record(model, x, timestep, y, cfg_scale, **kwargs):
    cfg_split = bool(getattr(model, "cfg_split", False))
    if cfg_split:
        half = x[: len(x) // 2]
        y_shape = y.shape
        y = y.reshape([2, y_shape[0] // 2] + list(y_shape[1:]))
        timestep = timestep.reshape([2, -1])
        y_cond, y_uncond = y.unbind(0)
        t_cond, t_uncond = timestep.unbind(0)
        model_output_cond = model.forward(half, t_cond, y_cond, **kwargs)
        model_output_uncond = model.forward(half, t_uncond, y_uncond, **kwargs)
        model_out = torch.cat([model_output_cond, model_output_uncond], dim=0)
    else:
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = model.forward(combined, timestep, y, **kwargs)

    raw_model_out = model_out
    model_out = model_out["x"] if isinstance(model_out, dict) else model_out
    eps, rest = model_out[:, :3], model_out[:, 3:]
    cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
    timestep_value = int(timestep.reshape(-1)[0].item())

    if bool(getattr(model, "rs_shrink_enable", False)):
        gamma = _lookup_scale(getattr(model, "rs_shrink_gamma_table", None), timestep_value)
        if gamma is None:
            gamma = getattr(model, "rs_shrink_gamma", None)
        delta_eps = cond_eps - uncond_eps
        delta_eps = _apply_scale(delta_eps, gamma)
        guided_eps = uncond_eps + cfg_scale * delta_eps
    elif bool(getattr(model, "rs_ner_enable", False)):
        k_delta = _lookup_scale(getattr(model, "rs_ner_k_delta", None), timestep_value)
        delta_eps = cond_eps - uncond_eps
        delta_eps = _apply_scale(delta_eps, k_delta)
        guided_eps = uncond_eps + cfg_scale * delta_eps
    elif bool(getattr(model, "bs_ner_enable", False)):
        ku_scale = _lookup_scale(getattr(model, "bs_ner_ku", None), timestep_value)
        kc_scale = _lookup_scale(getattr(model, "bs_ner_kc", None), timestep_value)
        uncond_eps = _apply_scale(uncond_eps, ku_scale)
        cond_eps = _apply_scale(cond_eps, kc_scale)
        guided_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
    else:
        guided_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)

    eps_out = torch.cat([guided_eps, guided_eps], dim=0)
    packed = torch.cat([eps_out, rest], dim=1)
    meta = {
        "guided_eps": guided_eps.detach(),
        "raw_model_out": raw_model_out,
    }
    return packed, meta


def ddim_or_iddpm_step(scheduler, sampler_type, model_forward, img, t, model_kwargs):
    if sampler_type == "ddim":
        return scheduler.ddim_sample(
            model_forward,
            img,
            t,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            eta=0.0,
        )

    p_mean_var = scheduler.p_mean_variance(
        model_forward,
        img,
        t,
        clip_denoised=False,
        model_kwargs=model_kwargs,
    )
    noise = torch.randn_like(img)
    nonzero_mask = (t != 0).float().view(-1, *([1] * (len(img.shape) - 1)))
    sample = p_mean_var["mean"] + nonzero_mask * torch.exp(0.5 * p_mean_var["log_variance"]) * noise
    return {
        "sample": sample,
        "pred_xstart": p_mean_var["pred_xstart"],
        "model_output": p_mean_var.get("extra", None),
    }


def apply_ibc_bias(img, bias):
    if bias is None:
        return img
    half = img.shape[0] // 2
    corrected_half = img[:half] - bias.to(device=img.device, dtype=img.dtype)
    return torch.cat([corrected_half, corrected_half], dim=0)


def save_bias_payload(bias_sum, bias_count, save_path, meta):
    ensure_dir(os.path.dirname(save_path))
    bias = {}
    for timestep, tensor_sum in bias_sum.items():
        count = max(int(bias_count[timestep]), 1)
        bias[int(timestep)] = (tensor_sum / float(count)).cpu()
    payload = {
        "type": "ibc_bias",
        "bias": bias,
        "counts": {int(k): int(v) for k, v in bias_count.items()},
        "timesteps": sorted([int(k) for k in bias.keys()], reverse=True),
        "meta": meta,
    }
    torch.save(payload, save_path)
    return payload


def load_ibc_bias(path):
    payload = torch.load(path, map_location="cpu")
    bias = payload.get("bias", payload)
    return {int(k): v.float().cpu() for k, v in bias.items()}, payload


def calibrate_ibc_bias(cfg, quant_cfg, scheduler, fp_model, qnn, text_encoder, latent_size, prompts, device, outdir):
    bias_sum = {}
    bias_count = defaultdict(int)
    sampler_type = str(cfg.sampler)
    cfg_scale = float(cfg.scheduler.cfg_scale)

    for start in range(0, len(prompts), cfg.batch_size):
        batch_prompts = prompts[start : start + cfg.batch_size]
        if not batch_prompts:
            continue
        cur_batch = len(batch_prompts)
        logger.info(
            "[IBC-Calib] batch %d/%d prompts=%d-%d",
            start // cfg.batch_size + 1,
            (len(prompts) + cfg.batch_size - 1) // cfg.batch_size,
            start,
            start + cur_batch - 1,
        )
        torch.manual_seed(cfg.seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed + start)
        z = torch.randn(cur_batch, qnn.in_channels, *latent_size, device=device)
        z = torch.cat([z, z], dim=0)
        fp_img = z.clone()
        q_img = z.clone()
        model_args = prepare_model_args(cfg, batch_prompts, start, text_encoder, device, to_torch_dtype(cfg.dtype))
        fp_forward = partial(forward_with_cfg_record, fp_model, cfg_scale=cfg_scale)
        q_forward = partial(forward_with_cfg_record, qnn, cfg_scale=cfg_scale)

        for i in range(scheduler.num_timesteps - 1, -1, -1):
            raw_t = int(scheduler.timestep_map[i])
            logger.info("[IBC-Calib] step_idx=%d raw_t=%d", i, raw_t)
            half = fp_img.shape[0] // 2
            diff = (q_img[:half] - fp_img[:half]).detach().to(torch.float32)
            if raw_t not in bias_sum:
                bias_sum[raw_t] = diff.sum(dim=0)
            else:
                bias_sum[raw_t] += diff.sum(dim=0)
            bias_count[raw_t] += diff.shape[0]

            t = torch.tensor([i] * fp_img.shape[0], device=device, dtype=torch.long)
            fp_out = ddim_or_iddpm_step(scheduler, sampler_type, fp_forward, fp_img, t, model_args)
            q_out = ddim_or_iddpm_step(scheduler, sampler_type, q_forward, q_img, t, model_args)
            fp_img = fp_out["sample"]
            q_img = q_out["sample"]

    save_path = os.path.join(outdir, "ibc_bias.pt")
    payload = save_bias_payload(
        bias_sum=bias_sum,
        bias_count=bias_count,
        save_path=save_path,
        meta={
            "num_prompts": len(prompts),
            "sampler": sampler_type,
            "num_sampling_steps": int(scheduler.num_timesteps),
            "ptq_config": str(quant_cfg.get("_metadata", {}).get("source", "")),
        },
    )
    return payload, save_path


def save_group_samples(samples, vae, dtype, cfg, save_dir, prefix, start_index, prompts):
    ensure_dir(save_dir)
    decoded = vae.decode(samples.to(dtype))
    saved_paths = []
    for idx, sample in enumerate(decoded):
        sample_id = start_index + idx
        save_path = os.path.join(save_dir, f"{prefix}_sample_{sample_id:04d}")
        save_sample(sample, fps=cfg.fps, save_path=save_path)
        saved_paths.append({"sample_id": sample_id, "prompt": prompts[idx], "path": save_path})
    return saved_paths


def evaluate_ibc(cfg, scheduler, vae, fp_model, qnn, text_encoder, latent_size, prompts, bias_table, observe_blocks, outdir, save_samples=False, eval_mode="all"):
    sampler_type = str(cfg.sampler)
    cfg_scale = float(cfg.scheduler.cfg_scale)
    dtype = to_torch_dtype(cfg.dtype)
    ibc_only = str(eval_mode) == "ibc_only"

    fp_recorder = None
    q_recorder = None
    ibc_recorder = HiddenStateRecorder(qnn.model, observe_blocks, expected_batch_size=cfg.batch_size)
    if not ibc_only:
        fp_recorder = HiddenStateRecorder(fp_model, observe_blocks, expected_batch_size=cfg.batch_size)
        q_recorder = HiddenStateRecorder(qnn.model, observe_blocks, expected_batch_size=cfg.batch_size)
        fp_recorder.attach()
        q_recorder.attach()
    ibc_recorder.attach()

    metrics = []
    generated = {"sq_qr_ibc": []} if ibc_only else {"fp": [], "sq_qr": [], "sq_qr_ibc": []}
    sample_index = 0

    for start in range(0, len(prompts), cfg.batch_size):
        batch_prompts = prompts[start : start + cfg.batch_size]
        if not batch_prompts:
            continue
        cur_batch = len(batch_prompts)
        logger.info(
            "[IBC-Eval] batch %d/%d prompts=%d-%d",
            start // cfg.batch_size + 1,
            (len(prompts) + cfg.batch_size - 1) // cfg.batch_size,
            start,
            start + cur_batch - 1,
        )
        torch.manual_seed(cfg.seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed + start)
        z = torch.randn(cur_batch, qnn.in_channels, *latent_size, device=qnn.device)
        z = torch.cat([z, z], dim=0)
        fp_img = z.clone() if not ibc_only else None
        q_img = z.clone() if not ibc_only else None
        ibc_img = z.clone()
        model_args = prepare_model_args(cfg, batch_prompts, start, text_encoder, qnn.device, dtype)
        fp_forward = partial(forward_with_cfg_record, fp_model, cfg_scale=cfg_scale) if not ibc_only else None
        q_forward = partial(forward_with_cfg_record, qnn, cfg_scale=cfg_scale) if not ibc_only else None
        ibc_forward = partial(forward_with_cfg_record, qnn, cfg_scale=cfg_scale)

        for i in range(scheduler.num_timesteps - 1, -1, -1):
            raw_t = int(scheduler.timestep_map[i])
            logger.info("[IBC-Eval] step_idx=%d raw_t=%d", i, raw_t)
            t = torch.tensor([i] * ibc_img.shape[0], device=qnn.device, dtype=torch.long)
            ibc_bias = bias_table.get(raw_t)
            ibc_input = apply_ibc_bias(ibc_img, ibc_bias)

            fp_hidden = {}
            q_hidden = {}
            fp_out = None
            q_out = None
            if not ibc_only:
                fp_recorder.reset_step()
                fp_out = ddim_or_iddpm_step(scheduler, sampler_type, fp_forward, fp_img, t, model_args)
                fp_hidden = {int(k): v.cpu() for k, v in fp_recorder.step_cache.items()}

                q_recorder.reset_step()
                q_out = ddim_or_iddpm_step(scheduler, sampler_type, q_forward, q_img, t, model_args)
                q_hidden = {int(k): v.cpu() for k, v in q_recorder.step_cache.items()}

            ibc_recorder.reset_step()
            ibc_out = ddim_or_iddpm_step(scheduler, sampler_type, ibc_forward, ibc_input, t, model_args)
            ibc_hidden = {int(k): v.cpu() for k, v in ibc_recorder.step_cache.items()}

            ibc_half = ibc_input[:cur_batch].detach()
            ibc_eps = ibc_out["model_output"]["guided_eps"].detach().cpu()

            block_metrics = []
            row = {
                "batch_start": int(start),
                "prompts": list(batch_prompts),
                "raw_timestep": int(raw_t),
                "step_index": int(i),
                "ibc_bias_applied": bool(ibc_bias is not None),
                "hidden_drift": block_metrics,
            }
            if not ibc_only:
                fp_half = fp_img[:cur_batch].detach()
                q_half = q_img[:cur_batch].detach()
                fp_eps = fp_out["model_output"]["guided_eps"].detach().cpu()
                q_eps = q_out["model_output"]["guided_eps"].detach().cpu()
                for block_idx in observe_blocks:
                    fp_h = fp_hidden.get(block_idx)
                    q_h = q_hidden.get(block_idx)
                    ibc_h = ibc_hidden.get(block_idx)
                    if fp_h is None or q_h is None or ibc_h is None:
                        continue
                    block_metrics.append(
                        {
                            "block_idx": int(block_idx),
                            "sq_qr_hidden_drift": tensor_l2_mean(q_h, fp_h),
                            "sq_qr_ibc_hidden_drift": tensor_l2_mean(ibc_h, fp_h),
                        }
                    )
                row.update(
                    {
                        "sq_qr_latent_drift": tensor_l2_mean(q_half.cpu(), fp_half.cpu()),
                        "sq_qr_ibc_latent_drift": tensor_l2_mean(ibc_half.cpu(), fp_half.cpu()),
                        "sq_qr_noise_error": tensor_l2_mean(q_eps, fp_eps),
                        "sq_qr_ibc_noise_error": tensor_l2_mean(ibc_eps, fp_eps),
                    }
                )
                fp_img = fp_out["sample"]
                q_img = q_out["sample"]
            else:
                row.update(
                    {
                        "sq_qr_ibc_latent_norm": float(torch.linalg.norm(ibc_half.float().reshape(cur_batch, -1), dim=1).mean().item()),
                        "sq_qr_ibc_noise_norm": float(torch.linalg.norm(ibc_eps.float().reshape(cur_batch, -1), dim=1).mean().item()),
                    }
                )
            metrics.append(row)
            ibc_img = ibc_out["sample"]

        if save_samples:
            ibc_final = ibc_img[:cur_batch]
            if not ibc_only:
                fp_final = fp_img[:cur_batch]
                q_final = q_img[:cur_batch]
                generated["fp"].extend(save_group_samples(fp_final, vae, dtype, cfg, os.path.join(outdir, "samples_fp"), "fp", sample_index, batch_prompts))
                generated["sq_qr"].extend(save_group_samples(q_final, vae, dtype, cfg, os.path.join(outdir, "samples_sq_qr"), "sq_qr", sample_index, batch_prompts))
            generated["sq_qr_ibc"].extend(
                save_group_samples(ibc_final, vae, dtype, cfg, os.path.join(outdir, "samples_sq_qr_ibc"), "sq_qr_ibc", sample_index, batch_prompts)
            )
        sample_index += cur_batch

    if fp_recorder is not None:
        fp_recorder.detach()
    if q_recorder is not None:
        q_recorder.detach()
    ibc_recorder.detach()

    if ibc_only:
        summary = {
            "num_steps": len(metrics),
            "num_bias_applied_steps": int(sum(1 for row in metrics if row["ibc_bias_applied"])),
            "sq_qr_ibc_latent_norm": summarize_series([row["sq_qr_ibc_latent_norm"] for row in metrics]),
            "sq_qr_ibc_noise_norm": summarize_series([row["sq_qr_ibc_noise_norm"] for row in metrics]),
        }
        return metrics, summary, generated

    hidden_summary = defaultdict(lambda: {"sq_qr": [], "sq_qr_ibc": []})
    for row in metrics:
        for item in row["hidden_drift"]:
            hidden_summary[item["block_idx"]]["sq_qr"].append(item["sq_qr_hidden_drift"])
            hidden_summary[item["block_idx"]]["sq_qr_ibc"].append(item["sq_qr_ibc_hidden_drift"])

    summary = {
        "num_steps": len(metrics),
        "sq_qr_latent_drift": summarize_series([row["sq_qr_latent_drift"] for row in metrics]),
        "sq_qr_ibc_latent_drift": summarize_series([row["sq_qr_ibc_latent_drift"] for row in metrics]),
        "sq_qr_noise_error": summarize_series([row["sq_qr_noise_error"] for row in metrics]),
        "sq_qr_ibc_noise_error": summarize_series([row["sq_qr_ibc_noise_error"] for row in metrics]),
        "hidden_drift_by_block": {
            int(block_idx): {
                "sq_qr": summarize_series(values["sq_qr"]),
                "sq_qr_ibc": summarize_series(values["sq_qr_ibc"]),
            }
            for block_idx, values in hidden_summary.items()
        },
        "num_bias_applied_steps": int(sum(1 for row in metrics if row["ibc_bias_applied"])),
    }
    return metrics, summary, generated


def main():
    args = parse_args()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    cfg = build_cfg(args)
    quant_cfg = OmegaConf.load(args.ptq_config)
    ensure_dir(args.outdir)

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    prompts = load_prompts(cfg.prompt_path)[: args.num_videos]
    if args.num_calib_prompts is not None:
        calib_prompts = prompts[: args.num_calib_prompts]
    else:
        calib_prompts = prompts[: min(len(prompts), int(quant_cfg.get("ibc", {}).get("calib_num_prompts", 8)))]

    scheduler, vae, fp_model, text_encoder, latent_size = build_base_components(cfg, device, dtype)
    _, _, q_base_model, _, _ = build_base_components(cfg, device, dtype)
    qnn = build_quant_model(
        model=q_base_model,
        quant_cfg=quant_cfg,
        quant_ckpt=args.quant_ckpt,
        dtype=dtype,
        disable_smooth_quant=args.disable_smooth_quant,
        skip_quant_weight=args.skip_quant_weight,
        skip_quant_act=args.skip_quant_act,
    )
    fp_model.cfg_split = bool(quant_cfg.get("cfg_split", False))
    observe_blocks = parse_block_spec(fp_model, args.observe_blocks)

    bias_path = args.ibc_bias_path or quant_cfg.get("ibc", {}).get("bias_path", None) or os.path.join(args.outdir, "ibc_bias.pt")
    bias_payload = None
    if args.mode in ("calibrate", "all"):
        bias_payload, bias_path = calibrate_ibc_bias(
            cfg=cfg,
            quant_cfg=quant_cfg,
            scheduler=scheduler,
            fp_model=fp_model,
            qnn=qnn,
            text_encoder=text_encoder,
            latent_size=latent_size,
            prompts=calib_prompts,
            device=device,
            outdir=args.outdir,
        )

    if args.mode in ("eval", "all"):
        if not os.path.exists(bias_path):
            raise FileNotFoundError(f"IBC bias file not found: {bias_path}")
        bias_table, raw_bias_payload = load_ibc_bias(bias_path)
        metrics, summary, generated = evaluate_ibc(
            cfg=cfg,
            scheduler=scheduler,
            vae=vae,
            fp_model=fp_model,
            qnn=qnn,
            text_encoder=text_encoder,
            latent_size=latent_size,
            prompts=prompts,
            bias_table=bias_table,
            observe_blocks=observe_blocks,
            outdir=args.outdir,
            save_samples=args.save_samples,
            eval_mode=args.eval_mode,
        )
        result_payload = {
            "type": "ibc_eval",
            "config": {
                "model_config": args.config,
                "ptq_config": args.ptq_config,
                "quant_ckpt": args.quant_ckpt,
                "observe_blocks": observe_blocks,
                "num_videos": len(prompts),
                "sampler": str(cfg.sampler),
                "num_sampling_steps": int(cfg.scheduler.num_sampling_steps),
                "cfg_scale": float(cfg.scheduler.cfg_scale),
                "seed": int(cfg.seed),
            },
            "bias_path": bias_path,
            "bias_meta": raw_bias_payload.get("meta", {}),
            "summary": summary,
            "metrics": metrics,
            "generated": generated,
        }
        torch.save(result_payload, os.path.join(args.outdir, "ibc_eval_metrics.pt"))
        with open(os.path.join(args.outdir, "ibc_eval_summary.json"), "w", encoding="utf-8") as f:
            json.dump(result_payload["summary"], f, indent=2, ensure_ascii=False)

    if bias_payload is not None:
        with open(os.path.join(args.outdir, "ibc_bias_meta.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "bias_path": bias_path,
                    "timesteps": bias_payload["timesteps"],
                    "counts": bias_payload["counts"],
                    "meta": bias_payload["meta"],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )


if __name__ == "__main__":
    main()
