import argparse
import json
import os
from functools import partial

import torch
from mmengine.config import Config
from mmengine.runner import set_random_seed
from omegaconf import OmegaConf

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.misc import to_torch_dtype
from qdiff.models.quant_model import QuantModel
from qdiff.quantizer.dynamic_quantizer import DynamicActQuantizer
from qdiff.quantizer.base_quantizer import BaseQuantizer
from qdiff.utils import load_quant_params


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate RS-NER residual-specific scale tables.")
    parser.add_argument("config", type=str, help="Path to OpenSora inference config.")
    parser.add_argument("--ptq-config", type=str, required=True, help="Path to PTQ yaml config.")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to model checkpoint.")
    parser.add_argument("--quant_ckpt", type=str, required=True, help="Path to quant checkpoint.")
    parser.add_argument("--outdir", type=str, required=True, help="Directory to save RS-NER stats.")
    parser.add_argument("--prompt_path", type=str, required=True, help="Calibration prompt txt path.")
    parser.add_argument("--num_prompts", type=int, default=16, help="Number of calibration prompts.")
    parser.add_argument("--seed", type=int, default=42, help="Calibration seed.")
    parser.add_argument("--gpu", type=str, default="0", help="CUDA device id.")
    parser.add_argument("--sampler", type=str, default="iddpm", choices=["iddpm", "ddim"], help="Sampler type.")
    parser.add_argument("--num_sampling_steps", type=int, default=20, help="Sampling steps.")
    parser.add_argument("--cfg_scale", type=float, default=None, help="CFG scale override.")
    parser.add_argument("--dtype", type=str, default=None, help="Override dtype, e.g. fp16.")
    parser.add_argument("--batch_size", type=int, default=1, help="Calibration batch size.")
    parser.add_argument("--lambda_reg", type=float, default=1e-6, help="Least-squares regularizer.")
    parser.add_argument("--shrink_alpha", type=float, default=0.1, help="Shrink raw scalar K toward 1 via 1 + alpha * (K_raw - 1).")
    parser.add_argument("--energy_keep_ratio", type=float, default=0.3, help="Keep correction only on the top ratio of high-energy timesteps.")
    parser.add_argument("--disable_smooth_quant", action="store_true", help="Disable smooth quant in quant model.")
    return parser.parse_args()


def load_prompts(prompt_path: str, num_prompts: int):
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f.readlines() if line.strip()]
    return prompts[:num_prompts]


def build_common_runtime(args):
    cfg = Config.fromfile(args.config)
    cfg.model["from_pretrained"] = args.ckpt_path
    cfg.prompt_path = args.prompt_path
    cfg.seed = args.seed
    cfg.batch_size = args.batch_size
    cfg.scheduler["num_sampling_steps"] = args.num_sampling_steps
    if args.cfg_scale is not None:
        cfg.scheduler["cfg_scale"] = args.cfg_scale
    if args.dtype is not None:
        cfg.dtype = args.dtype

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    base_model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        caption_channels=4096,
        model_max_length=cfg.text_encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=False,
    )
    text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
    text_encoder.y_embedder = base_model.y_embedder

    vae = vae.to(device, dtype).eval()
    base_model = base_model.to(device, dtype).eval()
    return cfg, scheduler, vae, base_model, text_encoder, latent_size, device, dtype


def setup_quant_model(fp_model, quant_cfg, args, dtype):
    qnn = QuantModel(
        model=fp_model,
        weight_quant_params=quant_cfg.quant.weight.quantizer,
        act_quant_params=quant_cfg.quant.activation.quantizer,
    )
    qnn.cfg_split = bool(quant_cfg.get("cfg_split", False))
    qnn.set_quant_state(False, False)
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)

    fp_layer_list = []
    if getattr(args, "part_fp", False) and quant_cfg.get("part_fp_list", None) is not None:
        with open(quant_cfg.part_fp_list, "r", encoding="utf-8") as f:
            fp_layer_list = [line.strip() for line in f.readlines() if line.strip()]

    aq_params = quant_cfg.quant.activation.quantizer
    if getattr(aq_params, "smooth_quant", None) and aq_params.smooth_quant.enable and not args.disable_smooth_quant:
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        if fp_layer_list:
            qnn.set_layer_smooth_quant(
                model=qnn,
                module_name_list=fp_layer_list,
                smooth_quant=False,
                smooth_quant_running_stat=False,
            )

    qnn.set_quant_state(True, True)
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
    load_quant_params(qnn, args.quant_ckpt)
    for module in qnn.modules():
        if not isinstance(module, BaseQuantizer):
            continue
        if isinstance(module, DynamicActQuantizer):
            continue
        if getattr(module, "delta_list", None) is None or getattr(module, "zero_point_list", None) is None:
            module.init_done = False
            module.delta = None
            module.zero_point = None
    qnn.bs_ner_enable = False
    qnn.rs_ner_enable = False
    qnn.cuda()
    qnn.eval()
    qnn.to(dtype)
    return qnn


class BranchNoiseCollector:
    def __init__(self):
        self.current_records = []

    def clear(self):
        self.current_records = []

    def append(self, timestep, cond_eps, uncond_eps):
        self.current_records.append(
            {
                "timestep": int(timestep),
                "cond_eps": cond_eps.detach().cpu(),
                "uncond_eps": uncond_eps.detach().cpu(),
            }
        )


def forward_with_branch_capture(model, collector, x, timestep, y, cfg_scale, return_trajectory=False, **kwargs):
    cfg_split = model.cfg_split if hasattr(model, "cfg_split") else False
    if cfg_split:
        y_shape = y.shape
        y = y.reshape([2, y_shape[0] // 2] + list(y_shape[1:]))
        timestep = timestep.reshape([2, -1])
        y_cond, y_uncond = y.unbind(0)
        t_cond, t_uncond = timestep.unbind(0)
        half = x[: len(x) // 2]
        model_output_cond = model.forward(half, t_cond, y_cond, **kwargs)
        model_output_uncond = model.forward(half, t_uncond, y_uncond, **kwargs)
        model_out = torch.cat([model_output_cond, model_output_uncond], dim=0)
        timestep_value = int(t_cond.reshape(-1)[0].item())
    else:
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = model.forward(combined, timestep, y, **kwargs)
        timestep_value = int(timestep.reshape(-1)[0].item())

    save_model_out = model_out
    model_out = model_out["x"] if isinstance(model_out, dict) else model_out
    eps, rest = model_out[:, :3], model_out[:, 3:]
    cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
    collector.append(timestep_value, cond_eps, uncond_eps)
    half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
    eps = torch.cat([half_eps, half_eps], dim=0)
    if return_trajectory:
        return torch.cat([eps, rest], dim=1), save_model_out
    return torch.cat([eps, rest], dim=1)


def build_model_args(text_encoder, prompts, cfg, device, dtype):
    n = len(prompts)
    model_args = text_encoder.encode(prompts)
    y_null = text_encoder.null(n)
    model_args["y"] = torch.cat([model_args["y"], y_null], 0)

    if cfg.get("multi_resolution", False):
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(len(prompts), 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(len(prompts), 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    return model_args


def collect_reference_calib_data(fp_model, scheduler, text_encoder, prompts, device, latent_channels, latent_size, cfg, dtype, init_noise, sampler_type):
    model_args = build_model_args(text_encoder, prompts, cfg, device, dtype)
    z = init_noise.to(device)
    z = torch.cat([z, z], dim=0)
    if sampler_type == "ddim":
        samples, calib_data, _ = scheduler.ddim_sample_loop(
            partial(forward_with_branch_capture, fp_model, BranchNoiseCollector(), cfg_scale=scheduler.cfg_scale, return_trajectory=True),
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs=model_args,
            progress=True,
            return_trajectory=True,
            device=device,
        )
    else:
        print("[RS-NER] iddpm does not expose return_trajectory in this codebase; fallback to DDIM reference trajectory for calibration.")
        samples, calib_data, _ = scheduler.ddim_sample_loop(
            partial(forward_with_branch_capture, fp_model, BranchNoiseCollector(), cfg_scale=scheduler.cfg_scale, return_trajectory=True),
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs=model_args,
            progress=True,
            return_trajectory=True,
            device=device,
        )
    del samples
    return calib_data, model_args


def replay_branch_records_on_calib_data(model, calib_data, model_args, collector, cfg_scale):
    collector.clear()
    device = next(model.parameters()).device
    timesteps = calib_data["ts"]
    step_order = sorted(
        range(timesteps.shape[0]),
        key=lambda idx: int(timesteps[idx].reshape(-1)[0].item()),
        reverse=True,
    )
    for step_idx in step_order:
        y_step = calib_data["cond_emb"][step_idx].to(device)
        step_kwargs = {}
        if "mask" in calib_data:
            step_mask = calib_data["mask"][step_idx].to(device)
            # The saved trajectory expands mask to match CFG-stacked y (2B),
            # while replay with cfg_split expects the original single-branch mask (B).
            if step_mask.shape[0] == y_step.shape[0] and step_mask.shape[0] % 2 == 0:
                step_mask = step_mask[: step_mask.shape[0] // 2]
            step_kwargs["mask"] = step_mask
        if "data_info" in model_args:
            step_kwargs["data_info"] = {
                key: value.to(device)
                for key, value in model_args["data_info"].items()
            }
        forward_with_branch_capture(
            model,
            collector,
            calib_data["xs"][step_idx].to(device),
            calib_data["ts"][step_idx].to(device),
            y_step,
            cfg_scale=cfg_scale,
            return_trajectory=False,
            **step_kwargs,
        )
    return list(collector.current_records)


def _accumulate_residual_stats(stats_dict, records_q, records_fp):
    if len(records_q) != len(records_fp):
        raise ValueError(f"RS-NER record length mismatch: quant={len(records_q)} fp={len(records_fp)}")
    for rec_q, rec_fp in zip(records_q, records_fp):
        timestep = int(rec_q["timestep"])
        if timestep != int(rec_fp["timestep"]):
            raise ValueError(f"RS-NER timestep mismatch: quant={timestep} fp={int(rec_fp['timestep'])}")
        delta_q = rec_q["cond_eps"].float() - rec_q["uncond_eps"].float()
        delta_fp = rec_fp["cond_eps"].float() - rec_fp["uncond_eps"].float()
        reduce_dims = tuple(i for i in range(delta_q.dim()) if i != 1)
        numerator = (delta_q * delta_fp).sum(dim=reduce_dims)
        denominator = delta_q.pow(2).sum(dim=reduce_dims)
        if timestep not in stats_dict["k_delta_channel"]:
            stats_dict["k_delta_channel"][timestep] = {
                "numerator": numerator,
                "denominator": denominator,
            }
        else:
            stats_dict["k_delta_channel"][timestep]["numerator"] += numerator
            stats_dict["k_delta_channel"][timestep]["denominator"] += denominator

        scalar_numerator = numerator.sum()
        scalar_denominator = denominator.sum()
        energy_fp = delta_fp.pow(2).sum()
        if timestep not in stats_dict["k_delta_scalar"]:
            stats_dict["k_delta_scalar"][timestep] = {
                "numerator": scalar_numerator,
                "denominator": scalar_denominator,
                "energy_fp": energy_fp,
            }
        else:
            stats_dict["k_delta_scalar"][timestep]["numerator"] += scalar_numerator
            stats_dict["k_delta_scalar"][timestep]["denominator"] += scalar_denominator
            stats_dict["k_delta_scalar"][timestep]["energy_fp"] += energy_fp


def _summarize_raw_channel_k(raw_k_by_timestep):
    summary = {}
    for timestep, raw_k in raw_k_by_timestep.items():
        raw_k = raw_k.float().reshape(-1)
        summary[int(timestep)] = {
            "mean": float(raw_k.mean().item()),
            "std": float(raw_k.std(unbiased=False).item()),
            "min": float(raw_k.min().item()),
            "max": float(raw_k.max().item()),
            "neg_ratio": float((raw_k < 0).float().mean().item()),
            "lt_0_5_ratio": float((raw_k < 0.5).float().mean().item()),
        }
    return summary


def _build_scalar_rs_ner(stats, lambda_reg, shrink_alpha, energy_keep_ratio):
    all_timesteps = sorted(stats["k_delta_scalar"].keys(), reverse=True)
    raw_k_channel = {}
    raw_k_scalar = {}
    energy_per_timestep = {}
    for timestep in all_timesteps:
        channel_entry = stats["k_delta_channel"][timestep]
        scalar_entry = stats["k_delta_scalar"][timestep]
        raw_k_channel[timestep] = channel_entry["numerator"] / (channel_entry["denominator"] + lambda_reg)
        raw_k_scalar[timestep] = scalar_entry["numerator"] / (scalar_entry["denominator"] + lambda_reg)
        energy_per_timestep[timestep] = float(scalar_entry["energy_fp"].item())

    keep_count = max(1, int(round(len(all_timesteps) * float(energy_keep_ratio)))) if all_timesteps else 0
    sorted_by_energy = sorted(all_timesteps, key=lambda t: energy_per_timestep[t], reverse=True)
    active_timesteps = set(sorted_by_energy[:keep_count])

    final_k_scalar = {}
    for timestep in all_timesteps:
        raw_scalar = float(raw_k_scalar[timestep].item())
        if timestep == 0 or timestep not in active_timesteps:
            final_k_scalar[timestep] = torch.ones(1, dtype=torch.float32)
        else:
            shrunk = 1.0 + float(shrink_alpha) * (raw_scalar - 1.0)
            final_k_scalar[timestep] = torch.tensor([shrunk], dtype=torch.float32)
    return all_timesteps, raw_k_channel, raw_k_scalar, energy_per_timestep, active_timesteps, final_k_scalar


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(args.outdir, exist_ok=True)
    set_random_seed(seed=args.seed)

    cfg, scheduler, vae, fp_model, text_encoder, latent_size, device, dtype = build_common_runtime(args)
    _, _, _, quant_base_model, _, _, _, _ = build_common_runtime(args)
    prompts = load_prompts(args.prompt_path, args.num_prompts)
    quant_cfg = OmegaConf.load(args.ptq_config)
    q_model = setup_quant_model(quant_base_model, quant_cfg, args, dtype)
    fp_model.cfg_split = bool(quant_cfg.get("cfg_split", False))
    fp_model.bs_ner_enable = False
    fp_model.rs_ner_enable = False

    stats = {"k_delta_channel": {}, "k_delta_scalar": {}}
    collector_fp = BranchNoiseCollector()
    collector_q = BranchNoiseCollector()

    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start : start + args.batch_size]
        init_noise = torch.randn(len(batch_prompts), vae.out_channels, *latent_size, device=device, dtype=dtype)
        calib_data, model_args = collect_reference_calib_data(
            fp_model,
            scheduler,
            text_encoder,
            batch_prompts,
            device,
            vae.out_channels,
            latent_size,
            cfg,
            dtype,
            init_noise=init_noise.clone(),
            sampler_type=args.sampler,
        )
        fp_records = replay_branch_records_on_calib_data(
            fp_model,
            calib_data,
            model_args,
            collector_fp,
            scheduler.cfg_scale,
        )
        if hasattr(q_model, "reset_dynamic_activation_runtime_state"):
            q_model.reset_dynamic_activation_runtime_state()
        q_records = replay_branch_records_on_calib_data(
            q_model,
            calib_data,
            model_args,
            collector_q,
            scheduler.cfg_scale,
        )
        _accumulate_residual_stats(stats, q_records, fp_records)

    lambda_reg = float(args.lambda_reg)
    all_timesteps, raw_k_channel, raw_k_scalar, energy_per_timestep, active_timesteps, k_delta = _build_scalar_rs_ner(
        stats=stats,
        lambda_reg=lambda_reg,
        shrink_alpha=float(args.shrink_alpha),
        energy_keep_ratio=float(args.energy_keep_ratio),
    )
    raw_channel_summary = _summarize_raw_channel_k(raw_k_channel)

    diagnostic_json = {
        str(int(timestep)): {
            "raw_scalar_k": float(raw_k_scalar[timestep].item()),
            "final_scalar_k": float(k_delta[timestep].item()),
            "energy_fp": float(energy_per_timestep[timestep]),
            "active": bool(timestep in active_timesteps),
            **raw_channel_summary[int(timestep)],
        }
        for timestep in all_timesteps
    }
    diagnostic_path = os.path.join(args.outdir, "rs_ner_raw_stats.json")
    with open(diagnostic_path, "w", encoding="utf-8") as f:
        json.dump(diagnostic_json, f, indent=2, ensure_ascii=False)

    save_path = os.path.join(args.outdir, "rs_ner_stats.pt")
    torch.save(
        {
            "K_delta": {int(k): v.cpu() for k, v in k_delta.items()},
            "K_delta_raw_scalar": {int(k): raw_k_scalar[k].reshape(1).cpu() for k in all_timesteps},
            "K_delta_raw_channel": {int(k): raw_k_channel[k].cpu() for k in all_timesteps},
            "energy_fp": {int(k): float(v) for k, v in energy_per_timestep.items()},
            "active_timesteps": [int(t) for t in sorted(active_timesteps, reverse=True)],
            "timesteps": [int(t) for t in all_timesteps],
            "meta": {
                "num_prompts": len(prompts),
                "batch_size": int(args.batch_size),
                "seed": int(args.seed),
                "sampler": str(args.sampler),
                "num_sampling_steps": int(args.num_sampling_steps),
                "lambda_reg": lambda_reg,
                "shrink_alpha": float(args.shrink_alpha),
                "energy_keep_ratio": float(args.energy_keep_ratio),
                "cfg_scale": float(scheduler.cfg_scale),
            },
        },
        save_path,
    )
    print(f"Saved RS-NER stats to {save_path}")
    print(f"Saved RS-NER raw diagnostics to {diagnostic_path}")
    for timestep in all_timesteps:
        raw_stats = raw_channel_summary[int(timestep)]
        print(
            "RS-NER "
            f"t={int(timestep)} "
            f"raw_scalar={float(raw_k_scalar[timestep].item()):.6f} "
            f"final_scalar={float(k_delta[timestep].item()):.6f} "
            f"energy={float(energy_per_timestep[timestep]):.6f} "
            f"active={bool(timestep in active_timesteps)} "
            f"mean={raw_stats['mean']:.6f} std={raw_stats['std']:.6f} "
            f"min={raw_stats['min']:.6f} max={raw_stats['max']:.6f} "
            f"neg_ratio={raw_stats['neg_ratio']:.6f} "
            f"lt0.5_ratio={raw_stats['lt_0_5_ratio']:.6f}"
        )


if __name__ == "__main__":
    main()
