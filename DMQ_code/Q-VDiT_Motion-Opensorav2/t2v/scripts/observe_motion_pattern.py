import argparse
import csv
import gc
import json
import os
import random
import sys
from functools import partial

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
T2V_ROOT = os.path.join(REPO_ROOT, "t2v")
if T2V_ROOT not in sys.path:
    sys.path.insert(0, T2V_ROOT)

TORCH_DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect noise predictions and STDiT hidden features for motion-pattern observation."
    )
    parser.add_argument("config", help="OpenSora inference config.")
    parser.add_argument("--mode", choices=["fp", "quant"], required=True)
    parser.add_argument("--bit_label", default=None, help="Label saved in metadata, e.g. FP, W8, W4.")
    parser.add_argument("--ckpt_path", required=True, help="Split OpenSora checkpoint path.")
    parser.add_argument("--outdir", required=True, help="Directory to save observation tensors.")
    parser.add_argument("--prompt_path", default=None)
    parser.add_argument("--prompt_groups", default=None, help="Optional CSV with prompt_id,prompt_text,motion_group.")
    parser.add_argument("--precompute_text_embeds", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_videos", type=int, default=None)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--sampler", default="ddim")
    parser.add_argument("--num_sampling_steps", type=int, default=None)
    parser.add_argument("--cfg_scale", type=float, default=None)
    parser.add_argument("--dtype", default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--layers", default=None, help="Comma-separated STDiT block indices. Default: first/middle/last.")
    parser.add_argument(
        "--step_indices",
        default=None,
        help="Comma-separated 0-based denoising iteration indices. Default: 9 evenly spaced steps.",
    )
    parser.add_argument("--feature_dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--save_latents", action="store_true", help="Save scheduler-updated x_{t-1} latents.")
    parser.add_argument("--save_videos", action="store_true", help="Decode and save final generated videos.")
    parser.add_argument(
        "--vae_micro_batch_size",
        type=int,
        default=None,
        help="Override VAE frame-level micro-batch size for video decoding.",
    )

    # Quantization-specific options. Defaults mirror t2v/scripts/quant_txt2video.py.
    parser.add_argument("--quant_dir", default=None, help="Directory containing config.yaml and ckpt.pth.")
    parser.add_argument("--calib_config", default=None)
    parser.add_argument("--quant_ckpt", default=None)
    parser.add_argument("--dataset_type", default="opensora")
    parser.add_argument("--part_quant", action="store_true")
    parser.add_argument("--part_fp", action="store_true")
    parser.add_argument("--skip_quant_weight", action="store_true")
    parser.add_argument("--skip_quant_act", action="store_true")
    parser.add_argument("--quant_ratio", type=float, default=1.0)
    parser.add_argument("--fp_ratio", type=float, default=1.0)
    parser.add_argument("--time_mp_config_weight", default=None)
    parser.add_argument("--time_mp_config_act", default=None)
    return parser.parse_args()


def parse_int_list(value):
    if value is None or value == "":
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def default_step_indices(num_steps, max_count=9):
    if num_steps <= max_count:
        return list(range(num_steps))
    values = []
    for idx in range(max_count):
        values.append(round(idx * (num_steps - 1) / (max_count - 1)))
    return sorted(set(values))


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def load_prompt_groups(path):
    by_id = {}
    by_text = {}
    if path is None:
        return by_id, by_text
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            group = (row.get("motion_group") or "unknown").strip() or "unknown"
            prompt_id = (row.get("prompt_id") or "").strip()
            prompt_text = (row.get("prompt_text") or "").strip()
            if prompt_id:
                by_id[int(prompt_id)] = group
            if prompt_text:
                by_text[prompt_text] = group
    return by_id, by_text


def merge_runtime_config(args):
    from mmengine.config import Config

    cfg = Config.fromfile(args.config)
    if not hasattr(cfg, "multi_resolution"):
        cfg["multi_resolution"] = False
    cfg.model["from_pretrained"] = args.ckpt_path
    if args.prompt_path is not None:
        cfg.prompt_path = args.prompt_path
    if args.precompute_text_embeds is not None:
        cfg.precompute_text_embeds = args.precompute_text_embeds
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_sampling_steps is not None:
        cfg.scheduler["num_sampling_steps"] = args.num_sampling_steps
    if args.cfg_scale is not None:
        cfg.scheduler["cfg_scale"] = args.cfg_scale
    if args.dtype is not None:
        cfg.dtype = args.dtype
    cfg.seed = args.seed
    cfg.sampler = args.sampler
    cfg.outdir = args.outdir
    cfg.save_dir = os.path.join(args.outdir, "generated_videos")
    return cfg


def get_device(gpu):
    if not torch.cuda.is_available():
        return "cpu"
    first_gpu = int(str(gpu).split(",")[0])
    torch.cuda.set_device(first_gpu)
    return "cuda"


def build_base_components(cfg, device, dtype):
    from opensora.registry import MODELS, SCHEDULERS, build_module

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
    if cfg.get("precompute_text_embeds", None) is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder
    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()
    return scheduler, model, text_encoder, vae, latent_size


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_quant_model(model, args, dtype):
    from qdiff.models.quant_model import QuantModel
    from qdiff.utils import load_quant_params

    quant_dir = args.quant_dir
    calib_config = args.calib_config
    quant_ckpt = args.quant_ckpt
    if calib_config is None and quant_dir is not None:
        calib_config = os.path.join(quant_dir, "config.yaml")
    if quant_ckpt is None and quant_dir is not None:
        quant_ckpt = os.path.join(quant_dir, "ckpt.pth")
    if calib_config is None or quant_ckpt is None:
        raise ValueError("--mode quant requires --quant_dir or both --calib_config and --quant_ckpt")

    config = OmegaConf.load(calib_config)
    wq_params = config.quant.weight.quantizer
    aq_params = config.quant.activation.quantizer
    weight_optim_cfg = config.quant.weight.get("optimization", None)
    if weight_optim_cfg is not None:
        wq_params["use_lora"] = weight_optim_cfg.get("use_lora", weight_optim_cfg.get("optimize_lora", True))
    use_weight_quant = bool(wq_params)
    use_act_quant = bool(aq_params)
    if args.skip_quant_weight:
        use_weight_quant = False
    if args.skip_quant_act:
        use_act_quant = False
    if config.get("mixed_precision", False) and use_weight_quant:
        wq_params["mixed_precision"] = config.mixed_precision

    qnn = QuantModel(model=model, weight_quant_params=wq_params, act_quant_params=aq_params)
    qnn.cuda()
    qnn.eval()
    qnn.cfg_split = config.get("cfg_split", False)
    qnn.set_quant_state(False, False)
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)

    quant_layer_list = None
    if args.part_quant:
        quant_layer_list = list(torch.load(config.part_quant_list))
        quant_layer_list = quant_layer_list[: int(len(quant_layer_list) * args.quant_ratio)]

    fp_layer_list = []
    if args.part_fp:
        with open(config.part_fp_list, "r") as f:
            fp_layer_list = [line.strip() for line in f.readlines() if line.strip()]
        fp_layer_list = fp_layer_list[: int(len(fp_layer_list) * args.fp_ratio)]

    smooth_quant = getattr(getattr(aq_params, "smooth_quant", None), "enable", False) if aq_params else False
    if smooth_quant:
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        if fp_layer_list:
            qnn.set_layer_smooth_quant(
                model=qnn,
                module_name_list=fp_layer_list,
                smooth_quant=False,
                smooth_quant_running_stat=False,
            )

    if args.part_quant:
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=quant_layer_list,
            quant_level="per_layer",
            weight_quant=use_weight_quant,
            act_quant=use_act_quant,
            prefix="",
        )
    elif args.part_fp:
        qnn.set_quant_state(use_weight_quant, use_act_quant)
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=fp_layer_list,
            quant_level="per_layer",
            weight_quant=False,
            act_quant=False,
            prefix="",
        )
    else:
        qnn.set_quant_state(use_weight_quant, use_act_quant)

    if use_weight_quant and wq_params.n_bits <= 4:
        if args.time_mp_config_weight is None:
            raise ValueError("Weight bitwidth <= 4 requires --time_mp_config_weight")
        qnn.load_bitwidth_config(model=qnn, bit_config=load_yaml(args.time_mp_config_weight), bit_type="weight")
    if use_act_quant and aq_params.n_bits <= 6:
        if args.time_mp_config_act is None:
            raise ValueError("Activation bitwidth <= 6 requires --time_mp_config_act")
        qnn.load_bitwidth_config(model=qnn, bit_config=load_yaml(args.time_mp_config_act), bit_type="act")

    qnn.set_quant_init_done("weight")
    qnn.set_quant_init_done("activation")
    load_quant_params(qnn, quant_ckpt)
    qnn.cuda()
    qnn.to(dtype)
    qnn.eval()
    qnn.timestep_wise_quant = False
    return qnn, {"calib_config": calib_config, "quant_ckpt": quant_ckpt}


class FeatureTracer:
    def __init__(self, inner_model, layers, feature_dtype):
        self.inner_model = inner_model
        self.layers = layers
        self.feature_dtype = feature_dtype
        self.buffers = {layer: [] for layer in layers}
        self.handles = []
        for layer in layers:
            self.handles.append(inner_model.blocks[layer].register_forward_hook(self._hook(layer)))

    def _hook(self, layer):
        def hook(_module, _inputs, output):
            value = output["x"] if isinstance(output, dict) else output
            self.buffers[layer].append(value.detach())

        return hook

    def pop_step(self, batch_size, keep):
        step_features = {}
        for layer in self.layers:
            captures = self.buffers[layer]
            self.buffers[layer] = []
            if not keep:
                continue
            if len(captures) == 0:
                raise RuntimeError(f"No feature captured for layer {layer}")
            if len(captures) > 2:
                raise RuntimeError(f"Layer {layer} captured {len(captures)} tensors in one denoising step")
            feat = captures[0]
            if feat.shape[0] >= 2 * batch_size:
                feat = feat[:batch_size]
            elif feat.shape[0] != batch_size:
                raise RuntimeError(f"Unexpected feature batch shape {tuple(feat.shape)} for batch {batch_size}")
            feat = feat.reshape(
                batch_size,
                self.inner_model.num_temporal,
                self.inner_model.num_spatial,
                feat.shape[-1],
            )
            step_features[str(layer)] = feat.detach().to("cpu", dtype=self.feature_dtype).contiguous()
        return step_features

    def close(self):
        for handle in self.handles:
            handle.remove()


def select_guided_eps(raw_model_output, latent_channels, batch_size, cfg_scale):
    raw = raw_model_output["x"] if isinstance(raw_model_output, dict) else raw_model_output
    eps = raw[:, :latent_channels]
    if eps.shape[0] < 2 * batch_size:
        raise RuntimeError(f"Expected CFG model output batch >= {2 * batch_size}, got {eps.shape[0]}")
    cond_eps = eps[:batch_size]
    uncond_eps = eps[batch_size : 2 * batch_size]
    guided_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
    return guided_eps.detach()


def build_model_args(cfg, device, dtype):
    model_args = {}
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["precompute_text_embeds"] = torch.load(cfg.precompute_text_embeds)
    return model_args


def prepare_text_args(text_encoder, prompts, batch_ids, model_args_base):
    n = len(prompts)
    if "precompute_text_embeds" in model_args_base:
        text_embeds = model_args_base["precompute_text_embeds"]
        choose_idx = torch.arange(batch_ids[0], batch_ids[0] + n)
        model_args = text_embeds.copy()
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
        model_args["y"] = torch.cat([model_args["y"], y_null], 0)

    extra_args = model_args_base.copy()
    extra_args.pop("precompute_text_embeds", None)
    model_args.update(extra_args)
    return model_args


def scheduler_timesteps_for_indices(scheduler, step_indices):
    indices = list(range(scheduler.num_timesteps))[::-1]
    values = []
    for step_idx in step_indices:
        internal_t = indices[step_idx]
        if hasattr(scheduler, "timestep_map"):
            values.append(int(scheduler.timestep_map[internal_t]))
        else:
            values.append(int(internal_t))
    return values


def save_index(index_rows, outdir):
    path = os.path.join(outdir, "artifacts_index.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["prompt_id", "prompt_text", "motion_group", "seed", "bit", "artifact_path", "video_path"],
        )
        writer.writeheader()
        writer.writerows(index_rows)


def main():
    args = parse_args()
    cfg = merge_runtime_config(args)
    if cfg.sampler != "ddim":
        raise ValueError("Observation collection currently requires DDIM sampler because it records per-step outputs.")

    os.makedirs(args.outdir, exist_ok=True)
    tensor_dir = os.path.join(args.outdir, "tensors")
    video_dir = os.path.join(args.outdir, "generated_videos")
    os.makedirs(tensor_dir, exist_ok=True)
    if args.save_videos:
        os.makedirs(video_dir, exist_ok=True)

    device = get_device(args.gpu)
    dtype = TORCH_DTYPES[cfg.dtype]
    feature_dtype = TORCH_DTYPES[args.feature_dtype]
    set_random_seed(seed=cfg.seed)

    scheduler, model, text_encoder, vae, latent_size = build_base_components(cfg, device, dtype)
    if args.save_videos and args.vae_micro_batch_size is not None and hasattr(vae, "micro_batch_size"):
        vae.micro_batch_size = args.vae_micro_batch_size
    quant_info = {}
    if args.mode == "quant":
        model, quant_info = build_quant_model(model, args, dtype)

    inner_model = model.model if args.mode == "quant" else model
    layers = parse_int_list(args.layers)
    if layers is None:
        layers = sorted(set([0, inner_model.depth // 2, inner_model.depth - 1]))
    for layer in layers:
        if layer < 0 or layer >= inner_model.depth:
            raise ValueError(f"Layer {layer} is out of range for depth {inner_model.depth}")

    step_indices = parse_int_list(args.step_indices)
    if step_indices is None:
        step_indices = default_step_indices(scheduler.num_timesteps)
    for step_idx in step_indices:
        if step_idx < 0 or step_idx >= scheduler.num_timesteps:
            raise ValueError(f"Step index {step_idx} is out of range for {scheduler.num_timesteps} sampling steps")
    step_set = set(step_indices)
    scheduler_timesteps = scheduler_timesteps_for_indices(scheduler, step_indices)

    prompts = load_prompts(cfg.prompt_path)
    if args.num_videos is not None:
        prompts = prompts[: args.num_videos]
    group_by_id, group_by_text = load_prompt_groups(args.prompt_groups)
    model_args_base = build_model_args(cfg, device, dtype)
    z_size = (vae.out_channels, *latent_size)
    cfg_scale = float(cfg.scheduler["cfg_scale"])
    bit_label = args.bit_label or ("FP" if args.mode == "fp" else "QUANT")

    tracer = FeatureTracer(inner_model, layers, feature_dtype)
    index_rows = []
    from opensora.schedulers.iddpm import forward_with_cfg
    save_sample = None
    if args.save_videos:
        from opensora.datasets import save_sample as save_sample_fn

        save_sample = save_sample_fn
    video_jobs = []
    try:
        sample_idx = 0
        for start in range(0, len(prompts), cfg.batch_size):
            batch_prompts = prompts[start : start + cfg.batch_size]
            batch_size = len(batch_prompts)
            set_random_seed(seed=cfg.seed + start)
            init_noise = torch.randn(batch_size, *z_size, device=device)
            z = torch.cat([init_noise, init_noise], 0)
            model_kwargs = prepare_text_args(text_encoder, batch_prompts, (start, start + batch_size), model_args_base)
            forward = partial(forward_with_cfg, model, cfg_scale=cfg_scale, return_trajectory=True)

            eps_steps = []
            latent_prev_steps = []
            feature_steps = {str(layer): [] for layer in layers}
            kept_step_indices = []
            kept_scheduler_timesteps = []
            final = None

            iterator = scheduler.ddim_sample_loop_progressive(
                forward,
                z.shape,
                noise=z,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                device=device,
                progress=True,
                return_trajectory=True,
                eta=0.0,
            )
            for step_pos, out in enumerate(iterator):
                final = out
                keep = step_pos in step_set
                step_features = tracer.pop_step(batch_size, keep=keep)
                if not keep:
                    continue
                eps = select_guided_eps(out["model_output"], vae.out_channels, batch_size, cfg_scale)
                eps_steps.append(eps.to("cpu", dtype=feature_dtype).contiguous())
                if args.save_latents:
                    latent = out["sample"][:batch_size].detach().to("cpu", dtype=feature_dtype).contiguous()
                    latent_prev_steps.append(latent)
                for layer, feat in step_features.items():
                    feature_steps[layer].append(feat)
                kept_step_indices.append(step_pos)
                kept_scheduler_timesteps.append(scheduler_timesteps_for_indices(scheduler, [step_pos])[0])

            if final is None:
                raise RuntimeError("Sampling loop produced no outputs")

            eps_tensor = torch.stack(eps_steps, dim=0)
            latent_tensor = torch.stack(latent_prev_steps, dim=0) if args.save_latents else None
            feature_tensors = {layer: torch.stack(values, dim=0) for layer, values in feature_steps.items()}

            for local_idx, prompt in enumerate(batch_prompts):
                prompt_id = start + local_idx
                motion_group = group_by_id.get(prompt_id, group_by_text.get(prompt, "unknown"))
                artifact = {
                    "prompt_id": prompt_id,
                    "prompt_text": prompt,
                    "motion_group": motion_group,
                    "seed": cfg.seed,
                    "batch_seed": cfg.seed + start,
                    "bit": bit_label,
                    "mode": args.mode,
                    "step_indices": kept_step_indices,
                    "scheduler_timesteps": kept_scheduler_timesteps,
                    "layers": [str(layer) for layer in layers],
                    "epsilon": eps_tensor[:, local_idx].contiguous(),
                    "features": {layer: tensor[:, local_idx].contiguous() for layer, tensor in feature_tensors.items()},
                }
                if latent_tensor is not None:
                    artifact["latent_prev"] = latent_tensor[:, local_idx].contiguous()
                artifact_path = os.path.join(tensor_dir, f"sample_{prompt_id:05d}.pt")
                torch.save(artifact, artifact_path)

                video_path = ""
                if args.save_videos:
                    video_path = os.path.join(video_dir, f"sample_{prompt_id:05d}")
                    video_latent = final["sample"][local_idx : local_idx + 1].detach().to("cpu", dtype=feature_dtype)
                    video_jobs.append((video_latent.contiguous(), video_path))

                index_rows.append(
                    {
                        "prompt_id": prompt_id,
                        "prompt_text": prompt,
                        "motion_group": motion_group,
                        "seed": cfg.seed,
                        "bit": bit_label,
                        "artifact_path": artifact_path,
                        "video_path": video_path,
                    }
                )
                sample_idx += 1
    finally:
        tracer.close()

    if args.save_videos:
        final = None
        out = None
        iterator = None
        forward = None
        model_kwargs = None
        init_noise = None
        z = None
        eps = None
        step_features = None
        feature_steps = None
        feature_tensors = None
        eps_tensor = None
        latent_tensor = None
        latent_prev_steps = None
        del model, inner_model, text_encoder, scheduler, model_args_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for video_latent, video_path in video_jobs:
            video = vae.decode(video_latent.to(device=device, dtype=dtype))[0]
            save_sample(video, fps=cfg.fps, save_path=video_path)
            del video, video_latent
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    save_index(index_rows, args.outdir)
    metadata = {
        "mode": args.mode,
        "bit": bit_label,
        "config": args.config,
        "ckpt_path": args.ckpt_path,
        "prompt_path": cfg.prompt_path,
        "prompt_groups": args.prompt_groups,
        "seed": cfg.seed,
        "batch_size": cfg.batch_size,
        "num_videos": len(prompts),
        "sampler": cfg.sampler,
        "cfg_scale": cfg_scale,
        "num_sampling_steps": scheduler.num_timesteps,
        "step_indices": step_indices,
        "scheduler_timesteps": scheduler_timesteps,
        "layers": layers,
        "feature_dtype": args.feature_dtype,
        "save_latents": args.save_latents,
        "quant": quant_info,
    }
    with open(os.path.join(args.outdir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()
