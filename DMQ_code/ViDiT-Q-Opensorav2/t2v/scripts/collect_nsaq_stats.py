import json
import logging
import os
import sys
import fnmatch
from collections import defaultdict
from functools import partial

import torch
import torch.nn.functional as F
from mmengine.runner import set_random_seed

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.schedulers.iddpm import forward_with_cfg as iddpm_forward_with_cfg
from opensora.utils.config_utils import parse_configs
from opensora.utils.misc import to_torch_dtype


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        prompts = [line.strip() for line in f.readlines()]
    return prompts


def parse_int_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    items = [item.strip() for item in str(value).split(",") if item.strip()]
    return [int(item) for item in items]


def parse_str_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [item.strip() for item in str(value).split(",") if item.strip()]


class TimestepStatCollector:
    def __init__(self, target_timesteps, logger):
        self.target_timesteps = set(int(t) for t in target_timesteps)
        self.current_timestep = None
        self.logger = logger
        self.sums = {}
        self.counts = defaultdict(int)
        self.hit_counts = defaultdict(int)

    def set_timestep(self, timestep):
        self.current_timestep = int(timestep)

    def clear_timestep(self):
        self.current_timestep = None

    def hook_fn(self, layer_name):
        def _hook(module, inputs, output):
            if self.current_timestep is None:
                return
            if self.current_timestep not in self.target_timesteps:
                return
            if len(inputs) == 0 or inputs[0] is None:
                return

            x = inputs[0].detach()
            x = x.reshape(-1, x.shape[-1]).float()
            key = (layer_name, self.current_timestep)
            x2_sum = (x * x).sum(dim=0)
            n = x.shape[0]

            if key not in self.sums:
                self.sums[key] = x2_sum.clone()
            else:
                self.sums[key] += x2_sum
            self.counts[key] += n
            self.hit_counts[key] += 1

        return _hook

    def finalize(self):
        stats = defaultdict(dict)
        meta = defaultdict(dict)
        for (layer_name, timestep), x2_sum in self.sums.items():
            count = max(self.counts[(layer_name, timestep)], 1)
            stats[layer_name][timestep] = x2_sum / count
            meta[layer_name][timestep] = {
                "num_vectors": int(self.counts[(layer_name, timestep)]),
                "num_hits": int(self.hit_counts[(layer_name, timestep)]),
            }
        return stats, meta


def normalize_layer_name(name):
    if name.startswith("model."):
        return name[len("model.") :]
    return name


def resolve_target_layers(model, target_layer_names):
    name_to_module = dict(model.named_modules())
    resolved = []
    missing = []
    for original_name in target_layer_names:
        normalized_name = normalize_layer_name(original_name)
        if normalized_name in name_to_module:
            resolved.append((original_name, normalized_name, name_to_module[normalized_name]))
        elif "*" in normalized_name:
            matched = sorted(
                name for name in name_to_module.keys()
                if fnmatch.fnmatchcase(name, normalized_name)
            )
            if matched:
                for matched_name in matched:
                    resolved.append((original_name, matched_name, name_to_module[matched_name]))
            else:
                missing.append(original_name)
        else:
            missing.append(original_name)
    if missing:
        available = sorted(name_to_module.keys())
        hint = [name for name in available if "attn_temp" in name][:20]
        raise ValueError(f"Layer not found: {missing}. Example available layers: {hint}")
    dedup = {}
    for original_name, normalized_name, module in resolved:
        dedup[normalized_name] = (original_name, normalized_name, module)
    return list(dedup.values())


def register_hooks(model, collector, target_layer_names):
    handles = []
    resolved = resolve_target_layers(model, target_layer_names)
    for original_name, normalized_name, module in resolved:
        collector.logger.info("Register hook: %s -> %s", original_name, normalized_name)
        handle = module.register_forward_hook(collector.hook_fn(normalized_name))
        handles.append(handle)
    return handles


def compute_pairwise_cosine(stats, layer_name):
    timesteps = sorted(stats[layer_name].keys())
    vecs = torch.stack([stats[layer_name][t] for t in timesteps], dim=0)
    vecs = F.normalize(vecs, dim=1)
    sim = vecs @ vecs.t()
    return timesteps, sim


def compute_pairwise_l2(stats, layer_name):
    timesteps = sorted(stats[layer_name].keys())
    vecs = torch.stack([stats[layer_name][t] for t in timesteps], dim=0)
    dist = torch.cdist(vecs, vecs, p=2)
    return timesteps, dist


def split_timesteps_into_stages(timesteps):
    timesteps = sorted(timesteps, reverse=True)
    n = len(timesteps)
    a = timesteps[: max(1, n // 3)]
    b = timesteps[max(1, n // 3): max(2, 2 * n // 3)]
    c = timesteps[max(2, 2 * n // 3):]
    return {"early": a, "middle": b, "late": c}


def stage_average(stats, layer_name):
    timesteps = sorted(stats[layer_name].keys(), reverse=True)
    groups = split_timesteps_into_stages(timesteps)
    out = {}
    for stage, ts in groups.items():
        if len(ts) == 0:
            out[stage] = None
            continue
        vecs = [stats[layer_name][t] for t in ts]
        out[stage] = torch.stack(vecs, dim=0).mean(dim=0)
    return out, groups


def maybe_plot_heatmap(stats, layer_name, save_path, logger):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        logger.warning("Skip heatmap for %s because matplotlib is unavailable: %s", layer_name, exc)
        return

    timesteps = sorted(stats[layer_name].keys(), reverse=True)
    mat = torch.stack([stats[layer_name][t] for t in timesteps], dim=1).cpu().numpy()

    plt.figure(figsize=(8, 6))
    plt.imshow(mat, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.xlabel("Timestep")
    plt.ylabel("Input channel")
    plt.xticks(np.arange(len(timesteps)), timesteps, rotation=45)
    plt.title(layer_name)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_analysis(stats, meta, output_dir, logger):
    os.makedirs(output_dir, exist_ok=True)
    raw_stats = {}
    analysis = {}

    for layer_name in sorted(stats.keys()):
        raw_stats[layer_name] = {
            str(timestep): stats[layer_name][timestep].cpu() for timestep in sorted(stats[layer_name].keys(), reverse=True)
        }
        cosine_timesteps, cosine = compute_pairwise_cosine(stats, layer_name)
        l2_timesteps, l2 = compute_pairwise_l2(stats, layer_name)
        stage_stats, stage_groups = stage_average(stats, layer_name)

        layer_slug = layer_name.replace(".", "__")
        maybe_plot_heatmap(stats, layer_name, os.path.join(output_dir, f"{layer_slug}_heatmap.png"), logger)

        analysis[layer_name] = {
            "timesteps": cosine_timesteps,
            "cosine_similarity": cosine.cpu().tolist(),
            "l2_distance": l2.cpu().tolist(),
            "stage_groups": stage_groups,
            "stage_average_norm": {
                k: (None if v is None else float(v.norm().item()))
                for k, v in stage_stats.items()
            },
            "meta": {str(k): v for k, v in meta[layer_name].items()},
        }

        torch.save(
            {
                "timesteps": cosine_timesteps,
                "cosine_similarity": cosine.cpu(),
                "l2_distance": l2.cpu(),
                "stage_groups": stage_groups,
                "stage_average": {
                    k: (None if v is None else v.cpu())
                    for k, v in stage_stats.items()
                },
                "meta": meta[layer_name],
            },
            os.path.join(output_dir, f"{layer_slug}_analysis.pt"),
        )

    torch.save(raw_stats, os.path.join(output_dir, "stats.pt"))
    with open(os.path.join(output_dir, "analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2)


def build_model_args(cfg, device, dtype, model, text_encoder):
    model_args = {}
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)

    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["precompute_text_embeds"] = torch.load(cfg.precompute_text_embeds)
    return model_args


def sample_with_collector(
    scheduler,
    model,
    text_encoder,
    sampler_type,
    z_size,
    prompts,
    device,
    collector,
    additional_args=None,
):
    n = len(prompts)
    z = torch.randn(n, *z_size, device=device)
    z = torch.cat([z, z], 0)

    if additional_args is not None and "precompute_text_embeds" in additional_args:
        choose_idx = additional_args["batch_ids"]
        model_args = additional_args["precompute_text_embeds"].copy()
        text_embeds_shape = model_args["y"].shape
        if choose_idx.max() > text_embeds_shape[0]:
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

    if additional_args is not None:
        additional_args_ = additional_args.copy()
        for key in ["precompute_text_embeds", "batch_ids"]:
            additional_args_.pop(key, None)
        model_args.update(additional_args_)

    def forward_with_collector(wrapped_model, x, timestep, y, cfg_scale, return_trajectory=False, **kwargs):
        timestep_int = int(timestep[0].item()) if torch.is_tensor(timestep) else int(timestep)
        collector.set_timestep(timestep_int)
        try:
            return iddpm_forward_with_cfg(
                wrapped_model,
                x,
                timestep,
                y,
                cfg_scale=cfg_scale,
                return_trajectory=return_trajectory,
                **kwargs,
            )
        finally:
            collector.clear_timestep()

    forward = partial(forward_with_collector, model, cfg_scale=scheduler.cfg_scale, return_trajectory=False)

    if sampler_type == "ddim":
        return scheduler.ddim_sample_loop(
            forward,
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs=model_args,
            progress=True,
            device=device,
        )
    if sampler_type == "iddpm":
        return scheduler.p_sample_loop(
            forward,
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs=model_args,
            progress=True,
            device=device,
        )
    raise NotImplementedError(f"{sampler_type} is not a supported sampler type.")


def main():
    cfg = parse_configs(training=False)

    if cfg.get("observe_timesteps", None) is None:
        raise ValueError("Please provide observe_timesteps in the config file.")
    if cfg.get("target_layer_names", None) is None:
        raise ValueError("Please provide target_layer_names in the config file.")

    cfg.observe_timesteps = parse_int_list(cfg.observe_timesteps)
    cfg.target_layer_names = parse_str_list(cfg.target_layer_names)
    cfg.num_prompts = int(cfg.get("num_prompts", 8))

    os.makedirs(cfg.outdir, exist_ok=True)
    log_path = os.path.join(cfg.outdir, "collect_nsaq_stats.log")
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("Conducting Command: %s", " ".join(sys.argv))
    logger.info("Observe timesteps: %s", cfg.observe_timesteps)
    logger.info("Target layers: %s", cfg.target_layer_names)

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    prompts = load_prompts(cfg.prompt_path)[: cfg.num_prompts]
    logger.info("Use %d prompts from %s", len(prompts), cfg.prompt_path)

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
    )
    if cfg.get("precompute_text_embeds", None) is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder

    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()
    if text_encoder is not None:
        text_encoder = text_encoder.eval()

    model_args = build_model_args(cfg, device, dtype, model, text_encoder)

    collector = TimestepStatCollector(cfg.observe_timesteps, logger=logger)
    handles = register_hooks(model, collector, cfg.target_layer_names)

    try:
        for start in range(0, len(prompts), cfg.batch_size):
            batch_prompts = prompts[start : start + cfg.batch_size]
            if cfg.get("precompute_text_embeds", None) is not None:
                model_args["batch_ids"] = torch.arange(start, start + len(batch_prompts))
            logger.info("Collect batch %d-%d", start, start + len(batch_prompts) - 1)
            _ = sample_with_collector(
                scheduler,
                model,
                text_encoder,
                sampler_type=cfg.sampler,
                z_size=(vae.out_channels, *latent_size),
                prompts=batch_prompts,
                device=device,
                collector=collector,
                additional_args=model_args,
            )
    finally:
        for handle in handles:
            handle.remove()

    stats, meta = collector.finalize()
    if not stats:
        raise RuntimeError("No statistics were collected. Check target_layer_names and observe_timesteps.")

    save_analysis(stats, meta, cfg.outdir, logger)
    logger.info("Saved stats to %s", cfg.outdir)
    for layer_name in sorted(stats.keys()):
        logger.info("Collected layer %s on timesteps %s", layer_name, sorted(stats[layer_name].keys(), reverse=True))


if __name__ == "__main__":
    main()
