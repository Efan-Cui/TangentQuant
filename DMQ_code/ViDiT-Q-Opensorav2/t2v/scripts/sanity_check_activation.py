import math
import os
import json
from functools import wraps

import torch
import torch.nn.functional as F
from mmengine.runner import set_random_seed

from opensora.datasets import save_sample
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import parse_configs
from opensora.utils.misc import to_torch_dtype


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def get_plt(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib.pyplot as plt

    return plt


def build_runtime(cfg):
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    )
    if cfg.get("precompute_text_embeds", None) is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder

    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    model_args = {}
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["precompute_text_embeds"] = torch.load(cfg.precompute_text_embeds)

    return device, dtype, scheduler, vae, model, text_encoder, latent_size, model_args


def install_timestep_tracker(model):
    state = {"current_timestep": None}
    original_forward = model.forward

    @wraps(original_forward)
    def wrapped_forward(x, timestep, y, **kwargs):
        state["current_timestep"] = int(timestep[0].item())
        return original_forward(x, timestep, y, **kwargs)

    model.forward = wrapped_forward
    return state


def parse_block_indices(model):
    env_value = os.environ.get("SANITY_BLOCK_LIST")
    if env_value:
        indices = [int(x.strip()) for x in env_value.split(",") if x.strip()]
    else:
        indices = [int(os.environ.get("SANITY_BLOCK_INDEX", len(model.blocks) // 2))]
    max_index = len(model.blocks) - 1
    for idx in indices:
        if idx < 0 or idx > max_index:
            raise ValueError(f"Invalid block index {idx}. Valid range is [0, {max_index}].")
    return sorted(set(indices))


def attach_block_input_hooks(model, block_indices, tracker_state):
    capture_stores = {block_index: {} for block_index in block_indices}
    handles = []

    for block_index in block_indices:
        target_block = model.blocks[block_index]
        capture_store = capture_stores[block_index]

        def pre_hook(_module, inputs, capture_store=capture_store):
            x = inputs[0]
            if x.ndim != 3:
                return
            timestep = tracker_state["current_timestep"]
            if timestep is None or timestep in capture_store:
                return
            capture_store[timestep] = x[:1].detach().float().cpu()

        handles.append(target_block.register_forward_pre_hook(pre_hook))

    return handles, capture_stores


def tensor_to_frame_image(sample):
    frame = sample.detach().float().cpu()
    frame = frame.clamp(-1, 1).add(1).div(2)
    return frame.permute(1, 2, 0).numpy()


def save_reference_frames(sample, out_dir, plt):
    num_frames = sample.shape[1]
    frame_indices = sorted({0, num_frames // 2, num_frames - 1})
    for frame_idx in frame_indices:
        plt.figure(figsize=(4, 4))
        plt.imshow(tensor_to_frame_image(sample[:, frame_idx]))
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"frame_{frame_idx:02d}.png"), dpi=200, bbox_inches="tight", pad_inches=0)
        plt.close()


def save_mask(mask, out_path, title, plt):
    plt.figure(figsize=(5, 4))
    plt.imshow(mask, cmap="viridis")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def compute_step_maps(capture_store, num_temporal, num_spatial):
    sorted_timesteps = sorted(capture_store.keys(), reverse=True)
    step_maps = []
    step_pairs = []
    for prev_t, curr_t in zip(sorted_timesteps[:-1], sorted_timesteps[1:]):
        prev_x = capture_store[prev_t]
        curr_x = capture_store[curr_t]
        diff = (prev_x - curr_x).abs().mean(dim=-1)
        diff = diff.reshape(1, num_temporal, num_spatial)
        step_maps.append(diff.squeeze(0))
        step_pairs.append((prev_t, curr_t))
    if not step_maps:
        raise RuntimeError("No consecutive timestep activations were captured.")
    return torch.stack(step_maps, dim=0), step_pairs


def compute_video_motion_map(sample, spatial_size):
    frames = sample.detach().float().cpu().permute(1, 0, 2, 3)
    frame_diffs = (frames[1:] - frames[:-1]).abs().mean(dim=1, keepdim=True)
    h, w = frame_diffs.shape[-2:]
    if h % spatial_size != 0 or w % spatial_size != 0:
        raise RuntimeError(f"Video frame size {(h, w)} is not divisible by spatial size {spatial_size}.")
    patch_h = h // spatial_size
    patch_w = w // spatial_size
    patch_motion = F.avg_pool2d(frame_diffs, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
    patch_motion = patch_motion.squeeze(1)
    return patch_motion.mean(dim=0), patch_motion


def build_motion_static_masks(motion_map):
    flat = motion_map.flatten()
    high = torch.quantile(flat, 0.8)
    low = torch.quantile(flat, 0.2)
    motion_mask = motion_map >= high
    static_mask = motion_map <= low
    return motion_mask, static_mask


def compute_region_metrics(activation_map, motion_map, motion_mask, static_mask):
    motion_vals = activation_map[motion_mask]
    static_vals = activation_map[static_mask]
    motion_mean = motion_vals.mean()
    static_mean = static_vals.mean()
    flat_act = activation_map.flatten()
    flat_motion = motion_map.flatten()
    act_centered = flat_act - flat_act.mean()
    motion_centered = flat_motion - flat_motion.mean()
    denom = act_centered.norm() * motion_centered.norm()
    corr = 0.0 if denom.item() == 0 else torch.dot(act_centered, motion_centered).item() / denom.item()
    return {
        "motion_mean": motion_mean.item(),
        "static_mean": static_mean.item(),
        "motion_static_ratio": (motion_mean / static_mean.clamp_min(1e-8)).item(),
        "motion_minus_static": (motion_mean - static_mean).item(),
        "pearson_corr_with_motion": corr,
        "motion_pixels": int(motion_mask.sum().item()),
        "static_pixels": int(static_mask.sum().item()),
    }


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return obj.item()
        return obj.tolist()
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def save_mean_heatmap(spatial_map, out_path, title, plt):
    plt.figure(figsize=(5, 4))
    plt.imshow(spatial_map, cmap="hot")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_frame_grid(frame_maps, out_path, title_prefix, plt):
    num_frames = frame_maps.shape[0]
    cols = min(4, num_frames)
    rows = math.ceil(num_frames / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False, constrained_layout=True)
    flat_axes = list(axes.flat)
    vmin = frame_maps.min().item()
    vmax = frame_maps.max().item()
    im = None
    for frame_idx, ax in enumerate(flat_axes):
        if frame_idx < num_frames:
            im = ax.imshow(frame_maps[frame_idx].numpy(), cmap="hot", vmin=vmin, vmax=vmax)
            ax.set_title(f"{title_prefix} frame {frame_idx}")
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=flat_axes, fraction=0.025, pad=0.02)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def process_single_prompt(
    prompt,
    sample_idx,
    cfg,
    scheduler,
    vae,
    model,
    text_encoder,
    latent_size,
    model_args_template,
    block_indices,
    tracker_state,
    out_root,
    plt,
    dtype,
    device,
):
    hook_handles, capture_stores = attach_block_input_hooks(model, block_indices, tracker_state)
    model_args = dict(model_args_template)
    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["batch_ids"] = torch.arange(sample_idx, sample_idx + 1)

    samples = scheduler.sample(
        model,
        text_encoder,
        sampler_type=cfg.sampler,
        z_size=(vae.out_channels, *latent_size),
        prompts=[prompt],
        device=device,
        additional_args=model_args,
    )
    for hook_handle in hook_handles:
        hook_handle.remove()

    samples = vae.decode(samples.to(dtype))
    sample = samples[0]

    sample_dir = os.path.join(out_root, f"sample_{sample_idx}")
    os.makedirs(sample_dir, exist_ok=True)
    save_sample(sample.clone(), fps=cfg.fps, save_path=os.path.join(sample_dir, "generated"))
    save_reference_frames(sample, sample_dir, plt)

    spatial_size = int(math.sqrt(model.num_spatial))
    if spatial_size * spatial_size != model.num_spatial:
        raise RuntimeError(f"num_spatial={model.num_spatial} is not a square number.")

    motion_map, motion_per_frame = compute_video_motion_map(sample, spatial_size)
    motion_mask, static_mask = build_motion_static_masks(motion_map)
    save_mean_heatmap(
        motion_map.numpy(),
        os.path.join(sample_dir, "video_motion_map.png"),
        "Video frame-difference motion map",
        plt,
    )
    save_frame_grid(
        motion_per_frame,
        os.path.join(sample_dir, "video_motion_per_frame.png"),
        "Motion",
        plt,
    )
    save_mask(
        motion_mask.numpy(),
        os.path.join(sample_dir, "motion_mask_top20.png"),
        "Motion mask (top 20%)",
        plt,
    )
    save_mask(
        static_mask.numpy(),
        os.path.join(sample_dir, "static_mask_bottom20.png"),
        "Static mask (bottom 20%)",
        plt,
    )

    metrics = {
        "prompt": prompt,
        "sample_idx": sample_idx,
        "block_indices": block_indices,
        "num_temporal": model.num_temporal,
        "num_spatial": model.num_spatial,
        "spatial_size": spatial_size,
        "motion_threshold_top_quantile": 0.8,
        "static_threshold_bottom_quantile": 0.2,
        "blocks": {},
    }
    saved_tensors = {
        "prompt": prompt,
        "sample_idx": sample_idx,
        "motion_map": motion_map,
        "motion_per_frame": motion_per_frame,
        "motion_mask": motion_mask,
        "static_mask": static_mask,
        "blocks": {},
    }

    summary_lines = [
        f"prompt: {prompt}",
        f"sample_idx: {sample_idx}",
        f"block_indices: {block_indices}",
        f"num_temporal: {model.num_temporal}",
        f"num_spatial: {model.num_spatial}",
        f"spatial_size: {spatial_size}x{spatial_size}",
        "",
    ]

    aggregate_row = {
        "sample_idx": sample_idx,
        "prompt": prompt,
    }

    for block_index in block_indices:
        capture_store = capture_stores[block_index]
        step_maps, step_pairs = compute_step_maps(capture_store, model.num_temporal, model.num_spatial)
        step_frame_maps = step_maps.reshape(step_maps.shape[0], model.num_temporal, spatial_size, spatial_size)
        avg_over_steps = step_frame_maps.mean(dim=0)
        avg_over_time = avg_over_steps.mean(dim=0)
        region_metrics = compute_region_metrics(avg_over_time, motion_map, motion_mask, static_mask)

        save_mean_heatmap(
            avg_over_time.numpy(),
            os.path.join(sample_dir, f"block_{block_index:02d}_heatmap_mean.png"),
            f"Block {block_index} mean L1 heatmap",
            plt,
        )
        save_frame_grid(
            avg_over_steps,
            os.path.join(sample_dir, f"block_{block_index:02d}_heatmap_per_frame.png"),
            f"Block {block_index}",
            plt,
        )

        metrics["blocks"][str(block_index)] = {
            "captured_timesteps_desc": sorted(capture_store.keys(), reverse=True),
            "step_pairs_desc": [list(pair) for pair in step_pairs],
            **region_metrics,
        }
        saved_tensors["blocks"][block_index] = {
            "captured_timesteps_desc": sorted(capture_store.keys(), reverse=True),
            "step_pairs_desc": step_pairs,
            "step_maps": step_maps,
            "avg_over_steps": avg_over_steps,
            "avg_over_time": avg_over_time,
        }
        summary_lines.extend(
            [
                f"block {block_index}:",
                f"  motion_mean: {region_metrics['motion_mean']:.6f}",
                f"  static_mean: {region_metrics['static_mean']:.6f}",
                f"  motion_static_ratio: {region_metrics['motion_static_ratio']:.6f}",
                f"  motion_minus_static: {region_metrics['motion_minus_static']:.6f}",
                f"  pearson_corr_with_motion: {region_metrics['pearson_corr_with_motion']:.6f}",
                "",
            ]
        )
        aggregate_row[f"block_{block_index}_motion_mean"] = region_metrics["motion_mean"]
        aggregate_row[f"block_{block_index}_static_mean"] = region_metrics["static_mean"]
        aggregate_row[f"block_{block_index}_ratio"] = region_metrics["motion_static_ratio"]
        aggregate_row[f"block_{block_index}_corr"] = region_metrics["pearson_corr_with_motion"]

    with open(os.path.join(sample_dir, "metrics.json"), "w") as f:
        json.dump(to_jsonable(metrics), f, indent=2)
    torch.save(saved_tensors, os.path.join(sample_dir, "activation_l1_maps.pt"))
    with open(os.path.join(sample_dir, "summary.txt"), "w") as f:
        f.write("\n".join(summary_lines))

    return aggregate_row


def main():
    cfg = parse_configs(training=False)
    if cfg.batch_size != 1:
        raise ValueError("Sanity check script expects --batch_size 1.")
    device, dtype, scheduler, vae, model, text_encoder, latent_size, model_args = build_runtime(cfg)
    prompts = load_prompts(cfg.prompt_path)

    block_indices = parse_block_indices(model)
    out_root = os.path.join(cfg.outdir, "sanity_check")
    os.makedirs(out_root, exist_ok=True)
    plt = get_plt(os.path.join(out_root, "mpl_cache"))

    tracker_state = install_timestep_tracker(model)
    aggregate_rows = []
    for sample_idx, prompt in enumerate(prompts):
        aggregate_rows.append(
            process_single_prompt(
                prompt=prompt,
                sample_idx=sample_idx,
                cfg=cfg,
                scheduler=scheduler,
                vae=vae,
                model=model,
                text_encoder=text_encoder,
                latent_size=latent_size,
                model_args_template=model_args,
                block_indices=block_indices,
                tracker_state=tracker_state,
                out_root=out_root,
                plt=plt,
                dtype=dtype,
                device=device,
            )
        )

    aggregate_path = os.path.join(out_root, "aggregate_metrics.json")
    with open(aggregate_path, "w") as f:
        json.dump(to_jsonable(aggregate_rows), f, indent=2)

    csv_headers = ["sample_idx", "prompt"]
    for block_index in block_indices:
        csv_headers.extend(
            [
                f"block_{block_index}_motion_mean",
                f"block_{block_index}_static_mean",
                f"block_{block_index}_ratio",
                f"block_{block_index}_corr",
            ]
        )
    csv_lines = [",".join(csv_headers)]
    for row in aggregate_rows:
        values = []
        for header in csv_headers:
            value = row.get(header, "")
            if isinstance(value, str):
                value = value.replace('"', '""')
                values.append(f'"{value}"')
            else:
                values.append(str(value))
        csv_lines.append(",".join(values))
    with open(os.path.join(out_root, "aggregate_metrics.csv"), "w") as f:
        f.write("\n".join(csv_lines))


if __name__ == "__main__":
    main()
