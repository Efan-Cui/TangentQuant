import argparse
import logging
import os

import torch
from mmengine.config import Config
from mmengine.runner import set_random_seed
from omegaconf import OmegaConf

from opensora.registry import MODELS, build_module
from opensora.utils.misc import to_torch_dtype


logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Build block-time activation bit map from FP block features.")
    parser.add_argument("config", help="OpenSora model config path")
    parser.add_argument("--ckpt_path", required=True, help="OpenSora checkpoint path")
    parser.add_argument("--calib_config", required=True, help="Quant config used as baseline")
    parser.add_argument("--calib_data", default=None, help="Path to calib_data.pt; overrides calib_config.calib_data.path")
    parser.add_argument("--outdir", required=True, help="Directory to save block_time_act_map.pt")
    parser.add_argument("--output", default=None, help="Optional exact output .pt path")
    parser.add_argument("--gpu", default="0", help="GPU id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=1, help="Prompt batch size for feature collection")
    parser.add_argument(
        "--calib_batch_size",
        type=int,
        default=None,
        help="Batch size used when calib_data.pt was generated; defaults to the model config batch_size.",
    )
    parser.add_argument("--log_every", type=int, default=5, help="Log progress every N denoising steps")
    parser.add_argument("--target_avg_bit", type=float, default=4.08)
    parser.add_argument("--base_bit", type=int, default=4)
    parser.add_argument("--high_bit", type=int, default=6)
    parser.add_argument(
        "--selection",
        choices=["topk", "random", "all_base", "all_high"],
        default="topk",
        help="How to select high-bit block-time units.",
    )
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument(
        "--use_uncond",
        action="store_true",
        help="Use unconditional CFG half instead of the default conditional half.",
    )
    return parser.parse_args()


def rank_norm_2d(values):
    flat = values.flatten()
    order = torch.argsort(flat)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(flat.numel(), dtype=torch.float32)
    if flat.numel() > 1:
        ranks = ranks / float(flat.numel() - 1)
    else:
        ranks.zero_()
    return ranks.view_as(values)


def _step_timestep(sample_data, step_idx):
    ts = sample_data["ts"][step_idx]
    return int(round(float(ts.reshape(-1)[0].item())))


def select_generation_steps(sample_data, target_steps):
    n_saved_steps = len(sample_data["ts"])
    step_order = sorted(range(n_saved_steps), key=lambda idx: _step_timestep(sample_data, idx), reverse=True)
    if target_steps is None or target_steps >= n_saved_steps:
        selected = step_order
    else:
        positions = torch.linspace(0, n_saved_steps - 1, steps=int(target_steps)).round().long().tolist()
        selected = [step_order[pos] for pos in positions]
    timesteps = torch.tensor([_step_timestep(sample_data, idx) for idx in selected], dtype=torch.long)
    return selected, timesteps


def cfg_branch_indices(num_prompts, calib_batch_size, use_uncond=False):
    if calib_batch_size <= 0:
        raise ValueError(f"Invalid calib_batch_size: {calib_batch_size}")
    chunk_sizes = []
    remaining = int(num_prompts)
    while remaining > 0:
        cur = min(int(calib_batch_size), remaining)
        chunk_sizes.append(cur)
        remaining -= cur

    indices = []
    offset = 0
    for chunk_size in reversed(chunk_sizes):
        branch_offset = chunk_size if use_uncond else 0
        indices.extend(range(offset + branch_offset, offset + branch_offset + chunk_size))
        offset += 2 * chunk_size
    return torch.tensor(indices, dtype=torch.long)


def build_model(cfg, device, dtype):
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    in_channels = vae.out_channels
    del vae
    model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=in_channels,
        caption_channels=4096,
        model_max_length=cfg.text_encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=False,
    )
    return model.to(device, dtype).eval()


def collect_chunk_variation(model, sample_data, selected_steps, sample_indices, device, dtype, eps, log_every=5):
    n_blocks = len(model.blocks)
    n_steps = len(selected_steps)
    batch = int(sample_indices.numel())
    variation = torch.zeros(batch, n_blocks, n_steps, dtype=torch.float32)
    prev_outputs = [None] * n_blocks
    state = {"step_pos": 0}

    handles = []

    def make_hook(block_idx):
        def hook(_module, _inputs, output):
            cur = output.detach()
            if state["step_pos"] > 0:
                prev = prev_outputs[block_idx]
                if prev is None:
                    raise RuntimeError(f"Missing previous activation for block {block_idx}")
                cur_flat = cur.float().reshape(cur.shape[0], -1)
                prev_flat = prev.float().reshape(prev.shape[0], -1)
                numerator = (cur_flat - prev_flat).pow(2).sum(dim=1)
                denominator = cur_flat.pow(2).sum(dim=1).clamp_min(float(eps))
                variation[:, block_idx, state["step_pos"]] = (numerator / denominator).cpu()
            prev_outputs[block_idx] = cur

        return hook

    for block_idx, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(make_hook(block_idx)))

    try:
        with torch.no_grad():
            for step_pos, raw_step_idx in enumerate(selected_steps):
                state["step_pos"] = step_pos
                xs = sample_data["xs"][raw_step_idx][sample_indices].to(device=device, dtype=dtype)
                ts = sample_data["ts"][raw_step_idx][sample_indices].to(device=device)
                cond = sample_data["cond_emb"][raw_step_idx][sample_indices].to(device=device, dtype=dtype)
                mask = sample_data["mask"][raw_step_idx][sample_indices].to(device=device)

                _ = model(xs, ts, cond, mask=mask)
                if log_every > 0 and ((step_pos + 1) % log_every == 0 or step_pos + 1 == n_steps):
                    logger.info("  collected step %d/%d", step_pos + 1, n_steps)
    finally:
        for handle in handles:
            handle.remove()

    return variation


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    set_random_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.set_device(int(str(args.gpu).split(",")[0]))
        device = "cuda"
    else:
        device = "cpu"

    cfg = Config.fromfile(args.config)
    cfg.model["from_pretrained"] = args.ckpt_path
    dtype = to_torch_dtype(cfg.dtype if hasattr(cfg, "dtype") else "fp16")
    quant_cfg = OmegaConf.load(args.calib_config)
    calib_path = args.calib_data or quant_cfg.calib_data.path
    if calib_path is None or not os.path.exists(calib_path):
        raise FileNotFoundError(f"Calibration data not found: {calib_path}")

    sample_data = torch.load(calib_path, map_location="cpu")
    target_steps = int(quant_cfg.calib_data.n_steps)
    selected_steps, selected_timesteps = select_generation_steps(sample_data, target_steps)
    n_samples_cfg = int(quant_cfg.calib_data.n_samples)
    n_cfg_samples = sample_data["xs"].shape[1] // 2
    n_prompts = min(n_samples_cfg, n_cfg_samples)
    if n_prompts <= 0:
        raise ValueError("No calibration prompts found in calib_data")

    model = build_model(cfg, device, dtype)
    logger.info("Collecting FP block features: prompts=%d, blocks=%d, steps=%d", n_prompts, len(model.blocks), len(selected_steps))

    sensitivity_sum = None
    prompt_count = 0
    calib_batch_size = int(args.calib_batch_size or cfg.batch_size)
    branch_indices = cfg_branch_indices(n_cfg_samples, calib_batch_size, use_uncond=args.use_uncond)[:n_prompts]
    for start in range(0, n_prompts, args.batch_size):
        end = min(start + args.batch_size, n_prompts)
        sample_indices = branch_indices[start:end]
        logger.info("Processing prompts %d-%d with calib columns %s", start, end - 1, sample_indices.tolist())
        variation = collect_chunk_variation(
            model,
            sample_data,
            selected_steps,
            sample_indices,
            device,
            dtype,
            args.eps,
            log_every=args.log_every,
        )
        for prompt_idx in range(variation.shape[0]):
            rank_norm = rank_norm_2d(variation[prompt_idx])
            if sensitivity_sum is None:
                sensitivity_sum = torch.zeros_like(rank_norm)
            sensitivity_sum += rank_norm
            prompt_count += 1
        logger.info("Processed prompts %d-%d", start, end - 1)

    sensitivity = sensitivity_sum / float(prompt_count)
    ratio_high = (float(args.target_avg_bit) - float(args.base_bit)) / float(args.high_bit - args.base_bit)
    ratio_high = max(0.0, min(1.0, ratio_high))
    total_units = sensitivity.numel()
    high_count = int(round(ratio_high * total_units))
    bit_map = torch.full_like(sensitivity, int(args.base_bit), dtype=torch.long)
    if args.selection == "all_base":
        high_count = 0
    elif args.selection == "all_high":
        high_count = total_units
        bit_map.fill_(int(args.high_bit))
    elif args.selection == "random" and high_count > 0:
        generator = torch.Generator()
        generator.manual_seed(int(args.seed))
        topk_idx = torch.randperm(total_units, generator=generator)[:high_count]
        bit_map.view(-1)[topk_idx] = int(args.high_bit)
    elif args.selection == "topk" and high_count > 0:
        topk_idx = torch.topk(sensitivity.flatten(), k=high_count).indices
        bit_map.view(-1)[topk_idx] = int(args.high_bit)
    actual_avg_bit = float(bit_map.float().mean().item())

    output = args.output or os.path.join(args.outdir, "block_time_act_map.pt")
    payload = {
        "bit_map": bit_map.cpu(),
        "sensitivity": sensitivity.cpu(),
        "timesteps": selected_timesteps.cpu(),
        "selected_calib_indices": torch.tensor(selected_steps, dtype=torch.long),
        "target_avg_bit": float(args.target_avg_bit),
        "actual_avg_bit": actual_avg_bit,
        "base_bit": int(args.base_bit),
        "high_bit": int(args.high_bit),
        "ratio_high": float(ratio_high),
        "num_high_units": int(high_count),
        "num_units": int(total_units),
        "num_prompts": int(prompt_count),
        "selection": args.selection,
        "source_calib_data": calib_path,
        "source_calib_config": args.calib_config,
    }
    torch.save(payload, output)
    logger.info("Saved block-time activation map to %s", output)
    logger.info("A%d units=%d/%d, actual_avg_bit=%.6f", args.high_bit, high_count, total_units, actual_avg_bit)


if __name__ == "__main__":
    main()
