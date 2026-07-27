import argparse
import json
import logging
import os
import sys

import torch
from mmengine.config import Config

from opensora.registry import MODELS, build_module
from opensora.utils.misc import to_torch_dtype


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="experiment config")
    parser.add_argument("--ckpt_path", type=str, required=True, help="model checkpoint path")
    parser.add_argument("--stats_path", type=str, required=True, help="exp1 stats.pt path")
    parser.add_argument("--outdir", type=str, required=True, help="output dir")
    parser.add_argument("--gpu", type=str, default="0", help="gpu id")
    return parser.parse_args()


def normalize_layer_name(name):
    if name.startswith("model."):
        return name[len("model.") :]
    return name


def parse_float_list(value):
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(v.strip()) for v in str(value).split(",") if v.strip()]


def resolve_target_layers(model, target_layer_names):
    name_to_module = dict(model.named_modules())
    resolved = {}
    for name in target_layer_names:
        normalized = normalize_layer_name(name)
        if normalized not in name_to_module:
            raise ValueError(f"Layer not found: {name}")
        resolved[normalized] = name_to_module[normalized]
    return resolved


def quantize_with_clip_ratio(weight_2d, n_bits, clip_ratio):
    q_min = 0.0
    q_max = float((2 ** n_bits) - 1)
    row_min = weight_2d.min(dim=1).values
    row_max = weight_2d.max(dim=1).values
    row_center = 0.5 * (row_min + row_max)
    row_half = 0.5 * (row_max - row_min)
    clipped_half = torch.clamp(row_half * clip_ratio, min=1.0e-8)
    clip_min = row_center - clipped_half
    clip_max = row_center + clipped_half

    delta = (clip_max - clip_min) / q_max
    delta = torch.clamp(delta, min=1.0e-8)
    zero_point = torch.clamp(torch.round(-clip_min / delta), q_min, q_max)

    q = torch.round(weight_2d / delta.unsqueeze(1)) + zero_point.unsqueeze(1)
    q = torch.clamp(q, q_min, q_max)
    dequant = (q - zero_point.unsqueeze(1)) * delta.unsqueeze(1)
    return dequant, delta, zero_point


def weighted_mse(weight_2d, dequant_2d, salience_vec):
    err2 = (dequant_2d - weight_2d).pow(2)
    return (err2 * salience_vec.unsqueeze(0)).sum(dim=1).mean()


def analyze_layer(weight, stats_by_timestep, n_bits, clip_ratios):
    weight_2d = weight.detach().float().reshape(weight.shape[0], -1)
    results = {}

    for timestep, salience in sorted(stats_by_timestep.items(), key=lambda x: int(x[0])):
        salience_vec = salience.detach().float().reshape(-1)
        salience_vec = salience_vec / torch.clamp(salience_vec.mean(), min=1.0e-8)

        candidate_errors = {}
        candidate_delta_mean = {}
        best_ratio = None
        best_error = None
        best_delta = None
        best_zero_point = None

        for ratio in clip_ratios:
            dequant, delta, zero_point = quantize_with_clip_ratio(weight_2d, n_bits=n_bits, clip_ratio=ratio)
            error = float(weighted_mse(weight_2d, dequant, salience_vec).item())
            candidate_errors[str(ratio)] = error
            candidate_delta_mean[str(ratio)] = float(delta.mean().item())
            if best_error is None or error < best_error:
                best_error = error
                best_ratio = ratio
                best_delta = delta
                best_zero_point = zero_point

        baseline_error = candidate_errors[str(1.0)] if "1.0" in candidate_errors else None
        improvement = None
        if baseline_error is not None and baseline_error > 0:
            improvement = (baseline_error - best_error) / baseline_error

        results[str(timestep)] = {
            "best_clip_ratio": best_ratio,
            "best_weighted_mse": best_error,
            "baseline_weighted_mse": baseline_error,
            "relative_improvement_vs_ratio1": improvement,
            "candidate_weighted_mse": candidate_errors,
            "candidate_delta_mean": candidate_delta_mean,
            "best_delta_mean": float(best_delta.mean().item()),
            "best_zero_point_mean": float(best_zero_point.mean().item()),
        }
    return results


def build_similarity_summary(layer_result):
    timesteps = sorted(layer_result.keys(), key=int)
    ratio_vec = torch.tensor([layer_result[t]["best_clip_ratio"] for t in timesteps], dtype=torch.float32)
    err_vec = torch.tensor([layer_result[t]["best_weighted_mse"] for t in timesteps], dtype=torch.float32)
    return {
        "timesteps": [int(t) for t in timesteps],
        "best_clip_ratios": ratio_vec.tolist(),
        "best_weighted_mse": err_vec.tolist(),
        "clip_ratio_range": [float(ratio_vec.min().item()), float(ratio_vec.max().item())],
        "weighted_mse_range": [float(err_vec.min().item()), float(err_vec.max().item())],
    }


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    os.makedirs(args.outdir, exist_ok=True)
    log_path = os.path.join(args.outdir, "analyze_nsaq_quant_targets.log")
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("Conducting Command: %s", " ".join(sys.argv))

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.get("dtype", "fp16"))
    clip_ratios = parse_float_list(cfg.clip_ratios)
    n_bits = int(cfg.weight_n_bits)
    target_layer_names = list(cfg.target_layer_names)
    cfg.model["from_pretrained"] = args.ckpt_path

    logger.info("Use stats: %s", args.stats_path)
    logger.info("Use n_bits=%d, clip_ratios=%s", n_bits, clip_ratios)
    logger.info("Target layers: %s", target_layer_names)

    stats = torch.load(args.stats_path, map_location="cpu")

    vae = build_module(cfg.vae, MODELS)
    input_size = (cfg.num_frames, *cfg.image_size)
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
    model = model.to(device, dtype).eval()
    resolved_layers = resolve_target_layers(model, target_layer_names)

    all_results = {}
    for layer_name, module in resolved_layers.items():
        if not hasattr(module, "weight"):
            raise ValueError(f"Layer {layer_name} has no weight attribute")
        if layer_name not in stats:
            raise ValueError(f"Layer {layer_name} not found in stats file")
        logger.info("Analyze layer: %s", layer_name)
        weight = module.weight.detach().to(device)
        stats_by_timestep = {k: v.to(device) for k, v in stats[layer_name].items()}
        layer_result = analyze_layer(weight, stats_by_timestep, n_bits=n_bits, clip_ratios=clip_ratios)
        all_results[layer_name] = {
            "per_timestep": layer_result,
            "summary": build_similarity_summary(layer_result),
        }

    result_path = os.path.join(args.outdir, "exp2_analysis.json")
    with open(result_path, "w") as f:
        json.dump(all_results, f, indent=2)
    torch.save(all_results, os.path.join(args.outdir, "exp2_analysis.pt"))
    logger.info("Saved analysis to %s", result_path)


if __name__ == "__main__":
    main()
