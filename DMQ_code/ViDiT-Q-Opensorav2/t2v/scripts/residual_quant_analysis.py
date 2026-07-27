import argparse
import csv
import json
import math
import os
from collections import defaultdict

import torch


def get_plt(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib.pyplot as plt

    return plt


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze frame residual quantization on captured Open-Sora activations.")
    parser.add_argument("--capture_dir", required=True, help="Directory produced by residual_quant_activation_capture.py")
    parser.add_argument("--outdir", default=None, help="Directory to save plots and summary tables")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--frame_gap", type=int, default=1)
    parser.add_argument("--trim_ratio", type=float, default=0.001, help="For histogram visualization only.")
    parser.add_argument("--num_bins", type=int, default=160)
    parser.add_argument("--max_hist_samples", type=int, default=200000)
    parser.add_argument("--max_quantile_samples", type=int, default=500000)
    return parser.parse_args()


def load_capture_metadata(capture_dir):
    meta_path = os.path.join(capture_dir, "capture_metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")
    with open(meta_path, "r") as f:
        return json.load(f)


def iter_activation_files(capture_dir):
    activation_root = os.path.join(capture_dir, "activations")
    if not os.path.isdir(activation_root):
        raise FileNotFoundError(f"Missing activation directory: {activation_root}")
    for root, _dirs, files in os.walk(activation_root):
        for file_name in sorted(files):
            if file_name.endswith(".pt"):
                yield os.path.join(root, file_name)


def pearson_kurtosis(x):
    x = x.reshape(-1).to(torch.float64)
    if x.numel() == 0:
        return float("nan")
    mean = x.mean()
    centered = x - mean
    var = centered.pow(2).mean()
    if var.item() == 0:
        return 0.0
    fourth = centered.pow(4).mean()
    return float((fourth / (var.pow(2) + 1e-12)).item())


def trim_for_hist(x, trim_ratio, max_quantile_samples):
    flat = x.reshape(-1).to(torch.float32)
    if flat.numel() == 0 or trim_ratio <= 0:
        return flat

    quantile_source = flat
    if flat.numel() > max_quantile_samples:
        step = max(flat.numel() // max_quantile_samples, 1)
        quantile_source = flat[::step][:max_quantile_samples]

    lower = torch.quantile(quantile_source, trim_ratio)
    upper = torch.quantile(quantile_source, 1.0 - trim_ratio)
    return flat[(flat >= lower) & (flat <= upper)]


def downsample_for_hist(x, max_samples):
    if x.numel() <= max_samples:
        return x
    step = max(x.numel() // max_samples, 1)
    return x[::step][:max_samples]


def minmax_quantize_dequantize(x, bits):
    x = x.to(torch.float32)
    q_levels = (1 << bits) - 1
    x_min = x.min()
    x_max = x.max()
    if torch.isclose(x_min, x_max):
        return x.clone()
    scale = (x_max - x_min) / q_levels
    q = torch.round((x - x_min) / scale).clamp(0, q_levels)
    return q * scale + x_min


def mse(a, b):
    return float(torch.mean((a.to(torch.float32) - b.to(torch.float32)) ** 2).item())


def analyze_activation(payload, bits, frame_gap):
    activation = payload["activation"].to(torch.float32)
    prompt = payload["prompt"]
    prompt_index = int(payload["prompt_index"])
    block_index = int(payload["block_index"])
    timestep = int(payload["timestep"])
    num_temporal = int(payload["num_temporal"])
    num_spatial = int(payload["num_spatial"])
    hidden_size = int(payload["hidden_size"])

    if activation.ndim != 4:
        raise ValueError(f"Expected activation [B, T, S, C], got {list(activation.shape)}")
    if activation.shape[1] <= frame_gap:
        return None

    pair_rows = []
    all_cur = []
    all_delta = []
    direct_mses = []
    residual_mses = []
    for frame_idx in range(0, activation.shape[1] - frame_gap):
        x_key = activation[:, frame_idx, :, :]
        x_cur = activation[:, frame_idx + frame_gap, :, :]
        delta = x_cur - x_key

        x_hat = minmax_quantize_dequantize(x_cur, bits)
        delta_hat = minmax_quantize_dequantize(delta, bits)
        x_recon = x_key + delta_hat

        mse_direct = mse(x_hat, x_cur)
        mse_residual = mse(x_recon, x_cur)
        error_drop = 0.0
        if mse_direct > 0:
            error_drop = 100.0 * (1.0 - mse_residual / mse_direct)

        pair_rows.append(
            {
                "prompt_index": prompt_index,
                "prompt": prompt,
                "block_index": block_index,
                "timestep": timestep,
                "frame_idx": frame_idx,
                "frame_next_idx": frame_idx + frame_gap,
                "variance_cur": float(torch.var(x_cur, unbiased=False).item()),
                "variance_delta": float(torch.var(delta, unbiased=False).item()),
                "kurtosis_cur": pearson_kurtosis(x_cur),
                "kurtosis_delta": pearson_kurtosis(delta),
                "mse_direct": mse_direct,
                "mse_residual": mse_residual,
                "error_drop_percent": error_drop,
            }
        )
        all_cur.append(x_cur.reshape(-1))
        all_delta.append(delta.reshape(-1))
        direct_mses.append(mse_direct)
        residual_mses.append(mse_residual)

    agg_cur = torch.cat(all_cur, dim=0)
    agg_delta = torch.cat(all_delta, dim=0)
    aggregate_row = {
        "prompt_index": prompt_index,
        "prompt": prompt,
        "block_index": block_index,
        "timestep": timestep,
        "num_temporal": num_temporal,
        "num_spatial": num_spatial,
        "hidden_size": hidden_size,
        "num_pairs": len(pair_rows),
        "variance_cur": float(torch.var(agg_cur, unbiased=False).item()),
        "variance_delta": float(torch.var(agg_delta, unbiased=False).item()),
        "kurtosis_cur": pearson_kurtosis(agg_cur),
        "kurtosis_delta": pearson_kurtosis(agg_delta),
        "mse_direct": float(sum(direct_mses) / len(direct_mses)),
        "mse_residual": float(sum(residual_mses) / len(residual_mses)),
    }
    if aggregate_row["mse_direct"] > 0:
        aggregate_row["error_drop_percent"] = 100.0 * (1.0 - aggregate_row["mse_residual"] / aggregate_row["mse_direct"])
    else:
        aggregate_row["error_drop_percent"] = 0.0

    return {
        "aggregate_row": aggregate_row,
        "pair_rows": pair_rows,
        "hist_cur": agg_cur,
        "hist_delta": agg_delta,
    }


def save_histogram(cur_values, delta_values, out_path, plt, num_bins, trim_ratio, max_hist_samples, max_quantile_samples, title):
    cur_values = downsample_for_hist(trim_for_hist(cur_values, trim_ratio, max_quantile_samples), max_hist_samples).numpy()
    delta_values = downsample_for_hist(trim_for_hist(delta_values, trim_ratio, max_quantile_samples), max_hist_samples).numpy()
    plt.figure(figsize=(8, 5))
    plt.hist(cur_values, bins=num_bins, alpha=0.45, color="#1f77b4", density=True, label="Current activation")
    plt.hist(delta_values, bins=num_bins, alpha=0.55, color="#d62728", density=True, label="Frame residual")
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean_rows(rows, group_keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)

    result = []
    excluded_numeric_keys = {"prompt_index", "num_temporal", "num_spatial", "hidden_size", "num_pairs", "frame_idx", "frame_next_idx"}
    numeric_keys = [
        k for k in rows[0].keys()
        if k not in group_keys and k not in excluded_numeric_keys and isinstance(rows[0][k], (int, float))
    ]
    for group_value, group_rows in grouped.items():
        merged = {key: value for key, value in zip(group_keys, group_value)}
        for key in numeric_keys:
            merged[key] = float(sum(float(r[key]) for r in group_rows) / len(group_rows))
        result.append(merged)
    return sorted(result, key=lambda row: tuple(row[k] for k in group_keys))


def main():
    args = parse_args()
    capture_dir = os.path.abspath(args.capture_dir)
    outdir = os.path.abspath(args.outdir or os.path.join(capture_dir, f"analysis_w{args.bits}_k{args.frame_gap}"))
    os.makedirs(outdir, exist_ok=True)
    plt = get_plt(os.path.join(outdir, "mpl_cache"))

    metadata = load_capture_metadata(capture_dir)
    aggregate_rows = []
    pair_rows = []
    histogram_rows = []

    hist_dir = os.path.join(outdir, "histograms")
    os.makedirs(hist_dir, exist_ok=True)

    for file_path in iter_activation_files(capture_dir):
        payload = torch.load(file_path, map_location="cpu")
        result = analyze_activation(payload, bits=args.bits, frame_gap=args.frame_gap)
        if result is None:
            continue

        aggregate_row = result["aggregate_row"]
        aggregate_rows.append(aggregate_row)
        pair_rows.extend(result["pair_rows"])

        hist_file = (
            f"prompt_{aggregate_row['prompt_index']:03d}_"
            f"block_{aggregate_row['block_index']:02d}_"
            f"t_{aggregate_row['timestep']:04d}.png"
        )
        hist_path = os.path.join(hist_dir, hist_file)
        save_histogram(
            result["hist_cur"],
            result["hist_delta"],
            out_path=hist_path,
            plt=plt,
            num_bins=args.num_bins,
            trim_ratio=args.trim_ratio,
            max_hist_samples=args.max_hist_samples,
            max_quantile_samples=args.max_quantile_samples,
            title=f"Prompt {aggregate_row['prompt_index']} | block {aggregate_row['block_index']} | t={aggregate_row['timestep']}",
        )
        histogram_rows.append(
            {
                "prompt_index": aggregate_row["prompt_index"],
                "block_index": aggregate_row["block_index"],
                "timestep": aggregate_row["timestep"],
                "histogram_path": hist_path,
            }
        )

    if not aggregate_rows:
        raise RuntimeError("No valid activation files were analyzed.")

    summary_by_block_timestep = mean_rows(aggregate_rows, ["block_index", "timestep"])
    summary_by_timestep = mean_rows(aggregate_rows, ["timestep"])
    summary_global = {
        "capture_dir": capture_dir,
        "outdir": outdir,
        "bits": args.bits,
        "frame_gap": args.frame_gap,
        "num_activation_files": len(aggregate_rows),
        "num_frame_pairs": len(pair_rows),
        "mean_mse_direct": float(sum(row["mse_direct"] for row in aggregate_rows) / len(aggregate_rows)),
        "mean_mse_residual": float(sum(row["mse_residual"] for row in aggregate_rows) / len(aggregate_rows)),
        "mean_error_drop_percent": float(sum(row["error_drop_percent"] for row in aggregate_rows) / len(aggregate_rows)),
        "mean_variance_cur": float(sum(row["variance_cur"] for row in aggregate_rows) / len(aggregate_rows)),
        "mean_variance_delta": float(sum(row["variance_delta"] for row in aggregate_rows) / len(aggregate_rows)),
        "mean_kurtosis_cur": float(sum(row["kurtosis_cur"] for row in aggregate_rows) / len(aggregate_rows)),
        "mean_kurtosis_delta": float(sum(row["kurtosis_delta"] for row in aggregate_rows) / len(aggregate_rows)),
        "capture_metadata": metadata,
    }

    save_csv(os.path.join(outdir, "aggregate_metrics.csv"), aggregate_rows)
    save_csv(os.path.join(outdir, "pair_metrics.csv"), pair_rows)
    save_csv(os.path.join(outdir, "summary_by_block_timestep.csv"), summary_by_block_timestep)
    save_csv(os.path.join(outdir, "summary_by_timestep.csv"), summary_by_timestep)
    save_csv(os.path.join(outdir, "histogram_index.csv"), histogram_rows)

    with open(os.path.join(outdir, "summary_global.json"), "w") as f:
        json.dump(summary_global, f, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir, "summary_by_block_timestep.json"), "w") as f:
        json.dump(summary_by_block_timestep, f, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir, "summary_by_timestep.json"), "w") as f:
        json.dump(summary_by_timestep, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary_global, ensure_ascii=False))


if __name__ == "__main__":
    main()
