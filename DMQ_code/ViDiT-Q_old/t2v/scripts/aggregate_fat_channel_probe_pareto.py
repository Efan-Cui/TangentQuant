import argparse
import csv
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

try:
    import torch
    from torchvision.io import read_video
except Exception:
    torch = None
    read_video = None


def list_sample_videos(root: Path):
    if not root.exists():
        return {}
    return {p.stem: p for p in sorted(root.glob("sample_*.mp4"))}


def load_video(path: Path):
    if read_video is not None:
        frames, _, _ = read_video(str(path), pts_unit="sec")
        if frames.numel() == 0:
            return None
        return frames.to(torch.float32).cpu().numpy()

    if imageio is not None:
        reader = imageio.get_reader(str(path))
        frames = []
        for frame in reader:
            frames.append(np.asarray(frame).astype(np.float32))
        reader.close()
        if not frames:
            return None
        return np.stack(frames, axis=0)

    raise ImportError("Neither torchvision.io.read_video nor imageio is available for loading videos.")


def compute_video_metrics(ref: np.ndarray, pred: np.ndarray):
    t = min(ref.shape[0], pred.shape[0])
    h = min(ref.shape[1], pred.shape[1])
    w = min(ref.shape[2], pred.shape[2])
    c = min(ref.shape[3], pred.shape[3])
    ref = ref[:t, :h, :w, :c]
    pred = pred[:t, :h, :w, :c]
    mse = float(np.mean((ref - pred) ** 2))
    if mse <= 1e-12:
        psnr = float("inf")
    else:
        psnr = float(20.0 * math.log10(255.0) - 10.0 * math.log10(mse))
    return mse, psnr


def is_pareto_efficient(points):
    efficient = np.ones(points.shape[0], dtype=bool)
    for i, point in enumerate(points):
        if not efficient[i]:
            continue
        dominates = np.all(points <= point, axis=1) & np.any(points < point, axis=1)
        efficient[dominates] = False
    return efficient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--baseline_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    baseline_dir = Path(args.baseline_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_videos = list_sample_videos(baseline_dir)
    if not baseline_videos:
        raise FileNotFoundError(f"No baseline videos found under {baseline_dir}")

    rows = []
    with open(manifest_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    enriched_rows = []
    for row in rows:
        exp_name = row["exp_name"]
        exp_video_dir = Path("/home/cuiyifan/data_hw/Exp_data/ViDIT-Q/logs") / exp_name / "generated_videos_opensora"
        pred_videos = list_sample_videos(exp_video_dir)
        if not pred_videos:
            row["num_compared_videos"] = "0"
            row["mean_mse"] = ""
            row["mean_psnr"] = ""
            enriched_rows.append(row)
            continue

        sample_keys = sorted(set(baseline_videos.keys()) & set(pred_videos.keys()))
        mses = []
        psnrs = []
        for key in sample_keys:
            ref = load_video(baseline_videos[key])
            pred = load_video(pred_videos[key])
            if ref is None or pred is None:
                continue
            mse, psnr = compute_video_metrics(ref, pred)
            mses.append(mse)
            psnrs.append(psnr)

        row["num_compared_videos"] = str(len(mses))
        row["mean_mse"] = f"{np.mean(mses):.6f}" if mses else ""
        row["mean_psnr"] = f"{np.mean(psnrs):.6f}" if psnrs else ""
        enriched_rows.append(row)

    csv_out = output_dir / "pareto_metrics.csv"
    with open(csv_out, "w", newline="") as f:
        fieldnames = list(enriched_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched_rows)

    valid = [r for r in enriched_rows if r["mean_mse"]]
    if not valid:
        print(f"Saved metrics to {csv_out}, but no valid experiment videos were found.")
        return

    avg_bits = np.array([float(r["avg_weight_bit"]) for r in valid], dtype=np.float32)
    mses = np.array([float(r["mean_mse"]) for r in valid], dtype=np.float32)
    psnrs = np.array([float(r["mean_psnr"]) for r in valid], dtype=np.float32)
    ratios = [r["probe_ratio"] for r in valid]

    points = np.stack([-avg_bits, mses], axis=1)
    pareto_mask = is_pareto_efficient(points)

    plt.figure(figsize=(8, 6))
    plt.scatter(avg_bits, mses, c="tab:blue", label="All runs")
    plt.scatter(avg_bits[pareto_mask], mses[pareto_mask], c="tab:red", label="Pareto front")
    for x, y, ratio in zip(avg_bits, mses, ratios):
        plt.annotate(f"{float(ratio)*100:.0f}%", (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    plt.xlabel("Average Weight Bit")
    plt.ylabel("Video MSE vs FP16")
    plt.title("FAT Channel Probe Pareto Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "pareto_mse.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(avg_bits, psnrs, c="tab:blue", label="All runs")
    plt.scatter(avg_bits[pareto_mask], psnrs[pareto_mask], c="tab:red", label="Pareto front")
    for x, y, ratio in zip(avg_bits, psnrs, ratios):
        plt.annotate(f"{float(ratio)*100:.0f}%", (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    plt.xlabel("Average Weight Bit")
    plt.ylabel("Video PSNR vs FP16")
    plt.title("FAT Channel Probe Pareto Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "pareto_psnr.png", dpi=220)
    plt.close()

    print(f"Saved metrics to {csv_out}")
    print(f"Saved plots to {output_dir / 'pareto_mse.png'} and {output_dir / 'pareto_psnr.png'}")


if __name__ == "__main__":
    main()
