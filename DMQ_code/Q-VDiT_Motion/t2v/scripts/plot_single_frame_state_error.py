#!/usr/bin/env python3
"""Plot real single-frame state-error heatmaps from cached replay tensors."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tangentquant-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--tangent-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-id", type=int, default=0)
    parser.add_argument("--denoising-step", type=int, default=87)
    parser.add_argument("--frame-index", type=int, default=8)
    return parser.parse_args()


def artifact_path(root: Path, prompt_id: int) -> Path:
    index_path = root / "artifacts_index.csv"
    if index_path.is_file():
        with index_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if int(row["prompt_id"]) == prompt_id:
                    return Path(row["artifact_path"])
    fallback = root / "tensors" / f"sample_{prompt_id:05d}.pt"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"No tensor artifact for prompt_id={prompt_id} under {root}")


def load_item(root: Path, prompt_id: int):
    path = artifact_path(root, prompt_id)
    return path, torch.load(path, map_location="cpu")


def step_tensor(item, denoising_step: int):
    step_indices = [int(value) for value in item["step_indices"]]
    if denoising_step not in step_indices:
        raise ValueError(
            f"denoising_step={denoising_step} is unavailable; choices={step_indices}"
        )
    index = step_indices.index(denoising_step)
    return item["epsilon"][index].detach().float(), index


def frame_error(method_value, reference_value, frame_index: int):
    if method_value.shape != reference_value.shape:
        raise ValueError(
            f"Tensor shape mismatch: method={tuple(method_value.shape)}, "
            f"reference={tuple(reference_value.shape)}"
        )
    if not 0 <= frame_index < reference_value.shape[1]:
        raise IndexError(
            f"frame_index={frame_index} is outside [0, {reference_value.shape[1] - 1}]"
        )
    error = method_value[:, frame_index] - reference_value[:, frame_index]
    heatmap = torch.sqrt(torch.mean(error.square(), dim=0)).numpy()
    squared_frobenius = float(error.square().sum().item())
    reference_energy = float(reference_value[:, frame_index].square().sum().item())
    normalized_squared_error = squared_frobenius / (reference_energy + 1e-12)
    return heatmap, squared_frobenius, normalized_squared_error


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fp_path, fp_item = load_item(args.fp_dir, args.prompt_id)
    baseline_path, baseline_item = load_item(args.baseline_dir, args.prompt_id)
    tangent_path, tangent_item = load_item(args.tangent_dir, args.prompt_id)

    reference, fp_step_index = step_tensor(fp_item, args.denoising_step)
    baseline, baseline_step_index = step_tensor(baseline_item, args.denoising_step)
    tangent, tangent_step_index = step_tensor(tangent_item, args.denoising_step)

    scheduler_timestep = int(fp_item["scheduler_timesteps"][fp_step_index])
    if scheduler_timestep == 0:
        raise ValueError(
            "scheduler_timestep=0 is intentionally rejected because this terminal point "
            "is numerically unstable; choose an earlier denoising step."
        )

    baseline_map, baseline_sq, baseline_nmse = frame_error(
        baseline, reference, args.frame_index
    )
    tangent_map, tangent_sq, tangent_nmse = frame_error(
        tangent, reference, args.frame_index
    )
    difference = baseline_map - tangent_map

    reference_d = reference.diff(dim=1)
    baseline_d = baseline.diff(dim=1)
    tangent_d = tangent.diff(dim=1)
    tangent_baseline_map, tangent_baseline_sq, tangent_baseline_nmse = frame_error(
        baseline_d, reference_d, args.frame_index
    )
    tangent_tq_map, tangent_tq_sq, tangent_tq_nmse = frame_error(
        tangent_d, reference_d, args.frame_index
    )
    tangent_difference = tangent_baseline_map - tangent_tq_map

    shared_max = float(max(baseline_map.max(), tangent_map.max()))
    difference_max = float(np.max(np.abs(difference)))
    if shared_max <= 0:
        shared_max = 1.0
    if difference_max <= 0:
        difference_max = 1.0

    tangent_shared_max = float(max(tangent_baseline_map.max(), tangent_tq_map.max()))
    tangent_difference_max = float(np.max(np.abs(tangent_difference)))
    if tangent_shared_max <= 0:
        tangent_shared_max = 1.0
    if tangent_difference_max <= 0:
        tangent_difference_max = 1.0

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)

    image_baseline = axes[0].imshow(
        baseline_map, cmap="magma", vmin=0.0, vmax=shared_max, interpolation="nearest"
    )
    axes[1].imshow(
        tangent_map, cmap="magma", vmin=0.0, vmax=shared_max, interpolation="nearest"
    )
    image_difference = axes[2].imshow(
        difference,
        cmap="RdBu_r",
        vmin=-difference_max,
        vmax=difference_max,
        interpolation="nearest",
    )

    axes[0].set_title(
        rf"Baseline  $\|E_f\|_F^2={baseline_sq:.1f}$", fontsize=8
    )
    axes[1].set_title(
        rf"TangentQuant  $\|E_f\|_F^2={tangent_sq:.1f}$", fontsize=8
    )
    axes[2].set_title("Baseline − TangentQuant", fontsize=8)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel(r"Single-frame latent state error $E_f$")

    shared_bar = fig.colorbar(
        image_baseline,
        ax=axes[:2],
        shrink=0.84,
        pad=0.02,
        location="bottom",
        aspect=28,
    )
    shared_bar.set_label(r"$\sqrt{\mathrm{mean}_c(E_f^2)}$", fontsize=7)
    shared_bar.ax.tick_params(labelsize=6)
    difference_bar = fig.colorbar(
        image_difference,
        ax=axes[2],
        shrink=0.84,
        pad=0.02,
        location="bottom",
        aspect=14,
    )
    difference_bar.set_label("positive: TangentQuant lower", fontsize=7)
    difference_bar.ax.tick_params(labelsize=6)

    stem = (
        f"single_frame_state_error_p{args.prompt_id:02d}_"
        f"s{args.denoising_step:03d}_f{args.frame_index:02d}"
    )
    png_path = args.output_dir / f"{stem}.png"
    pdf_path = args.output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    tangent_fig, tangent_axes = plt.subplots(
        1, 3, figsize=(7.2, 2.45), constrained_layout=True
    )
    tangent_image_baseline = tangent_axes[0].imshow(
        tangent_baseline_map,
        cmap="magma",
        vmin=0.0,
        vmax=tangent_shared_max,
        interpolation="nearest",
    )
    tangent_axes[1].imshow(
        tangent_tq_map,
        cmap="magma",
        vmin=0.0,
        vmax=tangent_shared_max,
        interpolation="nearest",
    )
    tangent_image_difference = tangent_axes[2].imshow(
        tangent_difference,
        cmap="RdBu_r",
        vmin=-tangent_difference_max,
        vmax=tangent_difference_max,
        interpolation="nearest",
    )
    tangent_axes[0].set_title(
        rf"Baseline  $\|(DE)_f\|_F^2={tangent_baseline_sq:.1f}$", fontsize=8
    )
    tangent_axes[1].set_title(
        rf"TangentQuant  $\|(DE)_f\|_F^2={tangent_tq_sq:.1f}$", fontsize=8
    )
    tangent_axes[2].set_title("Baseline − TangentQuant", fontsize=8)
    for ax in tangent_axes:
        ax.set_xticks([])
        ax.set_yticks([])
    tangent_axes[0].set_ylabel(
        r"Tangent error $(DE)_f=(D\hat{Y}-DY)_f$"
    )
    tangent_shared_bar = tangent_fig.colorbar(
        tangent_image_baseline,
        ax=tangent_axes[:2],
        shrink=0.84,
        pad=0.02,
        location="bottom",
        aspect=28,
    )
    tangent_shared_bar.set_label(
        r"$\sqrt{\mathrm{mean}_c((DE)_f^2)}$", fontsize=7
    )
    tangent_shared_bar.ax.tick_params(labelsize=6)
    tangent_difference_bar = tangent_fig.colorbar(
        tangent_image_difference,
        ax=tangent_axes[2],
        shrink=0.84,
        pad=0.02,
        location="bottom",
        aspect=14,
    )
    tangent_difference_bar.set_label("positive: TangentQuant lower", fontsize=7)
    tangent_difference_bar.ax.tick_params(labelsize=6)

    tangent_stem = (
        f"single_frame_tangent_error_p{args.prompt_id:02d}_"
        f"s{args.denoising_step:03d}_f{args.frame_index:02d}_to_"
        f"f{args.frame_index + 1:02d}"
    )
    tangent_png_path = args.output_dir / f"{tangent_stem}.png"
    tangent_pdf_path = args.output_dir / f"{tangent_stem}.pdf"
    tangent_fig.savefig(tangent_png_path, dpi=300)
    tangent_fig.savefig(tangent_pdf_path)
    plt.close(tangent_fig)

    summary = {
        "data_status": "REAL_CACHED_TENSORS",
        "prompt_id": args.prompt_id,
        "prompt_text": fp_item.get("prompt_text", ""),
        "denoising_step": args.denoising_step,
        "scheduler_timestep": scheduler_timestep,
        "frame_index": args.frame_index,
        "epsilon_shape": list(reference.shape),
        "baseline_squared_frobenius": baseline_sq,
        "tangentquant_squared_frobenius": tangent_sq,
        "baseline_frame_nmse": baseline_nmse,
        "tangentquant_frame_nmse": tangent_nmse,
        "baseline_tangent_squared_frobenius": tangent_baseline_sq,
        "tangentquant_tangent_squared_frobenius": tangent_tq_sq,
        "baseline_tangent_nmse": tangent_baseline_nmse,
        "tangentquant_tangent_nmse": tangent_tq_nmse,
        "baseline_artifact": str(baseline_path),
        "tangentquant_artifact": str(tangent_path),
        "fp16_artifact": str(fp_path),
        "png": str(png_path),
        "pdf": str(pdf_path),
        "tangent_png": str(tangent_png_path),
        "tangent_pdf": str(tangent_pdf_path),
    }
    (args.output_dir / f"{stem}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()