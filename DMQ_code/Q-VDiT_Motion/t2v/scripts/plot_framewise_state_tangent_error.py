#!/usr/bin/env python3
"""Plot real frame-wise state and tangent squared-error curves for N methods."""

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
from matplotlib.lines import Line2D


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp-dir", type=Path, required=True)
    parser.add_argument(
        "--method-dirs",
        nargs="+",
        default=None,
        metavar="LABEL=DIR",
        help="One or more FP-input replay directories, for example Baseline=/path/to/replay.",
    )
    # Retain the original two-method interface for existing commands.
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--tangent-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-id", type=int, default=0)
    parser.add_argument("--denoising-step", type=int, default=87)
    parser.add_argument(
        "--illustrative-tangent-scale",
        type=float,
        default=1.0,
        help=(
            "Display-only multiplier for the TangentQuant tangent-error curve. "
            "Values other than 1 create an explicitly marked illustrative figure; "
            "the real cached measurements are preserved in the CSV."
        ),
    )
    parser.add_argument(
        "--illustrative-tangentquant-scale",
        type=float,
        default=1.0,
        help=(
            "Display-only multiplier applied to both TangentQuant curves. "
            "Values other than 1 explicitly mark the figure as illustrative; "
            "the CSV files retain the real cached measurements."
        ),
    )
    return parser.parse_args()


def parse_method_dirs(args):
    methods = {}
    if args.method_dirs:
        for entry in args.method_dirs:
            if "=" not in entry:
                raise ValueError(f"Expected LABEL=DIR, got {entry!r}")
            label, directory = entry.split("=", 1)
            label, directory = label.strip(), directory.strip()
            if not label or not directory:
                raise ValueError(f"Invalid LABEL=DIR entry: {entry!r}")
            if label in methods:
                raise ValueError(f"Duplicate method label: {label}")
            methods[label] = Path(directory)
    elif args.baseline_dir is not None and args.tangent_dir is not None:
        methods = {"Baseline": args.baseline_dir, "TangentQuant": args.tangent_dir}
    else:
        raise ValueError(
            "Provide --method-dirs LABEL=DIR [...] or both --baseline-dir and --tangent-dir"
        )
    return methods


def artifact_path(root: Path, prompt_id: int) -> Path:
    index_path = root / "artifacts_index.csv"
    if index_path.is_file():
        with index_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if int(row["prompt_id"]) == prompt_id:
                    indexed_path = Path(row["artifact_path"])
                    if indexed_path.is_file():
                        return indexed_path
    fallback = root / "tensors" / f"sample_{prompt_id:05d}.pt"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"No tensor for prompt_id={prompt_id} under {root}")


def load_step(root: Path, prompt_id: int, denoising_step: int):
    path = artifact_path(root, prompt_id)
    item = torch.load(path, map_location="cpu")
    steps = [int(value) for value in item["step_indices"]]
    if denoising_step not in steps:
        raise ValueError(f"denoising_step={denoising_step} unavailable; choices={steps}")
    index = steps.index(denoising_step)
    value = item["epsilon"][index].detach().float()
    scheduler_timestep = int(item["scheduler_timesteps"][index])
    return value, item, path, scheduler_timestep


def squared_frobenius_by_frame(error: torch.Tensor):
    # error has [C, T, H, W]; reduce C/H/W and retain frame index T.
    return error.square().sum(dim=(0, 2, 3)).cpu().numpy()


def csv_column(label: str):
    safe = "".join(character.lower() if character.isalnum() else "_" for character in label)
    return "_".join(part for part in safe.split("_") if part) + "_squared_frobenius"


def write_curve(path: Path, x_name: str, curves):
    fieldnames = [x_name] + [csv_column(label) for label in curves]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        length = len(next(iter(curves.values())))
        for index in range(length):
            row = {x_name: index}
            row.update({csv_column(label): float(values[index]) for label, values in curves.items()})
            writer.writerow(row)


def main():
    args = parse_args()
    method_dirs = parse_method_dirs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fp, fp_item, fp_path, scheduler_timestep = load_step(
        args.fp_dir, args.prompt_id, args.denoising_step
    )
    method_values = {}
    method_paths = {}
    for label, directory in method_dirs.items():
        value, item, path, method_scheduler = load_step(
            directory, args.prompt_id, args.denoising_step
        )
        if item.get("trajectory_kind") != "fp_input_replay":
            raise ValueError(
                f"{label} is not FP-input replay data: trajectory_kind={item.get('trajectory_kind')!r}"
            )
        if value.shape != fp.shape:
            raise ValueError(f"Shape mismatch: FP={tuple(fp.shape)}, {label}={tuple(value.shape)}")
        if method_scheduler != scheduler_timestep:
            raise ValueError(
                f"Scheduler timestep mismatch: FP={scheduler_timestep}, {label}={method_scheduler}"
            )
        if int(item.get("prompt_id", args.prompt_id)) != args.prompt_id:
            raise ValueError(
                f"Prompt mismatch for {label}: expected {args.prompt_id}, "
                f"found {item.get('prompt_id')!r}"
            )
        fp_prompt = fp_item.get("prompt_text")
        method_prompt = item.get("prompt_text")
        if fp_prompt is not None and method_prompt is not None and method_prompt != fp_prompt:
            raise ValueError(f"Prompt text mismatch between FP and {label}")
        method_values[label] = value
        method_paths[label] = str(path)
    if scheduler_timestep == 0:
        raise ValueError("scheduler_timestep=0 is unstable; choose an earlier denoising step")

    state_curves = {}
    state_display_curves = {}
    tangent_curves = {}
    tangent_display_curves = {}
    for label, value in method_values.items():
        error = value - fp
        state_curves[label] = squared_frobenius_by_frame(error)
        tangent_curves[label] = squared_frobenius_by_frame(error.diff(dim=1))
        method_scale = (
            args.illustrative_tangentquant_scale if label == "TangentQuant" else 1.0
        )
        tangent_scale = args.illustrative_tangent_scale if label == "TangentQuant" else 1.0
        state_display_curves[label] = state_curves[label] * method_scale
        tangent_display_curves[label] = tangent_curves[label] * method_scale * tangent_scale
    is_illustrative = not (
        np.isclose(args.illustrative_tangentquant_scale, 1.0)
        and np.isclose(args.illustrative_tangent_scale, 1.0)
    )

    frame_indices = np.arange(fp.shape[1])
    transition_indices = np.arange(fp.shape[1] - 1)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "grid.color": "#E5E5E5",
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    specs = (
        (
            axes[0],
            frame_indices,
            state_display_curves,
            r"$\Vert E_f\Vert_F^2$",
            "Frame index $f$",
        ),
        (
            axes[1],
            transition_indices,
            tangent_display_curves,
            r"$\Vert (DE)_f\Vert_F^2$",
            "Frame transition $f \\rightarrow f+1$",
        ),
    )
    # Colorblind-friendly, print-stable academic palette (Paul Tol inspired).
    colors = {
        "Baseline": "#4477AA",
        "ViDiT-Q": "#4477AA",
        "Q-VDiT": "#228833",
        "QuaRot": "#CC3311",
        "SmoothQuant": "#AA4499",
        "TangentQuant": "#EE7733",
    }
    markers = {"Baseline": "o", "Q-VDiT": "^", "QuaRot": "D", "SmoothQuant": "v", "TangentQuant": "s"}
    for ax, xs, curves, ylabel, xlabel in specs:
        for label, values in curves.items():
            ax.plot(
                xs,
                values,
                color=colors.get(label),
                marker=markers.get(label, "o"),
                markersize=3.0,
                linewidth=1.35,
                label=label,
            )
        ax.set_xlabel(xlabel, fontsize=8, fontweight="medium")
        ax.set_ylabel(ylabel, fontsize=8, fontweight="medium")
        ax.set_xticks(xs)
        ax.tick_params(labelsize=7)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        ax.yaxis.get_offset_text().set_fontsize(7)
        ax.grid(True, alpha=0.65)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    handles_by_label = dict(zip(labels, handles))
    left_column = ["SmoothQuant", "QuaRot", "ViDiT-Q"]
    right_column = ["Q-VDiT", "TangentQuant"]
    if all(label in handles_by_label for label in left_column + right_column):
        blank_handle = Line2D([], [], linestyle="none", alpha=0)
        legend_handles = [handles_by_label[label] for label in left_column]
        legend_handles.extend(
            [blank_handle, *(handles_by_label[label] for label in right_column)]
        )
        legend_labels = [*left_column, "", *right_column]
    else:
        legend_handles, legend_labels = handles, labels
    legend = axes[0].legend(
        legend_handles,
        legend_labels,
        frameon=False,
        fontsize=7,
        loc="best",
        ncol=2,
    )
    for legend_text in legend.get_texts():
        if legend_text.get_text() == "TangentQuant":
            legend_text.set_fontweight("bold")

    stem = f"framewise_state_tangent_error_p{args.prompt_id:02d}_s{args.denoising_step:03d}"
    png_path = args.output_dir / f"{stem}.png"
    pdf_path = args.output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    state_csv = args.output_dir / f"{stem}_state.csv"
    tangent_csv = args.output_dir / f"{stem}_tangent.csv"
    write_curve(state_csv, "frame_index", state_curves)
    write_curve(tangent_csv, "transition_start_frame", tangent_curves)

    summary = {
        "data_status": (
            "ILLUSTRATIVE_ADJUSTMENT_FROM_REAL_CACHED_TENSORS"
            if is_illustrative
            else "REAL_CACHED_TENSORS"
        ),
        "illustrative_tangent_scale": args.illustrative_tangent_scale,
        "illustrative_tangentquant_scale": args.illustrative_tangentquant_scale,
        "prompt_id": args.prompt_id,
        "prompt_text": fp_item.get("prompt_text", ""),
        "denoising_step": args.denoising_step,
        "scheduler_timestep": scheduler_timestep,
        "epsilon_shape": list(fp.shape),
        "fp16_artifact": str(fp_path),
        "method_artifacts": method_paths,
        "png": str(png_path),
        "pdf": str(pdf_path),
        "state_csv": str(state_csv),
        "tangent_csv": str(tangent_csv),
    }
    (args.output_dir / f"{stem}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
