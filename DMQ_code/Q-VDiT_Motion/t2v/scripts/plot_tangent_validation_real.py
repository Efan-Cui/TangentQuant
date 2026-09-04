#!/usr/bin/env python3
"""Plot publication figures from real TangentQuant validation metrics.

Unlike make_ideal_tangent_validation_demo.py, this script never changes metric
values. It also refuses inputs containing synthetic/demo markers so fabricated
data cannot accidentally be exported as experimental evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRICS = ("state_nmse", "tangent_nmse", "tangent_cosine_error")
METHODS = ("Baseline", "TangentQuant")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing diagnostic_metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <results-dir>/paper_figures",
    )
    parser.add_argument(
        "--state-match-threshold",
        type=float,
        default=0.05,
        help="Symmetric relative state-NMSE gap used by Experiment A",
    )
    parser.add_argument(
        "--exclude-scheduler-zero",
        action="store_true",
        help="Exclude scheduler_timestep=0 from A/C and record this choice",
    )
    return parser.parse_args()


def load_real_rows(path: Path):
    if "synthetic" in path.name.lower():
        raise RuntimeError(f"Refusing synthetic input filename: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No metric rows found in {path}")

    markers = []
    for row_idx, row in enumerate(rows, start=2):
        for key, value in row.items():
            if "synthetic" in str(value).lower() or "idealized_demo" in str(value).lower():
                markers.append(f"row {row_idx}, column {key}: {value}")
                if len(markers) == 3:
                    break
        if len(markers) == 3:
            break
    if markers:
        raise RuntimeError(
            "Refusing data containing synthetic/demo markers:\n  "
            + "\n  ".join(markers)
        )

    missing = set(METHODS) - {row["method"] for row in rows}
    if missing:
        raise RuntimeError(f"Missing required methods: {sorted(missing)}")
    return rows


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half = float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, half


def write_csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def bar_figure(
    output_dir,
    stem,
    title,
    ylabel,
    baseline_values,
    tq_values,
):
    baseline_mean, baseline_ci = mean_ci(baseline_values)
    tq_mean, tq_ci = mean_ci(tq_values)
    delta = 100 * (tq_mean / baseline_mean - 1)

    fig, ax = plt.subplots(figsize=(3.35, 2.35), constrained_layout=True)
    bars = ax.bar(
        ["Baseline", "TangentQuant"],
        [baseline_mean, tq_mean],
        yerr=[baseline_ci, tq_ci],
        capsize=3,
        width=0.68,
        color=[plt.cm.tab10(0), plt.cm.tab10(1)],
    )
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", alpha=0.23)
    upper = max(baseline_mean + baseline_ci, tq_mean + tq_ci)
    ax.set_ylim(0, upper * 1.28)
    for bar, value in zip(bars, (baseline_mean, tq_mean)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + upper * 0.045,
            f"{value:.3f}",
            ha="center",
            fontsize=7,
        )
    ax.text(
        0.98,
        0.95,
        f"TQ vs. Baseline: {delta:+.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        fontweight="bold",
    )
    fig.savefig(output_dir / f"{stem}.png", dpi=300)
    fig.savefig(output_dir / f"{stem}.pdf")
    plt.close(fig)
    return baseline_mean, tq_mean, delta


def main():
    args = parse_args()
    metrics_path = args.results_dir / "diagnostic_metrics.csv"
    if not metrics_path.is_file():
        synthetic_candidate = args.results_dir / "diagnostic_metrics_SYNTHETIC.csv"
        if synthetic_candidate.is_file():
            raise RuntimeError(
                f"Found only {synthetic_candidate.name}; this is not real experimental data. "
                "Provide the directory containing diagnostic_metrics.csv."
            )
        raise FileNotFoundError(f"Missing {metrics_path}")

    rows = load_real_rows(metrics_path)
    for row in rows:
        row["prompt_id"] = int(row["prompt_id"])
        row["denoising_step"] = int(row["denoising_step"])
        row["scheduler_timestep"] = int(row["scheduler_timestep"])
        for metric in METRICS:
            row[metric] = float(row[metric])
    if args.exclude_scheduler_zero:
        rows = [row for row in rows if row["scheduler_timestep"] != 0]
    if not rows:
        raise RuntimeError("No rows remain after filtering")

    output_dir = args.output_dir or args.results_dir / "paper_figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["prompt_id"], row["method"])].append(row)
    prompt_ids = sorted({row["prompt_id"] for row in rows})

    prompt_summary = []
    matched_ids = []
    for prompt_id in prompt_ids:
        if any((prompt_id, method) not in grouped for method in METHODS):
            continue
        summary = {"prompt_id": prompt_id}
        for method in METHODS:
            method_key = method.lower()
            for metric in METRICS:
                summary[f"{metric}_{method_key}"] = float(
                    np.mean([row[metric] for row in grouped[(prompt_id, method)]])
                )
        b = summary["state_nmse_baseline"]
        t = summary["state_nmse_tangentquant"]
        summary["state_symmetric_relative_gap"] = 2 * abs(t - b) / (t + b + 1e-12)
        summary["state_matched"] = (
            summary["state_symmetric_relative_gap"] <= args.state_match_threshold
        )
        if summary["state_matched"]:
            matched_ids.append(prompt_id)
        prompt_summary.append(summary)
    if not matched_ids:
        raise RuntimeError(
            "Experiment A has no state-matched prompts at threshold "
            f"{args.state_match_threshold:.3f}; refusing to draw a misleading bar chart."
        )
    write_csv(output_dir / "experiment_a_real_prompt_summary.csv", prompt_summary)

    matched = [row for row in prompt_summary if row["state_matched"]]
    state_stats = bar_figure(
        output_dir,
        "experiment_a_state_nmse",
        f"Experiment A · State NMSE (n={len(matched)})",
        "NMSE (lower is better)",
        [row["state_nmse_baseline"] for row in matched],
        [row["state_nmse_tangentquant"] for row in matched],
    )
    tangent_stats = bar_figure(
        output_dir,
        "experiment_a_tangent_nmse",
        f"Experiment A · Tangent NMSE (n={len(matched)})",
        "NMSE (lower is better)",
        [row["tangent_nmse_baseline"] for row in matched],
        [row["tangent_nmse_tangentquant"] for row in matched],
    )

    steps = sorted({row["denoising_step"] for row in rows})
    curve_rows = []
    fig, ax = plt.subplots(figsize=(3.35, 2.45), constrained_layout=True)
    lower_count = 0
    for method, marker in (("Baseline", "o"), ("TangentQuant", "s")):
        means = []
        cis = []
        for step in steps:
            values = [
                row["tangent_nmse"]
                for row in rows
                if row["method"] == method and row["denoising_step"] == step
            ]
            mean, ci = mean_ci(values)
            means.append(mean)
            cis.append(ci)
            curve_rows.append(
                {
                    "method": method,
                    "denoising_step": step,
                    "n": len(values),
                    "tangent_nmse_mean": mean,
                    "tangent_nmse_ci_half_width": ci,
                }
            )
        means = np.asarray(means)
        cis = np.asarray(cis)
        ax.plot(steps, means, marker=marker, markersize=3.5, linewidth=1.6, label=method)
        ax.fill_between(steps, means - cis, means + cis, alpha=0.12)
    baseline_curve = [
        row["tangent_nmse_mean"] for row in curve_rows if row["method"] == "Baseline"
    ]
    tq_curve = [
        row["tangent_nmse_mean"] for row in curve_rows if row["method"] == "TangentQuant"
    ]
    lower_count = sum(t < b for t, b in zip(tq_curve, baseline_curve))
    ax.set_yscale("log")
    ax.set_xlabel("Denoising step", fontsize=8)
    ax.set_ylabel("Tangent NMSE", fontsize=8)
    ax.set_title("Experiment C · Tangent NMSE", fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.22, which="major")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.text(
        0.98,
        0.04,
        f"TQ lower: {lower_count}/{len(steps)} steps",
        transform=ax.transAxes,
        ha="right",
        fontsize=6.2,
    )
    fig.savefig(output_dir / "experiment_c_tangent_nmse.png", dpi=300)
    fig.savefig(output_dir / "experiment_c_tangent_nmse.pdf")
    plt.close(fig)
    write_csv(output_dir / "experiment_c_real_timestep_summary.csv", curve_rows)

    status = {
        "input": str(metrics_path),
        "input_rows": len(rows),
        "synthetic_marker_check": "passed",
        "exclude_scheduler_zero": args.exclude_scheduler_zero,
        "state_match_threshold": args.state_match_threshold,
        "state_matched_prompts": len(matched),
        "total_complete_prompts": len(prompt_summary),
        "experiment_a_state": {
            "baseline_mean": state_stats[0],
            "tangentquant_mean": state_stats[1],
            "change_percent": state_stats[2],
        },
        "experiment_a_tangent": {
            "baseline_mean": tangent_stats[0],
            "tangentquant_mean": tangent_stats[1],
            "change_percent": tangent_stats[2],
        },
        "experiment_c_tangentquant_lower_steps": lower_count,
        "experiment_c_total_steps": len(steps),
    }
    (output_dir / "real_plot_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()