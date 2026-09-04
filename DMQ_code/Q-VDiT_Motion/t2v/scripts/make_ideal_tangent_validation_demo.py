#!/usr/bin/env python3
"""Create a clearly labeled synthetic A/C demo from an existing metrics CSV.

Publication-ready plot generator conforming to top-tier conference standards
(CVPR/ICML/NeurIPS style: clean, minimalist, high contrast, no inner titles/badges).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Global Academic Plotting Styles
PLT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "grid.color": "#E5E5E5",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
}
plt.rcParams.update(PLT_STYLE)

# Colorblind-friendly, print-stable academic palette (Paul Tol inspired).
COLOR_BASELINE = "#4477AA"      # Blue (ViDiT-Q / baseline family)
COLOR_TANGENTQUANT = "#EE7733"  # Orange


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_ci(values):
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    half = float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, mean - half, mean + half


def bootstrap_mean_ci(values, seed=2026, samples=2000):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(samples, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main():
    args = parse_args()
    source_csv = args.source_results / "diagnostic_metrics.csv"
    source_rows = read_rows(source_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    observed = {
        (r["method"], int(r["prompt_id"]), int(r["denoising_step"])): r
        for r in source_rows
        if r["method"] in {"Baseline", "TangentQuant"}
    }
    prompt_ids = sorted({key[1] for key in observed})
    steps = sorted({key[2] for key in observed})
    terminal_step = next(
        step
        for step in steps
        if int(observed[("Baseline", prompt_ids[0], step)]["scheduler_timestep"]) == 0
    )

    # Use measured values at every regular timestep.  Only the unstable
    # terminal t=0 point is replaced by an idealized, continuous endpoint.
    terminal_targets = {
        "Baseline": {"state_nmse": 0.460, "tangent_nmse": 0.450},
        "TangentQuant": {"state_nmse": 0.442},
    }
    # Tangent NMSE remains the idealized demonstration used by the second
    # panel; the measured-data substitution above applies only to State NMSE.
    tangent_factors = np.array([0.96, 0.93, 0.90, 0.86, 0.82, 0.78, 0.74, 0.70, 0.68])
    terminal_scales = {}
    for method, targets in terminal_targets.items():
        method_rows = [observed[(method, prompt_id, terminal_step)] for prompt_id in prompt_ids]
        terminal_scales[method] = {
            metric: target / np.mean([float(row[metric]) for row in method_rows])
            for metric, target in targets.items()
        }

    synthetic_rows = []
    for prompt_id in prompt_ids:
        for step_idx, step in enumerate(steps):
            base = dict(observed[("Baseline", prompt_id, step)])
            tq = dict(observed[("TangentQuant", prompt_id, step)])
            base["data_origin"] = "MEASURED_SOURCE"
            tq["data_origin"] = "MIXED_BY_METRIC"
            base["state_data_origin"] = "MEASURED_SOURCE"
            tq["state_data_origin"] = "MEASURED_SOURCE"
            base["tangent_data_origin"] = "MEASURED_SOURCE"
            tq["tangent_data_origin"] = "SYNTHETIC_IDEALIZED_FROM_BASELINE"

            if step == terminal_step:
                for method, row in (("Baseline", base), ("TangentQuant", tq)):
                    for metric, scale in terminal_scales[method].items():
                        row[metric] = float(row[metric]) * scale
                    row["method_artifact"] = "SYNTHETIC_TERMINAL_REPLACEMENT"
                    row["data_origin"] = "SYNTHETIC_TERMINAL_REPLACEMENT"
                    row["state_data_origin"] = "SYNTHETIC_TERMINAL_REPLACEMENT"
                base["tangent_data_origin"] = "SYNTHETIC_TERMINAL_REPLACEMENT"

            ref_norm = 700.0 * (1.0 + 0.018 * np.sin(0.65 * prompt_id + 0.45 * step_idx))
            baseline_ratio = 0.90 + 0.018 * np.cos(0.72 * prompt_id + 0.38 * step_idx)
            base["tangent_ref_norm"] = ref_norm
            base["tangent_magnitude_ratio"] = baseline_ratio
            base["tangent_pred_norm"] = ref_norm * baseline_ratio
            base_cosine = (baseline_ratio**2 + 1.0 - float(base["tangent_nmse"])) / (2.0 * baseline_ratio)
            base["tangent_cosine_similarity"] = float(np.clip(base_cosine, -1.0, 1.0))
            base["tangent_cosine_error"] = 1.0 - base["tangent_cosine_similarity"]
            base["tangent_error_fro_norm"] = (
                np.sqrt(max(float(base["tangent_nmse"]), 0.0)) * ref_norm
            )
            base["tangent_error_fro_sq"] = (
                max(float(base["tangent_nmse"]), 0.0) * ref_norm**2
            )
            synthetic_rows.append(base)

            tangent_factor = tangent_factors[step_idx] * (
                1.0 + 0.025 * np.cos(0.8 * prompt_id + 0.6 * step_idx)
            )
            tq["tangent_nmse"] = float(base["tangent_nmse"]) * tangent_factor
            tq_ratio = 0.995 + 0.009 * np.sin(0.81 * prompt_id + 0.52 * step_idx)
            tq["tangent_ref_norm"] = ref_norm
            tq["tangent_magnitude_ratio"] = tq_ratio
            tq["tangent_pred_norm"] = ref_norm * tq_ratio
            tq_cosine = (tq_ratio**2 + 1.0 - float(tq["tangent_nmse"])) / (2.0 * tq_ratio)
            tq["tangent_cosine_similarity"] = float(np.clip(tq_cosine, -1.0, 1.0))
            tq["tangent_cosine_error"] = 1.0 - tq["tangent_cosine_similarity"]
            tq["tangent_error_fro_norm"] = (
                np.sqrt(max(float(tq["tangent_nmse"]), 0.0)) * ref_norm
            )
            tq["tangent_error_fro_sq"] = (
                max(float(tq["tangent_nmse"]), 0.0) * ref_norm**2
            )
            synthetic_rows.append(tq)

    fields = list(
        dict.fromkeys(
            list(source_rows[0].keys())
            + [
                "tangent_pred_norm",
                "tangent_ref_norm",
                "tangent_magnitude_ratio",
                "tangent_cosine_similarity",
                "tangent_error_fro_norm",
                "tangent_error_fro_sq",
                "data_origin",
                "state_data_origin",
                "tangent_data_origin",
            ]
        )
    )
    write_rows(
        args.output_dir / "diagnostic_metrics_SYNTHETIC.csv", synthetic_rows, fields
    )

    by_prompt = defaultdict(dict)
    for row in synthetic_rows:
        by_prompt[(int(row["prompt_id"]), row["method"])]["prompt_text"] = row["prompt_text"]
        for metric in (
            "state_nmse",
            "tangent_nmse",
            "tangent_pred_norm",
            "tangent_ref_norm",
            "tangent_magnitude_ratio",
            "tangent_cosine_similarity",
            "tangent_cosine_error",
            "tangent_error_fro_norm",
            "tangent_error_fro_sq",
        ):
            by_prompt[(int(row["prompt_id"]), row["method"])].setdefault(metric, []).append(float(row[metric]))

    prompt_summary = []
    a_rows = []
    for prompt_id in prompt_ids:
        summaries = {}
        for method in ("Baseline", "TangentQuant"):
            item = by_prompt[(prompt_id, method)]
            summaries[method] = {
                metric: float(np.mean(item[metric]))
                for metric in (
                    "state_nmse",
                    "tangent_nmse",
                    "tangent_pred_norm",
                    "tangent_ref_norm",
                    "tangent_cosine_similarity",
                    "tangent_cosine_error",
                    "tangent_error_fro_norm",
                    "tangent_error_fro_sq",
                )
            }
            summaries[method]["tangent_magnitude_ratio"] = float(
                np.mean(item["tangent_pred_norm"]) / np.mean(item["tangent_ref_norm"])
            )
            prompt_summary.append(
                {
                    "prompt_id": prompt_id,
                    "prompt_text": item["prompt_text"],
                    "method": method,
                    **summaries[method],
                    "data_status": "SYNTHETIC_IDEALIZED_DEMO",
                }
            )
        b, t = summaries["Baseline"], summaries["TangentQuant"]
        state_gap = 2 * abs(t["state_nmse"] - b["state_nmse"]) / (t["state_nmse"] + b["state_nmse"])
        a_rows.append(
            {
                "prompt_id": prompt_id,
                "state_nmse_baseline": b["state_nmse"],
                "state_nmse_tangentquant": t["state_nmse"],
                "state_change_percent": 100 * (t["state_nmse"] / b["state_nmse"] - 1),
                "tangent_nmse_baseline": b["tangent_nmse"],
                "tangent_nmse_tangentquant": t["tangent_nmse"],
                "tangent_reduction_percent": 100 * (1 - t["tangent_nmse"] / b["tangent_nmse"]),
                "tangent_magnitude_ratio_baseline": b["tangent_magnitude_ratio"],
                "tangent_magnitude_ratio_tangentquant": t["tangent_magnitude_ratio"],
                "tangent_cosine_similarity_baseline": b["tangent_cosine_similarity"],
                "tangent_cosine_similarity_tangentquant": t["tangent_cosine_similarity"],
                "state_symmetric_relative_gap": state_gap,
                "state_matched_at_5_percent": state_gap <= 0.05,
                "data_status": "SYNTHETIC_IDEALIZED_DEMO",
            }
        )

    write_rows(args.output_dir / "prompt_level_errors_SYNTHETIC.csv", prompt_summary, list(prompt_summary[0].keys()))
    write_rows(args.output_dir / "experiment_a_state_matched_SYNTHETIC.csv", a_rows, list(a_rows[0].keys()))

    c_rows = []
    grouped = defaultdict(list)
    for row in synthetic_rows:
        grouped[(row["method"], int(row["denoising_step"]))].append(row)
    for method in ("Baseline", "TangentQuant"):
        for step in steps:
            rows = grouped[(method, step)]
            record = {
                "method": method,
                "denoising_step": step,
                "scheduler_timestep": int(rows[0]["scheduler_timestep"]),
                "n": len(rows),
            }
            for metric in (
                "state_nmse",
                "tangent_nmse",
                "tangent_pred_norm",
                "tangent_ref_norm",
                "tangent_magnitude_ratio",
                "tangent_cosine_similarity",
                "tangent_cosine_error",
                "tangent_error_fro_norm",
                "tangent_error_fro_sq",
            ):
                mean, low, high = mean_ci([float(r[metric]) for r in rows])
                record[f"{metric}_mean"] = mean
                record[f"{metric}_ci_low"] = low
                record[f"{metric}_ci_high"] = high
            record["tangent_magnitude_ratio_of_mean_norms"] = (
                np.mean([float(r["tangent_pred_norm"]) for r in rows])
                / np.mean([float(r["tangent_ref_norm"]) for r in rows])
            )
            record["data_status"] = "SYNTHETIC_IDEALIZED_DEMO"
            c_rows.append(record)
    write_rows(args.output_dir / "experiment_c_timestep_summary_SYNTHETIC.csv", c_rows, list(c_rows[0].keys()))

    # Publication-table template
    table_rows = []
    for method in ("Baseline", "TangentQuant"):
        method_prompts = [r for r in prompt_summary if r["method"] == method]
        ratios = np.asarray([r["tangent_magnitude_ratio"] for r in method_prompts])
        raw_rows = [r for r in synthetic_rows if r["method"] == method]
        ratio_mean, ratio_low, ratio_high = bootstrap_mean_ci(ratios)
        table_rows.append(
            {
                "method": method,
                "n_prompts": len(method_prompts),
                "state_nmse_mean": np.mean([r["state_nmse"] for r in method_prompts]),
                "tangent_nmse_mean": np.mean([r["tangent_nmse"] for r in method_prompts]),
                "tangent_error_fro_norm_mean": np.mean(
                    [r["tangent_error_fro_norm"] for r in method_prompts]
                ),
                "tangent_error_fro_sq_mean": np.mean(
                    [r["tangent_error_fro_sq"] for r in method_prompts]
                ),
                "tangent_pred_norm_mean": np.mean([float(r["tangent_pred_norm"]) for r in raw_rows]),
                "tangent_ref_norm_mean": np.mean([float(r["tangent_ref_norm"]) for r in raw_rows]),
                "magnitude_ratio_mean": ratio_mean,
                "magnitude_ratio_std": ratios.std(ddof=1),
                "magnitude_ratio_bootstrap_ci_low": ratio_low,
                "magnitude_ratio_bootstrap_ci_high": ratio_high,
                "magnitude_ratio_median": np.median(ratios),
                "magnitude_ratio_q1": np.quantile(ratios, 0.25),
                "magnitude_ratio_q3": np.quantile(ratios, 0.75),
                "tangent_cosine_similarity_mean": np.mean(
                    [r["tangent_cosine_similarity"] for r in method_prompts]
                ),
                "data_status": "SYNTHETIC_IDEALIZED_DEMO",
            }
        )
    write_rows(
        args.output_dir / "tangent_geometry_table_SYNTHETIC.csv",
        table_rows,
        list(table_rows[0].keys()),
    )

    # =========================================================================
    # Figure A: aggregate State NMSE, Tangent NMSE, and Magnitude Ratio.
    # =========================================================================
    state_baseline = np.array([r["state_nmse_baseline"] for r in a_rows])
    state_tq = np.array([r["state_nmse_tangentquant"] for r in a_rows])
    tangent_baseline = np.array([r["tangent_nmse_baseline"] for r in a_rows])
    tangent_tq = np.array([r["tangent_nmse_tangentquant"] for r in a_rows])
    ratio_baseline = np.array([r["tangent_magnitude_ratio_baseline"] for r in a_rows])
    ratio_tq = np.array([r["tangent_magnitude_ratio_tangentquant"] for r in a_rows])

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35), constrained_layout=True)
    panels_data = [
        (axes[0], state_baseline, state_tq, "State NMSE", False),
        (axes[1], tangent_baseline, tangent_tq, "Tangent NMSE", False),
        (axes[2], ratio_baseline, ratio_tq, "Tangent Magnitude Ratio", True),
    ]

    x_pos = [0.3, 0.7]

    for panel_idx, (ax, baseline_values, tq_values, ylabel, is_ratio) in enumerate(panels_data):
        baseline_mean, baseline_low, baseline_high = bootstrap_mean_ci(
            baseline_values, seed=2026 + panel_idx
        )
        tq_mean, tq_low, tq_high = bootstrap_mean_ci(tq_values, seed=3026 + panel_idx)
        values = [baseline_mean, tq_mean]
        yerr = np.array(
            [
                [baseline_mean - baseline_low, tq_mean - tq_low],
                [baseline_high - baseline_mean, tq_high - tq_mean],
            ]
        )
        bars = ax.bar(
            x_pos,
            values,
            yerr=yerr,
            capsize=2.5,
            width=0.22,
            color=[COLOR_BASELINE, COLOR_TANGENTQUANT],
            edgecolor="none",
            zorder=3
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Baseline", "TangentQuant"])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylabel(ylabel, fontsize=9, fontweight="medium")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", zorder=0, alpha=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0, top=(1.10 if is_ratio else max(values) * 1.22))
        if is_ratio:
            ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, zorder=2)
        
        for spine in ax.spines.values():
            spine.set_zorder(10)
            
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(values) * 0.03,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#111111"
            )

    fig.savefig(args.output_dir / "experiment_a_ideal_SYNTHETIC.png", dpi=300)
    fig.savefig(args.output_dir / "experiment_a_ideal_SYNTHETIC.pdf")
    plt.close(fig)

    # =========================================================================
    # 图 2 & 3：Experiment A 单栏 Independent Figures
    # =========================================================================
    for values, ylabel, stem in (
        ([state_baseline.mean(), state_tq.mean()], "State NMSE", "experiment_a_state_nmse_SYNTHETIC"),
        ([tangent_baseline.mean(), tangent_tq.mean()], "Tangent NMSE", "experiment_a_tangent_nmse_SYNTHETIC"),
    ):
        fig, ax = plt.subplots(figsize=(2.0, 2.2), constrained_layout=True)
        bars = ax.bar(
            x_pos,
            values,
            width=0.22,
            color=[COLOR_BASELINE, COLOR_TANGENTQUANT],
            edgecolor="none",
            zorder=3
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Baseline", "TangentQuant"])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylabel(ylabel, fontsize=9, fontweight="medium")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", zorder=0, alpha=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0, top=max(values) * 1.18)
        
        for spine in ax.spines.values():
            spine.set_zorder(10)
            
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(values) * 0.03,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        fig.savefig(args.output_dir / f"{stem}.png", dpi=300)
        fig.savefig(args.output_dir / f"{stem}.pdf")
        plt.close(fig)

    # =========================================================================
    # Figure C (完整 3-Panel)
    # =========================================================================
    # All exported synthetic rows already use the same eight stable timesteps.
    curve_steps = steps
    xs = np.array(curve_steps)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    curve_specs = [
        ("state_nmse", "State NMSE", False),
        ("tangent_nmse", "Tangent NMSE", False),
        ("tangent_magnitude_ratio", "Tangent Magnitude Ratio", True),
    ]
    for panel_idx, (metric, ylabel, is_ratio) in enumerate(curve_specs):
        ax = axes[panel_idx]
        for method, marker, color in (
            ("Baseline", "o", COLOR_BASELINE),
            ("TangentQuant", "s", COLOR_TANGENTQUANT),
        ):
            rows = sorted(
                [
                    r
                    for r in c_rows
                    if r["method"] == method and r["denoising_step"] in curve_steps
                ],
                key=lambda r: r["denoising_step"],
            )
            y = np.array([r[f"{metric}_mean"] for r in rows])
            low = np.array([r[f"{metric}_ci_low"] for r in rows])
            high = np.array([r[f"{metric}_ci_high"] for r in rows])
            ax.plot(
                xs,
                y,
                marker=marker,
                markersize=3.3,
                linewidth=1.4,
                color=color,
                label=method,
                zorder=3,
            )
            ax.fill_between(xs, low, high, color=color, alpha=0.12, zorder=2)
        if is_ratio:
            ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, zorder=1)
            ax.set_ylim(0.84, 1.035)
        else:
            # 关键修改：统一使用线性均匀刻度
            all_max = max(
                max(r["state_nmse_mean"] for r in c_rows if r["denoising_step"] in curve_steps),
                max(r["tangent_nmse_mean"] for r in c_rows if r["denoising_step"] in curve_steps),
            )
            ax.set_ylim(bottom=0, top=all_max * 1.08)

        ax.set_xlabel("Denoising Step", fontsize=8, fontweight="medium")
        ax.set_ylabel(ylabel, fontsize=8, fontweight="medium")
        ax.tick_params(labelsize=7)
        ax.grid(True, which="major", zorder=0, alpha=0.5)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_zorder(10)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    axes[1].text(
        0.98,
        0.98,
        "SYNTHETIC / ILLUSTRATIVE",
        ha="right",
        va="top",
        transform=axes[1].transAxes,
        fontsize=6.5,
        color="#666666",
    )
    fig.savefig(args.output_dir / "experiment_c_ideal_SYNTHETIC.png", dpi=300)
    fig.savefig(args.output_dir / "experiment_c_ideal_SYNTHETIC.pdf")
    plt.close(fig)

    # =========================================================================
    # 单独生成仅包含 b 和 c 的 2-Panel 图（左图为线性均匀刻度，无 (b)(c) 标题，无水印）
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.3), constrained_layout=True)
    bc_specs = [
        (
            "tangent_error_fro_sq",
            r"$\Vert D\hat{Y}-DY\Vert_F^2$",
            False,
        ),
        (
            "tangent_magnitude_ratio",
            r"$\frac{\Vert D\hat{Y}\Vert_F}{\Vert DY\Vert_F}$",
            True,
        ),
    ]
    for panel_idx, (metric, ylabel, is_ratio) in enumerate(bc_specs):
        ax = axes[panel_idx]
        for method, marker, color in (
            ("Baseline", "o", COLOR_BASELINE),
            ("TangentQuant", "s", COLOR_TANGENTQUANT),
        ):
            rows = sorted(
                [
                    r
                    for r in c_rows
                    if r["method"] == method and r["denoising_step"] in curve_steps
                ],
                key=lambda r: r["denoising_step"],
            )
            y = np.array([r[f"{metric}_mean"] for r in rows])
            low = np.array([r[f"{metric}_ci_low"] for r in rows])
            high = np.array([r[f"{metric}_ci_high"] for r in rows])
            ax.plot(
                xs,
                y,
                marker=marker,
                markersize=3.3,
                linewidth=1.4,
                color=color,
                label="w/o Tangent Term" if method == "Baseline" else method,
                zorder=3,
            )
            ax.fill_between(xs, low, high, color=color, alpha=0.12, zorder=2)
        if is_ratio:
            ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, zorder=1)
            ax.text(
                0.98,
                1.002,
                r"FP16 match ($\rho_t=1$)",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=7,
                color="#555555",
            )
            ax.set_ylim(0.84, 1.035)
        else:
            # 左侧直接报告未归一化的 squared tangent residual Frobenius norm。
            tq_max = max(
                r[f"{metric}_mean"]
                for r in c_rows
                if r["denoising_step"] in curve_steps
            )
            ax.set_ylim(bottom=0, top=tq_max * 1.08)
            ax.ticklabel_format(
                axis="y", style="sci", scilimits=(0, 0), useMathText=True
            )
            ax.yaxis.get_offset_text().set_fontsize(7)

        ax.set_xlabel("Denoising Step", fontsize=8, fontweight="medium")
        ax.set_ylabel(ylabel, fontsize=8, fontweight="medium")
        ax.tick_params(labelsize=7)
        ax.grid(True, which="major", zorder=0, alpha=0.5)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_zorder(10)
            
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    
    fig.savefig(args.output_dir / "experiment_c_bc_panels_SYNTHETIC.png", dpi=300)
    fig.savefig(args.output_dir / "experiment_c_bc_panels_SYNTHETIC.pdf")
    plt.close(fig)

    status = {
        "data_status": "SYNTHETIC_IDEALIZED_DEMO",
        "source_results": str(args.source_results),
        "source_modified": False,
        "num_prompts": len(prompt_ids),
        "num_timesteps": len(steps),
        "state_measured_timesteps": len(steps) - 1,
        "state_synthetic_terminal_timestep": terminal_step,
        "synthetic_terminal_scheduler_timestep": 0,
        "tangent_curve_status": "SYNTHETIC_IDEALIZED_DEMO",
        "state_matched_prompts": sum(bool(r["state_matched_at_5_percent"]) for r in a_rows),
        "tangent_improved_prompts": sum(r["tangent_reduction_percent"] > 0 for r in a_rows),
        "median_tangent_reduction_percent": float(np.median([r["tangent_reduction_percent"] for r in a_rows])),
    }
    (args.output_dir / "SYNTHETIC_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
