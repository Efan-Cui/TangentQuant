"""Analyze the three state-versus-tangent validation experiments.

The input tensors must come from FP-input replay: every quantized model is
evaluated on the same FP16 z_t.  This avoids mixing quantization error with
trajectory drift.
"""

import argparse
import csv
import glob
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tangentquant-matplotlib")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr


COLORS = {"Baseline": "#D55E00", "TangentQuant": "#0072B2"}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Experiments A/B/C for TangentQuant validation.")
    parser.add_argument("--fp_dir", required=True)
    parser.add_argument(
        "--method_dirs",
        nargs="+",
        required=True,
        help="LABEL=DIR entries containing FP-input replay tensors.",
    )
    parser.add_argument("--video_dirs", nargs="*", default=[], help="LABEL=DIR entries; include FP if available.")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--baseline_label", default="Baseline")
    parser.add_argument("--tangent_label", default="TangentQuant")
    parser.add_argument(
        "--state_match_threshold",
        type=float,
        default=0.05,
        help="Maximum symmetric relative gap for Experiment A state-NMSE matching.",
    )
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=2026)
    parser.add_argument("--frame_count", type=int, default=6)
    parser.add_argument("--delta", type=float, default=1e-8)
    parser.add_argument(
        "--exclude_scheduler_zero",
        action="store_true",
        help="Exclude scheduler_timestep=0, where reference energy makes NMSE unstable.",
    )
    return parser.parse_args()


def parse_label_paths(entries):
    result = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected LABEL=DIR, got {entry!r}")
        label, path = entry.split("=", 1)
        label, path = label.strip(), os.path.abspath(path.strip())
        if not label or not path:
            raise ValueError(f"Invalid LABEL=DIR entry: {entry!r}")
        if label in result:
            raise ValueError(f"Duplicate label: {label}")
        result[label] = path
    return result


def tensor_dir(path):
    candidate = os.path.join(path, "tensors")
    return candidate if os.path.isdir(candidate) else path


def discover_artifacts(path):
    artifacts = {}
    index_path = os.path.join(path, "artifacts_index.csv")
    if os.path.isfile(index_path):
        with open(index_path, newline="") as f:
            artifact_paths = [row["artifact_path"] for row in csv.DictReader(f)]
    else:
        artifact_paths = sorted(glob.glob(os.path.join(tensor_dir(path), "sample_*.pt")))
    for artifact_path in artifact_paths:
        item = torch.load(artifact_path, map_location="cpu")
        artifacts[int(item["prompt_id"])] = (artifact_path, item)
    return artifacts


def nmse(estimate, reference, delta):
    estimate = estimate.detach().float()
    reference = reference.detach().float()
    return float((((estimate - reference) ** 2).sum() / (reference.square().sum() + delta)).item())


def tangent(value):
    # epsilon has [C, T, H, W]; temporal tangent is the adjacent-frame difference.
    return value.detach().float().diff(dim=1)


def tangent_cosine_error(estimate, reference):
    estimate = tangent(estimate).reshape(-1)
    reference = tangent(reference).reshape(-1)
    cosine = F.cosine_similarity(estimate[None], reference[None], dim=1, eps=1e-12)
    return float((1.0 - cosine).item())


def tangent_geometry(estimate, reference, delta):
    estimate_tangent = tangent(estimate)
    reference_tangent = tangent(reference)
    estimate_norm = float(torch.linalg.vector_norm(estimate_tangent).item())
    reference_norm = float(torch.linalg.vector_norm(reference_tangent).item())
    cosine_error = tangent_cosine_error(estimate, reference)
    return {
        "tangent_pred_norm": estimate_norm,
        "tangent_ref_norm": reference_norm,
        "tangent_magnitude_ratio": estimate_norm / (reference_norm + delta),
        "tangent_cosine_similarity": 1.0 - cosine_error,
        "tangent_cosine_error": cosine_error,
    }


def common_steps(fp_item, method_item):
    fp_map = {int(step): idx for idx, step in enumerate(fp_item["step_indices"])}
    method_map = {int(step): idx for idx, step in enumerate(method_item["step_indices"])}
    for step in sorted(set(fp_map).intersection(method_map)):
        yield step, fp_map[step], method_map[step]


def validate_replay_item(label, item):
    kind = item.get("trajectory_kind")
    if kind != "fp_input_replay":
        raise RuntimeError(
            f"{label} prompt_id={item.get('prompt_id')} has trajectory_kind={kind!r}; "
            "Experiment metrics require --replay_fp_dir outputs."
        )


def compute_diagnostic_rows(fp_artifacts, method_artifacts, delta):
    rows = []
    for label, artifacts in method_artifacts.items():
        common_ids = sorted(set(fp_artifacts).intersection(artifacts))
        if not common_ids:
            raise RuntimeError(f"No prompt overlap between FP and {label}")
        for prompt_id in common_ids:
            fp_path, fp_item = fp_artifacts[prompt_id]
            method_path, method_item = artifacts[prompt_id]
            validate_replay_item(label, method_item)
            if fp_item.get("prompt_text") != method_item.get("prompt_text"):
                raise RuntimeError(f"Prompt text mismatch for {label}, prompt_id={prompt_id}")
            for step, fp_idx, method_idx in common_steps(fp_item, method_item):
                fp_eps = fp_item["epsilon"][fp_idx]
                method_eps = method_item["epsilon"][method_idx]
                geometry = tangent_geometry(method_eps, fp_eps, delta)
                scheduler_values = method_item.get("model_timesteps", method_item.get("scheduler_timesteps", []))
                scheduler_timestep = int(scheduler_values[method_idx]) if scheduler_values else math.nan
                rows.append(
                    {
                        "prompt_id": prompt_id,
                        "prompt_text": fp_item.get("prompt_text", ""),
                        "motion_group": fp_item.get("motion_group", "unknown"),
                        "method": label,
                        "denoising_step": step,
                        "scheduler_timestep": scheduler_timestep,
                        "state_nmse": nmse(method_eps, fp_eps, delta),
                        "tangent_nmse": nmse(tangent(method_eps), tangent(fp_eps), delta),
                        **geometry,
                        "fp_artifact": fp_path,
                        "method_artifact": method_path,
                    }
                )
    if not rows:
        raise RuntimeError("No common prompt/timestep rows were produced")
    return pd.DataFrame(rows)


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan, math.nan, math.nan
    mean = float(values.mean())
    if len(values) == 1:
        return mean, mean, mean
    sem = values.std(ddof=1) / math.sqrt(len(values))
    return mean, mean - 1.96 * sem, mean + 1.96 * sem


def experiment_c(metrics, outdir):
    summary_rows = []
    for (method, step, timestep), group in metrics.groupby(
        ["method", "denoising_step", "scheduler_timestep"], sort=True
    ):
        row = {"method": method, "denoising_step": step, "scheduler_timestep": timestep, "n": len(group)}
        for metric in [
            "state_nmse",
            "tangent_nmse",
            "tangent_magnitude_ratio",
            "tangent_cosine_similarity",
            "tangent_cosine_error",
            "tangent_pred_norm",
            "tangent_ref_norm",
        ]:
            mean, low, high = mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        # This matches E||D Y_hat|| / E||D Y|| exactly for the group.
        row["tangent_magnitude_ratio_of_mean_norms"] = (
            group["tangent_pred_norm"].mean() / (group["tangent_ref_norm"].mean() + 1e-12)
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(outdir, "experiment_c_timestep_summary.csv"), index=False)

    for metric, ylabel, filename in [
        ("state_nmse", "State NMSE to FP16", "experiment_c_state_curve.png"),
        ("tangent_nmse", "Temporal-tangent NMSE to FP16", "experiment_c_tangent_curve.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for method, group in summary.groupby("method", sort=False):
            group = group.sort_values("denoising_step")
            x = group["denoising_step"].to_numpy()
            y = group[f"{metric}_mean"].to_numpy()
            low = group[f"{metric}_ci_low"].to_numpy()
            high = group[f"{metric}_ci_high"].to_numpy()
            color = COLORS.get(method)
            ax.plot(x, y, marker="o", linewidth=2, label=method, color=color)
            ax.fill_between(x, low, high, alpha=0.16, color=color)
        ax.set_xlabel("Denoising iteration (0 = first/high-noise step)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, filename), dpi=220)
        plt.close(fig)
    return summary


def prompt_level_errors(metrics):
    return (
        metrics.groupby(["prompt_id", "prompt_text", "method"], as_index=False)[
            [
                "state_nmse",
                "tangent_nmse",
                "tangent_magnitude_ratio",
                "tangent_cosine_similarity",
                "tangent_cosine_error",
                "tangent_pred_norm",
                "tangent_ref_norm",
            ]
        ]
        .mean()
        .sort_values(["prompt_id", "method"])
    )


def find_video(directory, prompt_id):
    if not directory or not os.path.isdir(directory):
        return None
    stems = [f"sample_{prompt_id:05d}", f"sample_{prompt_id}"]
    extensions = [".mp4", ".avi", ".mov", ".gif"]
    for stem in stems:
        for extension in extensions:
            direct = os.path.join(directory, stem + extension)
            if os.path.isfile(direct):
                return direct
    for stem in stems:
        matches = glob.glob(os.path.join(directory, "**", stem + ".*"), recursive=True)
        if matches:
            return sorted(matches)[0]
    return None


def read_video_frames(path):
    capture = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def make_frame_strip(prompt_id, video_dirs, labels, outpath, frame_count):
    videos = []
    for label in labels:
        path = find_video(video_dirs.get(label), prompt_id)
        if path is None:
            return False, f"Missing {label} video for prompt_id={prompt_id}"
        frames = read_video_frames(path)
        if not frames:
            return False, f"Could not decode {path}"
        indices = np.linspace(0, len(frames) - 1, frame_count).round().astype(int)
        videos.append((label, [frames[index] for index in indices]))

    fig, axes = plt.subplots(len(videos), frame_count, figsize=(2.1 * frame_count, 2.05 * len(videos)))
    axes = np.atleast_2d(axes)
    for row, (label, frames) in enumerate(videos):
        for col, frame in enumerate(frames):
            axes[row, col].imshow(frame)
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_title(label, loc="left", fontsize=11, fontweight="bold")
    fig.suptitle(f"Experiment A: state-matched example, prompt_id={prompt_id}", y=0.995)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return True, ""


def experiment_a(prompt_metrics, args, video_dirs):
    baseline = prompt_metrics[prompt_metrics.method == args.baseline_label].set_index(["prompt_id", "prompt_text"])
    tangent_quant = prompt_metrics[prompt_metrics.method == args.tangent_label].set_index(
        ["prompt_id", "prompt_text"]
    )
    joined = baseline[["state_nmse", "tangent_nmse"]].join(
        tangent_quant[["state_nmse", "tangent_nmse"]],
        how="inner",
        lsuffix="_baseline",
        rsuffix="_tangentquant",
    ).reset_index()
    denominator = 0.5 * (joined.state_nmse_baseline.abs() + joined.state_nmse_tangentquant.abs()) + args.delta
    joined["state_symmetric_relative_gap"] = (
        joined.state_nmse_baseline - joined.state_nmse_tangentquant
    ).abs() / denominator
    joined["state_matched"] = joined.state_symmetric_relative_gap <= args.state_match_threshold
    joined["tangent_improvement_percent"] = 100.0 * (
        joined.tangent_nmse_baseline - joined.tangent_nmse_tangentquant
    ) / (joined.tangent_nmse_baseline.abs() + args.delta)
    joined = joined.sort_values("state_symmetric_relative_gap")
    joined.to_csv(os.path.join(args.outdir, "experiment_a_all_candidates.csv"), index=False)
    matched = joined[joined.state_matched].copy()
    matched.to_csv(os.path.join(args.outdir, "experiment_a_state_matched.csv"), index=False)

    status = {
        "threshold": args.state_match_threshold,
        "num_candidates": int(len(joined)),
        "num_matches": int(len(matched)),
        "claim_supported": False,
        "note": "",
    }
    if matched.empty:
        status["note"] = "No prompt-level state-NMSE matched pair was found; Experiment A is inconclusive."
    else:
        status["claim_supported"] = bool((matched.tangent_improvement_percent > 0).mean() > 0.5)
        status["median_tangent_improvement_percent"] = float(matched.tangent_improvement_percent.median())
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2))
        values = {
            "State NMSE": [matched.state_nmse_baseline.mean(), matched.state_nmse_tangentquant.mean()],
            "Tangent NMSE": [matched.tangent_nmse_baseline.mean(), matched.tangent_nmse_tangentquant.mean()],
        }
        for ax, (title, pair) in zip(axes, values.items()):
            ax.bar(
                [args.baseline_label, args.tangent_label],
                pair,
                color=[COLORS.get(args.baseline_label, "#D55E00"), COLORS.get(args.tangent_label, "#0072B2")],
            )
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"Experiment A: {len(matched)} state-matched prompt(s)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "experiment_a_state_matched_bars.png"), dpi=220)
        plt.close(fig)

        if video_dirs:
            best_prompt_id = int(matched.iloc[0].prompt_id)
            ok, note = make_frame_strip(
                best_prompt_id,
                video_dirs,
                ["FP", args.baseline_label, args.tangent_label],
                os.path.join(args.outdir, "experiment_a_frame_strip.png"),
                args.frame_count,
            )
            if not ok:
                status["frame_strip_note"] = note
    with open(os.path.join(args.outdir, "experiment_a_status.json"), "w") as f:
        json.dump(status, f, indent=2)
    return joined, matched, status


def temporal_flickering_score(video_path):
    """Match VBench's per-video adjacent-frame MAE definition; higher is better."""
    frames = read_video_frames(video_path)
    if len(frames) < 2:
        return math.nan
    differences = []
    for previous, current in zip(frames[:-1], frames[1:]):
        differences.append(np.abs(current.astype(np.float32) - previous.astype(np.float32)).mean())
    return float((255.0 - np.mean(differences)) / 255.0)


def safe_correlations(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return math.nan, math.nan, int(len(x))
    return float(spearmanr(x, y).statistic), float(pearsonr(x, y).statistic), int(len(x))


def clustered_bootstrap(data, metric, samples, seed):
    prompt_ids = np.asarray(sorted(data.prompt_id.unique()))
    if len(prompt_ids) < 3 or samples <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        chosen = rng.choice(prompt_ids, size=len(prompt_ids), replace=True)
        chunks = []
        for bootstrap_id, prompt_id in enumerate(chosen):
            chunk = data[data.prompt_id == prompt_id].copy()
            chunk["bootstrap_prompt_id"] = bootstrap_id
            chunks.append(chunk)
        sample = pd.concat(chunks, ignore_index=True)
        rho, _, _ = safe_correlations(sample[metric], sample.temporal_degradation)
        if np.isfinite(rho):
            values.append(rho)
    if not values:
        return math.nan, math.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def plot_scatter(data, metric, ylabel, outpath):
    fig, ax = plt.subplots(figsize=(6.3, 4.8))
    for method, group in data.groupby("method", sort=False):
        color = COLORS.get(method)
        x = group[metric].to_numpy(dtype=float)
        y = group.temporal_degradation.to_numpy(dtype=float)
        ax.scatter(x, y, label=method, alpha=0.8, color=color)
        if len(group) >= 2 and np.unique(x).size >= 2:
            coefficients = np.polyfit(x, y, 1)
            line_x = np.linspace(x.min(), x.max(), 100)
            ax.plot(line_x, np.polyval(coefficients, line_x), color=color, linewidth=1.8)
    ax.set_xlabel(ylabel)
    ax.set_ylabel("Temporal Flickering degradation vs FP16 (higher = worse)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def experiment_b(prompt_metrics, args, video_dirs):
    required = {"FP", args.baseline_label, args.tangent_label}
    if not required.issubset(video_dirs):
        note = f"Experiment B skipped: --video_dirs must include {sorted(required)}"
        Path(os.path.join(args.outdir, "experiment_b_skipped.txt")).write_text(note + "\n")
        return pd.DataFrame(), pd.DataFrame(), note

    video_rows = []
    fp_scores = {}
    for prompt_id in sorted(prompt_metrics.prompt_id.unique()):
        fp_video = find_video(video_dirs["FP"], int(prompt_id))
        if fp_video:
            fp_scores[int(prompt_id)] = (temporal_flickering_score(fp_video), fp_video)
    for row in prompt_metrics.itertuples(index=False):
        prompt_id = int(row.prompt_id)
        method_video = find_video(video_dirs.get(row.method), prompt_id)
        if prompt_id not in fp_scores or method_video is None:
            continue
        fp_score, fp_video = fp_scores[prompt_id]
        method_score = temporal_flickering_score(method_video)
        video_rows.append(
            {
                **row._asdict(),
                "fp_temporal_flickering": fp_score,
                "method_temporal_flickering": method_score,
                "temporal_degradation": fp_score - method_score,
                "fp_video": fp_video,
                "method_video": method_video,
            }
        )
    data = pd.DataFrame(video_rows)
    if data.empty:
        note = "Experiment B skipped: no matching decodable FP/method videos were found."
        Path(os.path.join(args.outdir, "experiment_b_skipped.txt")).write_text(note + "\n")
        return data, pd.DataFrame(), note
    data.to_csv(os.path.join(args.outdir, "experiment_b_prompt_metrics.csv"), index=False)

    correlation_rows = []
    for method, group in list(data.groupby("method", sort=False)) + [("Pooled", data)]:
        for metric in ["state_nmse", "tangent_nmse", "tangent_cosine_error"]:
            spearman, pearson, n = safe_correlations(group[metric], group.temporal_degradation)
            low, high = clustered_bootstrap(group, metric, args.bootstrap_samples, args.bootstrap_seed)
            correlation_rows.append(
                {
                    "method": method,
                    "error_metric": metric,
                    "target": "temporal_flickering_degradation_vs_fp16",
                    "n": n,
                    "spearman_rho": spearman,
                    "pearson_r": pearson,
                    "spearman_cluster_bootstrap_ci_low": low,
                    "spearman_cluster_bootstrap_ci_high": high,
                }
            )
    correlations = pd.DataFrame(correlation_rows)
    correlations.to_csv(os.path.join(args.outdir, "experiment_b_correlations.csv"), index=False)
    plot_scatter(
        data,
        "state_nmse",
        "State NMSE to FP16",
        os.path.join(args.outdir, "experiment_b_state_scatter.png"),
    )
    plot_scatter(
        data,
        "tangent_nmse",
        "Temporal-tangent NMSE to FP16",
        os.path.join(args.outdir, "experiment_b_tangent_scatter.png"),
    )
    return data, correlations, ""


def write_readme(args, metrics, matched, status, experiment_b_note):
    lines = [
        "# TangentQuant state-dynamics validation",
        "",
        "All model-error metrics use the exact same FP16 model input at each selected denoising step.",
        "State NMSE compares guided epsilon outputs; tangent NMSE compares adjacent-frame differences of those outputs.",
        "Tangent magnitude ratio is E||D Y_hat||_F / E||D Y||_F; tangent cosine similarity checks direction alignment.",
        "",
        "## Experiment A — state-matched diagnosis",
        "",
        f"State match threshold (symmetric relative gap): {args.state_match_threshold:.4g}.",
        f"Matched prompts: {len(matched)}. Claim-supported flag: {status['claim_supported']}.",
        "An empty match table means the test is inconclusive; the script never selects an unmatched example.",
        "",
        "## Experiment B — error/temporal-quality correlation",
        "",
        experiment_b_note or "Correlates per-prompt model errors with Temporal Flickering degradation relative to FP16.",
        "Spearman is the primary statistic; Pearson and prompt-clustered bootstrap intervals are also reported.",
        "VBench defines Temporal Flickering for static prompts. On dynamic prompts, treat this FP-relative score as a diagnostic proxy rather than an official VBench benchmark result.",
        "",
        "## Experiment C — denoising-timestep curves",
        "",
        f"Rows analyzed: {len(metrics)}. Curves show prompt means and 95% normal-approximation confidence bands.",
        "",
        "These diagnostics validate or falsify the proposed mechanism. They do not force a positive conclusion.",
    ]
    Path(os.path.join(args.outdir, "README.md")).write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    method_dirs = parse_label_paths(args.method_dirs)
    video_dirs = parse_label_paths(args.video_dirs)
    if args.baseline_label not in method_dirs or args.tangent_label not in method_dirs:
        raise ValueError(
            f"--method_dirs must include labels {args.baseline_label!r} and {args.tangent_label!r}"
        )
    fp_artifacts = discover_artifacts(args.fp_dir)
    if not fp_artifacts:
        raise RuntimeError(f"No FP artifacts found under {args.fp_dir}")
    method_artifacts = {label: discover_artifacts(path) for label, path in method_dirs.items()}
    for label, artifacts in method_artifacts.items():
        if not artifacts:
            raise RuntimeError(f"No method artifacts found for {label} under {method_dirs[label]}")

    metrics = compute_diagnostic_rows(fp_artifacts, method_artifacts, args.delta)
    if args.exclude_scheduler_zero:
        metrics = metrics[metrics.scheduler_timestep != 0].copy()
        if metrics.empty:
            raise RuntimeError("No metric rows remain after excluding scheduler_timestep=0")
    metrics.to_csv(os.path.join(args.outdir, "diagnostic_metrics.csv"), index=False)
    geometry_rows = []
    for method, group in metrics.groupby("method", sort=False):
        geometry_rows.append(
            {
                "method": method,
                "n": len(group),
                "state_nmse": group.state_nmse.mean(),
                "tangent_nmse": group.tangent_nmse.mean(),
                "tangent_magnitude_ratio": group.tangent_pred_norm.mean()
                / (group.tangent_ref_norm.mean() + args.delta),
                "tangent_cosine_similarity": group.tangent_cosine_similarity.mean(),
                "tangent_pred_norm_mean": group.tangent_pred_norm.mean(),
                "tangent_ref_norm_mean": group.tangent_ref_norm.mean(),
            }
        )
    pd.DataFrame(geometry_rows).to_csv(
        os.path.join(args.outdir, "tangent_geometry_summary.csv"), index=False
    )
    experiment_c(metrics, args.outdir)
    prompt_metrics = prompt_level_errors(metrics)
    prompt_metrics.to_csv(os.path.join(args.outdir, "prompt_level_errors.csv"), index=False)
    _candidates, matched, status = experiment_a(prompt_metrics, args, video_dirs)
    _b_data, _b_correlations, experiment_b_note = experiment_b(prompt_metrics, args, video_dirs)
    write_readme(args, metrics, matched, status, experiment_b_note)


if __name__ == "__main__":
    main()
