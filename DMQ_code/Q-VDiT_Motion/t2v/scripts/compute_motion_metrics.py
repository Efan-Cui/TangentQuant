import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import torch
import torch.nn.functional as F


FIELDNAMES = [
    "prompt_id",
    "prompt_text",
    "motion_group",
    "seed",
    "bit",
    "denoising_step",
    "scheduler_timestep",
    "layer_id",
    "E_epsilon",
    "E_rel",
    "E_rel_KL",
    "E_delta_epsilon",
    "E_delta_F",
    "E_motion",
    "E_motion_KL",
    "E_corr",
    "E_delta_X",
    "fp_artifact",
    "quant_artifact",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Compute motion-pattern observation metrics from saved tensors.")
    parser.add_argument("--fp_dir", required=True, help="FP observation directory or its tensors/ subdirectory.")
    parser.add_argument(
        "--quant_dirs",
        nargs="+",
        required=True,
        help="One or more LABEL=DIR entries, e.g. W4=/path/to/w4_obs W8=/path/to/w8_obs.",
    )
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--include_fp_rows", action="store_true")
    parser.add_argument("--compute_corr", action="store_true", help="Compute token correspondence error; can be slow.")
    parser.add_argument("--delta", type=float, default=1e-8)
    parser.add_argument("--kl_temperature", type=float, default=1.0)
    parser.add_argument("--plot_dir", default=None, help="Optional directory for summary plots.")
    return parser.parse_args()


def tensor_dir(path):
    candidate = os.path.join(path, "tensors")
    return candidate if os.path.isdir(candidate) else path


def discover_artifacts(path):
    files = sorted(glob.glob(os.path.join(tensor_dir(path), "sample_*.pt")))
    artifacts = {}
    for file_path in files:
        item = torch.load(file_path, map_location="cpu")
        artifacts[int(item["prompt_id"])] = (file_path, item)
    return artifacts


def parse_quant_dirs(entries):
    result = []
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected LABEL=DIR for --quant_dirs, got {entry}")
        label, path = entry.split("=", 1)
        label = label.strip()
        path = path.strip()
        if not label or not path:
            raise ValueError(f"Invalid --quant_dirs entry: {entry}")
        result.append((label, path))
    return result


def as_float_tensor(value):
    return value.detach().float()


def rel_l2_error(quant, fp, delta):
    quant = as_float_tensor(quant)
    fp = as_float_tensor(fp)
    numerator = torch.sum((quant - fp) ** 2)
    denominator = torch.sum(fp**2) + delta
    return float((numerator / denominator).item())


def frame_diff(value, frame_dim):
    return as_float_tensor(value).diff(dim=frame_dim)


def cosine_matrix(vectors):
    vectors = F.normalize(as_float_tensor(vectors), p=2, dim=-1, eps=1e-12)
    return vectors @ vectors.transpose(-1, -2)


def kl_between_matrices(fp_matrix, quant_matrix, temperature):
    fp_prob = F.softmax(fp_matrix / temperature, dim=-1)
    quant_log_prob = F.log_softmax(quant_matrix / temperature, dim=-1)
    return float(F.kl_div(quant_log_prob, fp_prob, reduction="batchmean").item())


def relation_matrix(feature):
    # feature: [T, N, C]. Q-VDiT-like relation uses spatial-token pooled frame descriptors.
    pooled = as_float_tensor(feature).mean(dim=1)
    return cosine_matrix(pooled)


def motion_matrix(feature):
    # feature: [T, N, C]. Motion pattern compares adjacent-frame delta vectors.
    delta = as_float_tensor(feature).diff(dim=0)
    return cosine_matrix(delta.reshape(delta.shape[0], -1))


def token_corr_error(fp_feature, quant_feature):
    fp_feature = as_float_tensor(fp_feature)
    quant_feature = as_float_tensor(quant_feature)
    values = []
    for frame_idx in range(fp_feature.shape[0] - 1):
        fp_a = F.normalize(fp_feature[frame_idx], p=2, dim=-1, eps=1e-12)
        fp_b = F.normalize(fp_feature[frame_idx + 1], p=2, dim=-1, eps=1e-12)
        q_a = F.normalize(quant_feature[frame_idx], p=2, dim=-1, eps=1e-12)
        q_b = F.normalize(quant_feature[frame_idx + 1], p=2, dim=-1, eps=1e-12)
        fp_corr = fp_a @ fp_b.transpose(0, 1)
        q_corr = q_a @ q_b.transpose(0, 1)
        values.append(torch.norm(q_corr - fp_corr, p="fro"))
    if not values:
        return math.nan
    return float(torch.stack(values).mean().item())


def metric_row(fp_item, quant_item, label, step_value, fp_step_idx, q_step_idx, layer, fp_path, q_path, args):
    fp_eps = fp_item["epsilon"][fp_step_idx]
    q_eps = quant_item["epsilon"][q_step_idx]
    fp_feature = fp_item["features"][str(layer)][fp_step_idx]
    q_feature = quant_item["features"][str(layer)][q_step_idx]

    fp_rel = relation_matrix(fp_feature)
    q_rel = relation_matrix(q_feature)
    fp_motion = motion_matrix(fp_feature)
    q_motion = motion_matrix(q_feature)

    e_delta_x = math.nan
    if "latent_prev" in fp_item and "latent_prev" in quant_item:
        fp_latent_delta = frame_diff(fp_item["latent_prev"][fp_step_idx], frame_dim=1)
        q_latent_delta = frame_diff(quant_item["latent_prev"][q_step_idx], frame_dim=1)
        e_delta_x = rel_l2_error(q_latent_delta, fp_latent_delta, args.delta)

    scheduler_ts = ""
    if "scheduler_timesteps" in quant_item:
        scheduler_ts = quant_item["scheduler_timesteps"][q_step_idx]

    return {
        "prompt_id": fp_item["prompt_id"],
        "prompt_text": fp_item["prompt_text"],
        "motion_group": fp_item.get("motion_group", "unknown"),
        "seed": fp_item.get("seed", ""),
        "bit": label,
        "denoising_step": step_value,
        "scheduler_timestep": scheduler_ts,
        "layer_id": layer,
        "E_epsilon": rel_l2_error(q_eps, fp_eps, args.delta),
        "E_rel": float(torch.norm(q_rel - fp_rel, p="fro").item()),
        "E_rel_KL": kl_between_matrices(fp_rel, q_rel, args.kl_temperature),
        "E_delta_epsilon": rel_l2_error(frame_diff(q_eps, frame_dim=1), frame_diff(fp_eps, frame_dim=1), args.delta),
        "E_delta_F": rel_l2_error(frame_diff(q_feature, frame_dim=0), frame_diff(fp_feature, frame_dim=0), args.delta),
        "E_motion": float(torch.norm(q_motion - fp_motion, p="fro").item()),
        "E_motion_KL": kl_between_matrices(fp_motion, q_motion, args.kl_temperature),
        "E_corr": token_corr_error(fp_feature, q_feature) if args.compute_corr else math.nan,
        "E_delta_X": e_delta_x,
        "fp_artifact": fp_path,
        "quant_artifact": q_path,
    }


def fp_zero_rows(fp_artifacts):
    rows = []
    for fp_path, fp_item in fp_artifacts.values():
        for step_idx, step_value in enumerate(fp_item["step_indices"]):
            scheduler_ts = ""
            if "scheduler_timesteps" in fp_item:
                scheduler_ts = fp_item["scheduler_timesteps"][step_idx]
            for layer in fp_item["layers"]:
                row = {
                    "prompt_id": fp_item["prompt_id"],
                    "prompt_text": fp_item["prompt_text"],
                    "motion_group": fp_item.get("motion_group", "unknown"),
                    "seed": fp_item.get("seed", ""),
                    "bit": fp_item.get("bit", "FP"),
                    "denoising_step": step_value,
                    "scheduler_timestep": scheduler_ts,
                    "layer_id": layer,
                    "E_epsilon": 0.0,
                    "E_rel": 0.0,
                    "E_rel_KL": 0.0,
                    "E_delta_epsilon": 0.0,
                    "E_delta_F": 0.0,
                    "E_motion": 0.0,
                    "E_motion_KL": 0.0,
                    "E_corr": 0.0,
                    "E_delta_X": 0.0,
                    "fp_artifact": fp_path,
                    "quant_artifact": fp_path,
                }
                rows.append(row)
    return rows


def common_step_pairs(fp_item, quant_item):
    fp_steps = {int(step): idx for idx, step in enumerate(fp_item["step_indices"])}
    q_steps = {int(step): idx for idx, step in enumerate(quant_item["step_indices"])}
    for step in sorted(set(fp_steps).intersection(q_steps)):
        yield step, fp_steps[step], q_steps[step]


def compute_rows(args):
    fp_artifacts = discover_artifacts(args.fp_dir)
    if not fp_artifacts:
        raise RuntimeError(f"No FP artifacts found in {args.fp_dir}")

    rows = fp_zero_rows(fp_artifacts) if args.include_fp_rows else []
    for label, path in parse_quant_dirs(args.quant_dirs):
        quant_artifacts = discover_artifacts(path)
        common_ids = sorted(set(fp_artifacts).intersection(quant_artifacts))
        if not common_ids:
            raise RuntimeError(f"No prompt_id overlap between FP artifacts and {label} artifacts")
        for prompt_id in common_ids:
            fp_path, fp_item = fp_artifacts[prompt_id]
            q_path, q_item = quant_artifacts[prompt_id]
            common_layers = sorted(set(map(str, fp_item["layers"])).intersection(map(str, q_item["layers"])), key=int)
            if not common_layers:
                raise RuntimeError(f"No layer overlap for prompt_id={prompt_id}, label={label}")
            for step_value, fp_step_idx, q_step_idx in common_step_pairs(fp_item, q_item):
                for layer in common_layers:
                    rows.append(
                        metric_row(
                            fp_item,
                            q_item,
                            label,
                            step_value,
                            fp_step_idx,
                            q_step_idx,
                            layer,
                            fp_path,
                            q_path,
                            args,
                        )
                    )
    return rows


def write_csv(rows, out_csv):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def grouped_mean(rows, key_fields, metric):
    grouped = defaultdict(list)
    for row in rows:
        value = finite_float(row.get(metric))
        if value is None:
            continue
        key = tuple(row[field] for field in key_fields)
        grouped[key].append(value)
    return {key: sum(values) / len(values) for key, values in grouped.items() if values}


def maybe_make_plots(rows, plot_dir):
    if plot_dir is None:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skip plots.")
        return

    os.makedirs(plot_dir, exist_ok=True)
    metrics = ["E_epsilon", "E_rel", "E_delta_epsilon", "E_delta_F", "E_motion"]

    bit_means = grouped_mean(rows, ["bit"], "E_motion")
    bits = sorted({key[0] for key in bit_means.keys()})
    if bits:
        fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3), squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            means = grouped_mean(rows, ["bit"], metric)
            values = [means.get((bit,), math.nan) for bit in bits]
            ax.bar(bits, values)
            ax.set_title(metric)
            ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "metrics_by_bit.png"), dpi=200)
        plt.close(fig)

    group_metrics = ["E_rel", "E_delta_epsilon", "E_delta_F", "E_motion"]
    group_keys = sorted({row["motion_group"] for row in rows})
    if group_keys:
        fig, axes = plt.subplots(1, len(group_metrics), figsize=(4 * len(group_metrics), 3), squeeze=False)
        for ax, metric in zip(axes[0], group_metrics):
            means = grouped_mean(rows, ["motion_group"], metric)
            values = [means.get((group,), math.nan) for group in group_keys]
            ax.bar(group_keys, values)
            ax.set_title(metric)
            ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "metrics_by_motion_group.png"), dpi=200)
        plt.close(fig)

    scatter_rows = [
        row
        for row in rows
        if finite_float(row.get("E_rel")) is not None and finite_float(row.get("E_motion")) is not None
    ]
    if scatter_rows:
        fig, ax = plt.subplots(figsize=(5, 4))
        for bit in sorted({row["bit"] for row in scatter_rows}):
            xs = [float(row["E_rel"]) for row in scatter_rows if row["bit"] == bit]
            ys = [float(row["E_motion"]) for row in scatter_rows if row["bit"] == bit]
            ax.scatter(xs, ys, s=12, alpha=0.7, label=bit)
        ax.set_xlabel("E_rel")
        ax.set_ylabel("E_motion")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "scatter_E_rel_vs_E_motion.png"), dpi=200)
        plt.close(fig)

    for bit in sorted({row["bit"] for row in rows}):
        bit_rows = [row for row in rows if row["bit"] == bit]
        layers = sorted({int(row["layer_id"]) for row in bit_rows})
        steps = sorted({int(row["denoising_step"]) for row in bit_rows})
        if not layers or not steps:
            continue
        means = grouped_mean(bit_rows, ["layer_id", "denoising_step"], "E_motion")
        matrix = []
        for layer in layers:
            matrix.append([means.get((str(layer), step), math.nan) for step in steps])
        fig, ax = plt.subplots(figsize=(max(5, len(steps) * 0.5), max(3, len(layers) * 0.4)))
        image = ax.imshow(matrix, aspect="auto")
        ax.set_title(f"E_motion heatmap: {bit}")
        ax.set_xlabel("denoising step")
        ax.set_ylabel("DiT block")
        ax.set_xticks(range(len(steps)), steps)
        ax.set_yticks(range(len(layers)), layers)
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"heatmap_E_motion_{bit}.png"), dpi=200)
        plt.close(fig)


def main():
    args = parse_args()
    rows = compute_rows(args)
    write_csv(rows, args.out_csv)
    maybe_make_plots(rows, args.plot_dir)
    print(f"Wrote {len(rows)} metric rows to {args.out_csv}")


if __name__ == "__main__":
    main()
