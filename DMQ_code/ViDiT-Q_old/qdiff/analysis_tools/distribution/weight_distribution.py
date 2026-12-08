"""Plot Open-Sora weight distributions and optional layer-wise entropy."""

import argparse
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch


T2V = Path(__file__).resolve().parents[3] / "t2v"
DEFAULT_CONFIG = T2V / "configs/opensora/inference/16x512x512.py"


def compute_weight_info(weights):
    """Compute the notebook's 3,000-bin entropy, outlier fraction, and variance."""
    values = weights.ravel()
    counts, _ = np.histogram(values, bins=3000)
    probabilities = counts / counts.sum() + 1e-10
    entropy = -np.sum(probabilities * np.log(probabilities))
    low, high = np.percentile(values, [5, 95])
    threshold = 1.5 * (high - low)
    outlier_fraction = ((values < high - threshold) | (values > low + threshold)).mean()
    return entropy, outlier_fraction, np.var(values)


def plot_layer(plt, weights, name, output_dir, channel):
    values = weights.ravel()
    fig, ax = plt.subplots()
    ax.hist(values, bins=3000, log=True)
    ax.set(xlabel="Weight", ylabel="Count", title=name)
    fig.savefig(output_dir / f"{name}_histogram.pdf")
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.boxplot(values)
    ax.set(ylabel="Weight", title=name)
    fig.savefig(output_dir / f"{name}_boxplot.pdf")
    plt.close(fig)

    if weights.ndim == 4:
        weights = weights.mean(axis=(2, 3))
    if weights.ndim != 2:
        return
    rows = sorted(random.sample(range(weights.shape[0]), min(50, weights.shape[0])))
    fig, ax = plt.subplots()
    ax.bar(rows, weights[rows].mean(axis=1))
    ax.set(xlabel="Output channel", ylabel="Mean weight", title=name)
    fig.savefig(output_dir / f"{name}_channels.pdf")
    plt.close(fig)

    if channel is not None:
        if not 0 <= channel < weights.shape[0]:
            raise ValueError(f"Output channel {channel} is out of range for {name}")
        fig, ax = plt.subplots()
        ax.plot(weights[channel])
        ax.set(xlabel="Input channel", ylabel="Weight", title=f"{name}, channel {channel}")
        fig.savefig(output_dir / f"{name}_channel{channel}.pdf")
        plt.close(fig)

    cols, rows = np.meshgrid(np.arange(weights.shape[1]), np.arange(weights.shape[0]))
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surface = ax.plot_surface(cols, rows, weights, cmap="coolwarm")
    ax.set(xlabel="Input channel", ylabel="Output channel", zlabel="Weight", title=name)
    fig.colorbar(surface, ax=ax)
    fig.savefig(output_dir / f"{name}_surface.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Open-Sora model checkpoint")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layer", action="append", help="Parameter name. Repeat for multiple parameters.")
    parser.add_argument("--channel", type=int, help="Plot weights for one output channel")
    parser.add_argument("--all-layer-entropy", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("weight_plots"))
    args = parser.parse_args()

    sys.path.insert(0, str(T2V))
    from mmengine.config import Config
    from opensora.utils.build_model import build_models_only
    from opensora.utils.misc import to_torch_dtype

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = Config.fromfile(str(args.config))
    cfg.model["from_pretrained"] = args.checkpoint
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_models_only(cfg, args.device, to_torch_dtype(cfg.dtype), False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.layer or ["blocks.6.cross_attn.kv_linear.weight"]:
        weights = model.get_parameter(name).detach().float().cpu().numpy()
        entropy, outlier_fraction, variance = compute_weight_info(weights)
        print(f"{name}: {entropy=:.6g}, {outlier_fraction=:.6g}, {variance=:.6g}")
        plot_layer(plt, weights, name, args.output_dir, args.channel)

    if args.all_layer_entropy:
        names, entropies = [], []
        for name, parameter in model.named_parameters():
            weights = parameter.detach().float().cpu().numpy()
            names.append(name)
            entropies.append(compute_weight_info(weights)[0])
        fig, ax = plt.subplots(figsize=(80, 6))
        ax.plot(names, entropies, marker="o")
        ax.set(xlabel="Parameter", ylabel="Entropy")
        ax.tick_params(axis="x", labelrotation=90, labelsize=2)
        ax.grid(True)
        fig.savefig(args.output_dir / "weight_entropy.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
