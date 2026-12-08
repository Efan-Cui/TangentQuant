"""Plot Open-Sora activation distributions from saved calibration data."""

import argparse
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch


T2V = Path(__file__).resolve().parents[3] / "t2v"
DEFAULT_CONFIG = T2V / "configs/opensora/inference/16x512x512.py"
CALIBRATION_KEYS = ("xs", "ts", "cond_emb", "mask")


def capture_inputs(model, layer, calibration_batch, device):
    inputs = ()

    def capture(_module, args):
        nonlocal inputs
        inputs = tuple(
            tensor.detach().float().cpu() for tensor in args if torch.is_tensor(tensor)
        )

    with model.get_submodule(layer).register_forward_pre_hook(capture), torch.no_grad():
        xs, ts, cond_emb, mask = (
            calibration_batch[key].to(device) for key in CALIBRATION_KEYS
        )
        model(xs, ts, cond_emb, mask=mask)
    if not inputs:
        raise RuntimeError(f"No activations captured for {layer}")
    return inputs


def plot_distribution(plt, tensor, name, output_dir):
    fig, ax = plt.subplots()
    ax.hist(tensor.numpy().ravel(), bins=3000, log=True)
    ax.set(xlabel="Activation", ylabel="Count", title=name)
    fig.savefig(output_dir / f"{name}_histogram.pdf")
    plt.close(fig)

    channels = sorted(random.sample(range(tensor.shape[-1]), min(10, tensor.shape[-1])))
    sample = tensor[..., channels].reshape(-1, len(channels)).numpy()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.boxplot(sample)
    ax.set_xticks(range(1, len(channels) + 1), [str(index) for index in channels])
    ax.set(xlabel="Channel", ylabel="Activation", title=name)
    fig.savefig(output_dir / f"{name}_boxplot.pdf")
    plt.close(fig)

    maxima = tensor.abs().reshape(-1, tensor.shape[-1]).amax(dim=0)
    plot_channel_maxima(plt, maxima, name, output_dir)


def plot_channel_maxima(plt, maxima, name, output_dir):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(np.arange(len(maxima)), maxima.numpy())
    ax.set(xlabel="Channel", ylabel="Maximum absolute activation", title=name)
    fig.savefig(output_dir / f"{name}_channels.pdf")
    plt.close(fig)


def plot_timesteps(plt, model, layer, calibration, device, stride, batch_size, output_dir):
    timesteps = list(range(0, calibration["xs"].shape[0], stride))
    channel_maxima = []
    for timestep in timesteps:
        batch = {key: tensor[timestep, :batch_size] for key, tensor in calibration.items()}
        activation = capture_inputs(model, layer, batch, device)[0].abs()
        maxima = activation.reshape(-1, activation.shape[-1]).amax(dim=0)
        channel_maxima.append(maxima)
        plot_channel_maxima(plt, maxima, f"{layer}_step{timestep}", output_dir)

    values = torch.stack(channel_maxima).numpy()
    channels, steps = np.meshgrid(np.arange(values.shape[1]), timesteps)
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surface = ax.plot_surface(channels, steps, values, cmap="coolwarm")
    ax.set(xlabel="Channel", ylabel="Calibration step", zlabel="Peak activation", title=layer)
    fig.colorbar(surface, ax=ax)
    fig.savefig(output_dir / f"{layer}_timesteps.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Open-Sora model checkpoint")
    parser.add_argument("--calibration", type=Path, required=True, help="Saved calibration tensors")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layer", action="append", help="Layer name. Repeat to inspect multiple layers.")
    parser.add_argument("--timestep", type=int, help="Sample from a single calibration step")
    parser.add_argument("--timestep-stride", type=int, help="Also plot a sweep over every Nth step")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("activation_plots"))
    args = parser.parse_args()
    if args.samples < 1 or (args.timestep_stride is not None and args.timestep_stride < 1):
        parser.error("--samples and --timestep-stride must be positive")

    sys.path.insert(0, str(T2V))
    from mmengine.config import Config
    from opensora.utils.build_model import build_models_only
    from opensora.utils.misc import to_torch_dtype

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = torch.load(args.calibration, map_location="cpu", weights_only=True)
    calibration = {key: saved[key] for key in CALIBRATION_KEYS}
    num_steps, batch_size = calibration["xs"].shape[:2]
    if not num_steps or not batch_size:
        parser.error("calibration data must contain at least one step and sample")
    if args.timestep is not None and not 0 <= args.timestep < num_steps:
        parser.error(f"--timestep must be in [0, {num_steps - 1}]")

    cfg = Config.fromfile(str(args.config))
    cfg.model["from_pretrained"] = args.checkpoint
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_models_only(cfg, args.device, to_torch_dtype(cfg.dtype), False)
    steps = range(num_steps) if args.timestep is None else [args.timestep]
    population = len(steps) * batch_size
    rows = random.sample(range(population), min(args.samples, population))
    indices = [(steps[row // batch_size], row % batch_size) for row in rows]
    batch = {
        key: torch.stack([tensor[step, index] for step, index in indices])
        for key, tensor in calibration.items()
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for layer in args.layer or ["blocks.6.cross_attn.kv_linear"]:
        for index, activation in enumerate(capture_inputs(model, layer, batch, args.device)):
            plot_distribution(plt, activation, f"{layer}_input{index}", args.output_dir)
        if args.timestep_stride is not None:
            plot_timesteps(
                plt, model, layer, calibration, args.device, args.timestep_stride,
                min(args.samples, batch_size), args.output_dir,
            )


if __name__ == "__main__":
    main()
