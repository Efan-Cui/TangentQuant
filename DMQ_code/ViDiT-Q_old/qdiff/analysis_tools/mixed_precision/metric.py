"""Evaluate videos, plot metrics, and build mixed-precision configuration files."""

import argparse
import ast
import re
from pathlib import Path

import yaml


TIMESTEP_RANGES = ("4_0", "9_5", "14_10", "19_15")
BIT_WIDTHS = (4, 6, 8)
METRICS = ("clip_temp", "clip", "vqa_a", "vqa_t", "flow")


def mse(reference, frame):
    squared_error = (reference.astype(float) - frame.astype(float)) ** 2
    return squared_error.sum() / (reference.shape[0] * reference.shape[1])


def calculate_average_mse(directory, reference_directory):
    import cv2

    total_error = 0
    frame_count = 0
    for video_path in sorted(Path(directory).glob("*.mp4")):
        video = cv2.VideoCapture(str(video_path))
        reference_path = Path(reference_directory) / video_path.name
        reference = cv2.VideoCapture(str(reference_path))
        try:
            if not video.isOpened() or not reference.isOpened():
                raise ValueError(f"Could not open video pair {video_path} and {reference_path}")
            while True:
                ok, frame = video.read()
                ref_ok, reference_frame = reference.read()
                if not ok or not ref_ok:
                    break
                if frame.shape != reference_frame.shape:
                    raise ValueError(f"Frame dimensions differ for {video_path.name}")
                total_error += mse(reference_frame, frame)
                frame_count += 1
        finally:
            video.release()
            reference.release()
    if not frame_count:
        raise ValueError(f"No matching video frames in {directory}")
    return float(total_error / frame_count)


def video_mse(args):
    if args.subfolders:
        result = {
            path.name: calculate_average_mse(path, args.reference)
            for path in sorted(args.directory.iterdir()) if path.is_dir()
        }
    else:
        result = calculate_average_mse(args.directory, args.reference)
    if args.output:
        args.output.write_text(yaml.safe_dump(result), encoding="utf-8")
    else:
        print(result)


def plot_groups(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    pattern = re.compile(r"Matched (" + "|".join(METRICS) + rf"): ({number})")
    groups = {}
    for path in sorted(args.directory.glob("*/metrics.log")):
        groups[path.parent.name] = {
            name: float(value)
            for name, value in pattern.findall(path.read_text(encoding="utf-8"))
        }
    if not groups:
        raise ValueError(f"No group metrics.log files under {args.directory}")

    fig, axes = plt.subplots(len(METRICS), 1, figsize=(10, 20))
    for name, ax in zip(METRICS, axes):
        ax.plot(list(groups), [metrics.get(name, float("nan")) for metrics in groups.values()])
        ax.set(xlabel="Group", ylabel=name, title=f"Metrics curve for {name}")
        ax.grid()
    fig.tight_layout()
    fig.savefig(args.output)
    plt.close(fig)


def write_config(args):
    layers = args.layers.read_text(encoding="utf-8").splitlines()
    config = {
        name: dict.fromkeys(layers, bits)
        for name, bits in zip(("19-15", "14-10", "9-5", "4-0"), args.bits)
    }
    args.output.write_text(yaml.safe_dump(config), encoding="utf-8")


def get_key_for_value(ranges, value):
    for name in ranges:
        start, end = map(int, name.split("-"))
        if end <= value <= start:
            return name
    return None


def lookup_timestep(args):
    ranges = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    match = get_key_for_value(ranges, args.timestep)
    print(match if match is not None else "No matching timestep range")


def build_sensitivity(args):
    results = {name: {} for name in TIMESTEP_RANGES}
    for name, layers in results.items():
        for block in range(28):
            values = []
            for bits in BIT_WIDTHS:
                path = args.directory / f"bit_{bits}/t_20/{name}/block_{block}/metrics.log"
                if not path.is_file():
                    values.append(None)
                    continue
                values.append(next(
                    (float(ast.literal_eval(line.strip())[args.metric])
                     for line in path.read_text(encoding="utf-8").splitlines()
                     if line.lstrip().startswith("{")
                     and re.search(r"""['"]vqa_a['"]\s*:""", line)),
                    None,
                ))
            if any(value is not None for value in values):
                layers[f"model.blocks.{block:02d}.cross_attn"] = values
    args.output.write_text(yaml.safe_dump(results), encoding="utf-8")


def plot_sensitivity(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = yaml.safe_load(args.input.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.ranges or [key for key, values in data.items() if values]:
        layers = data[name]
        fig, ax = plt.subplots(figsize=(25, 6))
        for index, bits in enumerate(BIT_WIDTHS):
            values = [scores[index] if index < len(scores) else None for scores in layers.values()]
            ax.plot(list(layers), values, label=f"bit_{bits}")
        ax.set_title(f"Range: {name}")
        ax.tick_params(axis="x", labelrotation=60)
        ax.legend()
        ax.grid()
        fig.tight_layout()
        fig.savefig(args.output_dir / f"{args.input.stem}_{name}.pdf")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("mse", help="Compute average MSE for matching MP4 frames")
    command.add_argument("directory", type=Path)
    command.add_argument("reference", type=Path)
    command.add_argument("--subfolders", action="store_true")
    command.add_argument("--output", type=Path)
    command.set_defaults(run=video_mse)

    command = commands.add_parser("plot-groups", help="Plot group-wise metrics from metrics.log files")
    command.add_argument("directory", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=plot_groups)

    command = commands.add_parser("write-config", help="Create a YAML config from layer names")
    command.add_argument("layers", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--bits", nargs=4, type=int, default=(8, 4, 2, 1),
                         help="Bit widths for ranges 19-15, 14-10, 9-5, and 4-0")
    command.set_defaults(run=write_config)

    command = commands.add_parser("lookup-timestep", help="Find the config range containing a timestep")
    command.add_argument("config", type=Path)
    command.add_argument("timestep", type=int)
    command.set_defaults(run=lookup_timestep)

    command = commands.add_parser("build-sensitivity", help="Collect cross-attention metrics into YAML")
    command.add_argument("directory", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--metric", choices=METRICS, default="clip")
    command.set_defaults(run=build_sensitivity)

    command = commands.add_parser("plot-sensitivity", help="Plot bit-width sensitivity from YAML")
    command.add_argument("input", type=Path)
    command.add_argument("--ranges", nargs="+", choices=TIMESTEP_RANGES)
    command.add_argument("--output-dir", type=Path, default=Path("sensitivity_plots"))
    command.set_defaults(run=plot_sensitivity)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
