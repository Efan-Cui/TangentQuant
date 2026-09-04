import argparse
import csv
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_csv", required=True, type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--top_k", default=96, type=int)
    parser.add_argument(
        "--score",
        choices=["mean_ratio", "mean_abs", "hybrid"],
        default="hybrid",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    agg = defaultdict(lambda: {"ratio": 0.0, "abs": 0.0, "mse": 0.0, "n": 0})

    with open(args.summary_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer = row["layer_name"]
            agg[layer]["ratio"] += float(row["improve_ratio"])
            agg[layer]["abs"] += float(row["improve_abs"])
            agg[layer]["mse"] += float(row["mse_no_clip"])
            agg[layer]["n"] += 1

    items = []
    for layer, stat in agg.items():
        n = stat["n"]
        mean_ratio = stat["ratio"] / n
        mean_abs = stat["abs"] / n
        mean_mse = stat["mse"] / n
        if args.score == "mean_ratio":
            score = mean_ratio
        elif args.score == "mean_abs":
            score = mean_abs
        else:
            score = mean_ratio * mean_abs
        items.append((score, mean_ratio, mean_abs, mean_mse, layer))

    items.sort(reverse=True)
    selected = items[: args.top_k]

    with open(args.output_path, "w") as f:
        for _, _, _, _, layer in selected:
            f.write(layer + "\n")

    print(f"selected_layers={len(selected)}")
    for score, mean_ratio, mean_abs, mean_mse, layer in selected[:10]:
        print(
            f"{layer},score={score:.6f},mean_ratio={mean_ratio:.4f},mean_abs={mean_abs:.6f},mean_mse={mean_mse:.6f}"
        )


if __name__ == "__main__":
    main()
