import argparse
import csv
import math
import statistics
from collections import defaultdict


DEFAULT_METRICS = ["E_epsilon", "E_rel", "E_delta_epsilon", "E_delta_F", "E_motion", "E_delta_X"]


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize motion-pattern observation metrics.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--baseline_label", default="BASE_W4A6")
    parser.add_argument("--qvidit_label", default="QVDIT_W4A6")
    parser.add_argument(
        "--compare_pairs",
        default=None,
        help="Comma-separated BASE:CANDIDATE pairs. Overrides --baseline_label/--qvidit_label.",
    )
    return parser.parse_args()


def finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else float("nan")


def median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else float("nan")


def pearson(rows, x_key, y_key):
    pairs = []
    for row in rows:
        x = finite(row[x_key])
        y = finite(row[y_key])
        if x is not None and y is not None:
            pairs.append((x, y))
    if len(pairs) < 2:
        return float("nan")
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    x_mean = mean(xs)
    y_mean = mean(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var == 0 or y_var == 0:
        return float("nan")
    cov = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    return cov / math.sqrt(x_var * y_var)


def load_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows, metrics):
    by_bit = defaultdict(list)
    for row in rows:
        if row["bit"] != "FP":
            by_bit[row["bit"]].append(row)

    print("BY_BIT")
    for bit in sorted(by_bit):
        bit_rows = by_bit[bit]
        print(f"{bit} n={len(bit_rows)}")
        for metric in metrics:
            values = [finite(row[metric]) for row in bit_rows]
            print(f"  {metric:16s} mean={mean(values):.6g} median={median(values):.6g}")
        print(f"  corr(E_rel,E_motion)={pearson(bit_rows, 'E_rel', 'E_motion'):.4f}")

    return by_bit


def compare(by_bit, baseline_label, candidate_label, metrics):
    if baseline_label not in by_bit or candidate_label not in by_bit:
        print(f"\nMissing {baseline_label} or {candidate_label}; skip paired comparison.")
        return

    base = by_bit[baseline_label]
    candidate = by_bit[candidate_label]
    base_by_key = {
        (row["prompt_id"], row["denoising_step"], row["layer_id"]): row
        for row in base
    }
    candidate_by_key = {
        (row["prompt_id"], row["denoising_step"], row["layer_id"]): row
        for row in candidate
    }
    keys = sorted(set(base_by_key).intersection(candidate_by_key))
    print(f"\nPAIRED_COMPARISON baseline={baseline_label} candidate={candidate_label} n={len(keys)}")
    for metric in metrics:
        base_values = [finite(base_by_key[key][metric]) for key in keys]
        candidate_values = [finite(candidate_by_key[key][metric]) for key in keys]
        base_mean = mean(base_values)
        candidate_mean = mean(candidate_values)
        delta = candidate_mean - base_mean
        rel = delta / base_mean if math.isfinite(base_mean) and base_mean != 0 else float("nan")
        print(
            f"{metric:16s} baseline_mean={base_mean:.6g} "
            f"candidate_mean={candidate_mean:.6g} delta={delta:.6g} rel_delta={rel:.2%}"
        )

    worse_motion = 0
    better_rel = 0
    both = 0
    for key in keys:
        base_rel = finite(base_by_key[key]["E_rel"])
        candidate_rel = finite(candidate_by_key[key]["E_rel"])
        base_motion = finite(base_by_key[key]["E_motion"])
        candidate_motion = finite(candidate_by_key[key]["E_motion"])
        if None in (base_rel, candidate_rel, base_motion, candidate_motion):
            continue
        rel_improves = candidate_rel < base_rel
        motion_not_fixed = candidate_motion >= 0.8 * base_motion
        better_rel += int(rel_improves)
        worse_motion += int(motion_not_fixed)
        both += int(rel_improves and motion_not_fixed)
    print(
        "counts: "
        f"E_rel_improves={better_rel}/{len(keys)}, "
        f"E_motion_ge_80pct_baseline={worse_motion}/{len(keys)}, "
        f"both={both}/{len(keys)}"
    )


def main():
    args = parse_args()
    metrics = [item.strip() for item in args.metrics.split(",") if item.strip()]
    rows = load_rows(args.csv)
    by_bit = summarize(rows, metrics)
    if args.compare_pairs:
        for item in args.compare_pairs.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" not in item:
                raise ValueError(f"Expected BASE:CANDIDATE in --compare_pairs, got {item}")
            baseline_label, candidate_label = [part.strip() for part in item.split(":", 1)]
            compare(by_bit, baseline_label, candidate_label, metrics)
    else:
        compare(by_bit, args.baseline_label, args.qvidit_label, metrics)


if __name__ == "__main__":
    main()
