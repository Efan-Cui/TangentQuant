import argparse
import csv
import math
import statistics
from collections import defaultdict


COSINE_FIELDS = ["cos_mse_relation", "cos_mse_motion", "cos_relation_motion"]
NORM_FIELDS = ["mse_grad_norm", "relation_grad_norm", "motion_grad_norm"]


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize QVDiT loss gradient alignment diagnostics.")
    parser.add_argument("--csv", required=True, help="CSV written by QVDIT_GRAD_DIAG_CSV.")
    parser.add_argument(
        "--group_by",
        default="reconstruction_loss_type,opt_target",
        help="Comma-separated CSV columns used for grouping.",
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


def fraction(values, predicate):
    values = [value for value in values if value is not None]
    return sum(1 for value in values if predicate(value)) / len(values) if values else float("nan")


def summarize(rows, group_fields):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row.get(field, "") for field in group_fields)
        groups[key].append(row)

    for key in sorted(groups):
        group_rows = groups[key]
        label = ", ".join(f"{field}={value}" for field, value in zip(group_fields, key))
        print(f"\nGROUP {label} n={len(group_rows)}")
        for field in COSINE_FIELDS:
            values = [finite(row.get(field)) for row in group_rows]
            print(
                f"  {field:20s} mean={mean(values): .4f} median={median(values): .4f} "
                f"neg={fraction(values, lambda x: x < 0):.2%} strong_neg={fraction(values, lambda x: x < -0.2):.2%}"
            )
        for field in NORM_FIELDS:
            values = [finite(row.get(field)) for row in group_rows]
            print(f"  {field:20s} mean={mean(values):.6g} median={median(values):.6g}")


def main():
    args = parse_args()
    group_fields = [field.strip() for field in args.group_by.split(",") if field.strip()]
    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    summarize(rows, group_fields)


if __name__ == "__main__":
    main()
