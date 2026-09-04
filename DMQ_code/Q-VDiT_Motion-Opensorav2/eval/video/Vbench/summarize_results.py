import argparse
import csv
import json
from pathlib import Path

DIMENSION_ORDER = [
    "imaging_quality",
    "aesthetic_quality",
    "motion_smoothness",
    "dynamic_degree",
    "background_consistency",
    "subject_consistency",
    "scene",
    "overall_consistency",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize VBench evaluation JSON files into a table.")
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Directory containing *_eval_results.json files.",
    )
    parser.add_argument(
        "--method_tag",
        type=str,
        default="",
        help="Optional method tag to include in summary.csv, e.g. Q-VDIT.",
    )
    parser.add_argument(
        "--precision_tag",
        type=str,
        default="",
        help="Optional precision or quantization tag to include in summary.csv, e.g. fp16 or w4a4.",
    )
    return parser.parse_args()


def extract_score(result):
    if isinstance(result, (int, float)):
        return float(result)
    if isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, (int, float)):
            return float(first)
    if isinstance(result, dict):
        for key in ("score", "result", "mean", "avg", "average"):
            value = result.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def load_rows(output_dir: Path):
    rows = []
    for json_path in sorted(output_dir.glob("*_eval_results.json")):
        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        for dimension, result in payload.items():
            score = extract_score(result)
            rows.append(
                {
                    "dimension": dimension,
                    "score": "" if score is None else f"{score:.6f}",
                    "source_json": json_path.name,
                }
            )
    return rows


def build_wide_row(rows, method_tag="", precision_tag=""):
    wide_row = {}
    if method_tag:
        wide_row["Method"] = method_tag
    if precision_tag:
        wide_row["Bit-width"] = precision_tag
    for row in rows:
        wide_row[row["dimension"]] = row["score"]
    return wide_row


def write_wide_csv(wide_row, path: Path):
    prefix_headers = [key for key in ("Method", "Bit-width") if key in wide_row]
    ordered_dimensions = [key for key in DIMENSION_ORDER if key in wide_row]
    remaining_headers = [
        key for key in wide_row.keys()
        if key not in prefix_headers and key not in ordered_dimensions
    ]
    headers = prefix_headers + ordered_dimensions + remaining_headers
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerow([wide_row[key] for key in headers])


def main():
    args = parse_args()
    output_dir = Path(args.output_path)
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    rows = load_rows(output_dir)
    if not rows:
        raise FileNotFoundError(f"No *_eval_results.json files found in: {output_dir}")

    wide_row = build_wide_row(rows, args.method_tag, args.precision_tag)

    csv_path = output_dir / "summary.csv"
    write_wide_csv(wide_row, csv_path)

    print(f"Saved summary CSV to {csv_path}")


if __name__ == "__main__":
    main()
