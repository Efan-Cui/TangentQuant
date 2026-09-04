import csv
import json
import os


def load_summary(path):
    with open(path, "r") as f:
        return json.load(f)


def get_avg_metric(records, key):
    if isinstance(records, dict):
        merged = []
        for values in records.values():
            merged.extend(values)
        records = merged
    values = [record[key] for record in records if record.get(key) is not None]
    if not values:
        return ""
    return float(sum(values) / len(values))


def main():
    sweep_root = os.environ.get("FAKE_QUANT_SWEEP_ROOT")
    if not sweep_root:
        raise ValueError("FAKE_QUANT_SWEEP_ROOT is required.")

    run_tags = [tag.strip() for tag in os.environ.get("FAKE_QUANT_SWEEP_TAGS", "").split(",") if tag.strip()]
    if not run_tags:
        raise ValueError("FAKE_QUANT_SWEEP_TAGS is required.")

    rows = []
    for run_tag in run_tags:
        summary_path = os.path.join(sweep_root, run_tag, "summary.json")
        if not os.path.exists(summary_path):
            raise FileNotFoundError(f"Missing summary file: {summary_path}")

        summary = load_summary(summary_path)
        records = summary.get("records", [])
        row = {
            "run_tag": run_tag,
            "group_name": summary.get("group_name", ""),
            "mode": summary.get("mode", ""),
            "target_scope": summary.get("target_scope", ""),
            "num_target_modules": len(summary.get("target_modules", [])),
            "keep_ratio": summary.get("keep_ratio", ""),
            "high_bit": summary.get("high_bit", ""),
            "low_bit": summary.get("low_bit", ""),
            "sample_idx": summary.get("sample_idx", ""),
            "prompt": summary.get("prompt", ""),
            "num_records": summary.get("num_records", ""),
            "avg_selected_ratio": summary.get("avg_selected_ratio", ""),
            "avg_mean_token_diff": get_avg_metric(records, "mean_token_diff"),
            "video_path": os.path.join(sweep_root, run_tag, "generated.mp4"),
            "summary_path": summary_path,
        }
        rows.append(row)

    csv_path = os.path.join(sweep_root, "sweep_results.csv")
    json_path = os.path.join(sweep_root, "sweep_results.json")
    headers = [
        "run_tag",
        "group_name",
        "mode",
        "target_scope",
        "num_target_modules",
        "keep_ratio",
        "high_bit",
        "low_bit",
        "sample_idx",
        "prompt",
        "num_records",
        "avg_selected_ratio",
        "avg_mean_token_diff",
        "video_path",
        "summary_path",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
