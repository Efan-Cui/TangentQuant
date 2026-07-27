import argparse
import csv
import glob
import os

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk_root", type=str, required=True, help="directory containing chunk_* outputs")
    parser.add_argument("--outdir", type=str, required=True, help="merged output directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    chunk_dirs = sorted(glob.glob(os.path.join(args.chunk_root, "chunk_*")))
    if not chunk_dirs:
        raise RuntimeError(f"No chunk directories found under {args.chunk_root}")

    merged_layers = {}
    merged_rows = []
    merged_meta = {"num_chunks": len(chunk_dirs)}

    for chunk_dir in chunk_dirs:
        pt_path = os.path.join(chunk_dir, "token_clip_config.pt")
        csv_path = os.path.join(chunk_dir, "token_clip_summary.csv")
        payload = torch.load(pt_path, map_location="cpu")
        merged_layers.update(payload.get("layers", {}))
        merged_meta.update(payload.get("meta", {}))

        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            merged_rows.extend(list(reader))

    torch.save(
        {
            "meta": merged_meta,
            "layers": merged_layers,
        },
        os.path.join(args.outdir, "token_clip_config.pt"),
    )

    if merged_rows:
        fieldnames = list(merged_rows[0].keys())
        with open(os.path.join(args.outdir, "token_clip_summary.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(merged_rows)
