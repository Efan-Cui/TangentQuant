import argparse
import os

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_clip_config", required=True, type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--layer", action="append", dest="layers", default=[])
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.layers:
        raise ValueError("at least one --layer must be provided")

    payload = torch.load(args.base_clip_config, map_location="cpu")
    clip_layers = payload.get("layers", payload)

    missing_layers = [layer for layer in args.layers if layer not in clip_layers]
    if missing_layers:
        raise KeyError(f"layers not found in clip config: {missing_layers}")

    output_payload = {
        "meta": dict(payload.get("meta", {})),
        "layers": {layer: clip_layers[layer] for layer in args.layers},
    }
    output_payload["meta"]["selected_layers"] = list(args.layers)

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    torch.save(output_payload, args.output_path)
    print(args.output_path)


if __name__ == "__main__":
    main()
