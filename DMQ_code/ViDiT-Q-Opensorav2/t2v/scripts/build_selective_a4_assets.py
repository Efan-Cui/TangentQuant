import argparse
import os

import torch
import yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_clip_config", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--layer", action="append", dest="layers", default=[])
    parser.add_argument("--fp_layer_list", default="./t2v/configs/quant/opensora/remain_fp.txt", type=str)
    parser.add_argument("--time_key", default="999-0", type=str)
    parser.add_argument("--target_bit", default=4, type=int)
    return parser.parse_args()


def read_fp_layers(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    args = parse_args()
    if not args.layers:
        raise ValueError("at least one --layer must be provided")

    os.makedirs(args.output_dir, exist_ok=True)

    clip_payload = torch.load(args.base_clip_config, map_location="cpu")
    clip_layers = clip_payload.get("layers", clip_payload)

    missing_layers = [layer for layer in args.layers if layer not in clip_layers]
    if missing_layers:
        raise KeyError(f"layers not found in clip config: {missing_layers}")

    filtered_layers = {layer: clip_layers[layer] for layer in args.layers}
    filtered_payload = {
        "meta": clip_payload.get("meta", {}),
        "layers": filtered_layers,
    }
    filtered_payload["meta"] = dict(filtered_payload["meta"])
    filtered_payload["meta"]["selected_layers"] = list(args.layers)
    filtered_payload["meta"]["target_bit"] = int(args.target_bit)

    filtered_clip_path = os.path.join(args.output_dir, "token_clip_config.pt")
    torch.save(filtered_payload, filtered_clip_path)

    fp_layers = read_fp_layers(args.fp_layer_list)
    act_mp_config = {
        args.time_key: {layer: int(args.target_bit) for layer in args.layers},
        "fp_layers": {args.time_key: fp_layers},
    }
    weight_mp_config = {
        args.time_key: {},
        "fp_layers": {args.time_key: fp_layers},
    }

    with open(os.path.join(args.output_dir, "act_mp_config.yaml"), "w") as f:
        yaml.safe_dump(act_mp_config, f, sort_keys=False)
    with open(os.path.join(args.output_dir, "weight_mp_config.yaml"), "w") as f:
        yaml.safe_dump(weight_mp_config, f, sort_keys=False)

    print(filtered_clip_path)


if __name__ == "__main__":
    main()
