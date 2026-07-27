import argparse
import os

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Create block-time activation map variants from an existing map.")
    parser.add_argument("--source_map", required=True, help="Existing block_time_act_map.pt with sensitivity/timesteps")
    parser.add_argument("--output", required=True, help="Output .pt path")
    parser.add_argument(
        "--selection",
        choices=["topk", "random", "all_base", "all_high"],
        required=True,
        help="High-bit unit selection policy",
    )
    parser.add_argument("--target_avg_bit", type=float, default=None)
    parser.add_argument("--base_bit", type=int, default=None)
    parser.add_argument("--high_bit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_bit_map(sensitivity, selection, target_avg_bit, base_bit, high_bit, seed):
    ratio_high = (float(target_avg_bit) - float(base_bit)) / float(high_bit - base_bit)
    ratio_high = max(0.0, min(1.0, ratio_high))
    total_units = sensitivity.numel()
    high_count = int(round(ratio_high * total_units))
    bit_map = torch.full_like(sensitivity, int(base_bit), dtype=torch.long)

    if selection == "all_base":
        high_count = 0
    elif selection == "all_high":
        high_count = total_units
        bit_map.fill_(int(high_bit))
    elif selection == "random" and high_count > 0:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        high_idx = torch.randperm(total_units, generator=generator)[:high_count]
        bit_map.view(-1)[high_idx] = int(high_bit)
    elif selection == "topk" and high_count > 0:
        high_idx = torch.topk(sensitivity.flatten(), k=high_count).indices
        bit_map.view(-1)[high_idx] = int(high_bit)

    return bit_map, high_count, ratio_high


def main():
    args = parse_args()
    payload = torch.load(args.source_map, map_location="cpu")
    if not isinstance(payload, dict) or "sensitivity" not in payload:
        raise ValueError("source_map must be a dict saved by build_block_time_act_map.py and contain 'sensitivity'")

    sensitivity = payload["sensitivity"].cpu()
    base_bit = int(args.base_bit if args.base_bit is not None else payload.get("base_bit", 4))
    high_bit = int(args.high_bit if args.high_bit is not None else payload.get("high_bit", 6))
    target_avg_bit = float(args.target_avg_bit if args.target_avg_bit is not None else payload.get("target_avg_bit", 4.08))

    bit_map, high_count, ratio_high = build_bit_map(
        sensitivity,
        args.selection,
        target_avg_bit,
        base_bit,
        high_bit,
        args.seed,
    )

    out_payload = dict(payload)
    out_payload.update(
        {
            "bit_map": bit_map.cpu(),
            "target_avg_bit": target_avg_bit,
            "actual_avg_bit": float(bit_map.float().mean().item()),
            "base_bit": base_bit,
            "high_bit": high_bit,
            "ratio_high": float(ratio_high),
            "num_high_units": int(high_count),
            "num_units": int(bit_map.numel()),
            "selection": args.selection,
            "seed": int(args.seed),
            "source_map": args.source_map,
        }
    )

    outdir = os.path.dirname(args.output)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    torch.save(out_payload, args.output)
    print(f"saved: {args.output}")
    print(f"selection={args.selection} high_units={high_count}/{bit_map.numel()} avg_bit={out_payload['actual_avg_bit']:.6f}")


if __name__ == "__main__":
    main()
