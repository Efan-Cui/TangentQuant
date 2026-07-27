import argparse
import torch

from qdiff.quantizer.base_quantizer import asymmetric_per_channel_fg_bgr


def parse_args():
    parser = argparse.ArgumentParser(description="Validate single-layer FG-BGR against min-max baseline.")
    parser.add_argument("--input", type=str, default=None, help="Optional .pt file containing weight/hessian tensors.")
    parser.add_argument("--weight-key", type=str, default="weight")
    parser.add_argument("--hessian-key", type=str, default="hessian")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--search", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=3)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--eps", type=float, default=1e-9)
    parser.add_argument("--cout", type=int, default=1152)
    parser.add_argument("--cin", type=int, default=1152)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--timesteps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_synthetic_case(args):
    generator = torch.Generator().manual_seed(args.seed)
    weight = torch.randn(args.cout, args.cin, generator=generator, dtype=torch.float32)
    alpha = torch.softmax(torch.linspace(2.0, 0.5, steps=args.timesteps, dtype=torch.float32), dim=0)
    hessian = torch.zeros(args.cin, args.cin, dtype=torch.float32)
    for t in range(args.timesteps):
        x_t = torch.randn(args.cin, args.tokens, generator=generator, dtype=torch.float32)
        hessian += alpha[t] * (x_t @ x_t.transpose(0, 1))
    return weight, hessian


def build_minmax_quant(weight, bits, eps):
    q_max = float((2 ** int(bits)) - 1)
    w_min = weight.amin(dim=1, keepdim=True)
    w_max = weight.amax(dim=1, keepdim=True)
    delta = ((w_max - w_min) / q_max).clamp_min(float(eps))
    zero_point = torch.clamp(torch.round(-w_min / delta), 0.0, q_max)
    q_int = torch.clamp(torch.round(weight / delta) + zero_point, 0.0, q_max)
    return delta.reshape(-1), zero_point.reshape(-1), q_int


def compute_hessian_risk(weight, delta, zero_point, q_int, hessian):
    recon = delta.reshape(-1, 1) * (q_int - zero_point.reshape(-1, 1))
    err = weight - recon
    total = torch.sum((err @ hessian) * err).item()
    channel = torch.sum((err @ hessian) * err, dim=1)
    return total, channel


def main():
    args = parse_args()
    if args.input is not None:
        payload = torch.load(args.input, map_location="cpu")
        weight = payload[args.weight_key].float()
        hessian = payload[args.hessian_key].float()
    else:
        weight, hessian = build_synthetic_case(args)

    mm_delta, mm_zp, mm_q = build_minmax_quant(weight, args.bits, args.eps)
    fg_delta, fg_zp, fg_q = asymmetric_per_channel_fg_bgr(
        weight=weight,
        n_bits=args.bits,
        hessian=hessian,
        n_search=args.search,
        max_iter=args.max_iter,
        tol=args.tol,
        eps=args.eps,
    )

    mm_total, mm_channel = compute_hessian_risk(weight, mm_delta, mm_zp, mm_q, hessian)
    fg_total, fg_channel = compute_hessian_risk(weight, fg_delta, fg_zp, fg_q, hessian)
    improved = int((fg_channel < mm_channel).sum().item())
    equal = int((fg_channel == mm_channel).sum().item())
    total_channels = int(weight.shape[0])

    print(f"weight_shape={tuple(weight.shape)}")
    print(f"hessian_shape={tuple(hessian.shape)}")
    print(f"minmax_total_risk={mm_total:.6f}")
    print(f"fg_bgr_total_risk={fg_total:.6f}")
    print(f"risk_ratio={fg_total / max(mm_total, 1e-12):.6f}")
    print(f"improved_channels={improved}/{total_channels}")
    print(f"equal_channels={equal}/{total_channels}")


if __name__ == "__main__":
    main()
