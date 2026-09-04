import json
import os
from functools import wraps

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.runner import set_random_seed

from qdiff.models.quant_layer import BlockHadamardRotator
from opensora.datasets import save_sample
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import parse_configs
from opensora.utils.misc import to_torch_dtype


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def build_runtime(cfg):
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        caption_channels=4096,
        model_max_length=cfg.text_encoder.model_max_length,
        dtype=dtype,
    )
    if cfg.get("precompute_text_embeds", None) is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder

    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    model_args = {}
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["precompute_text_embeds"] = torch.load(cfg.precompute_text_embeds)

    return device, dtype, scheduler, vae, model, text_encoder, latent_size, model_args


def install_timestep_tracker(model):
    state = {"current_timestep": None}
    original_forward = model.forward

    @wraps(original_forward)
    def wrapped_forward(x, timestep, y, **kwargs):
        state["current_timestep"] = int(timestep[0].item())
        return original_forward(x, timestep, y, **kwargs)

    model.forward = wrapped_forward
    return state


def asymmetric_fake_quantize(tensor, bits, per_token=True):
    if bits >= 16:
        return tensor

    if per_token and tensor.ndim == 3:
        x_min = tensor.detach().amin(dim=-1, keepdim=True)
        x_max = tensor.detach().amax(dim=-1, keepdim=True)
    else:
        x_min = tensor.detach().amin()
        x_max = tensor.detach().amax()

    q_min = 0.0
    q_max = float((2 ** bits) - 1)
    scale = (x_max - x_min) / max(q_max - q_min, 1.0)
    scale = torch.where(torch.isfinite(scale), scale, torch.zeros_like(scale))
    scale = torch.clamp(scale, min=1e-8)
    zero_point = torch.round(q_min - x_min / scale)
    zero_point = torch.clamp(zero_point, q_min, q_max)

    quantized = torch.round(tensor / scale + zero_point)
    quantized = torch.clamp(quantized, q_min, q_max)
    return (quantized - zero_point) * scale


DEFAULT_FP_ROOTS = [
    "x_embedder",
    "t_block",
    "t_embedder",
    "y_embedder",
    "final_layer",
]

def parse_target_modules_env():
    value = os.environ.get("FAKE_QUANT_TARGET_MODULES")
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_target_blocks_env():
    value = os.environ.get("FAKE_QUANT_TARGET_BLOCKS")
    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def collect_quarot_target_modules(model, target_blocks=None):
    block_prefixes = None
    if target_blocks is not None:
        block_prefixes = tuple(f"blocks.{block_idx}." for block_idx in target_blocks)
    targets = []
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(module_name == root or module_name.startswith(root + ".") for root in DEFAULT_FP_ROOTS):
            continue
        if block_prefixes is not None and not module_name.startswith(block_prefixes):
            continue
        targets.append(module_name)
    return targets


class FakeQuantController:
    def __init__(
        self,
        mode,
        keep_ratio,
        high_bit,
        low_bit,
        mask_mode="quant_error",
        smooth_alpha=0.625,
        smooth_momentum=0.95,
        use_quarot=True,
        quarot_block_size=128,
        quarot_seed=42,
    ):
        self.mode = mode
        self.keep_ratio = keep_ratio
        self.high_bit = high_bit
        self.low_bit = low_bit
        self.mask_mode = mask_mode
        self.smooth_alpha = smooth_alpha
        self.smooth_momentum = smooth_momentum
        self.use_quarot = use_quarot
        self.quarot_block_size = quarot_block_size
        self.quarot_seed = quarot_seed
        self.reset()

    def reset(self):
        self.cached_activations = {}
        self.act_scales = {}
        self.records = {}
        self.rotators = {}

    def _build_importance_score(self, smoothed_activation, previous):
        if self.mask_mode == "quant_error":
            low = asymmetric_fake_quantize(smoothed_activation, self.low_bit, per_token=True)
            return (smoothed_activation - low).abs().mean(dim=-1), {"mean_token_diff": None}

        if self.mask_mode == "temporal_diff":
            if previous is None:
                return None, {"mean_token_diff": None}
            diff = (smoothed_activation - previous).abs().mean(dim=-1)
            return diff, {"mean_token_diff": float(diff.mean().item())}

        raise ValueError(f"Unsupported FAKE_QUANT_MASK_MODE: {self.mask_mode}")

    def _get_rotator(self, module, module_name, device):
        if module_name in self.rotators:
            return self.rotators[module_name]
        rotator = BlockHadamardRotator(
            module.in_features,
            block_size=self.quarot_block_size,
            device=device,
            seed=self.quarot_seed,
        )
        self.rotators[module_name] = rotator
        return rotator

    def _quarot_transform(self, activation, module, module_name):
        if not self.use_quarot:
            return activation.detach().float(), module.weight
        rotator = self._get_rotator(module, module_name, device=activation.device)
        rotated_activation = rotator.rotate_activations(activation.detach().float())
        rotated_weight = rotator.rotate_weights(module.weight)
        return rotated_activation, rotated_weight

    def _smooth_quant_transform(self, activation, module, module_name):
        x_fp, rotated_weight = self._quarot_transform(activation, module, module_name)
        cur_act_scale = x_fp.abs().amax(dim=-2).mean(dim=0, keepdim=True)
        prev_scale = self.act_scales.get(module_name)
        if prev_scale is None:
            act_scale = cur_act_scale
        else:
            act_scale = prev_scale * self.smooth_momentum + cur_act_scale * (1.0 - self.smooth_momentum)
        act_scale = act_scale.clamp_min(1e-5)
        self.act_scales[module_name] = act_scale

        weight_absmax = rotated_weight.detach().float().abs().amax(dim=0, keepdim=True).clamp_min(1e-5)
        channel_scale = act_scale.pow(self.smooth_alpha) / weight_absmax.pow(1.0 - self.smooth_alpha)
        channel_scale = channel_scale.clamp_min(1e-5).to(device=activation.device, dtype=torch.float32)
        smoothed_activation = x_fp / channel_scale
        scaled_weight = rotated_weight * channel_scale.to(dtype=rotated_weight.dtype)
        return smoothed_activation, scaled_weight, channel_scale

    def quantize_activation(self, activation, module, module_name):
        smoothed_activation, scaled_weight, channel_scale = self._smooth_quant_transform(activation, module, module_name)
        current = smoothed_activation.detach().to(torch.float32).cpu()
        previous = self.cached_activations.get(module_name)
        if previous is not None:
            previous = previous.to(device=smoothed_activation.device, dtype=torch.float32)
        if self.mode == "fp16":
            quantized_activation = smoothed_activation.to(dtype=activation.dtype)
            record = {
                "module_name": module_name,
                "mode": self.mode,
                "selected_ratio": 1.0,
                "high_bit": 16,
                "low_bit": 16,
                "mean_token_diff": None,
            }
        elif self.mode == "all4":
            quantized_activation = asymmetric_fake_quantize(smoothed_activation, self.low_bit, per_token=True).to(
                dtype=activation.dtype
            )
            record = {
                "module_name": module_name,
                "mode": self.mode,
                "selected_ratio": 0.0,
                "high_bit": self.low_bit,
                "low_bit": self.low_bit,
                "mean_token_diff": None,
            }
        elif self.mode == "mixed":
            if previous is None:
                quantized_activation = smoothed_activation.to(dtype=activation.dtype)
                record = {
                    "module_name": module_name,
                    "mode": self.mode,
                    "selected_ratio": 1.0,
                    "high_bit": 16,
                    "low_bit": 16,
                    "mean_token_diff": None,
                    "mask_mode": self.mask_mode,
                }
            else:
                score, score_stats = self._build_importance_score(smoothed_activation, previous)
                if score is None:
                    quantized_activation = smoothed_activation.to(dtype=activation.dtype)
                    record = {
                        "module_name": module_name,
                        "mode": self.mode,
                        "selected_ratio": 1.0,
                        "high_bit": 16,
                        "low_bit": 16,
                        "mean_token_diff": None,
                        "mask_mode": self.mask_mode,
                    }
                    self.cached_activations[module_name] = current
                    self.records.setdefault(module_name, []).append(record)
                    return quantized_activation, scaled_weight, channel_scale
                num_tokens = score.shape[1]
                k = max(1, int(round(num_tokens * self.keep_ratio)))
                topk_idx = torch.topk(score, k=k, dim=1, largest=True, sorted=False).indices
                mask = torch.zeros_like(score, dtype=activation.dtype)
                mask.scatter_(1, topk_idx, 1.0)
                mask = mask.unsqueeze(-1)
                high = asymmetric_fake_quantize(smoothed_activation, self.high_bit, per_token=True).to(
                    dtype=activation.dtype
                )
                low = asymmetric_fake_quantize(smoothed_activation, self.low_bit, per_token=True).to(
                    dtype=activation.dtype
                )
                quantized_activation = mask * high + (1.0 - mask) * low
                record = {
                    "module_name": module_name,
                    "mode": self.mode,
                    "selected_ratio": float(mask.mean().item()),
                    "high_bit": self.high_bit,
                    "low_bit": self.low_bit,
                    "mean_token_diff": score_stats["mean_token_diff"],
                    "num_high_precision_tokens": int(k),
                    "mask_mode": self.mask_mode,
                    "mean_importance_score": float(score.mean().item()),
                }
        else:
            raise ValueError(f"Unsupported fake quant mode: {self.mode}")

        self.cached_activations[module_name] = current
        self.records.setdefault(module_name, []).append(record)
        return quantized_activation, scaled_weight, channel_scale


def get_named_submodule(module, dotted_name):
    current = module
    for part in dotted_name.split("."):
        current = getattr(current, part)
    return current


def wrap_fake_quant_modules(model, controller, target_modules):
    original_forwards = []
    for module_name in target_modules:
        submodule = get_named_submodule(model, module_name)
        original_forward = submodule.forward

        def wrapped_forward(input, submodule=submodule, module_name=module_name, original_forward=original_forward):
            if not isinstance(input, torch.Tensor) or input.ndim != 3:
                return original_forward(input)
            quantized_input, scaled_weight, _channel_scale = controller.quantize_activation(
                input, module=submodule, module_name=module_name
            )
            bias = submodule.bias
            if scaled_weight.dtype == torch.float32 and quantized_input.dtype == torch.float16:
                scaled_weight = scaled_weight.to(torch.float16)
            return F.linear(quantized_input, scaled_weight, bias)

        submodule.forward = wrapped_forward
        original_forwards.append((submodule, original_forward))

    return original_forwards


def save_json(path, payload):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    cfg = parse_configs(training=False)
    if cfg.batch_size != 1:
        raise ValueError("Fake quant sanity script expects --batch_size 1.")

    prompts = load_prompts(cfg.prompt_path)
    sample_idx = int(os.environ.get("FAKE_QUANT_SAMPLE_INDEX", "10"))
    if sample_idx < 0 or sample_idx >= len(prompts):
        if len(prompts) == 1:
            sample_idx = 0
        else:
            raise ValueError(f"Invalid FAKE_QUANT_SAMPLE_INDEX={sample_idx}, prompt count={len(prompts)}")
    prompt = prompts[sample_idx]

    mode = os.environ.get("FAKE_QUANT_MODE", "fp16").strip().lower()
    keep_ratio = float(os.environ.get("FAKE_QUANT_KEEP_RATIO", "0.2"))
    high_bit = int(os.environ.get("FAKE_QUANT_HIGH_BIT", "8"))
    low_bit = int(os.environ.get("FAKE_QUANT_LOW_BIT", "4"))
    mask_mode = os.environ.get("FAKE_QUANT_MASK_MODE", "quant_error").strip().lower()
    run_tag = os.environ.get("FAKE_QUANT_RUN_TAG", mode)
    smooth_alpha = float(os.environ.get("FAKE_QUANT_SMOOTH_ALPHA", "0.625"))
    smooth_momentum = float(os.environ.get("FAKE_QUANT_SMOOTH_MOMENTUM", "0.95"))
    use_quarot = os.environ.get("FAKE_QUANT_USE_QUAROT", "1") != "0"
    quarot_block_size = int(os.environ.get("FAKE_QUANT_QUAROT_BLOCK_SIZE", "128"))
    quarot_seed = int(os.environ.get("FAKE_QUANT_QUAROT_SEED", "42"))

    device, dtype, scheduler, vae, model, text_encoder, latent_size, model_args = build_runtime(cfg)
    install_timestep_tracker(model)
    target_modules = parse_target_modules_env()
    if target_modules is None:
        target_blocks = parse_target_blocks_env()
        target_modules = collect_quarot_target_modules(model, target_blocks=target_blocks)
    else:
        target_blocks = []

    controller = FakeQuantController(
        mode=mode,
        keep_ratio=keep_ratio,
        high_bit=high_bit,
        low_bit=low_bit,
        mask_mode=mask_mode,
        smooth_alpha=smooth_alpha,
        smooth_momentum=smooth_momentum,
        use_quarot=use_quarot,
        quarot_block_size=quarot_block_size,
        quarot_seed=quarot_seed,
    )
    original_forwards = wrap_fake_quant_modules(model, controller, target_modules)

    try:
        if cfg.get("precompute_text_embeds", None) is not None:
            model_args = dict(model_args)
            model_args["batch_ids"] = torch.arange(sample_idx, sample_idx + 1)

        samples = scheduler.sample(
            model,
            text_encoder,
            sampler_type=cfg.sampler,
            z_size=(vae.out_channels, *latent_size),
            prompts=[prompt],
            device=device,
            additional_args=model_args,
        )
    finally:
        for module, original_forward in original_forwards:
            module.forward = original_forward

    samples = vae.decode(samples.to(dtype))
    sample = samples[0]

    out_root = os.path.join(cfg.outdir, "fake_quant_sanity", run_tag)
    os.makedirs(out_root, exist_ok=True)
    save_sample(sample.clone(), fps=cfg.fps, save_path=os.path.join(out_root, "generated"))

    summary = {
        "sample_idx": sample_idx,
        "prompt": prompt,
        "mode": mode,
        "group_name": {
            "fp16": "A_upper_bound_fp16",
            "all4": "B_quarot_aligned_all4",
            "mixed": "C_ours_topk_highbit_rest_lowbit",
        }[mode],
        "target_scope": "quarot_aligned_linear_layers" if os.environ.get("FAKE_QUANT_TARGET_MODULES") is None else "manual",
        "target_blocks": target_blocks,
        "target_modules": target_modules,
        "keep_ratio": keep_ratio,
        "high_bit": high_bit,
        "low_bit": low_bit,
        "mask_mode": mask_mode,
        "smooth_quant": {
            "enable": True,
            "alpha": smooth_alpha,
            "momentum": smooth_momentum,
        },
        "quarot": {
            "enable": use_quarot,
            "block_size": quarot_block_size,
            "seed": quarot_seed,
        },
        "num_records": int(sum(len(v) for v in controller.records.values())),
        "avg_selected_ratio": float(
            sum(record["selected_ratio"] for records in controller.records.values() for record in records)
            / max(sum(len(v) for v in controller.records.values()), 1)
        ),
        "records": controller.records,
    }
    save_json(os.path.join(out_root, "summary.json"), summary)


if __name__ == "__main__":
    main()
