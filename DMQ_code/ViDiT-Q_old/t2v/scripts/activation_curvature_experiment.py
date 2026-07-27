import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from functools import partial
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import set_random_seed
from omegaconf import OmegaConf

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.misc import to_torch_dtype
from qdiff.models.quant_layer import QuantLayer
from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_model import pattern_in
from qdiff.quantizer.base_quantizer import BaseQuantizer
from qdiff.utils import load_quant_params


def parse_args():
    parser = argparse.ArgumentParser(description="Activation curvature experiments for Video DiT.")
    parser.add_argument("config", type=str, help="Path to OpenSora inference config.")
    parser.add_argument("--ptq-config", type=str, required=True, help="Path to PTQ yaml config.")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to model checkpoint.")
    parser.add_argument("--quant_ckpt", type=str, default=None, help="Path to quant checkpoint.")
    parser.add_argument("--outdir", type=str, required=True, help="Directory to save experiment results.")
    parser.add_argument("--prompt_path", type=str, default=None, help="Prompt txt path. Defaults to config value.")
    parser.add_argument("--precompute_text_embeds", type=str, default=None, help="Precomputed text embeds path.")
    parser.add_argument("--num_prompts", type=int, default=100, help="Number of prompts to evaluate.")
    parser.add_argument("--seed_list", type=int, nargs="+", default=[42], help="Seeds used for evaluation.")
    parser.add_argument("--gpu", type=str, default="0", help="CUDA device id.")
    parser.add_argument("--sampler", type=str, default="iddpm", choices=["iddpm", "ddim"], help="Sampler type.")
    parser.add_argument("--num_sampling_steps", type=int, default=20, help="Sampling steps.")
    parser.add_argument("--cfg_scale", type=float, default=None, help="CFG scale override.")
    parser.add_argument("--dtype", type=str, default=None, help="Override dtype, e.g. fp16.")
    parser.add_argument("--high_act_bit", type=int, default=8, help="Reference activation bitwidth.")
    parser.add_argument("--low_act_bit", type=int, default=4, help="Intervention activation bitwidth.")
    parser.add_argument("--routing_budget", type=float, default=0.3, help="Fraction of high-bit steps for routing simulation.")
    parser.add_argument("--unsafe_topk", type=float, default=0.2, help="Top-k ratio for unsafe label and recall.")
    parser.add_argument("--act_layer_patterns", nargs="*", default=None, help="Optional layer patterns for activation bit switching.")
    parser.add_argument("--max_single_step_runs", type=int, default=None, help="Optional cap on number of perturbed steps per sample.")
    parser.add_argument("--skip_routing", action="store_true", help="Skip routing simulation.")
    parser.add_argument("--skip_single_step", action="store_true", help="Skip single-step perturbation runs.")
    parser.add_argument("--disable_smooth_quant", action="store_true", help="Disable smooth quant even if PTQ config enables it.")
    return parser.parse_args()


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def move_to_device(obj, device: str):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


def load_prompts(prompt_path: str, num_prompts: int) -> List[str]:
    with open(prompt_path, "r") as f:
        prompts = [line.strip() for line in f.readlines() if line.strip()]
    return prompts[:num_prompts]


def collect_quant_layer_names(module: torch.nn.Module, prefix: str = "") -> List[str]:
    names = []
    for name, child in module.named_children():
        full_name = f"{prefix}{name}" if prefix else name
        if isinstance(child, QuantLayer):
            names.append(full_name)
        else:
            names.extend(collect_quant_layer_names(child, f"{full_name}."))
    return names


def set_activation_bit_by_layer(
    model: torch.nn.Module,
    n_bit: int,
    module_name_list: Sequence[str],
    prefix: str = "",
):
    for name, child in model.named_children():
        full_name = f"{prefix}{name}" if prefix else name
        if isinstance(child, QuantLayer):
            matched = False
            for module_name in module_name_list:
                if pattern_in(full_name, module_name) or pattern_in(full_name, "model." + module_name):
                    matched = True
                    break
            if not matched:
                continue
            if hasattr(child, "act_quantizer") and child.act_quantizer is not None:
                child.act_quantizer.bitwidth_refactor(n_bit)
            if hasattr(child, "act_quantizer_0") and child.act_quantizer_0 is not None:
                child.act_quantizer_0.bitwidth_refactor(n_bit)
        else:
            set_activation_bit_by_layer(child, n_bit=n_bit, module_name_list=module_name_list, prefix=f"{full_name}.")


def disable_uninitialized_smooth_quant(model: torch.nn.Module, prefix: str = "") -> int:
    disabled = 0
    for name, child in model.named_children():
        full_name = f"{prefix}{name}" if prefix else name
        if isinstance(child, QuantLayer):
            act_scale = getattr(getattr(child, "act_quantizer", None), "act_scale", None)
            if getattr(child, "smooth_quant", False) and act_scale is None:
                child.smooth_quant = False
                child.smooth_quant_running_stat = False
                disabled += 1
                print(f"[SmoothQuant] disable layer without act_scale: {full_name}")
        else:
            disabled += disable_uninitialized_smooth_quant(child, prefix=f"{full_name}.")
    return disabled


def set_quantizer_timestep(module: torch.nn.Module, timestep_id: int = 0):
    for child in module.children():
        if isinstance(child, BaseQuantizer):
            child.cur_timestep_id = timestep_id
        else:
            set_quantizer_timestep(child, timestep_id=timestep_id)


def load_fp_layer_list(quant_cfg) -> List[str]:
    fp_path = quant_cfg.get("part_fp_list", None)
    if fp_path is None:
        return []
    with open(fp_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def apply_quant_setup(qnn: QuantModel, quant_cfg, args):
    wq_params = quant_cfg.quant.weight.quantizer if quant_cfg.quant.get("weight") else None
    aq_params = quant_cfg.quant.activation.quantizer if quant_cfg.quant.get("activation") else None
    use_weight_quant = wq_params is not None
    use_act_quant = aq_params is not None

    qnn.use_weight_quant = use_weight_quant
    qnn.use_act_quant = use_act_quant
    qnn.layer_wise_quant = False
    qnn.group_wise_quant = False
    qnn.block_group_wise_quant = False
    qnn.timestep_wise_quant = False

    qnn.set_quant_state(False, False)
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)

    fp_layer_list = load_fp_layer_list(quant_cfg)
    qnn.fp_layer_list = fp_layer_list

    if getattr(aq_params, "smooth_quant", None) and aq_params.smooth_quant.enable and not args.disable_smooth_quant:
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        if fp_layer_list:
            qnn.set_layer_smooth_quant(
                model=qnn,
                module_name_list=fp_layer_list,
                smooth_quant=False,
                smooth_quant_running_stat=False,
            )

    qnn.set_quant_state(use_weight_quant, use_act_quant)
    if fp_layer_list:
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=fp_layer_list,
            quant_level="per_layer",
            weight_quant=False,
            act_quant=False,
            prefix="",
        )

    qnn.set_quant_init_done("activation")
    if args.quant_ckpt and os.path.exists(args.quant_ckpt):
        qnn.set_quant_init_done("weight")
        load_quant_params(qnn, args.quant_ckpt)

    qnn.set_module_name_for_quantizer(module=qnn.model, prefix="model.")
    disabled_sq = disable_uninitialized_smooth_quant(qnn.model, prefix="model.")
    if disabled_sq > 0:
        print(f"[SmoothQuant] disabled {disabled_sq} layers because act_scale is not initialized.")
    qnn.cuda()
    return qnn


def build_runtime(args):
    cfg = Config.fromfile(args.config)
    cfg.model["from_pretrained"] = args.ckpt_path
    if args.prompt_path is not None:
        cfg.prompt_path = args.prompt_path
    if args.precompute_text_embeds is not None:
        cfg.precompute_text_embeds = args.precompute_text_embeds
    cfg.seed = args.seed_list[0]
    cfg.batch_size = 1
    cfg.scheduler["num_sampling_steps"] = args.num_sampling_steps
    if args.cfg_scale is not None:
        cfg.scheduler["cfg_scale"] = args.cfg_scale
    if args.dtype is not None:
        cfg.dtype = args.dtype

    if cfg.scheduler.type != "iddpm":
        raise ValueError("This experiment script currently requires an IDDPM scheduler config.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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
        enable_sequence_parallelism=False,
    )
    if cfg.get("precompute_text_embeds", None) is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder

    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    model_args = {}
    if cfg.get("multi_resolution", False):
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)

    quant_cfg = OmegaConf.load(args.ptq_config)
    qnn = QuantModel(
        model=model,
        weight_quant_params=quant_cfg.quant.weight.quantizer,
        act_quant_params=quant_cfg.quant.activation.quantizer,
    )
    qnn = apply_quant_setup(qnn, quant_cfg, args)
    qnn.to(dtype)

    act_layer_patterns = args.act_layer_patterns or collect_quant_layer_names(qnn.model, prefix="model.")
    set_activation_bit_by_layer(qnn.model, n_bit=args.high_act_bit, module_name_list=act_layer_patterns, prefix="model.")

    prompts = load_prompts(cfg.prompt_path, args.num_prompts)
    precomputed = None
    if cfg.get("precompute_text_embeds", None) is not None:
        precomputed = torch.load(cfg.precompute_text_embeds, map_location="cpu")

    return cfg, scheduler, qnn, text_encoder, vae, model_args, latent_size, prompts, precomputed, act_layer_patterns, dtype, device

def prepare_noise(z_size: Sequence[int], device: str, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(1, *z_size, generator=generator, device=device)


def forward_with_cfg_capture(model, x, timestep, y, cfg_scale, **kwargs):
    half = x[: len(x) // 2]
    combined = torch.cat([half, half], dim=0)
    model_out = model.forward(combined, timestep, y, **kwargs)
    model_out = model_out["x"] if isinstance(model_out, dict) else model_out
    eps, rest = model_out[:, :3], model_out[:, 3:]
    cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
    half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
    if hasattr(model, "captured_outputs"):
        model.captured_outputs.append(half_eps.detach().cpu())
    eps = torch.cat([half_eps, half_eps], dim=0)
    return torch.cat([eps, rest], dim=1), half_eps.detach()


class StepBitRouter(torch.nn.Module):
    def __init__(self, qnn: QuantModel, act_layer_patterns: Sequence[str], high_bit: int, low_bit: int):
        super().__init__()
        self.qnn = qnn
        self.act_layer_patterns = list(act_layer_patterns)
        self.high_bit = high_bit
        self.low_bit = low_bit
        self.mode = "reference"
        self.single_low_step: Optional[int] = None
        self.high_precision_steps: Set[int] = set()
        self.actual_to_solver_step: Dict[int, int] = {}
        self.current_bit: Optional[int] = None
        self.cfg_split = getattr(qnn, "cfg_split", False)
        self.captured_outputs: List[torch.Tensor] = []

    def set_timestep_mapping(self, timestep_map: Sequence[int]):
        self.actual_to_solver_step = {int(actual_t): int(step_id) for step_id, actual_t in enumerate(timestep_map)}

    def set_reference_mode(self):
        self.mode = "reference"
        self.single_low_step = None
        self.high_precision_steps = set()
        self.current_bit = None

    def set_single_step_mode(self, step_id: int):
        self.mode = "single_step"
        self.single_low_step = int(step_id)
        self.high_precision_steps = set()
        self.current_bit = None

    def set_routing_mode(self, high_precision_steps: Iterable[int]):
        self.mode = "routing"
        self.single_low_step = None
        self.high_precision_steps = {int(step) for step in high_precision_steps}
        self.current_bit = None

    def reset_capture(self):
        self.captured_outputs = []

    def _desired_bit(self, solver_step: int) -> int:
        if self.mode == "reference":
            return self.high_bit
        if self.mode == "single_step":
            return self.low_bit if solver_step == self.single_low_step else self.high_bit
        if self.mode == "routing":
            return self.high_bit if solver_step in self.high_precision_steps else self.low_bit
        raise ValueError(f"Unsupported mode: {self.mode}")

    def _update_bitwidth(self, timestep):
        actual_t = int(timestep[0].item())
        if actual_t not in self.actual_to_solver_step:
            raise KeyError(f"Timestep {actual_t} is not in scheduler.timestep_map.")
        solver_step = self.actual_to_solver_step[actual_t]
        desired_bit = self._desired_bit(solver_step)
        if desired_bit != self.current_bit:
            set_activation_bit_by_layer(
                self.qnn.model,
                n_bit=desired_bit,
                module_name_list=self.act_layer_patterns,
                prefix="model.",
            )
            self.current_bit = desired_bit
        self.qnn.set_timestep_id_for_quantlayer(actual_t)
        self.qnn.set_timestep_for_quantizer(actual_t)
        set_quantizer_timestep(self.qnn.model, timestep_id=0)

    def forward(self, x, timestep, y, **kwargs):
        self._update_bitwidth(timestep)
        return self.qnn.forward(x, timestep, y, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.qnn, name)


def run_scheduler_sample(
    scheduler,
    router: StepBitRouter,
    text_encoder,
    prompt: str,
    prompt_index: int,
    base_model_args: Dict,
    precomputed,
    latent_size: Sequence[int],
    z_channels: int,
    device: str,
    sampler_type: str,
    init_noise: torch.Tensor,
):
    n = 1
    z = init_noise.to(device)
    z = torch.cat([z, z], 0)
    if precomputed is not None:
        choose_idx = torch.tensor([prompt_index], dtype=torch.long)
        model_args = precomputed.copy()
        text_shape = model_args["y"].shape
        model_args["y"] = model_args["y"][choose_idx, :].permute([1, 0, 2, 3, 4]).reshape(
            [-1, text_shape[2], text_shape[3], text_shape[4]]
        )
        model_args["mask"] = model_args["mask"][choose_idx, :]
        model_args = move_to_device(model_args, device)
    else:
        model_args = text_encoder.encode([prompt])
        y_null = text_encoder.null(n)
        model_args["y"] = torch.cat([model_args["y"], y_null], 0)
        model_args = move_to_device(model_args, device)

    extra_model_args = move_to_device(dict(base_model_args), device)
    model_args.update(extra_model_args)

    forward = partial(forward_with_cfg_capture, router, cfg_scale=scheduler.cfg_scale)
    router.reset_capture()
    if sampler_type == "ddim":
        samples, calib_data, out_data = scheduler.ddim_sample_loop(
            forward,
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs=model_args,
            progress=True,
            return_trajectory=True,
            device=device,
        )
        samples, _ = samples.chunk(2, dim=0)
        if router.captured_outputs:
            out_data = list(router.captured_outputs)
        return samples, calib_data, out_data

    final = None
    out_data = []
    for sample in scheduler.p_sample_loop_progressive(
        forward,
        z.shape,
        noise=z,
        clip_denoised=False,
        model_kwargs=model_args,
        progress=True,
        device=device,
    ):
        final = sample
    if final is None:
        raise RuntimeError("IDDPM progressive sampling returned no steps.")
    samples = final["sample"]
    samples, _ = samples.chunk(2, dim=0)
    if router.captured_outputs:
        out_data = list(router.captured_outputs)
    return samples, {}, out_data


def normalized_latent_l2(ref: torch.Tensor, cur: torch.Tensor, eps: float = 1e-8) -> float:
    diff = torch.norm((cur - ref).float())
    denom = torch.norm(ref.float()) + eps
    return float((diff / denom).item())


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.zeros_like(x, dtype=np.float64)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = rank
        i = j + 1
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom <= 0:
        return float("nan")
    return float(np.dot(x, y) / denom)


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(rankdata(x), rankdata(y))


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    pos = int(labels.sum())
    neg = int((1 - labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = rankdata(scores)
    pos_ranks = ranks[labels == 1].sum()
    return float((pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg))


def binary_pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    pos = int(labels.sum())
    if pos == 0:
        return float("nan")
    order = np.argsort(-scores)
    labels_sorted = labels[order]
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for label in labels_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / pos
        precision = tp / max(tp + fp, 1)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return float(area)


def linear_fit_errors(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    if len(x) < 2:
        return {"mse": float("nan"), "mae": float("nan")}
    a, b = np.polyfit(x, y, deg=1)
    pred = a * x + b
    err = pred - y
    return {
        "mse": float(np.mean(err**2)),
        "mae": float(np.mean(np.abs(err))),
    }


def choose_topk_indices(values: np.ndarray, ratio: float) -> Set[int]:
    k = max(1, int(math.ceil(len(values) * ratio)))
    order = np.argsort(-values)
    return set(order[:k].tolist())


def uniform_high_steps(num_steps: int, ratio: float) -> Set[int]:
    k = max(1, int(math.ceil(num_steps * ratio)))
    if k >= num_steps:
        return set(range(num_steps))
    coords = np.linspace(0, num_steps - 1, num=k)
    return {int(round(v)) for v in coords.tolist()}


def front_loaded_high_steps(num_steps: int, ratio: float) -> Set[int]:
    k = max(1, int(math.ceil(num_steps * ratio)))
    return set(range(num_steps - 1, num_steps - k - 1, -1))


def random_high_steps(num_steps: int, ratio: float, seed: int) -> Set[int]:
    k = max(1, int(math.ceil(num_steps * ratio)))
    rng = random.Random(seed)
    return set(rng.sample(list(range(num_steps)), k))


def compute_curvature_metrics(velocities: Dict[int, torch.Tensor], diffusion_ts: Dict[int, int]) -> Dict[str, Dict[int, float]]:
    metrics = {"raw": {}, "norm": {}, "cos": {}}
    all_steps = sorted(velocities.keys())
    eps = 1e-8
    for step in all_steps:
        if (step + 1) not in velocities or (step + 2) not in velocities:
            continue
        v1 = velocities[step + 1].float().reshape(-1)
        v2 = velocities[step + 2].float().reshape(-1)
        delta_t = abs(float(diffusion_ts[step + 1] - diffusion_ts[step + 2]))
        delta_t = max(delta_t, 1.0)
        diff = torch.norm(v1 - v2, p=2).item()
        v1_norm = torch.norm(v1, p=2).item()
        v2_norm = torch.norm(v2, p=2).item()
        cosine = float(torch.dot(v1, v2).item() / (v1_norm * v2_norm + eps))
        cosine = max(min(cosine, 1.0), -1.0)
        metrics["raw"][step] = diff / delta_t
        metrics["norm"][step] = diff / ((v1_norm + eps) * delta_t)
        metrics["cos"][step] = 1.0 - cosine
    return metrics


def save_json(path: str, payload):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class SampleArtifacts:
    prompt_index: int
    prompt: str
    seed: int
    ref_latent_path: str
    ref_stats_path: str
    per_step_json_path: str
    routing_json_path: Optional[str]


def main():
    args = parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_device(int(args.gpu.split(",")[0]))
    ensure_dir(args.outdir)
    ref_dir = os.path.join(args.outdir, "reference")
    single_step_dir = os.path.join(args.outdir, "single_step")
    routing_dir = os.path.join(args.outdir, "routing")
    ensure_dir(ref_dir)
    ensure_dir(single_step_dir)
    ensure_dir(routing_dir)

    (
        cfg,
        scheduler,
        qnn,
        text_encoder,
        vae,
        base_model_args,
        latent_size,
        prompts,
        precomputed,
        act_layer_patterns,
        dtype,
        device,
    ) = build_runtime(args)

    set_random_seed(args.seed_list[0])

    router = StepBitRouter(qnn, act_layer_patterns, args.high_act_bit, args.low_act_bit)
    router.set_timestep_mapping(scheduler.timestep_map)

    global_points = []
    per_metric_points = {"raw": [], "norm": [], "cos": []}
    routing_rows = []
    sample_artifacts: List[SampleArtifacts] = []
    num_steps = scheduler.num_timesteps

    for prompt_index, prompt in enumerate(prompts):
        for seed in args.seed_list:
            sample_name = f"prompt_{prompt_index:04d}_seed_{seed}"
            print(f"[Sample] {sample_name}: {prompt}")
            init_noise = prepare_noise((vae.out_channels, *latent_size), device, seed)

            router.set_reference_mode()
            ref_latent, _, ref_out_data = run_scheduler_sample(
                scheduler=scheduler,
                router=router,
                text_encoder=text_encoder,
                prompt=prompt,
                prompt_index=prompt_index,
                base_model_args=base_model_args,
                precomputed=precomputed,
                latent_size=latent_size,
                z_channels=vae.out_channels,
                device=device,
                sampler_type=args.sampler,
                init_noise=init_noise,
            )

            ref_latent_cpu = ref_latent.detach().cpu()
            ref_latent_path = os.path.join(ref_dir, f"{sample_name}_latent.pt")
            torch.save(ref_latent_cpu, ref_latent_path)

            velocities = {}
            diffusion_ts = {}
            for solver_step, vel in zip(range(num_steps - 1, -1, -1), ref_out_data):
                velocities[solver_step] = vel[0].detach().cpu()
                diffusion_ts[solver_step] = int(scheduler.timestep_map[solver_step])

            curvature = compute_curvature_metrics(velocities, diffusion_ts)
            ref_stats_payload = {
                "sample_name": sample_name,
                "prompt": prompt,
                "seed": seed,
                "diffusion_ts": diffusion_ts,
                "curvature": curvature,
            }
            ref_stats_path = os.path.join(ref_dir, f"{sample_name}_stats.json")
            save_json(ref_stats_path, ref_stats_payload)

            delta_q_by_step = {}
            per_step_rows = []
            valid_steps = sorted(curvature["raw"].keys(), reverse=True)
            if args.max_single_step_runs is not None:
                valid_steps = valid_steps[: args.max_single_step_runs]

            if not args.skip_single_step:
                for step_id in valid_steps:
                    print(f"  [SingleStep] step={step_id}")
                    router.set_single_step_mode(step_id)
                    cur_latent, _, _ = run_scheduler_sample(
                        scheduler=scheduler,
                        router=router,
                        text_encoder=text_encoder,
                        prompt=prompt,
                        prompt_index=prompt_index,
                        base_model_args=base_model_args,
                        precomputed=precomputed,
                        latent_size=latent_size,
                        z_channels=vae.out_channels,
                        device=device,
                        sampler_type=args.sampler,
                        init_noise=init_noise,
                    )
                    delta_q = normalized_latent_l2(ref_latent_cpu, cur_latent.detach().cpu())
                    delta_q_by_step[step_id] = delta_q
                    row = {
                        "sample_name": sample_name,
                        "prompt_index": prompt_index,
                        "seed": seed,
                        "step_id": step_id,
                        "diffusion_timestep": diffusion_ts[step_id],
                        "delta_q": delta_q,
                        "raw": curvature["raw"][step_id],
                        "norm": curvature["norm"][step_id],
                        "cos": curvature["cos"][step_id],
                    }
                    per_step_rows.append(row)
                    global_points.append(row)
                    for metric_name in per_metric_points:
                        per_metric_points[metric_name].append(
                            {"sample_name": sample_name, "step_id": step_id, "score": row[metric_name], "delta_q": delta_q}
                        )

            per_step_json_path = os.path.join(single_step_dir, f"{sample_name}.json")
            save_json(
                per_step_json_path,
                {
                    "sample_name": sample_name,
                    "prompt": prompt,
                    "seed": seed,
                    "rows": per_step_rows,
                },
            )

            routing_json_path = None
            if delta_q_by_step and not args.skip_routing:
                all_step_ids = sorted(delta_q_by_step.keys(), reverse=True)
                metric_scores = {
                    "raw": np.array([curvature["raw"][step_id] for step_id in all_step_ids], dtype=np.float64),
                    "norm": np.array([curvature["norm"][step_id] for step_id in all_step_ids], dtype=np.float64),
                    "cos": np.array([curvature["cos"][step_id] for step_id in all_step_ids], dtype=np.float64),
                    "delta_q": np.array([delta_q_by_step[step_id] for step_id in all_step_ids], dtype=np.float64),
                }

                routing_policies = {
                    "random": random_high_steps(num_steps, args.routing_budget, seed + prompt_index * 10007),
                    "uniform": uniform_high_steps(num_steps, args.routing_budget),
                    "front_loaded": front_loaded_high_steps(num_steps, args.routing_budget),
                }
                for metric_name in ["raw", "norm", "cos"]:
                    selected = choose_topk_indices(metric_scores[metric_name], args.routing_budget)
                    routing_policies[f"{metric_name}_routing"] = {all_step_ids[idx] for idx in selected}

                routing_payload = {}
                for policy_name, high_steps in routing_policies.items():
                    print(f"  [Routing] policy={policy_name}")
                    router.set_routing_mode(high_steps)
                    routed_latent, _, _ = run_scheduler_sample(
                        scheduler=scheduler,
                        router=router,
                        text_encoder=text_encoder,
                        prompt=prompt,
                        prompt_index=prompt_index,
                        base_model_args=base_model_args,
                        precomputed=precomputed,
                        latent_size=latent_size,
                        z_channels=vae.out_channels,
                        device=device,
                        sampler_type=args.sampler,
                        init_noise=init_noise,
                    )
                    routed_delta = normalized_latent_l2(ref_latent_cpu, routed_latent.detach().cpu())
                    routing_payload[policy_name] = {
                        "high_steps": sorted(list(high_steps), reverse=True),
                        "latent_distance": routed_delta,
                    }
                    routing_rows.append(
                        {
                            "sample_name": sample_name,
                            "policy": policy_name,
                            "routing_budget": args.routing_budget,
                            "latent_distance": routed_delta,
                        }
                    )

                routing_json_path = os.path.join(routing_dir, f"{sample_name}.json")
                save_json(routing_json_path, routing_payload)

            sample_artifacts.append(
                SampleArtifacts(
                    prompt_index=prompt_index,
                    prompt=prompt,
                    seed=seed,
                    ref_latent_path=ref_latent_path,
                    ref_stats_path=ref_stats_path,
                    per_step_json_path=per_step_json_path,
                    routing_json_path=routing_json_path,
                )
            )

    save_csv(os.path.join(args.outdir, "single_step_points.csv"), global_points)
    save_csv(os.path.join(args.outdir, "routing_results.csv"), routing_rows)

    summary = {
        "experiment_1": {},
        "experiment_2": {"metrics": {}, "routing": {}},
        "artifacts": [artifact.__dict__ for artifact in sample_artifacts],
    }

    if global_points:
        delta_q = np.array([row["delta_q"] for row in global_points], dtype=np.float64)
        raw = np.array([row["raw"] for row in global_points], dtype=np.float64)
        norm = np.array([row["norm"] for row in global_points], dtype=np.float64)
        cos = np.array([row["cos"] for row in global_points], dtype=np.float64)

        summary["experiment_1"] = {
            "pearson_raw": pearson_corr(raw, delta_q),
            "spearman_raw": spearman_corr(raw, delta_q),
            "pearson_norm": pearson_corr(norm, delta_q),
            "spearman_norm": spearman_corr(norm, delta_q),
            "pearson_cos": pearson_corr(cos, delta_q),
            "spearman_cos": spearman_corr(cos, delta_q),
        }

        sample_groups: Dict[str, List[Dict]] = {}
        for row in global_points:
            sample_groups.setdefault(row["sample_name"], []).append(row)

        recall_rows = {}
        for metric_name in ["raw", "norm", "cos"]:
            recalls = []
            for sample_name, rows in sample_groups.items():
                scores = np.array([row[metric_name] for row in rows], dtype=np.float64)
                damage = np.array([row["delta_q"] for row in rows], dtype=np.float64)
                pred = choose_topk_indices(scores, args.unsafe_topk)
                truth = choose_topk_indices(damage, args.unsafe_topk)
                recalls.append(len(pred & truth) / max(len(truth), 1))
            recall_rows[metric_name] = float(np.mean(recalls)) if recalls else float("nan")

        for metric_name in ["raw", "norm", "cos"]:
            metric_points = []
            metric_damage = []
            labels = []
            for sample_name, rows in sample_groups.items():
                scores = np.array([row[metric_name] for row in rows], dtype=np.float64)
                damage = np.array([row["delta_q"] for row in rows], dtype=np.float64)
                unsafe_idx = choose_topk_indices(damage, args.unsafe_topk)
                for idx, row in enumerate(rows):
                    metric_points.append(scores[idx])
                    metric_damage.append(damage[idx])
                    labels.append(1 if idx in unsafe_idx else 0)

            metric_points = np.array(metric_points, dtype=np.float64)
            metric_damage = np.array(metric_damage, dtype=np.float64)
            labels = np.array(labels, dtype=np.int64)
            fit_err = linear_fit_errors(metric_points, metric_damage)
            summary["experiment_2"]["metrics"][metric_name] = {
                "pearson": pearson_corr(metric_points, metric_damage),
                "spearman": spearman_corr(metric_points, metric_damage),
                "roc_auc": binary_auc(labels, metric_points),
                "pr_auc": binary_pr_auc(labels, metric_points),
                "topk_recall": recall_rows[metric_name],
                "mse": fit_err["mse"],
                "mae": fit_err["mae"],
            }

    if routing_rows:
        policy_to_scores: Dict[str, List[float]] = {}
        for row in routing_rows:
            policy_to_scores.setdefault(row["policy"], []).append(row["latent_distance"])
        for policy, vals in policy_to_scores.items():
            summary["experiment_2"]["routing"][policy] = {
                "routing_budget": args.routing_budget,
                "mean_latent_distance": float(np.mean(vals)),
                "std_latent_distance": float(np.std(vals)),
            }

    save_json(os.path.join(args.outdir, "summary.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
