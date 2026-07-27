import argparse
import csv
import inspect
import os
import sys
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
T2V_ROOT = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(T2V_ROOT)
if T2V_ROOT not in sys.path:
    sys.path.insert(0, T2V_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import set_random_seed
from omegaconf import ListConfig, OmegaConf

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.misc import to_torch_dtype

from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_layer import QuantLayer, find_interval
from qdiff.utils import load_quant_params


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines()]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="inference config file path")
    parser.add_argument("--ptq_config", type=str, required=True, help="quant config path")
    parser.add_argument("--amads_yaml", type=str, default=None, help="AMADS yaml config path")
    parser.add_argument("--ckpt_path", type=str, required=True, help="path to model ckpt")
    parser.add_argument("--quant_ckpt", type=str, default=None, help="path to quant checkpoint")
    parser.add_argument("--outdir", type=str, required=True, help="output directory")
    parser.add_argument("--batch_size", default=1, type=int, help="batch size")
    parser.add_argument("--seed", default=42, type=int, help="seed")
    parser.add_argument("--gpu", type=str, default="0", help="gpu id")
    parser.add_argument("--prompt_path", default=None, type=str, help="prompt file")
    parser.add_argument("--num_prompts", default=1, type=int, help="number of prompts to calibrate")
    parser.add_argument("--sampler", default=None, type=str, help="sampler type")
    parser.add_argument("--num_sampling_steps", default=None, type=int, help="sampling steps")
    parser.add_argument("--cfg_scale", default=None, type=float, help="cfg scale")
    parser.add_argument("--precompute_text_embeds", default=None, type=str, help="path to text embeds")
    parser.add_argument("--skip_quant_weight", action="store_true", help="disable weight quantization and keep weights in fp")
    parser.add_argument("--disable_smooth_quant", action="store_true", help="disable smooth quant during AMADS calibration")
    parser.add_argument("--layer_names_file", type=str, default=None)
    parser.add_argument("--max_token_vectors_per_entry", default=4096, type=int, help="max sampled token vectors per layer/timestep")
    parser.add_argument("--token_sample_seed", default=123, type=int, help="seed for token subsampling")
    parser.add_argument("--hybrid_n_samples", default=1024, type=int, help="number of sampled tokens per batch entry")
    parser.add_argument("--hybrid_top_k", default=128, type=int, help="number of top-|x| tokens preserved in hybrid sampling")
    parser.add_argument("--quant_bits", default=4, type=int, help="activation quant bits for oracle search")
    parser.add_argument("--search_grid_start", default=0.10, type=float, help="rho search start")
    parser.add_argument("--search_grid_end", default=1.00, type=float, help="rho search end")
    parser.add_argument("--search_grid_steps", default=91, type=int, help="rho search steps for full search")
    parser.add_argument("--search_grid_batch_size", default=64, type=int, help="number of rho pairs searched per GPU batch")
    parser.add_argument("--search_mode", default="coarse_to_fine", choices=["full", "coarse_to_fine"], help="search strategy for rho grid")
    parser.add_argument("--coarse_grid_step", default=0.05, type=float, help="coarse search step size")
    parser.add_argument("--fine_grid_radius", default=0.05, type=float, help="fine search radius around coarse optimum")
    parser.add_argument("--fine_grid_step", default=0.01, type=float, help="fine search step size")
    return parser.parse_args()


def apply_amads_yaml_overrides(args):
    if args.amads_yaml is None:
        return args

    cfg = OmegaConf.load(args.amads_yaml)
    amads_cfg = cfg.get("amads", cfg.get("token_clip", cfg))

    if args.layer_names_file is None:
        args.layer_names_file = amads_cfg.get("layer_names_file", None)
    args.max_token_vectors_per_entry = int(amads_cfg.get("max_token_vectors_per_entry", args.max_token_vectors_per_entry))
    args.token_sample_seed = int(amads_cfg.get("token_sample_seed", args.token_sample_seed))
    args.hybrid_n_samples = int(amads_cfg.get("hybrid_n_samples", args.hybrid_n_samples))
    args.hybrid_top_k = int(amads_cfg.get("hybrid_top_k", args.hybrid_top_k))
    args.quant_bits = int(amads_cfg.get("quant_bits", args.quant_bits))
    args.search_grid_start = float(amads_cfg.get("search_grid_start", args.search_grid_start))
    args.search_grid_end = float(amads_cfg.get("search_grid_end", args.search_grid_end))
    args.search_grid_steps = int(amads_cfg.get("search_grid_steps", args.search_grid_steps))
    args.search_grid_batch_size = int(amads_cfg.get("search_grid_batch_size", args.search_grid_batch_size))
    args.search_mode = amads_cfg.get("search_mode", args.search_mode)
    args.coarse_grid_step = float(amads_cfg.get("coarse_grid_step", args.coarse_grid_step))
    args.fine_grid_radius = float(amads_cfg.get("fine_grid_radius", args.fine_grid_radius))
    args.fine_grid_step = float(amads_cfg.get("fine_grid_step", args.fine_grid_step))
    return args


def merge_cfg(cfg, args):
    if not hasattr(cfg, "multi_resolution"):
        cfg["multi_resolution"] = False
    cfg.model["from_pretrained"] = args.ckpt_path
    cfg.batch_size = args.batch_size
    cfg.seed = args.seed
    cfg.outdir = args.outdir
    if args.prompt_path is not None:
        cfg.prompt_path = args.prompt_path
    if args.num_sampling_steps is not None:
        cfg.scheduler["num_sampling_steps"] = args.num_sampling_steps
    if args.cfg_scale is not None:
        cfg.scheduler["cfg_scale"] = args.cfg_scale
    if args.sampler is not None:
        cfg.sampler = args.sampler
    elif not hasattr(cfg, "sampler"):
        cfg.sampler = "iddpm"
    if args.precompute_text_embeds is not None:
        cfg.precompute_text_embeds = args.precompute_text_embeds
    return cfg


def patch_scheduler_loop_compat(scheduler):
    if hasattr(scheduler, "p_sample_loop"):
        original_p_sample_loop = scheduler.p_sample_loop
        if "return_trajectory" not in inspect.signature(original_p_sample_loop).parameters:
            def wrapped_p_sample_loop(*args, **kwargs):
                kwargs.pop("return_trajectory", None)
                return original_p_sample_loop(*args, **kwargs)
            scheduler.p_sample_loop = wrapped_p_sample_loop

    if hasattr(scheduler, "ddim_sample_loop"):
        original_ddim_sample_loop = scheduler.ddim_sample_loop
        if "return_trajectory" not in inspect.signature(original_ddim_sample_loop).parameters:
            def wrapped_ddim_sample_loop(*args, **kwargs):
                kwargs.pop("return_trajectory", None)
                return original_ddim_sample_loop(*args, **kwargs)
            scheduler.ddim_sample_loop = wrapped_ddim_sample_loop


def resolve_fp_layer_list(quant_cfg):
    fp_path = quant_cfg.get("part_fp_list", None)
    if fp_path is None or not os.path.exists(fp_path):
        return []
    with open(fp_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def build_stack(cfg, args):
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
        enable_sequence_parallelism=False,
    )
    if cfg.get("precompute_text_embeds", None) is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder

    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    quant_cfg = OmegaConf.load(args.ptq_config)
    wq_params = quant_cfg.quant.weight.quantizer
    aq_params = quant_cfg.quant.activation.quantizer
    use_weight_quant = False if args.skip_quant_weight else (True if wq_params else False)
    qnn = QuantModel(
        model=model,
        weight_quant_params=wq_params if use_weight_quant else None,
        act_quant_params=aq_params,
    )
    qnn.cuda()
    qnn.eval()
    qnn.cfg_split = quant_cfg.get("cfg_split", False)
    qnn.set_quant_state(use_weight_quant, False)
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
    qnn.set_token_clipping(enabled=False, clip_config=None)

    fp_layer_list = resolve_fp_layer_list(quant_cfg)
    if fp_layer_list:
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=fp_layer_list,
            quant_level="per_layer",
            weight_quant=False,
            act_quant=False,
            prefix="",
        )

    qnn.set_quant_init_done("weight")
    qnn.set_quant_init_done("activation")

    if args.quant_ckpt:
        load_quant_params(qnn, args.quant_ckpt)

    enable_smooth_quant = bool(aq_params.get("smooth_quant", {}).get("enable", False)) and (not args.disable_smooth_quant)
    if enable_smooth_quant:
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        if fp_layer_list:
            qnn.set_layer_smooth_quant(
                model=qnn,
                module_name_list=fp_layer_list,
                smooth_quant=False,
                smooth_quant_running_stat=False,
            )

    qnn.cuda()
    qnn.to(dtype)

    model_args = {}
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["precompute_text_embeds"] = torch.load(cfg.precompute_text_embeds)

    return {
        "device": device,
        "dtype": dtype,
        "scheduler": scheduler,
        "vae": vae,
        "qnn": qnn,
        "text_encoder": text_encoder,
        "latent_size": latent_size,
        "model_args": model_args,
        "quant_cfg": quant_cfg,
    }


def resolve_target_layers(layer_names_file):
    with open(layer_names_file, "r") as f:
        return [line.strip() for line in f if line.strip()]


def hybrid_token_subsample(x, n_samples=1024, top_k=128):
    if x is None or x.ndim != 3:
        return None
    batch, num_tokens, channels = x.shape
    if num_tokens <= n_samples:
        return x

    keep_top_k = min(max(int(top_k), 0), num_tokens, int(n_samples))
    bg_k = min(max(int(n_samples) - keep_top_k, 0), max(num_tokens - keep_top_k, 0))

    token_max_abs = x.abs().amax(dim=-1)
    if keep_top_k > 0:
        topk_idx = torch.topk(token_max_abs, k=keep_top_k, dim=1, largest=True, sorted=False).indices
    else:
        topk_idx = torch.empty((batch, 0), device=x.device, dtype=torch.long)

    if bg_k > 0:
        rand_score = torch.rand((batch, num_tokens), device=x.device, dtype=torch.float32)
        if keep_top_k > 0:
            rand_score.scatter_(1, topk_idx, -1.0)
        rand_idx = torch.topk(rand_score, k=bg_k, dim=1, largest=True, sorted=False).indices
        final_idx = torch.cat([topk_idx, rand_idx], dim=1)
    else:
        final_idx = topk_idx

    batch_idx = torch.arange(batch, device=x.device).unsqueeze(-1)
    sampled = x[batch_idx, final_idx, :]
    if sampled.shape[1] < n_samples:
        pad_idx = final_idx[:, :1].expand(-1, n_samples - sampled.shape[1])
        pad = x[batch_idx, pad_idx, :]
        sampled = torch.cat([sampled, pad], dim=1)
    return sampled[:, :n_samples, :].contiguous()


def simulate_tokenwise_asymmetric_quant(x, bits):
    q_min, q_max = 0, 2 ** bits - 1
    x_min = x.amin(dim=-1, keepdim=True)
    x_max = x.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min) / float(q_max - q_min)
    scale = torch.clamp(scale, min=1e-7)
    zero_point = torch.clamp(torch.round(-x_min / scale), q_min, q_max)
    x_q = torch.clamp(torch.round(x / scale + zero_point), q_min, q_max)
    return (x_q - zero_point) * scale


def maybe_apply_smooth_quant(module, x):
    if x is None or not getattr(module, "smooth_quant", False):
        return x
    if getattr(module, "smooth_quant_running_stat", False):
        return x

    if not hasattr(module, "timerange"):
        cur_timerange_id = 0
    else:
        cur_timerange_id = find_interval(module.timerange, int(getattr(module, "cur_timestep_id", 0)))
    if cur_timerange_id is None:
        return x

    act_scale = getattr(module.act_quantizer, "act_scale", None)
    if act_scale is None or act_scale[cur_timerange_id] is None:
        return x

    cur_act_scale = act_scale[cur_timerange_id]
    if cur_act_scale is None or float(cur_act_scale.abs().mean().item()) == 0.0:
        return x

    if isinstance(module.smooth_quant_alpha, (list, ListConfig)):
        alpha = module.smooth_quant_alpha[cur_timerange_id]
    else:
        alpha = module.smooth_quant_alpha
    alpha = float(alpha)

    x_dtype = x.dtype
    weight_absmax = module.weight.abs().amax(dim=0).to(device=x.device, dtype=torch.float32).clamp_min(1e-6)
    act_absmax = cur_act_scale.to(device=x.device, dtype=torch.float32).reshape(-1).clamp_min(1e-6)
    channel_wise_scale = act_absmax.pow(alpha) / weight_absmax.pow(1.0 - alpha)
    channel_wise_scale = channel_wise_scale.clamp_min(1e-6)
    channel_wise_scale = channel_wise_scale.reshape([1] * (x.dim() - 1) + [-1]).to(dtype=x_dtype)
    return x / channel_wise_scale


class StreamingAMADSAccumulator:
    def __init__(
        self,
        target_layers,
        max_token_vectors_per_entry,
        hybrid_n_samples,
        hybrid_top_k,
        quant_bits,
        rho_l_grid,
        rho_u_grid,
        search_grid_batch_size,
        search_device,
    ):
        self.target_layers = set(target_layers)
        self.max_token_vectors_per_entry = int(max_token_vectors_per_entry)
        self.hybrid_n_samples = int(hybrid_n_samples)
        self.hybrid_top_k = int(hybrid_top_k)
        self.quant_bits = int(quant_bits)
        self.search_grid_batch_size = int(search_grid_batch_size)
        self.search_device = search_device

        rho_l_tensor = torch.as_tensor(rho_l_grid, device=search_device, dtype=torch.float32)
        rho_u_tensor = torch.as_tensor(rho_u_grid, device=search_device, dtype=torch.float32)
        grid_l, grid_u = torch.meshgrid(rho_l_tensor, rho_u_tensor, indexing="ij")
        self.rho_l_pairs = grid_l.reshape(-1)
        self.rho_u_pairs = grid_u.reshape(-1)
        self.num_pairs = int(self.rho_l_pairs.numel())
        self.state = {}

    def _ensure_state(self, layer_name, timestep):
        key = (layer_name, int(timestep))
        if key not in self.state:
            self.state[key] = {
                "sse_pairs": torch.zeros(self.num_pairs, device=self.search_device, dtype=torch.float64),
                "sse_no_clip": torch.zeros(1, device=self.search_device, dtype=torch.float64),
                "elem_count": torch.zeros(1, device=self.search_device, dtype=torch.int64),
                "vector_count": torch.zeros(1, device=self.search_device, dtype=torch.int64),
                "num_seen_vectors": 0,
            }
        return self.state[key]

    def _apply_search(self, x_flat, state):
        if x_flat is None or x_flat.numel() == 0:
            return
        q_min, q_max = 0, 2 ** self.quant_bits - 1
        x_flat = torch.nan_to_num(x_flat.float(), nan=0.0, posinf=0.0, neginf=0.0)
        mu = x_flat.mean(dim=-1, keepdim=True)
        x_max = x_flat.amax(dim=-1, keepdim=True)
        x_min = x_flat.amin(dim=-1, keepdim=True)
        x_ref = x_flat.unsqueeze(0)

        no_clip_dq = simulate_tokenwise_asymmetric_quant(x_flat, self.quant_bits)
        state["sse_no_clip"] += ((no_clip_dq - x_flat) ** 2).sum().to(torch.float64)
        state["elem_count"] += int(x_flat.numel())
        state["vector_count"] += int(x_flat.shape[0])

        for pair_start in range(0, self.num_pairs, self.search_grid_batch_size):
            pair_end = min(pair_start + self.search_grid_batch_size, self.num_pairs)
            cur_rho_l = self.rho_l_pairs[pair_start:pair_end].view(-1, 1, 1)
            cur_rho_u = self.rho_u_pairs[pair_start:pair_end].view(-1, 1, 1)
            c_u = mu.unsqueeze(0) + cur_rho_u * (x_max.unsqueeze(0) - mu.unsqueeze(0))
            c_l = mu.unsqueeze(0) + cur_rho_l * (x_min.unsqueeze(0) - mu.unsqueeze(0))
            x_clipped = torch.clamp(x_ref, min=c_l, max=c_u)
            clip_min = x_clipped.amin(dim=-1, keepdim=True)
            clip_max = x_clipped.amax(dim=-1, keepdim=True)
            scale = (clip_max - clip_min) / float(q_max - q_min)
            scale = torch.clamp(scale, min=1e-7)
            zero_point = torch.clamp(torch.round(-clip_min / scale), q_min, q_max)
            x_q = torch.clamp(torch.round(x_clipped / scale + zero_point), q_min, q_max)
            x_dq = (x_q - zero_point) * scale
            sse_pairs = ((x_dq - x_ref) ** 2).sum(dim=(1, 2)).to(torch.float64)
            state["sse_pairs"][pair_start:pair_end] += sse_pairs

    def make_pre_hook(self, layer_name):
        def hook(module, inputs):
            if layer_name not in self.target_layers or not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x) or x.ndim != 3:
                return
            timestep = int(getattr(module, "cur_timestep_id", 0))
            state = self._ensure_state(layer_name, timestep)
            if state["num_seen_vectors"] >= self.max_token_vectors_per_entry:
                return

            x = maybe_apply_smooth_quant(module, x.detach().to(device=self.search_device, dtype=torch.float32))
            x_sub = hybrid_token_subsample(x, n_samples=self.hybrid_n_samples, top_k=self.hybrid_top_k)
            if x_sub is None or x_sub.numel() == 0:
                return
            x_flat = x_sub.reshape(-1, x_sub.shape[-1])
            remaining = self.max_token_vectors_per_entry - state["num_seen_vectors"]
            if x_flat.shape[0] > remaining:
                x_flat = x_flat[:remaining]
            state["num_seen_vectors"] += int(x_flat.shape[0])
            self._apply_search(x_flat, state)
        return hook

    def export_results(self):
        layer_results = {}
        summary_rows = []
        for (layer_name, timestep), state in sorted(self.state.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            elem_count = max(int(state["elem_count"].item()), 1)
            if int(state["vector_count"].item()) <= 0:
                continue
            best_idx = int(torch.argmin(state["sse_pairs"]).item())
            best_rho_l = float(self.rho_l_pairs[best_idx].item())
            best_rho_u = float(self.rho_u_pairs[best_idx].item())
            no_clip_mse = float((state["sse_no_clip"] / elem_count).item())
            best_mse = float((state["sse_pairs"][best_idx] / elem_count).item())
            improve_abs = no_clip_mse - best_mse
            improve_ratio = (improve_abs / no_clip_mse) if no_clip_mse > 0 else 0.0
            if layer_name not in layer_results:
                layer_results[layer_name] = {"lookup": {}}
            layer_results[layer_name]["lookup"][int(timestep)] = {
                "rho_l": best_rho_l,
                "rho_u": best_rho_u,
                "mse_no_clip": no_clip_mse,
                "best_mse": best_mse,
                "improve_abs": improve_abs,
                "improve_ratio": improve_ratio,
                "num_token_vectors": int(state["vector_count"].item()),
                "num_seen_vectors": int(state["num_seen_vectors"]),
            }
            summary_rows.append(
                {
                    "layer_name": layer_name,
                    "timestep": int(timestep),
                    "rho_l": best_rho_l,
                    "rho_u": best_rho_u,
                    "mse_no_clip": no_clip_mse,
                    "best_mse": best_mse,
                    "improve_abs": improve_abs,
                    "improve_ratio": improve_ratio,
                    "num_token_vectors": int(state["vector_count"].item()),
                    "num_seen_vectors": int(state["num_seen_vectors"]),
                }
            )
        return layer_results, summary_rows


class FineStreamingAMADSAccumulator(StreamingAMADSAccumulator):
    def __init__(
        self,
        target_layers,
        max_token_vectors_per_entry,
        hybrid_n_samples,
        hybrid_top_k,
        quant_bits,
        coarse_results,
        fine_grid_radius,
        fine_grid_step,
        search_grid_start,
        search_grid_end,
        search_grid_batch_size,
        search_device,
    ):
        self.coarse_results = coarse_results
        self.fine_grid_radius = float(fine_grid_radius)
        self.fine_grid_step = float(fine_grid_step)
        self.search_grid_start = float(search_grid_start)
        self.search_grid_end = float(search_grid_end)
        self.delta_axis = torch.arange(
            -self.fine_grid_radius,
            self.fine_grid_radius + 1e-8,
            self.fine_grid_step,
            device=search_device,
            dtype=torch.float32,
        )
        delta_l_grid, delta_u_grid = torch.meshgrid(self.delta_axis, self.delta_axis, indexing="ij")
        self.delta_l_pairs = delta_l_grid.reshape(-1)
        self.delta_u_pairs = delta_u_grid.reshape(-1)
        super().__init__(
            target_layers=target_layers,
            max_token_vectors_per_entry=max_token_vectors_per_entry,
            hybrid_n_samples=hybrid_n_samples,
            hybrid_top_k=hybrid_top_k,
            quant_bits=quant_bits,
            rho_l_grid=[0.0],
            rho_u_grid=[0.0],
            search_grid_batch_size=search_grid_batch_size,
            search_device=search_device,
        )
        self.num_pairs = int(self.delta_l_pairs.numel())
        self.state = {}

    def _ensure_state(self, layer_name, timestep):
        key = (layer_name, int(timestep))
        if key not in self.state:
            self.state[key] = {
                "sse_pairs": torch.zeros(self.num_pairs, device=self.search_device, dtype=torch.float64),
                "sse_no_clip": torch.zeros(1, device=self.search_device, dtype=torch.float64),
                "elem_count": torch.zeros(1, device=self.search_device, dtype=torch.int64),
                "vector_count": torch.zeros(1, device=self.search_device, dtype=torch.int64),
                "num_seen_vectors": 0,
            }
        return self.state[key]

    def _apply_search(self, x_flat, state, coarse_rho_l, coarse_rho_u):
        if x_flat is None or x_flat.numel() == 0:
            return
        q_min, q_max = 0, 2 ** self.quant_bits - 1
        x_flat = torch.nan_to_num(x_flat.float(), nan=0.0, posinf=0.0, neginf=0.0)
        mu = x_flat.mean(dim=-1, keepdim=True)
        x_max = x_flat.amax(dim=-1, keepdim=True)
        x_min = x_flat.amin(dim=-1, keepdim=True)
        x_ref = x_flat.unsqueeze(0)

        no_clip_dq = simulate_tokenwise_asymmetric_quant(x_flat, self.quant_bits)
        state["sse_no_clip"] += ((no_clip_dq - x_flat) ** 2).sum().to(torch.float64)
        state["elem_count"] += int(x_flat.numel())
        state["vector_count"] += int(x_flat.shape[0])

        rho_l_pairs = torch.clamp(coarse_rho_l + self.delta_l_pairs, min=self.search_grid_start, max=self.search_grid_end)
        rho_u_pairs = torch.clamp(coarse_rho_u + self.delta_u_pairs, min=self.search_grid_start, max=self.search_grid_end)
        for pair_start in range(0, self.num_pairs, self.search_grid_batch_size):
            pair_end = min(pair_start + self.search_grid_batch_size, self.num_pairs)
            cur_rho_l = rho_l_pairs[pair_start:pair_end].view(-1, 1, 1)
            cur_rho_u = rho_u_pairs[pair_start:pair_end].view(-1, 1, 1)
            c_u = mu.unsqueeze(0) + cur_rho_u * (x_max.unsqueeze(0) - mu.unsqueeze(0))
            c_l = mu.unsqueeze(0) + cur_rho_l * (x_min.unsqueeze(0) - mu.unsqueeze(0))
            x_clipped = torch.clamp(x_ref, min=c_l, max=c_u)
            clip_min = x_clipped.amin(dim=-1, keepdim=True)
            clip_max = x_clipped.amax(dim=-1, keepdim=True)
            scale = (clip_max - clip_min) / float(q_max - q_min)
            scale = torch.clamp(scale, min=1e-7)
            zero_point = torch.clamp(torch.round(-clip_min / scale), q_min, q_max)
            x_q = torch.clamp(torch.round(x_clipped / scale + zero_point), q_min, q_max)
            x_dq = (x_q - zero_point) * scale
            sse_pairs = ((x_dq - x_ref) ** 2).sum(dim=(1, 2)).to(torch.float64)
            state["sse_pairs"][pair_start:pair_end] += sse_pairs

    def make_pre_hook(self, layer_name):
        def hook(module, inputs):
            if layer_name not in self.target_layers or not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x) or x.ndim != 3:
                return
            timestep = int(getattr(module, "cur_timestep_id", 0))
            coarse_entry = self.coarse_results.get(layer_name, {}).get("lookup", {}).get(int(timestep))
            if coarse_entry is None:
                return
            state = self._ensure_state(layer_name, timestep)
            if state["num_seen_vectors"] >= self.max_token_vectors_per_entry:
                return
            x = maybe_apply_smooth_quant(module, x.detach().to(device=self.search_device, dtype=torch.float32))
            x_sub = hybrid_token_subsample(x, n_samples=self.hybrid_n_samples, top_k=self.hybrid_top_k)
            if x_sub is None or x_sub.numel() == 0:
                return
            x_flat = x_sub.reshape(-1, x_sub.shape[-1])
            remaining = self.max_token_vectors_per_entry - state["num_seen_vectors"]
            if x_flat.shape[0] > remaining:
                x_flat = x_flat[:remaining]
            state["num_seen_vectors"] += int(x_flat.shape[0])
            self._apply_search(
                x_flat,
                state,
                coarse_rho_l=float(coarse_entry["rho_l"]),
                coarse_rho_u=float(coarse_entry["rho_u"]),
            )
        return hook

    def export_results(self):
        layer_results = {}
        summary_rows = []
        for (layer_name, timestep), state in sorted(self.state.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            coarse_entry = self.coarse_results.get(layer_name, {}).get("lookup", {}).get(int(timestep))
            if coarse_entry is None or int(state["vector_count"].item()) <= 0:
                continue
            elem_count = max(int(state["elem_count"].item()), 1)
            best_idx = int(torch.argmin(state["sse_pairs"]).item())
            best_rho_l = float(torch.clamp(
                torch.tensor(float(coarse_entry["rho_l"]), device=self.search_device) + self.delta_l_pairs[best_idx],
                min=self.search_grid_start,
                max=self.search_grid_end,
            ).item())
            best_rho_u = float(torch.clamp(
                torch.tensor(float(coarse_entry["rho_u"]), device=self.search_device) + self.delta_u_pairs[best_idx],
                min=self.search_grid_start,
                max=self.search_grid_end,
            ).item())
            no_clip_mse = float((state["sse_no_clip"] / elem_count).item())
            best_mse = float((state["sse_pairs"][best_idx] / elem_count).item())
            improve_abs = no_clip_mse - best_mse
            improve_ratio = (improve_abs / no_clip_mse) if no_clip_mse > 0 else 0.0
            if layer_name not in layer_results:
                layer_results[layer_name] = {"lookup": {}}
            layer_results[layer_name]["lookup"][int(timestep)] = {
                "rho_l": best_rho_l,
                "rho_u": best_rho_u,
                "mse_no_clip": no_clip_mse,
                "best_mse": best_mse,
                "improve_abs": improve_abs,
                "improve_ratio": improve_ratio,
                "num_token_vectors": int(state["vector_count"].item()),
                "num_seen_vectors": int(state["num_seen_vectors"]),
            }
            summary_rows.append(
                {
                    "layer_name": layer_name,
                    "timestep": int(timestep),
                    "rho_l": best_rho_l,
                    "rho_u": best_rho_u,
                    "mse_no_clip": no_clip_mse,
                    "best_mse": best_mse,
                    "improve_abs": improve_abs,
                    "improve_ratio": improve_ratio,
                    "num_token_vectors": int(state["vector_count"].item()),
                    "num_seen_vectors": int(state["num_seen_vectors"]),
                }
            )
        return layer_results, summary_rows


def run_sampling(cfg, stack, args, collector):
    prompts = load_prompts(cfg.prompt_path)[: args.num_prompts]

    handles = []
    for module in stack["qnn"].model.modules():
        if isinstance(module, QuantLayer) and module.module_name in collector.target_layers:
            handles.append(module.register_forward_pre_hook(collector.make_pre_hook(module.module_name)))

    try:
        for i in range(0, len(prompts), cfg.batch_size):
            batch_prompts = prompts[i: i + cfg.batch_size]
            if cfg.get("precompute_text_embeds", None) is not None:
                stack["model_args"]["batch_ids"] = torch.arange(i, i + len(batch_prompts), dtype=torch.long)

            sample_kwargs = dict(
                model=stack["qnn"],
                text_encoder=stack["text_encoder"],
                sampler_type=cfg.sampler,
                z_size=(stack["vae"].out_channels, *stack["latent_size"]),
                prompts=batch_prompts,
                device=stack["device"],
                additional_args=stack["model_args"],
            )
            if "return_trajectory" in inspect.signature(stack["scheduler"].sample).parameters:
                sample_kwargs["return_trajectory"] = False
            stack["scheduler"].sample(**sample_kwargs)
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    args = parse_args()
    args = apply_amads_yaml_overrides(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(args.outdir, exist_ok=True)

    cfg = Config.fromfile(args.config)
    cfg = merge_cfg(cfg, args)
    stack = build_stack(cfg, args)
    patch_scheduler_loop_compat(stack["scheduler"])

    target_layers = resolve_target_layers(args.layer_names_file)
    search_device = torch.device(stack["device"])
    if args.search_mode == "coarse_to_fine":
        coarse_grid = np.arange(
            args.search_grid_start,
            args.search_grid_end + 1e-8,
            args.coarse_grid_step,
            dtype=np.float32,
        )
        coarse_collector = StreamingAMADSAccumulator(
            target_layers=target_layers,
            max_token_vectors_per_entry=args.max_token_vectors_per_entry,
            hybrid_n_samples=args.hybrid_n_samples,
            hybrid_top_k=args.hybrid_top_k,
            quant_bits=args.quant_bits,
            rho_l_grid=coarse_grid,
            rho_u_grid=coarse_grid,
            search_grid_batch_size=args.search_grid_batch_size,
            search_device=search_device,
        )
        run_sampling(cfg, stack, args, coarse_collector)
        coarse_layers, _ = coarse_collector.export_results()

        fine_collector = FineStreamingAMADSAccumulator(
            target_layers=target_layers,
            max_token_vectors_per_entry=args.max_token_vectors_per_entry,
            hybrid_n_samples=args.hybrid_n_samples,
            hybrid_top_k=args.hybrid_top_k,
            quant_bits=args.quant_bits,
            coarse_results=coarse_layers,
            fine_grid_radius=args.fine_grid_radius,
            fine_grid_step=args.fine_grid_step,
            search_grid_start=args.search_grid_start,
            search_grid_end=args.search_grid_end,
            search_grid_batch_size=args.search_grid_batch_size,
            search_device=search_device,
        )
        run_sampling(cfg, stack, args, fine_collector)
        clip_layers, summary_rows = fine_collector.export_results()
    else:
        full_grid = np.linspace(args.search_grid_start, args.search_grid_end, args.search_grid_steps, dtype=np.float32)
        collector = StreamingAMADSAccumulator(
            target_layers=target_layers,
            max_token_vectors_per_entry=args.max_token_vectors_per_entry,
            hybrid_n_samples=args.hybrid_n_samples,
            hybrid_top_k=args.hybrid_top_k,
            quant_bits=args.quant_bits,
            rho_l_grid=full_grid,
            rho_u_grid=full_grid,
            search_grid_batch_size=args.search_grid_batch_size,
            search_device=search_device,
        )
        run_sampling(cfg, stack, args, collector)
        clip_layers, summary_rows = collector.export_results()

    payload = {
        "meta": {
            "algorithm": "AMADS",
            "quant_bits": args.quant_bits,
            "search_grid_start": args.search_grid_start,
            "search_grid_end": args.search_grid_end,
            "search_grid_steps": args.search_grid_steps,
            "search_grid_batch_size": args.search_grid_batch_size,
            "search_mode": args.search_mode,
            "coarse_grid_step": args.coarse_grid_step,
            "fine_grid_radius": args.fine_grid_radius,
            "fine_grid_step": args.fine_grid_step,
            "num_prompts": args.num_prompts,
            "max_token_vectors_per_entry": args.max_token_vectors_per_entry,
            "hybrid_n_samples": args.hybrid_n_samples,
            "hybrid_top_k": args.hybrid_top_k,
            "search_device": str(search_device),
            "smooth_quant_enabled_during_calibration": bool(
                stack["quant_cfg"].quant.activation.quantizer.get("smooth_quant", {}).get("enable", False)
            ) and (not args.disable_smooth_quant),
        },
        "layers": clip_layers,
    }

    pt_path = os.path.join(args.outdir, "token_clip_config.pt")
    csv_path = os.path.join(args.outdir, "token_clip_summary.csv")
    legacy_amads_pt_path = os.path.join(args.outdir, "amads_clip_config.pt")
    legacy_amads_csv_path = os.path.join(args.outdir, "amads_summary.csv")
    torch.save(payload, pt_path)
    torch.save(payload, legacy_amads_pt_path)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "layer_name",
                "timestep",
                "rho_l",
                "rho_u",
                "mse_no_clip",
                "best_mse",
                "improve_abs",
                "improve_ratio",
                "num_token_vectors",
                "num_seen_vectors",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(legacy_amads_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "layer_name",
                "timestep",
                "rho_l",
                "rho_u",
                "mse_no_clip",
                "best_mse",
                "improve_abs",
                "improve_ratio",
                "num_token_vectors",
                "num_seen_vectors",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"saved_clip_config: {pt_path}")
    print(f"saved_summary_csv: {csv_path}")
