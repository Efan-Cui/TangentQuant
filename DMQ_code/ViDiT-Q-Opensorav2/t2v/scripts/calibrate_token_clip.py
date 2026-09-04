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
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.runner import set_random_seed
from omegaconf import OmegaConf

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.misc import to_torch_dtype

from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_layer import QuantLayer
from qdiff.utils import load_quant_params


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines()]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="inference config file path")
    parser.add_argument("--ptq_config", type=str, required=True, help="quant config path")
    parser.add_argument("--token_clip_yaml", type=str, default=None, help="token clip yaml config path")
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
    parser.add_argument("--layer_names_file", type=str, default=None)
    parser.add_argument("--max_token_vectors_per_entry", default=2048, type=int, help="max sampled token vectors per layer/timestep")
    parser.add_argument("--token_sample_seed", default=123, type=int, help="seed for token subsampling")
    parser.add_argument("--quant_bits", default=4, type=int, help="activation quant bits for oracle search")
    parser.add_argument("--search_grid_start", default=0.50, type=float, help="rho search start")
    parser.add_argument("--search_grid_end", default=1.00, type=float, help="rho search end")
    parser.add_argument("--search_grid_steps", default=51, type=int, help="rho search steps")
    parser.add_argument("--search_grid_batch_size", default=1024, type=int, help="number of rho pairs searched per GPU batch")
    parser.add_argument("--token_chunk_size", default=64, type=int, help="number of token indices processed together during streaming search")
    parser.add_argument("--search_mode", default="coarse_to_fine", choices=["full", "coarse_to_fine"], help="search strategy for rho grid")
    parser.add_argument("--coarse_grid_step", default=0.05, type=float, help="coarse search step size")
    parser.add_argument("--fine_grid_radius", default=0.05, type=float, help="fine search radius around coarse optimum")
    parser.add_argument("--fine_grid_step", default=0.01, type=float, help="fine search step size")
    return parser.parse_args()


def apply_token_clip_yaml_overrides(args):
    if args.token_clip_yaml is None:
        return args

    clip_cfg = OmegaConf.load(args.token_clip_yaml)
    clip_cfg = clip_cfg.get("token_clip", clip_cfg)

    if args.layer_names_file is None:
        args.layer_names_file = clip_cfg.get("layer_names_file", None)
    args.max_token_vectors_per_entry = int(clip_cfg.get("max_token_vectors_per_entry", args.max_token_vectors_per_entry))
    args.token_sample_seed = int(clip_cfg.get("token_sample_seed", args.token_sample_seed))
    args.quant_bits = int(clip_cfg.get("quant_bits", args.quant_bits))
    args.search_grid_start = float(clip_cfg.get("search_grid_start", args.search_grid_start))
    args.search_grid_end = float(clip_cfg.get("search_grid_end", args.search_grid_end))
    args.search_grid_steps = int(clip_cfg.get("search_grid_steps", args.search_grid_steps))
    args.search_grid_batch_size = int(clip_cfg.get("search_grid_batch_size", args.search_grid_batch_size))
    args.token_chunk_size = int(clip_cfg.get("token_chunk_size", args.token_chunk_size))
    args.search_mode = clip_cfg.get("search_mode", args.search_mode)
    args.coarse_grid_step = float(clip_cfg.get("coarse_grid_step", args.coarse_grid_step))
    args.fine_grid_radius = float(clip_cfg.get("fine_grid_radius", args.fine_grid_radius))
    args.fine_grid_step = float(clip_cfg.get("fine_grid_step", args.fine_grid_step))
    if args.layer_names_file is None:
        args.layer_names_file = os.path.join(T2V_ROOT, "layer_names.txt")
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
    qnn.set_quant_init_done("weight")
    qnn.set_quant_init_done("activation")

    if args.quant_ckpt:
        load_quant_params(qnn, args.quant_ckpt)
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
    }


class StreamingClipAccumulator:
    def __init__(self, target_layers, quant_bits, search_grid, search_grid_batch_size, token_chunk_size, search_device):
        self.target_layers = set(target_layers)
        self.quant_bits = quant_bits
        self.search_grid = torch.as_tensor(search_grid, device=search_device, dtype=torch.float32)
        self.search_grid_batch_size = search_grid_batch_size
        self.token_chunk_size = token_chunk_size
        self.search_device = search_device
        rho_l_grid, rho_u_grid = torch.meshgrid(self.search_grid, self.search_grid, indexing="ij")
        self.rho_l_pairs = rho_l_grid.reshape(-1)
        self.rho_u_pairs = rho_u_grid.reshape(-1)
        self.num_pairs = int(self.rho_l_pairs.numel())
        self.state = {}

    def _ensure_state(self, layer_name, timestep, num_tokens):
        key = (layer_name, int(timestep))
        if key not in self.state:
            self.state[key] = {
                "sse_pairs": torch.zeros((num_tokens, self.num_pairs), dtype=torch.float64),
                "sse_no_clip": torch.zeros(num_tokens, dtype=torch.float64),
                "elem_count": torch.zeros(num_tokens, dtype=torch.int64),
                "vector_count": torch.zeros(num_tokens, dtype=torch.int64),
            }
        return self.state[key]

    def make_pre_hook(self, layer_name):
        def hook(module, inputs):
            if layer_name not in self.target_layers:
                return
            x = inputs[0]
            if not torch.is_tensor(x) or x.ndim != 3:
                return
            t = int(getattr(module, "cur_timestep_id", 0))
            x = x.detach().to(device=self.search_device, dtype=torch.float32)
            batch_size, num_tokens, num_channels = x.shape
            state = self._ensure_state(layer_name, t, num_tokens)
            elem_count = batch_size * num_channels

            for token_start in range(0, num_tokens, self.token_chunk_size):
                token_end = min(token_start + self.token_chunk_size, num_tokens)
                x_chunk = x[:, token_start:token_end, :].permute(1, 0, 2).contiguous()
                x_ref = x_chunk.unsqueeze(0)
                mu = x_chunk.mean(dim=-1, keepdim=True).unsqueeze(0)
                x_max = x_chunk.max(dim=-1, keepdim=True)[0].unsqueeze(0)
                x_min = x_chunk.min(dim=-1, keepdim=True)[0].unsqueeze(0)

                no_clip_dq = simulate_tokenwise_asymmetric_quant(x_chunk, self.quant_bits)
                sse_no_clip = ((no_clip_dq - x_chunk) ** 2).sum(dim=(1, 2)).cpu().to(torch.float64)
                state["sse_no_clip"][token_start:token_end] += sse_no_clip
                state["elem_count"][token_start:token_end] += elem_count
                state["vector_count"][token_start:token_end] += batch_size

                for pair_start in range(0, self.num_pairs, self.search_grid_batch_size):
                    pair_end = min(pair_start + self.search_grid_batch_size, self.num_pairs)
                    cur_rho_l = self.rho_l_pairs[pair_start:pair_end].view(-1, 1, 1, 1)
                    cur_rho_u = self.rho_u_pairs[pair_start:pair_end].view(-1, 1, 1, 1)
                    c_u = mu + cur_rho_u * (x_max - mu)
                    c_l = mu + cur_rho_l * (x_min - mu)
                    x_clipped = torch.clamp(x_ref, min=c_l, max=c_u)
                    x_dq = simulate_tokenwise_asymmetric_quant(x_clipped, self.quant_bits)
                    sse_pairs = ((x_dq - x_ref) ** 2).sum(dim=(2, 3)).transpose(0, 1).cpu().to(torch.float64)
                    state["sse_pairs"][token_start:token_end, pair_start:pair_end] += sse_pairs
        return hook

    def export_results(self):
        layer_results = defaultdict(lambda: {"lookup": {}})
        summary_rows = []

        for (layer_name, timestep), state in sorted(self.state.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            sse_pairs = state["sse_pairs"]
            elem_count = state["elem_count"].clamp_min(1).to(torch.float64)
            best_idx = torch.argmin(sse_pairs, dim=1)
            token_indices = torch.arange(sse_pairs.shape[0], dtype=torch.long)
            best_sse = sse_pairs[token_indices, best_idx]
            best_rho_l = self.rho_l_pairs[best_idx.to(self.search_device)].cpu().to(torch.float64)
            best_rho_u = self.rho_u_pairs[best_idx.to(self.search_device)].cpu().to(torch.float64)

            mse_no_clip = state["sse_no_clip"] / elem_count
            best_mse = best_sse / elem_count
            improve_abs = mse_no_clip - best_mse
            improve_ratio = torch.where(mse_no_clip > 0, improve_abs / mse_no_clip, torch.zeros_like(improve_abs))

            layer_results[layer_name]["lookup"][int(timestep)] = {
                "rho_l_by_token": best_rho_l.tolist(),
                "rho_u_by_token": best_rho_u.tolist(),
                "mse_no_clip_by_token": mse_no_clip.tolist(),
                "best_mse_by_token": best_mse.tolist(),
                "improve_abs_by_token": improve_abs.tolist(),
                "improve_ratio_by_token": improve_ratio.tolist(),
                "num_token_vectors_by_token": state["vector_count"].tolist(),
            }

            for token_index in range(sse_pairs.shape[0]):
                summary_rows.append(
                    {
                        "layer_name": layer_name,
                        "timestep": int(timestep),
                        "token_index": int(token_index),
                        "rho_l": float(best_rho_l[token_index].item()),
                        "rho_u": float(best_rho_u[token_index].item()),
                        "mse_no_clip": float(mse_no_clip[token_index].item()),
                        "best_mse": float(best_mse[token_index].item()),
                        "improve_abs": float(improve_abs[token_index].item()),
                        "improve_ratio": float(improve_ratio[token_index].item()),
                        "num_token_vectors": int(state["vector_count"][token_index].item()),
                    }
                )

        return layer_results, summary_rows


class FineStreamingClipAccumulator:
    def __init__(self, target_layers, quant_bits, coarse_results, search_grid_batch_size, token_chunk_size, search_device, search_grid_start, search_grid_end, fine_grid_radius, fine_grid_step):
        self.target_layers = set(target_layers)
        self.quant_bits = quant_bits
        self.coarse_results = coarse_results
        self.search_grid_batch_size = search_grid_batch_size
        self.token_chunk_size = token_chunk_size
        self.search_device = search_device
        self.search_grid_start = float(search_grid_start)
        self.search_grid_end = float(search_grid_end)
        self.fine_grid_radius = float(fine_grid_radius)
        self.fine_grid_step = float(fine_grid_step)
        self.delta_axis = torch.arange(
            -self.fine_grid_radius,
            self.fine_grid_radius + 1e-8,
            self.fine_grid_step,
            device=self.search_device,
            dtype=torch.float32,
        )
        delta_l_grid, delta_u_grid = torch.meshgrid(self.delta_axis, self.delta_axis, indexing="ij")
        self.delta_l_pairs = delta_l_grid.reshape(-1)
        self.delta_u_pairs = delta_u_grid.reshape(-1)
        self.num_pairs = int(self.delta_l_pairs.numel())
        self.state = {}

    def _ensure_state(self, layer_name, timestep, num_tokens):
        key = (layer_name, int(timestep))
        if key not in self.state:
            self.state[key] = {
                "sse_pairs": torch.zeros((num_tokens, self.num_pairs), dtype=torch.float64),
                "sse_no_clip": torch.zeros(num_tokens, dtype=torch.float64),
                "elem_count": torch.zeros(num_tokens, dtype=torch.int64),
                "vector_count": torch.zeros(num_tokens, dtype=torch.int64),
            }
        return self.state[key]

    def make_pre_hook(self, layer_name):
        def hook(module, inputs):
            if layer_name not in self.target_layers:
                return
            x = inputs[0]
            if not torch.is_tensor(x) or x.ndim != 3:
                return
            timestep = int(getattr(module, "cur_timestep_id", 0))
            x = x.detach().to(device=self.search_device, dtype=torch.float32)
            batch_size, num_tokens, num_channels = x.shape
            state = self._ensure_state(layer_name, timestep, num_tokens)
            coarse_entry = self.coarse_results[layer_name]["lookup"][int(timestep)]
            coarse_rho_l_all = torch.as_tensor(coarse_entry["rho_l_by_token"], device=self.search_device, dtype=torch.float32)
            coarse_rho_u_all = torch.as_tensor(coarse_entry["rho_u_by_token"], device=self.search_device, dtype=torch.float32)
            elem_count = batch_size * num_channels

            for token_start in range(0, num_tokens, self.token_chunk_size):
                token_end = min(token_start + self.token_chunk_size, num_tokens)
                x_chunk = x[:, token_start:token_end, :].permute(1, 0, 2).contiguous()
                x_ref = x_chunk.unsqueeze(0)
                mu = x_chunk.mean(dim=-1, keepdim=True).unsqueeze(0)
                x_max = x_chunk.max(dim=-1, keepdim=True)[0].unsqueeze(0)
                x_min = x_chunk.min(dim=-1, keepdim=True)[0].unsqueeze(0)

                no_clip_dq = simulate_tokenwise_asymmetric_quant(x_chunk, self.quant_bits)
                sse_no_clip = ((no_clip_dq - x_chunk) ** 2).sum(dim=(1, 2)).cpu().to(torch.float64)
                state["sse_no_clip"][token_start:token_end] += sse_no_clip
                state["elem_count"][token_start:token_end] += elem_count
                state["vector_count"][token_start:token_end] += batch_size

                coarse_rho_l = coarse_rho_l_all[token_start:token_end].view(-1, 1)
                coarse_rho_u = coarse_rho_u_all[token_start:token_end].view(-1, 1)
                rho_l_pairs = torch.clamp(coarse_rho_l + self.delta_l_pairs.view(1, -1), min=self.search_grid_start, max=self.search_grid_end)
                rho_u_pairs = torch.clamp(coarse_rho_u + self.delta_u_pairs.view(1, -1), min=self.search_grid_start, max=self.search_grid_end)

                for pair_start in range(0, self.num_pairs, self.search_grid_batch_size):
                    pair_end = min(pair_start + self.search_grid_batch_size, self.num_pairs)
                    cur_rho_l = rho_l_pairs[:, pair_start:pair_end].transpose(0, 1).unsqueeze(-1).unsqueeze(-1)
                    cur_rho_u = rho_u_pairs[:, pair_start:pair_end].transpose(0, 1).unsqueeze(-1).unsqueeze(-1)
                    c_u = mu + cur_rho_u * (x_max - mu)
                    c_l = mu + cur_rho_l * (x_min - mu)
                    x_clipped = torch.clamp(x_ref, min=c_l, max=c_u)
                    x_dq = simulate_tokenwise_asymmetric_quant(x_clipped, self.quant_bits)
                    sse_pairs = ((x_dq - x_ref) ** 2).sum(dim=(2, 3)).transpose(0, 1).cpu().to(torch.float64)
                    state["sse_pairs"][token_start:token_end, pair_start:pair_end] += sse_pairs

        return hook

    def export_results(self):
        layer_results = defaultdict(lambda: {"lookup": {}})
        summary_rows = []

        for (layer_name, timestep), state in sorted(self.state.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            sse_pairs = state["sse_pairs"]
            elem_count = state["elem_count"].clamp_min(1).to(torch.float64)
            best_idx = torch.argmin(sse_pairs, dim=1)
            token_indices = torch.arange(sse_pairs.shape[0], dtype=torch.long)
            coarse_entry = self.coarse_results[layer_name]["lookup"][int(timestep)]
            coarse_rho_l = torch.as_tensor(coarse_entry["rho_l_by_token"], device=self.search_device, dtype=torch.float32)
            coarse_rho_u = torch.as_tensor(coarse_entry["rho_u_by_token"], device=self.search_device, dtype=torch.float32)
            best_rho_l = torch.clamp(coarse_rho_l + self.delta_l_pairs[best_idx.to(self.search_device)], min=self.search_grid_start, max=self.search_grid_end).cpu().to(torch.float64)
            best_rho_u = torch.clamp(coarse_rho_u + self.delta_u_pairs[best_idx.to(self.search_device)], min=self.search_grid_start, max=self.search_grid_end).cpu().to(torch.float64)
            best_sse = sse_pairs[token_indices, best_idx]
            mse_no_clip = state["sse_no_clip"] / elem_count
            best_mse = best_sse / elem_count
            improve_abs = mse_no_clip - best_mse
            improve_ratio = torch.where(mse_no_clip > 0, improve_abs / mse_no_clip, torch.zeros_like(improve_abs))

            layer_results[layer_name]["lookup"][int(timestep)] = {
                "rho_l_by_token": best_rho_l.tolist(),
                "rho_u_by_token": best_rho_u.tolist(),
                "mse_no_clip_by_token": mse_no_clip.tolist(),
                "best_mse_by_token": best_mse.tolist(),
                "improve_abs_by_token": improve_abs.tolist(),
                "improve_ratio_by_token": improve_ratio.tolist(),
                "num_token_vectors_by_token": state["vector_count"].tolist(),
            }

            for token_index in range(sse_pairs.shape[0]):
                summary_rows.append(
                    {
                        "layer_name": layer_name,
                        "timestep": int(timestep),
                        "token_index": int(token_index),
                        "rho_l": float(best_rho_l[token_index].item()),
                        "rho_u": float(best_rho_u[token_index].item()),
                        "mse_no_clip": float(mse_no_clip[token_index].item()),
                        "best_mse": float(best_mse[token_index].item()),
                        "improve_abs": float(improve_abs[token_index].item()),
                        "improve_ratio": float(improve_ratio[token_index].item()),
                        "num_token_vectors": int(state["vector_count"][token_index].item()),
                    }
                )

        return layer_results, summary_rows


def resolve_target_layers(layer_names_file):
    with open(layer_names_file, "r") as f:
        return [line.strip() for line in f if line.strip()]


def simulate_tokenwise_asymmetric_quant(x, bits):
    q_min, q_max = 0, 2 ** bits - 1
    x_min = x.min(dim=-1, keepdim=True)[0]
    x_max = x.max(dim=-1, keepdim=True)[0]
    scale = (x_max - x_min) / float(q_max - q_min)
    scale = torch.clamp(scale, min=1e-7)
    zero_point = torch.clamp(torch.round(-x_min / scale), q_min, q_max)
    x_q = torch.clamp(torch.round(x / scale + zero_point), q_min, q_max)
    return (x_q - zero_point) * scale


def run_sampling(cfg, stack, args, collector):
    prompts = load_prompts(cfg.prompt_path)[: args.num_prompts]

    handles = []
    for module in stack["qnn"].model.modules():
        if isinstance(module, QuantLayer) and module.module_name in collector.target_layers:
            handles.append(module.register_forward_pre_hook(collector.make_pre_hook(module.module_name)))

    try:
        for i in range(0, len(prompts), cfg.batch_size):
            batch_prompts = prompts[i : i + cfg.batch_size]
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
    args = apply_token_clip_yaml_overrides(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(args.outdir, exist_ok=True)

    cfg = Config.fromfile(args.config)
    cfg = merge_cfg(cfg, args)
    stack = build_stack(cfg, args)
    patch_scheduler_loop_compat(stack["scheduler"])

    target_layers = resolve_target_layers(args.layer_names_file)
    search_device = torch.device(stack["device"])
    if args.search_mode == "coarse_to_fine":
        coarse_grid = np.arange(args.search_grid_start, args.search_grid_end + 1e-8, args.coarse_grid_step, dtype=np.float32)
        coarse_collector = StreamingClipAccumulator(
            target_layers=target_layers,
            quant_bits=args.quant_bits,
            search_grid=coarse_grid,
            search_grid_batch_size=args.search_grid_batch_size,
            token_chunk_size=args.token_chunk_size,
            search_device=search_device,
        )
        run_sampling(cfg, stack, args, coarse_collector)
        coarse_layers, _ = coarse_collector.export_results()

        fine_collector = FineStreamingClipAccumulator(
            target_layers=target_layers,
            quant_bits=args.quant_bits,
            coarse_results=coarse_layers,
            search_grid_batch_size=args.search_grid_batch_size,
            token_chunk_size=args.token_chunk_size,
            search_device=search_device,
            search_grid_start=args.search_grid_start,
            search_grid_end=args.search_grid_end,
            fine_grid_radius=args.fine_grid_radius,
            fine_grid_step=args.fine_grid_step,
        )
        run_sampling(cfg, stack, args, fine_collector)
        clip_layers, summary_rows = fine_collector.export_results()
    else:
        search_grid = np.linspace(args.search_grid_start, args.search_grid_end, args.search_grid_steps)
        collector = StreamingClipAccumulator(
            target_layers=target_layers,
            quant_bits=args.quant_bits,
            search_grid=search_grid,
            search_grid_batch_size=args.search_grid_batch_size,
            token_chunk_size=args.token_chunk_size,
            search_device=search_device,
        )
        run_sampling(cfg, stack, args, collector)
        clip_layers, summary_rows = collector.export_results()

    payload = {
        "meta": {
            "quant_bits": args.quant_bits,
            "search_grid_start": args.search_grid_start,
            "search_grid_end": args.search_grid_end,
            "search_grid_steps": args.search_grid_steps,
            "search_grid_batch_size": args.search_grid_batch_size,
            "token_chunk_size": args.token_chunk_size,
            "search_mode": args.search_mode,
            "coarse_grid_step": args.coarse_grid_step,
            "fine_grid_radius": args.fine_grid_radius,
            "fine_grid_step": args.fine_grid_step,
            "num_prompts": args.num_prompts,
            "max_token_vectors_per_entry": args.max_token_vectors_per_entry,
            "search_device": str(search_device),
        },
        "layers": clip_layers,
    }

    pt_path = os.path.join(args.outdir, "token_clip_config.pt")
    csv_path = os.path.join(args.outdir, "token_clip_summary.csv")
    torch.save(payload, pt_path)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["layer_name", "timestep", "token_index", "rho_l", "rho_u", "mse_no_clip", "best_mse", "improve_abs", "improve_ratio", "num_token_vectors"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"saved_clip_config: {pt_path}")
    print(f"saved_summary_csv: {csv_path}")
