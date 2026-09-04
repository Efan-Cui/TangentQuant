import argparse
import fnmatch
import json
import logging
import os
import sys
from collections import OrderedDict
from functools import partial

import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.runner import set_random_seed

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.schedulers.iddpm import forward_with_cfg as iddpm_forward_with_cfg
from opensora.utils.misc import to_torch_dtype


DEFAULT_CONFIG = "./t2v/configs/quant/opensora/16x512x512_20steps.py"
DEFAULT_CKPT = "/home/cuiyifan/data_hw/Model_space/split_ckpt/OpenSora-v1-HQ-16x512x512-split.pth"
DEFAULT_PRECOMPUTE = "./t2v/utils_files/text_embeds.pth"
DEFAULT_PROMPTS = "./t2v/assets/texts/t2v_samples_10.txt"
DEFAULT_TARGET_LAYERS = [
    "blocks.0.attn.v",
    "blocks.0.attn_temp.v",
    "blocks.14.attn.v",
    "blocks.14.attn_temp.v",
    "blocks.27.attn.v",
    "blocks.27.attn_temp.v",
    "blocks.27.mlp.fc1",
]


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


class FeatureDivergenceCollector:
    def __init__(self, target_layers, logger):
        self.target_layers = list(target_layers)
        self.logger = logger
        self.current_timestep = None
        self.step_order = []
        self.step_fingerprints = {layer: OrderedDict() for layer in self.target_layers}
        self._cur_sum = {layer: None for layer in self.target_layers}
        self._cur_count = {layer: 0 for layer in self.target_layers}

    def set_timestep(self, timestep):
        timestep = int(timestep)
        if self.current_timestep is not None and timestep != self.current_timestep:
            self._flush_current_step()
        if timestep not in self.step_order:
            self.step_order.append(timestep)
        self.current_timestep = timestep

    def clear_timestep(self):
        return

    def _flush_current_step(self):
        if self.current_timestep is None:
            return
        for layer in self.target_layers:
            if self._cur_sum[layer] is None or self._cur_count[layer] == 0:
                continue
            fingerprint = (self._cur_sum[layer] / self._cur_count[layer]).detach().cpu()
            self.step_fingerprints[layer][self.current_timestep] = fingerprint
            self._cur_sum[layer] = None
            self._cur_count[layer] = 0

    def hook_fn(self, layer_name):
        def _hook(module, inputs, output):
            if self.current_timestep is None:
                return
            if not inputs or inputs[0] is None:
                return
            x = inputs[0].detach().float()
            if x.dim() < 3:
                x = x.reshape(x.shape[0], -1, x.shape[-1])
            else:
                x = x.reshape(-1, x.shape[-2], x.shape[-1])
            fingerprint = x.mean(dim=1).mean(dim=0)
            if self._cur_sum[layer_name] is None:
                self._cur_sum[layer_name] = fingerprint
            else:
                self._cur_sum[layer_name] += fingerprint
            self._cur_count[layer_name] += 1
        return _hook

    def finalize(self):
        self._flush_current_step()
        all_rows = OrderedDict()
        for layer in self.target_layers:
            rows = []
            prev_fp = None
            for idx, timestep in enumerate(self.step_order):
                if timestep not in self.step_fingerprints[layer]:
                    continue
                fp = self.step_fingerprints[layer][timestep]
                divergence = float("inf") if prev_fp is None else float(F.mse_loss(fp, prev_fp).item())
                rows.append({
                    "step_idx": idx,
                    "raw_timestep": int(timestep),
                    "feature_divergence": divergence,
                })
                prev_fp = fp
            all_rows[layer] = rows
        return all_rows


def resolve_modules(model, target_layers):
    name_to_module = dict(model.named_modules())
    resolved = OrderedDict()
    for pattern in target_layers:
        if pattern in name_to_module:
            resolved[pattern] = name_to_module[pattern]
            continue
        matches = sorted([name for name in name_to_module if fnmatch.fnmatchcase(name, pattern)])
        for name in matches:
            resolved[name] = name_to_module[name]
    if not resolved:
        available = [name for name in name_to_module.keys() if "attn" in name][:30]
        raise ValueError(f"No layers resolved from {target_layers}. Example layers: {available}")
    return resolved


def build_model_args(cfg, device, dtype):
    model_args = {}
    if cfg.get("multi_resolution", False):
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    return model_args


@torch.no_grad()
def sample_with_probe(scheduler, model, text_encoder, prompts, device, z_size, collector, additional_args=None):
    n = len(prompts)
    z = torch.randn(n, *z_size, device=device)
    z = torch.cat([z, z], 0)

    if additional_args is not None and "precompute_text_embeds" in additional_args:
        choose_idx = additional_args["batch_ids"]
        model_args = additional_args["precompute_text_embeds"].copy()
        text_embeds_shape = model_args["y"].shape
        model_args["y"] = model_args["y"][choose_idx, :].permute([1, 0, 2, 3, 4]).reshape(
            [len(choose_idx) * text_embeds_shape[1], text_embeds_shape[2], text_embeds_shape[3], text_embeds_shape[4]]
        )
        model_args["mask"] = model_args["mask"][choose_idx, :]
    else:
        model_args = text_encoder.encode(prompts)
        y_null = text_encoder.null(n)
        model_args["y"] = torch.cat([model_args["y"], y_null], 0)

    if additional_args is not None:
        additional_args_ = additional_args.copy()
        for key in ["precompute_text_embeds", "batch_ids"]:
            additional_args_.pop(key, None)
        model_args.update(additional_args_)

    def wrapped_forward(wrapped_model, x, timestep, y, cfg_scale, return_trajectory=False, **kwargs):
        timestep_int = int(timestep[0].item()) if torch.is_tensor(timestep) else int(timestep)
        collector.set_timestep(timestep_int)
        out = iddpm_forward_with_cfg(
            wrapped_model,
            x,
            timestep,
            y,
            cfg_scale=cfg_scale,
            return_trajectory=return_trajectory,
            **kwargs,
        )
        collector.clear_timestep()
        return out

    forward = partial(wrapped_forward, model, cfg_scale=scheduler.cfg_scale, return_trajectory=False)
    return scheduler.ddim_sample_loop(
        forward,
        z.shape,
        z,
        clip_denoised=False,
        model_kwargs=model_args,
        progress=True,
        device=device,
    )


def parse_target_layers(value):
    if not value:
        return list(DEFAULT_TARGET_LAYERS)
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Probe feature divergence on full-precision video generation.")
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG)
    parser.add_argument("--ckpt_path", default=DEFAULT_CKPT)
    parser.add_argument("--prompt_path", default=DEFAULT_PROMPTS)
    parser.add_argument("--precompute_text_embeds", default=DEFAULT_PRECOMPUTE)
    parser.add_argument("--target_layers", default=",".join(DEFAULT_TARGET_LAYERS))
    parser.add_argument("--num_prompts", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--outdir", default="/home/cuiyifan/data_hw/Exp_data/ViDIT-Q/logs/feature_divergence_fp")
    return parser.parse_args()


def main():
    args = parse_args()
    target_layers = parse_target_layers(args.target_layers)

    cfg = Config.fromfile(args.config)
    cfg.ckpt_path = args.ckpt_path
    cfg.model.from_pretrained = args.ckpt_path
    cfg.prompt_path = args.prompt_path
    cfg.batch_size = args.batch_size
    cfg.seed = args.seed
    cfg.gpu = str(args.gpu)
    cfg.outdir = args.outdir
    cfg.precompute_text_embeds = args.precompute_text_embeds

    os.makedirs(cfg.outdir, exist_ok=True)
    log_path = os.path.join(cfg.outdir, "probe_feature_divergence.log")
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("Conducting Command: %s", " ".join(sys.argv))
    logger.info("Target layers: %s", target_layers)

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    prompts = load_prompts(cfg.prompt_path)[: args.num_prompts]
    logger.info("Use %d prompt(s) from %s", len(prompts), cfg.prompt_path)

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
    text_encoder = None

    model = model.to(device, dtype).eval()
    vae = vae.to(device, dtype).eval()

    resolved_modules = resolve_modules(model, target_layers)
    collector = FeatureDivergenceCollector(list(resolved_modules.keys()), logger)
    handles = [module.register_forward_hook(collector.hook_fn(name)) for name, module in resolved_modules.items()]

    model_args = build_model_args(cfg, device, dtype)
    model_args["precompute_text_embeds"] = torch.load(args.precompute_text_embeds)

    try:
        for start in range(0, len(prompts), cfg.batch_size):
            batch_prompts = prompts[start : start + cfg.batch_size]
            model_args["batch_ids"] = torch.arange(start, start + len(batch_prompts))
            _ = sample_with_probe(
                scheduler=scheduler,
                model=model,
                text_encoder=text_encoder,
                prompts=batch_prompts,
                device=device,
                z_size=(vae.out_channels, *latent_size),
                collector=collector,
                additional_args=model_args,
            )
    finally:
        for handle in handles:
            handle.remove()

    all_rows = collector.finalize()
    if not all_rows:
        raise RuntimeError("No divergence rows collected.")

    json_path = os.path.join(cfg.outdir, "feature_divergence.json")
    with open(json_path, "w") as f:
        json.dump(all_rows, f, indent=2)

    for layer_name, rows in all_rows.items():
        print("=" * 72)
        print(f"Target layer: {layer_name}")
        print("step_idx\traw_timestep\tD_t")
        for row in rows:
            value = "inf" if row["feature_divergence"] == float("inf") else f"{row['feature_divergence']:.8e}"
            print(f"{row['step_idx']:02d}\t{row['raw_timestep']:4d}\t{value}")
    print("=" * 72)
    print(f"Saved json: {json_path}")


if __name__ == "__main__":
    main()
