import argparse
import json
import os
from functools import wraps

import torch
from mmengine.config import Config
from mmengine.runner import set_random_seed

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.misc import to_torch_dtype


DEFAULT_CONFIG = "./t2v/configs/opensora/inference/16x512x512.py"
DEFAULT_CKPT = "/home/cuiyifan/data_hw/Model_space/split_ckpt/OpenSora-v1-HQ-16x512x512-split.pth"
DEFAULT_PRECOMPUTE = "./t2v/utils_files/text_embeds.pth"
DEFAULT_PROMPTS = "./t2v/assets/texts/residual_quant_exp1_prompts.txt"


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def build_runtime(cfg, device, dtype):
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
    if cfg.get("multi_resolution", False):
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["precompute_text_embeds"] = torch.load(cfg.precompute_text_embeds)

    return scheduler, vae, model, text_encoder, latent_size, model_args


def install_timestep_tracker(model):
    state = {"current_timestep": None}
    original_forward = model.forward

    @wraps(original_forward)
    def wrapped_forward(x, timestep, y, **kwargs):
        state["current_timestep"] = int(timestep[0].item())
        return original_forward(x, timestep, y, **kwargs)

    model.forward = wrapped_forward
    return state


class ActivationCaptureManager:
    def __init__(self, model, tracker_state, target_block_indices, target_timesteps, outdir, prompt_texts):
        self.model = model
        self.tracker_state = tracker_state
        self.target_block_indices = list(target_block_indices)
        self.target_timesteps = {int(v) for v in target_timesteps}
        self.outdir = outdir
        self.prompt_texts = prompt_texts
        self.handles = []
        self.current_prompt_index = None
        self.records = []
        self._saved_keys = set()

    def set_prompt_index(self, prompt_index):
        self.current_prompt_index = int(prompt_index)

    def _hook(self, block_index):
        def pre_hook(_module, inputs):
            timestep = self.tracker_state["current_timestep"]
            if timestep is None or timestep not in self.target_timesteps:
                return
            if self.current_prompt_index is None:
                return
            if not inputs or inputs[0] is None:
                return

            x = inputs[0]
            if x.ndim != 3:
                return

            batch_size = max(x.shape[0] // 2, 1)
            capture = x[:batch_size].detach().to(torch.float32).cpu()
            capture = capture.reshape(batch_size, self.model.num_temporal, self.model.num_spatial, capture.shape[-1])

            save_key = (self.current_prompt_index, timestep, block_index)
            if save_key in self._saved_keys:
                return

            save_dir = os.path.join(self.outdir, "activations", f"prompt_{self.current_prompt_index:03d}")
            os.makedirs(save_dir, exist_ok=True)
            save_name = f"block_{block_index:02d}_t_{timestep:04d}.pt"
            save_path = os.path.join(save_dir, save_name)
            torch.save(
                {
                    "activation": capture,
                    "prompt_index": self.current_prompt_index,
                    "prompt": self.prompt_texts[self.current_prompt_index],
                    "block_index": block_index,
                    "timestep": timestep,
                    "num_temporal": self.model.num_temporal,
                    "num_spatial": self.model.num_spatial,
                    "hidden_size": capture.shape[-1],
                },
                save_path,
            )
            self.records.append(
                {
                    "prompt_index": self.current_prompt_index,
                    "prompt": self.prompt_texts[self.current_prompt_index],
                    "block_index": block_index,
                    "timestep": timestep,
                    "path": save_path,
                    "shape": list(capture.shape),
                }
            )
            self._saved_keys.add(save_key)

        return pre_hook

    def attach(self):
        for block_index in self.target_block_indices:
            self.handles.append(self.model.blocks[block_index].register_forward_pre_hook(self._hook(block_index)))

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def parse_int_list(value):
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def resolve_block_indices(model, block_spec):
    if block_spec == "auto":
        depth = len(model.blocks)
        indices = sorted({0, depth // 2, depth - 1})
        return indices
    indices = parse_int_list(block_spec)
    max_index = len(model.blocks) - 1
    for idx in indices:
        if idx < 0 or idx > max_index:
            raise ValueError(f"Invalid block index {idx}. Valid range is [0, {max_index}].")
    return sorted(set(indices))


def parse_args():
    parser = argparse.ArgumentParser(description="Capture Open-Sora block input activations for residual quantization study.")
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG)
    parser.add_argument("--ckpt_path", default=DEFAULT_CKPT)
    parser.add_argument("--prompt_path", default=DEFAULT_PROMPTS)
    parser.add_argument("--precompute_text_embeds", default=DEFAULT_PRECOMPUTE)
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--outdir", default="./logs/residual_quant_exp1_capture")
    parser.add_argument("--target_blocks", default="auto", help="Comma-separated block indices or 'auto'.")
    parser.add_argument("--target_timesteps", default="auto", help="Comma-separated raw diffusion timesteps or 'auto'.")
    parser.add_argument("--sampler", default="ddim")
    parser.add_argument("--num_sampling_steps", type=int, default=None)
    return parser.parse_args()


def resolve_target_timesteps(scheduler, timestep_spec):
    ordered_raw_timesteps = [int(scheduler.timestep_map[idx]) for idx in range(len(scheduler.timestep_map) - 1, -1, -1)]
    if timestep_spec == "auto":
        picks = sorted({0, len(ordered_raw_timesteps) // 2, max(len(ordered_raw_timesteps) - 5, 0), len(ordered_raw_timesteps) - 1})
        return [ordered_raw_timesteps[idx] for idx in picks]

    requested = set(parse_int_list(timestep_spec))
    available = set(ordered_raw_timesteps)
    missing = sorted(requested - available)
    if missing:
        raise ValueError(
            "Requested raw timesteps are not visited by the current scheduler. "
            f"Missing: {missing}. Available examples: {ordered_raw_timesteps}"
        )
    return sorted(requested, reverse=True)


@torch.no_grad()
def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    cfg.ckpt_path = args.ckpt_path
    cfg.model.from_pretrained = args.ckpt_path
    cfg.prompt_path = args.prompt_path
    cfg.batch_size = args.batch_size
    cfg.seed = args.seed
    cfg.gpu = str(args.gpu)
    cfg.outdir = args.outdir
    cfg.precompute_text_embeds = args.precompute_text_embeds
    cfg.sampler = args.sampler
    if args.num_sampling_steps is not None:
        cfg.scheduler.num_sampling_steps = args.num_sampling_steps

    os.makedirs(cfg.outdir, exist_ok=True)

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    prompts = load_prompts(cfg.prompt_path)[: args.num_prompts]
    scheduler, vae, model, text_encoder, latent_size, model_args_template = build_runtime(cfg, device, dtype)

    tracker_state = install_timestep_tracker(model)
    target_blocks = resolve_block_indices(model, args.target_blocks)
    target_timesteps = resolve_target_timesteps(scheduler, args.target_timesteps)
    capture_manager = ActivationCaptureManager(
        model=model,
        tracker_state=tracker_state,
        target_block_indices=target_blocks,
        target_timesteps=target_timesteps,
        outdir=cfg.outdir,
        prompt_texts=prompts,
    )
    capture_manager.attach()

    metadata = {
        "config": args.config,
        "ckpt_path": args.ckpt_path,
        "prompt_path": args.prompt_path,
        "num_prompts": len(prompts),
        "batch_size": args.batch_size,
        "target_blocks": target_blocks,
        "target_timesteps": list(target_timesteps),
        "sampler": cfg.sampler,
        "num_sampling_steps": int(cfg.scheduler.num_sampling_steps),
        "num_temporal": int(model.num_temporal),
        "num_spatial": int(model.num_spatial),
        "hidden_size": int(model.hidden_size),
        "records": [],
    }

    for prompt_index, prompt in enumerate(prompts):
        capture_manager.set_prompt_index(prompt_index)
        model_args = dict(model_args_template)
        if cfg.get("precompute_text_embeds", None) is not None:
            model_args["batch_ids"] = torch.arange(prompt_index, prompt_index + 1)
        scheduler.sample(
            model,
            text_encoder,
            sampler_type=cfg.sampler,
            z_size=(vae.out_channels, *latent_size),
            prompts=[prompt],
            device=device,
            additional_args=model_args,
        )

    capture_manager.detach()
    metadata["records"] = capture_manager.records
    with open(os.path.join(cfg.outdir, "capture_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(json.dumps({"saved_records": len(capture_manager.records), "outdir": cfg.outdir}, ensure_ascii=False))


if __name__ == "__main__":
    main()
