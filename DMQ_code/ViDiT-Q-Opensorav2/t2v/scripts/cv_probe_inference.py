import csv
import json
import os

import numpy as np
import torch
from mmengine.runner import set_random_seed

from opensora.datasets import save_sample
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import parse_configs
from opensora.utils.misc import to_torch_dtype


class DivergenceProbe:
    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.reset()

    def reset(self):
        self.cached_activations = {i: None for i in range(self.num_blocks)}
        self.cv_records = {i: [] for i in range(self.num_blocks)}

    def measure(self, activation, block_idx):
        current = activation[:1].detach().to(torch.float32).cpu()
        previous = self.cached_activations[block_idx]
        if previous is None:
            self.cached_activations[block_idx] = current
            return

        diff = torch.abs(current - previous)
        token_diff = diff.mean(dim=-1)
        mean_val = token_diff.mean().item()
        std_val = token_diff.std().item()
        cv = std_val / (mean_val + 1e-6)

        self.cv_records[block_idx].append(cv)
        self.cached_activations[block_idx] = current

    def get_avg_cvs(self):
        avg_cvs = []
        for block_idx in range(self.num_blocks):
            records = self.cv_records[block_idx]
            avg_cvs.append(float(np.mean(records)) if records else 0.0)
        return avg_cvs

    def get_serializable_records(self):
        return {str(block_idx): [float(v) for v in values] for block_idx, values in self.cv_records.items()}

    def plot_and_save(self, plt, save_path, title_suffix=""):
        avg_cvs = self.get_avg_cvs()
        blocks = list(range(self.num_blocks))

        plt.figure(figsize=(10, 6))
        plt.plot(blocks, avg_cvs, marker="o", linestyle="-", color="b", linewidth=2)
        plt.title(f"Layer-wise Temporal Divergence CV ({title_suffix})", fontsize=14)
        plt.xlabel("DiT Block Index", fontsize=12)
        plt.ylabel("Coefficient of Variation (CV = Std / Mean)", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.xticks(blocks)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def get_plt(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib.pyplot as plt

    return plt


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


def attach_probe_hooks(model, probe):
    handles = []

    for block_idx, block in enumerate(model.blocks):
        def pre_hook(_module, inputs, block_idx=block_idx):
            activation = inputs[0]
            if activation.ndim == 3:
                probe.measure(activation, block_idx=block_idx)

        handles.append(block.register_forward_pre_hook(pre_hook))

    return handles


def save_json(path, payload):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    cfg = parse_configs(training=False)
    if cfg.batch_size != 1:
        raise ValueError("CV probe inference expects --batch_size 1.")

    prompts = load_prompts(cfg.prompt_path)
    device, dtype, scheduler, vae, model, text_encoder, latent_size, model_args_template = build_runtime(cfg)
    probe = DivergenceProbe(num_blocks=len(model.blocks))

    out_root = os.path.join(cfg.outdir, "cv_probe")
    os.makedirs(out_root, exist_ok=True)
    plt = get_plt(os.path.join(out_root, "mpl_cache"))
    hook_handles = attach_probe_hooks(model, probe)

    aggregate_rows = []

    for sample_idx, prompt in enumerate(prompts):
        probe.reset()
        model_args = dict(model_args_template)
        if cfg.get("precompute_text_embeds", None) is not None:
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
        samples = vae.decode(samples.to(dtype))
        sample = samples[0]

        sample_dir = os.path.join(out_root, f"sample_{sample_idx}")
        os.makedirs(sample_dir, exist_ok=True)
        save_sample(sample, fps=cfg.fps, save_path=os.path.join(sample_dir, "generated"))

        avg_cvs = probe.get_avg_cvs()
        probe.plot_and_save(
            plt,
            save_path=os.path.join(sample_dir, "cv_layer_distribution.png"),
            title_suffix=f"sample_{sample_idx}",
        )
        save_json(
            os.path.join(sample_dir, "cv_records.json"),
            {
                "sample_idx": sample_idx,
                "prompt": prompt,
                "avg_cvs": avg_cvs,
                "cv_records": probe.get_serializable_records(),
            },
        )

        row = {"sample_idx": sample_idx, "prompt": prompt}
        for block_idx, value in enumerate(avg_cvs):
            row[f"block_{block_idx}_cv"] = value
        aggregate_rows.append(row)

    for handle in hook_handles:
        handle.remove()

    mean_cv_per_block = []
    for block_idx in range(len(model.blocks)):
        values = [row[f"block_{block_idx}_cv"] for row in aggregate_rows]
        mean_cv_per_block.append(float(np.mean(values)))

    plt.figure(figsize=(10, 6))
    blocks = list(range(len(model.blocks)))
    plt.plot(blocks, mean_cv_per_block, marker="o", linestyle="-", color="r", linewidth=2)
    plt.title("Mean Layer-wise Temporal Divergence CV Across Prompts", fontsize=14)
    plt.xlabel("DiT Block Index", fontsize=12)
    plt.ylabel("Coefficient of Variation (CV = Std / Mean)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xticks(blocks)
    plt.tight_layout()
    plt.savefig(os.path.join(out_root, "mean_cv_across_prompts.png"), dpi=300)
    plt.close()

    save_json(
        os.path.join(out_root, "aggregate_cv_metrics.json"),
        {
            "prompt_path": cfg.prompt_path,
            "num_prompts": len(prompts),
            "mean_cv_per_block": mean_cv_per_block,
            "samples": aggregate_rows,
        },
    )

    csv_headers = ["sample_idx", "prompt"] + [f"block_{block_idx}_cv" for block_idx in range(len(model.blocks))]
    with open(os.path.join(out_root, "aggregate_cv_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        for row in aggregate_rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
