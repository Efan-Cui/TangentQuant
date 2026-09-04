"""Decode final DDIM videos from already completed observation tensors."""

import argparse
import csv
import glob
import os
import sys

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
T2V_ROOT = os.path.join(REPO_ROOT, "t2v")
if T2V_ROOT not in sys.path:
    sys.path.insert(0, T2V_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(description="Recover videos without rerunning the DiT sampler.")
    parser.add_argument("config")
    parser.add_argument("--observation_dir", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--vae_micro_batch_size", type=int, default=1)
    return parser.parse_args()


def main():
    from mmengine.config import Config
    from opensora.datasets import save_sample
    from opensora.registry import MODELS, SCHEDULERS, build_module

    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for VAE decoding")
    torch.cuda.set_device(int(str(args.gpu).split(",")[0]))
    device = "cuda"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    cfg = Config.fromfile(args.config)
    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    vae = build_module(cfg.vae, MODELS).to(device, dtype).eval()
    if hasattr(vae, "micro_batch_size"):
        vae.micro_batch_size = args.vae_micro_batch_size

    tensor_dir = os.path.join(args.observation_dir, "tensors")
    artifact_paths = sorted(glob.glob(os.path.join(tensor_dir, "sample_*.pt")))
    if not artifact_paths:
        raise RuntimeError(f"No sample_*.pt files found under {tensor_dir}")
    video_dir = os.path.join(args.observation_dir, "generated_videos")
    os.makedirs(video_dir, exist_ok=True)

    rows = []
    final_step = int(scheduler.num_timesteps) - 1
    for artifact_path in artifact_paths:
        artifact = torch.load(artifact_path, map_location="cpu")
        steps = list(map(int, artifact["step_indices"]))
        if final_step not in steps:
            raise RuntimeError(f"{artifact_path} does not contain denoising step {final_step}")
        step_idx = steps.index(final_step)
        x_t = artifact["model_input"][step_idx].unsqueeze(0).to(device=device, dtype=dtype)
        epsilon = artifact["epsilon"][step_idx].unsqueeze(0).to(device=device, dtype=dtype)
        timestep = torch.zeros(1, device=device, dtype=torch.long)
        with torch.no_grad():
            final_latent = scheduler._predict_xstart_from_eps(x_t=x_t, t=timestep, eps=epsilon)
            # Scheduler coefficient buffers are FP32 and promote the recovered
            # latent; cast it back to the VAE parameter dtype before decoding.
            final_latent = final_latent.to(dtype=dtype)
            video = vae.decode(final_latent)[0]
        prompt_id = int(artifact["prompt_id"])
        video_path = os.path.join(video_dir, f"sample_{prompt_id:05d}")
        save_sample(video, fps=cfg.fps, save_path=video_path)
        del x_t, epsilon, final_latent, video
        torch.cuda.empty_cache()
        rows.append(
            {
                "prompt_id": prompt_id,
                "prompt_text": artifact.get("prompt_text", ""),
                "motion_group": artifact.get("motion_group", "unknown"),
                "seed": artifact.get("seed", ""),
                "bit": artifact.get("bit", "FP"),
                "artifact_path": artifact_path,
                "video_path": video_path,
            }
        )

    with open(os.path.join(args.observation_dir, "artifacts_index.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recovered {len(rows)} videos in {video_dir}")


if __name__ == "__main__":
    main()
