import argparse
import fnmatch
import json
import logging
import os
import sys
from collections import defaultdict
from collections import OrderedDict

import torch
from mmengine.config import Config
from mmengine.runner import set_random_seed
from omegaconf import OmegaConf

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.misc import to_torch_dtype

from qdiff.activation_jitter import (
    ActivationJitterObserver,
    compute_jitter_metrics,
    load_quality_scores,
    plot_results,
    save_metric_tables,
    summarize_quality_groups,
)
from qdiff.models.quant_model import QuantModel
from qdiff.utils import load_quant_params


def parse_args():
    parser = argparse.ArgumentParser(description="Activation jitter observation and intervention experiment.")
    parser.add_argument("config", help="model config file path")
    parser.add_argument("--ckpt_path", type=str, required=True, help="path to model ckpt")
    parser.add_argument("--ptq_config", type=str, required=True, help="quant config path")
    parser.add_argument("--quant_ckpt", type=str, default=None, help="quant checkpoint path")
    parser.add_argument("--outdir", type=str, required=True, help="output directory")
    parser.add_argument("--prompt_path", type=str, default="./t2v/assets/texts/t2v_samples.txt")
    parser.add_argument("--precompute_text_embeds", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_videos", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--sampler", type=str, default="ddim")
    parser.add_argument("--target_layers", type=str, required=True, help="comma-separated layer names or glob patterns")
    parser.add_argument("--observe_timesteps", type=str, default=None, help="comma-separated timesteps")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--token_sample_strategy", type=str, default="uniform", choices=["uniform", "topk"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "raw_dynamic", "scale_smooth", "zero_point_smooth", "scale_zero_point_smooth"],
    )
    parser.add_argument("--quality_scores_path", type=str, default=None)
    parser.add_argument("--save_generated_quant_ckpt", type=str, default=None)
    parser.add_argument("--skip_quant_weight", action="store_true")
    parser.add_argument("--skip_quant_act", action="store_true")
    return parser.parse_args()


def parse_csv_like_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return [item.strip() for item in str(value).split(",") if item.strip()]


def load_prompts(prompt_path):
    with open(prompt_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def resolve_modules(model, target_patterns):
    name_to_module = dict(model.named_modules())
    resolved = OrderedDict()
    for pattern in target_patterns:
        normalized = pattern[6:] if pattern.startswith("model.") else pattern
        if normalized in name_to_module:
            resolved[normalized] = name_to_module[normalized]
            continue
        for name in sorted(name_to_module.keys()):
            if fnmatch.fnmatchcase(name, normalized):
                resolved[name] = name_to_module[name]
    if not resolved:
        raise ValueError(f"No target layers resolved from: {target_patterns}")
    return resolved


class OutputHookManager:
    def __init__(self, observer, target_modules):
        self.observer = observer
        self.target_modules = target_modules
        self.handles = []

    def __enter__(self):
        for layer_name, module in self.target_modules.items():
            handle = module.register_forward_hook(self._build_hook(layer_name))
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _build_hook(self, layer_name):
        def hook(module, inputs, output):
            timestep = int(getattr(module, "cur_timestep_id", 0))
            self.observer.capture_layer_output(layer_name, timestep, output)
        return hook


class ObservedQuantWrapper(torch.nn.Module):
    def __init__(self, model, observer):
        super().__init__()
        self.model = model
        self.observer = observer

    def __getattr__(self, name):
        if name in {"model", "observer"}:
            return super().__getattr__(name)
        return getattr(self.model, name)

    def forward(self, x, t, y, **kwargs):
        timestep = int(t[0].item()) if torch.is_tensor(t) else int(t)
        self.observer.capture_hidden(timestep, x)
        return self.model(x, t, y, **kwargs)


def build_cfg(args):
    cfg = Config.fromfile(args.config)
    cfg.ckpt_path = args.ckpt_path
    cfg.model.from_pretrained = args.ckpt_path
    cfg.prompt_path = args.prompt_path
    cfg.batch_size = args.batch_size
    cfg.seed = args.seed
    cfg.gpu = str(args.gpu)
    cfg.outdir = args.outdir
    cfg.sampler = args.sampler
    cfg.precompute_text_embeds = args.precompute_text_embeds
    return cfg


def build_quant_model(cfg, args, logger):
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)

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
    if args.precompute_text_embeds is None:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)
        text_encoder.y_embedder = model.y_embedder

    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    quant_cfg = OmegaConf.load(args.ptq_config)
    wq_params = quant_cfg.quant.weight.quantizer
    aq_params = quant_cfg.quant.activation.quantizer
    use_weight_quant = not args.skip_quant_weight
    use_act_quant = not args.skip_quant_act
    smooth_quant_enabled = bool(aq_params.get("smooth_quant", {}).get("enable", False))

    qnn = QuantModel(model=model, weight_quant_params=wq_params, act_quant_params=aq_params)
    qnn.cuda().eval()
    qnn.cfg_split = quant_cfg.get("cfg_split", False)
    qnn.set_quant_state(use_weight_quant, use_act_quant)
    qnn.set_quant_init_done("activation")
    quant_ckpt_loaded = False
    if args.quant_ckpt is not None and os.path.exists(args.quant_ckpt):
        qnn.set_quant_init_done("weight")
        load_quant_params(qnn, args.quant_ckpt)
        quant_ckpt_loaded = True
    else:
        logger.info(
            "Quant checkpoint not found. Weight quant params will be initialized online during the first quantized run: %s",
            args.quant_ckpt,
        )
    if smooth_quant_enabled:
        if quant_ckpt_loaded:
            qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
            logger.info("Enable smooth quant with loaded quant checkpoint/statistics.")
        else:
            qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            logger.info("Disable smooth quant because no quant checkpoint/statistics are available for act_scale.")
    qnn.cuda().to(dtype)
    return scheduler, vae, text_encoder, qnn, latent_size, device, dtype, use_weight_quant, use_act_quant, quant_ckpt_loaded


def build_model_args(cfg, device, dtype):
    model_args = {}
    if cfg.get("multi_resolution", False):
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)
    if cfg.get("precompute_text_embeds", None) is not None:
        model_args["precompute_text_embeds"] = torch.load(cfg.precompute_text_embeds)
    return model_args


def build_suite(args):
    if args.suite == "all":
        return [
            ("raw_dynamic", "none", 1.0, 1.0),
            ("scale_smooth", "scale", args.alpha, 1.0),
            ("zero_point_smooth", "zero_point", 1.0, args.beta),
            ("scale_zero_point_smooth", "both", args.alpha, args.beta),
        ]
    mapping = {
        "raw_dynamic": ("raw_dynamic", "none", 1.0, 1.0),
        "scale_smooth": ("scale_smooth", "scale", args.alpha, 1.0),
        "zero_point_smooth": ("zero_point_smooth", "zero_point", 1.0, args.beta),
        "scale_zero_point_smooth": ("scale_zero_point_smooth", "both", args.alpha, args.beta),
    }
    return [mapping[args.suite]]


@torch.no_grad()
def run_sampling_once(
    scheduler,
    observed_model,
    text_encoder,
    prompts,
    device,
    z_size,
    additional_args,
    z_override=None,
):
    return scheduler.sample(
        observed_model,
        text_encoder,
        sampler_type=additional_args["sampler_type"],
        z_size=z_size,
        prompts=prompts,
        device=device,
        additional_args={k: v for k, v in additional_args.items() if k != "sampler_type"},
        init_noise=z_override,
    )


def aggregate_sample_summary(results):
    values_s = []
    values_z = []
    for payload in results["layers"].values():
        for row in payload["rows"]:
            values_s.append(float(row["scale_jitter_mean"]))
            values_z.append(float(row["zero_point_jitter_mean"]))
    if not values_s:
        return {"avg_scale_jitter": 0.0, "avg_zero_point_jitter": 0.0}
    return {
        "avg_scale_jitter": sum(values_s) / len(values_s),
        "avg_zero_point_jitter": sum(values_z) / len(values_z),
    }


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    log_path = os.path.join(args.outdir, "main_intervene.log")
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("Conducting Command: %s", " ".join(sys.argv))

    if args.batch_size != 1:
        logger.warning("Observation mode is most reliable with batch_size=1. Current batch_size=%s", args.batch_size)

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_random_seed(seed=args.seed)

    cfg = build_cfg(args)
    scheduler, vae, text_encoder, qnn, latent_size, device, dtype, use_weight_quant, use_act_quant, quant_ckpt_loaded = build_quant_model(cfg, args, logger)
    model_args = build_model_args(cfg, device, dtype)
    target_layers = parse_csv_like_list(args.target_layers)
    observe_timesteps = parse_csv_like_list(args.observe_timesteps)
    if observe_timesteps is not None:
        observe_timesteps = [int(v) for v in observe_timesteps]
    resolved_modules = resolve_modules(qnn.model, target_layers)
    logger.info("Resolved %d target layers", len(resolved_modules))
    for name in resolved_modules.keys():
        logger.info("Observe layer: %s", name)

    prompts = load_prompts(args.prompt_path)[: args.num_videos]
    suite = build_suite(args)
    quality_scores = load_quality_scores(args.quality_scores_path)
    suite_sample_summaries = defaultdict(list)
    generated_quant_ckpt_path = args.save_generated_quant_ckpt
    if generated_quant_ckpt_path is None:
        generated_quant_ckpt_path = os.path.join(args.outdir, "generated_quant_ckpt.pth")
    generated_quant_ckpt_saved = False

    for sample_idx, prompt in enumerate(prompts):
        prompt_dir = os.path.join(args.outdir, f"sample_{sample_idx:04d}")
        os.makedirs(prompt_dir, exist_ok=True)
        logger.info("Run sample %d | prompt=%s", sample_idx, prompt)

        z = torch.randn(args.batch_size, vae.out_channels, *latent_size, device=device, dtype=dtype)
        if "precompute_text_embeds" in model_args:
            model_args["batch_ids"] = torch.arange(sample_idx, sample_idx + args.batch_size)
        common_kwargs = dict(model_args)
        common_kwargs["sampler_type"] = cfg.sampler

        fp_observer = ActivationJitterObserver(
            target_layers=list(resolved_modules.keys()),
            observe_timesteps=observe_timesteps,
            max_tokens=args.max_tokens,
            token_sample_strategy=args.token_sample_strategy,
            seed=args.seed,
        )
        fp_observer.start_run("fp")
        qnn.set_quant_state(False, False)
        qnn.set_activation_jitter_observer(fp_observer)
        qnn.set_dynamic_activation_smoothing("none", alpha=1.0, beta=1.0)
        qnn.reset_dynamic_activation_runtime_state()
        with OutputHookManager(fp_observer, resolved_modules):
            _ = run_sampling_once(
                scheduler=scheduler,
                observed_model=ObservedQuantWrapper(qnn, fp_observer),
                text_encoder=text_encoder,
                prompts=[prompt],
                device=device,
                z_size=(vae.out_channels, *latent_size),
                additional_args=common_kwargs,
                z_override=z,
            )
        qnn.set_activation_jitter_observer(None)
        fp_run = fp_observer.finalize_run("fp")

        for variant_name, smoothing_mode, alpha, beta in suite:
            variant_dir = os.path.join(prompt_dir, variant_name)
            os.makedirs(variant_dir, exist_ok=True)
            observer = ActivationJitterObserver(
                target_layers=list(resolved_modules.keys()),
                observe_timesteps=observe_timesteps,
                max_tokens=args.max_tokens,
                token_sample_strategy=args.token_sample_strategy,
                seed=args.seed,
            )
            observer.start_run(variant_name)
            qnn.set_quant_state(use_weight_quant, use_act_quant)
            qnn.set_activation_jitter_observer(observer)
            qnn.set_dynamic_activation_smoothing(smoothing_mode, alpha=alpha, beta=beta)
            qnn.reset_dynamic_activation_runtime_state()
            with OutputHookManager(observer, resolved_modules):
                _ = run_sampling_once(
                    scheduler=scheduler,
                    observed_model=ObservedQuantWrapper(qnn, observer),
                    text_encoder=text_encoder,
                    prompts=[prompt],
                    device=device,
                    z_size=(vae.out_channels, *latent_size),
                    additional_args=common_kwargs,
                    z_override=z,
                )
            qnn.set_activation_jitter_observer(None)
            if use_weight_quant and (not quant_ckpt_loaded) and (not generated_quant_ckpt_saved):
                quant_params_dict = qnn.get_quant_params_dict()
                torch.save(quant_params_dict, generated_quant_ckpt_path)
                generated_quant_ckpt_saved = True
                logger.info("Saved online-initialized quant params to %s", generated_quant_ckpt_path)
            q_run = observer.finalize_run(variant_name)
            results = compute_jitter_metrics(fp_run=fp_run, q_run=q_run)
            csv_path, json_path = save_metric_tables(results, variant_dir)
            plot_results(results, variant_dir)
            sample_summary = aggregate_sample_summary(results)
            sample_summary.update(
                {
                    "sample_id": str(sample_idx),
                    "prompt": prompt,
                    "variant": variant_name,
                    "alpha": alpha,
                    "beta": beta,
                    "smoothing_mode": smoothing_mode,
                    "metrics_csv": csv_path,
                    "summary_json": json_path,
                }
            )
            suite_sample_summaries[variant_name].append(sample_summary)
            with open(os.path.join(variant_dir, "sample_summary.json"), "w", encoding="utf-8") as f:
                json.dump(sample_summary, f, indent=2, ensure_ascii=False)

    suite_summary = {}
    for variant_name, summaries in suite_sample_summaries.items():
        avg_scale = sum(item["avg_scale_jitter"] for item in summaries) / max(len(summaries), 1)
        avg_zp = sum(item["avg_zero_point_jitter"] for item in summaries) / max(len(summaries), 1)
        suite_summary[variant_name] = {
            "num_samples": len(summaries),
            "avg_scale_jitter": avg_scale,
            "avg_zero_point_jitter": avg_zp,
            "quality_group_summary": summarize_quality_groups(summaries, quality_scores),
        }

    with open(os.path.join(args.outdir, "suite_summary.json"), "w", encoding="utf-8") as f:
        json.dump(suite_summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
