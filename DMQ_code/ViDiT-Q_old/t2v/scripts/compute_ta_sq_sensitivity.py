import argparse
import json
import logging
import os

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from mmengine.config import Config
from omegaconf import OmegaConf

from opensora.registry import MODELS, build_module
from opensora.utils.misc import to_torch_dtype

from qdiff.models.quant_model import QuantModel
from qdiff.quantizer.dynamic_quantizer import DynamicActQuantizer
from qdiff.utils import get_quant_calib_data, load_quant_params


logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Compute timestep sensitivity for TA-SQ.")
    parser.add_argument("--config", type=str, required=True, help="path to inference config")
    parser.add_argument("--ptq-config", type=str, required=True, help="path to PTQ yaml used by SmoothQuant baseline")
    parser.add_argument("--quant-ckpt", type=str, required=True, help="path to SmoothQuant baseline checkpoint")
    parser.add_argument("--ckpt-path", type=str, default=None, help="path to base model checkpoint")
    parser.add_argument("--outdir", type=str, required=True, help="directory to save TA-SQ sensitivity")
    parser.add_argument("--calib-data", type=str, default=None, help="optional override for calib_data.path")
    parser.add_argument("--seed", type=int, default=None, help="random seed override")
    parser.add_argument("--gpu", type=str, default=None, help="GPU ids, e.g. 0 or 0,1")
    parser.add_argument("--batch-size", type=int, default=None, help="batch size per forward pass")
    parser.add_argument("--n-steps", type=int, default=None, help="number of calibration timesteps to use")
    parser.add_argument("--n-samples", type=int, default=None, help="number of calibration prompts to use")
    parser.add_argument("--skip-quant-weight", action="store_true", help="disable weight quantization")
    parser.add_argument("--skip-quant-act", action="store_true", help="disable activation quantization")
    parser.add_argument("--part-fp", action="store_true", help="keep layers in part_fp_list as FP")
    parser.add_argument("--disable-smooth-quant", action="store_true", help="disable smooth quant in quantized branch")
    return parser.parse_args()


def setup_logging(outdir):
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "compute_ta_sq_sensitivity.log")
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )


def build_runtime_models(cfg, dtype, device):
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
    model = model.to(device, dtype).eval()
    return model


def build_eval_calib_data(sample_data, num_samples, model_type='opensora', selected_timesteps=None):
    total_steps = len(sample_data["ts"])
    if selected_timesteps is None:
        selected_indices = list(range(total_steps))
    else:
        raw_timesteps = []
        for i in range(total_steps):
            ts_item = sample_data["ts"][i]
            if len(ts_item.shape) == 0:
                ts_item = ts_item[None]
            raw_timesteps.append(int(ts_item[0].item()))
        timestep_to_idx = {timestep: idx for idx, timestep in enumerate(raw_timesteps)}
        selected_indices = [timestep_to_idx[int(t)] for t in selected_timesteps]

    xs_lst = [sample_data["xs"][i][:num_samples * 2] for i in selected_indices]
    ts_lst = [sample_data["ts"][i][:num_samples * 2] for i in selected_indices]
    cond_emb_lst = [sample_data["cond_emb"][i][:num_samples * 2] for i in selected_indices]
    mask_lst = [sample_data["mask"][i][:num_samples * 2] for i in selected_indices]

    xs = torch.cat(xs_lst, dim=0)
    ts = torch.cat(ts_lst, dim=0)
    cond_embs = torch.cat(cond_emb_lst, dim=0)
    masks = torch.cat(mask_lst, dim=0)

    if model_type == 'opensora' or model_type == 'pixart':
        return xs, ts, cond_embs, masks
    raise NotImplementedError


def configure_quant_branch(qnn, use_weight_quant, use_act_quant, aq_params, fp_layer_list, enable_quant):
    if enable_quant:
        qnn.set_quant_state(use_weight_quant, use_act_quant)
        qnn.use_weight_quant = use_weight_quant
        qnn.use_act_quant = use_act_quant
        if aq_params.smooth_quant.enable:
            qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        if fp_layer_list:
            qnn.set_layer_quant(
                model=qnn,
                module_name_list=fp_layer_list,
                quant_level='per_layer',
                weight_quant=False,
                act_quant=False,
                prefix="",
            )
            if aq_params.smooth_quant.enable:
                qnn.set_layer_smooth_quant(
                    model=qnn,
                    module_name_list=fp_layer_list,
                    smooth_quant=False,
                    smooth_quant_running_stat=False,
                )
    else:
        qnn.set_quant_state(False, False)
        qnn.use_weight_quant = False
        qnn.use_act_quant = False
        if aq_params.smooth_quant.enable:
            qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)


def reset_dynamic_act_quantizers(qnn):
    for module in qnn.modules():
        act_quantizer = getattr(module, "act_quantizer", None)
        if isinstance(act_quantizer, DynamicActQuantizer):
            act_quantizer.reset_runtime_state()


def main():
    args = parse_args()
    setup_logging(args.outdir)
    logger.info("Command: %s", " ".join(os.sys.argv))

    cfg = Config.fromfile(args.config)
    ptq_cfg = OmegaConf.load(args.ptq_config)
    if args.ckpt_path is not None:
        cfg.model["from_pretrained"] = args.ckpt_path

    if args.calib_data is not None:
        ptq_cfg.calib_data.path = args.calib_data
    if args.n_steps is not None:
        ptq_cfg.calib_data.n_steps = int(args.n_steps)
    if args.n_samples is not None:
        ptq_cfg.calib_data.n_samples = int(args.n_samples)
    if args.batch_size is not None:
        ptq_cfg.calib_data.batch_size = int(args.batch_size)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.gpu is not None:
        gpu_spec = args.gpu
    else:
        gpu_spec = getattr(cfg, "gpu", None)
        if gpu_spec is None:
            gpu_spec = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpus = [int(d) for d in str(gpu_spec).split(",")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        if visible_devices is not None and visible_devices.strip() != "":
            # After CUDA_VISIBLE_DEVICES remapping, the first visible GPU is local cuda:0.
            torch.cuda.set_device(0)
        else:
            torch.cuda.set_device(gpus[0])
    dtype = to_torch_dtype(cfg.dtype)
    pl.seed_everything(int(cfg.seed))

    model = build_runtime_models(cfg, dtype=dtype, device=device)

    wq_params = ptq_cfg.quant.weight.quantizer
    aq_params = ptq_cfg.quant.activation.quantizer
    use_weight_quant = not args.skip_quant_weight
    use_act_quant = not args.skip_quant_act

    qnn = QuantModel(
        model=model,
        weight_quant_params=wq_params,
        act_quant_params=aq_params,
    )
    qnn = qnn.to(device).eval()
    qnn.cfg_split = bool(ptq_cfg.get("cfg_split", False))
    qnn.set_module_name_for_quantizer(module=qnn.model)
    qnn.set_quant_state(False, False)
    if aq_params.smooth_quant.enable:
        qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
    if hasattr(qnn, "set_token_clipping"):
        qnn.set_token_clipping(enabled=False, clip_config=None)

    with torch.no_grad():
        _ = qnn(
            torch.randn(1, 4, 16, 64, 64, device=device),
            torch.randint(0, 1000, (1,), device=device),
            torch.randn(1, 1, 120, 4096, device=device),
            mask=torch.ones(1, 120, device=device, dtype=torch.int64),
        )

    fp_layer_list = []
    if args.part_fp:
        with open(ptq_cfg.part_fp_list, "r", encoding="utf-8") as f:
            fp_layer_list = [line.strip() for line in f if line.strip()]
        logger.info("Keeping %d layers in FP branch.", len(fp_layer_list))

    qnn.set_quant_init_done('weight')
    qnn.set_quant_init_done('activation')
    load_quant_params(qnn, args.quant_ckpt, dtype=dtype)
    qnn = qnn.to(device, dtype=dtype).eval()

    calib_data_raw = torch.load(ptq_cfg.calib_data.path, map_location="cpu")
    if args.n_steps is None:
        calib_data = build_eval_calib_data(
            sample_data=calib_data_raw,
            num_samples=ptq_cfg.calib_data.n_samples,
            model_type=ptq_cfg.model.model_type,
            selected_timesteps=None,
        )
    else:
        calib_data = get_quant_calib_data(
            ptq_cfg,
            calib_data_raw,
            ptq_cfg.calib_data.n_steps,
            model_type=ptq_cfg.model.model_type,
            repeat_interleave=cfg.get("timestep_wise", False),
        )
    calib_xs, calib_ts, calib_cs, calib_masks = calib_data
    calib_n_samples = int(ptq_cfg.calib_data.n_samples) * 2
    calib_ts = calib_ts.reshape([-1, calib_n_samples])
    calib_n_steps = calib_ts.shape[0]
    calib_xs = calib_xs.reshape([calib_n_steps, calib_n_samples] + list(calib_xs.shape[1:]))
    calib_cs = calib_cs.reshape([calib_n_steps, calib_n_samples] + list(calib_cs.shape[1:]))
    calib_masks = calib_masks.reshape([calib_n_steps, calib_n_samples] + list(calib_masks.shape[1:]))

    batch_size = int(ptq_cfg.calib_data.batch_size) * 2
    scores = {}

    for i_ts in range(calib_n_steps):
        timestep_id = int(calib_ts[i_ts, 0].item())
        assert torch.all(calib_ts[i_ts, :] == calib_ts[i_ts, 0])
        total_mse = 0.0
        total_count = 0
        for start in range(0, calib_n_samples, batch_size):
            end = min(start + batch_size, calib_n_samples)
            xs = calib_xs[i_ts, start:end].to(device=device, dtype=dtype)
            ts = calib_ts[i_ts, start:end].to(device=device)
            cs = calib_cs[i_ts, start:end].to(device=device, dtype=dtype)
            masks = calib_masks[i_ts, start:end].to(device=device)

            configure_quant_branch(
                qnn=qnn,
                use_weight_quant=use_weight_quant,
                use_act_quant=use_act_quant,
                aq_params=aq_params,
                fp_layer_list=fp_layer_list,
                enable_quant=False,
            )
            reset_dynamic_act_quantizers(qnn)
            fp_out = qnn(xs, ts, cs, mask=masks)

            configure_quant_branch(
                qnn=qnn,
                use_weight_quant=use_weight_quant,
                use_act_quant=use_act_quant,
                aq_params=aq_params,
                fp_layer_list=fp_layer_list,
                enable_quant=not args.disable_smooth_quant or use_weight_quant or use_act_quant,
            )
            if args.disable_smooth_quant and aq_params.smooth_quant.enable:
                qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
            reset_dynamic_act_quantizers(qnn)
            quant_out = qnn(xs, ts, cs, mask=masks)

            batch_mse = F.mse_loss(quant_out.float(), fp_out.float(), reduction="mean").item()
            cur_count = end - start
            total_mse += batch_mse * cur_count
            total_count += cur_count

        scores[timestep_id] = total_mse / max(total_count, 1)
        logger.info("timestep=%s mse=%.8f", timestep_id, scores[timestep_id])

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    payload = {
        "metric": "mse_fp_vs_smoothquant",
        "ptq_config": os.path.abspath(args.ptq_config),
        "quant_ckpt": os.path.abspath(args.quant_ckpt),
        "calib_data": os.path.abspath(ptq_cfg.calib_data.path),
        "num_timesteps": len(scores),
        "scores": {int(k): float(v) for k, v in scores.items()},
        "ranked_timesteps": [{"timestep": int(k), "score": float(v)} for k, v in ranked],
    }

    save_path = os.path.join(args.outdir, "ta_sq_sensitivity.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Saved TA-SQ sensitivity to %s", save_path)


if __name__ == "__main__":
    main()
