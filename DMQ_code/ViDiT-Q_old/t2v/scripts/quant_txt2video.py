import os
import sys
# sys.path.append(".")

import json
import torch
import shutil
import logging
from omegaconf import OmegaConf
from mmengine.runner import set_random_seed

from opensora.datasets import save_sample
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import parse_configs
from opensora.utils.build_model import build_models
from opensora.utils.misc import to_torch_dtype

from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_layer import QuantLayer
from qdiff.utils import load_quant_params

import inspect
import os


def save_meg_bs_stats(payload, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def aggregate_meg_bs_stats(accumulator, current_stats):
    if not isinstance(current_stats, dict):
        return accumulator
    summary = current_stats.get("summary", {})
    per_module = current_stats.get("per_module", {})
    if not per_module:
        return accumulator

    accumulator["summary"]["num_meg_bs_modules"] = max(
        int(accumulator["summary"].get("num_meg_bs_modules", 0)),
        int(summary.get("num_meg_bs_modules", len(per_module))),
    )

    for module_name, module_stats in per_module.items():
        target = accumulator["per_module"].setdefault(
            module_name,
            {
                "module_name": module_name,
                "low_bit": int(module_stats["low_bit"]),
                "high_bit": int(module_stats["high_bit"]),
                "low_hits": 0,
                "high_hits": 0,
                "total_hits": 0,
                "avg_bit": 0.0,
                "cumulative_error": 0.0,
                "last_bit": None,
            },
        )
        target["low_hits"] += int(module_stats.get("low_hits", 0))
        target["high_hits"] += int(module_stats.get("high_hits", 0))
        target["total_hits"] = target["low_hits"] + target["high_hits"]
        if target["total_hits"] > 0:
            target["avg_bit"] = (
                target["low_hits"] * float(target["low_bit"])
                + target["high_hits"] * float(target["high_bit"])
            ) / float(target["total_hits"])
        target["cumulative_error"] = float(module_stats.get("cumulative_error", 0.0))
        target["last_bit"] = module_stats.get("last_bit", None)

    total_low_hits = sum(int(v["low_hits"]) for v in accumulator["per_module"].values())
    total_high_hits = sum(int(v["high_hits"]) for v in accumulator["per_module"].values())
    total_hits = total_low_hits + total_high_hits
    avg_bit = 0.0
    if total_hits > 0 and accumulator["per_module"]:
        sample_stats = next(iter(accumulator["per_module"].values()))
        avg_bit = (
            total_low_hits * float(sample_stats["low_bit"])
            + total_high_hits * float(sample_stats["high_bit"])
        ) / float(total_hits)
    accumulator["summary"].update(
        {
            "total_low_hits": total_low_hits,
            "total_high_hits": total_high_hits,
            "total_hits": total_hits,
            "avg_bit": avg_bit,
        }
    )
    return accumulator

def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        prompts = [line.strip() for line in f.readlines()]
    return prompts


def _normalize_bs_ner_table(raw_table, timestep_list=None):
    if raw_table is None:
        return None
    if isinstance(raw_table, dict):
        normalized = {}
        for key, value in raw_table.items():
            normalized[int(key)] = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        return normalized
    tensor_table = torch.as_tensor(raw_table, dtype=torch.float32)
    if tensor_table.dim() == 1:
        tensor_table = tensor_table.unsqueeze(0)
    if timestep_list is None:
        raise ValueError("BS-NER tensor table requires an explicit timestep list")
    if len(timestep_list) != tensor_table.shape[0]:
        raise ValueError(
            f"BS-NER timestep list length mismatch: got {len(timestep_list)} timesteps "
            f"for table shape {tuple(tensor_table.shape)}"
        )
    return {
        int(timestep): tensor_table[idx].reshape(-1)
        for idx, timestep in enumerate(timestep_list)
    }


def main():
    # ======================================================
    # 1. cfg and init distributed env
    # ======================================================
    cfg = parse_configs(training=False, mode="quant_inference")
    print(cfg)
    PRECOMPUTE_TEXT_EMBEDS = cfg.get('precompute_text_embeds', None)

    opt = cfg
    os.makedirs(opt.outdir, exist_ok=True)
    outpath = opt.outdir

    # INFO: add bakup file and bakup cfg into logpath for debug
    # load the config from the log path
    if not hasattr(opt,"ptq_config"):
        opt.ptq_config = os.path.join(opt.outdir,'config.yaml')
    if not hasattr(opt,"quant_ckpt") or not os.path.exists(opt.quant_ckpt):
        opt.quant_ckpt = os.path.join(opt.outdir,'ckpt.pth')
    if not hasattr(opt,"save_dir"):
        opt.save_dir = os.path.join(opt.outdir,'generated_videos')
    config = OmegaConf.load(f"{opt.ptq_config}")

    log_path = os.path.join(outpath, "quant_inference_run.log")
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        handlers=[
            logging.FileHandler(log_path, mode='w'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info("Conducting Command: %s", " ".join(sys.argv))

    # ======================================================
    # 2. runtime variables
    # ======================================================
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda" if torch.cuda.is_available() else "cpu"
    gpus = [int(d) for d in cfg.gpu.split(",")]
    torch.cuda.set_device(gpus[0])
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)
    prompts = load_prompts(cfg.prompt_path)
    prompts = prompts[:cfg.num_videos]

    # ======================================================
    # 3. build model & load weights
    # ======================================================
    scheduler = build_module(cfg.scheduler, SCHEDULERS)

    # 3.2. build model
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        # caption_channels=text_encoder.output_dim,
        caption_channels=4096,  # DIRTY: for T5 only
        model_max_length=cfg.text_encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=False,
    )
    if PRECOMPUTE_TEXT_EMBEDS is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)  # T5 must be fp32
        text_encoder.y_embedder = model.y_embedder  # hack for classifier-free guidance

    # 3.3. move to device & eval
    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    # 3.4. support for multi-resolution
    model_args = dict()
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)


    # scheduler, model, text_encoder, vae, model_args, latent_size = build_models(cfg, device, dtype, enable_sequence_parallelism=False)
    # assert(config.conditional)
    # ======================================================
    # 4. get quantized model
    # ======================================================
    num_timesteps = config.calib_data.n_steps

    assert(config.conditional)

    wq_params = config.quant.weight.quantizer
    aq_params = config.quant.activation.quantizer
    use_weight_quant = True if wq_params else False
    use_act_quant = True if aq_params else False
    if opt.skip_quant_weight:
        use_weight_quant = False
    if opt.skip_quant_act:
        use_act_quant = False

    if config.get('mixed_precision', False):
        if use_weight_quant:
            wq_params['mixed_precision'] = config.mixed_precision
        # if use_act_quant:
        #     aq_params['mixed_precision'] = config.mixed_precision

    qnn = QuantModel(
        model=model, \
        weight_quant_params=wq_params,\
        act_quant_params=aq_params,\
        # act_quant_mode="qdiff",\
        # sm_abit=config.quant.softmax.n_bits,\
    )
    qnn.cuda()
    qnn.eval()
    logger.info(qnn)

    # DIRTY: set the cfg_split as the attribute of the model
    # the cfg_split is configured in `opensora/schedulers/ippdm/__init__.py`
    cfg_split = config.get('cfg_split', False)
    qnn.cfg_split = cfg_split


    qnn.set_quant_state(False, False)
    # for smooth quant
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
    qnn.set_token_clipping(enabled=False, clip_config=None)
    calib_added_cond = {} # It is not required for STDiT

    # with torch.no_grad():
        # if "opensora" in config.model.model_id:
            # _ = qnn(torch.randn(1, 4, 16, 64, 64).cuda(), torch.randint(0, 1000, (1,)).cuda(), torch.randn(1, 1, 120, 4096).cuda(), mask=torch.ones(1, 120).cuda().to(torch.int64))
        # else:
            # raise NotImplementedError

    # for part quantization
    if opt.part_quant:
        quant_layer_list = list(torch.load(config.part_quant_list))
        quant_layer_list = quant_layer_list[:int(len(quant_layer_list) * opt.quant_ratio)]

    if opt.part_fp:
        with open(config.part_fp_list,'r') as f:
            lines = f.readlines()
        fp_layer_list = [line.strip() for line in lines]  # strip the '\n'
        if opt.get('fp_ratio',None) is not None:
            fp_layer_list = fp_layer_list[:int(len(fp_layer_list) * opt.fp_ratio)]
        logger.info("Set the following layers as FP: {}".format(fp_layer_list))

    # for smooth quant
    if aq_params.smooth_quant.enable and not opt.disable_smooth_quant:
        qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
        # for i in range(len(sens)):
        #     if sens[i][1]["fp16_diff"] > 7.0 or sens[i][1]["fp16_diff"] < 0.5:
        #         smooth_quant_layer_list.append(sens[i][0])
                # alpha_dict[sens[i][0]] = sens[i][1]["best_alpha"]
        # alpha_dict["model.blocks.27.mlp.fc2"] = 0.675
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False) # Now we use fp16 to save the statistic of activation
        qnn.set_layer_smooth_quant(model=qnn, module_name_list=fp_layer_list, smooth_quant=False, smooth_quant_running_stat=False)
        # qnn.set_layer_smooth_quant_alpha(model=qnn, alpha_dict=alpha_dict)

    # set the init flag True, otherwise will recalculate params
    if opt.part_quant:
        qnn.set_layer_quant(model=qnn, module_name_list=quant_layer_list, quant_level='per_layer', weight_quant=use_weight_quant, act_quant=use_act_quant, prefix="")
    elif opt.part_fp:
        qnn.set_quant_state(use_weight_quant, use_act_quant)
        qnn.set_layer_quant(model=qnn, module_name_list=fp_layer_list, quant_level='per_layer', weight_quant=False, act_quant=False, prefix="")
    else:
        qnn.set_quant_state(use_weight_quant, use_act_quant) # enable weight quantization, disable act quantization
    qnn.set_quant_init_done('activation')
    has_quant_ckpt = opt.quant_ckpt is not None and os.path.exists(opt.quant_ckpt)
    if has_quant_ckpt:
        qnn.set_quant_init_done('weight')
        load_quant_params(qnn, opt.quant_ckpt)
    else:
        logger.info("Skip loading quant checkpoint because file does not exist: %s", opt.quant_ckpt)

    fat_dynamic_bit_v2_cfg = getattr(getattr(getattr(config.quant, "weight", None), "quantizer", None), "fat_dynamic_bit_v2", None)
    if fat_dynamic_bit_v2_cfg is not None and bool(fat_dynamic_bit_v2_cfg.get("enable", False)):
        fat_dynamic_bit_v2_stats_path = fat_dynamic_bit_v2_cfg.get(
            "stats_path",
            os.path.join(opt.outdir, "fat_dynamic_bit_v2_stats.pth"),
        )
        if os.path.exists(fat_dynamic_bit_v2_stats_path):
            fat_dynamic_bit_v2_stats = torch.load(fat_dynamic_bit_v2_stats_path, map_location="cpu")
            qnn.set_fat_dynamic_bit_v2_stats(fat_dynamic_bit_v2_stats)
            logger.info(
                "Loaded FAT-Dynamic-Bitv2 stats from %s with %d layers",
                fat_dynamic_bit_v2_stats_path,
                len(fat_dynamic_bit_v2_stats),
            )
        else:
            logger.warning(
                "FAT-Dynamic-Bitv2 is enabled but stats file is missing: %s",
                fat_dynamic_bit_v2_stats_path,
            )

    tslwc_cfg = getattr(getattr(config.quant, "weight", None), "tslwc", None)
    inference_safe_sanitize = bool(
        tslwc_cfg is not None and tslwc_cfg.get("sanitize_inference_nonfinite", False)
    )
    if inference_safe_sanitize:
        for module_ in qnn.modules():
            if isinstance(module_, QuantLayer):
                module_._ptq_inference_safe_mode = True
        logger.warning("Enable inference non-finite sanitization for quantized TSLWC model.")
    qnn.cuda()
    qnn.to(dtype)
    token_clip_yaml_cfg = None
    if opt.get("token_clip_yaml", None) is not None:
        token_clip_yaml_cfg = OmegaConf.load(opt.token_clip_yaml)
        token_clip_yaml_cfg = token_clip_yaml_cfg.get("token_clip", token_clip_yaml_cfg)

    token_clip_enabled = bool(opt.get("use_token_clip", False))
    token_clip_config_path = opt.get("token_clip_config", None)
    if token_clip_yaml_cfg is not None:
        token_clip_enabled = bool(token_clip_yaml_cfg.get("enable", token_clip_enabled))
        token_clip_config_path = token_clip_yaml_cfg.get("clip_config_path", token_clip_config_path)

    if token_clip_enabled:
        assert token_clip_config_path is not None, "token_clip_config is required when token clip is enabled"
        clip_payload = torch.load(token_clip_config_path, map_location="cpu")
        clip_layers = clip_payload.get("layers", clip_payload)
        qnn.set_token_clipping(enabled=True, clip_config=clip_layers)
        logger.info("Enable token-wise clipping from %s", token_clip_config_path)

    qnn.bs_ner_enable = False
    qnn.bs_ner_ku = None
    qnn.bs_ner_kc = None
    qnn.rs_ner_enable = False
    qnn.rs_ner_k_delta = None
    qnn.rs_shrink_enable = False
    qnn.rs_shrink_gamma = None
    qnn.rs_shrink_gamma_table = None
    bs_ner_cfg = config.get("bs_ner", None)
    if bs_ner_cfg is not None and bool(bs_ner_cfg.get("enable", False)):
        stats_path = bs_ner_cfg.get("stats_path", None)
        if stats_path is None or not os.path.exists(stats_path):
            logger.warning("BS-NER enabled but stats_path is missing or not found: %s", stats_path)
        else:
            stats_payload = torch.load(stats_path, map_location="cpu")
            timestep_list = stats_payload.get("timesteps", bs_ner_cfg.get("timesteps", None))
            ku_raw = stats_payload.get("Ku", stats_payload.get("ku", None))
            kc_raw = stats_payload.get("Kc", stats_payload.get("kc", None))
            if ku_raw is None or kc_raw is None:
                raise KeyError(
                    f"BS-NER stats file {stats_path} must contain Ku/Kc (or ku/kc) entries"
                )
            qnn.bs_ner_ku = _normalize_bs_ner_table(ku_raw, timestep_list=timestep_list)
            qnn.bs_ner_kc = _normalize_bs_ner_table(kc_raw, timestep_list=timestep_list)
            qnn.bs_ner_enable = True
            logger.info(
                "Enable BS-NER from %s with %d unconditional and %d conditional timestep entries",
                stats_path,
                len(qnn.bs_ner_ku),
                len(qnn.bs_ner_kc),
            )

    rs_ner_cfg = config.get("rs_ner", None)
    if rs_ner_cfg is not None and bool(rs_ner_cfg.get("enable", False)):
        stats_path = rs_ner_cfg.get("stats_path", None)
        if stats_path is None or not os.path.exists(stats_path):
            logger.warning("RS-NER enabled but stats_path is missing or not found: %s", stats_path)
        else:
            stats_payload = torch.load(stats_path, map_location="cpu")
            timestep_list = stats_payload.get("timesteps", rs_ner_cfg.get("timesteps", None))
            k_delta_raw = (
                stats_payload.get("K_delta", None)
                or stats_payload.get("k_delta", None)
                or stats_payload.get("KDelta", None)
            )
            if k_delta_raw is None:
                raise KeyError(
                    f"RS-NER stats file {stats_path} must contain K_delta (or k_delta/KDelta) entry"
                )
            qnn.rs_ner_k_delta = _normalize_bs_ner_table(k_delta_raw, timestep_list=timestep_list)
            qnn.rs_ner_enable = True
            logger.info(
                "Enable RS-NER from %s with %d timestep entries",
                stats_path,
                len(qnn.rs_ner_k_delta),
            )

    rs_shrink_cfg = config.get("rs_shrink", None)
    if rs_shrink_cfg is not None and bool(rs_shrink_cfg.get("enable", False)):
        gamma_table = None
        gamma_value = rs_shrink_cfg.get("gamma", None)
        stats_path = rs_shrink_cfg.get("stats_path", None)
        if stats_path is not None:
            if not os.path.exists(stats_path):
                logger.warning("RS-shrink stats_path not found: %s", stats_path)
            else:
                stats_payload = torch.load(stats_path, map_location="cpu")
                timestep_list = stats_payload.get("timesteps", rs_shrink_cfg.get("timesteps", None))
                gamma_raw = (
                    stats_payload.get("gamma", None)
                    or stats_payload.get("Gamma", None)
                    or stats_payload.get("rs_gamma", None)
                )
                if gamma_raw is None:
                    raise KeyError(
                        f"RS-shrink stats file {stats_path} must contain gamma/Gamma/rs_gamma entry"
                    )
                gamma_table = _normalize_bs_ner_table(gamma_raw, timestep_list=timestep_list)
        qnn.rs_shrink_gamma = None if gamma_value is None else torch.tensor([float(gamma_value)], dtype=torch.float32)
        qnn.rs_shrink_gamma_table = gamma_table
        qnn.rs_shrink_enable = True
        if gamma_table is not None:
            logger.info("Enable RS-shrink from %s with %d timestep entries", stats_path, len(gamma_table))
        else:
            logger.info("Enable RS-shrink with constant gamma=%.6f", float(gamma_value))

    # ======================================================
    # 5. inference
    # ======================================================
    qnn.timestep_wise_quant =False
    sample_idx = 0
    save_dir = opt.save_dir
    os.makedirs(save_dir, exist_ok=True)
    run_meg_bs_stats = {
        "stats_type": "quant_inference_sampling",
        "summary": {
            "total_low_hits": 0,
            "total_high_hits": 0,
            "total_hits": 0,
            "avg_bit": 0.0,
            "num_meg_bs_modules": 0,
        },
        "per_module": {},
        "batches": [],
    }
    if PRECOMPUTE_TEXT_EMBEDS is not None:
        model_args['precompute_text_embeds'] = torch.load(cfg.precompute_text_embeds)
    for i in range(0, len(prompts), cfg.batch_size):
        batch_prompts = prompts[i : i + cfg.batch_size]
        batch_sample_start = sample_idx
        if hasattr(qnn, "reset_dynamic_activation_runtime_state"):
            qnn.reset_dynamic_activation_runtime_state()
        if hasattr(qnn, "reset_meg_bs_stats"):
            qnn.reset_meg_bs_stats()
        if PRECOMPUTE_TEXT_EMBEDS is not None:  # also feed in the idxs for saved text_embeds
            model_args['batch_ids'] = torch.arange(i,i+cfg.batch_size)
        samples = scheduler.sample(
            qnn,
            text_encoder,
            sampler_type=cfg.sampler,
            z_size=(vae.out_channels, *latent_size),
            prompts=batch_prompts,
            device=device,
            additional_args=model_args,
        )
        samples = vae.decode(samples.to(dtype))

        for idx, sample in enumerate(samples):
            print(f"Prompt: {batch_prompts[idx]}")
            save_path = os.path.join(save_dir, f"sample_{sample_idx}")
            save_sample(sample, fps=cfg.fps, save_path=save_path)
            sample_idx += 1

        if hasattr(qnn, "get_meg_bs_stats"):
            batch_stats = qnn.get_meg_bs_stats()
            if batch_stats.get("per_module"):
                batch_payload = {
                    "stats_type": "quant_inference_sampling_batch",
                    "batch_index": int(i // cfg.batch_size),
                    "sample_range": [int(batch_sample_start), int(sample_idx - 1)],
                    "prompts": list(batch_prompts),
                    "summary": batch_stats.get("summary", {}),
                    "per_module": batch_stats.get("per_module", {}),
                }
                batch_stats_path = os.path.join(
                    save_dir,
                    f"meg_bs_stats_batch_{batch_sample_start:04d}_{sample_idx - 1:04d}.json",
                )
                save_meg_bs_stats(batch_payload, batch_stats_path)
                run_meg_bs_stats["batches"].append(
                    {
                        "batch_index": batch_payload["batch_index"],
                        "sample_range": batch_payload["sample_range"],
                        "prompts": batch_payload["prompts"],
                        "summary": batch_payload["summary"],
                        "path": batch_stats_path,
                    }
                )
                aggregate_meg_bs_stats(run_meg_bs_stats, batch_stats)

    if run_meg_bs_stats["per_module"]:
        run_stats_path = os.path.join(save_dir, "meg_bs_stats.json")
        save_meg_bs_stats(run_meg_bs_stats, run_stats_path)


if __name__ == "__main__":
    main()
