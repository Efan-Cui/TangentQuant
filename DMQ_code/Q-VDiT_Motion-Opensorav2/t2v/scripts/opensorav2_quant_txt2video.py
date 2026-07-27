import logging
import os
import sys

import torch

from opensorav2_quant_utils import (
    build_models_for_cfg,
    build_quant_model,
    configure_quant_state,
    count_quant_layers,
    load_or_initialize_quant_params,
    load_quant_config,
    parse_opensorav2_configs,
    run_generation,
    select_prompt_rows,
    set_seed,
)


def main():
    cfg = parse_opensorav2_configs()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(cfg.get("seed", 1024))

    outdir = cfg.get("outdir", cfg.get("save_dir", "opensorav2_quant_inference"))
    save_dir = cfg.get("save_dir", None)
    if save_dir is None or str(save_dir) == str(outdir):
        save_dir = os.path.join(outdir, "generated_videos")
    cfg.save_dir = save_dir
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    log_path = os.path.join(outdir, "quant_inference_run.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("Conducting Command: %s", " ".join(sys.argv))

    rows = select_prompt_rows(cfg, for_calib=False)
    config = load_quant_config(cfg.get("ptq_config", None))
    quant_ckpt = cfg.get("quant_ckpt", None)
    if quant_ckpt is None:
        quant_ckpt = os.path.join(outdir, "ckpt.pth")
    smooth_enabled = bool(config.quant.activation.quantizer.smooth_quant.enable) and not bool(
        cfg.get("disable_smooth_quant", False)
    )
    if smooth_enabled and not os.path.exists(quant_ckpt):
        raise FileNotFoundError(
            "SmoothQuant/ViDiT-Q quant inference requires PTQ activation scales. "
            f"Run t2v/shell_scripts/ptq.sh first or provide --quant_ckpt. Missing: {quant_ckpt}"
        )

    device, dtype, model, model_ae, model_t5, model_clip, optional_models = build_models_for_cfg(cfg)
    qnn, use_weight_quant, use_act_quant, fp_layer_list = build_quant_model(
        model,
        config,
        cfg,
        device=device,
        dtype=dtype,
    )
    logger.info("Built OpenSora2 QuantModel with %d QuantLayer modules.", count_quant_layers(qnn))
    if fp_layer_list:
        logger.info("Keeping %d layer patterns in FP: %s", len(fp_layer_list), fp_layer_list)

    configure_quant_state(qnn, config, cfg, use_weight_quant, use_act_quant, fp_layer_list)
    load_or_initialize_quant_params(qnn, config, cfg, quant_ckpt)
    qnn.to(device=device, dtype=dtype).eval()

    logger.info("Running OpenSora2 quant inference on %d prompts.", len(rows))
    num_saved = run_generation(cfg, qnn, model_ae, model_t5, model_clip, rows, optional_models=optional_models)
    logger.info("Saved %d quantized samples to %s.", num_saved, save_dir)


if __name__ == "__main__":
    main()
