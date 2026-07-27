import logging
import os
import shutil
import sys

import torch

from opensorav2_quant_utils import (
    build_models_for_cfg,
    build_quant_model,
    count_quant_layers,
    load_quant_config,
    parse_opensorav2_configs,
    run_opensorav2_ptq,
    set_seed,
)


def main():
    cfg = parse_opensorav2_configs()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(cfg.get("seed", 1024))

    outdir = cfg.get("outdir", cfg.get("save_dir", "opensorav2_ptq"))
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "run.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("Conducting Command: %s", " ".join(sys.argv))

    config = load_quant_config(cfg.get("ptq_config", None))
    shutil.copy(cfg.ptq_config, os.path.join(outdir, "config.yaml"))
    shutil.copy(cfg.config_path, os.path.join(outdir, "opensorav2_config.py"))

    calib_data_path = cfg.get("calib_data", None)
    if calib_data_path is None:
        calib_data_path = config.calib_data.path
    if calib_data_path is None or not os.path.exists(calib_data_path):
        raise FileNotFoundError(f"OpenSora2 calibration data not found: {calib_data_path}")
    calib_payload = torch.load(calib_data_path, map_location="cpu")
    if calib_payload.get("model_type", None) != "opensorav2":
        raise ValueError(f"Expected OpenSora2 calibration payload, got: {calib_payload.get('model_type', None)}")

    device, dtype, model, _, _, _, _ = build_models_for_cfg(cfg, load_ae=False, load_text_encoders=False)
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

    quant_params = run_opensorav2_ptq(
        cfg,
        config,
        qnn,
        calib_payload,
        device=device,
        dtype=dtype,
        use_weight_quant=use_weight_quant,
        use_act_quant=use_act_quant,
        fp_layer_list=fp_layer_list,
    )
    ckpt_path = os.path.join(outdir, "ckpt.pth")
    torch.save(quant_params, ckpt_path)
    logger.info("Saved OpenSora2 quant checkpoint to %s.", ckpt_path)


if __name__ == "__main__":
    main()
