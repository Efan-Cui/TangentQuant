import logging
import os

import torch

from opensorav2_quant_utils import (
    build_models_for_cfg,
    parse_opensorav2_configs,
    run_generation,
    select_prompt_rows,
    set_seed,
)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    cfg = parse_opensorav2_configs()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(cfg.get("seed", 1024))

    rows = select_prompt_rows(cfg, for_calib=False)
    os.makedirs(cfg.save_dir, exist_ok=True)
    device, dtype, model, model_ae, model_t5, model_clip, optional_models = build_models_for_cfg(cfg)
    logging.info("Running OpenSora2 FP inference on %d prompts with device=%s dtype=%s.", len(rows), device, dtype)
    num_saved = run_generation(cfg, model, model_ae, model_t5, model_clip, rows, optional_models=optional_models)
    logging.info("Saved %d samples to %s.", num_saved, cfg.save_dir)


if __name__ == "__main__":
    main()
