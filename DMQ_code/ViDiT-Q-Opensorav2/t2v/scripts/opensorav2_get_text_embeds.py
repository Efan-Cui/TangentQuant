import logging
import os

import torch

from opensorav2_quant_utils import (
    build_text_encoders_for_cfg,
    encode_precomputed_text_embeds,
    parse_opensorav2_configs,
    select_text_embed_rows,
    set_seed,
    to_torch_dtype,
)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    cfg = parse_opensorav2_configs()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(cfg.get("seed", 1024))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and cfg.get("gpu", None) is not None:
        first_gpu = str(cfg.gpu).split(",")[0]
        if first_gpu != "":
            torch.cuda.set_device(int(first_gpu))
            device = "cuda"
    dtype = to_torch_dtype(cfg.get("dtype", "bf16"))

    rows = select_text_embed_rows(cfg)
    outdir = cfg.get("outdir", cfg.get("save_dir", "opensorav2_text_embeds"))
    output_path = cfg.get("text_embeds_path", os.path.join(outdir, "text_embeds.pth"))
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    logging.info("Encoding OpenSora2 text embeds for %d prompts with device=%s dtype=%s.", len(rows), device, dtype)
    model_t5, model_clip = build_text_encoders_for_cfg(cfg, device, dtype)
    payload = encode_precomputed_text_embeds(cfg, model_t5, model_clip, rows)
    torch.save(payload, output_path)
    logging.info(
        "Saved OpenSora2 text embeds to %s: txt=%s, y_vec=%s, txt_t2i=%s, y_vec_t2i=%s.",
        output_path,
        tuple(payload["txt"].shape),
        tuple(payload["y_vec"].shape),
        tuple(payload["txt_t2i"].shape) if "txt_t2i" in payload else None,
        tuple(payload["y_vec_t2i"].shape) if "y_vec_t2i" in payload else None,
    )


if __name__ == "__main__":
    main()
