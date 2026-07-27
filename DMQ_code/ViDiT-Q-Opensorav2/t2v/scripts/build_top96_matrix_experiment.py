import argparse
import os
import shlex

import yaml


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def deep_copy(obj):
    return yaml.safe_load(yaml.safe_dump(obj))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--matrix_yaml",
        type=str,
        default="./t2v/configs/quant/opensora/top96_experiment_matrix.yaml",
    )
    parser.add_argument("--exp_id", type=str, required=True)
    args = parser.parse_args()

    with open(args.matrix_yaml, "r") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    defaults = cfg["defaults"]
    experiments = cfg["experiments"]
    if args.exp_id not in experiments:
        raise KeyError(f"Unknown exp_id: {args.exp_id}")
    exp = deep_copy(experiments[args.exp_id])

    generated_dir = paths["generated_dir"]
    ensure_dir(generated_dir)

    top_k = int(exp.get("top_k", defaults["top_k"]))
    ptq_exp_name = exp["ptq_exp_name"]
    infer_exp_name = exp["infer_exp_name"]
    calib_exp_name = exp.get("calib_exp_name", "")
    use_clip = bool(exp.get("use_clip", False))
    reuse_token_clip_from = exp.get("reuse_token_clip_from", "")

    ptq_cfg_path = os.path.join(generated_dir, f"{ptq_exp_name}.yaml")
    layer_names_file = os.path.join(generated_dir, f"{args.exp_id}_top{top_k}.txt")
    amads_cfg_path = os.path.join(generated_dir, f"{calib_exp_name}.yaml") if use_clip and calib_exp_name else ""

    ptq_yaml = {
        "part_fp_list": paths["part_fp_list"],
        "model": {"model_id": "opensora", "model_type": "opensora"},
        "conditional": exp["ptq"].get("conditional", True),
        "cfg_split": exp["ptq"].get("cfg_split", True),
        "calib_data": exp["ptq"]["calib_data"],
        "quant": exp["ptq"]["quant"],
        "resume_with_w_quantized": exp["ptq"].get("resume_with_w_quantized", {"path": None}),
    }
    if "grad_checkpoint" not in ptq_yaml["quant"]:
        ptq_yaml["quant"]["grad_checkpoint"] = False

    if use_clip:
        quant_bits = exp.get("amads_quant_bits", defaults.get("amads_quant_bits", "auto"))
        if quant_bits == "auto":
            quant_bits = int(exp["ptq"]["quant"]["activation"]["quantizer"]["n_bits"])
        amads_yaml = {
            "amads": {
                "enable": True,
                "layer_names_file": layer_names_file,
                "max_token_vectors_per_entry": exp.get("max_token_vectors_per_entry", 4096),
                "token_sample_seed": exp.get("token_sample_seed", 123),
                "hybrid_n_samples": exp.get("hybrid_n_samples", 1024),
                "hybrid_top_k": exp.get("hybrid_top_k", 128),
                "quant_bits": int(quant_bits),
                "search_mode": exp.get("search_mode", "coarse_to_fine"),
                "search_grid_start": exp.get("search_grid_start", 0.50),
                "search_grid_end": exp.get("search_grid_end", 1.00),
                "search_grid_steps": exp.get("search_grid_steps", 91),
                "coarse_grid_step": exp.get("coarse_grid_step", 0.10),
                "fine_grid_radius": exp.get("fine_grid_radius", 0.05),
                "fine_grid_step": exp.get("fine_grid_step", 0.02),
                "search_grid_batch_size": exp.get("search_grid_batch_size", 64),
            },
            "token_clip": {"enable": True},
        }
        with open(amads_cfg_path, "w") as f:
            yaml.safe_dump(amads_yaml, f, sort_keys=False)

    with open(ptq_cfg_path, "w") as f:
        yaml.safe_dump(ptq_yaml, f, sort_keys=False)

    def emit(key: str, value) -> None:
        print(f"{key}={shlex.quote(str(value))}")

    emit("matrix_yaml", args.matrix_yaml)
    emit("exp_id", args.exp_id)
    emit("description", exp.get("description", ""))
    emit("use_clip", int(use_clip))
    emit("ptq_exp_name", ptq_exp_name)
    emit("calib_exp_name", calib_exp_name)
    emit("infer_exp_name", infer_exp_name)
    emit("ptq_cfg", ptq_cfg_path)
    emit("amads_cfg", amads_cfg_path)
    emit("layer_names_file", layer_names_file)
    emit("top_k", top_k)
    emit("layer_chunk_size", int(exp.get("layer_chunk_size", defaults["layer_chunk_size"])))
    emit("calib_num_prompts", int(exp.get("calib_num_prompts", defaults["calib_num_prompts"])))
    emit("calib_num_sampling_steps", int(exp.get("calib_num_sampling_steps", defaults["calib_num_sampling_steps"])))
    emit("infer_num_sampling_steps", int(exp.get("infer_num_sampling_steps", defaults["infer_num_sampling_steps"])))
    emit("calib_sampler", exp.get("calib_sampler", defaults["calib_sampler"]))
    emit("layer_score", exp.get("layer_score", defaults["layer_score"]))
    reuse_token_clip_config = exp.get("reuse_token_clip_config", "") or ""
    if not reuse_token_clip_config and reuse_token_clip_from:
        if reuse_token_clip_from not in experiments:
            raise KeyError(f"Unknown reuse_token_clip_from: {reuse_token_clip_from}")
        provider = experiments[reuse_token_clip_from]
        provider_calib_exp_name = provider.get("calib_exp_name", "")
        if not provider_calib_exp_name:
            raise ValueError(f"Provider experiment {reuse_token_clip_from} has no calib_exp_name")
        reuse_token_clip_config = f"/home/cuiyifan/data_hw/Exp_data/ViDIT-Q/logs/{provider_calib_exp_name}/token_clip_config.pt"
    emit("reuse_token_clip_from", reuse_token_clip_from)
    emit("reuse_token_clip_config", reuse_token_clip_config)
    emit("model_cfg", paths["model_cfg"])
    emit("ckpt_path", paths["ckpt_path"])
    emit("text_embeds", paths["text_embeds"])
    emit("calib_prompt_path", paths["calib_prompt_path"])
    emit("infer_prompt_path", paths["infer_prompt_path"])
    emit("summary_csv", paths["summary_csv"])
    emit("calib_data_path", paths["calib_data_path"])


if __name__ == "__main__":
    main()
