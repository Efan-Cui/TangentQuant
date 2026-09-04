import argparse
import os

import yaml


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment_yaml",
        type=str,
        default="./t2v/configs/quant/opensora/fat_dynamic_bit_v2_exp1_joint_top96_clip_experiment.yaml",
    )
    args = parser.parse_args()

    with open(args.experiment_yaml, "r") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    exp = cfg["experiment"]
    ptq_cfg = cfg["ptq"]
    amads_cfg = cfg["amads"]

    generated_dir = paths["generated_dir"]
    _ensure_dir(generated_dir)

    layer_names_file = os.path.join(generated_dir, f'layer_names_top{exp["top_k"]}_clip.txt')
    ptq_cfg_path = os.path.join(generated_dir, f'{exp["ptq_exp_name"]}.yaml')
    amads_cfg_path = os.path.join(generated_dir, f'{exp["calib_exp_name"]}.yaml')

    ptq_yaml = {
        "part_fp_list": paths["part_fp_list"],
        "model": {
            "model_id": "opensora",
            "model_type": "opensora",
        },
        "conditional": ptq_cfg.get("conditional", True),
        "cfg_split": ptq_cfg.get("cfg_split", True),
        "calib_data": ptq_cfg["calib_data"],
        "quant": ptq_cfg["quant"],
        "resume_with_w_quantized": ptq_cfg.get("resume_with_w_quantized", {"path": None}),
    }

    quant_bits = amads_cfg.get("quant_bits", "auto")
    if quant_bits == "auto":
        quant_bits = int(ptq_cfg["quant"]["activation"]["quantizer"]["n_bits"])

    amads_yaml = {
        "amads": {
            "enable": True,
            "layer_names_file": layer_names_file,
            "max_token_vectors_per_entry": amads_cfg["max_token_vectors_per_entry"],
            "token_sample_seed": amads_cfg["token_sample_seed"],
            "hybrid_n_samples": amads_cfg["hybrid_n_samples"],
            "hybrid_top_k": amads_cfg["hybrid_top_k"],
            "quant_bits": int(quant_bits),
            "search_mode": amads_cfg["search_mode"],
            "search_grid_start": amads_cfg["search_grid_start"],
            "search_grid_end": amads_cfg["search_grid_end"],
            "search_grid_steps": amads_cfg["search_grid_steps"],
            "coarse_grid_step": amads_cfg["coarse_grid_step"],
            "fine_grid_radius": amads_cfg["fine_grid_radius"],
            "fine_grid_step": amads_cfg["fine_grid_step"],
            "search_grid_batch_size": amads_cfg["search_grid_batch_size"],
        },
        "token_clip": {"enable": True},
    }

    with open(ptq_cfg_path, "w") as f:
        yaml.safe_dump(ptq_yaml, f, sort_keys=False)
    with open(amads_cfg_path, "w") as f:
        yaml.safe_dump(amads_yaml, f, sort_keys=False)

    print(f"experiment_yaml={args.experiment_yaml}")
    print(f"generated_dir={generated_dir}")
    print(f"ptq_cfg={ptq_cfg_path}")
    print(f"amads_cfg={amads_cfg_path}")
    print(f"layer_names_file={layer_names_file}")
    print(f"ptq_exp_name={exp['ptq_exp_name']}")
    print(f"calib_exp_name={exp['calib_exp_name']}")
    print(f"baseline_exp_name={exp['baseline_exp_name']}")
    print(f"clip_exp_name={exp['clip_exp_name']}")
    print(f"top_k={exp['top_k']}")
    print(f"layer_chunk_size={exp['layer_chunk_size']}")
    print(f"calib_num_prompts={exp['calib_num_prompts']}")
    print(f"calib_num_sampling_steps={exp['calib_num_sampling_steps']}")
    print(f"infer_num_sampling_steps={exp['infer_num_sampling_steps']}")
    print(f"calib_sampler={exp['calib_sampler']}")
    print(f"layer_score={exp['layer_score']}")
    print(f"reuse_token_clip_config={exp.get('reuse_token_clip_config', '') or ''}")
    print(f"model_cfg={paths['model_cfg']}")
    print(f"ckpt_path={paths['ckpt_path']}")
    print(f"text_embeds={paths['text_embeds']}")
    print(f"calib_prompt_path={paths['calib_prompt_path']}")
    print(f"infer_prompt_path={paths['infer_prompt_path']}")
    print(f"summary_csv={paths['summary_csv']}")


if __name__ == "__main__":
    main()
