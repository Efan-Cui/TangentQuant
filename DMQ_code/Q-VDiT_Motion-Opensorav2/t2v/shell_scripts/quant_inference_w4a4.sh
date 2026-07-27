#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${1:?Usage: bash t2v/shell_scripts/quant_inference_w4a4.sh <gpu_id> [exp_name]}
EXP_NAME=${2:-"qvdit_w4a4"}

CFG=${CFG:-"./t2v/opensorav2/configs/diffusion/inference/t2i2v_256px.py"}
Q_CFG=${Q_CFG:-"./t2v/configs/quant/opensora/$EXP_NAME.yaml"}
CKPT_PATH=${CKPT_PATH:-"/root/user-data/cyf_data/Model_space/Open-Sora-v2/Open_Sora_v2.safetensors"}
OUTDIR=${OUTDIR:-"/root/user-data/cyf_data/Exp_data/Q-VDIT/opensorav2_logs/$EXP_NAME"}
QUANT_CKPT=${QUANT_CKPT:-"$OUTDIR/ckpt.pth"}
PROMPT_PATH=${PROMPT_PATH:-"./t2v/opensorav2/assets/texts/vbench_prompt.csv"}
BATCH_SIZE=${BATCH_SIZE:-1}

CUDA_VISIBLE_DEVICES=$GPU_ID python t2v/scripts/opensorav2_quant_txt2video.py "$CFG" \
    --outdir "$OUTDIR" \
    --save_dir "$OUTDIR/generated_videos" \
    --ckpt_path "$CKPT_PATH" \
    --ptq_config "$Q_CFG" \
    --quant_ckpt "$QUANT_CKPT" \
    --part_fp true \
    --prompt_path "$PROMPT_PATH" \
    --batch_size "$BATCH_SIZE"
