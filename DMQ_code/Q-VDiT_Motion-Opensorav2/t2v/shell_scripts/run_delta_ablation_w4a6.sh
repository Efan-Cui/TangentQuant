#!/bin/bash
set -e

GPU_ID=${1:-0}

CFG="./t2v/configs/quant/opensora/16x512x512_100steps.py"
CKPT_PATH="/root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth"
CALIB_DATA="/root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt"
BASE_OUTDIR="/root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps"
MP_W_CONFIG="./t2v/configs/quant/opensora/weight_4.yaml"
MP_A_CONFIG="./t2v/configs/quant/opensora/act_6.yaml"
TEXT_EMBEDS="./t2v/utils_files/text_embeds.pth"

EXPERIMENTS=(
    "adaround_delta_tdr_delta_only_w4a6:./t2v/configs/quant/opensora/adaround_delta_tdr_delta_only_w4a6.yaml"
    "adaround_delta_timestep_delta_only_w4a6:./t2v/configs/quant/opensora/adaround_delta_timestep_delta_only_w4a6.yaml"
    "adaround_delta_timestep_delta_alpha_w4a6:./t2v/configs/quant/opensora/adaround_delta_timestep_delta_alpha_w4a6.yaml"
)

for EXP in "${EXPERIMENTS[@]}"; do
    IFS=":" read -r EXP_NAME CALIB_CONFIG <<< "$EXP"
    OUTDIR="$BASE_OUTDIR/$EXP_NAME"

    echo ">>> Running calibration: $EXP_NAME"
    CUDA_VISIBLE_DEVICES=$GPU_ID python t2v/scripts/calib.py "$CFG" \
        --ckpt_path "$CKPT_PATH" \
        --calib_config "$CALIB_CONFIG" \
        --outdir "$OUTDIR" \
        --calib_data "$CALIB_DATA" \
        --part_fp \
        --time_mp_config_weight "$MP_W_CONFIG" \
        --time_mp_config_act "$MP_A_CONFIG" \
        --precompute_text_embeds "$TEXT_EMBEDS"
done

echo ">>> Delta ablation calibration finished."
