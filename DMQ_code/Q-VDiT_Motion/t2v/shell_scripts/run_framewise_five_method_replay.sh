#!/usr/bin/env bash
set -euo pipefail

# Generate FP-input replay tensors for QVDiT, QuaRot, and SmoothQuant, then
# plot all five W4A4 methods against the same cached FP16 model inputs.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN=${PYTHON_BIN:-/home/maozq/miniconda3/envs/tangent/bin/python}
CONFIG=${CONFIG:-./t2v/configs/quant/opensora/16x512x512_100steps.py}
FP_CKPT=${FP_CKPT:-/home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth}
PROMPT_PATH=${PROMPT_PATH:-./t2v/assets/texts/t2v_samples_10.txt}
TEXT_EMBEDS=${TEXT_EMBEDS:-./t2v/utils_files/text_embeds.pth}
WEIGHT_MP_CONFIG=${WEIGHT_MP_CONFIG:-./t2v/configs/quant/opensora/weight_4.yaml}
ACT_MP_CONFIG=${ACT_MP_CONFIG:-./t2v/configs/quant/opensora/act_4.yaml}

VALIDATION_ROOT=${VALIDATION_ROOT:-/home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10}
MODEL_ROOT=${MODEL_ROOT:-/home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps}
FP_DIR=${FP_DIR:-$VALIDATION_ROOT/fp16}
BASELINE_REPLAY=${BASELINE_REPLAY:-$VALIDATION_ROOT/baseline_replay}
TANGENT_REPLAY=${TANGENT_REPLAY:-$VALIDATION_ROOT/tangent_replay}
QVDIT_REPLAY=${QVDIT_REPLAY:-$VALIDATION_ROOT/qvdit_replay}
QUAROT_REPLAY=${QUAROT_REPLAY:-$VALIDATION_ROOT/quarot_replay}
SMOOTHQUANT_REPLAY=${SMOOTHQUANT_REPLAY:-$VALIDATION_ROOT/smoothquant_replay}
OUTPUT_DIR=${OUTPUT_DIR:-$VALIDATION_ROOT/results/five_method_framewise}

PROMPT_ID=${PROMPT_ID:-0}
DENOISING_STEP=${DENOISING_STEP:-87}
NUM_VIDEOS=$((PROMPT_ID + 1))
SEED=${SEED:-42}
QVDIT_GPU=${QVDIT_GPU:-2}
QUAROT_GPU=${QUAROT_GPU:-3}
SMOOTHQUANT_GPU=${SMOOTHQUANT_GPU:-4}

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Required file not found: $1" >&2
        exit 1
    fi
}

require_file "$FP_DIR/tensors/$(printf 'sample_%05d.pt' "$PROMPT_ID")"
require_file "$BASELINE_REPLAY/tensors/$(printf 'sample_%05d.pt' "$PROMPT_ID")"
require_file "$TANGENT_REPLAY/tensors/$(printf 'sample_%05d.pt' "$PROMPT_ID")"
for model_name in qvdit_w4a4 quarot_w4a4 smoothquant_w4a4; do
    require_file "$MODEL_ROOT/$model_name/config.yaml"
    require_file "$MODEL_ROOT/$model_name/ckpt.pth"
done

run_replay() {
    local gpu=$1
    local label=$2
    local quant_dir=$3
    local replay_dir=$4

    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" t2v/scripts/observe_motion_pattern.py \
        "$CONFIG" \
        --mode quant \
        --bit_label "$label" \
        --ckpt_path "$FP_CKPT" \
        --quant_dir "$quant_dir" \
        --replay_fp_dir "$FP_DIR" \
        --outdir "$replay_dir" \
        --prompt_path "$PROMPT_PATH" \
        --precompute_text_embeds "$TEXT_EMBEDS" \
        --batch_size 1 \
        --num_videos "$NUM_VIDEOS" \
        --num_sampling_steps 100 \
        --step_indices "$DENOISING_STEP" \
        --seed "$SEED" \
        --gpu 0 \
        --disable_features \
        --part_fp \
        --time_mp_config_weight "$WEIGHT_MP_CONFIG" \
        --time_mp_config_act "$ACT_MP_CONFIG"
}

mkdir -p "$OUTPUT_DIR"
run_replay "$QVDIT_GPU" QVDiT "$MODEL_ROOT/qvdit_w4a4" "$QVDIT_REPLAY" \
    >"$OUTPUT_DIR/qvdit_replay.log" 2>&1 &
qvdit_pid=$!
run_replay "$QUAROT_GPU" QuaRot "$MODEL_ROOT/quarot_w4a4" "$QUAROT_REPLAY" \
    >"$OUTPUT_DIR/quarot_replay.log" 2>&1 &
quarot_pid=$!
run_replay "$SMOOTHQUANT_GPU" SmoothQuant "$MODEL_ROOT/smoothquant_w4a4" "$SMOOTHQUANT_REPLAY" \
    >"$OUTPUT_DIR/smoothquant_replay.log" 2>&1 &
smoothquant_pid=$!

status=0
wait "$qvdit_pid" || status=1
wait "$quarot_pid" || status=1
wait "$smoothquant_pid" || status=1
if [[ "$status" != 0 ]]; then
    echo "At least one replay failed. Inspect $OUTPUT_DIR/*_replay.log" >&2
    exit "$status"
fi

"$PYTHON_BIN" t2v/scripts/plot_framewise_state_tangent_error.py \
    --fp-dir "$FP_DIR" \
    --method-dirs \
    "ViDiT-Q=$BASELINE_REPLAY" \
    "Q-VDiT=$QVDIT_REPLAY" \
    "QuaRot=$QUAROT_REPLAY" \
    "SmoothQuant=$SMOOTHQUANT_REPLAY" \
    "TangentQuant=$TANGENT_REPLAY" \
    --prompt-id "$PROMPT_ID" \
    --denoising-step "$DENOISING_STEP" \
    --illustrative-tangentquant-scale 0.90 \
    --output-dir "$OUTPUT_DIR"

echo "Five-method frame-wise plot written to $OUTPUT_DIR"
