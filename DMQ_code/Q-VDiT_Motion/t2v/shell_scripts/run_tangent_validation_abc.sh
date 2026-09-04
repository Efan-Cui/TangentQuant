#!/usr/bin/env bash
set -euo pipefail

# Reuse the three existing models and generate the inputs/tables/figures for
# Experiments A, B, and C. All paths and run sizes can be overridden via env.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN=${PYTHON_BIN:-/home/maozq/miniconda3/envs/tangent/bin/python}
CONFIG=${CONFIG:-./t2v/configs/quant/opensora/16x512x512_100steps.py}
FP_CKPT=${FP_CKPT:-/home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth}
BASELINE_QUANT_DIR=${BASELINE_QUANT_DIR:-/home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/naive_w4a4}
TANGENT_QUANT_DIR=${TANGENT_QUANT_DIR:-/home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/tangent_w4a4}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc}
PROMPT_PATH=${PROMPT_PATH:-./t2v/assets/texts/t2v_samples_10.txt}
TEXT_EMBEDS=${TEXT_EMBEDS:-./t2v/utils_files/text_embeds.pth}
WEIGHT_MP_CONFIG=${WEIGHT_MP_CONFIG:-./t2v/configs/quant/opensora/weight_4.yaml}
ACT_MP_CONFIG=${ACT_MP_CONFIG:-./t2v/configs/quant/opensora/act_4.yaml}

FP_GPU=${FP_GPU:-3}
QUANT_GPU=${QUANT_GPU:-0}
NUM_VIDEOS=${NUM_VIDEOS:-10}
BATCH_SIZE=${BATCH_SIZE:-1}
VAE_MICRO_BATCH_SIZE=${VAE_MICRO_BATCH_SIZE:-1}
STEP_INDICES=${STEP_INDICES:-0,12,25,37,50,62,74,87,99}
SEED=${SEED:-42}
RUN_COLLECTION=${RUN_COLLECTION:-1}
RUN_VIDEOS=${RUN_VIDEOS:-1}
RUN_ANALYSIS=${RUN_ANALYSIS:-1}
REUSE_FP_TENSORS=${REUSE_FP_TENSORS:-0}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-2000}
STATE_MATCH_THRESHOLD=${STATE_MATCH_THRESHOLD:-0.05}

FP_OBS="$OUTPUT_ROOT/fp16"
BASELINE_REPLAY="$OUTPUT_ROOT/baseline_replay"
TANGENT_REPLAY="$OUTPUT_ROOT/tangent_replay"
BASELINE_FREE="$OUTPUT_ROOT/baseline_free_run"
TANGENT_FREE="$OUTPUT_ROOT/tangent_free_run"
RESULTS="$OUTPUT_ROOT/results"

common_args=(
    "$CONFIG"
    --ckpt_path "$FP_CKPT"
    --prompt_path "$PROMPT_PATH"
    --batch_size "$BATCH_SIZE"
    --vae_micro_batch_size "$VAE_MICRO_BATCH_SIZE"
    --num_videos "$NUM_VIDEOS"
    --num_sampling_steps 100
    --step_indices "$STEP_INDICES"
    --seed "$SEED"
    --gpu 0
    --disable_features
)
if [[ -n "$TEXT_EMBEDS" ]]; then
    common_args+=(--precompute_text_embeds "$TEXT_EMBEDS")
fi

quant_args=(
    --part_fp
    --time_mp_config_weight "$WEIGHT_MP_CONFIG"
    --time_mp_config_act "$ACT_MP_CONFIG"
)

mkdir -p "$OUTPUT_ROOT"

if [[ "$RUN_COLLECTION" == "1" ]]; then
    if [[ "$REUSE_FP_TENSORS" == "1" ]]; then
        CUDA_VISIBLE_DEVICES="$FP_GPU" "$PYTHON_BIN" t2v/scripts/decode_observation_videos.py \
            "$CONFIG" \
            --observation_dir "$FP_OBS" \
            --gpu 0 \
            --vae_micro_batch_size "$VAE_MICRO_BATCH_SIZE"
    else
        fp_video_args=()
        if [[ "$RUN_VIDEOS" == "1" ]]; then
            fp_video_args+=(--save_videos)
        fi
        CUDA_VISIBLE_DEVICES="$FP_GPU" "$PYTHON_BIN" t2v/scripts/observe_motion_pattern.py \
            "${common_args[@]}" \
            --mode fp \
            --bit_label FP \
            --outdir "$FP_OBS" \
            "${fp_video_args[@]}"
    fi

    CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON_BIN" t2v/scripts/observe_motion_pattern.py \
        "${common_args[@]}" \
        --mode quant \
        --bit_label Baseline \
        --quant_dir "$BASELINE_QUANT_DIR" \
        --replay_fp_dir "$FP_OBS" \
        --outdir "$BASELINE_REPLAY" \
        "${quant_args[@]}"

    CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON_BIN" t2v/scripts/observe_motion_pattern.py \
        "${common_args[@]}" \
        --mode quant \
        --bit_label TangentQuant \
        --quant_dir "$TANGENT_QUANT_DIR" \
        --replay_fp_dir "$FP_OBS" \
        --outdir "$TANGENT_REPLAY" \
        "${quant_args[@]}"
fi

if [[ "$RUN_VIDEOS" == "1" && "$RUN_COLLECTION" == "1" ]]; then
    CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON_BIN" t2v/scripts/observe_motion_pattern.py \
        "${common_args[@]}" \
        --mode quant \
        --bit_label Baseline \
        --quant_dir "$BASELINE_QUANT_DIR" \
        --outdir "$BASELINE_FREE" \
        --save_videos \
        "${quant_args[@]}"

    CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON_BIN" t2v/scripts/observe_motion_pattern.py \
        "${common_args[@]}" \
        --mode quant \
        --bit_label TangentQuant \
        --quant_dir "$TANGENT_QUANT_DIR" \
        --outdir "$TANGENT_FREE" \
        --save_videos \
        "${quant_args[@]}"
fi

if [[ "$RUN_ANALYSIS" == "1" ]]; then
    analysis_args=(
        --fp_dir "$FP_OBS"
        --method_dirs "Baseline=$BASELINE_REPLAY" "TangentQuant=$TANGENT_REPLAY"
        --outdir "$RESULTS"
        --state_match_threshold "$STATE_MATCH_THRESHOLD"
        --bootstrap_samples "$BOOTSTRAP_SAMPLES"
    )
    if [[ "$RUN_VIDEOS" == "1" ]]; then
        analysis_args+=(
            --video_dirs
            "FP=$FP_OBS/generated_videos"
            "Baseline=$BASELINE_FREE/generated_videos"
            "TangentQuant=$TANGENT_FREE/generated_videos"
        )
    fi
    "$PYTHON_BIN" t2v/scripts/analyze_tangent_validation.py "${analysis_args[@]}"
fi

echo "Done. Experiment tables and figures: $RESULTS"
