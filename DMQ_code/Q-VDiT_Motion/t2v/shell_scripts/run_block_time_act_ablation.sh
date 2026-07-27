#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"

CFG="${CFG:-./t2v/configs/quant/opensora/16x512x512_100steps.py}"
CKPT_PATH="${CKPT_PATH:-/root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth}"
CALIB_CONFIG="${CALIB_CONFIG:-./t2v/configs/quant/opensora/baseline_a4_08_block_time.yaml}"
CALIB_DATA="${CALIB_DATA:-/root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt}"
LOG_ROOT="${LOG_ROOT:-/root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps}"
BASE_EXP_NAME="${BASE_EXP_NAME:-baseline_a4_08_block_time}"
BASE_OUT="${BASE_OUT:-$LOG_ROOT/$BASE_EXP_NAME}"
EXP_ROOT="${EXP_ROOT:-$LOG_ROOT/block_time_act_ablation}"

MP_W_CONFIG="${MP_W_CONFIG:-./t2v/configs/quant/opensora/weight_4.yaml}"
MP_A_CONFIG="${MP_A_CONFIG:-./t2v/configs/quant/opensora/act_4.yaml}"
PROMPT_PATH="${PROMPT_PATH:-./t2v/assets/texts/t2v_samples_10.txt}"
PRECOMPUTE_TEXT_EMBEDS="${PRECOMPUTE_TEXT_EMBEDS:-}"

MAP_BATCH_SIZE="${MAP_BATCH_SIZE:-4}"
CALIB_BATCH_SIZE="${CALIB_BATCH_SIZE:-4}"
MAP_LOG_EVERY="${MAP_LOG_EVERY:-5}"
RANDOM_SEEDS="${RANDOM_SEEDS:-0 1 2 3 4 5 6 7 8 9}"

RUN_BUILD_MAP="${RUN_BUILD_MAP:-1}"
RUN_CALIB="${RUN_CALIB:-1}"
RUN_VARIANTS="${RUN_VARIANTS:-1}"
RUN_INFER="${RUN_INFER:-1}"
FORCE="${FORCE:-0}"

mkdir -p "$BASE_OUT" "$EXP_ROOT"

run_cmd() {
    echo
    echo ">>> $*"
    "$@"
}

build_topk_map() {
    local map_path="$BASE_OUT/block_time_act_map.pt"
    if [[ "$RUN_BUILD_MAP" != "1" ]]; then
        echo ">>> Skip map build: RUN_BUILD_MAP=$RUN_BUILD_MAP"
        return
    fi
    if [[ "$FORCE" != "1" && -f "$map_path" ]]; then
        echo ">>> Reuse existing topk map: $map_path"
        return
    fi
    run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python t2v/scripts/build_block_time_act_map.py \
        "$CFG" \
        --ckpt_path "$CKPT_PATH" \
        --calib_config "$CALIB_CONFIG" \
        --calib_data "$CALIB_DATA" \
        --outdir "$BASE_OUT" \
        --selection topk \
        --batch_size "$MAP_BATCH_SIZE" \
        --calib_batch_size "$CALIB_BATCH_SIZE" \
        --log_every "$MAP_LOG_EVERY"
}

run_calibration() {
    local ckpt_path="$BASE_OUT/ckpt.pth"
    if [[ "$RUN_CALIB" != "1" ]]; then
        echo ">>> Skip calibration: RUN_CALIB=$RUN_CALIB"
        return
    fi
    if [[ "$FORCE" != "1" && -f "$ckpt_path" ]]; then
        echo ">>> Reuse existing calibration checkpoint: $ckpt_path"
        return
    fi

    local extra_args=()
    if [[ -n "$PRECOMPUTE_TEXT_EMBEDS" ]]; then
        extra_args+=(--precompute_text_embeds "$PRECOMPUTE_TEXT_EMBEDS")
    elif [[ -f ./t2v/utils_files/text_embeds.pth ]]; then
        extra_args+=(--precompute_text_embeds ./t2v/utils_files/text_embeds.pth)
    fi

    run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python t2v/scripts/calib.py "$CFG" \
        --ckpt_path "$CKPT_PATH" \
        --calib_config "$CALIB_CONFIG" \
        --outdir "$BASE_OUT" \
        --calib_data "$CALIB_DATA" \
        --part_fp \
        --time_mp_config_weight "$MP_W_CONFIG" \
        --time_mp_config_act "$MP_A_CONFIG" \
        "${extra_args[@]}"
}

make_variant() {
    local name="$1"
    local selection="$2"
    local seed="${3:-}"
    local outdir="$EXP_ROOT/$name"
    mkdir -p "$outdir"

    local args=(--source_map "$BASE_OUT/block_time_act_map.pt" --selection "$selection" --output "$outdir/block_time_act_map.pt")
    if [[ -n "$seed" ]]; then
        args+=(--seed "$seed")
    fi

    if [[ "$FORCE" != "1" && -f "$outdir/block_time_act_map.pt" ]]; then
        echo ">>> Reuse existing variant map: $outdir/block_time_act_map.pt"
    else
        run_cmd python t2v/scripts/make_block_time_act_map_variant.py "${args[@]}"
    fi
}

make_variants() {
    if [[ "$RUN_VARIANTS" != "1" ]]; then
        echo ">>> Skip variant maps: RUN_VARIANTS=$RUN_VARIANTS"
        return
    fi

    make_variant all_a4 all_base
    make_variant all_a6 all_high
    make_variant ours_a4_08 topk

    for seed in $RANDOM_SEEDS; do
        make_variant "random_a4_08_seed${seed}" random "$seed"
    done
}

prepare_quant_artifacts() {
    local outdir="$1"
    if [[ ! -f "$BASE_OUT/config.yaml" ]]; then
        echo "Missing base config: $BASE_OUT/config.yaml" >&2
        exit 1
    fi
    if [[ ! -f "$BASE_OUT/ckpt.pth" ]]; then
        echo "Missing base checkpoint: $BASE_OUT/ckpt.pth" >&2
        exit 1
    fi
    ln -sfn "$BASE_OUT/config.yaml" "$outdir/config.yaml"
    ln -sfn "$BASE_OUT/ckpt.pth" "$outdir/ckpt.pth"
}

has_generated_videos() {
    local outdir="$1"
    local video_dir="$outdir/generated_videos_opensora"
    [[ -d "$video_dir" ]] || return 1
    local first_file=""
    first_file="$(find "$video_dir" -mindepth 1 -print -quit)"
    [[ -n "$first_file" ]]
}

run_inference_one() {
    local name="$1"
    local outdir="$EXP_ROOT/$name"
    prepare_quant_artifacts "$outdir"

    if [[ "$FORCE" != "1" ]] && has_generated_videos "$outdir"; then
        echo ">>> Reuse existing inference videos: $outdir/generated_videos_opensora"
        return
    fi

    local extra_args=()
    if [[ -n "$PRECOMPUTE_TEXT_EMBEDS" ]]; then
        extra_args+=(--precompute_text_embeds "$PRECOMPUTE_TEXT_EMBEDS")
    fi

    run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python t2v/scripts/quant_txt2video.py "$CFG" \
        --outdir "$outdir" \
        --ckpt_path "$CKPT_PATH" \
        --dataset_type opensora \
        --part_fp \
        --time_mp_config_weight "$MP_W_CONFIG" \
        --time_mp_config_act "$MP_A_CONFIG" \
        --prompt_path "$PROMPT_PATH" \
        "${extra_args[@]}"
}

run_inference_all() {
    if [[ "$RUN_INFER" != "1" ]]; then
        echo ">>> Skip inference: RUN_INFER=$RUN_INFER"
        return
    fi

    run_inference_one all_a4
    run_inference_one all_a6
    run_inference_one ours_a4_08

    for seed in $RANDOM_SEEDS; do
        run_inference_one "random_a4_08_seed${seed}"
    done
}

echo ">>> GPU_ID=$GPU_ID"
echo ">>> BASE_OUT=$BASE_OUT"
echo ">>> EXP_ROOT=$EXP_ROOT"
echo ">>> RANDOM_SEEDS=$RANDOM_SEEDS"

build_topk_map
run_calibration
make_variants
run_inference_all

echo
echo ">>> Block-time activation ablation finished."
echo ">>> Results are under: $EXP_ROOT"
