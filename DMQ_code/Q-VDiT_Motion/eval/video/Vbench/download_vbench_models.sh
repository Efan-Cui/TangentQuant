#!/usr/bin/env bash
set -euo pipefail

CACHE_DIR="${VBENCH_CACHE_DIR:-/home/cuiyifan/data_hw/Model_space/vbench_cache}"
HF_MIRROR="${HF_ENDPOINT:-}"

rewrite_hf_url() {
    local url="$1"
    if [[ -n "$HF_MIRROR" && "$url" == https://huggingface.co/* ]]; then
        echo "${HF_MIRROR}${url#https://huggingface.co}"
    else
        echo "$url"
    fi
}

download_file() {
    local url="$1"
    local dst="$2"
    if [[ -f "$dst" ]]; then
        echo "[Skip] $dst"
        return 0
    fi

    mkdir -p "$(dirname "$dst")"
    local final_url
    final_url="$(rewrite_hf_url "$url")"
    echo "[Download] $final_url -> $dst"
    wget -O "$dst" "$final_url"
}

download_zip_and_extract() {
    local url="$1"
    local zip_path="$2"
    local extract_dir="$3"
    local check_path="$4"
    if [[ -e "$check_path" ]]; then
        echo "[Skip] $check_path"
        return 0
    fi

    mkdir -p "$extract_dir"
    echo "[Download] $url -> $zip_path"
    wget -O "$zip_path" "$url"
    echo "[Unzip] $zip_path -> $extract_dir"
    unzip -o "$zip_path" -d "$extract_dir"
    rm -f "$zip_path"
}

clone_repo() {
    local repo_url="$1"
    local dst="$2"
    if [[ -d "$dst/.git" || -d "$dst" ]]; then
        echo "[Skip] $dst"
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    echo "[Clone] $repo_url -> $dst"
    git clone "$repo_url" "$dst"
}

echo "[VBench] CACHE_DIR=$CACHE_DIR"
if [[ -n "$HF_MIRROR" ]]; then
    echo "[VBench] HF_ENDPOINT=$HF_MIRROR"
fi

# main.sh currently used dimensions
download_file \
    "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt" \
    "$CACHE_DIR/clip_model/ViT-L-14.pt"
download_file \
    "https://github.com/LAION-AI/aesthetic-predictor/blob/main/sa_0_4_vit_l_14_linear.pth?raw=true" \
    "$CACHE_DIR/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth"
download_file \
    "https://huggingface.co/spaces/xinyu1205/recognize-anything/resolve/main/tag2text_swin_14m.pth" \
    "$CACHE_DIR/caption_model/tag2text_swin_14m.pth"
download_file \
    "https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth" \
    "$CACHE_DIR/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth"
download_file \
    "https://pjlab-gvm-data.oss-cn-shanghai.aliyuncs.com/internvideo/viclip/ViClip-InternVid-10M-FLT.pth" \
    "$CACHE_DIR/ViCLIP/ViClip-InternVid-10M-FLT.pth"
download_file \
    "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt" \
    "$CACHE_DIR/clip_model/ViT-B-32.pt"
clone_repo \
    "https://github.com/facebookresearch/dino" \
    "$CACHE_DIR/dino_model/facebookresearch_dino_main"
download_file \
    "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth" \
    "$CACHE_DIR/dino_model/dino_vitbase16_pretrain.pth"
download_zip_and_extract \
    "https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip" \
    "$CACHE_DIR/raft_model/models.zip" \
    "$CACHE_DIR/raft_model" \
    "$CACHE_DIR/raft_model/models/raft-things.pth"
download_file \
    "https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth" \
    "$CACHE_DIR/amt_model/amt-s.pth"

# optional dimensions in utils.py
download_file \
    "https://pjlab-gvm-data.oss-cn-shanghai.aliyuncs.com/umt/single_modality/l16_ptk710_ftk710_ftk400_f16_res224.pth" \
    "$CACHE_DIR/umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth"
download_file \
    "https://datarelease.blob.core.windows.net/grit/models/grit_b_densecap_objectdet.pth" \
    "$CACHE_DIR/grit_model/grit_b_densecap_objectdet.pth"

echo "[VBench] All required model files are ready under $CACHE_DIR"
