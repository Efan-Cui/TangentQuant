# TangentQuant on OpenSora 1.0

This guide is for anonymous review. It contains only relative paths and environment variables.

## Directory Layout

```text
${PROJECT_ROOT}/
  TangentQuant-Opensorav1/   # proposed TangentQuant implementation for OpenSora 1.0
  other_exp/                 # baseline implementations for OpenSora 1.0
  TangentQuant-Opensorav2/   # OpenSora 2.0 experiments
```

Run all OpenSora 1.0 TangentQuant commands from `TangentQuant-Opensorav1` unless a baseline command explicitly says `other_exp`.

## Path Variables

```bash
export PROJECT_ROOT=/path/to/anonymous_code_root
export MODEL_ROOT=/path/to/pretrained_models
export EXP_ROOT=/path/to/experiment_outputs
```

Expected OpenSora 1.0 checkpoint:

```text
${MODEL_ROOT}/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth
```

The scripts also accept direct overrides such as `CKPT_PATH`, `CALIB_DATA_DIR`, `OUTDIR`, and `SAVE_DIR`.

## Environment Setup

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav1
conda create -n tangentquant-v1 python=3.10
conda activate tangentquant-v1

conda install pytorch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r t2v/requirements_opensora.txt
pip install -r t2v/requirements_qdiff.txt
pip install packaging ninja
pip install flash-attn --no-build-isolation
pip install xformers==0.0.23

pip install -e .
cd t2v
pip install -e .
cd ..
```

## TangentQuant Reproduction

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav1

# 1. FP16 generation baseline.
bash ./t2v/shell_scripts/fp16_inference.sh 0

# 2. Build calibration data.
bash ./t2v/shell_scripts/get_calib_data.sh 0

# 3. Calibrate TangentQuant W4A4 / W4A6.
bash ./t2v/shell_scripts/calib.sh 0 adaround_tdr_w4a4
bash ./t2v/shell_scripts/calib.sh 0 adaround_tdr_w4a6

# 4. Quantized inference.
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 0 adaround_tdr_w4a4
bash ./t2v/shell_scripts/quant_inference_w4a6.sh 0 adaround_tdr_w4a6
```

If you prefer explicit commands, use:

```bash
CUDA_VISIBLE_DEVICES=0 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
  --ckpt_path ${MODEL_ROOT}/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
  --calib_config ./t2v/configs/quant/opensora/adaround_tdr_w4a4.yaml \
  --outdir ${EXP_ROOT}/TangentQuant-Opensorav1/logs_100steps/adaround_tdr_w4a4 \
  --calib_data ${EXP_ROOT}/TangentQuant-Opensorav1/calib_data/calib_data.pt \
  --part_fp \
  --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
  --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
  --precompute_text_embeds ./t2v/utils_files/text_embeds.pth
```

## OpenSora 1.0 Baselines

The baseline OpenSora 1.0 implementations are kept in `other_exp`.

```bash
cd ${PROJECT_ROOT}/other_exp

# FP16 and calibration data.
bash ./t2v/shell_scripts/fp16_inference.sh 0
bash ./t2v/shell_scripts/get_calib_data.sh 0

# baseline quantization.
bash ./t2v/shell_scripts/ptq.sh 0 viditq_w4a4
bash ./t2v/shell_scripts/ptq.sh 1 viditq_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 0 viditq_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 1 viditq_w4a6

# SmoothQuant baseline.
bash ./t2v/shell_scripts/ptq.sh 0 smoothquant_w4a4
bash ./t2v/shell_scripts/ptq.sh 0 smoothquant_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 0 smoothquant_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 0 smoothquant_w4a6

# QuaRot baseline.
bash ./t2v/shell_scripts/ptq.sh 0 quarot_w4a4
bash ./t2v/shell_scripts/ptq.sh 4 quarot_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 3 quarot_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 4 quarot_w4a6
```

## VBench Evaluation

Prepare videos into the VBench folder layout, then run VBench:

```bash
python ${PROJECT_ROOT}/TangentQuant-Opensorav1/eval/video/Vbench/video_split.py \
  --base-dir ${EXP_ROOT}/TangentQuant-Opensorav1/logs_100steps/adaround_tdr_w4a6 \
  --prompt-dir ${PROJECT_ROOT}/TangentQuant-Opensorav1/t2v/assets/texts/vbench_prompt

cd ${PROJECT_ROOT}/TangentQuant-Opensorav1/eval/video/Vbench
VIDEO_PATH=${EXP_ROOT}/TangentQuant-Opensorav1/logs_100steps/adaround_tdr_w4a6/processed_videos \
OUTPUT=${EXP_ROOT}/evaluation_results/TangentQuant-Opensorav1/adaround_tdr_w4a6 \
CUDA_VISIBLE_DEVICES=0 bash ./main.sh
```

## Minimal Smoke Check

A lightweight check before long runs:

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav1
CKPT_PATH=${MODEL_ROOT}/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
OUTDIR=${EXP_ROOT}/smoke/TangentQuant-Opensorav1/fp16 \
bash ./t2v/shell_scripts/fp16_inference.sh 0
```
