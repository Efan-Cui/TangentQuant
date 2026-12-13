# TangentQuant on OpenSora 2.0

This guide is for anonymous review. It contains only relative paths and environment variables.

## Directory Layout

```text
${PROJECT_ROOT}/
  TangentQuant-Opensorav1/   # OpenSora 1.0 experiments
  TangentQuant-Opensorav2/   # proposed TangentQuant and baselines for OpenSora 2.0
  other_exp/                 # additional OpenSora 1.0 baselines
```

Run all commands below from `TangentQuant-Opensorav2` unless noted otherwise.

## Path Variables

```bash
export PROJECT_ROOT=/path/to/anonymous_code_root
export MODEL_ROOT=/path/to/Open-Sora-v2
export EXP_ROOT=/path/to/experiment_outputs
export TENSORNVME_HOME=/path/to/tensornvme
```

Expected OpenSora 2.0 model files:

```text
${MODEL_ROOT}/Open_Sora_v2.safetensors
${MODEL_ROOT}/hunyuan_vae.safetensors
${MODEL_ROOT}/google/t5-v1_1-xxl
${MODEL_ROOT}/openai/clip-vit-large-patch14
${MODEL_ROOT}/flux1-dev.safetensors
${MODEL_ROOT}/flux1-dev-ae.safetensors
```

The OpenSora 2.0 configs read `MODEL_ROOT` when it is set. The shell scripts also accept `CKPT_PATH`, `CALIB_DATA_DIR`, `OUTDIR`, `PROMPT_PATH`, `BATCH_SIZE`, and `QUANT_CKPT` overrides.

## Environment Setup

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav2
conda create -n tangentquant-v2 python=3.10
conda activate tangentquant-v2

conda install pytorch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r t2v/requirements_qdiff.txt
pip install packaging ninja
pip install flash-attn --no-build-isolation
pip install xformers==0.0.23

pip install -e .
cd ./t2v/opensorav2
pip install -v .
pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
pip install flash-attn --no-build-isolation
cd ../..
```

## FP16 Inference

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav2
bash ./t2v/shell_scripts/fp16_inference.sh 0
```

Single-prompt inference without the wrapper:

```bash
torchrun --nproc_per_node 1 --standalone t2v/opensorav2/scripts/diffusion/inference.py \
  t2v/opensorav2/configs/diffusion/inference/t2i2v_256px.py \
  --save-dir ${EXP_ROOT}/TangentQuant-Opensorav2/fp16 \
  --prompt "raining, sea"
```

CSV inference:

```bash
export LD_LIBRARY_PATH=${TENSORNVME_HOME}/lib:${LD_LIBRARY_PATH}
torchrun --nproc_per_node 1 --standalone t2v/opensorav2/scripts/diffusion/inference.py \
  t2v/opensorav2/configs/diffusion/inference/t2i2v_256px.py \
  --save-dir ${EXP_ROOT}/TangentQuant-Opensorav2/fp16 \
  --dataset.data-path t2v/opensorav2/assets/texts/vbench_prompt.csv
```

## Calibration Assets

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav2
bash ./t2v/shell_scripts/get_calib_data.sh 0

CFG=./t2v/opensorav2/configs/diffusion/inference/t2i2v_256px.py
PROMPT_PATH=./t2v/opensorav2/assets/texts/t2v_samples_10.csv
OUTDIR=${EXP_ROOT}/TangentQuant-Opensorav2/fp16_inference/utils_files
CUDA_VISIBLE_DEVICES=0 python t2v/scripts/opensorav2_get_text_embeds.py ${CFG} \
  --prompt_path ${PROMPT_PATH} \
  --num_videos 10 \
  --batch_size 2 \
  --outdir ${OUTDIR}/text_embeds \
  --text_embeds_path ${OUTDIR}/text_embeds/text_embeds.pth
```

## TangentQuant Reproduction

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav2

# Calibrate TangentQuant W4A4 / W4A6.
bash ./t2v/shell_scripts/ptq.sh 0 adaround_tdr_w4a4
bash ./t2v/shell_scripts/ptq.sh 0 adaround_tdr_w4a6

# Quantized inference.
bash ./t2v/shell_scripts/quant_inference.sh 0 adaround_tdr_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 0 adaround_tdr_w4a6
```

For 768px quantized inference:

```bash
bash ./t2v/shell_scripts/quant_inference768.sh 0 adaround_tdr_w4a4
bash ./t2v/shell_scripts/quant_inference768.sh 0 adaround_tdr_w4a6
```

## OpenSora 2.0 Baselines

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav2

# baseline quantization.
bash ./t2v/shell_scripts/ptq.sh 0 viditq_w4a4
bash ./t2v/shell_scripts/ptq.sh 0 viditq_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 0 viditq_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 0 viditq_w4a6

# SmoothQuant baseline.
bash ./t2v/shell_scripts/ptq.sh 0 smoothquant_w4a4
bash ./t2v/shell_scripts/ptq.sh 0 smoothquant_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 0 smoothquant_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 0 smoothquant_w4a6

# QuaRot baseline.
bash ./t2v/shell_scripts/ptq.sh 0 quarot_w4a4
bash ./t2v/shell_scripts/ptq.sh 0 quarot_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 3 quarot_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 4 quarot_w4a6
```

## VBench Evaluation

Convert OpenSora 2.0 generated files into the VBench folder layout, then run VBench:

```bash
python ${PROJECT_ROOT}/TangentQuant-Opensorav1/eval/video/Vbench/prepare_opensorav2_vbench_inputs.py \
  --source-dir ${EXP_ROOT}/TangentQuant-Opensorav2/opensorav2_logs/adaround_tdr_w4a4/generated_videos/video_256px \
  --prompt-dir ${PROJECT_ROOT}/TangentQuant-Opensorav1/t2v/assets/texts/vbench_prompt

cd ${PROJECT_ROOT}/TangentQuant-Opensorav1/eval/video/Vbench
VIDEO_PATH=${EXP_ROOT}/TangentQuant-Opensorav2/opensorav2_logs/adaround_tdr_w4a4/processed_videos \
OUTPUT=${EXP_ROOT}/evaluation_results/TangentQuant-Opensorav2/adaround_tdr_w4a4 \
CUDA_VISIBLE_DEVICES=0 bash ./main.sh
```

## Minimal Smoke Check

```bash
cd ${PROJECT_ROOT}/TangentQuant-Opensorav2
CKPT_PATH=${MODEL_ROOT}/Open_Sora_v2.safetensors \
OUTDIR=${EXP_ROOT}/smoke/TangentQuant-Opensorav2/fp16 \
PROMPT_PATH=./t2v/opensorav2/assets/texts/t2v_samples_10.csv \
bash ./t2v/shell_scripts/fp16_inference.sh 0
```
