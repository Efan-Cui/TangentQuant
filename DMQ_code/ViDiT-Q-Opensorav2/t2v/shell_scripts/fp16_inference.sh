CFG=${CFG:-"./t2v/opensorav2/configs/diffusion/inference/t2i2v_256px.py"}
CKPT_PATH=${CKPT_PATH:-"/root/user-data/cyf_data/Model_space/Open-Sora-v2/Open_Sora_v2.safetensors"}
OUTDIR=${OUTDIR:-"/root/user-data/cyf_data/Exp_data/ViDIT-Q/opensorav2_logs/fp16_inference"}
PROMPT_PATH=${PROMPT_PATH:-"./t2v/opensorav2/assets/texts/vbench_prompt.csv"}
BATCH_SIZE=${BATCH_SIZE:-1}
GPU_ID=$1

CUDA_VISIBLE_DEVICES=$GPU_ID python t2v/scripts/opensorav2_inference.py $CFG \
    --ckpt_path $CKPT_PATH \
    --save_dir $OUTDIR \
    --prompt_path $PROMPT_PATH \
    --batch_size $BATCH_SIZE
