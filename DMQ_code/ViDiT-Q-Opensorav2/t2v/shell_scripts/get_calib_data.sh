CFG=${CFG:-"./t2v/opensorav2/configs/diffusion/inference/t2i2v_256px.py"}
CKPT_PATH=${CKPT_PATH:-"/root/user-data/cyf_data/Model_space/Open-Sora-v2/Open_Sora_v2.safetensors"}
GPU_ID=$1
CALIB_DATA_DIR=${CALIB_DATA_DIR:-"/root/user-data/cyf_data/Exp_data/ViDIT-Q/opensorav2_logs/calib_data"}
PROMPT_PATH=${PROMPT_PATH:-"./t2v/opensorav2/assets/texts/t2v_samples_10.csv"}
DATA_NUM=${DATA_NUM:-10}
BATCH_SIZE=${BATCH_SIZE:-2}

CUDA_VISIBLE_DEVICES=$GPU_ID python t2v/scripts/opensorav2_get_calib_data.py $CFG \
    --ckpt_path $CKPT_PATH \
    --data_num $DATA_NUM \
    --outdir $CALIB_DATA_DIR \
    --save_dir $CALIB_DATA_DIR \
    --prompt_path $PROMPT_PATH \
    --batch_size $BATCH_SIZE
