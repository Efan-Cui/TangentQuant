EXP_NAME=${2:-"w8a8_ptqd"}

CFG="./t2v/configs/quant/opensora/16x512x512_100steps.py" # the opensora config
Q_CFG="./t2v/configs/quant/opensora/$EXP_NAME.yaml"
CKPT_PATH="/home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth"  # your path of splited ckpt
OUTDIR="/home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/$EXP_NAME"  # your path of the w8a8 ptq result
GPU_ID=$1
# SAVE_DIR="W8A8_ptq"  # your path to save generated, leave blank to save at $OUTDIR/generated_videos

# quant inference
CUDA_VISIBLE_DEVICES=$GPU_ID python t2v/scripts/quant_txt2video.py $CFG \
    --outdir $OUTDIR --ckpt_path $CKPT_PATH --ptq_config $Q_CFG \
    --dataset_type opensora \
    --part_fp \
    --prompt_path ./t2v/assets/texts/vbench_prompt.txt
    # --precompute_text_embeds ./t2v/utils_files/text_embeds.pth
    # --prompt_path t2v/assets/texts/t2v_samples_10.txt
    # --prompt_path /home/cuiyifan/data_hw/DMQ_code/Q-VDIT/t2v/assets/texts/vbench_prompt.txt
    # --save_dir $SAVE_DIR \
