EXP_NAME=${2:-"adaround_delta_tdr_delta_only_w4a6"}

CFG="./t2v/configs/quant/opensora/16x512x512_100steps.py" # the opensora config
CKPT_PATH="/home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth"  # your path of splited ckpt
OUTDIR="/home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/$EXP_NAME"  # your path of the calibration result
GPU_ID=$1
MP_W_CONFIG="./t2v/configs/quant/opensora/weight_4.yaml"
MP_A_CONFIG="./t2v/configs/quant/opensora/act_16.yaml" # the mixed precision config of act

# quant inference
CUDA_VISIBLE_DEVICES=$GPU_ID python t2v/scripts/quant_txt2video.py $CFG \
    --outdir $OUTDIR --ckpt_path $CKPT_PATH  \
    --dataset_type opensora \
    --part_fp \
    --skip_quant_act \
    --time_mp_config_weight $MP_W_CONFIG \
    --time_mp_config_act $MP_A_CONFIG \
    --prompt_path ./t2v/assets/texts/vbench_prompt.txt 
    # --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

    

        
