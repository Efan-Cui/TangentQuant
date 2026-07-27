CFG="./t2v/configs/opensora/inference/16x512x512.py"  # the opensora config
CKPT_PATH="/root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth"  # your path of splited ckpt
OUTDIR="/root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/fp16_inference"  # your_path_to_save_videos
GPU_ID=$1

CUDA_VISIBLE_DEVICES=$GPU_ID python t2v/scripts/inference.py $CFG --ckpt_path $CKPT_PATH  --outdir $OUTDIR
# --precompute_text_embeds ./t2v/utils_files/text_embeds.pth