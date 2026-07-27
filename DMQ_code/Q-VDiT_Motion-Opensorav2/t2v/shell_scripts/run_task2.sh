#!/bin/bash
# set -e 表示如果任何一行命令报错，脚本就会立刻停止，不会继续往下跑
set -e

echo ">>> 开始执行任务 1:  ..."
CUDA_VISIBLE_DEVICES=1 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/adaround_delta_timestep_delta_alpha_w4a6.yaml \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/adaround_delta_timestep_delta_alpha_w4a6 \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_6.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

echo ">>> 开始执行任务 2:  ..."
bash ./t2v/shell_scripts/quant_inference_w4a6-2.sh 1

echo ">>> 所有任务执行完毕！"