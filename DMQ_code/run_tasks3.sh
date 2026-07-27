#!/bin/bash
# set -e 表示如果任何一行命令报错，脚本就会立刻停止，不会继续往下跑
set -e

echo ">>> 开始执行任务 1:  ..."
CUDA_VISIBLE_DEVICES=4 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /home/cuiyifan/data_hw/Model_space/split_ckpt/OpenSora-v1-HQ-16x512x512-split.pth \
    --calib_config ./t2v/configs/quant/opensora/adaround_tdr_w4a4_lam100.yaml \
    --outdir /home/cuiyifan/data_hw/Exp_data/Q-VDIT/logs_100steps/adaround_tdr_w4a4_lam100 \
    --calib_data /home/cuiyifan/data_hw/Exp_data/ViDIT-Q/logs/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

echo ">>> 开始执行任务 2:  ..."
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 4 adaround_tdr_w4a4_lam100


echo ">>> 所有任务执行完毕！"