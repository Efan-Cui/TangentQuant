#!/bin/bash
# set -e 表示如果任何一行命令报错，脚本就会立刻停止，不会继续往下跑
set -e

echo ">>> 开始执行任务 1: ptq.sh 0 adaround_alpha_only_w4a4"
bash ./t2v/shell_scripts/ptq.sh 0 adaround_alpha_only_w4a4

echo ">>> 开始执行任务 2: quant_inference.sh 0,2 adaround_alpha_only_w4a4"
bash ./t2v/shell_scripts/quant_inference.sh 0,2 adaround_alpha_only_w4a4
echo ">>> 所有任务执行完毕！"
