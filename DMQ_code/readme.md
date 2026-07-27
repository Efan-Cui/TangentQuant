# ----------------------实验指令说明----------------------------#
# Q-VDiT实验
# 1、获取split_ckpt
python t2v/scripts/split_ckpt.py
# 2、FP16 inference
bash ./t2v/shell_scripts/fp16_inference.sh 0
# 3、Generate calib data
bash ./t2v/shell_scripts/get_calib_data.sh 0
# 4、Calibration Process
bash ./t2v/shell_scripts/calib.sh 3
bash ./t2v/shell_scripts/calib_w4a4.sh  0 ⌛
bash ./t2v/shell_scripts/calib_w4a6.sh  0 ⌛
bash ./t2v/shell_scripts/calib_w4a8.sh  2
# 5、Quantized Model Inference
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 1
bash ./t2v/shell_scripts/quant_inference.sh 0
bash ./t2v/shell_scripts/quant_inference_w4a6.sh 4
# 6、Evaluation Video
## 6.1 Evaluation Preprocessing
python /home/cuiyifan/data_hw/DMQ_code/Q-VDiT/eval/video/Vbench/video_split.py
## 6.2 Conduct an evaluation
CUDA_VISIBLE_DEVICES=4 bash ./main.sh
CUDA_VISIBLE_DEVICES=3 bash ./main2.sh
CUDA_VISIBLE_DEVICES=2 bash ./main3.sh
-----------------------------------------------------------------------------------------------
# ViDiT-Q实验
# FP16推理
bash ./t2v/shell_scripts/fp16_inference.sh 0
# 获取校准数据集
bash ./t2v/shell_scripts/get_calib_data.sh 0
# 伪量化
bash ./t2v/shell_scripts/ptq.sh 0 viditq_w4a4 ✅️
bash ./t2v/shell_scripts/ptq.sh 1 viditq_w4a6 ✅️
bash ./t2v/shell_scripts/ptq.sh 0 viditq_w4a8
# 量化推理
bash ./t2v/shell_scripts/quant_inference.sh 0 viditq_w4a4 ⌛
bash ./t2v/shell_scripts/quant_inference.sh 1 viditq_w4a6 ⌛
bash ./t2v/shell_scripts/quant_inference.sh 0 viditq_w4a8
-----------------------------------------------------------------------------------------------
# Smoothquant实验
# 伪量化
bash ./t2v/shell_scripts/ptq.sh 0 smoothquant_w4a4 ✅️
bash ./t2v/shell_scripts/ptq.sh 3 smoothquant_w4a6 ✅️
bash ./t2v/shell_scripts/ptq.sh 0 smoothquant_w4a8
# 量化推理
bash ./t2v/shell_scripts/quant_inference.sh 0 smoothquant_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 3 smoothquant_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 0 smoothquant_w4a8
-----------------------------------------------------------------------------------------------
# QuaRot实验
# 伪量化
bash ./t2v/shell_scripts/ptq.sh 0 quarot_w4a4
bash ./t2v/shell_scripts/ptq.sh 4 quarot_w4a6
bash ./t2v/shell_scripts/ptq.sh  quarot_w4a8
# 量化推理
bash ./t2v/shell_scripts/quant_inference.sh 3 quarot_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 4 quarot_w4a6
bash ./t2v/shell_scripts/quant_inference.sh 3 quarot_w4a8
-------------------------------------------------------------------------------------------
# fat_tslwc实验
# 伪量化
bash ./t2v/shell_scripts/ptq.sh 3 fat_tslwc_w4a4 ✅️
bash ./t2v/shell_scripts/ptq.sh 3 fat_tslwc_w4a6
bash ./t2v/shell_scripts/ptq.sh 3 fat_tslwc_w4a8
# 量化推理
bash ./t2v/shell_scripts/quant_inference.sh 3 fat_tslwc_w4a4 ⌛
bash ./t2v/shell_scripts/quant_inference.sh 3 fat_tslwc_w4a6
-------------------------------------------------------------------------------------------
# 消融实验
# 伪量化
bash ./t2v/shell_scripts/ptq.sh 4 lwc_w4a4
bash ./t2v/shell_scripts/ptq.sh 2 lwc_w4a4_norecon
bash ./t2v/shell_scripts/ptq.sh 3 tslwc_w4a4

# 量化推理
bash ./t2v/shell_scripts/quant_inference.sh 4 lwc_w4a4
bash ./t2v/shell_scripts/quant_inference.sh 3 lwc_w4a4_norecon
bash ./t2v/shell_scripts/quant_inference.sh 2 tslwc_w4a4

-------------------------------------------------------------------------
消融实验
CUDA_VISIBLE_DEVICES=0 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/adaround_tdr_w4a4.yaml \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/adaround_tdr_w4a4 \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

CUDA_VISIBLE_DEVICES=1 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/adaround_tdr_w4a4-1000.yaml \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/adaround_tdr_w4a4-1000 \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

CUDA_VISIBLE_DEVICES=2 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/adaround_tdr_w4a4-1500.yaml \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/adaround_tdr_w4a4-1500 \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

CUDA_VISIBLE_DEVICES=3 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/adaround_tdr_w4a4-2000.yaml \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/adaround_tdr_w4a4-2000 \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

CUDA_VISIBLE_DEVICES=4 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/adaround_w4a4 \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/adaround_w4a4.yaml \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth

---------------------------

bash ./t2v/shell_scripts/quant_inference.sh 0 adaround_tdr_w4a4-500
bash ./t2v/shell_scripts/quant_inference_w4a6.sh 1
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 0 adaround_w4a4


-------------------------------------------
 CUDA_VISIBLE_DEVICES=0 python t2v/scripts/build_block_time_act_map.py \
    ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/baseline_a4_08_block_time.yaml \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/baseline_a4_08_block_time \
    --selection topk \
    --batch_size 4 \
    --calib_batch_size 4 \
    --log_every 5


CUDA_VISIBLE_DEVICES=0 python t2v/scripts/calib.py ./t2v/configs/quant/opensora/16x512x512_100steps.py \
    --ckpt_path /root/user-data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split-test.pth \
    --calib_config ./t2v/configs/quant/opensora/baseline_a4_08_block_time.yaml \
    --outdir /root/user-data/cyf_data/Exp_data/Q-VDIT/logs_100steps/baseline_a4_08_block_time \
    --calib_data /root/user-data/cyf_data/Exp_data/ViDIT-Q/logs_100steps/calib_data/calib_data.pt \
    --part_fp \
    --time_mp_config_weight ./t2v/configs/quant/opensora/weight_4.yaml \
    --time_mp_config_act ./t2v/configs/quant/opensora/act_4.yaml \
    --precompute_text_embeds ./t2v/utils_files/text_embeds.pth



bash ./t2v/shell_scripts/quant_inference_w4a4.sh 0 baseline_a4_08_block_time

-------------------------------------------------------------------





















































