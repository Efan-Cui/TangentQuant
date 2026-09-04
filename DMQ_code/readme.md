# ----------------------实验指令说明----------------------------#
# Q-VDiT实验
# 1、获取split_ckpt
python t2v/scripts/split_ckpt.py
# 2、FP16 inference
bash ./t2v/shell_scripts/fp16_inference.sh 0
# 3、Generate calib data
bash ./t2v/shell_scripts/get_calib_data.sh 2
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
CUDA_VISIBLE_DEVICES=3 bash ./main.sh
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
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 2 adaround_w4a4


# ----------------补充实验
bash ./t2v/shell_scripts/fp16_inference.sh 3

# 3. Calibrate TangentQuant W4A4 / W4A6.
bash ./t2v/shell_scripts/calib_w4a4.sh 2 adaround_tdr_w4a4
bash ./t2v/shell_scripts/calib.sh 0 adaround_tdr_w4a6
bash ./t2v/shell_scripts/calib_w4a4.sh 2 naive_w4a4
bash ./t2v/shell_scripts/calib_w4a4.sh 2 quarot_w4a4
bash ./t2v/shell_scripts/calib_w4a4.sh 3 smoothquant_w4a4
# 4. Quantized inference.
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 0 tangent_w4a4
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 0 naive_w4a4
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 2 qvdit_w4a4
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 3 quarot_w4a4
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 4 smoothquant_w4a4

bash ./t2v/shell_scripts/quant_inference_w4a6.sh 0 adaround_tdr_w4a6



bash ./t2v/shell_scripts/quant_inference_w4a16.sh 2 tangent_w4a16
bash ./t2v/shell_scripts/quant_inference_w4a16.sh 3 qvdit_w4a16


CUDA_VISIBLE_DEVICES=6 python t2v/scripts/quant_txt2video.py \
  ./t2v/configs/quant/opensora/16x512x512_100steps.py \
  --outdir /home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/viditq_w4a16 \
  --ckpt_path /home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth \
  --ptq_config ./t2v/configs/quant/opensora/viditq_w4a16.yaml \
  --dataset_type opensora \
  --part_fp \
  --skip_quant_act \
  --prompt_path ./t2v/assets/texts/vbench_prompt.txt

CUDA_VISIBLE_DEVICES=7 python t2v/scripts/quant_txt2video.py \
  ./t2v/configs/quant/opensora/16x512x512_100steps.py \
  --outdir /home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/quarot_w4a16 \
  --ckpt_path /home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth \
  --ptq_config ./t2v/configs/quant/opensora/quarot_w4a16.yaml \
  --dataset_type opensora \
  --part_fp \
  --skip_quant_act \
  --prompt_path ./t2v/assets/texts/vbench_prompt.txt

CUDA_VISIBLE_DEVICES=5 python t2v/scripts/quant_txt2video.py \
  ./t2v/configs/quant/opensora/16x512x512_100steps.py \
  --outdir /home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/Smoothquant_w4a16 \
  --ckpt_path /home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth \
  --ptq_config ./t2v/configs/quant/opensora/smoothquant_w4a16.yaml \
  --dataset_type opensora \
  --part_fp \
  --skip_quant_act \
  --prompt_path ./t2v/assets/texts/vbench_prompt.txt




CUDA_VISIBLE_DEVICES=6 python t2v/scripts/quant_txt2video.py \
  ./t2v/configs/quant/opensora/16x512x512_100steps.py \
  --outdir /home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/viditq_w4a4 \
  --ckpt_path /home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth \
  --ptq_config ./t2v/configs/quant/opensora/viditq_w4a4.yaml \
  --dataset_type opensora \
  --part_fp \
  --skip_quant_act \
  --prompt_path ./t2v/assets/texts/vbench_prompt.txt

CUDA_VISIBLE_DEVICES=7 python t2v/scripts/quant_txt2video.py \
  ./t2v/configs/quant/opensora/16x512x512_100steps.py \
  --outdir /home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/quarot_w4a4 \
  --ckpt_path /home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth \
  --ptq_config ./t2v/configs/quant/opensora/quarot_w4a4.yaml \
  --dataset_type opensora \
  --part_fp \
  --skip_quant_act \
  --prompt_path ./t2v/assets/texts/vbench_prompt.txt

CUDA_VISIBLE_DEVICES=5 python t2v/scripts/quant_txt2video.py \
  ./t2v/configs/quant/opensora/16x512x512_100steps.py \
  --outdir /home/maozq/data/cyf_data/Exp_data/tangentquant/logs_100steps/Smoothquant_w4a4 \
  --ckpt_path /home/maozq/data/cyf_data/Model_space/Open-Sora/OpenSora-v1-HQ-16x512x512-split.pth \
  --ptq_config ./t2v/configs/quant/opensora/smoothquant_w4a4.yaml \
  --dataset_type opensora \
  --part_fp \
  --skip_quant_act \
  --prompt_path ./t2v/assets/texts/vbench_prompt.txt



# --------------------三个补充实验
NUM_VIDEOS=2 FP_GPU=4 QUANT_GPU=4 \
bash ./t2v/shell_scripts/run_tangent_validation_abc.sh









MPLCONFIGDIR=/tmp/tangentquant-matplotlib \
python t2v/scripts/plot_framewise_state_tangent_error.py \
  --fp-dir /home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10/fp16 \
  --method-dirs \
  ViDiT-Q=/home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10/baseline_replay \
  Q-VDiT=/home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10/qvdit_replay \
  QuaRot=/home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10/quarot_replay \
  SmoothQuant=/home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10/smoothquant_replay \
  TangentQuant=/home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10/tangent_replay \
  --prompt-id 0 \
  --denoising-step 87 \
  --illustrative-tangentquant-scale 0.90 \
  --output-dir /home/maozq/data/cyf_data/Exp_data/tangentquant/tangent_validation_abc_n10/results/five_method_framewise














