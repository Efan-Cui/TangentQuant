• Summary
  已把 Open-Sora 2.0 t2i2v 文生视频需要的本地模型路径配置到项目里，模型目录使用 /root/user-data/cyf_data/Model_space/Open-Sora-v2。同时修了一个运行细节：README 里的 --offload True 现在会正确映射到代码实际读取的
  offload_model=True。

  每个模型路径在哪改

  - 主视频模型 Open_Sora_v2.safetensors：/root/user-data/cyf_data/DMQ_code/Open-Sora/configs/diffusion/inference/256px.py:39
  - 视频 VAE hunyuan_vae.safetensors：/root/user-data/cyf_data/DMQ_code/Open-Sora/configs/diffusion/inference/256px.py:59
  - T5 google/t5-v1_1-xxl：/root/user-data/cyf_data/DMQ_code/Open-Sora/configs/diffusion/inference/256px.py:69
  - CLIP openai/clip-vit-large-patch14：/root/user-data/cyf_data/DMQ_code/Open-Sora/configs/diffusion/inference/256px.py:75
  - t2i 阶段 Flux flux1-dev.safetensors：/root/user-data/cyf_data/DMQ_code/Open-Sora/configs/diffusion/inference/plugins/t2i2v.py:7
  - t2i 阶段 Flux AE flux1-dev-ae.safetensors：/root/user-data/cyf_data/DMQ_code/Open-Sora/configs/diffusion/inference/plugins/t2i2v.py:26

  configs/diffusion/inference/t2i2v_768px.py 不需要单独改模型路径；它继承 768px.py，而 768px.py 继续继承 256px.py，所以模型路径来自上面的 256px.py 和 plugins/t2i2v.py。

  怎么运行
  先进入项目：
  cd /root/user-data/cyf_data/DMQ_code/Open-Sora

  256px 单 prompt：
torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_256px.py \
  --save-dir samples --prompt "raining, sea"

256px 省显存：
torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_256px.py \
  --save-dir /root/user-data/cyf_data/Exp_data/opensorav2 \
  --prompt "raining, sea" --offload True

torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_256px.py \
  --save-dir /root/user-data/cyf_data/Exp_data/opensorav2 \
  --dataset.data-path assets/texts/vbench_prompt.csv \
  --offload True

CSV 批量：
export LD_LIBRARY_PATH=/root/.tensornvme/lib:$LD_LIBRARY_PATH
torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_256px.py \
  --save-dir /root/user-data/cyf_data/Exp_data/opensorav2/fp16 \
  --dataset.data-path assets/texts/vbench_prompt.csv

torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_256px.py \
  --save-dir /root/user-data/cyf_data/Exp_data/ViDIT-Q/opensorav2_logs/fp16_inference \
  --dataset.data-path assets/texts/t2v_samples_10.csv

  768px 单卡建议显式只暴露一张卡：
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_768px.py \
  --save-dir samples \
  --prompt "raining, sea" \
  --offload True
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_768px.py  \
  --save-dir samples \
  --dataset.data-path assets/texts/vbench_prompt.csv

  768px 多卡：
torchrun --nproc_per_node 8 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_768px.py \
  --save-dir samples \
  --prompt "raining, sea"


python -m pip install -v --no-build-isolation \
  git+https://github.com/hpcaitech/TensorNVMe.git@6403388f7c8929f43e407c8f7f39c6453d78c5d4
apt-get update && apt-get install -y libaio-dev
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
bash ./t2v/shell_scripts/calib_w4a4.sh 0 
bash ./t2v/shell_scripts/calib_w4a6.sh 0
# 5、Quantized Model Inference
bash ./t2v/shell_scripts/quant_inference_w4a4.sh 1
bash ./t2v/shell_scripts/quant_inference.sh 0
bash ./t2v/shell_scripts/quant_inference_w4a6.sh 4
# 6、Evaluation Video
## 6.1 Evaluation Preprocessing
python /home/cuiyifan/data_hw/DMQ_code/Q-VDiT/eval/video/Vbench/video_split.py
## 6.2 Conduct an evaluation
CUDA_VISIBLE_DEVICES=0 bash ./main.sh
CUDA_VISIBLE_DEVICES=3 bash ./main2.sh










