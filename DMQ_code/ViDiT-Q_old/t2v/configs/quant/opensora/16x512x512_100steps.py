num_frames = 16
fps = 24 // 3
image_size = (512, 512)

# Define model
model = dict(
    type="STDiT-XL/2",
    space_scale=1.0,
    time_scale=1.0,
    enable_flashattn=True, # default is True
    enable_layernorm_kernel=False, # default is True
    from_pretrained="PRETRAINED_MODEL"
)
vae = dict(
    type="VideoAutoencoderKL",
    from_pretrained="/home/maozq/data/cyf_data/Model_space/sd-vae-ft-ema",
    micro_batch_size=128,
)
text_encoder = dict(
    type="t5",
    from_pretrained="/home/maozq/data/cyf_data/Model_space",
    save_pretrained="/home/maozq/data/cyf_data/Model_space/t5-v1_1-xxl",
    local_cache=True,
    model_max_length=120,
)
scheduler = dict(
    type="iddpm",
    num_sampling_steps=100,
    cfg_scale=4.0,
)
dtype = "fp16"

# Other
batch_size = 2
seed = 42
# prompt_path = "/home/cuiyifan/data_hw/DMQ_code/Q-VDIT/t2v/assets/texts/vbench_prompt.txt"
prompt_path = "/home/maozq/data/cyf_data/exp_code/TangentQuant/DMQ_code/Q-VDiT_Motion/t2v/assets/texts/t2v_samples_10.txt"
# save_dir = "./generated_videos/fp16"

