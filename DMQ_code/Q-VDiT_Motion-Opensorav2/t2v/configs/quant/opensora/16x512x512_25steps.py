# TODO：qvidit实验所用配置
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
    from_pretrained="/workspace/user-data/cyf_data/Model_space/sd-vae-ft-ema",
    micro_batch_size=128,
)
text_encoder = dict(
    type="t5",
    from_pretrained="/workspace/user-data/cyf_data/Model_space",
    save_pretrained="/workspace/user-data/cyf_data/Model_space/t5-v1_1-xxl",
    model_max_length=120,
)

# scheduler = dict(
#     type="iddpm",
#     num_sampling_steps=100,
#     cfg_scale=4.0,
# )

scheduler = dict(
    type="iddpm",
    num_sampling_steps=25,
    cfg_scale=7.0,
)
dtype = "fp16"
# dtype = "fp32"
# Other
batch_size = 4
seed = 42
prompt_path = "./t2v/assets/texts/t2v_samples_10.txt"
# save_dir = "./generated_videos/fp16"

