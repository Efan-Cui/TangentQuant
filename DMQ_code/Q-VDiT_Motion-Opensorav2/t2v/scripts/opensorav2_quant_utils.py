import csv
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import torch
from einops import rearrange, repeat
from omegaconf import OmegaConf
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
OPENSORAV2_ROOT = REPO_ROOT / "t2v" / "opensorav2"

for path in (str(OPENSORAV2_ROOT), str(REPO_ROOT)):
    if path in sys.path:
        sys.path.remove(path)
for path in (str(REPO_ROOT), str(OPENSORAV2_ROOT)):
    sys.path.insert(0, path)

from opensora.registry import MODELS, build_module
from opensora.utils.config import parse_alias, parse_configs
from opensora.utils.prompt_refine import refine_prompts

from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_layer import QuantLayer
from qdiff.utils import load_quant_params


LOGGER = logging.getLogger(__name__)


def _get_official_inference_utils():
    from opensora.utils.inference import collect_references_batch, process_and_save

    return collect_references_batch, process_and_save


def to_torch_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    dtype = str(dtype).lower()
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]


class SamplingMethod(Enum):
    I2V = "i2v"
    DISTILLED = "distill"


@dataclass
class SamplingOption:
    width: int | None = None
    height: int | None = None
    resolution: str | None = None
    aspect_ratio: str | None = None
    num_frames: int = 1
    num_steps: int = 50
    guidance: float = 4.0
    text_osci: bool = False
    guidance_img: float | None = None
    image_osci: bool = False
    scale_temporal_osci: bool = False
    seed: int | None = None
    shift: bool = True
    method: str | SamplingMethod = SamplingMethod.I2V
    temporal_reduction: int = 1
    is_causal_vae: bool = False
    flow_shift: float | None = None


ASPECT_RATIO_LD_LIST = [
    "2.39:1",
    "2:1",
    "16:9",
    "1.85:1",
    "9:16",
    "5:8",
    "3:2",
    "4:3",
    "1:1",
]


def get_num_pixels_from_name(resolution):
    resolution = resolution.split("_")[0]
    if resolution.endswith("px"):
        size = int(resolution[:-2])
        return size * size
    if resolution.endswith("p"):
        size = int(resolution[:-1])
        return int(size * size / 9 * 16)
    raise ValueError(f"Invalid resolution {resolution}")


def get_aspect_ratios_dict(total_pixels, training=False):
    d = int(os.environ.get("AE_SPATIAL_COMPRESSION", 16))
    aspect_ratios_dict = {}
    aspect_ratios_vertical_dict = {}
    for ratio in ASPECT_RATIO_LD_LIST:
        width_ratio, height_ratio = map(float, ratio.split(":"))
        width = int(math.sqrt(total_pixels * (width_ratio / height_ratio)) // d) * d
        height = int((total_pixels / width) // d) * d
        if training:
            diff = abs(height * width - total_pixels)
            for h, w in ((height - d, width), (height + d, width), (height, width - d), (height, width + d)):
                if abs(h * w - total_pixels) < diff:
                    height, width = h, w
                    diff = abs(h * w - total_pixels)
        if (height, width) not in aspect_ratios_dict.values() or not training:
            aspect_ratios_dict[ratio] = (height, width)
            vertical_ratio = ":".join(ratio.split(":")[::-1])
            aspect_ratios_vertical_dict[vertical_ratio] = (width, height)
    aspect_ratios_dict.update(aspect_ratios_vertical_dict)
    return aspect_ratios_dict


def get_image_size(resolution, aspect_ratio):
    ar_dict = get_aspect_ratios_dict(get_num_pixels_from_name(resolution), training=False)
    if aspect_ratio not in ar_dict:
        raise ValueError(f"Aspect ratio {aspect_ratio} not found for resolution {resolution}")
    return ar_dict[aspect_ratio]


def sanitize_sampling_option(sampling_option):
    if sampling_option.resolution is not None or sampling_option.aspect_ratio is not None:
        if sampling_option.resolution is None or sampling_option.aspect_ratio is None:
            raise ValueError("Both resolution and aspect_ratio must be provided.")
        height, width = get_image_size(sampling_option.resolution, sampling_option.aspect_ratio)
    else:
        if sampling_option.height is None or sampling_option.width is None:
            raise ValueError("Either resolution/aspect_ratio or height/width must be provided.")
        height, width = sampling_option.height, sampling_option.width
    height = (height // 16 + (1 if height % 16 else 0)) * 16
    width = (width // 16 + (1 if width % 16 else 0)) * 16
    replace_dict = dict(height=height, width=width)
    if isinstance(sampling_option.method, str):
        replace_dict["method"] = SamplingMethod(sampling_option.method)
    return replace(sampling_option, **replace_dict)


def get_sampling_method(method):
    if isinstance(method, SamplingMethod):
        return method
    if isinstance(method, str):
        return SamplingMethod(method)
    if hasattr(method, "value"):
        return SamplingMethod(method.value)
    raise ValueError(f"Unsupported sampling method: {method}")


def modify_option_to_t2i(sampling_option, distilled=False, img_resolution="1080px"):
    replace_dict = {
        "num_frames": 1,
        "height": get_image_size(img_resolution, sampling_option.aspect_ratio)[0],
        "width": get_image_size(img_resolution, sampling_option.aspect_ratio)[1],
        "guidance": 4.0,
    }
    if distilled:
        replace_dict["method"] = SamplingMethod.DISTILLED
    sampling_option_t2i = replace(sampling_option, **replace_dict)
    sampling_option_t2i.resized_resolution = sampling_option.resolution
    return sampling_option_t2i


def ensure_sentence_ends_with_period(sentence):
    sentence = sentence.strip()
    if not sentence.endswith("."):
        sentence += "."
    return sentence


def add_fps_info_to_text(text, fps=16):
    output = []
    for item in text:
        item = ensure_sentence_ends_with_period(item)
        if not item.endswith(f"{fps} FPS."):
            item = item + f" {fps} FPS."
        output.append(item)
    return output


def add_motion_score_to_text(text, motion_score):
    return [f"{item} {motion_score} motion score." for item in text]


def prepare_inference_condition(z, mask_cond, ref_list=None, causal=True):
    bsz, channels, frames, height, width = z.shape
    masks = torch.zeros(bsz, 1, frames, height, width, device=z.device, dtype=z.dtype)
    masked_z = torch.zeros(bsz, channels, frames, height, width, device=z.device, dtype=z.dtype)
    if ref_list is None:
        if mask_cond != "t2v":
            raise ValueError(f"Reference is required for {mask_cond}")
        ref_list = [None] * bsz
    for idx, ref in enumerate(ref_list):
        if ref is not None and frames > 1:
            if mask_cond == "i2v_head":
                masks[idx, :, 0, :, :] = 1
                masked_z[idx, :, 0, :, :] = ref[0][:, 0, :, :]
            elif mask_cond == "i2v_tail":
                masks[idx, :, -1, :, :] = 1
                masked_z[idx, :, -1, :, :] = ref[-1][:, -1, :, :]
            else:
                raise NotImplementedError(f"Unsupported condition type in quant path: {mask_cond}")
    return masks, masked_z


def time_shift(alpha, t):
    return alpha * t / (1 + (alpha - 1) * t)


def get_res_lin_function(x1=256, y1=1, x2=4096, y2=3):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_schedule(num_steps, image_seq_len, num_frames, shift_alpha=None, base_shift=1, max_shift=3, shift=True):
    timesteps = torch.linspace(1, 0, int(num_steps) + 1)
    if shift:
        if shift_alpha is None:
            shift_alpha = get_res_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
            shift_alpha *= math.sqrt(num_frames)
        timesteps = time_shift(shift_alpha, timesteps)
    return timesteps.tolist()


def get_noise(num_samples, height, width, num_frames, device, dtype, seed, patch_size=2, channel=16):
    d = int(os.environ.get("AE_SPATIAL_COMPRESSION", 16))
    return torch.randn(
        num_samples,
        channel,
        num_frames,
        patch_size * math.ceil(height / d),
        patch_size * math.ceil(width / d),
        device=device,
        dtype=dtype,
        generator=torch.Generator(device=device).manual_seed(int(seed)),
    )


def pack(x, patch_size=2):
    return rearrange(
        x,
        "b c t (h ph) (w pw) -> b (t h w) (c ph pw)",
        ph=patch_size,
        pw=patch_size,
    )


def unpack(x, height, width, num_frames, patch_size=2):
    d = int(os.environ.get("AE_SPATIAL_COMPRESSION", 16))
    return rearrange(
        x,
        "b (t h w) (c ph pw) -> b c t (h ph) (w pw)",
        h=math.ceil(height / d),
        w=math.ceil(width / d),
        t=num_frames,
        ph=patch_size,
        pw=patch_size,
    )


def prepare(t5, clip, img, prompt, seq_align=1, patch_size=2):
    bsz, _, frames, height, width = img.shape
    device, dtype = img.device, img.dtype
    if isinstance(prompt, str):
        prompt = [prompt]
    if bsz != len(prompt):
        bsz = len(prompt)
    img = pack(img, patch_size=patch_size)
    if img.shape[0] != bsz:
        img = repeat(img, "b ... -> (repeat b) ...", repeat=bsz // img.shape[0])
    img_ids = torch.zeros(frames, height // patch_size, width // patch_size, 3)
    img_ids[..., 0] = img_ids[..., 0] + torch.arange(frames)[:, None, None]
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(height // patch_size)[None, :, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(width // patch_size)[None, None, :]
    img_ids = repeat(img_ids, "t h w c -> b (t h w) c", b=bsz)
    txt = t5(prompt, added_tokens=img_ids.shape[1], seq_align=seq_align)
    if txt.shape[0] == 1 and bsz > 1:
        txt = repeat(txt, "1 ... -> bs ...", bs=bsz)
    txt_ids = torch.zeros(bsz, txt.shape[1], 3)
    vec = clip(prompt)
    if vec.shape[0] == 1 and bsz > 1:
        vec = repeat(vec, "1 ... -> bs ...", bs=bsz)
    return {
        "img": img,
        "img_ids": img_ids.to(device, dtype),
        "txt": txt.to(device, dtype),
        "txt_ids": txt_ids.to(device, dtype),
        "y_vec": vec.to(device, dtype),
    }


def prepare_with_text_embeds(img, txt, y_vec, patch_size=2):
    bsz, _, frames, height, width = img.shape
    device, dtype = img.device, img.dtype
    target_bsz = int(txt.shape[0])
    img = pack(img, patch_size=patch_size)
    if img.shape[0] != target_bsz:
        if target_bsz % img.shape[0] != 0:
            raise ValueError(
                f"Cannot align cached text batch size {target_bsz} with latent batch size {img.shape[0]}"
            )
        img = repeat(img, "b ... -> (repeat b) ...", repeat=target_bsz // img.shape[0])
    img_ids = torch.zeros(frames, height // patch_size, width // patch_size, 3)
    img_ids[..., 0] = img_ids[..., 0] + torch.arange(frames)[:, None, None]
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(height // patch_size)[None, :, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(width // patch_size)[None, None, :]
    img_ids = repeat(img_ids, "t h w c -> b (t h w) c", b=target_bsz)
    txt_ids = torch.zeros(target_bsz, txt.shape[1], 3)
    return {
        "img": img,
        "img_ids": img_ids.to(device, dtype),
        "txt": txt.to(device, dtype),
        "txt_ids": txt_ids.to(device, dtype),
        "y_vec": y_vec.to(device, dtype),
    }


def has_precomputed_text_embeds(cfg):
    return cfg.get("precompute_text_embeds", None) is not None


def build_text_encoders_for_cfg(cfg, device, dtype):
    model_t5 = build_module(cfg.t5, MODELS, device_map=device, torch_dtype=dtype).eval()
    model_clip = build_module(cfg.clip, MODELS, device_map=device, torch_dtype=dtype).eval()
    return model_t5, model_clip


def prepare_models(cfg, device, dtype, offload_model=False, load_ae=True, load_text_encoders=True):
    model_device = "cpu" if offload_model and cfg.get("img_flux", None) is not None else device
    model = build_module(cfg.model, MODELS, device_map=model_device, torch_dtype=dtype).eval()
    model_ae = build_module(cfg.ae, MODELS, device_map=model_device, torch_dtype=dtype).eval() if load_ae else None
    if load_text_encoders:
        model_t5, model_clip = build_text_encoders_for_cfg(cfg, device, dtype)
    else:
        model_t5, model_clip = None, None
    if cfg.get("pretrained_lora_path", None) is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, cfg.pretrained_lora_path, is_trainable=False)
    optional_models = {}
    if cfg.get("img_flux", None) is not None:
        if load_ae:
            optional_models["img_flux"] = build_module(cfg.img_flux, MODELS, device_map=device, torch_dtype=dtype).eval()
            optional_models["img_flux_ae"] = build_module(cfg.img_flux_ae, MODELS, device_map=device, torch_dtype=dtype).eval()
        else:
            LOGGER.info("Skipping optional img_flux models because AE is disabled.")
    return model, model_ae, model_t5, model_clip, optional_models


def save_video_sample(x, save_path, fps=8, normalize=True, value_range=(-1, 1)):
    try:
        from torchvision.io import write_video
        from torchvision.utils import save_image

        if x.ndim != 4:
            raise ValueError(f"Expected sample shape [C,T,H,W], got {tuple(x.shape)}")
        if x.shape[1] == 1:
            out_path = save_path + ".png"
            save_image([x.squeeze(1)], out_path, normalize=normalize, value_range=value_range)
        else:
            out_path = save_path + ".mp4"
            video = x.detach().clone()
            if normalize:
                low, high = value_range
                video.clamp_(min=low, max=high)
                video.sub_(low).div_(max(high - low, 1e-5))
            video = video.mul_(255).add_(0.5).clamp_(0, 255).permute(1, 2, 3, 0).to("cpu", torch.uint8)
            write_video(out_path, video, fps=fps, video_codec="h264", options={"crf": "23"})
        print(f"Saved to {out_path}")
        return out_path
    except Exception as err:
        out_path = save_path + ".pt"
        torch.save(x.detach().cpu(), out_path)
        LOGGER.warning("Video/image saving fallback wrote tensor to %s because torchvision saving failed: %s", out_path, err)
        return out_path


def parse_opensorav2_configs():
    cfg = parse_configs()
    cfg = parse_alias(cfg)
    if cfg.get("outdir", None) is not None and (
        cfg.get("save_dir", None) is None or str(cfg.get("save_dir")) == "samples"
    ):
        cfg.save_dir = cfg.outdir
    if cfg.get("prompt_path", None) is not None:
        cfg.dataset.data_path = cfg.prompt_path
    return cfg


def set_seed(seed):
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prompt_rows(prompt_path):
    if prompt_path is None:
        raise ValueError("OpenSora2 inference/calibration requires `prompt_path` or `dataset.data_path`.")
    prompt_path = str(prompt_path)
    if prompt_path.endswith(".csv"):
        with open(prompt_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == 0:
            raise ValueError(f"No prompts found in {prompt_path}")
        if "text" not in rows[0]:
            raise KeyError(f"CSV prompt file must contain a `text` column: {prompt_path}")
        return rows
    with open(prompt_path, "r", encoding="utf-8") as f:
        rows = [{"text": line.strip()} for line in f if line.strip()]
    if len(rows) == 0:
        raise ValueError(f"No prompts found in {prompt_path}")
    return rows


def get_prompt_path_from_cfg(cfg):
    prompt_path = cfg.get("prompt_path", None)
    if prompt_path is None:
        prompt_path = cfg.get("dataset", {}).get("data_path", None)
    return prompt_path


def select_prompt_rows(cfg, *, for_calib=False):
    prompt_path = get_prompt_path_from_cfg(cfg)
    rows = load_prompt_rows(prompt_path)
    start_index = int(cfg.get("start_index", 0))
    if for_calib:
        count = cfg.get("data_num", None)
    else:
        count = cfg.get("num_videos", cfg.get("num_samples", None))
    if count is None:
        end_index = cfg.get("end_index", None)
        end_index = len(rows) if end_index is None else int(end_index)
    else:
        end_index = start_index + int(count)
    return rows[start_index:end_index]


def select_text_embed_rows(cfg):
    prompt_path = get_prompt_path_from_cfg(cfg)
    rows = load_prompt_rows(prompt_path)
    start_index = int(cfg.get("start_index", 0))
    count = cfg.get("text_embeds_num", None)
    if count is None:
        count = cfg.get("data_num", cfg.get("num_videos", cfg.get("num_samples", None)))
    if count is None:
        end_index = cfg.get("end_index", None)
        end_index = len(rows) if end_index is None else int(end_index)
    else:
        end_index = start_index + int(count)
    return rows[start_index:end_index]


def iter_batches(rows, batch_size):
    batch_size = int(batch_size)
    for start in range(0, len(rows), batch_size):
        yield start, rows[start : start + batch_size]


def get_sampling_option(cfg):
    sampling_option = SamplingOption(**cfg.sampling_option)
    return sanitize_sampling_option(sampling_option)


def get_latent_num_frames(opt):
    if opt.is_causal_vae:
        return 1 if opt.num_frames == 1 else (opt.num_frames - 1) // opt.temporal_reduction + 1
    return 1 if opt.num_frames == 1 else opt.num_frames // opt.temporal_reduction


def get_text_added_tokens(cfg, opt=None):
    if opt is None:
        opt = get_sampling_option(cfg)
    patch_size = int(cfg.get("patch_size", 2))
    spatial_compression = int(os.environ.get("AE_SPATIAL_COMPRESSION", 16))
    latent_num_frames = get_latent_num_frames(opt)
    latent_h = patch_size * math.ceil(opt.height / spatial_compression)
    latent_w = patch_size * math.ceil(opt.width / spatial_compression)
    return latent_num_frames * (latent_h // patch_size) * (latent_w // patch_size)


def prepare_batch_text(cfg, batch_rows, *, add_fps=True, add_motion=True):
    text = [str(row["text"]) for row in batch_rows]
    if add_fps and cfg.get("add_fps_to_prompt", True):
        text = add_fps_info_to_text(text, fps=int(cfg.get("fps_save", 16)))
    if add_motion and "motion_score" in cfg:
        text = add_motion_score_to_text(text, cfg.get("motion_score", 5))
    neg = [str(row.get("neg", "")) for row in batch_rows] if any("neg" in row for row in batch_rows) else None
    return text, neg


def get_batch_names(batch_rows, start_index):
    names = []
    for offset, row in enumerate(batch_rows):
        name = row.get("name", None)
        if name is None or str(name) == "":
            name = f"sample_{start_index + offset:04d}"
        names.append(str(name))
    return names


def build_models_for_cfg(cfg, *, load_ae=True, load_text_encoders=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and cfg.get("gpu", None) is not None:
        first_gpu = str(cfg.gpu).split(",")[0]
        if first_gpu != "":
            torch.cuda.set_device(int(first_gpu))
    dtype = to_torch_dtype(cfg.get("dtype", "bf16"))
    if load_text_encoders is None:
        load_text_encoders = not has_precomputed_text_embeds(cfg)
    model, model_ae, model_t5, model_clip, optional_models = prepare_models(
        cfg,
        device,
        dtype,
        offload_model=cfg.get("offload_model", False),
        load_ae=load_ae,
        load_text_encoders=load_text_encoders,
    )
    return device, dtype, model, model_ae, model_t5, model_clip, optional_models


def _validate_precomputed_text_tensor(payload, path, key):
    if key not in payload:
        raise KeyError(f"OpenSora2 precomputed text embeds must contain `{key}`: {path}")
    if not torch.is_tensor(payload[key]):
        raise TypeError(f"OpenSora2 precomputed text embeds `{key}` must be a tensor: {path}")
    if payload[key].ndim < 3 or payload[key].shape[1] != 3:
        raise ValueError(
            f"OpenSora2 precomputed `{key}` must be sample-major with shape [N, 3, ...], "
            f"got {tuple(payload[key].shape)}"
        )


def load_precomputed_text_embeds(cfg):
    path = cfg.get("precompute_text_embeds", None)
    if path is None:
        return None
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a dict in precomputed text embeds file, got {type(payload)}: {path}")
    for key in ("txt", "y_vec"):
        _validate_precomputed_text_tensor(payload, path, key)
    if "txt_t2i" in payload or "y_vec_t2i" in payload:
        for key in ("txt_t2i", "y_vec_t2i"):
            _validate_precomputed_text_tensor(payload, path, key)
        if payload["txt_t2i"].shape[0] != payload["y_vec_t2i"].shape[0]:
            raise ValueError(
                "OpenSora2 precomputed t2i text embeds have mismatched sample counts: "
                f"txt_t2i={payload['txt_t2i'].shape[0]}, y_vec_t2i={payload['y_vec_t2i'].shape[0]}"
            )
    if payload["txt"].shape[0] != payload["y_vec"].shape[0]:
        raise ValueError(
            "OpenSora2 precomputed text embeds have mismatched sample counts: "
            f"txt={payload['txt'].shape[0]}, y_vec={payload['y_vec'].shape[0]}"
        )
    LOGGER.info(
        "Loaded OpenSora2 precomputed text embeds from %s with %d rows.",
        path,
        int(payload["txt"].shape[0]),
    )
    return payload


def _cache_indices_for_batch(precomputed_text_embeds, cfg, batch_start, batch_size):
    cache_start = int(precomputed_text_embeds.get("start_index", 0))
    if "start_index" in precomputed_text_embeds:
        global_start = int(cfg.get("start_index", 0)) + int(batch_start)
        start = global_start - cache_start
    else:
        start = int(batch_start)
    end = start + int(batch_size)
    total = int(precomputed_text_embeds["txt"].shape[0])
    if start < 0 or end > total:
        raise IndexError(
            "Precomputed text embeds do not cover requested batch: "
            f"cache_start={cache_start}, local_start={start}, local_end={end}, total={total}"
        )
    return torch.arange(start, end, dtype=torch.long)


def _select_guidance_tensor(tensor, indices, key, guidance_indices=None):
    if tensor.ndim < 3 or tensor.shape[1] != 3:
        raise ValueError(f"Expected `{key}` shape [N, 3, ...], got {tuple(tensor.shape)}")
    selected = tensor[indices]
    if guidance_indices is not None:
        selected = selected[:, list(guidance_indices)]
    permute_order = [1, 0] + list(range(2, selected.ndim))
    selected = selected.permute(permute_order).contiguous()
    return selected.reshape(selected.shape[0] * selected.shape[1], *selected.shape[2:])


def select_precomputed_text_embeds(
    precomputed_text_embeds,
    cfg,
    batch_start,
    batch_size,
    *,
    txt_key="txt",
    y_vec_key="y_vec",
    guidance_indices=None,
):
    if txt_key not in precomputed_text_embeds or y_vec_key not in precomputed_text_embeds:
        raise KeyError(
            f"Precomputed text embeds are missing `{txt_key}`/`{y_vec_key}`. "
            "Regenerate them with t2v/scripts/opensorav2_get_text_embeds.py for the current config."
        )
    indices = _cache_indices_for_batch(precomputed_text_embeds, cfg, batch_start, batch_size)
    return {
        "txt": _select_guidance_tensor(precomputed_text_embeds[txt_key], indices, txt_key, guidance_indices),
        "y_vec": _select_guidance_tensor(precomputed_text_embeds[y_vec_key], indices, y_vec_key, guidance_indices),
    }


@torch.inference_mode()
def encode_precomputed_text_embeds(cfg, model_t5, model_clip, rows):
    batch_size = int(cfg.get("batch_size", 1))
    video_opt = get_sampling_option(cfg)
    added_tokens = get_text_added_tokens(cfg, video_opt)
    use_t2i2v = bool(cfg.get("use_t2i2v", False))
    if use_t2i2v:
        t2i_opt = modify_option_to_t2i(
            video_opt,
            distilled=True,
            img_resolution=cfg.get("img_resolution", "768px"),
        )
        added_tokens_t2i = get_text_added_tokens(cfg, t2i_opt)
    else:
        added_tokens_t2i = None
    seq_align = int(cfg.get("text_embeds_seq_align", 1))
    txt_chunks = []
    y_vec_chunks = []
    txt_t2i_chunks = []
    y_vec_t2i_chunks = []
    stored_text = []
    stored_neg = []
    for _, batch_rows in iter_batches(rows, batch_size):
        text, neg = prepare_batch_text(cfg, batch_rows)
        if neg is None:
            neg = [""] * len(text)
        guidance_text = text + neg + neg
        txt = model_t5(guidance_text, added_tokens=added_tokens, seq_align=seq_align).detach().cpu()
        y_vec = model_clip(guidance_text).detach().cpu()
        n = len(text)
        txt_chunks.append(torch.stack([txt[:n], txt[n : 2 * n], txt[2 * n :]], dim=1))
        y_vec_chunks.append(torch.stack([y_vec[:n], y_vec[n : 2 * n], y_vec[2 * n :]], dim=1))
        if use_t2i2v:
            t2i_text, t2i_neg = prepare_batch_text(cfg, batch_rows, add_fps=False, add_motion=False)
            if t2i_neg is None:
                t2i_neg = [""] * len(t2i_text)
            t2i_guidance_text = t2i_text + t2i_neg + t2i_neg
            txt_t2i = model_t5(t2i_guidance_text, added_tokens=added_tokens_t2i, seq_align=seq_align).detach().cpu()
            y_vec_t2i = model_clip(t2i_guidance_text).detach().cpu()
            txt_t2i_chunks.append(torch.stack([txt_t2i[:n], txt_t2i[n : 2 * n], txt_t2i[2 * n :]], dim=1))
            y_vec_t2i_chunks.append(torch.stack([y_vec_t2i[:n], y_vec_t2i[n : 2 * n], y_vec_t2i[2 * n :]], dim=1))
        stored_text.extend(text)
        stored_neg.extend(neg)
    prompt_path = get_prompt_path_from_cfg(cfg)
    payload = {
        "format": "opensorav2_text_embeds_v1",
        "model_type": "opensorav2",
        "prompt_path": str(prompt_path),
        "start_index": int(cfg.get("start_index", 0)),
        "num_rows": len(rows),
        "sampling_option": dict(cfg.sampling_option),
        "add_fps_to_prompt": bool(cfg.get("add_fps_to_prompt", True)),
        "fps_save": int(cfg.get("fps_save", 16)),
        "motion_score": cfg.get("motion_score", None),
        "text": stored_text,
        "neg": stored_neg,
        "txt": torch.cat(txt_chunks, dim=0),
        "y_vec": torch.cat(y_vec_chunks, dim=0),
    }
    if use_t2i2v:
        payload["txt_t2i"] = torch.cat(txt_t2i_chunks, dim=0)
        payload["y_vec_t2i"] = torch.cat(y_vec_t2i_chunks, dim=0)
    return payload


def _to_device(obj, device, dtype=None):
    if torch.is_tensor(obj):
        tensor = obj.to(device)
        if dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype)
        return tensor
    if isinstance(obj, dict):
        return {k: _to_device(v, device, dtype) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device, dtype) for v in obj]
    return obj


def _move_model(model, device, dtype):
    if model is None:
        return None
    return model.to(device, dtype=dtype)


def _empty_cuda_cache_if_needed(device):
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()


@torch.inference_mode()
def sample_batch(
    model,
    model_ae,
    model_t5,
    model_clip,
    cfg,
    batch_rows,
    *,
    collect_calib=False,
    seed_offset=0,
    batch_start=0,
    precomputed_text_embeds=None,
    opt=None,
    cond_type=None,
    ref_paths=None,
    seed=None,
    channel=None,
    text_override=None,
    neg_override=None,
    precomputed_txt_key="txt",
    precomputed_y_vec_key="y_vec",
    precomputed_guidance_indices=None,
):
    if opt is None:
        opt = get_sampling_option(cfg)
    method = get_sampling_method(opt.method)
    if method not in (SamplingMethod.I2V, SamplingMethod.DISTILLED):
        raise NotImplementedError(f"The OpenSora2 quant path does not support sampling method {method}.")
    if cond_type is None:
        cond_type = cfg.get("cond_type", "t2v")
    if method == SamplingMethod.DISTILLED and cond_type != "t2v":
        raise NotImplementedError("Distilled OpenSora2 sampling only supports cond_type='t2v'.")

    if text_override is None:
        text, neg = prepare_batch_text(cfg, batch_rows)
    else:
        text = [str(item) for item in text_override]
        neg = None
    if neg_override is not None:
        neg = [str(item) for item in neg_override]
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    patch_size = int(cfg.get("patch_size", 2))
    if channel is None:
        channel = int(cfg["model"]["in_channels"])
    if seed is None:
        seed = opt.seed
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    else:
        seed = int(seed)

    latent_num_frames = get_latent_num_frames(opt)
    z = get_noise(
        len(text),
        opt.height,
        opt.width,
        latent_num_frames,
        device,
        dtype,
        seed,
        patch_size=patch_size,
        channel=channel // (patch_size**2),
    )

    if precomputed_text_embeds is None:
        if model_t5 is None or model_clip is None:
            raise ValueError("model_t5/model_clip are required when --precompute_text_embeds is not provided.")
        if method == SamplingMethod.I2V:
            if neg is None:
                neg = [""] * len(text)
            guidance_text = text + neg + neg
        else:
            guidance_text = text
        inp = prepare(model_t5, model_clip, z, prompt=guidance_text, patch_size=patch_size)
    else:
        cached_text = select_precomputed_text_embeds(
            precomputed_text_embeds,
            cfg,
            batch_start,
            len(text),
            txt_key=precomputed_txt_key,
            y_vec_key=precomputed_y_vec_key,
            guidance_indices=precomputed_guidance_indices,
        )
        inp = prepare_with_text_embeds(z, cached_text["txt"], cached_text["y_vec"], patch_size=patch_size)

    timesteps = get_schedule(
        opt.num_steps,
        (z.shape[-1] * z.shape[-2]) // patch_size**2,
        latent_num_frames,
        shift=opt.shift,
        shift_alpha=opt.flow_shift,
    )

    img = inp["img"]
    guidance_vec = torch.full((img.shape[0],), opt.guidance, device=device, dtype=dtype)
    references = None
    static_cond = None
    masks = None
    masked_ref = None
    if method == SamplingMethod.I2V:
        references = [None] * len(text)
        if cond_type != "t2v" and ref_paths is not None:
            collect_references_batch, _ = _get_official_inference_utils()
            references = collect_references_batch(
                ref_paths,
                cond_type,
                model_ae,
                (opt.height, opt.width),
                is_causal=opt.is_causal_vae,
            )
        elif cond_type != "t2v":
            print("no reference found. will default to cond_type t2v!")
            cond_type = "t2v"
        masks, masked_ref = prepare_inference_condition(
            z,
            cond_type,
            ref_list=references,
            causal=opt.is_causal_vae,
        )
        static_cond = pack(torch.cat((masks, masked_ref), dim=1), patch_size=patch_size)
        static_cond = torch.cat([static_cond, static_cond, torch.zeros_like(static_cond)], dim=0)

    calib_batch = None
    if collect_calib:
        if neg is None:
            neg = [""] * len(text)
        calib_batch = {
            "text": list(text),
            "neg": list(neg),
            "img_ids": inp["img_ids"].detach().cpu(),
            "txt": inp["txt"].detach().cpu(),
            "txt_ids": inp["txt_ids"].detach().cpu(),
            "y_vec": inp["y_vec"].detach().cpu(),
            "cond": None if static_cond is None else static_cond.detach().cpu(),
            "guidance": guidance_vec.detach().cpu(),
            "steps": [],
        }

    for step_idx, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        t_vec = torch.full((img.shape[0],), t_curr, dtype=dtype, device=device)
        if method == SamplingMethod.DISTILLED:
            model_kwargs = {
                "img": img,
                "img_ids": inp["img_ids"],
                "txt": inp["txt"],
                "txt_ids": inp["txt_ids"],
                "y_vec": inp["y_vec"],
                "timesteps": t_vec,
                "guidance": guidance_vec,
            }
            pred = model(**model_kwargs)
            img = img + (t_prev - t_curr) * pred
            continue

        cond_x = img[: len(img) // 3]
        model_img = torch.cat([cond_x, cond_x, cond_x], dim=0)
        model_kwargs = {
            "img": model_img,
            "img_ids": inp["img_ids"],
            "txt": inp["txt"],
            "txt_ids": inp["txt_ids"],
            "y_vec": inp["y_vec"],
            "cond": static_cond,
            "timesteps": t_vec,
            "guidance": guidance_vec,
        }
        if collect_calib:
            calib_batch["steps"].append(
                {
                    "step": int(step_idx),
                    "timestep": int(round(float(t_curr) * 1000.0)),
                    "img": model_img.detach().cpu(),
                    "timesteps": t_vec.detach().cpu(),
                }
            )
        pred = model(**model_kwargs)
        text_gs = opt.guidance
        if opt.text_osci and step_idx >= 10 and step_idx % 2 == 1:
            text_gs = 1.0
        image_gs = opt.guidance_img if opt.guidance_img is not None else 1.0
        if opt.image_osci and step_idx >= 10 and step_idx % 2 == 1:
            image_gs = 1.0

        cond, uncond, uncond_2 = pred.chunk(3, dim=0)
        if (
            isinstance(image_gs, float)
            and image_gs > 1.0
            and opt.scale_temporal_osci
            and "i2v" in cond_type
        ):
            bsz, channels, frames, height, width = masked_ref.size()
            step_upper_image_gs = torch.linspace(image_gs, 1.0, len(timesteps))[step_idx]
            image_gs = torch.linspace(1.0, step_upper_image_gs, frames)
            image_gs = image_gs[None, None, :, None, None].repeat(bsz, channels, 1, height, width)
            image_gs = pack(image_gs, patch_size=patch_size).to(cond.device, cond.dtype)
        pred = uncond_2 + image_gs * (uncond - uncond_2) + text_gs * (cond - uncond)
        pred = torch.cat([pred, pred, pred], dim=0)
        img = model_img + (t_prev - t_curr) * pred

    if method == SamplingMethod.I2V:
        img = img[: len(img) // 3]
    x = unpack(img, opt.height, opt.width, latent_num_frames, patch_size=patch_size)
    if method == SamplingMethod.I2V and references is not None:
        if cond_type == "i2v_head":
            if references[0] is not None:
                x[0, :, :1] = references[0][0]
        elif cond_type == "i2v_tail":
            if references[0] is not None:
                x[0, :, -1:] = references[0][0]
        elif cond_type == "i2v_loop":
            if references[0] is not None:
                x[0, :, :1] = references[0][0]
                x[0, :, -1:] = references[0][1]
    x = model_ae.decode(x)
    x = x[:, :, : opt.num_frames]
    if method == SamplingMethod.I2V and not opt.is_causal_vae:
        if cond_type == "i2v_head":
            pad_len = model_ae.compression[0] - 1
            x = x[:, :, pad_len:]
        elif cond_type == "i2v_tail":
            pad_len = model_ae.compression[0] - 1
            x = x[:, :, :-pad_len]
        elif cond_type == "i2v_loop":
            pad_len = model_ae.compression[0] - 1
            x = x[:, :, pad_len:-pad_len]
    return x, calib_batch


def _build_batch_from_rows(batch_rows, batch_start):
    batch = {"text": [str(row["text"]) for row in batch_rows]}
    if any("name" in row and str(row.get("name", "")) != "" for row in batch_rows):
        batch["name"] = [str(row.get("name", "")) for row in batch_rows]
    else:
        batch["index"] = [int(batch_start + offset) for offset in range(len(batch_rows))]
    for key in ("neg", "ref"):
        if any(key in row for row in batch_rows):
            batch[key] = [str(row.get(key, "")) for row in batch_rows]
    return batch


def _get_neg_from_batch(batch):
    if "neg" not in batch:
        return None
    return [str(item) for item in batch["neg"]]


def _prepare_video_text(cfg, text, cond_type, batch):
    prompt_refine = cfg.get("prompt_refine", False)
    if prompt_refine:
        text = refine_prompts(
            text,
            type="t2v" if cond_type == "t2v" else "t2i",
            image_paths=batch.get("ref", None),
        )
    text = add_fps_info_to_text(text, fps=int(cfg.get("fps_save", 16)))
    if "motion_score" in cfg:
        text = add_motion_score_to_text(text, cfg.get("motion_score", 5))
    return text


def _get_generation_subdir(cfg, sampling_option):
    type_name = "image" if sampling_option.num_frames == 1 else "video"
    return f"{type_name}_{cfg.sampling_option.resolution}"


@torch.inference_mode()
def run_generation(cfg, model, model_ae, model_t5, model_clip, rows, optional_models=None):
    save_dir = cfg.save_dir
    os.makedirs(save_dir, exist_ok=True)
    batch_size = int(cfg.get("batch_size", 1))
    precomputed_text_embeds = load_precomputed_text_embeds(cfg)
    optional_models = optional_models or {}
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    sampling_option = get_sampling_option(cfg)
    sub_dir = _get_generation_subdir(cfg, sampling_option)
    os.makedirs(os.path.join(save_dir, sub_dir), exist_ok=True)
    use_t2i2v = bool(cfg.get("use_t2i2v", False))
    offload_model = bool(cfg.get("offload_model", False))
    if use_t2i2v:
        if "img_flux" not in optional_models or "img_flux_ae" not in optional_models:
            raise ValueError("Config has use_t2i2v=True but img_flux/img_flux_ae models were not built.")
        img_sub_dir = os.path.join(sub_dir, "generated_condition")
        os.makedirs(os.path.join(save_dir, img_sub_dir), exist_ok=True)
        sampling_option_t2i = modify_option_to_t2i(
            sampling_option,
            distilled=True,
            img_resolution=cfg.get("img_resolution", "768px"),
        )
    else:
        img_sub_dir = None
        sampling_option_t2i = None
    num_sample = int(cfg.get("num_sample", 1))
    start_index = int(cfg.get("start_index", 0))
    _, process_and_save = _get_official_inference_utils()
    sample_idx = 0
    for epoch in range(num_sample):
        for batch_start, batch_rows in iter_batches(rows, batch_size):
            batch = _build_batch_from_rows(batch_rows, batch_start)
            original_text = list(batch["text"])
            cond_type = cfg.get("cond_type", "t2v")
            if use_t2i2v:
                image_batch = dict(batch)
                image_batch["text"] = original_text
                if cfg.get("prompt_refine", False):
                    image_batch["text"] = refine_prompts(original_text, type="t2i")
                if offload_model:
                    model_move_start = time.time()
                    model = _move_model(model, "cpu", dtype)
                    model_ae = _move_model(model_ae, "cpu", dtype)
                    optional_models["img_flux"] = _move_model(optional_models["img_flux"], device, dtype)
                    optional_models["img_flux_ae"] = _move_model(optional_models["img_flux_ae"], device, dtype)
                    _empty_cuda_cache_if_needed(device)
                    LOGGER.info(
                        "offload video diffusion model to cpu, load image flux model to gpu: %.3f s",
                        time.time() - model_move_start,
                    )
                x_cond, _ = sample_batch(
                    optional_models["img_flux"],
                    optional_models["img_flux_ae"],
                    model_t5,
                    model_clip,
                    cfg,
                    batch_rows,
                    collect_calib=False,
                    batch_start=batch_start,
                    precomputed_text_embeds=precomputed_text_embeds,
                    opt=sampling_option_t2i,
                    cond_type="t2v",
                    seed=sampling_option.seed + epoch if sampling_option.seed else None,
                    channel=int(cfg["img_flux"]["in_channels"]),
                    text_override=image_batch["text"],
                    neg_override=_get_neg_from_batch(image_batch),
                    precomputed_txt_key="txt_t2i",
                    precomputed_y_vec_key="y_vec_t2i",
                    precomputed_guidance_indices=(0,),
                )
                x_cond = x_cond.cpu()
                image_batch["name"] = process_and_save(
                    x_cond,
                    image_batch,
                    cfg,
                    img_sub_dir,
                    sampling_option_t2i,
                    epoch,
                    start_index,
                    saving=True,
                )
                ref_dir = os.path.join(save_dir, img_sub_dir)
                batch["ref"] = [os.path.join(ref_dir, f"{name}.png") for name in image_batch["name"]]
                batch["name"] = image_batch["name"]
                cond_type = "i2v_head"
                del x_cond
                _empty_cuda_cache_if_needed(device)
                if offload_model:
                    model_move_start = time.time()
                    model = _move_model(model, device, dtype)
                    model_ae = _move_model(model_ae, device, dtype)
                    optional_models["img_flux"] = _move_model(optional_models["img_flux"], "cpu", dtype)
                    optional_models["img_flux_ae"] = _move_model(optional_models["img_flux_ae"], "cpu", dtype)
                    _empty_cuda_cache_if_needed(device)
                    LOGGER.info(
                        "load video diffusion model to gpu, offload image flux model to cpu: %.3f s",
                        time.time() - model_move_start,
                    )

            batch["text"] = _prepare_video_text(cfg, original_text, cond_type, batch)
            x, _ = sample_batch(
                model,
                model_ae,
                model_t5,
                model_clip,
                cfg,
                batch_rows,
                collect_calib=False,
                batch_start=batch_start,
                precomputed_text_embeds=precomputed_text_embeds,
                opt=sampling_option,
                cond_type=cond_type,
                ref_paths=batch.get("ref", None),
                seed=sampling_option.seed + epoch if sampling_option.seed else None,
                channel=int(cfg["model"]["in_channels"]),
                text_override=batch["text"],
                neg_override=_get_neg_from_batch(batch),
            )
            x = x.cpu()
            process_and_save(
                x,
                batch,
                cfg,
                sub_dir,
                sampling_option,
                epoch,
                start_index,
                saving=True,
            )
            del x
            _empty_cuda_cache_if_needed(device)
            sample_idx += len(batch_rows)
    return sample_idx


@torch.inference_mode()
def collect_calibration_data(cfg, model, model_ae, model_t5, model_clip, rows, optional_models=None):
    save_dir = cfg.get("save_dir", cfg.get("outdir", "calib_data"))
    os.makedirs(save_dir, exist_ok=True)
    batch_size = int(cfg.get("batch_size", 1))
    payload = {
        "format": "opensorav2_quant_calib_v1",
        "model_type": "opensorav2",
        "sampling_option": dict(cfg.sampling_option),
        "batches": [],
    }
    precomputed_text_embeds = load_precomputed_text_embeds(cfg)
    optional_models = optional_models or {}
    sampling_option = get_sampling_option(cfg)
    sub_dir = _get_generation_subdir(cfg, sampling_option)
    os.makedirs(os.path.join(save_dir, sub_dir), exist_ok=True)
    use_t2i2v = bool(cfg.get("use_t2i2v", False))
    if use_t2i2v:
        if "img_flux" not in optional_models or "img_flux_ae" not in optional_models:
            raise ValueError("Config has use_t2i2v=True but img_flux/img_flux_ae models were not built.")
        img_sub_dir = os.path.join(sub_dir, "generated_condition")
        os.makedirs(os.path.join(save_dir, img_sub_dir), exist_ok=True)
        sampling_option_t2i = modify_option_to_t2i(
            sampling_option,
            distilled=True,
            img_resolution=cfg.get("img_resolution", "768px"),
        )
    else:
        img_sub_dir = None
        sampling_option_t2i = None
    start_index = int(cfg.get("start_index", 0))
    _, process_and_save = _get_official_inference_utils()
    sample_idx = 0
    for batch_start, batch_rows in iter_batches(rows, batch_size):
        batch = _build_batch_from_rows(batch_rows, batch_start)
        original_text = list(batch["text"])
        cond_type = cfg.get("cond_type", "t2v")
        if use_t2i2v:
            image_batch = dict(batch)
            image_batch["text"] = original_text
            if cfg.get("prompt_refine", False):
                image_batch["text"] = refine_prompts(original_text, type="t2i")
            x_cond, _ = sample_batch(
                optional_models["img_flux"],
                optional_models["img_flux_ae"],
                model_t5,
                model_clip,
                cfg,
                batch_rows,
                collect_calib=False,
                batch_start=batch_start,
                precomputed_text_embeds=precomputed_text_embeds,
                opt=sampling_option_t2i,
                cond_type="t2v",
                seed=sampling_option.seed if sampling_option.seed else None,
                channel=int(cfg["img_flux"]["in_channels"]),
                text_override=image_batch["text"],
                neg_override=_get_neg_from_batch(image_batch),
                precomputed_txt_key="txt_t2i",
                precomputed_y_vec_key="y_vec_t2i",
                precomputed_guidance_indices=(0,),
            )
            image_batch["name"] = process_and_save(
                x_cond.cpu(),
                image_batch,
                cfg,
                img_sub_dir,
                sampling_option_t2i,
                0,
                start_index,
                saving=True,
            )
            ref_dir = os.path.join(save_dir, img_sub_dir)
            batch["ref"] = [os.path.join(ref_dir, f"{name}.png") for name in image_batch["name"]]
            batch["name"] = image_batch["name"]
            cond_type = "i2v_head"

        batch["text"] = _prepare_video_text(cfg, original_text, cond_type, batch)
        x, calib_batch = sample_batch(
            model,
            model_ae,
            model_t5,
            model_clip,
            cfg,
            batch_rows,
            collect_calib=True,
            batch_start=batch_start,
            precomputed_text_embeds=precomputed_text_embeds,
            opt=sampling_option,
            cond_type=cond_type,
            ref_paths=batch.get("ref", None),
            seed=sampling_option.seed if sampling_option.seed else None,
            channel=int(cfg["model"]["in_channels"]),
            text_override=batch["text"],
            neg_override=_get_neg_from_batch(batch),
        )
        payload["batches"].append(calib_batch)
        process_and_save(
            x.cpu(),
            batch,
            cfg,
            sub_dir,
            sampling_option,
            0,
            start_index,
            saving=True,
        )
        sample_idx += len(batch_rows)
    torch.save(payload, os.path.join(save_dir, "calib_data.pt"))
    return os.path.join(save_dir, "calib_data.pt"), sample_idx


def replay_calibration(model, calib_payload, *, device, dtype, max_batches=None, desc="Replay calibration"):
    batches = calib_payload.get("batches", [])
    if max_batches is not None:
        batches = batches[: int(max_batches)]
    total_forwards = sum(len(batch["steps"]) for batch in batches)
    with tqdm(total=total_forwards, desc=desc, unit="forward", dynamic_ncols=True) as progress:
        for batch_idx, batch in enumerate(batches):
            progress.set_postfix(batch=f"{batch_idx + 1}/{len(batches)}")
            static_kwargs = {
                "img_ids": _to_device(batch["img_ids"], device, dtype),
                "txt": _to_device(batch["txt"], device, dtype),
                "txt_ids": _to_device(batch["txt_ids"], device, dtype),
                "y_vec": _to_device(batch["y_vec"], device, dtype),
                "cond": _to_device(batch["cond"], device, dtype),
                "guidance": _to_device(batch["guidance"], device, dtype),
            }
            for step in batch["steps"]:
                model_kwargs = dict(static_kwargs)
                model_kwargs["img"] = _to_device(step["img"], device, dtype)
                model_kwargs["timesteps"] = _to_device(step["timesteps"], device, dtype)
                _ = model(**model_kwargs)
                progress.update(1)


def _select_calib_steps_like_opensora1(steps, n_steps):
    if n_steps is None:
        return list(steps)
    n_steps = int(n_steps)
    if n_steps <= 0:
        return list(steps)
    n_total_steps = len(steps)
    if n_total_steps < n_steps:
        raise ValueError(f"OpenSora2 calibration payload has {n_total_steps} steps, fewer than requested n_steps={n_steps}.")
    stride = max(1, n_total_steps // n_steps)
    indices = list(range(0, n_total_steps, stride))
    return [steps[idx] for idx in indices]


def _count_calib_batch_samples(batch):
    text = batch.get("text", None)
    if isinstance(text, (list, tuple)):
        return len(text)
    return 1


def _slice_calib_value_by_samples(value, n_keep, n_total):
    if torch.is_tensor(value):
        if value.ndim > 0 and n_total > 0 and value.shape[0] % n_total == 0:
            repeat = value.shape[0] // n_total
            return value[: n_keep * repeat]
        return value
    if isinstance(value, list):
        return value[:n_keep] if len(value) == n_total else value
    if isinstance(value, tuple):
        return value[:n_keep] if len(value) == n_total else value
    return value


def _slice_calib_batch_like_opensora1(batch, n_keep, n_steps):
    n_total = _count_calib_batch_samples(batch)
    n_keep = min(int(n_keep), n_total)
    sliced = {}
    for key, value in batch.items():
        if key == "steps":
            continue
        sliced[key] = _slice_calib_value_by_samples(value, n_keep, n_total)

    selected_steps = _select_calib_steps_like_opensora1(batch.get("steps", []), n_steps)
    sliced["steps"] = [
        {key: _slice_calib_value_by_samples(value, n_keep, n_total) for key, value in step.items()}
        for step in selected_steps
    ]
    return sliced, n_keep


def limit_opensorav2_calib_payload_like_opensora1(calib_payload, config):
    calib_cfg = config.get("calib_data", {})
    n_steps = calib_cfg.get("n_steps", None)
    n_samples = calib_cfg.get("n_samples", None)
    n_samples = None if n_samples is None else int(n_samples)

    selected_batches = []
    selected_samples = 0
    for batch in calib_payload.get("batches", []):
        n_batch_samples = _count_calib_batch_samples(batch)
        if n_samples is None:
            n_keep = n_batch_samples
        else:
            remaining = n_samples - selected_samples
            if remaining <= 0:
                break
            n_keep = min(n_batch_samples, remaining)
        sliced_batch, n_kept = _slice_calib_batch_like_opensora1(batch, n_keep, n_steps)
        selected_batches.append(sliced_batch)
        selected_samples += n_kept

    limited_payload = dict(calib_payload)
    limited_payload["batches"] = selected_batches
    total_forwards = sum(len(batch.get("steps", [])) for batch in selected_batches)
    step_counts = [len(batch.get("steps", [])) for batch in selected_batches]
    LOGGER.info(
        "Selected OpenSora2 calibration subset with OpenSora1.0 rules: samples=%d, batches=%d, "
        "steps_per_batch=%s, total_forwards=%d (configured n_samples=%s, n_steps=%s).",
        selected_samples,
        len(selected_batches),
        step_counts[:5],
        total_forwards,
        n_samples,
        n_steps,
    )
    return limited_payload


def _has_optimization_params(optimization):
    if optimization is None:
        return False
    params = optimization.get("params", None)
    return params is not None and len(params) > 0


def _iter_layer_weight_quantizers(layer):
    yield layer.weight_quantizer
    if getattr(layer, "split", 0) != 0 and hasattr(layer, "weight_quantizer_0"):
        yield layer.weight_quantizer_0


def _collect_weight_opt_param_groups(qnn, config, param_types):
    param_groups = []
    for param_type in param_types:
        params = []
        seen = set()
        for layer in qnn.model.modules():
            if not isinstance(layer, QuantLayer):
                continue
            for quantizer in _iter_layer_weight_quantizers(layer):
                param = getattr(quantizer, param_type, None)
                if not isinstance(param, torch.nn.Parameter) or not param.requires_grad:
                    continue
                param_id = id(param)
                if param_id in seen:
                    continue
                seen.add(param_id)
                params.append(param)
        if len(params) == 0:
            raise RuntimeError(f"No trainable weight quantizer parameter found for `{param_type}`.")
        param_groups.append(
            {
                "params": params,
                "lr": float(getattr(config.quant.weight.optimization.params, param_type).lr),
            }
        )
    return param_groups


def _opensorav2_calib_step_kwargs(batch, step):
    return {
        "img": step["img"],
        "img_ids": batch["img_ids"],
        "txt": batch["txt"],
        "txt_ids": batch["txt_ids"],
        "y_vec": batch["y_vec"],
        "cond": batch.get("cond", None),
        "timesteps": step["timesteps"],
        "guidance": batch["guidance"],
    }


def _iter_opensorav2_calib_steps(calib_payload, max_records=None):
    count = 0
    for batch in calib_payload.get("batches", []):
        for step in batch.get("steps", []):
            yield batch, step
            count += 1
            if max_records is not None and count >= int(max_records):
                return


def _mse_reconstruction_loss(pred, tgt, p=2):
    return (pred.float() - tgt.float()).abs().pow(int(p)).mean()


def _opensorav2_temporal_relation_loss(pred, tgt, img_ids):
    if pred.ndim != 3 or tgt.ndim != 3 or img_ids is None or img_ids.ndim < 3:
        return _mse_reconstruction_loss(pred, tgt)

    temporal_ids = img_ids[0, :, 0].round().long()
    unique_temporal_ids = torch.unique(temporal_ids, sorted=True)
    if unique_temporal_ids.numel() < 2:
        return _mse_reconstruction_loss(pred, tgt)

    pred_frames = []
    tgt_frames = []
    for temporal_id in unique_temporal_ids:
        token_mask = temporal_ids == temporal_id
        if not torch.any(token_mask):
            continue
        pred_frames.append(pred[:, token_mask, :].float().reshape(pred.shape[0], -1))
        tgt_frames.append(tgt[:, token_mask, :].float().reshape(tgt.shape[0], -1))
    if len(pred_frames) < 2:
        return _mse_reconstruction_loss(pred, tgt)

    pred_frames = torch.stack(pred_frames, dim=1)
    tgt_frames = torch.stack(tgt_frames, dim=1)
    pred_frames = torch.nn.functional.normalize(pred_frames, p=2, dim=2)
    tgt_frames = torch.nn.functional.normalize(tgt_frames, p=2, dim=2)
    pred_sim = torch.bmm(pred_frames, pred_frames.transpose(1, 2)).reshape(-1, pred_frames.shape[1])
    tgt_sim = torch.bmm(tgt_frames, tgt_frames.transpose(1, 2)).reshape(-1, tgt_frames.shape[1])
    return torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(pred_sim, dim=1),
        torch.nn.functional.softmax(tgt_sim, dim=1),
        reduction="mean",
    )


def _opensorav2_reconstruction_loss(pred, tgt, img_ids, loss_cfg):
    loss_type = str(loss_cfg.get("reconstruction_loss_type", "mse")).lower()
    if loss_type == "relation":
        return _opensorav2_temporal_relation_loss(pred, tgt, img_ids)
    if loss_type in ("mse", "lp"):
        return _mse_reconstruction_loss(pred, tgt, p=loss_cfg.get("p", 2))
    raise ValueError(f"Unsupported OpenSora2 reconstruction loss: {loss_type}")


def _cache_opensorav2_fp_outputs(qnn, calib_payload, config, *, device, dtype, fp_layer_list):
    optimization = config.quant.weight.optimization
    max_records = optimization.get("max_cached_steps", None)
    records = []
    qnn.eval()
    qnn.set_quant_state(False, False)
    if fp_layer_list:
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=fp_layer_list,
            quant_level="per_layer",
            weight_quant=False,
            act_quant=False,
            prefix="",
        )
    total_records = sum(1 for _ in _iter_opensorav2_calib_steps(calib_payload, max_records=max_records))
    if total_records == 0:
        raise RuntimeError("OpenSora2 calibration payload contains no denoising steps for optimization.")

    with torch.no_grad(), tqdm(
        total=total_records,
        desc="Cache OpenSora2 FP outputs",
        unit="forward",
        dynamic_ncols=True,
    ) as progress:
        for batch, step in _iter_opensorav2_calib_steps(calib_payload, max_records=max_records):
            kwargs_cpu = _opensorav2_calib_step_kwargs(batch, step)
            kwargs = _to_device(kwargs_cpu, device, dtype)
            target = qnn(**kwargs).detach().cpu()
            records.append(
                {
                    "kwargs": kwargs_cpu,
                    "target": target,
                    "img_ids": batch["img_ids"],
                    "timestep": int(step.get("timestep", -1)),
                }
            )
            progress.update(1)
    return records


def run_opensorav2_weight_optimization(
    cfg,
    config,
    qnn,
    calib_payload,
    *,
    device,
    dtype,
    fp_layer_list,
):
    optimization = config.quant.weight.get("optimization", None)
    if not _has_optimization_params(optimization):
        LOGGER.info("No OpenSora2 weight optimization params in ptq_config; skip Q-VDiT reconstruction.")
        return
    if optimization.get("stages", None):
        raise NotImplementedError("OpenSora2 Q-VDiT staged weight optimization is not implemented.")
    if bool(optimization.get("joint_weight_act_opt", False)):
        raise NotImplementedError("OpenSora2 Q-VDiT only supports sequential weight optimization.")
    if bool(optimization.get("use_grad", False)):
        raise NotImplementedError("OpenSora2 Q-VDiT reconstruction does not support gradient-cache loss.")

    param_types = list(optimization.params.keys())
    if "alpha" in param_types and config.quant.weight.quantizer.round_mode != "learned_hard_sigmoid":
        raise ValueError("Optimizing `alpha` requires round_mode='learned_hard_sigmoid'.")

    LOGGER.info(
        "Starting OpenSora2 Q-VDiT weight optimization: params=%s, iters=%s, loss=%s",
        param_types,
        int(optimization.iters),
        optimization.loss.get("reconstruction_loss_type", "mse"),
    )
    records = _cache_opensorav2_fp_outputs(
        qnn,
        calib_payload,
        config,
        device=device,
        dtype=dtype,
        fp_layer_list=fp_layer_list,
    )

    qnn.fp_layer_list = fp_layer_list or []
    qnn.set_module_name_for_quantizer(module=qnn.model)
    opt_d = {"weight": param_types, "activation": None}
    qnn.replace_quant_buffer_with_parameter(opt_d)
    try:
        optimizer = torch.optim.Adam(_collect_weight_opt_param_groups(qnn, config, param_types))
        qnn.eval()
        qnn.set_quant_state(True, False)
        if fp_layer_list:
            qnn.set_layer_quant(
                model=qnn,
                module_name_list=fp_layer_list,
                quant_level="per_layer",
                weight_quant=False,
                act_quant=False,
                prefix="",
            )

        iters = int(optimization.iters)
        loss_cfg = optimization.get("loss", {})
        initial_loss = None
        final_loss = None
        skipped_steps = 0
        valid_steps = 0
        for i in tqdm(range(iters), desc="OpenSora2 Q-VDiT weight opt", leave=True, dynamic_ncols=True):
            record = records[i % len(records)]
            kwargs = _to_device(record["kwargs"], device, dtype)
            target = _to_device(record["target"], device, dtype)
            img_ids = _to_device(record["img_ids"], device, dtype)
            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                pred = qnn(**kwargs)
                loss = _opensorav2_reconstruction_loss(pred, target, img_ids, loss_cfg)
            if not torch.isfinite(loss):
                skipped_steps += 1
                LOGGER.warning(
                    "Skip non-finite OpenSora2 Q-VDiT loss at iter=%d timestep=%s.",
                    i,
                    record["timestep"],
                )
                continue
            loss_value = float(loss.detach().cpu())
            if initial_loss is None:
                initial_loss = loss_value
            final_loss = loss_value
            valid_steps += 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [param for group in optimizer.param_groups for param in group["params"] if param.grad is not None],
                max_norm=1.0,
            )
            optimizer.step()
            if (i + 1) % 100 == 0:
                LOGGER.info("OpenSora2 Q-VDiT weight opt iter=%d/%d loss=%.6f", i + 1, iters, loss_value)

        LOGGER.info(
            "Finished OpenSora2 Q-VDiT weight optimization: initial_loss=%.6f final_loss=%.6f valid=%d/%d skipped=%.2f%%",
            -1.0 if initial_loss is None else initial_loss,
            -1.0 if final_loss is None else final_loss,
            valid_steps,
            iters,
            100.0 * float(skipped_steps) / float(max(iters, 1)),
        )
    finally:
        qnn.replace_quant_parameter_with_buffers(opt_d)
        qnn.eval()


def read_part_fp_list(config, opt):
    if not bool(opt.get("part_fp", False)):
        return []
    part_fp_list = config.get("part_fp_list", None)
    if part_fp_list is None:
        return []
    with open(part_fp_list, "r", encoding="utf-8") as f:
        layers = [line.strip() for line in f if line.strip()]
    if opt.get("fp_ratio", None) is not None:
        layers = layers[: int(len(layers) * float(opt.fp_ratio))]
    return layers


def build_quant_model(model, config, opt, *, device, dtype):
    wq_params = config.quant.weight.quantizer
    aq_params = config.quant.activation.quantizer
    use_weight_quant = bool(wq_params)
    use_act_quant = bool(aq_params)
    if bool(opt.get("skip_quant_weight", False)):
        use_weight_quant = False
    if bool(opt.get("skip_quant_act", False)):
        use_act_quant = False
    if config.get("mixed_precision", False) and use_weight_quant:
        wq_params["mixed_precision"] = config.mixed_precision
    if opt.get("smooth_quant_alpha", None) is not None:
        if not aq_params.smooth_quant.enable:
            raise ValueError("--smooth_quant_alpha was set but smooth_quant is disabled in ptq_config.")
        aq_params.smooth_quant.alpha = opt.smooth_quant_alpha

    qnn = QuantModel(
        model=model,
        weight_quant_params=wq_params,
        act_quant_params=aq_params,
        model_type="opensorav2",
    )
    qnn.to(device=device, dtype=dtype).eval()
    fp_layer_list = read_part_fp_list(config, opt)
    if fp_layer_list:
        qnn.fp_layer_list = fp_layer_list
    return qnn, use_weight_quant, use_act_quant, fp_layer_list


def disable_smooth_quant_for_layers(qnn, module_name_list):
    if not module_name_list:
        return
    qnn.set_layer_smooth_quant(
        model=qnn,
        module_name_list=module_name_list,
        smooth_quant=False,
        smooth_quant_running_stat=False,
    )


def configure_quant_state(qnn, config, opt, use_weight_quant, use_act_quant, fp_layer_list):
    aq_params = config.quant.activation.quantizer
    smooth_enabled = bool(aq_params.smooth_quant.enable) and not bool(opt.get("disable_smooth_quant", False))
    qnn.set_quant_state(False, False)
    qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)
    qnn.set_token_clipping(enabled=False, clip_config=None)

    if smooth_enabled:
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        disable_smooth_quant_for_layers(qnn, fp_layer_list)

    qnn.set_quant_state(use_weight_quant, use_act_quant)
    if fp_layer_list:
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=fp_layer_list,
            quant_level="per_layer",
            weight_quant=False,
            act_quant=False,
            prefix="",
        )
    qnn.set_quant_init_done("activation")


def load_or_initialize_quant_params(qnn, config, opt, quant_ckpt):
    aq_params = config.quant.activation.quantizer
    smooth_enabled = bool(aq_params.smooth_quant.enable) and not bool(opt.get("disable_smooth_quant", False))
    if quant_ckpt is not None and os.path.exists(quant_ckpt):
        qnn.set_quant_init_done("weight")
        load_quant_params(qnn, quant_ckpt)
        return True
    if smooth_enabled:
        raise FileNotFoundError(
            "SmoothQuant/ViDiT-Q requires a PTQ checkpoint with activation scales. "
            f"Missing quant_ckpt: {quant_ckpt}"
        )
    LOGGER.warning("Quant checkpoint not found; weight quantization will initialize on first forward: %s", quant_ckpt)
    return False


def run_opensorav2_ptq(cfg, config, qnn, calib_payload, *, device, dtype, use_weight_quant, use_act_quant, fp_layer_list):
    calib_payload = limit_opensorav2_calib_payload_like_opensora1(calib_payload, config)
    aq_params = config.quant.activation.quantizer
    smooth_enabled = bool(aq_params.smooth_quant.enable) and not bool(cfg.get("disable_smooth_quant", False))

    if smooth_enabled:
        LOGGER.info("Collecting SmoothQuant activation scales from OpenSora2 calibration data.")
        qnn.set_quant_state(False, False)
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=True)
        disable_smooth_quant_for_layers(qnn, fp_layer_list)
        replay_calibration(qnn, calib_payload, device=device, dtype=dtype, desc="SmoothQuant calibration")
        qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False)
        disable_smooth_quant_for_layers(qnn, fp_layer_list)
    else:
        qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=False)

    LOGGER.info("Initializing OpenSora2 quantization parameters from calibration data.")
    qnn.set_quant_state(use_weight_quant, use_act_quant)
    if fp_layer_list:
        qnn.set_layer_quant(
            model=qnn,
            module_name_list=fp_layer_list,
            quant_level="per_layer",
            weight_quant=False,
            act_quant=False,
            prefix="",
        )
    disable_smooth_quant_for_layers(qnn, fp_layer_list)
    qnn.set_quant_init_done("activation")
    replay_calibration(qnn, calib_payload, device=device, dtype=dtype, desc="Quant init calibration")
    qnn.set_quant_init_done("weight")
    run_opensorav2_weight_optimization(
        cfg,
        config,
        qnn,
        calib_payload,
        device=device,
        dtype=dtype,
        fp_layer_list=fp_layer_list,
    )
    qnn.set_module_name_for_quantizer(module=qnn.model)
    return qnn.get_quant_params_dict()


def load_quant_config(path):
    if path is None:
        raise ValueError("`ptq_config` is required for OpenSora2 quantization.")
    return OmegaConf.load(path)


def count_quant_layers(model):
    return sum(1 for module in model.modules() if isinstance(module, QuantLayer))
