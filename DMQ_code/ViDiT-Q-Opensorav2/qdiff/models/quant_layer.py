import logging
import re
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Union
import time # DEBUG_ONLY
from omegaconf import ListConfig

from qdiff.quantizer.base_quantizer import WeightQuantizer, ActQuantizer, StraightThrough, pseudo_quantize_tensor_asymmetric
from qdiff.quantizer.dynamic_quantizer import DynamicActQuantizer
import diffusers
logger = logging.getLogger(__name__)


def fast_hadamard_transform(x, normalize=True):
    d = x.shape[-1]
    n = int(math.log2(d))
    assert d == 2**n, "Dimension must be a power of 2 for FWHT"

    original_shape = x.shape
    x = x.reshape(-1, d)
    if not torch.is_grad_enabled() or not x.requires_grad:
        x = x.clone()
        for i in range(n):
            half_d = 1 << i
            x_view = x.reshape(-1, d // (2 * half_d), 2, half_d)
            a = x_view[..., 0, :].clone()
            b = x_view[..., 1, :].clone()
            x_view[..., 0, :].copy_(a + b)
            x_view[..., 1, :].copy_(a - b)
        if normalize:
            x.div_(math.sqrt(d))
        return x.reshape(original_shape)

    for i in range(n):
        half_d = 1 << i
        x = x.reshape(-1, d // (2 * half_d), 2, half_d)
        a = x[..., 0, :]
        b = x[..., 1, :]
        x = torch.cat([a + b, a - b], dim=-1)
    if normalize:
        x = x / math.sqrt(d)
    return x.reshape(original_shape)


class BlockHadamardRotator:
    def __init__(self, dim, block_size=128, device="cpu", seed=42):
        self.dim = int(dim)
        self.block_size = int(block_size)
        self.seed = int(seed)
        if self.dim % self.block_size != 0:
            raise ValueError(f"Dimension {dim} must be divisible by block_size {block_size} for BlockHadamardRotator.")
        self.num_blocks = self.dim // self.block_size
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
            self.random_sign = torch.randint(0, 2, (self.dim,), device=device).float() * 2 - 1

    def rotate_activations(self, x):
        x = x * self.random_sign.to(x.device, dtype=x.dtype)
        orig_shape = x.shape
        x = x.reshape(*orig_shape[:-1], self.num_blocks, self.block_size)
        x = fast_hadamard_transform(x)
        return x.reshape(orig_shape)

    def rotate_weights(self, w):
        orig_shape = w.shape
        w = w * self.random_sign.to(w.device, dtype=w.dtype)
        w = w.reshape(w.shape[0], self.num_blocks, self.block_size)
        w = fast_hadamard_transform(w)
        return w.reshape(orig_shape)

def find_interval(timerange, timestep_id):
    for index, interval in enumerate(timerange):
        if interval[0] <= timestep_id <= interval[1]:
            return index
    return None  # If timestep_id is not within any interval


def fake_quantize_with_scale(x: torch.Tensor, bits: int, scale: torch.Tensor):
    q_max = max((2 ** (bits - 1)) - 1, 1)
    scale = scale.to(device=x.device, dtype=x.dtype).clamp_min(1e-6)
    x_q = torch.round(x / scale).clamp(-q_max, q_max)
    return x_q * scale


def fake_quantize_asymmetric_with_zero_point(x: torch.Tensor, bits: int, reduce_dims=None):
    if x is None or x.numel() == 0:
        return x
    x_fp = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_min = 0.0
    q_max = float((2 ** int(bits)) - 1)
    if reduce_dims is None:
        reduce_dims = (-1,)
    if isinstance(reduce_dims, int):
        reduce_dims = (reduce_dims,)
    normalized_reduce_dims = []
    for dim in reduce_dims:
        dim = int(dim)
        if dim < 0:
            dim = x_fp.dim() + dim
        normalized_reduce_dims.append(dim)
    reduce_dims = tuple(sorted(set(normalized_reduce_dims)))
    lowers = x_fp.amin(dim=reduce_dims, keepdim=True)
    uppers = x_fp.amax(dim=reduce_dims, keepdim=True)
    scale = ((uppers - lowers) / q_max).clamp_min(1e-6)
    zero_point = torch.round(-lowers / scale).clamp(q_min, q_max)
    q = torch.round(x_fp / scale) + zero_point
    q = torch.clamp(q, q_min, q_max)
    return ((q - zero_point) * scale).to(dtype=x.dtype)


_HADAMARD_CACHE = {}


def get_hadamard_matrix(order: int, device, dtype):
    key = (int(order), str(device), str(dtype))
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    if order <= 0 or (order & (order - 1)) != 0:
        raise ValueError(f"Hadamard order must be power of 2, got {order}")
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    cur = 1
    while cur < order:
        h = torch.cat(
            [
                torch.cat([h, h], dim=1),
                torch.cat([h, -h], dim=1),
            ],
            dim=0,
        )
        cur *= 2
    h = (h / math.sqrt(order)).to(dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


class QuantLayer(nn.Module):
    """
    Quantized Module that can perform quantized convolution or normal convolution.
    To activate quantization, please use set_quant_state function.
    """
    def __init__(self, org_module: Union[nn.Conv2d, nn.Linear, nn.Conv1d], weight_quant_params: dict = {},
                 act_quant_params: dict = {}, disable_act_quant: bool = False, act_quant_mode: str = 'qdiff'):
        super(QuantLayer, self).__init__()
        # self._orginal_module = org_module
        self.weight_quant_params = weight_quant_params
        self.act_quant_params = act_quant_params
        
        if isinstance(org_module, nn.Conv2d):
            self.fwd_kwargs = dict(stride=org_module.stride, padding=org_module.padding,
                                   dilation=org_module.dilation, groups=org_module.groups)
            self.fwd_func = F.conv2d
        elif isinstance(org_module, nn.Conv1d):
            self.fwd_kwargs = dict(stride=org_module.stride, padding=org_module.padding,
                                   dilation=org_module.dilation, groups=org_module.groups)
            self.fwd_func = F.conv1d
        else:
            self.in_features = org_module.in_features
            self.fwd_kwargs = dict()
            self.fwd_func = F.linear
        self.weight = org_module.weight
        # self.org_weight = org_module.weight.data.clone()
        self.org_weight = org_module.weight
        if org_module.bias is not None:
            self.bias = org_module.bias
            # self.org_bias = org_module.bias.data.clone()
            self.org_bias = org_module.bias
        else:
            self.bias = None
            self.org_bias = None
        self.org_module = org_module

        self.hadamard_rotation = False
        self.rotator = None
        hadamard_cfg = act_quant_params.get("hadamard_rotation", {}) if act_quant_params is not None else {}
        hadamard_enable = False
        if isinstance(hadamard_cfg, bool):
            hadamard_enable = hadamard_cfg
            hadamard_block_size = 128
            hadamard_seed = 42
        else:
            hadamard_enable = hadamard_cfg.get("enable", False)
            hadamard_block_size = int(hadamard_cfg.get("block_size", 128))
            hadamard_seed = int(hadamard_cfg.get("seed", 42))
        if hadamard_enable and isinstance(org_module, nn.Linear):
            if self.in_features % hadamard_block_size == 0:
                self.hadamard_rotation = True
                self.rotator = BlockHadamardRotator(
                    self.in_features,
                    block_size=hadamard_block_size,
                    device=self.weight.device,
                    seed=hadamard_seed,
                )
            else:
                logger.warning(
                    "Disable Hadamard rotation for Linear(in_features=%d): "
                    "not divisible by block_size=%d.",
                    self.in_features,
                    hadamard_block_size,
                )

        # set use_quant as False, use set_quant_state to set
        self.weight_quant = False
        self.act_quant = False
        self.act_quant_mode = act_quant_mode
        self.disable_act_quant = disable_act_quant

        # initialize quantizer
        self.weight_quantizer = None
        if self.weight_quant_params is not None:
            self.weight_quantizer = WeightQuantizer(self.weight_quant_params)
        self.weight_quantizer_0 = None
        if self.act_quant_params is not None:
            if self.act_quant_params.get('dynamic',False):
                self.act_quantizer = DynamicActQuantizer(self.act_quant_params)
            else:
                self.act_quantizer = ActQuantizer(self.act_quant_params)
        self.split = 0

        self.activation_function = StraightThrough()
        self.ignore_reconstruction = False

        self.extra_repr = org_module.extra_repr
        self.module_name = None
        self.activation_jitter_observer = None
        self.token_clipping = False
        self.token_clipping_config = None
        # for smooth quant
        smooth_quant_params = act_quant_params.get("smooth_quant", {})
        self.smooth_quant = smooth_quant_params.get("enable", False)
        if self.smooth_quant:
            cur_timerange_id = 0
            self.timerange = smooth_quant_params.get("timerange", [[0, 1000]])
            # check the time range
            pre_t = -1
            for r in self.timerange:
                assert r[0] == pre_t + 1
                pre_t = r[1]
            assert pre_t == 1000

            self.timerange_num = len(self.timerange)  # how many ranges (how many alphas)
            self.act_quantizer.register_buffer("act_scale", None)
            self.channel_wise_scale_type = smooth_quant_params.get("channel_wise_scale_type", "dynamic")
            self.smooth_quant_momentum = smooth_quant_params.get("momentum", 0)
            self.smooth_quant_alpha = smooth_quant_params.get("alpha", None)
            # assert self.timerange_num == len(self.smooth_quant_alpha)
            self.smooth_quant_running_stat = False

        sq_redit_q_params = act_quant_params.get("sq_redit_q", {})
        self.sq_redit_q = sq_redit_q_params.get("enable", False)
        if self.sq_redit_q:
            self.sq_redit_k = int(sq_redit_q_params.get("k_interval", 4))
            self.sq_redit_bits_key = int(sq_redit_q_params.get("bits_key", 6))
            self.sq_redit_bits_res = int(sq_redit_q_params.get("bits_res", 3))
            self.register_buffer("sq_redit_key_scale", None)
            self.register_buffer("sq_redit_res_scale", None)
            self.register_buffer("sq_redit_stat_mask", None)

        star_q_params = act_quant_params.get("star_q", {})
        self.star_q = star_q_params.get("enable", False)
        if self.star_q:
            self.star_q_step_threshold = int(star_q_params.get("step_threshold", 4))
            self.star_q_layer_threshold = int(star_q_params.get("layer_threshold", 2))
            self.star_q_k_interval = int(star_q_params.get("k_interval", 4))
            self.star_q_bits_base = int(star_q_params.get("bits_base", 8))
            self.star_q_bits_res = int(star_q_params.get("bits_res", 3))
            self.star_q_granularity = str(star_q_params.get("granularity", "per_token"))
            self.star_q_total_steps = int(
                star_q_params.get(
                    "total_steps",
                    self.act_quant_params.get("n_denoise_steps", 20),
                )
            )

        fat_guided_params = act_quant_params.get("fat_guided", {})
        self.fat_guided = fat_guided_params.get("enable", False)
        if self.fat_guided:
            self.fat_guided_theta = float(fat_guided_params.get("theta", math.sqrt(2) / 2.0))
            self.register_buffer("fat_guided_outlier_score", None)
            self.register_buffer("fat_guided_spatial_score", None)
            self.register_buffer("fat_guided_temporal_score", None)
            self.register_buffer("fat_guided_semantic_score", None)
            self.register_buffer("fat_guided_outlier_idx", None)
            self.register_buffer("fat_guided_sponge_idx", None)

        tla_whiprot_params = act_quant_params.get("tla_whiprot", {})
        self.tla_whiprot = tla_whiprot_params.get("enable", False)
        if self.tla_whiprot:
            self.register_buffer("tla_whiprot_rotation", None)
            self.register_buffer("tla_whiprot_alpha", None)
            self.tla_whiprot_apply_after_smooth_quant = bool(
                tla_whiprot_params.get("apply_after_smooth_quant", True)
            )

        ptar_q_params = act_quant_params.get("ptar_q", {})
        self.ptar_q = ptar_q_params.get("enable", False)
        if self.ptar_q:
            self.ptar_q_fallback_tau = float(ptar_q_params.get("fallback_tau", 0.35))
            self.ptar_q_force_temporal = bool(ptar_q_params.get("force_temporal", False))

        st_budget_fat_params = act_quant_params.get("st_budget_fat", {})
        self.st_budget_fat = st_budget_fat_params.get("enable", False)
        if self.st_budget_fat:
            self.st_budget_fat_joint_alpha = float(st_budget_fat_params.get("joint_alpha", 0.5))
            self.st_budget_fat_ratios = list(st_budget_fat_params.get("ratios", [0.1, 0.2, 0.3, 0.4]))
            self.st_budget_fat_early_bits = list(st_budget_fat_params.get("early_bits", [7, 6, 5, 4]))
            self.st_budget_fat_late_bits = list(st_budget_fat_params.get("late_bits", [5, 4, 3, 2]))
            self.st_budget_fat_early_steps = int(st_budget_fat_params.get("early_steps", 6))
            self.st_budget_fat_total_steps = int(st_budget_fat_params.get("total_steps", 20))
            self.register_buffer("st_budget_fat_channel_order", None)

        sqqua_params = act_quant_params.get("sqqua", {})
        self.sqqua = sqqua_params.get("enable", False)
        if self.sqqua:
            self.sqqua_block_size = int(sqqua_params.get("block_size", 128))
            self.sqqua_apply_only_after_smooth_quant = bool(sqqua_params.get("only_after_smooth_quant", True))

        fat_aigq_params = act_quant_params.get("fat_aigq", {})
        self.fat_aigq = fat_aigq_params.get("enable", False)
        if self.fat_aigq:
            self.fat_aigq_ratios = list(fat_aigq_params.get("ratios", [0.1, 0.2, 0.3, 0.4]))
            self.fat_aigq_bits_high = list(fat_aigq_params.get("bits_high", [7, 6, 5, 4]))
            self.fat_aigq_bits_mid = list(fat_aigq_params.get("bits_mid", [6, 5, 4, 3]))
            self.fat_aigq_bits_low = list(fat_aigq_params.get("bits_low", [5, 4, 3, 2]))
            self.fat_aigq_default_theta_high = float(fat_aigq_params.get("default_theta_high", 0.05))
            self.fat_aigq_default_theta_low = float(fat_aigq_params.get("default_theta_low", 0.01))
            self.register_buffer("fat_aigq_channel_order", None)
            self.register_buffer("fat_aigq_theta_high", torch.tensor(self.fat_aigq_default_theta_high, dtype=torch.float32))
            self.register_buffer("fat_aigq_theta_low", torch.tensor(self.fat_aigq_default_theta_low, dtype=torch.float32))
            self.fat_aigq_prev_fingerprint = None
            self.fat_aigq_prev_timestep = None

        f_sqr_params = act_quant_params.get("f_sqr", {})
        self.f_sqr = f_sqr_params.get("enable", False)
        if self.f_sqr:
            self.f_sqr_ratios = list(f_sqr_params.get("ratios", [0.1, 0.2, 0.3, 0.4]))
            self.f_sqr_bits_high = list(f_sqr_params.get("bits_high", [6, 5, 4, 3]))
            self.f_sqr_bits_mid = list(f_sqr_params.get("bits_mid", [5, 4, 3, 2]))
            self.f_sqr_bits_low = list(f_sqr_params.get("bits_low", [4, 3, 2, 2]))
            self.f_sqr_alpha_min = float(f_sqr_params.get("alpha_min", 0.1))
            self.f_sqr_alpha_max = float(f_sqr_params.get("alpha_max", 0.9))
            self.f_sqr_core_ratio = float(f_sqr_params.get("core_ratio", 0.1))
            self.f_sqr_default_theta_high = float(f_sqr_params.get("default_theta_high", 0.05))
            self.f_sqr_default_theta_low = float(f_sqr_params.get("default_theta_low", 0.01))
            self.register_buffer("f_sqr_channel_order", None)
            self.register_buffer("f_sqr_alpha_vec", None)
            self.register_buffer("f_sqr_theta_high", torch.tensor(self.f_sqr_default_theta_high, dtype=torch.float32))
            self.register_buffer("f_sqr_theta_low", torch.tensor(self.f_sqr_default_theta_low, dtype=torch.float32))
            self.f_sqr_prev_fingerprint = None
            self.f_sqr_prev_timestep = None

        zc_str_params = act_quant_params.get("zc_str", {})
        self.zc_str = zc_str_params.get("enable", False)
        if self.zc_str:
            self.zc_str_update_freq = int(zc_str_params.get("update_freq", 4))
            self.zc_str_ratios = list(zc_str_params.get("ratios", [0.2, 0.6]))
            self.zc_str_bits = list(zc_str_params.get("bits", [6, 4, 2]))
            self.zc_str_last_step = -1
            self.zc_str_cached_masks = None

        tec_q_params = act_quant_params.get("tec_q", {})
        self.tec_q = bool(tec_q_params.get("enable", False))
        self.tec_q_runtime_weight_sum = bool(tec_q_params.get("runtime_weight_sum", True))
        self.tec_q_support_special_quant = bool(tec_q_params.get("support_special_quant", False))
        if self.fwd_func is F.linear:
            self.register_buffer("tec_q_weight_row_sum", self.org_weight.detach().float().sum(dim=1))
        else:
            self.register_buffer("tec_q_weight_row_sum", None)

        meg_bs_params = act_quant_params.get("meg_bs", {})
        self.meg_bs = bool(meg_bs_params.get("enable", False))
        if self.meg_bs:
            self.meg_bs_mode = str(meg_bs_params.get("mode", "dynamic_module"))
            self.meg_bs_delta = float(meg_bs_params.get("delta", 0.03))
            self.meg_bs_bits_high = int(meg_bs_params.get("bits_high", 8))
            self.meg_bs_bits_low = int(meg_bs_params.get("bits_low", 4))
            self.meg_bs_reset_on_timestep_increase = bool(
                meg_bs_params.get("reset_on_timestep_increase", True)
            )
            self.meg_bs_eps = float(meg_bs_params.get("eps", 1.0e-6))
            self.meg_bs_num_stages = int(meg_bs_params.get("num_stages", 6))
            stage_bits = meg_bs_params.get("stage_bits", [8, 8, 4, 4, 8, 8])
            self.meg_bs_stage_bits = [int(bit) for bit in stage_bits]
            if self.meg_bs_mode == "block_stage":
                if len(self.meg_bs_stage_bits) != self.meg_bs_num_stages:
                    raise ValueError(
                        f"MEG-BS block_stage expects num_stages={self.meg_bs_num_stages}, "
                        f"but got {len(self.meg_bs_stage_bits)} stage_bits"
                    )
                default_suffixes = [
                    "attn.k",
                    "attn.proj",
                    "attn.q",
                    "attn.v",
                    "attn_temp.k",
                    "attn_temp.proj",
                    "attn_temp.q",
                    "attn_temp.v",
                    "cross_attn.kv_linear",
                    "cross_attn.proj",
                    "cross_attn.q_linear",
                    "mlp.fc1",
                    "mlp.fc2",
                ]
                self.meg_bs_target_suffixes = tuple(
                    str(item)
                    for item in meg_bs_params.get("target_module_suffixes", default_suffixes)
                )
            else:
                self.meg_bs_target_suffixes = tuple()
            self.register_buffer(
                "meg_bs_cumulative_error",
                torch.zeros((), dtype=torch.float32),
            )
            self.register_buffer("meg_bs_prev_energy_signature", None)
            self.meg_bs_prev_timestep = None
            self.meg_bs_last_bit = None
            self.meg_bs_last_stage = None
            self.meg_bs_low_precision_hits = 0
            self.meg_bs_high_precision_hits = 0

    def _record_pre_quant_input(self, x: torch.Tensor):
        observer = getattr(self, "activation_jitter_observer", None)
        if observer is None or x is None:
            return
        observer.capture_pre_quant_input(
            module_name=getattr(self, "module_name", "unknown"),
            timestep=int(getattr(self, "cur_timestep_id", 0)),
            x_fp=x,
        )

    def _record_post_quant_input(self, x_q: torch.Tensor):
        observer = getattr(self, "activation_jitter_observer", None)
        if observer is None or x_q is None:
            return
        observer.capture_quantized_input(
            module_name=getattr(self, "module_name", "unknown"),
            timestep=int(getattr(self, "cur_timestep_id", 0)),
            x_q=x_q,
            quant_state=getattr(self.act_quantizer, "last_observation", None),
        )

    def _get_tec_q_weight_row_sum(self, weight: torch.Tensor):
        if not self.tec_q or self.fwd_func is not F.linear:
            return None
        if self.tec_q_runtime_weight_sum and weight is not None and weight.dim() == 2:
            return torch.nan_to_num(weight.float(), nan=0.0, posinf=0.0, neginf=0.0).sum(dim=1)
        if self.tec_q_weight_row_sum is None:
            return None
        return self.tec_q_weight_row_sum.to(device=weight.device if weight is not None else self.weight.device)

    def _resolve_clip_entry(self):
        if not self.token_clipping or self.token_clipping_config is None:
            return None
        if self.module_name is None:
            return None

        layer_cfg = self.token_clipping_config.get(self.module_name)
        if layer_cfg is None and self.module_name.startswith("model."):
            layer_cfg = self.token_clipping_config.get(self.module_name[len("model."):])
        if layer_cfg is None and not self.module_name.startswith("model."):
            layer_cfg = self.token_clipping_config.get("model." + self.module_name)
        if layer_cfg is None:
            return None

        timestep = int(getattr(self, "cur_timestep_id", 0))
        if "lookup" in layer_cfg:
            entry = layer_cfg["lookup"].get(timestep)
            if entry is not None:
                return entry

        if "timesteps" in layer_cfg and "rho_l" in layer_cfg and "rho_u" in layer_cfg:
            try:
                idx = layer_cfg["timesteps"].index(timestep)
            except ValueError:
                return None
            return {"rho_l": float(layer_cfg["rho_l"][idx]), "rho_u": float(layer_cfg["rho_u"][idx])}
        return None

    def apply_tokenwise_clipping(self, input: torch.Tensor):
        if input.ndim != 3:
            return input
        entry = self._resolve_clip_entry()
        if entry is None:
            return input

        if "rho_l_by_token" in entry and "rho_u_by_token" in entry:
            num_tokens = input.shape[1]
            rho_l = torch.ones((1, num_tokens, 1), device=input.device, dtype=input.dtype)
            rho_u = torch.ones((1, num_tokens, 1), device=input.device, dtype=input.dtype)
            limit = min(num_tokens, len(entry["rho_l_by_token"]), len(entry["rho_u_by_token"]))
            if limit > 0:
                rho_l[:, :limit, 0] = torch.as_tensor(entry["rho_l_by_token"][:limit], device=input.device, dtype=input.dtype)
                rho_u[:, :limit, 0] = torch.as_tensor(entry["rho_u_by_token"][:limit], device=input.device, dtype=input.dtype)
        else:
            rho_l = torch.tensor(float(entry["rho_l"]), device=input.device, dtype=input.dtype).view(1, 1, 1)
            rho_u = torch.tensor(float(entry["rho_u"]), device=input.device, dtype=input.dtype).view(1, 1, 1)
        mu = input.mean(dim=-1, keepdim=True)
        x_max = input.max(dim=-1, keepdim=True)[0]
        x_min = input.min(dim=-1, keepdim=True)[0]
        c_u = mu + rho_u * (x_max - mu)
        c_l = mu + rho_l * (x_min - mu)
        return torch.clamp(input, min=c_l, max=c_u)

    def _reshape_for_sq_redit(self, input: torch.Tensor):
        if input.dim() != 3:
            return None, None
        module_name = getattr(getattr(self, "weight_quantizer", None), "module_name", "")
        if "attn_temp" in module_name:
            return input.unsqueeze(2), "temporal"
        n_temporal_token = self.act_quant_params.get("n_temporal_token")
        n_spatial_token = self.act_quant_params.get("n_spatial_token")
        if n_temporal_token is None:
            return None, None
        n_temporal_token = int(n_temporal_token)
        if "cross_attn.q_linear" in module_name and n_spatial_token is not None and input.shape[1] == int(n_temporal_token) * int(n_spatial_token):
            return input.reshape(input.shape[0], int(n_temporal_token), int(n_spatial_token), input.shape[2]), "cross_q"
        if n_temporal_token <= 1 or input.shape[0] % n_temporal_token != 0:
            return None, None
        batch = input.shape[0] // n_temporal_token
        return input.reshape(batch, n_temporal_token, input.shape[1], input.shape[2]), "spatial"

    def _apply_sq_redit_q(self, input: torch.Tensor):
        if not self.sq_redit_q or self.split != 0:
            return None
        if self.sq_redit_key_scale is None or self.sq_redit_res_scale is None:
            return None
        bt_lc, layout = self._reshape_for_sq_redit(input)
        if bt_lc is None:
            return None
        batch, frames, tokens, channels = bt_lc.shape
        if frames < self.sq_redit_k:
            return None

        main_frames = (frames // self.sq_redit_k) * self.sq_redit_k
        if main_frames == 0:
            return None
        head = bt_lc[:, :main_frames, :, :]
        tail = bt_lc[:, main_frames:, :, :] if main_frames < frames else None

        num_groups = main_frames // self.sq_redit_k
        head = head.reshape(batch, num_groups, self.sq_redit_k, tokens, channels)
        key = head[:, :, 0, :, :]
        rest = head[:, :, 1:, :, :]

        key_q = fake_quantize_with_scale(key, self.sq_redit_bits_key, self.sq_redit_key_scale)
        key_aligned = key_q.unsqueeze(2).expand(-1, -1, self.sq_redit_k - 1, -1, -1)
        delta = rest - key_aligned
        delta_q = fake_quantize_with_scale(delta, self.sq_redit_bits_res, self.sq_redit_res_scale)
        rest_q = key_aligned + delta_q

        merged = torch.empty_like(head)
        merged[:, :, 0, :, :] = key_q
        merged[:, :, 1:, :, :] = rest_q
        merged = merged.reshape(batch, main_frames, tokens, channels)
        if tail is not None and tail.numel() > 0:
            tail_q = fake_quantize_with_scale(tail, self.sq_redit_bits_key, self.sq_redit_key_scale)
            merged = torch.cat([merged, tail_q], dim=1)

        if layout == "temporal":
            return merged.squeeze(2)
        if layout == "cross_q":
            return merged.reshape(batch, frames * tokens, channels)
        return merged.reshape(batch * frames, tokens, channels)

    def _get_star_q_module_name(self):
        module_name = getattr(self, "module_name", None)
        if module_name:
            return module_name
        return getattr(getattr(self, "weight_quantizer", None), "module_name", "")

    def _get_star_q_layer_depth(self):
        module_name = self._get_star_q_module_name()
        match = re.search(r"blocks\.(\d+)\.", module_name)
        if match is None:
            return None
        return int(match.group(1)) + 1

    def _estimate_denoise_stage(self):
        cur_timestep = int(getattr(self, "cur_timestep_id", 0))
        total_steps = max(int(getattr(self, "star_q_total_steps", self._estimate_step_idx() + 1)), 1)
        step_idx = int(round((999 - cur_timestep) / max(1000 / total_steps, 1)))
        step_idx = max(0, min(total_steps - 1, step_idx))
        return step_idx + 1

    def _reshape_for_star_q(self, input: torch.Tensor):
        if input is None or input.dim() != 3:
            return None, None
        module_name = self._get_star_q_module_name()
        frames = self.act_quant_params.get("n_temporal_token")
        tokens = self.act_quant_params.get("n_spatial_token")
        if frames is None:
            return None, None
        frames = int(frames)
        tokens = int(tokens) if tokens is not None else None
        if frames <= 1:
            return None, None

        if tokens is not None and input.shape[1] == frames * tokens:
            return input.reshape(input.shape[0], frames, tokens, input.shape[2]), "seq"
        if "attn_temp" in module_name:
            if input.shape[1] != frames:
                return None, None
            return input.unsqueeze(2), "temporal"
        if tokens is not None and input.shape[1] == tokens and input.shape[0] % frames == 0:
            batch = input.shape[0] // frames
            return input.reshape(batch, frames, tokens, input.shape[2]), "spatial"
        return None, None

    def _restore_star_q_layout(self, output: torch.Tensor, layout: str):
        if layout == "seq":
            batch, frames, tokens, channels = output.shape
            return output.reshape(batch, frames * tokens, channels)
        if layout == "temporal":
            return output.squeeze(2)
        if layout == "spatial":
            batch, frames, tokens, channels = output.shape
            return output.reshape(batch * frames, tokens, channels)
        return None

    def _build_star_q_plan(self, input: torch.Tensor):
        if not self.star_q or self.split != 0 or self.disable_act_quant or not self.act_quant:
            return None
        if self.fwd_func is not F.linear:
            return None
        bt_lc, layout = self._reshape_for_star_q(input)
        if bt_lc is None:
            return None

        denoise_stage = self._estimate_denoise_stage()
        layer_depth = self._get_star_q_layer_depth()
        use_fallback = denoise_stage <= self.star_q_step_threshold
        if layer_depth is None:
            use_fallback = True
        elif layer_depth <= self.star_q_layer_threshold:
            use_fallback = True
        return {
            "input": input,
            "bt_lc": bt_lc,
            "layout": layout,
            "use_fallback": bool(use_fallback),
        }

    def _forward_star_q(self, star_q_plan, weight: torch.Tensor, bias: torch.Tensor):
        if star_q_plan is None:
            return None
        if self.star_q_granularity != "per_token":
            raise NotImplementedError(f"STAR-Q currently only supports per_token granularity, got {self.star_q_granularity}")
        bt_lc = star_q_plan["bt_lc"]
        layout = star_q_plan["layout"]
        batch, frames, tokens, channels = bt_lc.shape

        if star_q_plan["use_fallback"] or frames < self.star_q_k_interval or self.star_q_k_interval <= 1:
            x_q = fake_quantize_asymmetric_with_zero_point(bt_lc, self.star_q_bits_base, reduce_dims=-1)
            out = self.fwd_func(x_q, weight, bias, **self.fwd_kwargs)
            return self._restore_star_q_layout(out, layout)

        main_frames = (frames // self.star_q_k_interval) * self.star_q_k_interval
        if main_frames == 0:
            x_q = fake_quantize_asymmetric_with_zero_point(bt_lc, self.star_q_bits_base, reduce_dims=-1)
            out = self.fwd_func(x_q, weight, bias, **self.fwd_kwargs)
            return self._restore_star_q_layout(out, layout)

        head = bt_lc[:, :main_frames, :, :].reshape(batch, main_frames // self.star_q_k_interval, self.star_q_k_interval, tokens, channels)
        tail = bt_lc[:, main_frames:, :, :] if main_frames < frames else None

        key = head[:, :, 0:1, :, :]
        cur = head[:, :, 1:, :, :]

        key_q = fake_quantize_asymmetric_with_zero_point(key, self.star_q_bits_base, reduce_dims=-1)
        y_key = self.fwd_func(key_q, weight, bias, **self.fwd_kwargs)

        delta = cur - key
        delta_q = fake_quantize_asymmetric_with_zero_point(delta, self.star_q_bits_res, reduce_dims=-1)
        delta_y = self.fwd_func(delta_q, weight, None, **self.fwd_kwargs)
        y_cur = y_key.expand(-1, -1, self.star_q_k_interval - 1, -1, -1) + delta_y

        merged = torch.cat([y_key, y_cur], dim=2).reshape(batch, main_frames, tokens, y_key.shape[-1])
        if tail is not None and tail.numel() > 0:
            tail_q = fake_quantize_asymmetric_with_zero_point(tail, self.star_q_bits_base, reduce_dims=-1)
            tail_y = self.fwd_func(tail_q, weight, bias, **self.fwd_kwargs)
            merged = torch.cat([merged, tail_y], dim=1)

        return self._restore_star_q_layout(merged, layout)

    def _apply_fat_guided_rotation(self, x: torch.Tensor):
        if not self.fat_guided or x is None or x.dim() < 2:
            return None
        out_idx = self.fat_guided_outlier_idx
        sponge_idx = self.fat_guided_sponge_idx
        if out_idx is None or sponge_idx is None or out_idx.numel() == 0 or sponge_idx.numel() == 0:
            return None
        if out_idx.numel() != sponge_idx.numel():
            return None
        channels = int(x.shape[-1])
        if out_idx.max().item() >= channels or sponge_idx.max().item() >= channels:
            return None
        theta = float(self.fat_guided_theta)
        x_fp = x.float()
        x_out = x_fp.index_select(dim=-1, index=out_idx.to(x.device))
        x_spg = x_fp.index_select(dim=-1, index=sponge_idx.to(x.device))
        x_rot = x_fp.clone()
        x_rot[..., out_idx] = theta * x_out - theta * x_spg
        x_rot[..., sponge_idx] = theta * x_out + theta * x_spg
        return x_rot.to(dtype=x.dtype)

    def _transform_weight_fat_guided(self, weight: torch.Tensor):
        if not self.fat_guided or weight is None or weight.dim() != 2:
            return weight
        out_idx = self.fat_guided_outlier_idx
        sponge_idx = self.fat_guided_sponge_idx
        if out_idx is None or sponge_idx is None or out_idx.numel() == 0 or sponge_idx.numel() == 0:
            return weight
        if out_idx.numel() != sponge_idx.numel():
            return weight
        channels = int(weight.shape[-1])
        if out_idx.max().item() >= channels or sponge_idx.max().item() >= channels:
            return weight
        theta = float(self.fat_guided_theta)
        w_fp = torch.nan_to_num(weight.float(), nan=0.0, posinf=0.0, neginf=0.0)
        w_out = w_fp.index_select(dim=-1, index=out_idx.to(weight.device))
        w_spg = w_fp.index_select(dim=-1, index=sponge_idx.to(weight.device))
        w_rot = w_fp.clone()
        w_rot[:, out_idx] = theta * w_out - theta * w_spg
        w_rot[:, sponge_idx] = theta * w_out + theta * w_spg
        return w_rot.to(dtype=weight.dtype)

    def _apply_tla_whiprot_rotation(self, x: torch.Tensor):
        if not self.tla_whiprot or x is None or x.dim() < 2:
            return None
        if self.tla_whiprot_apply_after_smooth_quant and not self.smooth_quant:
            return None
        rotation = self.tla_whiprot_rotation
        if rotation is None or rotation.numel() == 0:
            return None
        if rotation.shape[0] != x.shape[-1]:
            return None
        x_fp = x.float()
        rot = rotation.to(device=x.device, dtype=x_fp.dtype)
        x_rot = torch.matmul(x_fp, rot)
        return x_rot.to(dtype=x.dtype)

    def _transform_weight_tla_whiprot(self, weight: torch.Tensor):
        if not self.tla_whiprot or weight is None or weight.dim() != 2:
            return weight
        rotation = self.tla_whiprot_rotation
        if rotation is None or rotation.numel() == 0:
            return weight
        if rotation.shape[0] != weight.shape[-1]:
            return weight
        w_fp = torch.nan_to_num(weight.float(), nan=0.0, posinf=0.0, neginf=0.0)
        rot = rotation.to(device=weight.device, dtype=w_fp.dtype)
        w_rot = torch.matmul(w_fp, rot)
        return w_rot.to(dtype=weight.dtype)

    @staticmethod
    def _weight_scale_1d(channel_wise_scale: torch.Tensor):
        if channel_wise_scale is None:
            return None
        if channel_wise_scale.dim() <= 1:
            return channel_wise_scale
        return channel_wise_scale.reshape(-1)

    def _compute_dynamic_smooth_quant_scale(self, input: torch.Tensor, alpha: float):
        act_stat = input.abs().max(dim=-2)[0].mean(dim=0, keepdim=True)
        act_stat = act_stat.clamp_min(1e-6)
        weight_stat = self.weight.abs().max(dim=0)[0].clamp_min(1e-6)
        return act_stat.pow(alpha) / weight_stat.pow(1 - alpha)

    def _reshape_for_ptar_q(self, input: torch.Tensor):
        if input is None or input.dim() != 3:
            return None, None
        module_name = getattr(getattr(self, "weight_quantizer", None), "module_name", "")
        n_temporal_token = self.act_quant_params.get("n_temporal_token")
        n_spatial_token = self.act_quant_params.get("n_spatial_token")
        if "attn_temp" in module_name:
            return input.unsqueeze(2), "temporal"
        if n_temporal_token is None:
            return None, None
        frames = int(n_temporal_token)
        if frames <= 1:
            return None, None
        if "cross_attn.q_linear" in module_name:
            if n_spatial_token is None:
                return None, None
            tokens = int(n_spatial_token)
            if input.shape[1] != frames * tokens:
                return None, None
            return input.reshape(input.shape[0], frames, tokens, input.shape[2]), "cross_q"
        if self.ptar_q_force_temporal:
            if input.shape[1] % frames != 0:
                return None, None
            tokens = input.shape[1] // frames
            return input.reshape(input.shape[0], frames, tokens, input.shape[2]), "seq_temporal"
        if input.shape[0] % frames != 0:
            return None, None
        batch = input.shape[0] // frames
        return input.reshape(batch, frames, input.shape[1], input.shape[2]), "spatial"

    def _apply_ptar_q(self, input: torch.Tensor):
        if not self.ptar_q or self.split != 0:
            return None
        bt_lc, layout = self._reshape_for_ptar_q(input)
        if bt_lc is None:
            return None
        batch, frames, tokens, channels = bt_lc.shape
        if frames <= 1:
            return None

        x_fp = bt_lc.float()
        anchor = x_fp.mean(dim=1, keepdim=True)
        residual = x_fp - anchor
        eps = 1e-6
        residual_norm = residual.pow(2).mean(dim=(1, 2, 3))
        input_norm = x_fp.pow(2).mean(dim=(1, 2, 3)).clamp_min(eps)
        gate = residual_norm / input_norm

        anchor_q = self.act_quantizer(anchor.reshape(batch, tokens, channels)).reshape(batch, 1, tokens, channels)
        residual_q = self.act_quantizer(residual.reshape(batch * frames, tokens, channels)).reshape(batch, frames, tokens, channels)
        recon = anchor_q + residual_q

        if self.ptar_q_fallback_tau > 0:
            fallback_mask = gate > self.ptar_q_fallback_tau
            if fallback_mask.any():
                x_base_q = self.act_quantizer(x_fp.reshape(batch * frames, tokens, channels)).reshape(batch, frames, tokens, channels)
                recon = torch.where(fallback_mask.view(batch, 1, 1, 1), x_base_q, recon)

        recon = recon.to(dtype=input.dtype)
        if layout == "temporal":
            return recon.squeeze(2)
        if layout == "cross_q":
            return recon.reshape(batch, frames * tokens, channels)
        if layout == "seq_temporal":
            return recon.reshape(batch, frames * tokens, channels)
        return recon.reshape(batch * frames, tokens, channels)

    def _dynamic_token_quant(self, x: torch.Tensor, bits: int):
        if x is None or x.numel() == 0:
            return x
        q_max = max((2 ** (bits - 1)) - 1, 1)
        scale = x.abs().amax(dim=-1, keepdim=True) / q_max
        scale = scale.clamp_min(1e-6)
        q = torch.round(x / scale).clamp(-q_max, q_max)
        return q * scale

    def _estimate_step_idx(self):
        cur_timestep = int(getattr(self, "cur_timestep_id", 0))
        total_steps = int(
            getattr(
                self,
                "st_budget_fat_total_steps",
                self.act_quant_params.get("n_denoise_steps", 20),
            )
        )
        total_steps = max(total_steps, 1)
        approx = int(round((999 - cur_timestep) / max(1000 / total_steps, 1)))
        return max(0, min(total_steps - 1, approx))

    def _apply_sqqua_rotation(self, input: torch.Tensor):
        if not self.sqqua:
            return None
        if self.sqqua_apply_only_after_smooth_quant and not self.smooth_quant:
            return None
        if input is None or input.dim() < 2:
            return None
        channels = int(input.shape[-1])
        block_size = int(self.sqqua_block_size)
        if block_size <= 0:
            return None
        if channels % block_size != 0:
            return None
        if (block_size & (block_size - 1)) != 0:
            return None
        h = get_hadamard_matrix(block_size, device=input.device, dtype=input.dtype)
        x = input.reshape(-1, channels)
        n_block = channels // block_size
        x = x.reshape(-1, n_block, block_size)
        x = torch.matmul(x, h)
        return x.reshape(*input.shape)

    def _rotate_weight_sqqua(self, weight: torch.Tensor):
        if not self.sqqua:
            return weight
        in_features = int(weight.shape[-1])
        block_size = int(self.sqqua_block_size)
        if block_size <= 0 or in_features % block_size != 0:
            return weight
        if (block_size & (block_size - 1)) != 0:
            return weight
        h = get_hadamard_matrix(block_size, device=weight.device, dtype=weight.dtype)
        out_features = weight.shape[0]
        n_block = in_features // block_size
        w = weight.reshape(out_features, n_block, block_size)
        w = torch.matmul(w, h)
        return w.reshape_as(weight)

    def _get_f_sqr_channel_order(self, channels: int, device):
        if self.f_sqr_channel_order is None or self.f_sqr_channel_order.numel() != channels:
            return torch.arange(channels, device=device, dtype=torch.long)
        return self.f_sqr_channel_order.to(device=device, dtype=torch.long)

    def _get_f_sqr_alpha_vec(self, channels: int, device, dtype):
        if self.f_sqr_alpha_vec is None or self.f_sqr_alpha_vec.numel() != channels:
            alpha = torch.full((channels,), float(self.f_sqr_alpha_max), device=device, dtype=dtype)
        else:
            alpha = self.f_sqr_alpha_vec.to(device=device, dtype=dtype)
        return alpha.clamp_(self.f_sqr_alpha_min, self.f_sqr_alpha_max)

    def _f_sqr_rotate_subspace(self, x: torch.Tensor, core_channels: int):
        if x is None or x.dim() < 2:
            return x
        channels = int(x.shape[-1])
        if core_channels >= channels:
            return x
        core = x[..., :core_channels]
        rest = x[..., core_channels:]
        rest_channels = int(rest.shape[-1])
        if rest_channels <= 1:
            return x
        pow2_channels = 1 << (rest_channels - 1).bit_length()
        if pow2_channels != rest_channels:
            rest = F.pad(rest, (0, pow2_channels - rest_channels))
        h = get_hadamard_matrix(pow2_channels, device=rest.device, dtype=rest.dtype)
        rest = torch.matmul(rest.reshape(-1, pow2_channels), h).reshape(*rest.shape)
        rest = rest[..., :rest_channels]
        return torch.cat([core, rest], dim=-1)

    def _apply_f_sqr_transform(self, input: torch.Tensor, cur_timerange_id: int):
        if not self.f_sqr:
            return input, None, None
        if not self.smooth_quant or getattr(self, "smooth_quant_running_stat", False):
            return input, None, None
        channels = int(input.shape[-1])
        channel_order = self._get_f_sqr_channel_order(channels, input.device)
        alpha_vec = self._get_f_sqr_alpha_vec(channels, input.device, input.dtype)
        input_reordered = input.index_select(dim=-1, index=channel_order)
        if self.act_quantizer.act_scale is None:
            return input, None, None
        act_scale = self.act_quantizer.act_scale[cur_timerange_id]
        if act_scale is None:
            return input, None, None
        act_scale = act_scale.reshape(-1).to(device=input.device, dtype=input.dtype)
        if act_scale.numel() != channels:
            return input, None, None
        act_scale = act_scale.index_select(dim=0, index=channel_order).clamp_min(1e-6)
        weight_absmax = self.weight.index_select(dim=-1, index=channel_order).abs().amax(dim=0).to(dtype=input.dtype).clamp_min(1e-6)
        channel_wise_scale = act_scale.pow(alpha_vec) / weight_absmax.pow(1.0 - alpha_vec)
        channel_wise_scale = channel_wise_scale.clamp_min(1e-6)
        input_smoothed = input_reordered / channel_wise_scale.reshape([1] * (input.dim() - 1) + [channels])
        core_channels = max(1, int(round(channels * self.f_sqr_core_ratio)))
        return self._f_sqr_rotate_subspace(input_smoothed, core_channels), channel_wise_scale, channel_order

    def _transform_weight_f_sqr(self, weight: torch.Tensor, channel_wise_scale, channel_order):
        if not self.f_sqr or channel_order is None or channel_wise_scale is None:
            return weight
        weight_transformed = weight.index_select(dim=-1, index=channel_order.to(weight.device))
        weight_transformed = weight_transformed * channel_wise_scale.reshape(1, -1).to(weight.device, dtype=weight.dtype)
        core_channels = max(1, int(round(weight_transformed.shape[-1] * self.f_sqr_core_ratio)))
        return self._f_sqr_rotate_subspace(weight_transformed, core_channels)

    def _apply_f_sqr_quant(self, input: torch.Tensor):
        if not self.f_sqr or self.split != 0:
            return None
        channels = int(input.shape[-1])
        if channels <= 0 or len(self.f_sqr_ratios) != 4:
            return None

        cur_timestep = int(getattr(self, "cur_timestep_id", 0))
        if self.f_sqr_prev_timestep is None or cur_timestep > self.f_sqr_prev_timestep:
            self.f_sqr_prev_fingerprint = None
        self.f_sqr_prev_timestep = cur_timestep

        current_fingerprint = input.detach().float().mean(dim=1)
        if self.f_sqr_prev_fingerprint is None:
            divergence = float("inf")
        else:
            divergence = float(F.mse_loss(current_fingerprint, self.f_sqr_prev_fingerprint).item())
        self.f_sqr_prev_fingerprint = current_fingerprint

        theta_high = float(self.f_sqr_theta_high.item()) if self.f_sqr_theta_high is not None else self.f_sqr_default_theta_high
        theta_low = float(self.f_sqr_theta_low.item()) if self.f_sqr_theta_low is not None else self.f_sqr_default_theta_low
        if divergence > theta_high:
            bits = self.f_sqr_bits_high
        elif divergence >= theta_low:
            bits = self.f_sqr_bits_mid
        else:
            bits = self.f_sqr_bits_low
        if len(bits) != 4:
            return None

        cumulative = np.cumsum([float(r) for r in self.f_sqr_ratios])
        split_points = [
            min(channels, int(channels * cumulative[0])),
            min(channels, int(channels * cumulative[1])),
            min(channels, int(channels * cumulative[2])),
        ]
        slices = [
            input[..., :split_points[0]],
            input[..., split_points[0]:split_points[1]],
            input[..., split_points[1]:split_points[2]],
            input[..., split_points[2]:],
        ]
        quantized = [self._dynamic_token_quant(part.float(), int(bit)) for part, bit in zip(slices, bits)]
        return torch.cat(quantized, dim=-1).to(dtype=input.dtype)

    def _get_fat_dynamic_bit_v3_tensors(self, device, dtype):
        weight_quantizer = getattr(self, "weight_quantizer", None)
        if weight_quantizer is None or not getattr(weight_quantizer, "fat_dynamic_bit_v3_enable", False):
            return None, None, None
        stats = getattr(weight_quantizer, "fat_dynamic_bit_v3_stats", None)
        if stats is None:
            return None, None, None
        smooth_scale = stats["smooth_scale"].to(device=device, dtype=dtype).reshape(-1)
        channel_order = stats["channel_order"].to(device=device, dtype=torch.long).reshape(-1)
        bit_assignment = stats["bit_assignment"].to(device=device, dtype=torch.long).reshape(-1)
        return smooth_scale, channel_order, bit_assignment

    def _apply_fat_dynamic_bit_v3_transform(self, input: torch.Tensor):
        if self.split != 0 or input is None or input.dim() < 2:
            return None, None
        _, channel_order, bit_assignment = self._get_fat_dynamic_bit_v3_tensors(input.device, input.dtype)
        if channel_order is None:
            return None, None
        channels = int(input.shape[-1])
        if channel_order.numel() != channels or bit_assignment.numel() != channels:
            return None, None
        input_fp32 = torch.nan_to_num(input.float(), nan=0.0, posinf=0.0, neginf=0.0)
        input_reordered = input_fp32.index_select(dim=-1, index=channel_order)
        reordered_bits = bit_assignment.index_select(dim=0, index=channel_order)
        return input_reordered.to(dtype=input.dtype), reordered_bits

    def _apply_fat_dynamic_bit_v3_quant(self, input: torch.Tensor, bit_assignment: torch.Tensor):
        if input is None or bit_assignment is None or input.dim() < 2:
            return None
        if bit_assignment.numel() != input.shape[-1]:
            return None
        quantized = torch.zeros_like(input)
        for bit in sorted({int(v) for v in bit_assignment.tolist()}, reverse=True):
            cols = torch.nonzero(bit_assignment == bit, as_tuple=False).reshape(-1)
            if cols.numel() == 0:
                continue
            q_part = pseudo_quantize_tensor_asymmetric(input.index_select(dim=-1, index=cols).float(), int(bit), channel_dim=-1)
            quantized[..., cols] = q_part.to(dtype=input.dtype)
        return quantized

    def _transform_weight_fat_dynamic_bit_v3(self, weight: torch.Tensor):
        _, channel_order, _ = self._get_fat_dynamic_bit_v3_tensors(weight.device, weight.dtype)
        if channel_order is None:
            return weight
        if channel_order.numel() != weight.shape[-1]:
            return weight
        weight_fp32 = torch.nan_to_num(weight.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return weight_fp32.index_select(dim=-1, index=channel_order).to(dtype=weight.dtype)

    def _apply_st_budget_fat(self, input: torch.Tensor):
        if not self.st_budget_fat or self.split != 0:
            return None
        if self.st_budget_fat_channel_order is None:
            return None
        if input.dim() < 2:
            return None

        channel_order = self.st_budget_fat_channel_order.to(device=input.device)
        if channel_order.numel() != input.shape[-1]:
            return None

        ratios = [float(r) for r in self.st_budget_fat_ratios]
        if len(ratios) != 4:
            return None
        cumulative = np.cumsum(ratios)
        total_channels = input.shape[-1]
        split_points = [
            min(total_channels, int(total_channels * cumulative[0])),
            min(total_channels, int(total_channels * cumulative[1])),
            min(total_channels, int(total_channels * cumulative[2])),
        ]

        step_idx = self._estimate_step_idx()
        bits = self.st_budget_fat_early_bits if step_idx < self.st_budget_fat_early_steps else self.st_budget_fat_late_bits
        if len(bits) != 4:
            return None

        x_reordered = input.index_select(dim=-1, index=channel_order.long())
        slices = [
            x_reordered[..., :split_points[0]],
            x_reordered[..., split_points[0]:split_points[1]],
            x_reordered[..., split_points[1]:split_points[2]],
            x_reordered[..., split_points[2]:],
        ]
        quantized = [self._dynamic_token_quant(part, int(bit)) for part, bit in zip(slices, bits)]
        return torch.cat(quantized, dim=-1)

    def _apply_fat_aigq(self, input: torch.Tensor):
        if not self.fat_aigq or self.split != 0:
            return None
        if self.fat_aigq_channel_order is None:
            return None
        if input is None or input.dim() != 3:
            return None
        if len(self.fat_aigq_ratios) != 4:
            return None

        channel_order = self.fat_aigq_channel_order.to(device=input.device)
        if channel_order.numel() != input.shape[-1]:
            return None

        cur_timestep = int(getattr(self, "cur_timestep_id", 0))
        if self.fat_aigq_prev_timestep is None or cur_timestep > self.fat_aigq_prev_timestep:
            self.fat_aigq_prev_fingerprint = None
        self.fat_aigq_prev_timestep = cur_timestep

        x_reordered = input.index_select(dim=-1, index=channel_order.long())
        current_fingerprint = x_reordered.detach().float().mean(dim=1)
        if self.fat_aigq_prev_fingerprint is None:
            divergence = float("inf")
        else:
            divergence = float(F.mse_loss(current_fingerprint, self.fat_aigq_prev_fingerprint).item())
        self.fat_aigq_prev_fingerprint = current_fingerprint

        theta_high = float(self.fat_aigq_theta_high.item()) if self.fat_aigq_theta_high is not None else self.fat_aigq_default_theta_high
        theta_low = float(self.fat_aigq_theta_low.item()) if self.fat_aigq_theta_low is not None else self.fat_aigq_default_theta_low
        if divergence > theta_high:
            bits = self.fat_aigq_bits_high
        elif divergence >= theta_low:
            bits = self.fat_aigq_bits_mid
        else:
            bits = self.fat_aigq_bits_low
        if len(bits) != 4:
            return None

        cumulative = np.cumsum([float(r) for r in self.fat_aigq_ratios])
        total_channels = input.shape[-1]
        split_points = [
            min(total_channels, int(total_channels * cumulative[0])),
            min(total_channels, int(total_channels * cumulative[1])),
            min(total_channels, int(total_channels * cumulative[2])),
        ]
        slices = [
            x_reordered[..., :split_points[0]],
            x_reordered[..., split_points[0]:split_points[1]],
            x_reordered[..., split_points[1]:split_points[2]],
            x_reordered[..., split_points[2]:],
        ]
        quantized = [self._dynamic_token_quant(part.float(), int(bit)) for part, bit in zip(slices, bits)]
        return torch.cat(quantized, dim=-1).to(dtype=input.dtype)

    def _apply_zc_str(self, input: torch.Tensor):
        if not self.zc_str or self.split != 0:
            return None
        if input is None or input.dim() != 3:
            return None
        if len(self.zc_str_ratios) != 2 or len(self.zc_str_bits) != 3:
            return None

        step_idx = self._estimate_step_idx()
        x_fp = input.float()
        x_q_mid = self._dynamic_token_quant(x_fp, int(self.zc_str_bits[1]))
        token_max = x_fp.abs().amax(dim=-1, keepdim=True)

        need_refresh = (
            self.zc_str_cached_masks is None
            or (step_idx - self.zc_str_last_step) >= self.zc_str_update_freq
        )
        if not need_refresh:
            cached = self.zc_str_cached_masks
            need_refresh = (
                cached[0].shape != token_max.shape
                or cached[0].device != input.device
                or cached[0].dtype != x_fp.dtype
            )

        if need_refresh:
            threshold_core = torch.quantile(token_max, 1.0 - float(self.zc_str_ratios[0]), dim=1, keepdim=True)
            threshold_bg = torch.quantile(token_max, 1.0 - float(self.zc_str_ratios[1]), dim=1, keepdim=True)
            mask_core = (token_max >= threshold_core).to(x_fp.dtype)
            mask_bg = (token_max < threshold_bg).to(x_fp.dtype)
            mask_mid = (1.0 - mask_core - mask_bg).clamp_(0, 1)
            self.zc_str_cached_masks = (mask_core, mask_mid, mask_bg)
            self.zc_str_last_step = step_idx
        else:
            mask_core, mask_mid, mask_bg = self.zc_str_cached_masks

        x_q_core = self._dynamic_token_quant(x_fp, int(self.zc_str_bits[0]))
        x_q_bg = self._dynamic_token_quant(x_fp, int(self.zc_str_bits[2]))
        out = (x_q_core * mask_core) + (x_q_mid * mask_mid) + (x_q_bg * mask_bg)
        return out.to(dtype=input.dtype)

    def _reset_meg_bs_state(self):
        if not self.meg_bs:
            return
        self.meg_bs_cumulative_error.zero_()
        self.meg_bs_prev_energy_signature = None
        self.meg_bs_prev_timestep = None
        self.meg_bs_last_bit = None
        self.meg_bs_last_stage = None

    def reset_meg_bs_stats(self):
        if not self.meg_bs:
            return
        self.meg_bs_low_precision_hits = 0
        self.meg_bs_high_precision_hits = 0
        self._reset_meg_bs_state()

    def get_meg_bs_stats(self):
        if not self.meg_bs:
            return None
        low_hits = int(self.meg_bs_low_precision_hits)
        high_hits = int(self.meg_bs_high_precision_hits)
        total_hits = low_hits + high_hits
        avg_bit = 0.0
        if total_hits > 0:
            avg_bit = (
                low_hits * float(self.meg_bs_bits_low)
                + high_hits * float(self.meg_bs_bits_high)
            ) / float(total_hits)
        return {
            "module_name": getattr(self, "module_name", None),
            "low_bit": int(self.meg_bs_bits_low),
            "high_bit": int(self.meg_bs_bits_high),
            "low_hits": low_hits,
            "high_hits": high_hits,
            "total_hits": total_hits,
            "avg_bit": avg_bit,
            "cumulative_error": float(self.meg_bs_cumulative_error.item()),
            "last_bit": None if self.meg_bs_last_bit is None else int(self.meg_bs_last_bit),
            "mode": self.meg_bs_mode,
            "last_stage": None if self.meg_bs_last_stage is None else int(self.meg_bs_last_stage),
        }

    def _get_meg_bs_module_name(self):
        module_name = getattr(self, "module_name", None)
        if module_name:
            return module_name
        return getattr(getattr(self, "weight_quantizer", None), "module_name", "")

    def _is_meg_bs_block_stage_target(self):
        if not self.meg_bs or self.meg_bs_mode != "block_stage":
            return False
        module_name = self._get_meg_bs_module_name()
        if ".blocks." not in module_name:
            return False
        return any(module_name.endswith(suffix) for suffix in self.meg_bs_target_suffixes)

    def _select_meg_bs_block_stage_bits(self):
        if not self._is_meg_bs_block_stage_target():
            return None
        step_idx = self._estimate_step_idx()
        total_steps = int(
            getattr(
                self,
                "st_budget_fat_total_steps",
                self.act_quant_params.get("n_denoise_steps", 20),
            )
        )
        total_steps = max(total_steps, 1)
        stage_idx = min(
            self.meg_bs_num_stages - 1,
            int(step_idx * self.meg_bs_num_stages / total_steps),
        )
        current_bit = int(self.meg_bs_stage_bits[stage_idx])
        self.meg_bs_last_stage = int(stage_idx)
        if current_bit == self.meg_bs_bits_low:
            self.meg_bs_low_precision_hits += 1
        if current_bit == self.meg_bs_bits_high:
            self.meg_bs_high_precision_hits += 1
        self.meg_bs_last_bit = current_bit
        return current_bit

    def _prepare_meg_bs_state(self):
        if not self.meg_bs:
            return
        cur_timestep = getattr(self, "cur_timestep_id", None)
        if cur_timestep is None:
            return
        if (
            self.meg_bs_reset_on_timestep_increase
            and self.meg_bs_prev_timestep is not None
            and int(cur_timestep) > int(self.meg_bs_prev_timestep)
        ):
            self._reset_meg_bs_state()

    def _select_meg_bs_bits(self):
        if not self.meg_bs:
            return None
        if self.meg_bs_mode == "block_stage":
            return self._select_meg_bs_block_stage_bits()
        self._prepare_meg_bs_state()
        current_error = float(self.meg_bs_cumulative_error.item())
        if current_error < self.meg_bs_delta:
            current_bit = self.meg_bs_bits_low
            self.meg_bs_low_precision_hits += 1
        else:
            current_bit = self.meg_bs_bits_high
            self.meg_bs_high_precision_hits += 1
            self.meg_bs_cumulative_error.zero_()
        self.meg_bs_last_bit = current_bit
        return current_bit

    def _quantize_activation_with_bits(self, input: torch.Tensor, bits: int):
        if bits is None:
            return input
        original_bits = int(self.act_quantizer.n_bits)
        original_bit_idx = int(getattr(self.act_quantizer, "bit_idx", 0))
        if original_bits != int(bits):
            self.act_quantizer.bitwidth_refactor(int(bits))
        try:
            return self.act_quantizer(input)
        finally:
            if original_bits != int(bits):
                self.act_quantizer.bitwidth_refactor(original_bits)
                if hasattr(self.act_quantizer, "bit_idx"):
                    self.act_quantizer.bit_idx = original_bit_idx

    def _apply_meg_bs_activation_quant(self, input: torch.Tensor):
        if (
            not self.meg_bs
            or self.split != 0
            or self.disable_act_quant
            or not self.act_quant
        ):
            return None
        input = self.apply_tokenwise_clipping(input)
        current_bit = self._select_meg_bs_bits()
        return self._quantize_activation_with_bits(input, current_bit)

    def _update_meg_bs_state(self, out: torch.Tensor):
        if not self.meg_bs or out is None or out.numel() == 0:
            return
        if self.meg_bs_mode == "block_stage":
            cur_timestep = getattr(self, "cur_timestep_id", None)
            if cur_timestep is not None:
                self.meg_bs_prev_timestep = int(cur_timestep)
            return
        out_fp = torch.nan_to_num(out.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
        reduce_dim = max(out_fp.dim() - 2, 0)
        current_energy = torch.sqrt(
            out_fp.pow(2).sum(dim=reduce_dim, keepdim=True).clamp_min(0.0)
        )
        prev_energy = self.meg_bs_prev_energy_signature
        if prev_energy is not None and prev_energy.shape == current_energy.shape:
            denom = prev_energy.abs().sum().clamp_min(self.meg_bs_eps)
            drift = (current_energy - prev_energy).abs().sum() / denom
            if torch.isfinite(drift):
                self.meg_bs_cumulative_error.add_(drift.to(device=self.meg_bs_cumulative_error.device))
        self.meg_bs_prev_energy_signature = current_energy
        cur_timestep = getattr(self, "cur_timestep_id", None)
        if cur_timestep is not None:
            self.meg_bs_prev_timestep = int(cur_timestep)

    def _apply_hadamard_activation_rotation(self, input: torch.Tensor):
        if self.hadamard_rotation and self.rotator is not None:
            return self.rotator.rotate_activations(input)
        return input

    def _apply_hadamard_weight_rotation(self, weight: torch.Tensor):
        if self.hadamard_rotation and self.rotator is not None:
            return self.rotator.rotate_weights(weight)
        return weight

    def forward(self, input: torch.Tensor, scale: float = 1.0, split: int = 0, smooth_quant_enable: bool = False):
        # DEBUG_ONLY: test the time of init
        if split != 0 and self.split != 0:
            assert(split == self.split)
        elif split != 0:
            logger.info(f"split at {split}!")
            self.split = split
            self.set_split()

        if self.training and not torch.isfinite(input).all():
            if not hasattr(self, "_warned_nonfinite_input_early"):
                module_name = getattr(self, "weight_quantizer", None)
                module_name = getattr(module_name, "module_name", "unknown")
                logger.warning("Non-finite input detected at QuantLayer.forward entrance of %s during training; applying nan_to_num.", module_name)
                self._warned_nonfinite_input_early = True
            input = torch.nan_to_num(input, nan=0.0, posinf=1e4, neginf=-1e4)

        if self.smooth_quant and not self.f_sqr:

            cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if isinstance(self.smooth_quant_alpha, (list, ListConfig)):
                alpha = self.smooth_quant_alpha[cur_timerange_id]
            else:
                alpha = self.smooth_quant_alpha

            if self.channel_wise_scale_type in ("dynamic", "dynamic_act_max"):
                channel_wise_scale = self._compute_dynamic_smooth_quant_scale(input, alpha)
            elif "momentum" in self.channel_wise_scale_type:
                if self.smooth_quant_running_stat:
                    cur_act_scale = input.abs().max(dim=-2)[0].mean(dim=0, keepdim=True)
                    if self.act_quantizer.act_scale is None:
                        self.act_quantizer.act_scale = torch.zeros([self.timerange_num, *cur_act_scale.shape]).to(input)
                    if self.act_quantizer.act_scale[cur_timerange_id].abs().mean()==0:
                        self.act_quantizer.act_scale[cur_timerange_id] = cur_act_scale
                    else:
                        self.act_quantizer.act_scale[cur_timerange_id] = self.act_quantizer.act_scale[cur_timerange_id] * self.smooth_quant_momentum + cur_act_scale * (1 - self.smooth_quant_momentum)
                else:
                    assert self.act_quantizer.act_scale[cur_timerange_id] is not None
                    assert self.act_quantizer.act_scale[cur_timerange_id].mean() != 0
                    if (self.act_quantizer.act_scale[cur_timerange_id] == 0).sum() != 0:
                        zero_mask = self.act_quantizer.act_scale[cur_timerange_id] == 0
                        eps = 1.e-5
                        self.act_quantizer.act_scale[cur_timerange_id][zero_mask] = eps
                        logging.info('act_scale containing zeros, replacing with {}'.format(eps))

                channel_wise_scale = self.act_quantizer.act_scale[cur_timerange_id].pow(alpha) / self.weight.abs().max(dim=0)[0].pow(1 - alpha)
            else:
                raise NotImplementedError

            channel_wise_scale = torch.nan_to_num(channel_wise_scale, nan=1.0, posinf=1e4, neginf=1e-4).clamp_min(1e-5)
            input = input / channel_wise_scale
        else:
            # for timeranges, update the act_scale for each timerange respectively
            if not hasattr(self, 'timerange'):
                cur_timerange_id = 0
            else:
                cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if getattr(self, "smooth_quant_running_stat", False) and hasattr(self, "channel_wise_scale_type") and "momentum" in self.channel_wise_scale_type:
                cur_act_scale = input.abs().max(dim=-2)[0].mean(dim=0, keepdim=True)
                if self.act_quantizer.act_scale is None:
                    self.act_quantizer.act_scale = torch.zeros([self.timerange_num, *cur_act_scale.shape]).to(input)
                if self.act_quantizer.act_scale[cur_timerange_id].abs().mean()==0:
                    self.act_quantizer.act_scale[cur_timerange_id] = cur_act_scale
                else:
                        self.act_quantizer.act_scale[cur_timerange_id] = self.act_quantizer.act_scale[cur_timerange_id] * self.smooth_quant_momentum + cur_act_scale * (1 - self.smooth_quant_momentum)

        input = self._apply_hadamard_activation_rotation(input)

        f_sqr_channel_wise_scale = None
        f_sqr_channel_order = None
        fat_dynamic_bit_v3_bits = None
        if self.f_sqr:
            input, f_sqr_channel_wise_scale, f_sqr_channel_order = self._apply_f_sqr_transform(input, cur_timerange_id)
        else:
            tla_whiprot_input = self._apply_tla_whiprot_rotation(input)
            if tla_whiprot_input is not None:
                input = tla_whiprot_input
            fat_guided_input = self._apply_fat_guided_rotation(input)
            if fat_guided_input is not None:
                input = fat_guided_input
            sqqua_input = self._apply_sqqua_rotation(input)
            if sqqua_input is not None:
                input = sqqua_input
            fat_dynamic_bit_v3_input, fat_dynamic_bit_v3_bits = self._apply_fat_dynamic_bit_v3_transform(input)
            if fat_dynamic_bit_v3_input is not None:
                input = fat_dynamic_bit_v3_input
        star_q_plan = None if self.meg_bs else self._build_star_q_plan(input)
        tec_q_mu_err = None
        tec_q_should_compensate = (
            self.tec_q
            and self.fwd_func is F.linear
            and (not self.disable_act_quant)
            and self.act_quant
            and star_q_plan is None
            and self.split == 0
        )
        tec_q_input_fp = input.float() if tec_q_should_compensate else None
        self._record_pre_quant_input(input)
        
        # print(cur_timerange_id) # debug only
        
        if not self.disable_act_quant and self.act_quant and star_q_plan is None:
            input = self.apply_tokenwise_clipping(input)
            if tec_q_should_compensate:
                tec_q_input_fp = input.float()
            meg_bs_input = None
            fat_dynamic_bit_v3_input = None
            fat_aigq_input = None
            st_budget_fat_input = None
            zc_str_input = None
            sq_redit_input = None
            ptar_q_input = None
            if self.split != 0:
                if self.act_quant_mode == 'qdiff':
                    input_0 = self.act_quantizer(input[:, :self.split, :, :])
                    input_1 = self.act_quantizer_0(input[:, self.split:, :, :])
                input = torch.cat([input_0, input_1], dim=1)
                self._record_post_quant_input(input)
            else:
                if self.act_quant_mode == 'qdiff':
                    if self.f_sqr:
                        f_sqr_input = self._apply_f_sqr_quant(input)
                        if f_sqr_input is not None:
                            input = f_sqr_input
                        else:
                            input = self.act_quantizer(input)
                    else:
                        meg_bs_input = self._apply_meg_bs_activation_quant(input)
                        if meg_bs_input is not None:
                            input = meg_bs_input
                        else:
                            fat_dynamic_bit_v3_input = self._apply_fat_dynamic_bit_v3_quant(input, fat_dynamic_bit_v3_bits)
                            if fat_dynamic_bit_v3_input is not None:
                                input = fat_dynamic_bit_v3_input
                            else:
                                fat_aigq_input = self._apply_fat_aigq(input)
                                if fat_aigq_input is not None:
                                    input = fat_aigq_input
                                else:
                                    st_budget_fat_input = self._apply_st_budget_fat(input)
                                    if st_budget_fat_input is not None:
                                        input = st_budget_fat_input
                                    else:
                                        zc_str_input = self._apply_zc_str(input)
                                        if zc_str_input is not None:
                                            input = zc_str_input
                                        else:
                                            sq_redit_input = self._apply_sq_redit_q(input)
                                            if sq_redit_input is not None:
                                                input = sq_redit_input
                                            else:
                                                ptar_q_input = self._apply_ptar_q(input)
                                            if ptar_q_input is not None:
                                                input = ptar_q_input
                                            else:
                                                input = self.act_quantizer(input)
                                                self._record_post_quant_input(input)
                    if tec_q_should_compensate:
                        used_base_quantizer = (
                            (not self.f_sqr)
                            and meg_bs_input is None
                            and fat_dynamic_bit_v3_input is None
                            and fat_aigq_input is None
                            and st_budget_fat_input is None
                            and zc_str_input is None
                            and sq_redit_input is None
                            and ptar_q_input is None
                        )
                        if used_base_quantizer or self.tec_q_support_special_quant:
                            tec_q_mu_err = (tec_q_input_fp - input.float()).mean(dim=-1, keepdim=True)

        if self.weight_quant:
            if self.split != 0:
                weight_0 = self.weight_quantizer(self._apply_hadamard_weight_rotation(self.weight)[:, :self.split, ...])
                weight_1 = self.weight_quantizer_0(self._apply_hadamard_weight_rotation(self.weight)[:, self.split:, ...])
                weight = torch.cat([weight_0, weight_1], dim=1)
            else:
                weight_scale = self._weight_scale_1d(channel_wise_scale) if self.smooth_quant and not self.f_sqr else None
                if self.f_sqr:
                    weight = self.weight_quantizer(self._transform_weight_f_sqr(self._apply_hadamard_weight_rotation(self.weight), f_sqr_channel_wise_scale, f_sqr_channel_order))
                elif getattr(self.weight_quantizer, "fat_dynamic_bit_v3_enable", False):
                    if self.smooth_quant:
                        weight = self.weight_quantizer(self._transform_weight_fat_dynamic_bit_v3(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.weight * weight_scale))))))
                    else:
                        weight = self.weight_quantizer(self._transform_weight_fat_dynamic_bit_v3(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.weight))))))
                elif self.smooth_quant and not self.f_sqr:
                    need_rebuild = (
                        self.weight_quantizer.delta_list is None
                        or self.weight_quantizer.zero_point_list is None
                        or self.weight_quantizer.n_timestep != len(self.timerange)
                    )
                    if (
                        self.weight_quantizer.timestep_wise is None
                        or self.weight_quantizer.n_timestep != len(self.timerange)
                    ):
                        self.weight_quantizer.timestep_wise = True
                        self.weight_quantizer.n_timestep = len(self.timerange)
                        self.weight_quantizer.timerange = self.timerange
                        self.weight_quantizer.timestep_to_buffer_id = {
                            int(interval[0]): idx for idx, interval in enumerate(self.timerange)
                        }
                    if need_rebuild:
                        self.weight_quantizer.delta_list = None  # reset for timerange-wise buffer rebuild
                        self.weight_quantizer.zero_point_list = None
                        self.weight_quantizer.delta = None
                        self.weight_quantizer.zero_point = None
                    self.weight_quantizer.cur_timestep_id = cur_timerange_id
                    weight = self.weight_quantizer(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.weight * weight_scale)))))
                else:
                    weight = self.weight_quantizer(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.weight)))))
            bias = self.bias
        else:
            weight_scale = self._weight_scale_1d(channel_wise_scale) if self.smooth_quant and not self.f_sqr else None
            if self.f_sqr:
                weight = self._transform_weight_f_sqr(self._apply_hadamard_weight_rotation(self.org_weight), f_sqr_channel_wise_scale, f_sqr_channel_order)
            elif getattr(self.weight_quantizer, "fat_dynamic_bit_v3_enable", False):
                if self.smooth_quant:
                    weight = self._transform_weight_fat_dynamic_bit_v3(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.org_weight * weight_scale)))))
                else:
                    weight = self._transform_weight_fat_dynamic_bit_v3(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.org_weight)))))
            elif self.smooth_quant and not self.f_sqr:
                weight = self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.org_weight * weight_scale))))
            else:
                weight = self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.org_weight))))
            bias = self.org_bias

        # if self.smooth_quant:
        #     import ipdb; ipdb.set_trace()
        # t_quantizer_init_done = time.time()
        # logging.info('quantizer init elapsed time:{}'.format(t_quantizer_init_done - t_start))

        # if(type(self.fwd_func)==F.linear):
        #     print(input.shape, weight.shape)

        if weight.dtype == torch.float32 and input.dtype == torch.float16:
            weight = weight.to(torch.float16)

        if star_q_plan is not None:
            out = self._forward_star_q(star_q_plan, weight, bias)
            if out is not None:
                out = self.activation_function(out)
                if torch.isnan(out).any():
                    module_name = getattr(self, "weight_quantizer", None)
                    module_name = getattr(module_name, "module_name", "unknown")
                    raise RuntimeError(f"NaN detected in activation of {module_name}")
                return out

        recon_safe_mode = bool(getattr(self, "_ptq_recon_safe_mode", False))
        inference_safe_mode = bool(getattr(self, "_ptq_inference_safe_mode", False))
        if not torch.isfinite(input).all():
            module_name = getattr(self, "weight_quantizer", None)
            module_name = getattr(module_name, "module_name", "unknown")
            if self.training or recon_safe_mode or inference_safe_mode:
                if not hasattr(self, "_warned_nonfinite_input"):
                    if self.training:
                        phase = "training"
                    elif recon_safe_mode:
                        phase = "reconstruction-eval"
                    else:
                        phase = "inference-eval"
                    logger.warning(
                        "Non-finite input detected before linear of %s during %s; applying nan_to_num.",
                        module_name,
                        phase,
                    )
                    self._warned_nonfinite_input = True
                input = torch.nan_to_num(input, nan=0.0, posinf=1e4, neginf=-1e4)
            else:
                raise RuntimeError(f"Non-finite input detected before linear of {module_name}")
        if not torch.isfinite(weight).all():
            module_name = getattr(self, "weight_quantizer", None)
            module_name = getattr(module_name, "module_name", "unknown")
            if self.training or recon_safe_mode or inference_safe_mode:
                if not hasattr(self, "_warned_nonfinite_weight"):
                    if self.training:
                        phase = "training"
                    elif recon_safe_mode:
                        phase = "reconstruction-eval"
                    else:
                        phase = "inference-eval"
                    logger.warning(
                        "Non-finite weight detected before linear of %s during %s; applying nan_to_num.",
                        module_name,
                        phase,
                    )
                    self._warned_nonfinite_weight = True
                weight = torch.nan_to_num(weight, nan=0.0, posinf=1e4, neginf=-1e4)
            else:
                raise RuntimeError(f"Non-finite weight detected before linear of {module_name}")

        # DEBUG_ONLY: print the dtype
        # if bias == None:
            # print(input.dtype, weight.dtype)
        # else:
            # print(input.dtype, weight.dtype, bias.dtype)

        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)  # 在输出的channel上进行channel_wise的量化
        if tec_q_mu_err is not None:
            tec_q_weight_row_sum = self._get_tec_q_weight_row_sum(weight)
            if tec_q_weight_row_sum is not None:
                out = out + tec_q_mu_err.to(dtype=out.dtype) * tec_q_weight_row_sum.to(device=out.device, dtype=out.dtype).view(*([1] * (out.dim() - 1)), -1)
        out = self.activation_function(out)
        self._update_meg_bs_state(out)

        if torch.isnan(out).any():
            module_name = getattr(self, "weight_quantizer", None)
            module_name = getattr(module_name, "module_name", "unknown")
            if inference_safe_mode:
                if not hasattr(self, "_warned_nonfinite_output"):
                    logger.warning(
                        "NaN detected in activation of %s during inference-eval; applying nan_to_num.",
                        module_name,
                    )
                    self._warned_nonfinite_output = True
                out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
            else:
                raise RuntimeError(f"NaN detected in activation of {module_name}")

        # DEBUG_ONLY
        # if self.smooth_quant:
            # out_golden = self.fwd_func(input*channel_wise_scale, weight/channel_wise_scale, bias, **self.fwd_kwargs)
            # print('{}, error w.o, smooth quant'.format(self.act_quantizer.module_name), (out - out_golden).abs().mean())

        # torch.cuda.empty_cache()  # DEBUG: memory accumulate

        return out

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):  # 判断是否设置为量化模式！！！
        self.weight_quant = weight_quant
        self.act_quant = act_quant

    def get_quant_state(self):
        return self.weight_quant, self.act_quant

    def set_split(self):
        self.weight_quantizer_0 = WeightQuantizer(self.weight_quant_params)
        if self.act_quant_mode == 'qdiff':
            self.act_quantizer_0 = ActQuantizer(self.act_quant_params)

    # def set_running_stat(self, running_stat: bool):
        # if self.act_quant_mode == 'qdiff':
            # self.act_quantizer.running_stat = running_stat
            # if self.split != 0:
                # self.act_quantizer_0.running_stat = running_stat

    # def __getattr__(self, name):
    #     try:
    #         return super().__getattr__(name)
    #     except AttributeError:
    #         return getattr(self._orginal_module, name) 

    # def __getattr__(self, name: str) -> Union[torch.Tensor, 'Module']:
    #     return self._orginal_module.__getattr__(name)
