import logging
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union
import time # DEBUG_ONLY
from omegaconf import ListConfig

from qdiff.quantizer.base_quantizer import WeightQuantizer, ActQuantizer, StraightThrough
from qdiff.quantizer.dynamic_quantizer import DynamicActQuantizer
# import diffusers
import math
logger = logging.getLogger(__name__)

_FP16_FALLBACK_WARNED_MODULES = set()


def fp16_safe_forward(fwd_func, input, weight, bias=None, fwd_kwargs=None, module_name="unknown"):
    """Run a fake-quantized operator safely while keeping FP16 activations.

    Fake quantization produces floating-point weights.  The old inference path
    forced those weights to FP16 and let a non-finite GEMM result propagate.
    Keep the fast FP16 path, but recompute a failed operator in FP32 and clamp
    the result to the representable FP16 range before casting it back.
    """
    if fwd_kwargs is None:
        fwd_kwargs = {}

    compute_weight = weight
    compute_bias = bias
    if input.is_floating_point():
        if compute_weight.dtype != input.dtype:
            compute_weight = compute_weight.to(input.dtype)
        if compute_bias is not None and compute_bias.dtype != input.dtype:
            compute_bias = compute_bias.to(input.dtype)

    out = fwd_func(input, compute_weight, compute_bias, **fwd_kwargs)
    if input.dtype != torch.float16 or torch.isfinite(out).all():
        return out

    if not torch.isfinite(input).all() or not torch.isfinite(weight).all():
        raise FloatingPointError(
            f"Non-finite input or weight reached quantized layer {module_name}"
        )

    out_fp32 = fwd_func(
        input.float(),
        weight.float(),
        bias.float() if bias is not None else None,
        **fwd_kwargs,
    )
    if not torch.isfinite(out_fp32).all():
        raise FloatingPointError(
            f"FP32 recomputation is non-finite in quantized layer {module_name}"
        )

    fp16_limit = torch.finfo(torch.float16).max
    output_absmax = out_fp32.abs().max().item()
    if module_name not in _FP16_FALLBACK_WARNED_MODULES:
        logger.warning(
            "FP16 quantized operator produced non-finite values in %s; "
            "recomputed in FP32 (absmax=%.6g) and converted back to FP16",
            module_name,
            output_absmax,
        )
        _FP16_FALLBACK_WARNED_MODULES.add(module_name)

    # A finite FP32 result can still exceed FP16's representable range.  Use
    # finite saturation instead of converting it to +/-Inf and poisoning all
    # following diffusion steps.
    return out_fp32.clamp(min=-fp16_limit, max=fp16_limit).to(torch.float16)

def find_interval(timerange, timestep_id):
    for index, interval in enumerate(timerange):
        if interval[0] <= timestep_id <= interval[1]:
            return index
    return None  # If timestep_id is not within any interval

linear_dtype = torch.float32


def _fast_hadamard_transform_no_cat(x, normalize=True):
    d = x.shape[-1]
    n = int(math.log2(d))
    assert d == 2 ** n, "Dimension must be a power of 2 for FWHT"

    original_shape = x.shape
    x = x.reshape(-1, d).clone()
    for i in range(n):
        half_d = 1 << i
        x = x.reshape(-1, d // (2 * half_d), 2, half_d)
        a = x[..., 0, :]
        b = x[..., 1, :]
        a_old = a.clone()
        b_old = b.clone()
        x[..., 0, :].copy_(a_old + b_old)
        x[..., 1, :].copy_(a_old - b_old)
        x = x.reshape(-1, d)
    if normalize:
        x.div_(math.sqrt(d))
    return x.reshape(original_shape)


class _FastHadamardTransformFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, normalize=True):
        ctx.normalize = normalize
        return _fast_hadamard_transform_no_cat(x, normalize=normalize)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = _fast_hadamard_transform_no_cat(grad_output, normalize=ctx.normalize)
        return grad_input, None


def fast_hadamard_transform(x, normalize=True):
    return _FastHadamardTransformFn.apply(x, normalize)


class BlockHadamardRotator:
    def __init__(self, dim, block_size=128, device="cpu", seed=42):
        self.dim = int(dim)
        self.block_size = int(block_size)
        self.seed = int(seed)
        if self.dim % self.block_size != 0:
            raise ValueError(f"Dimension {dim} must be divisible by block_size {block_size} for BlockHadamardRotator.")
        self.num_blocks = self.dim // self.block_size
        generator = torch.Generator(device=device)
        generator.manual_seed(self.seed)
        self.random_sign = torch.randint(0, 2, (self.dim,), device=device, generator=generator).float() * 2 - 1

    def rotate_activations(self, x):
        x = x * self.random_sign.to(x.device, dtype=x.dtype)
        original_shape = x.shape
        x = x.reshape(*original_shape[:-1], self.num_blocks, self.block_size)
        x = fast_hadamard_transform(x)
        return x.reshape(original_shape)

    def rotate_weights(self, w):
        original_shape = w.shape
        w = w * self.random_sign.to(w.device, dtype=w.dtype)
        w = w.reshape(w.shape[0], self.num_blocks, self.block_size)
        w = fast_hadamard_transform(w)
        return w.reshape(original_shape)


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
        if org_module.bias is not None:
            self.bias = org_module.bias
        else:
            self.bias = None
        self.org_module = org_module

        self.hadamard_rotation = False
        self.rotator = None
        hadamard_cfg = act_quant_params.get("hadamard_rotation", {}) if act_quant_params is not None else {}
        if isinstance(hadamard_cfg, bool):
            hadamard_enable = hadamard_cfg
            hadamard_block_size = 128
            hadamard_seed = 42
        else:
            hadamard_enable = hadamard_cfg.get("enable", False)
            hadamard_block_size = int(hadamard_cfg.get("block_size", 128))
            hadamard_seed = int(hadamard_cfg.get("seed", 42))
        if hadamard_enable and isinstance(org_module, nn.Linear):
            self.hadamard_rotation = True
            self.rotator = BlockHadamardRotator(
                self.in_features,
                block_size=hadamard_block_size,
                device=self.weight.device,
                seed=hadamard_seed,
            )

        self.use_lora = weight_quant_params.get("use_lora", True) if weight_quant_params is not None else True
        self.r = 32
        self.loraA = nn.Linear(org_module.in_features, self.r, bias=False, dtype=linear_dtype)
        self.loraB = nn.Linear(self.r, org_module.out_features, bias=False, dtype=linear_dtype)
        self.r_out = 1
        self.loraA_out = nn.Linear(org_module.in_features, self.r_out, bias=False, dtype=linear_dtype)
        self.loraB_out = nn.Linear(self.r_out, org_module.out_features, bias=False, dtype=linear_dtype)
        nn.init.kaiming_uniform_(self.loraA.weight, a=math.sqrt(5))
        nn.init.zeros_(self.loraB.weight)
        nn.init.kaiming_uniform_(self.loraA_out.weight, a=math.sqrt(5))
        nn.init.zeros_(self.loraB_out.weight)

        # set use_quant as False, use set_quant_state to set
        self.weight_quant = False
        self.act_quant = False
        self.act_quant_mode = act_quant_mode
        self.disable_act_quant = disable_act_quant

        # initialize quantizer
        if self.weight_quant_params is not None:
            self.weight_quantizer = WeightQuantizer(self.weight_quant_params)
        if self.act_quant_params is not None:
            if self.act_quant_params.get('dynamic',False):
                self.act_quantizer = DynamicActQuantizer(self.act_quant_params)
            else:
                self.act_quantizer = ActQuantizer(self.act_quant_params)
        self.split = 0

        self.activation_function = StraightThrough()
        self.ignore_reconstruction = False

        self.extra_repr = org_module.extra_repr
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

    def forward(self, input: torch.Tensor, scale: float = 1.0, split: int = 0, smooth_quant_enable: bool = False):
        # DEBUG_ONLY: test the time of init
        if split != 0 and self.split != 0:
            assert(split == self.split)
        elif split != 0:
            logger.info(f"split at {split}!")
            self.split = split
            self.set_split()

        if self.smooth_quant:

            cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if isinstance(self.smooth_quant_alpha, (list, ListConfig)):
                alpha = self.smooth_quant_alpha[cur_timerange_id]
            else:
                alpha = self.smooth_quant_alpha

            if self.channel_wise_scale_type == "dynamic":
                channel_wise_scale = input.abs().max(dim=-2)[0].pow(alpha).mean(dim=0, keepdim=True) / self.weight.abs().max(dim=0)[0].pow(1 - alpha)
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

            input = input / channel_wise_scale
        else:
            # for timeranges, update the act_scale for each timerange respectively
            if not hasattr(self, 'timerange'):
                cur_timerange_id = 0
            else:
                cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if getattr(self, "smooth_quant_running_stat", False) and "momentum" in self.channel_wise_scale_type:
                cur_act_scale = input.abs().max(dim=-2)[0].mean(dim=0, keepdim=True)
                if self.act_quantizer.act_scale is None:
                    self.act_quantizer.act_scale = torch.zeros([self.timerange_num, *cur_act_scale.shape]).to(input)
                if self.act_quantizer.act_scale[cur_timerange_id].abs().mean()==0:
                    self.act_quantizer.act_scale[cur_timerange_id] = cur_act_scale
                else:
                    self.act_quantizer.act_scale[cur_timerange_id] = self.act_quantizer.act_scale[cur_timerange_id] * self.smooth_quant_momentum + cur_act_scale * (1 - self.smooth_quant_momentum)
        
        # print(cur_timerange_id) # debug only
        input = self._apply_hadamard_activation_rotation(input)
        
        if not self.disable_act_quant and self.act_quant:
            if self.split != 0:
                if self.act_quant_mode == 'qdiff':
                    input_0 = self.act_quantizer(input[:, :self.split, :, :])
                    input_1 = self.act_quantizer_0(input[:, self.split:, :, :])
                input = torch.cat([input_0, input_1], dim=1)
            else:
                if self.act_quant_mode == 'qdiff':
                    input = self.act_quantizer(input)

        if self.weight_quant:
            if self.split != 0:
                base_weight = self.weight * channel_wise_scale if self.smooth_quant else self.weight
                base_weight = self._apply_hadamard_weight_rotation(base_weight)
                weight_0 = self.weight_quantizer(base_weight[:, :self.split, ...])
                weight_1 = self.weight_quantizer_0(base_weight[:, self.split:, ...])
                weight = torch.cat([weight_0, weight_1], dim=1)
            else:
                base_weight = self.weight * channel_wise_scale if self.smooth_quant else self.weight
                if self.use_lora:
                    base_weight = base_weight + self._get_lora_weight()
                if self.smooth_quant:
                    # during the weight init stage
                    if self.weight_quantizer.timestep_wise is None: # reinit the weight_quantizer
                        self.weight_quantizer.timestep_wise = True
                        self.weight_quantizer.n_timestep = len(self.timerange)
                    self.weight_quantizer.cur_timestep_id = cur_timerange_id
                    weight = self.weight_quantizer(self._apply_hadamard_weight_rotation(base_weight))
                else:
                    weight = self.weight_quantizer(self._apply_hadamard_weight_rotation(base_weight))
                if self.use_lora:
                    weight = weight + self._apply_hadamard_weight_rotation(self._get_lora_out_weight())
            bias = self.bias
        else:
            if self.smooth_quant:
                weight = self._apply_hadamard_weight_rotation(self.weight * channel_wise_scale)
            else:
                weight = self._apply_hadamard_weight_rotation(self.weight)
            bias = self.bias


        out = fp16_safe_forward(
            self.fwd_func,
            input,
            weight,
            bias,
            self.fwd_kwargs,
            getattr(self, "module_name", self.__class__.__name__),
        )  # 在输出的channel上进行channel_wise的量化
        out = self.activation_function(out)

        if not torch.isfinite(out).all():
            raise FloatingPointError(
                f"Non-finite activation in {getattr(self, 'module_name', self.__class__.__name__)}"
            )


        return out

    def _get_lora_weight(self):
        return self.loraB.weight @ self.loraA.weight

    def _get_lora_out_weight(self):
        return self.loraB_out.weight @ self.loraA_out.weight

    def _apply_hadamard_activation_rotation(self, input: torch.Tensor):
        if getattr(self, "smooth_quant_running_stat", False):
            return input
        if self.hadamard_rotation and self.rotator is not None:
            return self.rotator.rotate_activations(input)
        return input

    def _apply_hadamard_weight_rotation(self, weight: torch.Tensor):
        if getattr(self, "smooth_quant_running_stat", False):
            return weight
        if self.hadamard_rotation and self.rotator is not None:
            return self.rotator.rotate_weights(weight)
        return weight

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):  # 判断是否设置为量化模式！！！
        self.weight_quant = weight_quant
        self.act_quant = act_quant

    def get_quant_state(self):
        return self.weight_quant, self.act_quant

    def set_split(self):
        self.weight_quantizer_0 = WeightQuantizer(self.weight_quant_params)
        if self.act_quant_mode == 'qdiff':
            self.act_quantizer_0 = ActQuantizer(self.act_quant_params)
