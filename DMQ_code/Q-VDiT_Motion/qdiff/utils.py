import logging
import os
import csv
import gc
from typing import Union
import numpy as np
from tqdm import trange

import torch
import torch.nn as nn
import torch.nn.functional as F

from qdiff.models.quant_layer import QuantLayer
from qdiff.models.quant_block import BaseQuantBlock
from qdiff.models.quant_model import QuantModel
from qdiff.quantizer.base_quantizer import BaseQuantizer, lp_loss

logger = logging.getLogger(__name__)


def _detach_to_cpu_for_save(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return type(obj)((key, _detach_to_cpu_for_save(value)) for key, value in obj.items())
    if isinstance(obj, list):
        return [_detach_to_cpu_for_save(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_detach_to_cpu_for_save(value) for value in obj)
    return obj


def get_cpu_quant_params_dict(model):
    return _detach_to_cpu_for_save(model.get_quant_params_dict())


def save_quant_checkpoint(model, ckpt_path, iteration=None, logger_=None):
    if not ckpt_path:
        return
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    os.makedirs(ckpt_dir, exist_ok=True)
    tmp_path = f"{ckpt_path}.tmp"
    state_dict = get_cpu_quant_params_dict(model)
    torch.save(state_dict, tmp_path)
    os.replace(tmp_path, ckpt_path)
    del state_dict
    if hasattr(model, "quant_params_dict"):
        delattr(model, "quant_params_dict")
    gc.collect()
    torch.cuda.empty_cache()
    log = logger_ if logger_ is not None else logger
    if iteration is None:
        log.info("Saved quant checkpoint to %s", ckpt_path)
    else:
        log.info("Saved periodic quant checkpoint at iter=%s to %s", iteration, ckpt_path)


def get_quant_calib_data(config, sample_data, custom_steps=None, model_type='opensora', repeat_interleave=False):
    num_samples, num_st = config.calib_data.n_samples, custom_steps
    nsteps = len(sample_data["ts"])
    assert(nsteps >= custom_steps)  # custom_steps subsample the calib data
    if len(sample_data["ts"][0].shape) == 0:  # expand_dim for 0-dim tensor
        for i in range(nsteps):
            sample_data["ts"][i] = sample_data["ts"][i][None]

    # INFO: preprocess the batch-dim for CFG
    # sample_data has [2(cond & uncond), bs] layout
    # however, the ptq and quant_infer, we use batch size to index them
    # we need to permute it back into [bs,2] for batch choice (for QNN infer in PTQ)

    # for key in sample_data:
        # # shift back the dimension
        # shape_ = list(sample_data[key].shape)
        # sample_data[key] = sample_data[key].reshape([shape_[0]]+[2,shape_[1]//2]+shape_[2:])
        # sample_data[key] = sample_data[key].permute([0,2,1,*range(3,len(shape_)+1)])
        # sample_data[key] = sample_data[key].reshape(shape_)

    if not repeat_interleave:
        timesteps = list(range(0, nsteps, nsteps//num_st))
        logger.info(f'Selected {len(timesteps)} steps from {nsteps} sampling steps')

        xs_lst = [sample_data["xs"][i][:num_samples*2] for i in timesteps]
        ts_lst = [sample_data["ts"][i][:num_samples*2] for i in timesteps]
        cond_emb_lst = [sample_data["cond_emb"][i][:num_samples*2] for i in timesteps]
        mask_lst = [sample_data["mask"][i][:num_samples*2] for i in timesteps]
    else:
        ts_downsample_rate = nsteps // num_steps_chosen
        logger.info(f'Selected {len(timesteps)} steps from {nsteps} sampling steps')

        # INFO: classifier free guidance, have 2x for each sample
        xs_lst = [sample_data["xs"][i][:num_samples*2] for i in range(nsteps)]
        ts_lst = [sample_data["ts"][i][:num_samples*2] for i in timesteps]
        cond_emb_lst = [sample_data["cond_emb"][i][:num_samples*2] for i in range(nsteps)]
        mask_lst = [sample_data["mask"][i][:num_samples*2] for i in range(nsteps)]

    xs = torch.cat(xs_lst, dim=0)
    ts = torch.cat(ts_lst, dim=0)
    cond_embs = torch.cat(cond_emb_lst, dim=0)
    masks = torch.cat(mask_lst, dim=0)

    if model_type == 'opensora' or model_type == 'pixart':
        return xs, ts, cond_embs, masks
    else:
        raise NotImplementedError
    
@torch.no_grad()
def load_quant_params(qnn, ckpt_path, dtype=torch.float32):
    print("Loading quantized model checkpoint")
    ckpt = torch.load(ckpt_path, map_location='cpu')
    qnn.set_module_name_for_quantizer(module=qnn.model)
    qnn.set_quant_params_dict(ckpt, dtype=dtype)

class DataSaverHook:
    """
    Forward hook that stores the input and output of a block
    """
    def __init__(self, store_input=False, store_output=False, stop_forward=False):
        self.store_input = store_input
        self.store_output = store_output
        self.stop_forward = stop_forward

        self.input_store = None
        self.output_store = None

    def __call__(self, module, input_batch, output_batch):
        if self.store_input:
            self.input_store = input_batch 
        if self.store_output:
            self.output_store = output_batch 
        if self.stop_forward:
            import ipdb; ipdb.set_trace()
            raise StopForwardException

def pair_wise_sim_map_speed(feat):
    fea_0 = feat
    fea_1 = feat.transpose(1, 2)
    
    sim_map = torch.bmm(fea_0, fea_1)
    return sim_map.reshape(-1, sim_map.shape[-1])


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} should be a float, got {value}") from exc


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} should be an int, got {value}") from exc


def _video_frame_vectors(feat):
    if feat.ndim == 5:
        b, c, t, h, w = feat.shape
        return feat.permute(0, 2, 1, 3, 4).reshape(b, t, -1)
    if feat.ndim == 4:
        b, t = feat.shape[:2]
        return feat.reshape(b, t, -1)
    raise ValueError(f"Temporal relation loss expects a 4D/5D video tensor, got shape {tuple(feat.shape)}")


def get_time_relation_loss(pred, tgt):
    # import ipdb; ipdb.set_trace()
    '''batch, b, n_frame, h, w = pred.shape
    pred = pred.reshape(batch*b, n_frame, -1)
    tgt = tgt.reshape(batch*b, n_frame, -1)
    s_sim_map = pair_wise_sim_map_speed(pred)
    t_sim_map = pair_wise_sim_map_speed(tgt)
    p_s = F.log_softmax(s_sim_map / 1.0, dim=1)
    p_t = F.softmax(t_sim_map / 1.0, dim=1)

    sim_dis = F.kl_div(p_s, p_t, reduction='mean')
    return sim_dis'''
    if pred.ndim == 5:
        b, _, t, _, _ = pred.shape
        pred = pred.reshape(b, t, -1)
        tgt = tgt.reshape(b, t, -1)
    elif pred.ndim == 4:
        b, t = pred.shape[:2]
        pred = pred.reshape(b, t, -1)
        tgt = tgt.reshape(b, t, -1)
    else:
        raise ValueError(f"Temporal relation loss expects a 4D/5D video tensor, got shape {tuple(pred.shape)}")
    pred = torch.nn.functional.normalize(pred, p=2, dim=2)
    tgt = torch.nn.functional.normalize(tgt, p=2, dim=2)
    s_sim_map = pair_wise_sim_map_speed(pred)
    t_sim_map = pair_wise_sim_map_speed(tgt)
    p_s = F.log_softmax(s_sim_map / 1.0, dim=1)
    p_t = F.softmax(t_sim_map / 1.0, dim=1)

    sim_dis = F.kl_div(p_s, p_t, reduction='mean')
    return sim_dis


def get_motion_pattern_loss(pred, tgt):
    pred = _video_frame_vectors(pred)
    tgt = _video_frame_vectors(tgt)
    if pred.shape[1] < 2:
        return pred.new_tensor(0.)

    pred_motion = pred[:, 1:] - pred[:, :-1]
    tgt_motion = tgt[:, 1:] - tgt[:, :-1]
    pred_motion = torch.nn.functional.normalize(pred_motion, p=2, dim=2)
    tgt_motion = torch.nn.functional.normalize(tgt_motion, p=2, dim=2)

    s_motion_map = pair_wise_sim_map_speed(pred_motion)
    t_motion_map = pair_wise_sim_map_speed(tgt_motion)
    return F.mse_loss(s_motion_map, t_motion_map, reduction='mean')


def get_temporal_difference_loss(pred, tgt, p=2):
    pred = _video_frame_vectors(pred)
    tgt = _video_frame_vectors(tgt)
    if pred.shape[1] < 2:
        return pred.new_tensor(0.)

    pred_delta = pred[:, 1:] - pred[:, :-1]
    tgt_delta = tgt[:, 1:] - tgt[:, :-1]
    return lp_loss(pred_delta, tgt_delta, p=int(p), reduction='all')


def get_adaptive_temporal_difference_loss(
        pred,
        tgt,
        p=2,
        eps=1e-8,
        clip_min=0.5,
        clip_max=2.0,
        renorm=True):
    pred = _video_frame_vectors(pred)
    tgt = _video_frame_vectors(tgt)
    if pred.shape[1] < 2:
        return pred.new_tensor(0.)

    pred_delta = pred[:, 1:] - pred[:, :-1]
    tgt_delta = tgt[:, 1:] - tgt[:, :-1]
    reduce_dims = tuple(range(1, pred_delta.ndim))
    per_sample_delta_loss = (pred_delta - tgt_delta).abs().pow(int(p)).mean(dim=reduce_dims)

    # Use FP prediction dynamics as a detached sample-level motion prior.
    motion_energy = tgt_delta.detach().pow(2).mean(dim=reduce_dims)
    base_energy = tgt.detach().pow(2).mean(dim=tuple(range(1, tgt.ndim)))
    motion_weight = motion_energy / (base_energy + float(eps))
    motion_weight = motion_weight / (motion_weight.mean().clamp_min(float(eps)))

    if clip_min is not None or clip_max is not None:
        min_value = None if clip_min is None else float(clip_min)
        max_value = None if clip_max is None else float(clip_max)
        motion_weight = torch.clamp(motion_weight, min=min_value, max=max_value)
    if renorm:
        motion_weight = motion_weight / (motion_weight.mean().clamp_min(float(eps)))

    return (per_sample_delta_loss * motion_weight).mean()


def _per_sample_lp_loss(pred, tgt, p=2):
    if pred.shape[0] != tgt.shape[0]:
        raise ValueError(f"Expected matching batch size, got {pred.shape[0]} and {tgt.shape[0]}")
    reduce_dims = tuple(range(1, pred.ndim))
    loss = (pred - tgt).abs().pow(int(p))
    if not reduce_dims:
        return loss
    return loss.mean(dim=reduce_dims)


def _normalize_timestep_weight_map(timestep_weight_map):
    if timestep_weight_map is None:
        return None
    return {int(t): float(w) for t, w in timestep_weight_map.items()}


def _flatten_optim_params(opt_params):
    params = []
    seen = set()
    for group in opt_params:
        for param in group.get('params', []):
            if param is None or not param.requires_grad:
                continue
            param_id = id(param)
            if param_id in seen:
                continue
            seen.add(param_id)
            params.append(param)
    return params


def _alpha_params(module):
    params = []
    seen = set()
    for module_ in module.modules():
        if not isinstance(module_, QuantLayer):
            continue
        quantizers = [module_.weight_quantizer]
        if getattr(module_, "split", 0) != 0:
            quantizers.append(module_.weight_quantizer_0)
        for quantizer in quantizers:
            alpha = getattr(quantizer, "alpha", None)
            if alpha is None or not isinstance(alpha, torch.Tensor) or not alpha.requires_grad:
                continue
            param_id = id(alpha)
            if param_id in seen:
                continue
            seen.add(param_id)
            params.append(alpha)
    return params


def _clear_param_grads(params):
    for param in params:
        param.grad = None


def _grad_stats(loss, params):
    # Reentrant checkpointing is incompatible with torch.autograd.grad().
    # Use backward() without an inputs argument, then read the parameter grads.
    _clear_param_grads(params)
    loss.backward(retain_graph=True)
    grads = [None if param.grad is None else param.grad.detach().clone() for param in params]
    _clear_param_grads(params)
    norm_sq = loss.new_tensor(0., dtype=torch.float32)
    for grad in grads:
        if grad is None:
            continue
        grad = grad.float()
        norm_sq = norm_sq + torch.sum(grad * grad)
    return grads, norm_sq


def _grad_cosine(grads_a, grads_b, norm_sq_a, norm_sq_b):
    dot = None
    for grad_a, grad_b in zip(grads_a, grads_b):
        if grad_a is None or grad_b is None:
            continue
        value = torch.sum(grad_a.detach().float() * grad_b.detach().float())
        dot = value if dot is None else dot + value
    if dot is None:
        dot = norm_sq_a.new_tensor(0.)
    denom = torch.sqrt(norm_sq_a) * torch.sqrt(norm_sq_b)
    if float(denom.detach().cpu()) == 0.:
        return float('nan')
    return float((dot / (denom + 1e-12)).detach().cpu())


def _grad_norm_for_params(loss, params):
    if not params or not isinstance(loss, torch.Tensor) or not loss.requires_grad:
        return float('nan')
    _clear_param_grads(params)
    loss.backward(retain_graph=True)
    norm_sq = loss.new_tensor(0., dtype=torch.float32)
    for param in params:
        if param.grad is None:
            continue
        grad = param.grad.detach().float()
        norm_sq = norm_sq + torch.sum(grad * grad)
    _clear_param_grads(params)
    return float(torch.sqrt(norm_sq).detach().cpu())


def _write_grad_diag_csv(path, row):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _adaround_regularizer(weight_quantizer, lambda_coeff, b):
    if getattr(weight_quantizer, "round_mode", None) != "learned_hard_sigmoid":
        return None
    if getattr(weight_quantizer, "alpha", None) is None:
        return None
    round_vals = weight_quantizer.get_soft_targets()
    return lambda_coeff * (1 - ((round_vals - .5).abs() * 2).pow(b)).sum()


def _maybe_log_alpha_grad_norms(module, losses, count):
    if os.environ.get("QVDIT_ALPHA_GRAD_LOG", "0") != "1":
        return
    interval = max(1, _env_int("QVDIT_ALPHA_GRAD_LOG_INTERVAL", 100))
    if count % interval != 0:
        return
    params = _alpha_params(module)
    if not params:
        logger.info("AlphaGradNorm count=%s no trainable alpha parameters found", count)
        return
    values = {}
    for name, loss in losses.items():
        values[name] = _grad_norm_for_params(loss, params)
    logger.info(
        "AlphaGradNorm count=%s mse=%.6g relation=%.6g motion_pattern=%.6g "
        "temporal_difference=%.6g round=%.6g",
        count,
        values.get("mse", float('nan')),
        values.get("relation", float('nan')),
        values.get("motion_pattern", float('nan')),
        values.get("temporal_difference", float('nan')),
        values.get("round", float('nan')),
    )


def maybe_log_loss_grad_alignment(loss_func, pred, tgt, opt_params, iteration, module_name, opt_target, timesteps=None):
    if os.environ.get("QVDIT_GRAD_DIAG", "0") != "1":
        return
    interval = max(1, _env_int("QVDIT_GRAD_DIAG_INTERVAL", 100))
    if iteration % interval != 0:
        return

    params = _flatten_optim_params(opt_params)
    if not params:
        logger.warning("Gradient diagnostic skipped: no trainable optimization parameters.")
        return

    try:
        mse_loss = loss_func.get_mse_reconstruction_loss(pred, tgt, timesteps=timesteps)
        rel_loss_raw = get_time_relation_loss(pred, tgt)
        motion_loss_raw = get_motion_pattern_loss(pred, tgt)
    except ValueError as exc:
        logger.warning("Gradient diagnostic skipped: %s", exc)
        return

    rel_loss = rel_loss_raw * loss_func.relation_loss_weight
    motion_loss = motion_loss_raw * loss_func.motion_loss_weight

    mse_grads, mse_norm_sq = _grad_stats(mse_loss, params)
    rel_grads, rel_norm_sq = _grad_stats(rel_loss, params)
    motion_grads, motion_norm_sq = _grad_stats(motion_loss, params)

    row = {
        "iteration": iteration,
        "module": module_name,
        "module_type": loss_func.module_type,
        "opt_target": opt_target,
        "reconstruction_loss_type": loss_func.reconstruction_loss_type,
        "param_count": sum(param.numel() for param in params),
        "mse_loss": float(mse_loss.detach().cpu()),
        "relation_loss_raw": float(rel_loss_raw.detach().cpu()),
        "motion_loss_raw": float(motion_loss_raw.detach().cpu()),
        "relation_weight": loss_func.relation_loss_weight,
        "motion_weight": loss_func.motion_loss_weight,
        "mse_grad_norm": float(torch.sqrt(mse_norm_sq).detach().cpu()),
        "relation_grad_norm": float(torch.sqrt(rel_norm_sq).detach().cpu()),
        "motion_grad_norm": float(torch.sqrt(motion_norm_sq).detach().cpu()),
        "cos_mse_relation": _grad_cosine(mse_grads, rel_grads, mse_norm_sq, rel_norm_sq),
        "cos_mse_motion": _grad_cosine(mse_grads, motion_grads, mse_norm_sq, motion_norm_sq),
        "cos_relation_motion": _grad_cosine(rel_grads, motion_grads, rel_norm_sq, motion_norm_sq),
    }

    logger.info(
        "GradDiag iter=%s module=%s opt=%s cos(mse,rel)=%.4f cos(mse,motion)=%.4f "
        "cos(rel,motion)=%.4f norm(mse)=%.4g norm(rel)=%.4g norm(motion)=%.4g",
        row["iteration"],
        row["module"],
        row["opt_target"],
        row["cos_mse_relation"],
        row["cos_mse_motion"],
        row["cos_relation_motion"],
        row["mse_grad_norm"],
        row["relation_grad_norm"],
        row["motion_grad_norm"],
    )

    csv_path = os.environ.get("QVDIT_GRAD_DIAG_CSV")
    if csv_path:
        _write_grad_diag_csv(csv_path, row)


class LossFunction:
    '''Wrapper of LossFunc, Get the round_loss and reconstruction_loss'''
    def __init__(self,
                 module,
                 round_loss_type: str = 'relaxation',
                 reconstruction_loss_type: str = 'mse',
                 lambda_coeff: float = 1.,  # the coeff between two loss
                 iters: int = 2000,
                 b_range: tuple = (10, 2),
                 decay_start: float = 0.0,
                 warmup: float = 0.0,
                 p: float = 2.,
                 module_type='layer',
                 use_reconstruction_loss=False,
                 use_round_loss=False,
                 relation_loss_weight=None,
                 motion_loss_weight=None,
                 lambda_rel=None,
                 lambda_motion=None,
                 motion_weight_eps=1e-8,
                 motion_weight_clip_min=0.5,
                 motion_weight_clip_max=2.0,
                 motion_weight_renorm=True,
                 timestep_weighting=None,
                 timestep_weight_map=None,
                 timestep_weight_default=1.0,
                 ):

        self.module = module
        self.module_type = module_type
        self.round_loss_type = round_loss_type
        loss_type_override = os.environ.get("QVDIT_RECON_LOSS_TYPE")
        loss_type_override = os.environ.get("QVDIT_RECONSTRUCTION_LOSS_TYPE", loss_type_override)
        self.reconstruction_loss_type = loss_type_override or reconstruction_loss_type
        self.lambda_coeff = lambda_coeff
        self.loss_start = iters * warmup
        self.warmup = warmup
        self.iters = iters
        self.p = p
        self.use_reconstruction_loss = use_reconstruction_loss
        self.use_round_loss = use_round_loss
        if relation_loss_weight is None and lambda_rel is not None:
            relation_loss_weight = lambda_rel
        if motion_loss_weight is None and lambda_motion is not None:
            motion_loss_weight = lambda_motion
        self.relation_loss_weight = _env_float(
            "QVDIT_REL_LAMBDA",
            100. if relation_loss_weight is None else float(relation_loss_weight),
        )
        default_motion_weight = 50. if self.reconstruction_loss_type in ["relation_motion", "motion_relation"] else 100.
        self.motion_loss_weight = _env_float(
            "QVDIT_MOTION_LAMBDA",
            default_motion_weight if motion_loss_weight is None else float(motion_loss_weight),
        )
        self.motion_weight_eps = float(motion_weight_eps)
        self.motion_weight_clip_min = motion_weight_clip_min
        self.motion_weight_clip_max = motion_weight_clip_max
        self.motion_weight_renorm = bool(motion_weight_renorm)
        self.timestep_weight_map = _normalize_timestep_weight_map(timestep_weight_map)
        timestep_weighting_enabled = False
        if timestep_weighting is not None:
            timestep_weighting_enabled = bool(timestep_weighting.get("enable", False))
        self.use_timestep_weighting = timestep_weighting_enabled
        self.timestep_weight_default = float(timestep_weight_default)
        if self.use_timestep_weighting and self.timestep_weight_map is None:
            raise ValueError("timestep_weighting is enabled but timestep_weight_map was not provided")
        if self.use_timestep_weighting and self.reconstruction_loss_type != 'mse':
            raise ValueError("Timestep weighting is only supported for reconstruction_loss_type='mse'")

        self.temp_decay = LinearTempDecay(iters, rel_start_decay=warmup + (1 - warmup) * decay_start,
                                          start_b=b_range[0], end_b=b_range[1])
        self.count = 0

    def _weights_for_timesteps(self, timesteps, device, dtype):
        if timesteps is None:
            raise ValueError("Timestep-weighted MSE requires timesteps for the current batch")
        if not torch.is_tensor(timesteps):
            timesteps = torch.as_tensor(timesteps)
        timesteps = timesteps.detach()
        if timesteps.ndim == 0:
            timestep_values = [int(timesteps.item())]
        else:
            timestep_values = timesteps.reshape(timesteps.shape[0], -1)[:, 0].cpu().tolist()
        weights = [
            self.timestep_weight_map.get(int(timestep), self.timestep_weight_default)
            for timestep in timestep_values
        ]
        return torch.tensor(weights, device=device, dtype=dtype)

    def get_mse_reconstruction_loss(self, pred, tgt, timesteps=None):
        if not self.use_timestep_weighting:
            return lp_loss(pred, tgt, p=int(self.p), reduction='all')
        per_sample_loss = _per_sample_lp_loss(pred, tgt, p=self.p)
        timestep_weights = self._weights_for_timesteps(timesteps, pred.device, per_sample_loss.dtype)
        return (per_sample_loss * timestep_weights).mean()

    def __call__(self, pred, tgt, grad=None, timesteps=None):
        """
        Compute the total loss for adaptive rounding:
        reconstruction_loss is the quadratic output reconstruction loss, round_loss is
        a regularization term to optimize the rounding policy

        :param pred: output from quantized model
        :param tgt: output from FP model
        :param grad: gradients to compute fisher information
        :return: total loss function
        """
        total_loss = 0.

        self.count += 1
        mse_loss = None
        relation_loss_time = None
        motion_loss_time = None
        temporal_difference_loss = None
        if self.use_reconstruction_loss:
            if self.reconstruction_loss_type == 'mse':
                mse_loss = self.get_mse_reconstruction_loss(pred, tgt, timesteps=timesteps)
                reconstruction_loss = mse_loss
            elif self.reconstruction_loss_type in [
                'relation',
                'motion',
                'relation_motion',
                'motion_relation',
                'temporal_difference',
                'tdr',
                'adaptive_temporal_difference',
                'adaptive_tdr',
            ]:
                mse_loss = lp_loss(pred, tgt, p=int(self.p), reduction='all')
                reconstruction_loss = mse_loss
                if self.reconstruction_loss_type in ['relation', 'relation_motion', 'motion_relation']:
                    relation_loss_time =  get_time_relation_loss(pred, tgt)
                    reconstruction_loss += relation_loss_time * self.relation_loss_weight
                if self.reconstruction_loss_type in ['motion', 'relation_motion', 'motion_relation']:
                    motion_loss_time = get_motion_pattern_loss(pred, tgt)
                    reconstruction_loss += motion_loss_time * self.motion_loss_weight
                if self.reconstruction_loss_type in ['temporal_difference', 'tdr']:
                    temporal_difference_loss = get_temporal_difference_loss(pred, tgt, p=self.p)
                    reconstruction_loss += temporal_difference_loss * self.motion_loss_weight
                if self.reconstruction_loss_type in ['adaptive_temporal_difference', 'adaptive_tdr']:
                    temporal_difference_loss = get_adaptive_temporal_difference_loss(
                        pred,
                        tgt,
                        p=self.p,
                        eps=self.motion_weight_eps,
                        clip_min=self.motion_weight_clip_min,
                        clip_max=self.motion_weight_clip_max,
                        renorm=self.motion_weight_renorm,
                    )
                    reconstruction_loss += temporal_difference_loss * self.motion_loss_weight
            elif self.reconstruction_loss_type == 'fisher_diag':
                reconstruction_loss = ((pred - tgt).pow(2) * grad.pow(2)).sum(1).mean()
            elif self.reconstruction_loss_type == 'fisher_full':
                a = (pred - tgt).abs()
                grad = grad.abs()
                batch_dotprod = torch.sum(a * grad, (1, 2, 3)).view(-1, 1, 1, 1)
                reconstruction_loss = (batch_dotprod * a * grad).mean() / 100
            else:
                raise ValueError('Not supported reconstruction loss function: {}'.format(self.reconstruction_loss_type))
        else:
            reconstruction_loss = 0.

        b = self.temp_decay(self.count)
        if self.use_round_loss:
            if self.count < self.loss_start or self.round_loss_type == 'none':
                b = round_loss = 0
            elif self.round_loss_type == 'relaxation':
                round_loss = 0
                # DEBUG: didnot consider split rounding error
                if self.module_type == 'layer':
                    reg = _adaround_regularizer(self.module.weight_quantizer, self.lambda_coeff, b)
                    if reg is not None:
                        round_loss += reg
                elif self.module_type == 'block':
                    round_loss = 0
                    for name, module_ in self.module.named_modules():
                        if isinstance(module_, QuantLayer):
                            reg = _adaround_regularizer(module_.weight_quantizer, self.lambda_coeff, b)
                            if reg is not None:
                                round_loss += reg
                            if getattr(module_, "split", 0) != 0:
                                reg = _adaround_regularizer(module_.weight_quantizer_0, self.lambda_coeff, b)
                                if reg is not None:
                                    round_loss += reg
            else:
                raise NotImplementedError
        else:
            round_loss = 0.

        total_loss += reconstruction_loss
        total_loss += round_loss
        if self.count % 100 == 0:
            _maybe_log_alpha_grad_norms(
                self.module,
                {
                    "mse": mse_loss,
                    "relation": None if relation_loss_time is None else relation_loss_time * self.relation_loss_weight,
                    "motion_pattern": None if motion_loss_time is None else motion_loss_time * self.motion_loss_weight,
                    "temporal_difference": None
                    if temporal_difference_loss is None
                    else temporal_difference_loss * self.motion_loss_weight,
                    "round": round_loss,
                },
                self.count,
            )
            reconstruction_loss = -1 if not self.use_reconstruction_loss else reconstruction_loss
            round_loss = -1 if not self.use_round_loss else round_loss
            logger.info('Total loss:\t{:.6f} (rec:{:.6f}, round:{:.6})\tb={:.2f}\tcount={}'.format(
                  float(total_loss), float(reconstruction_loss), float(round_loss), b, self.count))
        return total_loss


class LinearTempDecay:
    def __init__(self, t_max: int, rel_start_decay: float = 0.2, start_b: int = 10, end_b: int = 2):
        self.t_max = t_max
        self.start_decay = rel_start_decay * t_max
        self.start_b = start_b
        self.end_b = end_b

    def __call__(self, t):
        """
        Cosine annealing scheduler for temperature b.
        :param t: the current time step
        :return: scheduled temperature
        """
        if t < self.start_decay:
            return self.start_b
        else:
            rel_t = (t - self.start_decay) / (self.t_max - self.start_decay)
            return self.end_b + (self.start_b - self.end_b) * max(0.0, (1 - rel_t))

def prepare_coco_text_and_image(json_file):
    info = json.load(open(json_file, 'r'))
    annotation_list = info["annotations"]
    image_caption_dict = {}
    for annotation_dict in annotation_list:
        if annotation_dict["image_id"] in image_caption_dict.keys():
            image_caption_dict[annotation_dict["image_id"]].append(annotation_dict["caption"])
        else:
            image_caption_dict[annotation_dict["image_id"]] = [annotation_dict["caption"]]
    captions = list(image_caption_dict.values())
    image_ids = list(image_caption_dict.keys())

    active_captions = []
    for texts in captions:
        active_captions.append(texts[0])

    image_paths = []
    for image_id in image_ids:
        image_paths.append("/share/public/diffusion_quant/coco/coco/val2014/"+f"COCO_val2014_{image_id:012}.jpg")
    return active_captions, image_paths

# ---------- save input output activation & grad ---------------------
def save_in_out_data(model: QuantModel, layer: Union[QuantLayer, BaseQuantBlock], calib_data: torch.Tensor, config, model_type='sdxl', split_save_attn=False):
    # asym: bool = False, act_quant: bool = False, batch_size: int = 32, keep_gpu: bool = True,
                      # cond: bool = True, split_save_attn: bool = False, model_type='sdxl'):
    """
    Save input data and output data of a particular layer/block over calibration dataset.

    :param model: QuantModel
    :param layer: QuantLayer or QuantBlock
    :param calib_data: calibration data set
    :param asym: if Ture, save quantized input and full precision output
    :param act_quant: use activation quantization
    :param batch_size: mini-batch size for calibration
    :param keep_gpu: put saved data on GPU for faster optimization
    :param cond: conditional generation or not
    :param split_save_attn: avoid OOM when caching n^2 attention matrix when n is large
    :return: input and output data
    """
    device = next(model.parameters()).device
    get_in_out = GetLayerInOut(model, layer, model_type=model_type, previous_layer_quantized=True)
    cached_batches = []
    cached_inps, cached_outs = None, None
    torch.cuda.empty_cache()

    assert config.conditional # only support conditional generation
    assert not split_save_attn, "not checked for now"

    if model_type == 'sdxl':
        calib_xs, calib_ts, calib_conds, calib_added_conds = calib_data
        calib_added_text_embeds = calib_added_conds["text_embeds"]
        calib_added_time_ids = calib_added_conds["time_ids"]
        calib_masks = None
    elif model_type == 'sd':
        calib_xs, calib_ts, calib_conds = calib_data
        calib_masks = None
    elif model_type == 'pixart' or model_type == 'opensora':
        calib_xs, calib_ts, calib_conds, calib_masks = calib_data
    else:
        raise NotImplementedError

    # INO: whether split attention map to avoid OOM
    # if split_save_attn:
    #     logger.info("Checking if attention is too large...")

    #     if model_type == 'sdxl':
    #         calib_added_conds["text_embeds"] = calib_added_text_embeds[:1].to(device)
    #         calib_added_conds["time_ids"] = calib_added_time_ids[:1].to(device)
    #     test_inp, test_out = get_in_out(
    #         calib_xs[:1].to(device),
    #         calib_ts[:1].to(device),
    #         calib_conds[:1].to(device),
    #         calib_added_conds,
    #     )

    #     split_save_attn = False
    #     if (isinstance(test_inp, tuple) and test_inp[0].shape[1] == test_inp[0].shape[2]):
    #         logger.info(f"test_inp shape: {test_inp[0].shape}, {test_inp[1].shape}")
    #         if test_inp[0].shape[1] == 4096:
    #             split_save_attn = True
    #     if test_out.shape[1] == test_out.shape[2]:
    #         logger.info(f"test_out shape: {test_out.shape}")
    #         if test_out.shape[1] == 4096:
    #             split_save_attn = True

    #     if split_save_attn:
    #         logger.info("Confirmed. Trading speed for memory when caching attn matrix calibration data")
    #         inds = np.random.choice(calib_xs.size(0), calib_xs.size(0) // 2, replace=False)
    #     else:
    #         logger.info("Nope. Using normal caching method")

    batch_size = config.calib_data.batch_size
    iters = int(calib_xs.size(0) / batch_size)
    l_in_0, l_in_1, l_in, l_out = 0, 0, 0, 0
    if split_save_attn:
        num //= 2

    # INFO: iter through all the calib_data, save all input and output
    # defaults
    calib_masks_ = None
    tmp_kwargs = {}
    calib_added_conds = {}
    # iters = 2  # DEBUG_ONLY: not using the whole calib data
    for i in trange(iters):
        if model_type == 'sdxl':
            calib_added_conds["text_embeds"] = calib_added_text_embeds[i * batch_size:(i + 1) * batch_size].to(device)
            calib_added_conds["time_ids"] = calib_added_time_ids[i * batch_size:(i + 1) * batch_size].to(device)
        elif model_type == 'pixart':
            calib_masks_ = calib_masks[i * batch_size:(i + 1) * batch_size].to(device)
            tmp_kwargs = {
                'fcf': 4.5,
                'data_info': {
                    'img_hw': torch.tensor([[1024., 1024.]], device=device),
                    'aspect_ratio': torch.tensor([[1.]], device=device)
                }
            }
        elif model_type == 'opensora':
            calib_masks_ = calib_masks[i * batch_size:(i + 1) * batch_size].to(device)
        else:
            pass

        cur_inp, cur_out = get_in_out(
            calib_xs[i * batch_size:(i + 1) * batch_size].to(device),
            calib_ts[i * batch_size:(i + 1) * batch_size].to(device),
            calib_conds[i * batch_size:(i + 1) * batch_size].to(device),
            calib_added_conds,
            calib_masks_,
        )
        # import ipdb; ipdb.set_trace()
        if isinstance(cur_inp, tuple):
            if(len(cur_inp)>2):
                cur_inp = list(cur_inp)
                for i in range(len(cur_inp)):
                    if isinstance(cur_inp[i], list):
                        pass
                    else:
                        cur_inp[i] = cur_inp[i].cpu() if cur_inp[i] is not None else None  # difference
                cached_batches.append((tuple(cur_inp), cur_out.cpu()))
            else:
                cur_x, cur_t = cur_inp
                if not split_save_attn:
                    cached_batches.append(((cur_x.cpu(), cur_t.cpu()), cur_out.cpu()))
                else:
                    if cached_inps is None:
                        l_in_0 = cur_x.shape[0] * num
                        l_in_1 = cur_t.shape[0] * num
                        cached_inps = [torch.zeros(l_in_0, *cur_x.shape[1:]), torch.zeros(l_in_1, *cur_t.shape[1:])]
                    cached_inps[0].index_copy_(0, torch.arange(i * cur_x.shape[0], (i + 1) * cur_x.shape[0]), cur_x.cpu())
                    cached_inps[1].index_copy_(0, torch.arange(i * cur_t.shape[0], (i + 1) * cur_t.shape[0]), cur_t.cpu())
        else:
            if not split_save_attn:
                cached_batches.append((cur_inp.cpu(), cur_out.cpu()))
            else:
                if cached_inps is None:
                    l_in = cur_inp.shape[0] * num
                    cached_inps = torch.zeros(l_in, *cur_inp.shape[1:])
                cached_inps.index_copy_(0, torch.arange(i * cur_inp.shape[0], (i + 1) * cur_inp.shape[0]), cur_inp.cpu())

        # if split_save_attn:
        #     if cached_outs is None:
        #         l_out = cur_out.shape[0] * num
        #         cached_outs = torch.zeros(l_out, *cur_out.shape[1:])
        #     cached_outs.index_copy_(0, torch.arange(i * cur_out.shape[0], (i + 1) * cur_out.shape[0]), cur_out.cpu())
    
    # cached_batches[0][0] len is 5, cached_batches[0][0][3] is list, cached_batches[0][0][1] shape different, but i think only 10 candidate
    # import ipdb; ipdb.set_trace()
    if not split_save_attn:
        if isinstance(cached_batches[0][0], tuple):
            # if input_type in tuple, QuantTransformerBlock
            if len(cached_batches[0][0]) > 3:
                shape_to_indices = {}
                cached_inps = []
                cached_outs = []
                # 遍历cached_batches
                for index, batch in enumerate(cached_batches):
                    # 提取shape
                    shape = batch[0][1].shape
                    if shape not in shape_to_indices:
                        shape_to_indices[shape] = []
                    shape_to_indices[shape].append(index)
                for i in range(len(cached_batches[0][0])):
                    tmp_list = []
                    if isinstance(cached_batches[0][0][i], list):
                        for shape, indices in shape_to_indices.items():
                            tmp_list.append(list(cached_batches[indice][0][i] for indice in indices))
                    else:
                        if cached_batches[0][0][i] is None:
                            tmp_list = None
                        else:
                            for shape, indices in shape_to_indices.items():
                                tmp_list.append(torch.cat([cached_batches[indice][0][i] for indice in indices]).to(device))
                    cached_inps.append(tmp_list)
                for shape, indices in shape_to_indices.items():
                    cached_outs.append(torch.cat([cached_batches[indice][1] for indice in indices]).to(device))
                
                # import ipdb; ipdb.set_trace()
                
                '''for i in range(len(cached_batches[0][0])):
                    if cached_batches[0][0][i] == None:
                        cached_inps.append(None)
                    else:
                        cached_inps.append(torch.cat([x[0][i] for x in cached_batches]))  # difference'''
            elif len(cached_batches[0][0]) == 3:
                cached_inps = [
                    torch.cat([x[0][0] for x in cached_batches]),
                    torch.cat([x[0][1] for x in cached_batches]),
                    torch.cat([x[0][2] for x in cached_batches])
                ]
                cached_outs = torch.cat([x[1] for x in cached_batches])
            else:
                cached_inps = [
                    torch.cat([x[0][0] for x in cached_batches]),
                    torch.cat([x[0][1] for x in cached_batches])
                ]
        else:
            cached_inps = torch.cat([x[0] for x in cached_batches])
            cached_outs = torch.cat([x[1] for x in cached_batches])

    if isinstance(cached_inps, list):
        if isinstance(cached_inps[0], list):
            pass
        else:
            for i in range(len(cached_inps)):
                logger.info(f"in {i} shape: {cached_inps[i].shape}") if cached_inps[i] is not None else logger.info(f"in {i} : None") 
    else:
        logger.info(f"in shape: {cached_inps.shape}")
    if isinstance(cached_outs, list):
        pass
    else:
        logger.info(f"out shape: {cached_outs.shape}")
    torch.cuda.empty_cache()

    # INFO: move data to gpu, why does it need to move to cpu at first?
    if isinstance(cached_inps, list):
        if isinstance(cached_inps[0], list):
            pass
        else:
            if len(cached_inps)==7:
                cached_inps[0] = cached_inps[0].to(device)
                cached_inps[2] = cached_inps[2].to(device)
            elif len(cached_inps)==3:
                cached_inps[0] = cached_inps[0].to(device)
                cached_inps[1] = cached_inps[1].to(device)
                cached_inps[2] = cached_inps[2].to(device)
            else:
                cached_inps[0] = cached_inps[0].to(device)
                cached_inps[1] = cached_inps[1].to(device)
    else:
        cached_inps = cached_inps.to(device)
    if isinstance(cached_outs, list):
        pass
    else:
        cached_outs = cached_outs.to(device)

    return cached_inps, cached_outs

def save_grad_data(model: QuantModel, layer: Union[QuantLayer, BaseQuantBlock], calib_data: torch.Tensor,
                   damping: float = 1., act_quant: bool = False, batch_size: int = 32,
                   keep_gpu: bool = True):
    """
    Save gradient data of a particular layer/block over calibration dataset.

    :param model: QuantModel
    :param layer: QuantLayer or QuantBlock
    :param calib_data: calibration data set
    :param damping: damping the second-order gradient by adding some constant in the FIM diagonal
    :param act_quant: use activation quantization
    :param batch_size: mini-batch size for calibration
    :param keep_gpu: put saved data on GPU for faster optimization
    :return: gradient data
    """
    device = next(model.parameters()).device
    get_grad = GetLayerGrad(model, layer, device, act_quant=act_quant)
    cached_batches = []
    torch.cuda.empty_cache()

    for i in range(int(calib_data[0].size(0) / batch_size)):
        cur_grad = get_grad(calib_data[0][i * batch_size:(i + 1) * batch_size])
        cached_batches.append(cur_grad.cpu())

    cached_grads = torch.cat([x for x in cached_batches])
    cached_grads = cached_grads.abs() + 1.0
    # scaling to make sure its mean is 1
    # cached_grads = cached_grads * torch.sqrt(cached_grads.numel() / cached_grads.pow(2).sum())
    torch.cuda.empty_cache()
    if keep_gpu:
        cached_grads = cached_grads.to(device)
    return cached_grads


class StopForwardException(Exception):
    """
    Used to throw and catch an exception to stop traversing the graph
    """
    pass


class DataSaverHook:
    """
    Forward hook that stores the input and output of a block
    """
    def __init__(self, store_input=False, store_output=False, stop_forward=False):
        self.store_input = store_input
        self.store_output = store_output
        self.stop_forward = stop_forward

        self.input_store = None
        self.output_store = None

    def __call__(self, module, input_batch, output_batch):
        if self.store_input:
            self.input_store = input_batch
        if self.store_output:
            self.output_store = output_batch
        if self.stop_forward:
            raise StopForwardException


class GetLayerInOut:
    def __init__(self, model: QuantModel, layer: Union[QuantLayer, BaseQuantBlock], model_type='sd', previous_layer_quantized=False):
                 # device: torch.device, asym: bool = False, act_quant: bool = False, model_type='sd'):
        self.model = model
        self.layer = layer
        self.previous_layer_quantized = previous_layer_quantized
        # self.device = device
        # self.act_quant = act_quant
        self.model_type = model_type
        self.data_saver = DataSaverHook(store_input=True, store_output=True, stop_forward=True)

    def __call__(self, x, timesteps, context=None, added_conds=None, mask=None):

        self.model.eval()  # temporarily use eval mode
        # INFO: save the quant_state, since it will be written by (False, False)
        model_quant_weight, model_quant_act = self.model.get_quant_state()
        if isinstance(self.layer, QuantLayer):
            layer_quant_weight, layer_quant_act = self.layer.get_quant_state()
        self.model.set_quant_state(False, False)  # use all FP model
        handle = self.layer.register_forward_hook(self.data_saver)

        with torch.no_grad():
            # for pixart
            if self.model_type == 'pixart':
                tmp_kwargs = {
                    'fcf': 4.5,
                    'data_info': {
                        'img_hw': torch.tensor([[1024., 1024.]], device='cuda'),
                        'aspect_ratio': torch.tensor([[1.]], device='cuda')
                    }
                }
            else:
                tmp_kwargs = {}

            try:
                if self.model_type == 'opensora':
                    _ = self.model(x, timesteps, context, mask=mask, **tmp_kwargs)
                else:
                    _ = self.model(x, timesteps, context, added_cond_kwargs=added_conds, mask=mask, **tmp_kwargs)
            except StopForwardException:
                pass

            if self.previous_layer_quantized:
                # INFO: rewrite the input data, with *all previous layer* quantized
                # overwrite input with network quantized
                self.data_saver.store_output = False  # avoid overwrite the output data
                self.model.set_quant_state(model_quant_weight, model_quant_act)  # restore original model quant_state
                try:
                    if self.model_type == 'opensora':
                        _ = self.model(x, timesteps, context, mask=mask, **tmp_kwargs)
                    else:
                        _ = self.model(x, timesteps, context, added_cond_kwargs=added_conds, mask=mask, **tmp_kwargs)
                except StopForwardException:
                    pass
                self.data_saver.store_output = True
        handle.remove()

        self.model.set_quant_state(model_quant_weight, model_quant_act)
        if isinstance(self.layer, QuantLayer):
            self.layer.set_quant_state(layer_quant_weight, layer_quant_act)
        self.model.train()

        # import ipdb; ipdb.set_trace()
        if len(self.data_saver.input_store) > 1 and len(self.data_saver.input_store) < 3 and torch.is_tensor(self.data_saver.input_store[1]):
            return (self.data_saver.input_store[0].detach(),
                self.data_saver.input_store[1].detach()), self.data_saver.output_store.detach()
        elif len(self.data_saver.input_store) == 3:
            input_tuple = []
            # import ipdb; ipdb.set_trace()
            for input in self.data_saver.input_store:
                if input == None:
                    input_tuple.append(input)
                else:
                    if torch.is_tensor(input):
                        input_tuple.append(input.detach())
                    else:
                        input_tuple.append(input)
            return tuple(input_tuple), self.data_saver.output_store.detach()  # difference
        elif len(self.data_saver.input_store) == 5:
            input_tuple = []
            # import ipdb; ipdb.set_trace()
            for input in self.data_saver.input_store:
                if input == None:
                    input_tuple.append(input)
                else:
                    if torch.is_tensor(input):
                        input_tuple.append(input.detach())
                    else:
                        input_tuple.append(input)
            return tuple(input_tuple), self.data_saver.output_store.detach()  # difference
        elif len(self.data_saver.input_store) == 7:
            input_tuple = []
            for input in self.data_saver.input_store:
                if input == None:
                    input_tuple.append(input)
                else:
                    input_tuple.append(input.detach())
            return tuple(input_tuple), self.data_saver.output_store.detach()  # difference
        else:
            return self.data_saver.input_store[0].detach(), self.data_saver.output_store.detach()

class GradSaverHook:
    def __init__(self, store_grad=True):
        self.store_grad = store_grad
        self.stop_backward = False
        self.grad_out = None

    def __call__(self, module, grad_input, grad_output):
        if self.store_grad:
            self.grad_out = grad_output[0]
        if self.stop_backward:
            raise StopForwardException


class GetLayerGrad:
    def __init__(self, model: QuantModel, layer: Union[QuantLayer, BaseQuantBlock],
                 device: torch.device, act_quant: bool = False):
        self.model = model
        self.layer = layer
        self.device = device
        self.act_quant = act_quant
        self.data_saver = GradSaverHook(True)

    def __call__(self, model_input):
        """
        Compute the gradients of block output, note that we compute the
        gradient by calculating the KL loss between fp model and quant model

        :param model_input: calibration data samples
        :return: gradients
        """
        self.model.eval()

        handle = self.layer.register_backward_hook(self.data_saver)
        with torch.enable_grad():
            try:
                self.model.zero_grad()
                inputs = model_input.to(self.device)
                self.model.set_quant_state(False, False)
                out_fp = self.model(inputs)
                quantize_model_till(self.model, self.layer, self.act_quant)
                out_q = self.model(inputs)
                loss = F.kl_div(F.log_softmax(out_q, dim=1), F.softmax(out_fp, dim=1), reduction='batchmean')
                loss.backward()
            except StopForwardException:
                pass

        handle.remove()
        self.model.set_quant_state(False, False)
        self.layer.set_quant_state(True, self.act_quant)
        self.model.train()
        return self.data_saver.grad_out.data


def quantize_model_till(model: QuantLayer, layer: Union[QuantLayer, BaseQuantBlock], act_quant: bool = False):
    """
    We assumes modules are correctly ordered, holds for all models considered
    :param model: quantized_model
    :param layer: a block or a single layer.
    """
    model.set_quant_state(False, False)
    for name, module in model.named_modules():
        if isinstance(module, (QuantLayer, BaseQuantBlock)):
            module.set_quant_state(True, act_quant)
        if module == layer:
            break
