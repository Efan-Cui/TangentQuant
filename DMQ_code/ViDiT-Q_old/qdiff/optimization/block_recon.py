import torch
# import linklink as link
import logging
from collections.abc import Mapping
from tqdm import tqdm
from qdiff.quantizer.base_quantizer import lp_loss
from qdiff.models.quant_layer import QuantLayer
from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_block import BaseQuantBlock
from qdiff.quantizer.base_quantizer import StraightThrough
# from qdiff.quantizer.base_quantizer import AdaRoundQuantizer
from qdiff.utils import save_grad_data, save_in_out_data, LossFunction

logger = logging.getLogger(__name__)


def _use_tslwc_group_timestep_loss(config):
    tslwc_cfg = getattr(getattr(config.quant, 'weight', None), 'tslwc', None)
    if tslwc_cfg is None or not tslwc_cfg.get('enable', False):
        return False
    return bool(tslwc_cfg.get('group_timestep_loss', True))


def _build_timestep_sample_weight(config, cur_ts, device, block_name=None):
    tslwc_cfg = getattr(getattr(config.quant, 'weight', None), 'tslwc', None)
    if tslwc_cfg is None or not tslwc_cfg.get('enable', False):
        return None
    alpha_t = None
    alpha_t_per_block = tslwc_cfg.get('alpha_t_per_block', None)
    if block_name is not None and isinstance(alpha_t_per_block, dict) and block_name in alpha_t_per_block:
        block_payload = alpha_t_per_block[block_name]
        if isinstance(block_payload, dict):
            alpha_t = block_payload.get('alpha_t', None)
        else:
            alpha_t = block_payload
    if alpha_t is None:
        alpha_t = tslwc_cfg.get('alpha_t', None)
    if alpha_t is None:
        return None
    cur_ts_flat = cur_ts.reshape(-1)
    if isinstance(alpha_t, Mapping):
        weights = [float(alpha_t.get(int(t.item()), 0.0)) for t in cur_ts_flat]
    else:
        # Robust handling for sequence-like alpha_t (e.g. OmegaConf ListConfig).
        # For sparse diffusion timesteps such as [0, 105, 210, ...], direct indexing
        # by timestep id would incorrectly zero out all entries except t=0.
        alpha_seq = [float(v) for v in alpha_t]
        timestep_values = [int(t.item()) for t in cur_ts_flat]
        if len(alpha_seq) == 0:
            return None
        if max(timestep_values) < len(alpha_seq):
            weights = [float(alpha_seq[t_int]) for t_int in timestep_values]
        else:
            ordered_unique_ts = sorted({int(t.item()) for t in cur_ts_flat})
            if len(alpha_seq) == len(ordered_unique_ts):
                ts_to_weight = {
                    int(ts_value): float(alpha_seq[idx])
                    for idx, ts_value in enumerate(ordered_unique_ts)
                }
                weights = [float(ts_to_weight.get(t_int, 0.0)) for t_int in timestep_values]
            else:
                logger.warning(
                    "Sequence alpha_t length %d does not match sparse timestep ids %s; fallback may zero some weights.",
                    len(alpha_seq),
                    ordered_unique_ts,
                )
                weights = []
                for t_int in timestep_values:
                    if 0 <= t_int < len(alpha_seq):
                        weights.append(float(alpha_seq[t_int]))
                    else:
                        weights.append(0.0)
    sample_weight = torch.tensor(weights, device=device, dtype=torch.float32)
    if float(sample_weight.sum().item()) <= 0:
        return None
    return sample_weight


def _summarize_timestep_sample_weight(cur_ts, sample_weight):
    if sample_weight is None:
        return "disabled"
    cur_ts_flat = cur_ts.detach().reshape(-1).cpu().tolist()
    weight_flat = sample_weight.detach().reshape(-1).cpu().tolist()
    pairs = []
    for ts_value, weight_value in zip(cur_ts_flat, weight_flat):
        pairs.append(f"{int(ts_value)}:{float(weight_value):.6f}")
    unique_pairs = []
    seen = set()
    for pair in pairs:
        if pair in seen:
            continue
        unique_pairs.append(pair)
        seen.add(pair)
    return "weights={" + ", ".join(unique_pairs) + "}"


def _detach_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.detach().to(device)
    if isinstance(obj, tuple):
        return tuple(_detach_to_device(item, device) for item in obj)
    if isinstance(obj, list):
        return [_detach_to_device(item, device) for item in obj]
    return obj


def _clamp_lwc_parameters(block, min_value=None, max_value=None):
    return


def _snapshot_lwc_parameters(block):
    state = {}
    for layer_name, layer in block.named_modules():
        if not isinstance(layer, QuantLayer):
            continue
        for quantizer_name in ["weight_quantizer", "weight_quantizer_0"]:
            quantizer = getattr(layer, quantizer_name, None)
            if quantizer is None:
                continue
            for param_name in ["upbound_factor", "lowbound_factor"]:
                param = getattr(quantizer, param_name, None)
                if param is not None:
                    state[(layer_name, quantizer_name, param_name)] = param.detach().clone()
    return state


def _restore_lwc_parameters(block, snapshot):
    for layer_name, layer in block.named_modules():
        if not isinstance(layer, QuantLayer):
            continue
        for quantizer_name in ["weight_quantizer", "weight_quantizer_0"]:
            quantizer = getattr(layer, quantizer_name, None)
            if quantizer is None:
                continue
            for param_name in ["upbound_factor", "lowbound_factor"]:
                key = (layer_name, quantizer_name, param_name)
                if key not in snapshot:
                    continue
                param = getattr(quantizer, param_name, None)
                if param is not None:
                    param.data.copy_(snapshot[key].to(device=param.device, dtype=param.dtype))


def _summarize_lwc_parameter_state(block, init_value=None, lower_bound=None, upper_bound=None):
    values = []
    tensor_count = 0
    for layer in block.modules():
        if not isinstance(layer, QuantLayer):
            continue
        for quantizer_name in ["weight_quantizer", "weight_quantizer_0"]:
            quantizer = getattr(layer, quantizer_name, None)
            if quantizer is None:
                continue
            for param_name in ["upbound_factor", "lowbound_factor"]:
                param = getattr(quantizer, param_name, None)
                if param is None:
                    continue
                tensor_count += 1
                values.append(param.detach().float().reshape(-1).cpu())
    if not values:
        return "no_lwc_params"
    all_values = torch.cat(values)
    parts = [
        f"tensors={tensor_count}",
        f"numel={all_values.numel()}",
        f"mean={float(all_values.mean()):.6f}",
        f"std={float(all_values.std(unbiased=False)):.6f}",
        f"min={float(all_values.min()):.6f}",
        f"max={float(all_values.max()):.6f}",
    ]
    if init_value is not None:
        absdiff = (all_values - float(init_value)).abs()
        parts.append(f"mean_absdiff_init={float(absdiff.mean()):.6f}")
        parts.append(f"max_absdiff_init={float(absdiff.max()):.6f}")
    if lower_bound is not None:
        at_lower = (all_values <= float(lower_bound) + 1e-6).float().mean()
        parts.append(f"pct_at_lower={float(at_lower):.4f}")
    if upper_bound is not None:
        at_upper = (all_values >= float(upper_bound) - 1e-6).float().mean()
        parts.append(f"pct_at_upper={float(at_upper):.4f}")
    return " | ".join(parts)


def _should_log_block_diagnostics(block_name: str):
    if not isinstance(block_name, str):
        return False
    for idx in range(12, 17):
        if f"blocks.{idx}" in block_name:
            return True
    return False


def _tensor_stats(tensor: torch.Tensor):
    if tensor.numel() == 0:
        return "shape={} empty".format(tuple(tensor.shape))
    tensor_f = tensor.detach().float()
    finite_mask = torch.isfinite(tensor_f)
    finite_ratio = float(finite_mask.float().mean().item())
    if finite_mask.any():
        finite_vals = tensor_f[finite_mask]
        absmax = float(finite_vals.abs().max().item())
        mean = float(finite_vals.mean().item())
        std = float(finite_vals.std(unbiased=False).item())
    else:
        absmax = float("nan")
        mean = float("nan")
        std = float("nan")
    return "shape={} finite={:.4f} absmax={:.6f} mean={:.6f} std={:.6f}".format(
        tuple(tensor.shape), finite_ratio, absmax, mean, std
    )


def _summarize_obj_stats(obj):
    if torch.is_tensor(obj):
        return _tensor_stats(obj)
    if isinstance(obj, tuple):
        return "[" + "; ".join(_summarize_obj_stats(item) for item in obj) + "]"
    if isinstance(obj, list):
        return "[" + "; ".join(_summarize_obj_stats(item) for item in obj) + "]"
    return f"<{type(obj).__name__}>"


def _build_cyclic_batch_indices(total_items, iters, batch_size, device):
    if total_items <= 0:
        raise RuntimeError("Cannot build sample indices from empty cached inputs")
    base = torch.arange(batch_size, device=device)
    starts = (torch.arange(iters, device=device) * batch_size) % total_items
    return (starts.unsqueeze(1) + base.unsqueeze(0)) % total_items


def _prepare_block_recon_batch(idx, cached_inps, cached_outs, cached_ts, cached_grads, device, opensora_batch_cache, use_grad):
    if opensora_batch_cache:
        if torch.is_tensor(idx):
            idx_value = int(idx.item())
        else:
            idx_value = int(idx)
        cur_inp = []
        for item in cached_inps[idx_value]:
            if torch.is_tensor(item):
                cur_inp.append(item.detach().to(device))
            else:
                cur_inp.append(item)
        cur_inp = tuple(cur_inp)
        cur_out = cached_outs[idx_value].detach().to(device)
        cur_ts = cached_ts[idx_value].detach().to(device)
        cur_grad = cached_grads[idx_value] if use_grad else None
    elif isinstance(cached_inps, list):
        if len(cached_inps) == 2:
            cur_x = cached_inps[0][idx].detach()
            cur_t = cached_inps[1][idx].detach()
            cur_inp = (cur_x, cur_t)
        else:
            cur_inp = []
            for j in range(len(cached_inps)):
                if cached_inps[j] is None:
                    cur_inp.append(None)
                elif torch.is_tensor(cached_inps[j]):
                    cur_inp.append(cached_inps[j][idx].detach())
                else:
                    cur_inp.append(cached_inps[j])
            cur_inp = tuple(cur_inp)
        cur_out = cached_outs[idx].detach()
        cur_ts = cached_ts[idx].detach()
        cur_grad = cached_grads[idx] if use_grad else None
    else:
        cur_inp = cached_inps[idx].detach()
        cur_out = cached_outs[idx].detach()
        cur_ts = cached_ts[idx].detach()
        cur_grad = cached_grads[idx] if use_grad else None

    cur_inp = _detach_to_device(cur_inp, device)
    cur_out = _detach_to_device(cur_out, device)
    cur_ts = _detach_to_device(cur_ts, device)
    if cur_grad is not None:
        cur_grad = _detach_to_device(cur_grad, device)
    return cur_inp, cur_out, cur_ts, cur_grad


def _forward_block_with_cached_input(block, cur_inp):
    if isinstance(cur_inp, tuple):
        if len(cur_inp) > 2:
            block_inputs = []
            for item in cur_inp:
                if torch.is_tensor(item) and item.dtype in (torch.int32, torch.int64) and item.dim() == 1:
                    block_inputs.append(item.tolist())
                else:
                    block_inputs.append(item)
            return block(*block_inputs)
        return block(cur_inp[0], cur_inp[1])
    return block(cur_inp)


def _weighted_reconstruction_error(pred, tgt, p_order, sample_weight=None, sample_group=None):
    pred_flat = pred.reshape(pred.shape[0], -1)
    tgt_flat = tgt.reshape(tgt.shape[0], -1)
    diff = (pred_flat.float() - tgt_flat.float()).abs().pow(int(p_order)).mean(dim=1)
    if sample_weight is None:
        return diff.mean()
    sample_weight = sample_weight.to(device=diff.device, dtype=diff.dtype).reshape(-1)
    if sample_group is not None:
        sample_group = sample_group.to(device=diff.device).reshape(-1)
        unique_groups = torch.unique(sample_group)
        group_losses = []
        group_weights = []
        for group_id in unique_groups:
            group_mask = sample_group == group_id
            if not torch.any(group_mask):
                continue
            group_losses.append(diff[group_mask].mean())
            group_weights.append(sample_weight[group_mask].mean())
        if len(group_losses) == 0:
            return diff.mean()
        group_losses = torch.stack(group_losses)
        group_weights = torch.stack(group_weights).to(dtype=group_losses.dtype)
        group_weights = group_weights / group_weights.sum().clamp_min(1e-12)
        return torch.sum(group_losses * group_weights)
    sample_weight = sample_weight / sample_weight.sum().clamp_min(1e-12)
    return torch.sum(diff * sample_weight)


def mv_to_gpu(l_x, device='cuda'):
    if l_x is None:
        pass
    elif isinstance(l_x, list):
        new_l_x = []
        for x in l_x:
            if x is None:
                new_l_x.append(x)
            else:
                new_l_x.append(x.to(device))
        l_x = new_l_x
    elif isinstance(l_x, torch.Tensor):
        l_x = l_x.to(device)
    else:
        raise TypeError(f"Unsupported cached input type in mv_to_gpu: {type(l_x)}")
    return l_x

def block_reconstruction(model: QuantModel, block: BaseQuantBlock, calib_data: torch.Tensor, config, param_types, opt_target):
                         # batch_size: int = 32, iters: int = 20000, weight: float = 0.01, opt_mode: str = 'mse',
                         # asym: bool = False, include_act_func: bool = True, b_range: tuple = (20, 2),
                         # warmup: float = 0.0, act_quant: bool = False, lr: float = 4e-5, p: float = 2.0,
                         # multi_gpu: bool = False, cond: bool = False, is_sm: bool = False):
    """
    Block reconstruction to optimize the output from each block.

    :param model: QuantModel
    :param block: BaseQuantBlock that needs to be optimized
    :param calib_data: data for calibration, typically 1024 training images, as described in AdaRound
    :param batch_size: mini-batch size for reconstruction
    :param iters: optimization iterations for reconstruction,
    :param weight: the weight of rounding regularization term
    :param opt_mode: optimization mode
    :param asym: asymmetric optimization designed in AdaRound, use quant input to reconstruct fp output
    :param include_act_func: optimize the output after activation function
    :param b_range: temperature range
    :param warmup: proportion of iterations that no scheduling for temperature
    :param act_quant: use activation quantization or not.
    :param lr: learning rate for act delta learning
    :param p: L_p norm minimization
    :param multi_gpu: use multi-GPU or not, if enabled, we should sync the gradients
    :param cond: conditional generation or not
    :param is_sm: avoid OOM when caching n^2 attention matrix when n is large
    """

    device = model.device
    batch_size = config.calib_data.batch_size

    opensora_batch_cache = False
    if len(calib_data)==4:
        if config.model.model_type == 'sdxl':
            cached_inps, cached_outs, cached_ts = save_in_out_data(model, block, calib_data, config, model_type='sdxl')
        elif config.model.model_type in ['pixart', 'opensora']:
            cached_inps, cached_outs, cached_ts = save_in_out_data(model, block, calib_data, config, model_type=config.model.model_type)
            if config.model.model_type == 'opensora' and isinstance(cached_inps, list) and len(cached_inps) > 0 and isinstance(cached_inps[0], tuple):
                opensora_batch_cache = True
        else:
            raise NotImplementedError
    else:
        assert config.model.model_type == 'sd'
        cached_inps, cached_outs, cached_ts = save_in_out_data(model, block, calib_data, config, model_type='sd')
    if not opensora_batch_cache:
        cached_inps = mv_to_gpu(cached_inps, device=device)
        cached_outs = mv_to_gpu(cached_outs, device=device)

    # INFO: get the grad (not supported)
    if opt_target == 'weight_and_activation':
        use_grad = config.quant.weight.optimization.use_grad
    else:
        use_grad = getattr(config.quant, opt_target).optimization.use_grad
    assert not use_grad, "not supported for now"
    if not use_grad:
        cached_grads = None
    else:
        # INFO: does not support for now
        raise NotImplementedError
        cached_grads = save_grad_data(model, block, calib_data, act_quant=False, batch_size=batch_size)  # TODO: reduce act_quant
        cached_grads = cached_grads.to(device)

    # INFO: set the quant states, set_quant_state in SaveData
    # model_quant_weight, model_quant_act = model.get_quant_state()
    # block_quant_weight, block_quant_act = block.get_quant_state()
    # model.set_quant_state(False, False)

    # INFO: setup quant_params and optimizer, use independent lr for each param group
    # DEBUG: currently block_recon only support non-softmax quant_param opt
    opt_params = []  # the param group
    param_group_names = []
    if opt_target == 'weight_and_activation':
        # INFO: should have both of the param groups
        for param_type in param_types['weight']:
            name_ = f"weight.{param_type}"
            param_group_names.append(name_)
            params_ = []
            # INFO: iter through all block modules to get all weight_quantizers
            for layer_name, layer_ in block.named_modules():
                if isinstance(layer_, QuantLayer):
                    params_ += [getattr(layer_.weight_quantizer, param_type)]
                    if layer_.split != 0:
                        params_ += [getattr(layer_.weight_quantizer_0, param_type)]
            opt_params += [{
                'params': params_,
                'lr': getattr(config.quant.weight.optimization.params, param_type).lr,
                }]
        for param_type in param_types['activation']:
            # INFO: iter through all block modules to get all weight_quantizers
            name_ = f"activation.{param_type}"
            param_group_names.append(name_)
            params_ = []
            for layer_name, layer_ in block.named_modules():
                if isinstance(layer_, QuantLayer):
                    params_ = [getattr(layer_.act_quantizer, param_type)]
                    if layer_.split != 0:
                        params_ = [getattr(layer_.act_quantizer_0, param_type)]
            # INFO: a few other layers
            opt_params += [{
                    'params': params_,
                    'lr': getattr(config.quant.activation.optimization.params, param_type).lr,
                    }]

    elif opt_target in ['weight','activation']:
        for param_type in param_types:
            if opt_target == 'weight':
                name_ = f"weight.{param_type}"
                param_group_names.append(name_)
                params_ = []
                # INFO: iter through all block modules to get all weight_quantizers
                for layer_name, layer_ in block.named_modules():
                    if isinstance(layer_, QuantLayer):
                        params_ += [getattr(layer_.weight_quantizer, param_type)]
                        if layer_.split != 0:
                            params_ += [getattr(layer_.weight_quantizer_0, param_type)]
                opt_params += [{
                    'params': params_,
                    'lr': getattr(config.quant.weight.optimization.params, param_type).lr,
                    }]
            elif opt_target == 'activation':
                # INFO: iter through all block modules to get all weight_quantizers
                name_ = f"activation.{param_type}"
                param_group_names.append(name_)
                params_ = []
                for layer_name, layer_ in block.named_modules():
                    if isinstance(layer_, QuantLayer):
                        params_ = [getattr(layer_.act_quantizer, param_type)]
                        if layer_.split != 0:
                            params_ = [getattr(layer_.act_quantizer_0, param_type)]
                # INFO: a few other layers
                opt_params += [{
                        'params': params_,
                        'lr': getattr(config.quant.activation.optimization.params, param_type).lr,
                        }]
    else:
        raise NotImplementedError

    optimizer = torch.optim.Adam(opt_params)

    if opt_target == 'weight_and_activation':
        iters = config.quant.weight.optimization.iters
        assert config.quant.weight.optimization.iters == config.quant.activation.optimization.iters
    else:
        iters = getattr(config.quant,opt_target).optimization.iters
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=0.)
    scheduler = None

    # INFO: unpack the config for loss 
    if opt_target == 'weight_and_activation':
        logging.info("When joint optimization, use weight's quant config")
        config_loss = config.quant.weight.optimization.loss
        config_loss['iters'] = config.quant.weight.optimization.iters
    else:
        config_loss = getattr(config.quant, opt_target).optimization.loss
        config_loss['iters'] = getattr(config.quant, opt_target).optimization.iters
    config_loss['iters'] = config_loss['iters']*0.9  # INFO: anneal to minimum value with 0.7 iters
    config_loss['module_type'] = 'block'
    config_loss['use_reconstruction_loss'] = any(param_type != 'alpha' for param_type in param_types)
    config_loss['use_round_loss'] = 'alpha' in param_types
    loss_func = LossFunction(block, **config_loss)

    # move to gpu device
    if opensora_batch_cache:
        sample_idxs = torch.arange(iters, device=device) % max(len(cached_inps), 1)
    else:
        sample_idxs = _build_cyclic_batch_indices(
            int(cached_inps[0].shape[0]),
            iters,
            batch_size,
            cached_inps[0].device,
        )
    initial_err = None
    last_err = None
    skipped_steps = 0
    valid_steps = 0
    block_name = getattr(block, 'module_name', block.__class__.__name__)
    log_diagnostics = _should_log_block_diagnostics(block_name)
    logger.info(
        "LWC parameter state for %s before optimization: %s",
        block_name,
        _summarize_lwc_parameter_state(block, init_value=3.0, lower_bound=None, upper_bound=None),
    )
    for i in tqdm(range(iters), desc=f"block-opt:{getattr(block, 'module_name', block.__class__.__name__)}", leave=False):
        # import time
        # t0 = time.time()
        # idx = torch.randperm(cached_inps.size(0))[:batch_size]
        idx = sample_idxs[i] if opensora_batch_cache else sample_idxs[i,:]
        cur_inp, cur_out, cur_ts, cur_grad = _prepare_block_recon_batch(
            idx,
            cached_inps,
            cached_outs,
            cached_ts,
            cached_grads,
            device,
            opensora_batch_cache,
            use_grad,
        )

        if log_diagnostics and i == 0:
            logger.info("Block diagnostic %s input: %s", block_name, _summarize_obj_stats(cur_inp))
            logger.info("Block diagnostic %s target: %s", block_name, _summarize_obj_stats(cur_out))
            logger.info("Block diagnostic %s timestep: %s", block_name, _summarize_obj_stats(cur_ts))

        optimizer.zero_grad()
        out_quant = _forward_block_with_cached_input(block, cur_inp)

        if log_diagnostics and i == 0:
            logger.info("Block diagnostic %s output: %s", block_name, _summarize_obj_stats(out_quant))

        if not torch.isfinite(out_quant).all():
            logger.warning(
                "Non-finite block output detected during reconstruction for %s; skip current batch.",
                block_name,
            )
            if log_diagnostics:
                logger.warning("Block diagnostic %s non-finite output stats: %s", block_name, _summarize_obj_stats(out_quant))
            skipped_steps += 1
            continue
        if not torch.isfinite(cur_out).all():
            logger.warning(
                "Non-finite cached FP target detected during reconstruction for %s; skip current batch.",
                block_name,
            )
            if log_diagnostics:
                logger.warning("Block diagnostic %s non-finite target stats: %s", block_name, _summarize_obj_stats(cur_out))
            skipped_steps += 1
            continue

        # t2 = time.time()
        # logger.info('infer time {}'.format(t2 - t1))

        sample_weight = _build_timestep_sample_weight(config, cur_ts, out_quant.device, block_name=block_name)
        if i == 0:
            logger.info(
                "TSLWC weighted reconstruction loss for %s first batch: %s",
                block_name,
                _summarize_timestep_sample_weight(cur_ts, sample_weight),
            )
        sample_group = cur_ts if _use_tslwc_group_timestep_loss(config) else None
        err = loss_func(
            out_quant,
            cur_out,
            cur_grad,
            sample_weight=sample_weight,
            sample_group=sample_group,
        )
        # t3 = time.time()
        # logger.info('loss time {}'.format(t3 - t2))
        # check nan
        if not torch.isfinite(err):
            logger.warning(
                "Non-finite loss detected during block reconstruction for %s; skip current batch.",
                block_name,
            )
            if log_diagnostics:
                logger.warning("Block diagnostic %s loss branch input stats: %s", block_name, _summarize_obj_stats(cur_inp))
                logger.warning("Block diagnostic %s loss branch output stats: %s", block_name, _summarize_obj_stats(out_quant))
                logger.warning("Block diagnostic %s loss branch target stats: %s", block_name, _summarize_obj_stats(cur_out))
            skipped_steps += 1
            continue
        err_value = float(err.detach().item())
        if initial_err is None:
            initial_err = err_value
        valid_steps += 1
        err.backward()
        # t4  = time.time()
        # logger.info('backward time {}'.format(t4 - t3))

        # if multi_gpu:
            # raise NotImplementedError
            # for p in opt_params:
            #     link.allreduce(p.grad)

        params_for_clip = []
        for group in optimizer.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    params_for_clip.append(param)
        if len(params_for_clip) > 0:
            torch.nn.utils.clip_grad_norm_(params_for_clip, max_norm=1.0)
        optimizer.step()
        if i == 0:
            logger.info(
                "LWC parameter state for %s after optimizer.step before clamp: %s",
                block_name,
                _summarize_lwc_parameter_state(block, init_value=3.0, lower_bound=None, upper_bound=None),
            )
        _clamp_lwc_parameters(block)
        if i == 0:
            logger.info(
                "LWC parameter state for %s after clamp: %s",
                block_name,
                _summarize_lwc_parameter_state(block, init_value=3.0, lower_bound=None, upper_bound=None),
            )
        if scheduler:
            scheduler.step()
        last_err = err_value
        del cur_inp, cur_out, cur_ts, out_quant, err

    torch.cuda.empty_cache()
    skip_ratio = float(skipped_steps) / float(max(iters, 1))

    logger.info(
        "Finished block reconstruction for %s with initial loss %.6f | final loss %.6f | valid %d/%d | skipped %.2f%%",
        getattr(block, 'module_name', block.__class__.__name__),
        -1.0 if initial_err is None else initial_err,
        -1.0 if last_err is None else last_err,
        valid_steps,
        iters,
        100.0 * skip_ratio,
    )
    logger.info(
        "LWC parameter state for %s after reconstruction final_state: %s",
        getattr(block, 'module_name', block.__class__.__name__),
        _summarize_lwc_parameter_state(block, init_value=3.0, lower_bound=None, upper_bound=None),
    )
    logger.info(
        "Block reconstruction decision for %s: use_final_state (best_snapshot_disabled=True)",
        getattr(block, 'module_name', block.__class__.__name__),
    )

    # Finish optimization, use hard rounding.
    # DEBUG: should not always use
    # layer.weight_quantizer.soft_targets = False
    # if layer.split != 0:
        # layer.weight_quantizer_0.soft_targets = False

    return None




    if not include_act_func:
        org_act_func = block.activation_function
        block.activation_function = StraightThrough()

    if not act_quant:
        pass
        # Replace weight quantizer to AdaRoundQuantizer
        # for name, module in block.named_modules():
            # if isinstance(module, QuantLayer):
                # if module.split != 0:
                        # module.weight_quantizer = WeightQuantizer(uaq=module.weight_quantizer, round_mode=round_mode,
                                                                # weight_tensor=module.org_weight.data[:, :module.split, ...])
                        # module.weight_quantizer_0 = AdaRoundQuantizer(uaq=module.weight_quantizer_0, round_mode=round_mode,
                                                                # weight_tensor=module.org_weight.data[:, module.split:, ...])
                # else:
                    # module.weight_quantizer = AdaRoundQuantizer(uaq=module.weight_quantizer, round_mode=round_mode,
                                                            # weight_tensor=module.org_weight.data)
                # module.weight_quantizer.soft_targets = True
                # if module.split != 0:
                    # module.weight_quantizer_0.soft_targets = True

        # Set up optimizer
        opt_params = []
        for name, module in block.named_modules():
            if isinstance(module, QuantLayer):
                opt_params += [module.weight_quantizer.alpha]
                if module.split != 0:
                    opt_params += [module.weight_quantizer_0.alpha]
        # optimizer = torch.optim.Adam(opt_params, lr=0.)
        optimizer = torch.optim.Adam(opt_params, lr=1.e-2)
        scheduler = None  # optimizer
    else:
        # Use UniformAffineQuantizer to learn delta
        if hasattr(block.act_quantizer, 'delta') and block.act_quantizer.delta is not None:
            opt_params = [block.act_quantizer.delta]
        else:
            opt_params = []
        
        if hasattr(block, 'attn1'):
            opt_params += [
                block.attn1.act_quantizer_q.delta,
                block.attn1.act_quantizer_k.delta,
                block.attn1.act_quantizer_v.delta,
                block.attn2.act_quantizer_q.delta,
                block.attn2.act_quantizer_k.delta,
                block.attn2.act_quantizer_v.delta]
            if block.attn1.act_quantizer_w.n_bits != 16:
                opt_params += [block.attn1.act_quantizer_w.delta]
            if block.attn2.act_quantizer_w.n_bits != 16:
                opt_params += [block.attn2.act_quantizer_w.delta]
        if hasattr(block, 'act_quantizer_q'):
            opt_params += [
                block.act_quantizer_q.delta,
                block.act_quantizer_k.delta]
        if hasattr(block, 'act_quantizer_w'):
            opt_params += [block.act_quantizer_v.delta]
            if block.act_quantizer_w.n_bits != 16:
                opt_params += [block.act_quantizer_w.delta]

        for name, module in block.named_modules():
            if isinstance(module, QuantLayer):
                if module.act_quantizer.delta is not None:
                    opt_params += [module.act_quantizer.delta]
                if module.split != 0 and module.act_quantizer_0.delta is not None:
                    opt_params += [module.act_quantizer_0.delta]

        optimizer = torch.optim.Adam(opt_params, lr=0.)
        # optimizer = torch.optim.Adam(opt_params, lr=1.e-2)
        scheduler = None
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=0.)

    loss_mode = 'none' if act_quant else 'relaxation'
    rec_loss = opt_mode

    # DEUBG_ONLY: make linear decay faster
    loss_func = LossFunction(block, round_loss=loss_mode, weight=weight, max_count=iters*0.5, rec_loss=rec_loss,
                             b_range=b_range, decay_start=0, warmup=warmup, p=p)

    # Save data before optimizing the rounding
    # cached_inps, cached_outs = save_in_out_data(
        # model, block, calib_data, asym, act_quant, batch_size, keep_gpu=False, cond=cond, is_sm=is_sm)
   # cached_inputs list of [2]: shape: [1024,320,64,64]  [1024,1280]
    sample_idxs = torch.randint(low=0,high=cached_inps[0].shape[0],size=(iters,batch_size), device=cached_inps[0].device)
    for i in range(iters):
        idx = sample_idxs[i,:]
        if isinstance(cached_inps, list):
            # 这个对应多输入
            if len(cached_inps)==2:
                # idx = torch.randperm(cached_inps[0].size(0))[:batch_size]
                cur_x = cached_inps[0][idx]
                cur_t = cached_inps[1][idx]
                cur_inp = (cur_x, cur_t)
            else:
                # 针对 QuantTransformerBlock
                cur_inp = []
                # idx = torch.randperm(cached_inps[0].size(0))[:batch_size]
                for j in range(len(cached_inps)):
                    if cached_inps[j] == None:
                        cur_inp.append(None)
                    else:
                        cur_inp.append(cached_inps[j][idx])
                cur_inp = tuple(cur_inp)
        else:
            # idx = torch.randperm(cached_inps.size(0))[:batch_size]  # 随机取样
            cur_inp = cached_inps[idx]
        cur_out = cached_outs[idx]
        cur_grad = cached_grads[idx] if opt_mode != 'mse' else None

        optimizer.zero_grad()
        if isinstance(cur_inp, tuple):
            if len(cur_inp) > 2:
                out_quant = block(cur_inp)  # 目前只针对 QuantTransformerblock，该block有多个输入，这时的输入为元组，包含了原本的所有输入
            else:
                out_quant = block(cur_inp[0], cur_inp[1])
        else:
            out_quant = block(cur_inp)

        err = loss_func(out_quant, cur_out, cur_grad)
        if torch.isnan(err):
            import ipdb; ipdb.set_trace()
        # err.backward(retain_graph=True)
        err.backward()   # DEBUG_ONLY: cancel the retain_graph
        if multi_gpu:
            raise NotImplementedError
        #     for p in opt_params:
        #         link.allreduce(p.grad)
        optimizer.step()
        if scheduler:
            scheduler.step()

    torch.cuda.empty_cache()

    # Finish optimization, use hard rounding.
    for name, module in block.named_modules():
        if isinstance(module, QuantLayer):
            module.weight_quantizer.soft_targets = False
            if module.split != 0:
                module.weight_quantizer_0.soft_targets = False

    # Reset original activation function
    if not include_act_func:
        block.activation_function = org_act_func

