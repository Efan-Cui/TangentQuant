import os
import sys
# sys.path.append(".")

import argparse, datetime, gc, yaml
import logging
import numpy as np
from tqdm import tqdm, trange
from omegaconf import OmegaConf
import torch
import shutil
from mmengine.runner import set_random_seed

from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import parse_configs
from opensora.utils.build_model import build_models
from opensora.utils.misc import to_torch_dtype

from qdiff.models.quant_model import QuantModel
from qdiff.models.quant_layer import QuantLayer
from qdiff.quantizer.base_quantizer import BaseQuantizer, WeightQuantizer, ActQuantizer
from qdiff.utils import get_quant_calib_data, save_quant_checkpoint
from qdiff.optimization.model_recon import our_model_reconstruction

logger = logging.getLogger(__name__)
# os.environ["CUDA_LAUNCH_BLOCKING"]="1"


def _has_optimization_params(optimization):
    if optimization is None:
        return False
    params = optimization.get("params", None)
    stages = optimization.get("stages", None)
    return params is not None or (stages is not None and len(stages) > 0)


def _get_stage_round_mode(stage):
    if stage.get("round_mode", None) is not None:
        return stage.round_mode
    quantizer_cfg = stage.get("quantizer", None)
    if quantizer_cfg is not None:
        return quantizer_cfg.get("round_mode", None)
    return None


def _set_weight_round_mode(qnn, round_mode):
    for module in qnn.model.modules():
        if not isinstance(module, QuantLayer):
            continue
        for weight_quantizer in _iter_layer_weight_quantizers(module):
            weight_quantizer.round_mode = round_mode
            if round_mode == "learned_hard_sigmoid":
                if not hasattr(weight_quantizer, "gamma"):
                    weight_quantizer.gamma, weight_quantizer.zeta = -0.1, 1.1
                    weight_quantizer.beta = 2 / 3
                weight_quantizer.soft_targets = True


def _iter_layer_weight_quantizers(layer):
    yield layer.weight_quantizer
    if getattr(layer, "split", 0) != 0 and hasattr(layer, "weight_quantizer_0"):
        yield layer.weight_quantizer_0


def _reshape_for_quantizer_init(x, quantizer):
    x_shape = x.shape
    if quantizer.per_group:
        if quantizer.per_group == "channel":
            if quantizer.channel_dim == 0:
                x = x.reshape([x.shape[0], -1])
            elif quantizer.channel_dim == 1:
                n_channel = x.shape[1]
                x = x.permute(1, 0, *range(2, x.dim())).reshape([n_channel, -1])
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError
    else:
        x = x.reshape(-1)
    return x, x_shape


def _init_alpha_from_delta(weight_quantizer, weight):
    assert weight_quantizer.delta is not None
    weight = weight.detach()
    delta = weight_quantizer.delta.detach()
    x, x_shape = _reshape_for_quantizer_init(weight, weight_quantizer)
    delta_shape = [1] * len(x.shape)
    delta_shape[:len(delta.shape)] = delta.shape
    delta = delta.reshape(delta_shape)
    x_floor = torch.floor(x / delta)
    rest = (x / delta) - x_floor
    alpha = -torch.log((weight_quantizer.zeta - weight_quantizer.gamma) / (rest - weight_quantizer.gamma) - 1)
    weight_quantizer.alpha = alpha.reshape(x_shape)


def _get_smooth_quant_weight_scale_for_alpha_init(layer):
    if not getattr(layer, "smooth_quant", False):
        return None

    cur_timerange_id = 0
    if hasattr(layer, "timerange"):
        cur_timestep_id = int(getattr(layer, "cur_timestep_id", 0))
        for idx, interval in enumerate(layer.timerange):
            if int(interval[0]) <= cur_timestep_id <= int(interval[1]):
                cur_timerange_id = idx
                break

    act_scale = getattr(layer.act_quantizer, "act_scale", None)
    if act_scale is None:
        raise RuntimeError(
            f"Cannot initialize AdaRound alpha for {getattr(layer, 'module_name', layer.__class__.__name__)} "
            "with SmoothQuant before activation scales are initialized."
        )

    if isinstance(layer.smooth_quant_alpha, (list, tuple)) or OmegaConf.is_list(layer.smooth_quant_alpha):
        smooth_alpha = layer.smooth_quant_alpha[cur_timerange_id]
    else:
        smooth_alpha = layer.smooth_quant_alpha

    act_scale_t = act_scale[cur_timerange_id] if hasattr(layer, "timerange") else act_scale
    weight_absmax = layer.weight.abs().max(dim=0)[0].clamp_min(1e-6)
    weight_scale = act_scale_t.pow(float(smooth_alpha)) / weight_absmax.pow(1.0 - float(smooth_alpha))
    return torch.nan_to_num(weight_scale, nan=1.0, posinf=1e4, neginf=1e-4).clamp_min(1e-5)


def _get_layer_weight_for_alpha_init(layer, use_second_split=False):
    weight = layer.weight
    weight_scale = _get_smooth_quant_weight_scale_for_alpha_init(layer)
    if weight_scale is not None:
        weight = weight * weight_scale.to(device=weight.device, dtype=weight.dtype)
    if getattr(layer, "use_lora", False) and getattr(layer, "split", 0) == 0:
        weight = weight + layer._get_lora_weight()
    weight = layer._apply_hadamard_weight_rotation(weight)
    if getattr(layer, "split", 0) != 0:
        if use_second_split:
            weight = weight[:, layer.split:, ...]
        else:
            weight = weight[:, :layer.split, ...]
    return weight


def _reinit_weight_alpha_from_delta(qnn, logger_):
    reinit_count = 0
    for module in qnn.model.modules():
        if not isinstance(module, QuantLayer):
            continue
        if module.weight_quantizer.delta is None:
            continue
        _init_alpha_from_delta(module.weight_quantizer, _get_layer_weight_for_alpha_init(module))
        reinit_count += 1
        if getattr(module, "split", 0) != 0 and hasattr(module, "weight_quantizer_0"):
            if module.weight_quantizer_0.delta is None:
                continue
            _init_alpha_from_delta(module.weight_quantizer_0, _get_layer_weight_for_alpha_init(module, use_second_split=True))
            reinit_count += 1
    logger_.info("Reinitialized alpha from tuned delta for %d weight quantizers", reinit_count)


def _copy_omegaconf_node(node):
    if node is None:
        return None
    return OmegaConf.create(OmegaConf.to_container(node, resolve=True))


def _get_timestep_weighting_cfg(loss_cfg):
    if loss_cfg is None:
        return None
    timestep_weighting = loss_cfg.get("timestep_weighting", None)
    if timestep_weighting is None or not timestep_weighting.get("enable", False):
        return None
    return timestep_weighting


def _find_timestep_weighting_cfg(optimization):
    if optimization is None:
        return None
    weighting_cfg = _get_timestep_weighting_cfg(optimization.get("loss", None))
    if weighting_cfg is not None:
        return weighting_cfg
    stages = optimization.get("stages", None)
    if stages is None:
        return None
    for stage in stages:
        weighting_cfg = _get_timestep_weighting_cfg(stage.get("loss", None))
        if weighting_cfg is not None:
            return weighting_cfg
    return None


def _batch_timesteps(timesteps):
    if timesteps.ndim == 0:
        return timesteps.reshape(1)
    return timesteps.reshape(timesteps.shape[0], -1)[:, 0]


def _per_sample_normalized_mse(pred, tgt, eps):
    if pred.shape[0] != tgt.shape[0]:
        raise ValueError(f"Expected matching batch size, got {pred.shape[0]} and {tgt.shape[0]}")
    reduce_dims = tuple(range(1, pred.ndim))
    numerator = (pred - tgt).pow(2)
    denominator = tgt.pow(2)
    if reduce_dims:
        numerator = numerator.mean(dim=reduce_dims)
        denominator = denominator.mean(dim=reduce_dims)
    return numerator / (denominator + float(eps))


@torch.no_grad()
def _compute_timestep_weight_stats(qnn, calib_data, config, weighting_cfg, logger_):
    if config.model.model_type != "opensora":
        raise NotImplementedError("Timestep-weighted AdaRound currently supports opensora calibration data")

    gamma = float(weighting_cfg.get("gamma", 0.5))
    eps = float(weighting_cfg.get("eps", 1e-8))
    use_activation_quant = bool(weighting_cfg.get("use_activation_quant", False))
    batch_size = int(weighting_cfg.get("batch_size", config.calib_data.batch_size))
    if batch_size <= 0:
        raise ValueError(f"Invalid timestep_weighting.batch_size: {batch_size}")

    calib_xs, calib_ts, calib_cs, calib_masks = calib_data
    n_batches = int(calib_xs.size(0) / batch_size)
    if n_batches == 0:
        raise ValueError("Calibration data is smaller than timestep weighting batch size")
    if n_batches * batch_size != calib_xs.size(0):
        logger_.warning(
            "Ignoring %d trailing calibration samples for timestep weighting",
            calib_xs.size(0) - n_batches * batch_size,
        )

    old_weight_quant, old_act_quant = qnn.get_quant_state()
    was_training = qnn.training
    device = qnn.device
    error_sum = {}
    error_count = {}
    qnn.eval()
    try:
        for i in trange(n_batches, desc="timestep sensitivity"):
            start = i * batch_size
            end = (i + 1) * batch_size
            xs = calib_xs[start:end].to(device)
            ts = calib_ts[start:end].to(device)
            cs = calib_cs[start:end].to(device)
            masks = calib_masks[start:end].to(device)

            qnn.set_quant_state(False, False)
            eps_fp = qnn(xs, ts, cs, mask=masks).detach()
            qnn.set_quant_state(True, use_activation_quant)
            eps_q = qnn(xs, ts, cs, mask=masks).detach()

            errors = _per_sample_normalized_mse(eps_q, eps_fp, eps).detach().cpu()
            timestep_values = _batch_timesteps(ts).detach().cpu()
            for timestep, error in zip(timestep_values.tolist(), errors.tolist()):
                timestep = int(timestep)
                error_sum[timestep] = error_sum.get(timestep, 0.0) + float(error)
                error_count[timestep] = error_count.get(timestep, 0) + 1
    finally:
        qnn.set_quant_state(old_weight_quant, old_act_quant)
        qnn.train(was_training)

    initial_error = {
        timestep: error_sum[timestep] / error_count[timestep]
        for timestep in sorted(error_sum.keys())
    }
    mean_error = float(np.mean(list(initial_error.values())))
    if mean_error <= float(eps):
        logger_.warning("Mean initial quantization error is %.6g; using unit timestep weights", mean_error)
        weights = {timestep: 1.0 for timestep in initial_error.keys()}
    else:
        raw_weights = {
            timestep: 1.0 + gamma * (error / mean_error - 1.0)
            for timestep, error in initial_error.items()
        }
        raw_mean = float(np.mean(list(raw_weights.values())))
        weights = {timestep: raw / raw_mean for timestep, raw in raw_weights.items()}

    return {
        "gamma": gamma,
        "eps": eps,
        "use_activation_quant": use_activation_quant,
        "batch_size": batch_size,
        "mean_initial_error": mean_error,
        "weights": weights,
        "timesteps": {
            timestep: {
                "initial_error": float(initial_error[timestep]),
                "weight": float(weights[timestep]),
                "count": int(error_count[timestep]),
            }
            for timestep in sorted(initial_error.keys())
        },
    }


def _prepare_timestep_weighting(qnn, calib_data, config, outpath, logger_):
    weight_optimization = config.quant.weight.get("optimization", None)
    weighting_cfg = _find_timestep_weighting_cfg(weight_optimization)
    if weighting_cfg is None:
        return

    logger_.info("Computing timestep weights for AdaRound-MSE")
    stats = _compute_timestep_weight_stats(qnn, calib_data, config, weighting_cfg, logger_)
    weight_optimization["timestep_weight_map"] = {
        str(timestep): float(weight)
        for timestep, weight in stats["weights"].items()
    }
    stats_path = os.path.join(outpath, "timestep_weight_stats.yaml")
    with open(stats_path, "w") as file:
        yaml.safe_dump(stats, file, sort_keys=True)
    logger_.info("Saved timestep weighting stats to %s", stats_path)


def _run_weight_stage(qnn, calib_data, config, stage, outpath, logger_):
    optimization = config.quant.weight.optimization
    stage_name = stage.get("name", "unnamed")
    if stage.get("params", None) is None:
        raise ValueError(f"Weight optimization stage {stage_name} must define params")

    optimization.params = _copy_omegaconf_node(stage.params)
    optimization.iters = int(stage.get("iters", optimization.get("iters")))
    optimization.loss = _copy_omegaconf_node(stage.get("loss", optimization.get("loss")))

    stage_round_mode = _get_stage_round_mode(stage)
    if stage_round_mode is not None:
        config.quant.weight.quantizer.round_mode = stage_round_mode
        _set_weight_round_mode(qnn, stage_round_mode)

    param_types = list(optimization.params.keys())
    if "alpha" in param_types:
        assert config.quant.weight.quantizer.round_mode == "learned_hard_sigmoid"
        _reinit_weight_alpha_from_delta(qnn, logger_)

    stage_opt_d = {"weight": optimization.params.keys(), "activation": None}
    logger_.info(
        "Starting weight optimization stage %s: params=%s, iters=%s, round_mode=%s",
        stage_name,
        param_types,
        optimization.iters,
        config.quant.weight.quantizer.round_mode,
    )
    qnn.replace_quant_buffer_with_parameter(stage_opt_d)
    try:
        our_model_reconstruction(qnn, qnn, calib_data, config, param_types, "weight")
    finally:
        qnn.replace_quant_parameter_with_buffers(stage_opt_d)
    logger_.info("Finished weight optimization stage %s", stage_name)
    save_quant_checkpoint(qnn, os.path.join(outpath, "ckpt.pth"), logger_=logger_)


def _run_weight_stages(qnn, calib_data, config, outpath, logger_):
    optimization = config.quant.weight.optimization
    original_params = optimization.get("params", None)
    original_iters = optimization.get("iters", None)
    original_loss = optimization.get("loss", None)
    original_round_mode = config.quant.weight.quantizer.round_mode
    final_round_mode = original_round_mode
    for stage in optimization.stages:
        stage_round_mode = _get_stage_round_mode(stage)
        if stage_round_mode is not None:
            final_round_mode = stage_round_mode

    try:
        for stage in optimization.stages:
            config.quant.weight.optimization.periodic_ckpt_path = os.path.join(outpath, "ckpt.pth")
            config.quant.weight.optimization.periodic_ckpt_interval = 100
            _run_weight_stage(qnn, calib_data, config, stage, outpath, logger_)
    finally:
        optimization.params = original_params
        if original_iters is not None:
            optimization.iters = original_iters
        if original_loss is not None:
            optimization.loss = original_loss
        config.quant.weight.quantizer.round_mode = final_round_mode
        _set_weight_round_mode(qnn, final_round_mode)


def main():

    # ======================================================
    # 1. cfg and init distributed env
    # ======================================================
    cfg = parse_configs(training=False, mode="ptq")
    print(cfg)
    PRECOMPUTE_TEXT_EMBEDS = cfg.get('precompute_text_embeds', None)

    opt = cfg
    os.makedirs(opt.outdir, exist_ok=True)
    outpath = opt.outdir

    # INFO: add bakup file and bakup cfg into logpath for debug
    if os.path.exists(os.path.join(outpath,'config.yaml')):
        os.remove(os.path.join(outpath,'config.yaml'))
    shutil.copy(opt.calib_config, os.path.join(outpath,'config.yaml'))
    shutil.copy(opt.config, os.path.join(outpath,'opensora_config.py'))
    if os.path.exists(os.path.join(outpath,'qdiff')): # if exist, overwrite
        shutil.rmtree(os.path.join(outpath,'qdiff'))
    shutil.copytree('./qdiff', os.path.join(outpath,'qdiff'))

    log_path = os.path.join(outpath, "run.log")
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        handlers=[
            logging.FileHandler(log_path, mode='w'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    config = OmegaConf.load(f"{opt.calib_config}")
    logger.info("Conducting Command: %s", " ".join(sys.argv))

    # ======================================================
    # 2. runtime variables
    # ======================================================
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda" if torch.cuda.is_available() else "cpu"
    gpus = [int(d) for d in cfg.gpu.split(",")]
    torch.cuda.set_device(gpus[0])
    
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)

    # ======================================================
    # 3. build model & load weights
    # ======================================================
    scheduler = build_module(cfg.scheduler, SCHEDULERS)
    # 3.2. build model
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        # caption_channels=text_encoder.output_dim,
        caption_channels=4096,  # DIRTY: for T5 only
        model_max_length=cfg.text_encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=False,
    )
    if PRECOMPUTE_TEXT_EMBEDS is not None:
        text_encoder = None
    else:
        text_encoder = build_module(cfg.text_encoder, MODELS, device=device)  # T5 must be fp32
        text_encoder.y_embedder = model.y_embedder  # hack for classifier-free guidance
    # 3.3. move to device & eval
    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()
    # 3.4. support for multi-resolution
    model_args = dict()
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)

    # if PRECOMPUTE_TEXT_EMBEDS:
        # del cfg.text_encoder
        # text_encoder = None
        # scheduler, model, vae, model_args, latent_size = build_models(cfg, device, dtype, enable_sequence_parallelism=False)
        # import ipdb; ipdb.set_trace()
    # else:
        # scheduler, model, text_encoder, vae, model_args, latent_size = build_models(cfg, device, dtype, enable_sequence_parallelism=False)
        # assert(config.conditional)

    # ======================================================
    # 4. build quantized model
    # ======================================================
    # TODO: only feed part of the wq_params, since it is directly used for quantizer init
    wq_params = config.quant.weight.quantizer
    aq_params = config.quant.activation.quantizer
    weight_optim_cfg = config.quant.weight.get("optimization", None)
    if weight_optim_cfg is not None:
        wq_params["use_lora"] = weight_optim_cfg.get("use_lora", weight_optim_cfg.get("optimize_lora", True))
    # use_weight_quant = False if wq_params is None else True
    # use_act_quant = False if aq_params is None else True

    if config.get('mixed_precision', False):
        wq_params['mixed_precision'] = config.mixed_precision
        # aq_params['mixed_precision'] = config.mixed_precision
    if config.get('timestep_wise', False):
        aq_params['timestep_wise'] = config.timestep_wise
        assert config.calib_data.n_steps == cfg.scheduler.num_sampling_steps, "When PTQ, the scheduler steps should equal to timesteps to record"
    if opt.get('smooth_quant_alpha', None):
        assert aq_params.smooth_quant.enable
        aq_params.smooth_quant.alpha = opt.smooth_quant_alpha
        with open(os.path.join(outpath, 'config.yaml'), 'r') as file:
            quant_config_content = yaml.safe_load(file)
        old_smooth_quant_alpha = quant_config_content['quant']['activation']['quantizer']['smooth_quant']['alpha']
        if isinstance(old_smooth_quant_alpha, list):
            new_smooth_quant_alpha = opt.smooth_quant_alpha
        else:
            new_smooth_quant_alpha = opt.smooth_quant_alpha[0]  # single value
        quant_config_content['quant']['activation']['quantizer']['smooth_quant']['alpha'] = new_smooth_quant_alpha
        with open(os.path.join(outpath, 'config.yaml'), 'w') as file:
            yaml.dump(quant_config_content, file, default_flow_style=False)
        logger.info(f"replacing the original alpha {old_smooth_quant_alpha} with the alpha {new_smooth_quant_alpha} given in --arg")

    qnn = QuantModel(
        model=model, \
        weight_quant_params=wq_params,\
        act_quant_params=aq_params,\
    )
    qnn.cuda()
    qnn.eval()
    logger.info(qnn)

    # DIRTY: set the cfg_split as the attribute of the model
    # the cfg_split is configured in `opensora/schedulers/ippdm/__init__.py`
    cfg_split = config.get('cfg_split', False)
    qnn.cfg_split = cfg_split

    if not config.quant.grad_checkpoint:
        logger.info('Not use gradient checkpointing for transformer blocks')
        qnn.set_grad_ckpt(False)

    logger.info(f"Sampling data from {config.calib_data.n_steps} timesteps for calibration")
    # INFO: feed the calib_data path through argparse also, overwrite quant config
    if hasattr(cfg,"calib_data"):
        if cfg.calib_data is not None:
            config.calib_data.path = cfg.calib_data
    calib_data_ckpt = torch.load(config.calib_data.path, map_location='cpu')
    calib_data = get_quant_calib_data(config, calib_data_ckpt, config.calib_data.n_steps, model_type=config.model.model_type, repeat_interleave=cfg.get('timestep_wise',False))
    del(calib_data_ckpt)
    gc.collect()

    # ======================================================
    # 5. prepare data for init the model
    # ======================================================
    calib_added_kwargs = {}
    if config.model.model_type == "opensora":
        calib_batch_size = config.calib_data.batch_size*2  # INFO: used to support the CFG
        logger.info(f"Calibration data shape: {calib_data[0].shape} {calib_data[1].shape} {calib_data[2].shape}")
        calib_xs, calib_ts, calib_cs, calib_masks = calib_data
        calib_added_kwargs["mask"] = calib_masks
    else:
        raise NotImplementedError

    # ======================================================
    # 6. get the quant params (training-free), using the calibration data
    # ======================================================

    # for part quantization
    if opt.part_quant:
        quant_layer_list = list(torch.load(config.part_quant_list))
        quant_layer_list = quant_layer_list[:int(len(quant_layer_list) * opt.quant_ratio)]

    if opt.part_fp:
        with open(config.part_fp_list,'r') as f:
            lines = f.readlines()
        fp_layer_list = [line.strip() for line in lines]  # strip the '\n'
        if opt.get('fp_ratio',None) is not None:
            fp_layer_list = fp_layer_list[:int(len(fp_layer_list) * opt.fp_ratio)]
        logger.info("Set the following layers as FP: {}".format(fp_layer_list))
        qnn.fp_layer_list = fp_layer_list

    with torch.no_grad():
        # --- get temp kwargs -----
        if config.model.model_type == "opensora":
            # original model takes 2*bs 'y' and bs mask
            tmp_kwargs = {"mask": calib_added_kwargs["mask"][:calib_batch_size][::2].cuda()}
        else:
            tmp_kwargs = calib_added_kwargs

        qnn.set_module_name_for_quantizer(module=qnn.model)  # add the module name as attribute for each quantizer
        # _ = qnn(calib_xs[:calib_batch_size].cuda(), calib_ts[:calib_batch_size].cuda(), calib_cs[:calib_batch_size].cuda(), **tmp_kwargs)
        
        ## for w4a8 mixpricision
        # get weight_config
        if wq_params.n_bits <= 4:
            with open(opt.time_mp_config_weight, 'r') as f:
                time_mp_config_weight = yaml.safe_load(f)
            qnn.load_bitwidth_config(model=qnn, bit_config=time_mp_config_weight, bit_type='weight')
        if opt.get('time_mp_config_act', None):
            with open(opt.time_mp_config_act, 'r') as f:
                time_mp_config_act = yaml.safe_load(f)
            qnn.load_bitwidth_config(model=qnn, bit_config=time_mp_config_act, bit_type='act')

        # for smooth quant
        if aq_params.smooth_quant.enable:
            calib_xs_save = calib_xs
            calib_ts_save = calib_ts
            calib_cs_save = calib_cs
            calib_masks_save = calib_masks
            logger.info("begin to calculate the statistic of activation for smooth quant!")
            # assert aq_params.get('dynamic',False)
            qnn.set_smooth_quant(smooth_quant=False, smooth_quant_running_stat=True) # Now we use fp16 to save the statistic of activation
            qnn.set_quant_state(False, False)
            # The following code is the same as activation quantization, to calculate the statistic
            # Need to support different timestep, calib activation respectively, we have to split the time_steps
            calib_n_samples = config.calib_data.n_samples*2
            calib_ts = calib_ts.reshape([-1,calib_n_samples])
            # INFO: when the calib_n_samples is smaller than calib data timestep size
            # e.g., 100 / 1000, the result would be [100,10] -> [990,...x10],[980,...,x10]
            calib_n_steps = calib_ts.shape[0]
            calib_xs = calib_xs.reshape([calib_n_steps,calib_n_samples]+list(calib_xs.shape[1:])) # split the 1st dim (batch) into 2
            calib_cs = calib_cs.reshape([calib_n_steps,calib_n_samples]+list(calib_cs.shape[1:]))
            # calib_masks_shape = calib_masks.shape
            calib_masks = calib_masks.reshape([calib_n_steps,calib_n_samples]+list(calib_masks.shape[1:]))

            inds = np.arange(calib_xs.shape[1])
            np.random.shuffle(inds)
            rounds = int(calib_xs.size(1) / calib_batch_size)

            for i_ts in trange(calib_n_steps):
                assert torch.all(calib_ts[i_ts,:] == calib_ts[i_ts,0])  # ts have the same timestepe_id
                # qnn.set_timestep_for_quantizer(calib_ts[i_ts,0].item())
                for i in range(rounds):
                    if config.model.model_type == "opensora":
                        _ = qnn(\
                            calib_xs[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size],:].cuda(),\
                            calib_ts[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),\
                            calib_cs[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size],:].cuda(),\
                            mask=calib_masks[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size],:].cuda(),\
                        )
                    else:
                        raise NotImplementedError

            # assert aq_params.get('dynamic',False)
            qnn.set_smooth_quant(smooth_quant=True, smooth_quant_running_stat=False) # Now we use fp16 to save the statistic of activation
            qnn.set_layer_smooth_quant(model=qnn, module_name_list=fp_layer_list, smooth_quant=False, smooth_quant_running_stat=False)
            calib_xs = calib_xs_save
            calib_ts = calib_ts_save
            calib_cs = calib_cs_save
            calib_masks = calib_masks_save

        # --- the weight quantization -----
        # enable part quantization
        if opt.part_quant:
            qnn.set_layer_quant(model=qnn, module_name_list=quant_layer_list, quant_level='per_layer', weight_quant=True, act_quant=False, prefix="")
        elif opt.part_fp:
            qnn.set_quant_state(True, False)
            qnn.set_layer_quant(model=qnn, module_name_list=fp_layer_list, quant_level='per_layer', weight_quant=False, act_quant=False, prefix="")
        else:
            qnn.set_quant_state(True, False) # enable weight quantization, disable act quantization

        # For smooth quant with multiple timerange, should save many weights
        if aq_params.smooth_quant.enable:
            if aq_params.smooth_quant.get('timerange', None) is not None:
                l_range_start = [cur_timerange[0] for cur_timerange in aq_params.smooth_quant.timerange]
                for range_start in l_range_start:
                    # run calib for each
                    _ = qnn(calib_xs[:calib_batch_size].cuda(),\
                            calib_ts[:calib_batch_size].fill_(range_start).cuda(),\
                            calib_cs[:calib_batch_size].cuda(),\
                            **tmp_kwargs
                            )

            else:
                _ = qnn(calib_xs[:calib_batch_size].cuda(), calib_ts[:calib_batch_size].cuda(), calib_cs[:calib_batch_size].cuda(), **tmp_kwargs)
        else:
            _ = qnn(calib_xs[:calib_batch_size].cuda(), calib_ts[:calib_batch_size].cuda(), calib_cs[:calib_batch_size].cuda(), **tmp_kwargs)
        logger.info("weight initialization done!")
        qnn.set_quant_init_done('weight')
        torch.cuda.empty_cache()

        # --- the activation quantization -----
        # by default, use the running_mean of calibration data to determine activation quant params
        if opt.part_quant:
            qnn.set_layer_quant(model=qnn, module_name_list=quant_layer_list, quant_level='per_layer', weight_quant=True, act_quant=True, prefix="")
        elif opt.part_fp:
            qnn.set_quant_state(True, True)
            qnn.set_layer_quant(model=qnn, module_name_list=fp_layer_list, quant_level='per_layer', weight_quant=False, act_quant=False, prefix="")
        else:
            qnn.set_quant_state(True, True) # quantize activation with fixed quantized weight
        logger.info('Running stat for activation quantization')


        if aq_params.get('dynamic',False):
            logger.info('Adopting dynamic quant params, skip calculating fixed quant params')
        else:
            if not config.get('timestep_wise', False):
                # Normal activation calibration, walk through all calib data
                inds = np.arange(calib_xs.shape[0])
                # np.random.shuffle(inds)  # ERROR: using shuffle would make it mixed
                rounds = int(calib_xs.size(0) / calib_batch_size)

                for i in trange(rounds):
                    mask_ = calib_masks[inds[i * calib_batch_size:(i + 1) * calib_batch_size]][::2].cuda()
                    if config.model.model_type == "opensora":
                        _ = qnn(calib_xs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                            calib_ts[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                            calib_cs[inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),
                            mask=mask_,  # INFO: original opensora model takes in 2*bs conds(y) and bs mask
                            # shape: [B, timestep, N_token], the mask are the same across timesteps, so using the 
                        )
                    else:
                        raise NotImplementedError
            else:
                # Need to support different timestep, calib activation respectively, we have to split the time_steps
                calib_n_samples = config.calib_data.n_samples*2
                calib_ts = calib_ts.reshape([-1,calib_n_samples])
                # INFO: when the calib_n_samples is smaller than calib data timestep size
                # e.g., 100 / 1000, the result would be [100,10] -> [990,...x10],[980,...,x10]
                calib_n_steps = calib_ts.shape[0]
                calib_xs = calib_xs.reshape([calib_n_steps,calib_n_samples]+list(calib_xs.shape[1:])) # split the 1st dim (batch) into 2
                calib_cs = calib_cs.reshape([calib_n_steps,calib_n_samples]+list(calib_cs.shape[1:]))
                calib_masks = calib_masks.reshape([calib_n_steps,calib_n_samples]+list(calib_masks.shape[1:]))

                inds = np.arange(calib_xs.shape[1])
                np.random.shuffle(inds)
                rounds = int(calib_xs.size(1) / calib_batch_size)

                for i_ts in trange(calib_n_steps):
                    assert torch.all(calib_ts[i_ts,:] == calib_ts[i_ts,0])  # ts have the same timestepe_id
                    qnn.set_timestep_for_quantizer(calib_ts[i_ts,0].item())
                    for i in range(rounds):
                        if config.model.model_type == "opensora":
                            _ = qnn(\
                                    calib_xs[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size],:].cuda(),\
                                    calib_ts[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size]].cuda(),\
                                    calib_cs[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size],:].cuda(),\
                                    mask=calib_masks[i_ts, inds[i * calib_batch_size:(i + 1) * calib_batch_size],:].cuda(),\
                            )
                        else:
                            raise NotImplementedError

                # INFO: re-fill the 1000 timesteps quant params if timestep-wise 
                if config.get('timestep_wise', False):
                    qnn.repeat_timestep_wise_quant_params(calib_ts)

        qnn.set_quant_init_done('activation')
        logger.info("activation initialization done!")
        torch.cuda.empty_cache()

    _prepare_timestep_weighting(qnn, calib_data, config, outpath, logger)

    # ----------------------- get the quant params (training opt), using the calibration data -------------------------------------
    # import ipdb; ipdb.set_trace()
    weight_optimization = _has_optimization_params(config.quant.weight.optimization)
    act_optimization = False
    if config.quant.activation.optimization is not None:
        if config.quant.activation.optimization.get("params", None) is not None:
            act_optimization = True
    use_optimization = any([weight_optimization, act_optimization])

    if opt.part_fp:
        qnn.fp_layer_list = fp_layer_list
    
    if not use_optimization:  # no need for optimization-based quantization
        pass
    else:
        # INFO: get the quant parameters
        qnn.train()  # setup the train_mode
        weight_stages = None
        if weight_optimization:
            weight_stages = config.quant.weight.optimization.get("stages", None)

        if weight_stages is not None and len(weight_stages) > 0:
            # --- the staged weight quantization (with optimization) -----
            qnn.set_quant_state(True, False)  # use FP activation
            _run_weight_stages(qnn, calib_data, config, outpath, logger)

            # --- the activation quantization (with optimization) -----
            if not act_optimization:
                logger.info("No quant parmas, skip optimizing activation quant parameters")
            else:
                logger.info("Activation quant parameter optimization is not implemented, skip it")
        else:
            opt_d = {}
            if weight_optimization:
                opt_d['weight'] = getattr(config.quant,'weight').optimization.params.keys()
            else:
                opt_d['weight'] = None
            if act_optimization:
                opt_d['activation'] = getattr(config.quant,'activation').optimization.params.keys()
            else:
                opt_d['activation'] = None
            qnn.replace_quant_buffer_with_parameter(opt_d)


            # --- the weight quantization (with optimization) -----
            if not weight_optimization:
                logger.info("No quant parmas, skip optimizing weight quant parameters")
            else:
                qnn.set_quant_state(True, False)  # use FP activation
                opt_target = 'weight'
                # --- unpack the config ----
                param_types = list(config.quant.weight.optimization.params.keys())
                if 'alpha' in param_types:
                    assert config.quant.weight.quantizer.round_mode == 'learned_hard_sigmoid'  # check adaround stat
                config.quant.weight.optimization.periodic_ckpt_path = os.path.join(outpath, "ckpt.pth")
                config.quant.weight.optimization.periodic_ckpt_interval = 100
                our_model_reconstruction(qnn,qnn,calib_data,config,param_types,opt_target)  # DEBUG_ONLY
                logger.info("Finished optimizing param {} for layer's {}, saving temporary checkpoint...".format(param_types, opt_target))
                save_quant_checkpoint(qnn, os.path.join(outpath, "ckpt.pth"), logger_=logger)

            # --- the activation quantization (with optimization) -----
            if not act_optimization:
                logger.info("No quant parmas, skip optimizing activation quant parameters")
            else:
                pass

            qnn.replace_quant_parameter_with_buffers(opt_d)  # replace back to buffer for saving



    # save the quant params
    logger.info("Saving calibrated quantized DiT model")
    save_quant_checkpoint(qnn, os.path.join(outpath, "ckpt.pth"), logger_=logger)

if __name__ == "__main__":
    main()
