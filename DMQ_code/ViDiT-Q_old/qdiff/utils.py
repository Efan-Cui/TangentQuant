import logging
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
        if num_st == 1:
            timesteps = [0]
        else:
            # Select exactly `num_st` uniformly spaced trajectory positions.
            timesteps = np.linspace(0, nsteps - 1, num=num_st, dtype=int).tolist()
        logger.info(f'Selected {len(timesteps)} steps from {nsteps} sampling steps: {timesteps}')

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
                 ):

        self.module = module
        self.module_type = module_type
        self.round_loss_type = round_loss_type
        self.reconstruction_loss_type = reconstruction_loss_type
        self.lambda_coeff = lambda_coeff
        self.loss_start = iters * warmup
        self.warmup = warmup
        self.iters = iters
        self.p = p
        self.use_reconstruction_loss = use_reconstruction_loss
        self.use_round_loss = use_round_loss

        self.temp_decay = LinearTempDecay(iters, rel_start_decay=warmup + (1 - warmup) * decay_start,
                                          start_b=b_range[0], end_b=b_range[1])
        self.count = 0

    def __call__(self, pred, tgt, grad=None, sample_weight=None, sample_group=None):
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
        if self.use_reconstruction_loss:
            if self.reconstruction_loss_type == 'mse':
                def _sample_lp_mean_chunked(pred_tensor, tgt_tensor, p_order: int, chunk_elems: int = 262144):
                    pred_flat = pred_tensor.reshape(pred_tensor.shape[0], -1)
                    tgt_flat = tgt_tensor.reshape(tgt_tensor.shape[0], -1)
                    total = None
                    for start in range(0, pred_flat.shape[1], chunk_elems):
                        end = min(start + chunk_elems, pred_flat.shape[1])
                        diff_chunk = (pred_flat[:, start:end].float() - tgt_flat[:, start:end].float()).abs().pow(p_order)
                        chunk_sum = diff_chunk.sum(dim=1)
                        total = chunk_sum if total is None else (total + chunk_sum)
                    return total / max(pred_flat.shape[1], 1)

                sample_lp = _sample_lp_mean_chunked(pred, tgt, int(self.p))
                if sample_weight is None:
                    reconstruction_loss = sample_lp.mean()
                else:
                    diff = sample_lp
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
                            reconstruction_loss = diff.mean()
                        else:
                            group_losses = torch.stack(group_losses)
                            group_weights = torch.stack(group_weights).to(dtype=group_losses.dtype)
                            group_weights = group_weights / group_weights.sum().clamp_min(1e-12)
                            reconstruction_loss = torch.sum(group_losses * group_weights)
                    else:
                        sample_weight = sample_weight / sample_weight.sum().clamp_min(1e-12)
                        reconstruction_loss = torch.sum(diff * sample_weight)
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
                    round_vals = self.module.weight_quantizer.get_soft_targets()
                    round_loss += self.lambda_coeff * (1 - ((round_vals - .5).abs() * 2).pow(b)).sum()
                elif self.module_type == 'block':
                    round_loss = 0
                    for name, module_ in self.module.named_modules():
                        if isinstance(module_, QuantLayer):
                            round_vals = module_.weight_quantizer.get_soft_targets()
                            round_loss += self.lambda_coeff * (1 - ((round_vals - .5).abs() * 2).pow(b)).sum()
            else:
                raise NotImplementedError
        else:
            round_loss = 0.

        total_loss += reconstruction_loss
        total_loss += round_loss
        if self.count % 100 == 0:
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
    elif model_type == 'pixart':
        calib_xs, calib_ts, calib_conds, calib_masks = calib_data
    elif model_type == 'opensora':
        calib_xs, calib_ts, calib_conds, calib_masks = calib_data
        calib_added_conds = {}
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

    batch_size = config.calib_data.batch_size * 2 if model_type == 'opensora' else config.calib_data.batch_size
    if model_type == 'opensora':
        batch_indices = []
        unique_timesteps = []
        seen_timesteps = set()
        for timestep in calib_ts.tolist():
            timestep = int(timestep)
            if timestep not in seen_timesteps:
                seen_timesteps.add(timestep)
                unique_timesteps.append(timestep)
        timestep_indices = []
        for timestep in unique_timesteps:
            timestep_idx = torch.nonzero(calib_ts == int(timestep), as_tuple=False).reshape(-1)
            timestep_indices.append(timestep_idx)
        use_trajectory_batches = not isinstance(layer, QuantLayer)
        if use_trajectory_batches:
            timestep_width = int(timestep_indices[0].numel()) if len(timestep_indices) > 0 else 0
            if timestep_width == 0:
                raise RuntimeError("OpenSora calibration cache has no timestep samples")
            for timestep_idx in timestep_indices[1:]:
                if int(timestep_idx.numel()) != timestep_width:
                    raise RuntimeError(
                        "OpenSora trajectory-aware batching requires each timestep to have the same number of samples, "
                        f"but got {timestep_width} and {int(timestep_idx.numel())}"
                    )
            tslwc_cfg = getattr(getattr(getattr(config, "quant", None), "weight", None), "tslwc", None)
            prompt_group_width = 1
            if tslwc_cfg is not None and "prompts_per_batch" in tslwc_cfg:
                prompt_group_width = max(int(tslwc_cfg.prompts_per_batch), 1)
            for start in range(0, timestep_width, prompt_group_width):
                cur_groups = []
                for timestep_idx in timestep_indices:
                    cur_group = timestep_idx[start:start + prompt_group_width]
                    if cur_group.numel() == 0:
                        continue
                    cur_groups.append(cur_group)
                if len(cur_groups) == 0:
                    continue
                batch_indices.append(cur_groups)
            logger.info(
                "OpenSora trajectory-aware cache batching for %s: %d timesteps x %d samples per timestep -> %d prompt-batches (prompts_per_batch=%d)",
                getattr(layer, "module_name", layer.__class__.__name__),
                len(unique_timesteps),
                timestep_width,
                len(batch_indices),
                prompt_group_width,
            )
        else:
            for timestep_idx in timestep_indices:
                for start in range(0, timestep_idx.numel(), batch_size):
                    cur_idx = timestep_idx[start:start + batch_size]
                    if cur_idx.numel() == 0:
                        continue
                    batch_indices.append(cur_idx)
        iters = len(batch_indices)
    else:
        iters = int(calib_xs.size(0) / batch_size)
    l_in_0, l_in_1, l_in, l_out = 0, 0, 0, 0
    if split_save_attn:
        num //= 2

    # INFO: iter through all the calib_data, save all input and output
    # defaults
    calib_masks_ = None
    tmp_kwargs = {}
    if model_type != 'sdxl' and model_type != 'opensora':
        calib_added_conds = {}
    cached_ts = []

    def _concat_hook_inputs(input_list, ts_list):
        first_inp = input_list[0]
        if isinstance(first_inp, tuple):
            if model_type == 'opensora' and len(first_inp) >= 5:
                merged = []
                # STDiT block forward signature:
                # forward(self, x, y, t, mask=None, tpe=None, set_ipdb=False)
                # x: [B, TS, C] -> concat on dim 0
                merged.append(torch.cat([inp[0] for inp in input_list], dim=0))
                # y: [1, total_tokens, C] -> concat prompt tokens on dim 1
                if torch.is_tensor(first_inp[1]):
                    merged.append(torch.cat([inp[1] for inp in input_list], dim=1))
                else:
                    merged.append(first_inp[1])
                # t: [B, 6C] -> concat on dim 0
                if torch.is_tensor(first_inp[2]):
                    merged.append(torch.cat([inp[2] for inp in input_list], dim=0))
                else:
                    merged.append(first_inp[2])
                # mask / y_lens: list-like per sample -> extend
                if len(first_inp) > 3:
                    if isinstance(first_inp[3], list):
                        merged_mask = []
                        for inp in input_list:
                            merged_mask.extend(inp[3])
                        merged.append(merged_mask)
                    elif torch.is_tensor(first_inp[3]):
                        merged.append(torch.cat([inp[3] for inp in input_list], dim=0))
                    else:
                        merged.append(first_inp[3])
                # tpe: shared temporal embedding -> keep first
                if len(first_inp) > 4:
                    merged.append(first_inp[4])
                # any remaining args are shared flags -> keep first
                for item_idx in range(5, len(first_inp)):
                    merged.append(first_inp[item_idx])
                return tuple(merged)

            merged = []
            batch_sizes = [int(ts.reshape(-1).shape[0]) for ts in ts_list]
            for item_idx in range(len(first_inp)):
                first_item = first_inp[item_idx]
                if torch.is_tensor(first_item):
                    should_concat = (
                        first_item.dim() > 0
                        and all(
                            torch.is_tensor(inp[item_idx])
                            and inp[item_idx].dim() > 0
                            and int(inp[item_idx].shape[0]) == batch_sizes[list_idx]
                            for list_idx, inp in enumerate(input_list)
                        )
                    )
                    if should_concat:
                        merged.append(torch.cat([inp[item_idx] for inp in input_list], dim=0))
                    else:
                        merged.append(first_item)
                else:
                    merged.append(first_item)
            return tuple(merged)
        return torch.cat(input_list, dim=0)

    for i in trange(iters):
        if model_type == 'opensora':
            cur_idx = batch_indices[i]
            if isinstance(cur_idx, list):
                cur_inp_parts = []
                cur_out_parts = []
                cur_ts_parts = []
                for cur_sub_idx in cur_idx:
                    sub_x = calib_xs[cur_sub_idx].to(device)
                    sub_ts = calib_ts[cur_sub_idx].to(device)
                    sub_conds = calib_conds[cur_sub_idx].to(device)
                    sub_masks = calib_masks[cur_sub_idx][::2].to(device)
                    sub_inp, sub_out = get_in_out(
                        sub_x,
                        sub_ts,
                        sub_conds,
                        calib_added_conds,
                        sub_masks,
                    )
                    cur_inp_parts.append(sub_inp)
                    cur_out_parts.append(sub_out)
                    cur_ts_parts.append(sub_ts)
                cur_inp = _concat_hook_inputs(cur_inp_parts, cur_ts_parts)
                cur_out = torch.cat(cur_out_parts, dim=0)
                cur_ts = torch.cat(cur_ts_parts, dim=0)
                calib_masks_ = None
            else:
                cur_x = calib_xs[cur_idx].to(device)
                cur_ts = calib_ts[cur_idx].to(device)
                cur_conds = calib_conds[cur_idx].to(device)
                calib_masks_ = calib_masks[cur_idx][::2].to(device)
        else:
            cur_idx = slice(i * batch_size, (i + 1) * batch_size)
            cur_x = calib_xs[cur_idx].to(device)
            cur_ts = calib_ts[cur_idx].to(device)
            cur_conds = calib_conds[cur_idx].to(device)

        if model_type == 'sdxl':
            calib_added_conds["text_embeds"] = calib_added_text_embeds[cur_idx].to(device)
            calib_added_conds["time_ids"] = calib_added_time_ids[cur_idx].to(device)
        elif model_type == 'pixart':
            calib_masks_ = calib_masks[cur_idx].to(device)
            tmp_kwargs = {
                'fcf': 4.5,
                'data_info': {
                    'img_hw': torch.tensor([[1024., 1024.]], device=device),
                    'aspect_ratio': torch.tensor([[1.]], device=device)
                }
            }
        else:
            pass

        if not (model_type == 'opensora' and isinstance(cur_idx, list)):
            cur_inp, cur_out = get_in_out(
                cur_x,
                cur_ts,
                cur_conds,
                calib_added_conds,
                calib_masks_,
            )
        cached_ts.append(cur_ts.cpu())
        if isinstance(cur_inp, tuple):
            if(len(cur_inp)>2):
                cur_inp = list(cur_inp)
                for i in range(len(cur_inp)):
                    if torch.is_tensor(cur_inp[i]):
                        cur_inp[i] = cur_inp[i].cpu()
                    elif isinstance(cur_inp[i], list):
                        try:
                            cur_inp[i] = torch.tensor(cur_inp[i])
                        except Exception:
                            pass
                    elif cur_inp[i] is None:
                        cur_inp[i] = None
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

    if not split_save_attn:
        if isinstance(cached_batches[0][0], tuple):
            # if input_type in tuple, QuantTransformerBlock
            if len(cached_batches[0][0]) > 2:
                if model_type == 'opensora':
                    cached_inps = [x[0] for x in cached_batches]
                    cached_outs = [x[1] for x in cached_batches]
                else:
                    cached_inps = []
                    for i in range(len(cached_batches[0][0])):
                        first_item = cached_batches[0][0][i]
                        if first_item == None:
                            cached_inps.append(None)
                        elif torch.is_tensor(first_item):
                            cached_inps.append(torch.cat([x[0][i] for x in cached_batches]))  # difference
                        else:
                            cached_inps.append(first_item)
                    cached_outs = torch.cat([x[1] for x in cached_batches])
            else:
                cached_inps = [
                    torch.cat([x[0][0] for x in cached_batches]),
                    torch.cat([x[0][1] for x in cached_batches])
                ]
                cached_outs = torch.cat([x[1] for x in cached_batches])
        else:
            cached_inps = torch.cat([x[0] for x in cached_batches])
            cached_outs = torch.cat([x[1] for x in cached_batches])
    if model_type == 'opensora' and isinstance(cached_outs, list):
        pass
    else:
        cached_ts = torch.cat(cached_ts)

    if isinstance(cached_inps, list):
        if model_type == 'opensora' and len(cached_inps) > 0 and isinstance(cached_inps[0], tuple):
            logger.info(f"in batches: {len(cached_inps)}")
        else:
            for i in range(len(cached_inps)):
                logger.info(f"in {i} shape: {cached_inps[i].shape}") if cached_inps[i] is not None else logger.info(f"in {i} : None") 
    else:
        logger.info(f"in shape: {cached_inps.shape}")
    if isinstance(cached_outs, list):
        logger.info(f"out batches: {len(cached_outs)}")
    else:
        logger.info(f"out shape: {cached_outs.shape}")
    torch.cuda.empty_cache()

    # INFO: move data to gpu, why does it need to move to cpu at first?
    if model_type == 'opensora' and isinstance(cached_inps, list) and len(cached_inps) > 0 and isinstance(cached_inps[0], tuple):
        pass
    elif isinstance(cached_inps, list):
        for i in range(len(cached_inps)):
            if cached_inps[i] is not None:
                cached_inps[i] = cached_inps[i].to(device)
    else:
        cached_inps = cached_inps.to(device)
    if isinstance(cached_outs, list):
        pass
    else:
        cached_outs = cached_outs.to(device)
    if isinstance(cached_ts, list):
        pass
    else:
        cached_ts = cached_ts.to(device)

    return cached_inps, cached_outs, cached_ts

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


class MultiDataSaverHook:
    """
    Forward hook that stores the input/output of multiple layers during one model pass.
    """
    def __init__(self, store_input=False, store_output=False, stop_layer=None):
        self.store_input = store_input
        self.store_output = store_output
        self.stop_layer = stop_layer
        self.input_store = {}
        self.output_store = {}

    def __call__(self, module, input_batch, output_batch):
        if self.store_input:
            self.input_store[module] = input_batch
        if self.store_output:
            self.output_store[module] = output_batch
        if self.stop_layer is not None and module is self.stop_layer:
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
        if hasattr(self.layer, "get_quant_state"):
            layer_quant_weight, layer_quant_act = self.layer.get_quant_state()
        else:
            layer_quant_weight, layer_quant_act = None, None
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
        if hasattr(self.layer, "set_quant_state") and layer_quant_weight is not None and layer_quant_act is not None:
            self.layer.set_quant_state(layer_quant_weight, layer_quant_act)
        self.model.train()

        if len(self.data_saver.input_store) > 2:
            input_tuple = []
            for input_item in self.data_saver.input_store:
                if torch.is_tensor(input_item):
                    input_tuple.append(input_item.detach())
                else:
                    input_tuple.append(input_item)
            return tuple(input_tuple), self.data_saver.output_store.detach()
        elif len(self.data_saver.input_store) > 1 and len(self.data_saver.input_store) < 7 and torch.is_tensor(self.data_saver.input_store[1]):
            return (self.data_saver.input_store[0].detach(),
                self.data_saver.input_store[1].detach()), self.data_saver.output_store.detach()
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


def _detach_hook_input(input_store):
    if len(input_store) > 2:
        input_tuple = []
        for input_item in input_store:
            if torch.is_tensor(input_item):
                input_tuple.append(input_item.detach())
            else:
                input_tuple.append(input_item)
        return tuple(input_tuple)
    elif len(input_store) > 1 and len(input_store) < 7 and torch.is_tensor(input_store[1]):
        return (input_store[0].detach(), input_store[1].detach())
    elif len(input_store) == 7:
        input_tuple = []
        for input_item in input_store:
            if input_item is None:
                input_tuple.append(input_item)
            else:
                input_tuple.append(input_item.detach())
        return tuple(input_tuple)
    else:
        return input_store[0].detach()


def _detach_hook_output(output_store):
    if torch.is_tensor(output_store):
        return output_store.detach()
    if isinstance(output_store, tuple):
        return tuple(item.detach() if torch.is_tensor(item) else item for item in output_store)
    return output_store


def _to_cpu_cached_obj(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, list):
        result = []
        for item in obj:
            if torch.is_tensor(item):
                result.append(item.detach().cpu())
            else:
                result.append(item)
        return result
    if isinstance(obj, tuple):
        return tuple(_to_cpu_cached_obj(item) for item in obj)
    return obj


def _move_cached_obj_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, list):
        return [_move_cached_obj_to_device(item, device) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_move_cached_obj_to_device(item, device) for item in obj)
    return obj


def _forward_module_with_cached_input(module, cur_inp):
    if isinstance(cur_inp, tuple):
        if len(cur_inp) > 2:
            block_inputs = []
            for item in cur_inp:
                if torch.is_tensor(item) and item.dtype in (torch.int32, torch.int64) and item.dim() == 1:
                    block_inputs.append(item.tolist())
                else:
                    block_inputs.append(item)
            return module(*block_inputs)
        return module(cur_inp[0], cur_inp[1])
    return module(cur_inp)


def _capture_subtree_quant_state(module):
    state = {}
    for child in module.modules():
        if isinstance(child, (QuantLayer, BaseQuantBlock)):
            state[child] = child.get_quant_state()
    return state


def _restore_subtree_quant_state(module, state):
    for child, quant_state in state.items():
        child.set_quant_state(*quant_state)


def _set_subtree_quant_state(module, weight_quant: bool, act_quant: bool):
    for child in module.modules():
        if isinstance(child, (QuantLayer, BaseQuantBlock)):
            child.set_quant_state(weight_quant, act_quant)


class GetModuleInputPair:
    """
    Capture a module's FP input and quantized input with two model forwards.
    """
    def __init__(self, model: QuantModel, module, model_type='opensora'):
        self.model = model
        self.module = module
        self.model_type = model_type

    def _run(self, x, timesteps, context=None, added_conds=None, mask=None, weight_quant=False, act_quant=False):
        saver = DataSaverHook(store_input=True, store_output=False, stop_forward=True)
        handle = self.module.register_forward_hook(saver)
        try:
            self.model.set_quant_state(weight_quant, act_quant)
            with torch.no_grad():
                if self.model_type == 'opensora':
                    _ = self.model(x, timesteps, context, mask=mask)
                else:
                    _ = self.model(x, timesteps, context, added_cond_kwargs=added_conds, mask=mask)
        except StopForwardException:
            pass
        finally:
            handle.remove()
        return _detach_hook_input(saver.input_store)

    def __call__(self, x, timesteps, context=None, added_conds=None, mask=None):
        self.model.eval()
        model_quant_weight, model_quant_act = self.model.get_quant_state()
        try:
            fp_input = self._run(x, timesteps, context, added_conds, mask, weight_quant=False, act_quant=False)
            quant_input = self._run(
                x,
                timesteps,
                context,
                added_conds,
                mask,
                weight_quant=model_quant_weight,
                act_quant=model_quant_act,
            )
        finally:
            self.model.set_quant_state(model_quant_weight, model_quant_act)
            self.model.train()
        return fp_input, quant_input


def save_block_input_data(model: QuantModel, block, calib_data: torch.Tensor, config, model_type='opensora'):
    """
    Cache FP/quantized inputs at a block boundary for OpenSora.
    The cache stays on CPU to bound GPU memory.
    """
    if model_type != 'opensora':
        raise NotImplementedError("save_block_input_data currently only supports opensora")

    device = next(model.parameters()).device
    get_inputs = GetModuleInputPair(model, block, model_type=model_type)
    calib_xs, calib_ts, calib_conds, calib_masks = calib_data
    batch_size = config.calib_data.batch_size * 2
    batch_indices = []
    unique_timesteps = []
    seen_timesteps = set()
    for timestep in calib_ts.tolist():
        timestep = int(timestep)
        if timestep not in seen_timesteps:
            seen_timesteps.add(timestep)
            unique_timesteps.append(timestep)
    for timestep in unique_timesteps:
        timestep_idx = torch.nonzero(calib_ts == int(timestep), as_tuple=False).reshape(-1)
        for start in range(0, timestep_idx.numel(), batch_size):
            cur_idx = timestep_idx[start:start + batch_size]
            if cur_idx.numel() > 0:
                batch_indices.append(cur_idx)

    cached_batches = []
    for batch_idx in trange(len(batch_indices)):
        cur_idx = batch_indices[batch_idx]
        cur_x = calib_xs[cur_idx].to(device)
        cur_ts = calib_ts[cur_idx].to(device)
        cur_conds = calib_conds[cur_idx].to(device)
        cur_masks = calib_masks[cur_idx][::2].to(device)
        fp_inp, quant_inp = get_inputs(cur_x, cur_ts, cur_conds, {}, cur_masks)
        cached_batches.append(
            {
                "fp_inp": _to_cpu_cached_obj(fp_inp),
                "quant_inp": _to_cpu_cached_obj(quant_inp),
                "ts": cur_ts.detach().cpu(),
            }
        )
    return cached_batches


class GetLayerInOutFromBlock:
    """
    Replay a block from cached block inputs and capture one target layer.
    """
    def __init__(self, block, layer):
        self.block = block
        self.layer = layer

    def __call__(self, fp_block_inp, quant_block_inp):
        block_quant_state = _capture_subtree_quant_state(self.block)

        fp_hook = DataSaverHook(store_input=False, store_output=True, stop_forward=True)
        handle_fp = self.layer.register_forward_hook(fp_hook)
        try:
            _set_subtree_quant_state(self.block, False, False)
            with torch.no_grad():
                _ = _forward_module_with_cached_input(self.block, fp_block_inp)
        except StopForwardException:
            pass
        finally:
            handle_fp.remove()

        quant_hook = DataSaverHook(store_input=True, store_output=False, stop_forward=True)
        handle_q = self.layer.register_forward_hook(quant_hook)
        try:
            _restore_subtree_quant_state(self.block, block_quant_state)
            with torch.no_grad():
                _ = _forward_module_with_cached_input(self.block, quant_block_inp)
        except StopForwardException:
            pass
        finally:
            handle_q.remove()
            _restore_subtree_quant_state(self.block, block_quant_state)

        return _detach_hook_input(quant_hook.input_store), _detach_hook_output(fp_hook.output_store)


def get_layer_in_out_from_block_cache_batch(block, layer, block_cached_batch, device):
    """
    Replay one cached block batch and capture a single target layer on demand.
    Used for cheap initial-loss probing before materializing the full layer cache.
    """
    get_in_out = GetLayerInOutFromBlock(block, layer)
    fp_block_inp = _move_cached_obj_to_device(block_cached_batch["fp_inp"], device)
    quant_block_inp = _move_cached_obj_to_device(block_cached_batch["quant_inp"], device)
    cur_inp, cur_out = get_in_out(fp_block_inp, quant_block_inp)
    cur_ts = block_cached_batch["ts"].to(device)
    return cur_inp, cur_out, cur_ts


class GetLayersInOutFromBlock:
    """
    Replay a block from cached block inputs and capture multiple target layers.
    """
    def __init__(self, block, layers):
        self.block = block
        self.layers = list(layers)

    def __call__(self, fp_block_inp, quant_block_inp):
        if len(self.layers) == 0:
            return {}

        block_quant_state = _capture_subtree_quant_state(self.block)

        fp_hook = MultiDataSaverHook(store_input=False, store_output=True)
        fp_handles = [layer.register_forward_hook(fp_hook) for layer in self.layers]
        try:
            _set_subtree_quant_state(self.block, False, False)
            with torch.no_grad():
                _ = _forward_module_with_cached_input(self.block, fp_block_inp)
        finally:
            for handle in fp_handles:
                handle.remove()

        quant_hook = MultiDataSaverHook(store_input=True, store_output=False)
        quant_handles = [layer.register_forward_hook(quant_hook) for layer in self.layers]
        try:
            _restore_subtree_quant_state(self.block, block_quant_state)
            with torch.no_grad():
                _ = _forward_module_with_cached_input(self.block, quant_block_inp)
        finally:
            for handle in quant_handles:
                handle.remove()
            _restore_subtree_quant_state(self.block, block_quant_state)

        result = {}
        for layer in self.layers:
            fp_out = fp_hook.output_store.get(layer, None)
            quant_in = quant_hook.input_store.get(layer, None)
            if fp_out is None or quant_in is None:
                continue
            result[layer] = (
                _detach_hook_input(quant_in),
                _detach_hook_output(fp_out),
            )
        return result


def save_in_out_data_from_block_cache(block, layer, block_cached_batches, device):
    """
    Build a single layer's cache by replaying only inside one block.
    """
    get_in_out = GetLayerInOutFromBlock(block, layer)
    cached_batches = []
    cached_ts = []
    for batch in block_cached_batches:
        fp_block_inp = _move_cached_obj_to_device(batch["fp_inp"], device)
        quant_block_inp = _move_cached_obj_to_device(batch["quant_inp"], device)
        cur_inp, cur_out = get_in_out(fp_block_inp, quant_block_inp)
        cached_batches.append((_to_cpu_cached_obj(cur_inp), _to_cpu_cached_obj(cur_out)))
        cached_ts.append(batch["ts"])

    if isinstance(cached_batches[0][0], tuple):
        if len(cached_batches[0][0]) > 2:
            cached_inps = []
            for item_idx in range(len(cached_batches[0][0])):
                first_item = cached_batches[0][0][item_idx]
                if first_item is None:
                    cached_inps.append(None)
                elif torch.is_tensor(first_item):
                    cached_inps.append(torch.cat([x[0][item_idx] for x in cached_batches]))
                else:
                    cached_inps.append(first_item)
            cached_outs = torch.cat([x[1] for x in cached_batches])
        else:
            cached_inps = [
                torch.cat([x[0][0] for x in cached_batches]),
                torch.cat([x[0][1] for x in cached_batches]),
            ]
            cached_outs = torch.cat([x[1] for x in cached_batches])
    else:
        cached_inps = torch.cat([x[0] for x in cached_batches])
        cached_outs = torch.cat([x[1] for x in cached_batches])
    cached_ts = torch.cat(cached_ts)

    return cached_inps, cached_outs, cached_ts


def save_in_out_data_from_block_cache_multi(block, layers, block_cached_batches, device):
    """
    Build multiple sibling layers' caches by replaying only inside one block.
    The shared cache stays on CPU so only the active target layer is moved to GPU.
    """
    if len(layers) == 0:
        return {}

    get_in_out = GetLayersInOutFromBlock(block, layers)
    cached_by_layer = {
        layer: {"batches": [], "ts": []}
        for layer in layers
    }

    for batch in block_cached_batches:
        fp_block_inp = _move_cached_obj_to_device(batch["fp_inp"], device)
        quant_block_inp = _move_cached_obj_to_device(batch["quant_inp"], device)
        layer_results = get_in_out(fp_block_inp, quant_block_inp)
        for layer, (cur_inp, cur_out) in layer_results.items():
            cached_by_layer[layer]["batches"].append(
                (_to_cpu_cached_obj(cur_inp), _to_cpu_cached_obj(cur_out))
            )
            cached_by_layer[layer]["ts"].append(batch["ts"])

    result = {}
    for layer in layers:
        layer_batches = cached_by_layer[layer]["batches"]
        if len(layer_batches) == 0:
            continue
        if isinstance(layer_batches[0][0], tuple):
            if len(layer_batches[0][0]) > 2:
                cached_inps = []
                for item_idx in range(len(layer_batches[0][0])):
                    first_item = layer_batches[0][0][item_idx]
                    if first_item is None:
                        cached_inps.append(None)
                    elif torch.is_tensor(first_item):
                        cached_inps.append(torch.cat([x[0][item_idx] for x in layer_batches]))
                    else:
                        cached_inps.append(first_item)
                cached_outs = torch.cat([x[1] for x in layer_batches])
            else:
                cached_inps = [
                    torch.cat([x[0][0] for x in layer_batches]),
                    torch.cat([x[0][1] for x in layer_batches]),
                ]
                cached_outs = torch.cat([x[1] for x in layer_batches])
        else:
            cached_inps = torch.cat([x[0] for x in layer_batches])
            cached_outs = torch.cat([x[1] for x in layer_batches])
        cached_ts = torch.cat(cached_by_layer[layer]["ts"])
        result[layer] = (cached_inps, cached_outs, cached_ts)
    return result


class GetLayersInOut:
    def __init__(
        self,
        model: QuantModel,
        layers,
        model_type='sd',
        previous_layer_quantized=False,
    ):
        self.model = model
        self.layers = list(layers)
        self.previous_layer_quantized = previous_layer_quantized
        self.model_type = model_type

    def __call__(self, x, timesteps, context=None, added_conds=None, mask=None):
        if len(self.layers) == 0:
            return {}

        self.model.eval()
        model_quant_weight, model_quant_act = self.model.get_quant_state()
        layer_quant_states = {}
        for layer in self.layers:
            if hasattr(layer, "get_quant_state"):
                layer_quant_states[layer] = layer.get_quant_state()

        def _run_with_hooks(store_input, store_output):
            stop_layer = self.layers[-1]
            hook = MultiDataSaverHook(
                store_input=store_input,
                store_output=store_output,
                stop_layer=stop_layer,
            )
            handles = [layer.register_forward_hook(hook) for layer in self.layers]
            try:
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
            finally:
                for handle in handles:
                    handle.remove()
            return hook

        with torch.no_grad():
            self.model.set_quant_state(False, False)
            fp_hook = _run_with_hooks(store_input=False, store_output=True)

            if self.previous_layer_quantized:
                self.model.set_quant_state(model_quant_weight, model_quant_act)
                quant_hook = _run_with_hooks(store_input=True, store_output=False)
            else:
                quant_hook = None

        self.model.set_quant_state(model_quant_weight, model_quant_act)
        for layer, quant_state in layer_quant_states.items():
            if hasattr(layer, "set_quant_state"):
                layer.set_quant_state(*quant_state)
        self.model.train()

        result = {}
        for layer in self.layers:
            fp_out = fp_hook.output_store.get(layer, None)
            if fp_out is None:
                continue
            if quant_hook is not None:
                quant_in = quant_hook.input_store.get(layer, None)
            else:
                quant_in = None
            if quant_in is None:
                quant_in = fp_hook.input_store.get(layer, None)
            if quant_in is None:
                continue
            result[layer] = (
                _detach_hook_input(quant_in),
                _detach_hook_output(fp_out),
            )
        return result


def save_in_out_data_multi(model: QuantModel, layers, calib_data: torch.Tensor, config, model_type='opensora'):
    """
    Save input/output calibration cache for multiple layers in one model sweep.
    Intended for sibling OpenSora attention layers to avoid repeated full-model forwards.
    """
    if model_type != 'opensora':
        raise NotImplementedError("save_in_out_data_multi currently only supports opensora")
    if len(layers) == 0:
        return {}

    device = next(model.parameters()).device
    get_in_out = GetLayersInOut(model, layers, model_type=model_type, previous_layer_quantized=True)
    cached_by_layer = {
        layer: {"batches": [], "ts": []}
        for layer in layers
    }
    torch.cuda.empty_cache()

    calib_xs, calib_ts, calib_conds, calib_masks = calib_data
    batch_size = config.calib_data.batch_size * 2
    batch_indices = []
    unique_timesteps = []
    seen_timesteps = set()
    for timestep in calib_ts.tolist():
        timestep = int(timestep)
        if timestep not in seen_timesteps:
            seen_timesteps.add(timestep)
            unique_timesteps.append(timestep)
    timestep_indices = []
    for timestep in unique_timesteps:
        timestep_idx = torch.nonzero(calib_ts == int(timestep), as_tuple=False).reshape(-1)
        timestep_indices.append(timestep_idx)
    for timestep_idx in timestep_indices:
        for start in range(0, timestep_idx.numel(), batch_size):
            cur_idx = timestep_idx[start:start + batch_size]
            if cur_idx.numel() == 0:
                continue
            batch_indices.append(cur_idx)

    for cur_idx in trange(len(batch_indices)):
        batch_idx = batch_indices[cur_idx]
        cur_x = calib_xs[batch_idx].to(device)
        cur_ts = calib_ts[batch_idx].to(device)
        cur_conds = calib_conds[batch_idx].to(device)
        cur_masks = calib_masks[batch_idx][::2].to(device)
        layer_results = get_in_out(
            cur_x,
            cur_ts,
            cur_conds,
            {},
            cur_masks,
        )
        for layer, (cur_inp, cur_out) in layer_results.items():
            if isinstance(cur_inp, tuple):
                cur_inp_cpu = []
                for item in cur_inp:
                    if torch.is_tensor(item):
                        cur_inp_cpu.append(item.cpu())
                    elif isinstance(item, list):
                        try:
                            cur_inp_cpu.append(torch.tensor(item))
                        except Exception:
                            cur_inp_cpu.append(item)
                    else:
                        cur_inp_cpu.append(item)
                cur_inp_cpu = tuple(cur_inp_cpu)
            else:
                cur_inp_cpu = cur_inp.cpu()
            cached_by_layer[layer]["batches"].append((cur_inp_cpu, cur_out.cpu()))
            cached_by_layer[layer]["ts"].append(cur_ts.cpu())

    result = {}
    for layer in layers:
        layer_batches = cached_by_layer[layer]["batches"]
        if len(layer_batches) == 0:
            continue
        if isinstance(layer_batches[0][0], tuple):
            if len(layer_batches[0][0]) > 2:
                cached_inps = []
                for item_idx in range(len(layer_batches[0][0])):
                    first_item = layer_batches[0][0][item_idx]
                    if first_item is None:
                        cached_inps.append(None)
                    elif torch.is_tensor(first_item):
                        cached_inps.append(torch.cat([x[0][item_idx] for x in layer_batches]))
                    else:
                        cached_inps.append(first_item)
                cached_outs = torch.cat([x[1] for x in layer_batches])
            else:
                cached_inps = [
                    torch.cat([x[0][0] for x in layer_batches]),
                    torch.cat([x[0][1] for x in layer_batches]),
                ]
                cached_outs = torch.cat([x[1] for x in layer_batches])
        else:
            cached_inps = torch.cat([x[0] for x in layer_batches])
            cached_outs = torch.cat([x[1] for x in layer_batches])
        cached_ts = torch.cat(cached_by_layer[layer]["ts"])

        # Shared multi-layer cache is intentionally kept on CPU.
        # Each target layer will move only its own cache to GPU on demand.
        result[layer] = (cached_inps, cached_outs, cached_ts)
    return result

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
