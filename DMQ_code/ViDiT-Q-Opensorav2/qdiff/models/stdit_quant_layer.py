import logging
import torch
from qdiff.quantizer.base_quantizer import WeightQuantizer, ActQuantizer, StraightThrough
from qdiff.models.quant_layer import QuantLayer, find_interval
from omegaconf import ListConfig

logger = logging.getLogger(__name__)

'''
Utility QuantLayers for STDiT temporal/spatial attn layer linears
'''

class QuantSpatialAttnLinear(QuantLayer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, input: torch.Tensor, scale: float = 1.0, split: int = 0):
        # check the n_spatial/temporal_token num in act_quant_config is True
        BS = input.shape[0]//self.act_quant_params['n_temporal_token']
        T = self.act_quant_params['n_temporal_token']
        S = self.act_quant_params['n_spatial_token']
        C = input.shape[2]
        assert input.shape[1] == S

        if self.smooth_quant and not self.f_sqr:
            cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if isinstance(self.smooth_quant_alpha, (list, ListConfig)):
                alpha = self.smooth_quant_alpha[cur_timerange_id]
            else:
                alpha = self.smooth_quant_alpha

            scale_type = str(self.channel_wise_scale_type)
            if scale_type in ("dynamic", "dynamic_act_max"):
                channel_wise_scale = input.abs().max(dim=-2)[0].pow(alpha).mean(dim=0, keepdim=True) / self.weight.abs().max(dim=0)[0].pow(1 - alpha)
            elif "momentum" in scale_type:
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
            if not hasattr(self, 'timerange'):
                cur_timerange_id = 0
            else:
                cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if getattr(self, "smooth_quant_running_stat", False) and hasattr(self, "channel_wise_scale_type") and "momentum" in str(self.channel_wise_scale_type):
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
            fat_dynamic_bit_v3_input, fat_dynamic_bit_v3_bits = self._apply_fat_dynamic_bit_v3_transform(input)
            if fat_dynamic_bit_v3_input is not None:
                input = fat_dynamic_bit_v3_input
        star_q_plan = None if self.meg_bs else self._build_star_q_plan(input.reshape([BS, T * S, C]))
        self._record_pre_quant_input(input.reshape([BS, T * S, C]))

        if not self.disable_act_quant and self.act_quant and star_q_plan is None:
            if self.f_sqr:
                f_sqr_input = self._apply_f_sqr_quant(input.reshape([BS, T * S, C]))
                if f_sqr_input is not None:
                    input = f_sqr_input.reshape([BS * T, S, C])
                else:
                    input = input.reshape([BS,T*S,C])
                    input = self.apply_tokenwise_clipping(input)
                    input = self.act_quantizer(input)
                    self._record_post_quant_input(input)
                    input = input.reshape([BS*T,S,C])
            else:
                input_reshaped = input.reshape([BS,T*S,C])
                meg_bs_input = self._apply_meg_bs_activation_quant(input_reshaped)
                if meg_bs_input is not None:
                    input = meg_bs_input.reshape([BS*T,S,C])
                else:
                    sqqua_input = self._apply_sqqua_rotation(input)
                    if sqqua_input is not None:
                        input = sqqua_input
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
                                zc_str_input = self._apply_zc_str(input_reshaped)
                                if zc_str_input is not None:
                                    input = zc_str_input.reshape([BS*T,S,C])
                                else:
                                    sq_redit_input = self._apply_sq_redit_q(input)
                                    if sq_redit_input is not None:
                                        input = sq_redit_input
                                    else:
                                        ptar_q_input = self._apply_ptar_q(input_reshaped)
                                        if ptar_q_input is not None:
                                            input = ptar_q_input.reshape([BS*T,S,C])
                                        else:
                                            input = input_reshaped
                                            input = self.act_quantizer(input)
                                            self._record_post_quant_input(input)
                                            input = input.reshape([BS*T,S,C])

        if self.weight_quant:
            weight_scale = self._weight_scale_1d(channel_wise_scale) if self.smooth_quant and not self.f_sqr else None
            if self.f_sqr:
                weight = self.weight_quantizer(self._transform_weight_f_sqr(self._apply_hadamard_weight_rotation(self.weight), f_sqr_channel_wise_scale, f_sqr_channel_order))
            elif getattr(self.weight_quantizer, "fat_dynamic_bit_v3_enable", False):
                if self.smooth_quant:
                    weight = self.weight_quantizer(self._transform_weight_fat_dynamic_bit_v3(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.weight * weight_scale))))))
                else:
                    weight = self.weight_quantizer(self._transform_weight_fat_dynamic_bit_v3(self._rotate_weight_sqqua(self._transform_weight_tla_whiprot(self._transform_weight_fat_guided(self._apply_hadamard_weight_rotation(self.weight))))))
            elif self.smooth_quant and not self.f_sqr:
                # during the weight init stage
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
                if need_rebuild:  # reinit the weight_quantizer only when buffers are absent/mismatched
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

        if weight.dtype == torch.float32 and input.dtype == torch.float16:
            weight = weight.to(torch.float16)

        if star_q_plan is not None:
            out = self._forward_star_q(star_q_plan, weight, bias)
            if out is not None:
                out = self.activation_function(out)
                self._update_meg_bs_state(out.reshape([BS * T, S, out.shape[-1]]))
                return out.reshape([BS * T, S, out.shape[-1]])

        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)
        out = self.activation_function(out)
        self._update_meg_bs_state(out)

        return out

class QuantTemporalAttnLinear(QuantLayer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, input: torch.Tensor, scale: float = 1.0, split: int = 0):
        # check the n_spatial/temporal_token num in act_quant_config is True
        BS = input.shape[0]//self.act_quant_params['n_spatial_token']
        T = self.act_quant_params['n_temporal_token']
        S = self.act_quant_params['n_spatial_token']
        C = input.shape[2]
        assert input.shape[1] == T

        if self.smooth_quant and not self.f_sqr:
            cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if isinstance(self.smooth_quant_alpha, (list, ListConfig)):
                alpha = self.smooth_quant_alpha[cur_timerange_id]
            else:
                alpha = self.smooth_quant_alpha

            scale_type = str(self.channel_wise_scale_type)
            if scale_type in ("dynamic", "dynamic_act_max"):
                channel_wise_scale = input.abs().max(dim=-2)[0].pow(alpha).mean(dim=0, keepdim=True) / self.weight.abs().max(dim=0)[0].pow(1 - alpha)
            elif "momentum" in scale_type:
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
            if not hasattr(self, 'timerange'):
                cur_timerange_id = 0
            else:
                cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if getattr(self, "smooth_quant_running_stat", False) and hasattr(self, "channel_wise_scale_type") and "momentum" in str(self.channel_wise_scale_type):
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
            fat_dynamic_bit_v3_input, fat_dynamic_bit_v3_bits = self._apply_fat_dynamic_bit_v3_transform(input)
            if fat_dynamic_bit_v3_input is not None:
                input = fat_dynamic_bit_v3_input
        star_q_plan = None if self.meg_bs else self._build_star_q_plan(input)
        self._record_pre_quant_input(input.reshape([BS, S * T, C]))

        if not self.disable_act_quant and self.act_quant and star_q_plan is None:
            if self.f_sqr:
                f_sqr_input = self._apply_f_sqr_quant(input.reshape([BS, S * T, C]))
                if f_sqr_input is not None:
                    input = f_sqr_input.reshape([BS * S, T, C])
                else:
                    input = input.reshape([BS,S*T,C])
                    input = self.apply_tokenwise_clipping(input)
                    input = self.act_quantizer(input)
                    self._record_post_quant_input(input)
                    input = input.reshape([BS*S,T,C])
            else:
                input_reshaped = input.reshape([BS,S*T,C])
                meg_bs_input = self._apply_meg_bs_activation_quant(input_reshaped)
                if meg_bs_input is not None:
                    input = meg_bs_input.reshape([BS*S,T,C])
                else:
                    sqqua_input = self._apply_sqqua_rotation(input)
                    if sqqua_input is not None:
                        input = sqqua_input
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
                                zc_str_input = self._apply_zc_str(input_reshaped)
                                if zc_str_input is not None:
                                    input = zc_str_input.reshape([BS*S,T,C])
                                else:
                                    sq_redit_input = self._apply_sq_redit_q(input)
                                    if sq_redit_input is not None:
                                        input = sq_redit_input
                                    else:
                                        ptar_q_input = self._apply_ptar_q(input_reshaped)
                                        if ptar_q_input is not None:
                                            input = ptar_q_input.reshape([BS*S,T,C])
                                        else:
                                            input = input_reshaped
                                            input = self.act_quantizer(input)
                                            self._record_post_quant_input(input)
                                            input = input.reshape([BS*S,T,C])

        if self.weight_quant:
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
                    self.weight_quantizer.delta_list = None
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

        if weight.dtype == torch.float32 and input.dtype == torch.float16:
            weight = weight.to(torch.float16)

        if star_q_plan is not None:
            out = self._forward_star_q(star_q_plan, weight, bias)
            if out is not None:
                out = self.activation_function(out)
                self._update_meg_bs_state(out)
                return out

        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)
        out = self.activation_function(out)
        self._update_meg_bs_state(out)

        return out

class QuantCrossAttnLinear(QuantLayer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    # TODO: new forward, cleaner
    def forward(self, input: torch.Tensor, scale: float = 1.0, split: int = 0):
        # Need to handle both Q & KV
        # Q_Linear: [BS, T*S, C]
        # KV_Linear: [1, BS*n_prompt, C]

        T = self.act_quant_params['n_temporal_token']
        S = self.act_quant_params['n_spatial_token']
        C = input.shape[2]

        if input.shape[1] == T*S:
            layer_type = "q"
            BS = input.shape[0]
        elif input.shape[0] == 1:
            layer_type = "kv"
            BS = input.shape[1]//self.act_quant_params['n_prompt']
            n_prompt = self.act_quant_params['n_prompt']
        else:
            print('illegeal shape.')
            # import ipdb; ipdb.set_trace()

        if self.smooth_quant and not self.f_sqr:
            cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)

            if isinstance(self.smooth_quant_alpha, (list, ListConfig)):
                alpha = self.smooth_quant_alpha[cur_timerange_id]
            else:
                alpha = self.smooth_quant_alpha

            scale_type = str(self.channel_wise_scale_type)
            if scale_type in ("dynamic", "dynamic_act_max"):
                channel_wise_scale = input.abs().max(dim=-2)[0].pow(alpha).mean(dim=0, keepdim=True) / self.weight.abs().max(dim=0)[0].pow(1 - alpha)
            elif "momentum" in scale_type:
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
            if not hasattr(self, 'timerange'):
                cur_timerange_id = 0
            else:
                cur_timerange_id = find_interval(self.timerange, self.cur_timestep_id)
            if getattr(self, "smooth_quant_running_stat", False) and hasattr(self, "channel_wise_scale_type") and "momentum" in str(self.channel_wise_scale_type):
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
        if self.f_sqr and layer_type == 'q':
            input, f_sqr_channel_wise_scale, f_sqr_channel_order = self._apply_f_sqr_transform(input, cur_timerange_id)
        elif layer_type == 'q':
            tla_whiprot_input = self._apply_tla_whiprot_rotation(input)
            if tla_whiprot_input is not None:
                input = tla_whiprot_input
            fat_guided_input = self._apply_fat_guided_rotation(input)
            if fat_guided_input is not None:
                input = fat_guided_input
            fat_dynamic_bit_v3_input, fat_dynamic_bit_v3_bits = self._apply_fat_dynamic_bit_v3_transform(input)
            if fat_dynamic_bit_v3_input is not None:
                input = fat_dynamic_bit_v3_input
        star_q_plan = None if self.meg_bs else (self._build_star_q_plan(input) if layer_type == 'q' else None)
        self._record_pre_quant_input(input)

        if not self.disable_act_quant and self.act_quant and star_q_plan is None:
            if layer_type == 'q':
                if self.f_sqr:
                    f_sqr_input = self._apply_f_sqr_quant(input)
                    if f_sqr_input is not None:
                        input = f_sqr_input
                    else:
                        input = self.apply_tokenwise_clipping(input)
                        input = self.act_quantizer(input)
                        self._record_post_quant_input(input)
                else:
                    meg_bs_input = self._apply_meg_bs_activation_quant(input)
                    if meg_bs_input is not None:
                        input = meg_bs_input
                    else:
                        sqqua_input = self._apply_sqqua_rotation(input)
                        if sqqua_input is not None:
                            input = sqqua_input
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
            elif layer_type == 'kv':
                # INFO: when mask_select=True
                # it only supports dynamic quant
                meg_bs_input = self._apply_meg_bs_activation_quant(input)
                if meg_bs_input is not None:
                    input = meg_bs_input
                else:
                    if not self.act_quant_params.get('dynamic',False):
                        if self.act_quant_params.per_group is False:  # no need to reshape for tensor-wise quant
                            input = self.apply_tokenwise_clipping(input)
                            input = self.act_quantizer(input)
                            self._record_post_quant_input(input)
                        else:
                            input = input.reshape([BS,n_prompt,C])
                            input = self.apply_tokenwise_clipping(input)
                            input = self.act_quantizer(input)
                            self._record_post_quant_input(input)
                            input = input.reshape([1,BS*n_prompt,C])
                    else:
                        # directly assign N_batch*prompt quant_params for each token
                        input = self.apply_tokenwise_clipping(input)
                        input = self.act_quantizer(input)
                        self._record_post_quant_input(input)

        if self.weight_quant:
            weight_scale = self._weight_scale_1d(channel_wise_scale) if self.smooth_quant and not self.f_sqr else None
            if self.f_sqr and layer_type == 'q':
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
                        self.weight_quantizer.delta_list = None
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
            if self.f_sqr and layer_type == 'q':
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

        if weight.dtype == torch.float32 and input.dtype == torch.float16:
            weight = weight.to(torch.float16)

        if star_q_plan is not None:
            out = self._forward_star_q(star_q_plan, weight, bias)
            if out is not None:
                out = self.activation_function(out)
                self._update_meg_bs_state(out)
                return out

        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)
        out = self.activation_function(out)
        self._update_meg_bs_state(out)

        return out


