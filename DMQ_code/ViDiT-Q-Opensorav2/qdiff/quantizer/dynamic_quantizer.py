import torch
from qdiff.quantizer.base_quantizer import BaseQuantizer, WeightQuantizer, ActQuantizer, round_ste


'''
The Quantizer that dynamically calculate the quant_params online.
No clipping error online
'''


class DynamicActQuantizer(ActQuantizer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        quant_config = args[0] if len(args) > 0 else kwargs.get("quant_config", {})
        self.keep_last_observation = bool(quant_config.get("keep_last_observation", False))
        self.runtime_smoothing_mode = "none"
        self.runtime_smoothing_alpha = 1.0
        self.runtime_smoothing_beta = 1.0
        self.runtime_smoothed_delta = None
        self.runtime_smoothed_zero_point = None
        self.runtime_last_timestep = None
        self.runtime_last_delta = None
        self.runtime_last_zero_point = None
        self.last_observation = None
        oams_config = quant_config.get("oams", {})
        self.oams_enable = bool(oams_config.get("enable", False))
        self.oams_alpha_max = float(oams_config.get("alpha_max", 0.85))
        self.oams_lambda = float(oams_config.get("lambda_val", oams_config.get("lambda", 5.0)))
        self.oams_reset_on_timestep_rewind = bool(oams_config.get("reset_on_timestep_rewind", True))
        self.oams_eps = float(oams_config.get("eps", 1e-6))
        self.runtime_last_alpha = None
        ted_config = quant_config.get("ted", {})
        self.ted_enable = bool(ted_config.get("enable", False))
        self.ted_beta = float(ted_config.get("beta", 0.5))
        self.ted_clamp_factor = float(ted_config.get("clamp_factor", 0.5))
        self.ted_eps = float(ted_config.get("eps", 1e-6))
        self.ted_reset_on_timestep_rewind = bool(ted_config.get("reset_on_timestep_rewind", True))
        self.ted_cache_error = None
        self.ted_last_timestep = None
        self.ted_last_x = None
        mted_config = quant_config.get("mted", {})
        self.mted_enable = bool(mted_config.get("enable", False))
        self.mted_beta_max = float(mted_config.get("beta_max", self.ted_beta))
        self.mted_lambda = float(mted_config.get("lambda_val", mted_config.get("lambda", 5.0)))
        self.mted_reset_on_timestep_rewind = bool(
            mted_config.get("reset_on_timestep_rewind", self.ted_reset_on_timestep_rewind)
        )
        self.mted_use_running_mean_normalizer = bool(mted_config.get("use_running_mean_normalizer", False))
        self.mted_last_diff_scale = None
        if self.ted_enable and self.mted_enable:
            raise ValueError("TED and MTED cannot be enabled at the same time")
        if self.ted_enable and self.sym:
            raise ValueError("TED currently requires asymmetric activation quantization (sym=False)")
        if self.mted_enable and self.sym:
            raise ValueError("MTED currently requires asymmetric activation quantization (sym=False)")

    def set_runtime_smoothing(self, mode: str = "none", alpha: float = 1.0, beta: float = 1.0):
        self.runtime_smoothing_mode = str(mode)
        self.runtime_smoothing_alpha = float(alpha)
        self.runtime_smoothing_beta = float(beta)

    def reset_runtime_state(self):
        self.runtime_smoothed_delta = None
        self.runtime_smoothed_zero_point = None
        self.runtime_last_timestep = None
        self.runtime_last_delta = None
        self.runtime_last_zero_point = None
        self.runtime_last_alpha = None
        self.last_observation = None
        self.ted_cache_error = None
        self.ted_last_timestep = None
        self.ted_last_x = None
        self.mted_last_diff_scale = None

    def _prepare_ted_input(self, x: torch.Tensor):
        if not (self.ted_enable or self.mted_enable):
            return x, None, None

        cur_timestep = int(getattr(self, "cur_timestep_id", 0))
        if (
            ((self.mted_enable and self.mted_reset_on_timestep_rewind) or (self.ted_enable and self.ted_reset_on_timestep_rewind))
            and self.ted_last_timestep is not None
            and cur_timestep > self.ted_last_timestep
        ):
            self.ted_cache_error = None
            self.ted_last_x = None
            self.mted_last_diff_scale = None

        if (
            self.ted_cache_error is None
            or self.ted_cache_error.shape != x.shape
            or self.ted_cache_error.device != x.device
        ):
            cache_error = torch.zeros_like(x)
        else:
            cache_error = self.ted_cache_error.to(device=x.device, dtype=x.dtype)

        beta_dynamic = None
        if self.mted_enable:
            if (
                self.ted_last_x is None
                or self.ted_last_x.shape != x.shape
                or self.ted_last_x.device != x.device
            ):
                beta_dynamic = torch.zeros(
                    (*x.shape[:-1], 1),
                    device=x.device,
                    dtype=x.dtype,
                )
            else:
                last_x = self.ted_last_x.to(device=x.device, dtype=x.dtype)
                channel_dim = max(int(x.shape[-1]), 1)
                diff = torch.norm(x - last_x, dim=-1, keepdim=True) / float(channel_dim) ** 0.5
                if self.mted_use_running_mean_normalizer:
                    cur_diff_scale = diff.mean().detach().clamp_min(self.ted_eps)
                    if self.mted_last_diff_scale is None:
                        diff_scale = cur_diff_scale
                    else:
                        diff_scale = self.mted_last_diff_scale.to(device=x.device, dtype=x.dtype)
                    self.mted_last_diff_scale = cur_diff_scale
                    diff = diff / diff_scale.clamp_min(self.ted_eps)
                beta_dynamic = self.mted_beta_max * torch.exp(-self.mted_lambda * diff)
            self.ted_last_x = x.detach()
        else:
            beta_dynamic = torch.full(
                (*x.shape[:-1], 1),
                self.ted_beta,
                device=x.device,
                dtype=x.dtype,
            )

        x_adj = x + beta_dynamic * cache_error
        self.ted_last_timestep = cur_timestep
        return x_adj, cache_error, beta_dynamic

    def _update_ted_state(self, x_adj: torch.Tensor, x_dequant: torch.Tensor, delta: torch.Tensor):
        if not (self.ted_enable or self.mted_enable):
            return None
        delta = delta.clamp_min(self.ted_eps)
        error_raw = x_adj - x_dequant
        error_clamped = torch.clamp(
            error_raw,
            min=-self.ted_clamp_factor * delta,
            max=self.ted_clamp_factor * delta,
        )
        self.ted_cache_error = error_clamped.detach()
        return {
            "x_adj": x_adj.detach().cpu(),
            "error_raw": error_raw.detach().cpu(),
            "error_clamped": error_clamped.detach().cpu(),
        }

    def _apply_runtime_smoothing(self, raw_delta: torch.Tensor, raw_zero_point: torch.Tensor):
        mode = getattr(self, "runtime_smoothing_mode", "none")
        cur_timestep = int(getattr(self, "cur_timestep_id", 0))
        alpha_t = None

        if (
            self.oams_enable
            and self.oams_reset_on_timestep_rewind
            and self.runtime_last_timestep is not None
            and cur_timestep > self.runtime_last_timestep
        ):
            self.reset_runtime_state()

        if (
            self.runtime_last_timestep == cur_timestep
            and self.runtime_last_delta is not None
            and self.runtime_last_zero_point is not None
            and self.runtime_last_delta.shape == raw_delta.shape
            and self.runtime_last_zero_point.shape == raw_zero_point.shape
        ):
            final_delta = self.runtime_last_delta
            final_zero_point = self.runtime_last_zero_point
            alpha_t = self.runtime_last_alpha
            return final_delta, final_zero_point, alpha_t

        final_delta = raw_delta
        final_zero_point = raw_zero_point
        prev_delta = self.runtime_smoothed_delta
        prev_zero_point = self.runtime_smoothed_zero_point

        if prev_delta is None:
            prev_delta = raw_delta.detach()
        if prev_zero_point is None:
            prev_zero_point = raw_zero_point.detach()

        if self.oams_enable:
            if prev_delta.shape != raw_delta.shape:
                prev_delta = raw_delta.detach()
            delta_scale = torch.abs(raw_delta - prev_delta)
            alpha_t = self.oams_alpha_max * torch.exp(-self.oams_lambda * delta_scale)
            alpha_t = alpha_t.clamp_(0.0, self.oams_alpha_max)
            final_delta = alpha_t * prev_delta + (1.0 - alpha_t) * raw_delta
            final_delta = final_delta.clamp_min(self.oams_eps)

        if mode in ("scale", "both"):
            alpha = float(self.runtime_smoothing_alpha)
            final_delta = (1.0 - alpha) * prev_delta + alpha * raw_delta
        if mode in ("zero_point", "both"):
            beta = float(self.runtime_smoothing_beta)
            zero_point_fp = (1.0 - beta) * prev_zero_point + beta * raw_zero_point
            final_zero_point = torch.round(zero_point_fp)

        self.runtime_smoothed_delta = final_delta.detach()
        self.runtime_smoothed_zero_point = final_zero_point.detach()
        self.runtime_last_timestep = cur_timestep
        self.runtime_last_delta = final_delta
        self.runtime_last_zero_point = final_zero_point
        self.runtime_last_alpha = alpha_t.detach() if isinstance(alpha_t, torch.Tensor) else None
        return final_delta, final_zero_point, alpha_t

    def forward(self, x: torch.Tensor):
        assert self.init_done is True   # for dynamic act quantizer, no init_quant_params stage
        assert self.running_stat is False
        assert self.bit_idx == 0

        x_adj, ted_prev_error, ted_beta = self._prepare_ted_input(x)

        # INFO: for dynaimc calculateing quant_params, no handling of mixed_precision/timestep_wise, calculating online
        self.init_quant_params(x_adj, self.per_group, momentum=self.running_stat)

        raw_delta = self.delta_list[self.bit_idx, 0]
        raw_zero_point = self.zero_point_list[self.bit_idx, 0]
        self.delta, self.zero_point, alpha_t = self._apply_runtime_smoothing(raw_delta, raw_zero_point)

        # INFO: for dynamic quant, for text_embeds act, may have different input shape
        self.delta_list = None
        self.zero_point_list = None

        assert not torch.all(self.delta == -1) # check if not -1

        self.n_levels = 2 ** self.n_bits if not self.sym else 2 ** (self.n_bits - 1) - 1
        # start quantization
        # print(f"x shape {x.shape} delta shape {self.delta.shape} zero shape {self.zero_point.shape}")
        x_int = round_ste(x_adj / self.delta) + self.zero_point
        x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
        if self.sym:
            x_quant = torch.clamp(x_int, -self.n_levels - 1, self.n_levels)
        else:
            x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
        x_dequant = (x_quant - self.zero_point) * self.delta
        ted_obs = self._update_ted_state(x_adj, x_dequant, self.delta)
        if self.keep_last_observation:
            self.last_observation = {
                "raw_delta": raw_delta.detach().cpu(),
                "raw_zero_point": raw_zero_point.detach().cpu(),
                "final_delta": self.delta.detach().cpu(),
                "final_zero_point": self.zero_point.detach().cpu(),
                "oams_alpha": alpha_t.detach().cpu() if isinstance(alpha_t, torch.Tensor) else None,
                "x_fp": x.detach().cpu(),
                "x_adj": ted_obs["x_adj"] if ted_obs is not None else None,
                "x_q": x_dequant.detach().cpu(),
                "x_int": x_quant.detach().cpu(),
                "ted_beta": ted_beta.detach().cpu() if isinstance(ted_beta, torch.Tensor) else None,
                "ted_prev_error": ted_prev_error.detach().cpu() if isinstance(ted_prev_error, torch.Tensor) else None,
                "ted_error_raw": ted_obs["error_raw"] if ted_obs is not None else None,
                "ted_error_clamped": ted_obs["error_clamped"] if ted_obs is not None else None,
                "timestep": int(getattr(self, "cur_timestep_id", 0)),
            }
        else:
            self.last_observation = None
        return x_dequant


