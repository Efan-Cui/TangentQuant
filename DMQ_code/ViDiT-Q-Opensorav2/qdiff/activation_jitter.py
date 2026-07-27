import csv
import json
import math
import os
from collections import defaultdict

import torch


def _to_cpu_float(x):
    if x is None:
        return None
    return torch.nan_to_num(x.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)


def _flatten_tokens(x: torch.Tensor):
    if x is None:
        return None
    x = _to_cpu_float(x)
    if x.dim() == 0:
        return x.reshape(1, 1)
    if x.dim() == 1:
        return x.reshape(-1, 1)
    return x.reshape(-1, x.shape[-1])


def _sample_token_tensor(x: torch.Tensor, max_tokens: int, strategy: str, seed: int):
    flat = _flatten_tokens(x)
    if flat is None:
        return None, None
    num_tokens = flat.shape[0]
    if num_tokens <= max_tokens:
        indices = torch.arange(num_tokens, dtype=torch.long)
        return flat, indices
    if strategy == "topk":
        score = flat.abs().sum(dim=-1)
        indices = torch.topk(score, k=max_tokens, largest=True, sorted=True).indices.cpu()
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        perm = torch.randperm(num_tokens, generator=generator)
        indices = perm[:max_tokens].sort().values
    return flat.index_select(0, indices), indices


def _sample_param_vector(x: torch.Tensor, max_tokens: int, strategy: str, seed: int):
    if x is None:
        return None, None
    vec = _to_cpu_float(x).reshape(-1)
    num_tokens = vec.numel()
    if num_tokens <= max_tokens:
        indices = torch.arange(num_tokens, dtype=torch.long)
        return vec, indices
    if strategy == "topk":
        indices = torch.topk(vec.abs(), k=max_tokens, largest=True, sorted=True).indices.cpu()
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        perm = torch.randperm(num_tokens, generator=generator)
        indices = perm[:max_tokens].sort().values
    return vec.index_select(0, indices), indices


def _accumulate_tensor(record: dict, key: str, value: torch.Tensor):
    if value is None:
        return
    value = _to_cpu_float(value)
    sum_key = f"{key}_sum"
    count_key = f"{key}_count"
    if sum_key not in record:
        record[sum_key] = value.clone()
        record[count_key] = 1
    else:
        if tuple(record[sum_key].shape) != tuple(value.shape):
            return
        record[sum_key] += value
        record[count_key] += 1


def _finalize_tensor(record: dict, key: str):
    sum_key = f"{key}_sum"
    count_key = f"{key}_count"
    if sum_key not in record:
        return None
    return record[sum_key] / max(int(record[count_key]), 1)


def _prefer_tensor(primary, fallback):
    return primary if primary is not None else fallback


class ActivationJitterObserver:
    def __init__(
        self,
        target_layers,
        observe_timesteps=None,
        max_tokens=128,
        token_sample_strategy="uniform",
        seed=42,
    ):
        self.target_layers = list(target_layers)
        self.observe_timesteps = None if observe_timesteps is None else set(int(v) for v in observe_timesteps)
        self.max_tokens = int(max_tokens)
        self.token_sample_strategy = str(token_sample_strategy)
        self.seed = int(seed)
        self.current_run = None
        self.runs = {}

    def _normalize_name(self, module_name: str):
        if module_name.startswith("model."):
            return module_name[len("model.") :]
        return module_name

    def _should_capture(self, module_name: str, timestep: int):
        if self.current_run is None:
            return False
        layer_name = self._normalize_name(module_name)
        if self.target_layers and layer_name not in self.target_layers and module_name not in self.target_layers:
            return False
        if self.observe_timesteps is not None and int(timestep) not in self.observe_timesteps:
            return False
        return True

    def start_run(self, run_name: str):
        self.current_run = str(run_name)
        self.runs.setdefault(
            self.current_run,
            {"layers": defaultdict(dict), "hidden": {}, "meta": {"run_name": self.current_run}},
        )

    def end_run(self):
        self.current_run = None

    def _layer_record(self, module_name: str, timestep: int):
        run = self.runs[self.current_run]
        layer_name = self._normalize_name(module_name)
        record = run["layers"].setdefault(layer_name, {}).setdefault(
            int(timestep),
            {
                "module_name": layer_name,
                "timestep": int(timestep),
            },
        )
        return record

    def capture_pre_quant_input(self, module_name: str, timestep: int, x_fp: torch.Tensor):
        if not self._should_capture(module_name, timestep):
            return
        record = self._layer_record(module_name, timestep)
        sample_seed = self.seed + abs(hash((self.current_run, module_name, int(timestep), "x_fp"))) % 1000003
        sample, indices = _sample_token_tensor(
            x_fp,
            max_tokens=self.max_tokens,
            strategy=self.token_sample_strategy,
            seed=sample_seed,
        )
        _accumulate_tensor(record, "x_fp_sample", sample)
        if indices is not None and "token_indices" not in record:
            record["token_indices"] = indices.tolist()

    def capture_quantized_input(self, module_name: str, timestep: int, x_q: torch.Tensor, quant_state=None):
        if not self._should_capture(module_name, timestep):
            return
        record = self._layer_record(module_name, timestep)
        sample_seed = self.seed + abs(hash((self.current_run, module_name, int(timestep), "x_q"))) % 1000003
        sample, indices = _sample_token_tensor(
            x_q,
            max_tokens=self.max_tokens,
            strategy=self.token_sample_strategy,
            seed=sample_seed,
        )
        _accumulate_tensor(record, "x_q_sample", sample)
        if indices is not None and "token_indices_q" not in record:
            record["token_indices_q"] = indices.tolist()
        if quant_state is None:
            return
        delta_final, delta_idx = _sample_param_vector(
            quant_state.get("final_delta"),
            max_tokens=self.max_tokens,
            strategy=self.token_sample_strategy,
            seed=self.seed + abs(hash((module_name, int(timestep), "delta_final"))) % 1000003,
        )
        delta_raw, _ = _sample_param_vector(
            quant_state.get("raw_delta"),
            max_tokens=self.max_tokens,
            strategy=self.token_sample_strategy,
            seed=self.seed + abs(hash((module_name, int(timestep), "delta_raw"))) % 1000003,
        )
        zp_final, _ = _sample_param_vector(
            quant_state.get("final_zero_point"),
            max_tokens=self.max_tokens,
            strategy=self.token_sample_strategy,
            seed=self.seed + abs(hash((module_name, int(timestep), "zp_final"))) % 1000003,
        )
        zp_raw, _ = _sample_param_vector(
            quant_state.get("raw_zero_point"),
            max_tokens=self.max_tokens,
            strategy=self.token_sample_strategy,
            seed=self.seed + abs(hash((module_name, int(timestep), "zp_raw"))) % 1000003,
        )
        _accumulate_tensor(record, "scale_final", delta_final)
        _accumulate_tensor(record, "scale_raw", delta_raw)
        _accumulate_tensor(record, "zero_point_final", zp_final)
        _accumulate_tensor(record, "zero_point_raw", zp_raw)
        if delta_idx is not None and "param_token_indices" not in record:
            record["param_token_indices"] = delta_idx.tolist()

    def capture_layer_output(self, module_name: str, timestep: int, y: torch.Tensor):
        if not self._should_capture(module_name, timestep):
            return
        record = self._layer_record(module_name, timestep)
        sample_seed = self.seed + abs(hash((self.current_run, module_name, int(timestep), "y"))) % 1000003
        sample, indices = _sample_token_tensor(
            y,
            max_tokens=self.max_tokens,
            strategy=self.token_sample_strategy,
            seed=sample_seed,
        )
        _accumulate_tensor(record, "y_sample", sample)
        if indices is not None and "output_token_indices" not in record:
            record["output_token_indices"] = indices.tolist()

    def capture_hidden(self, timestep: int, hidden: torch.Tensor):
        if self.current_run is None:
            return
        run = self.runs[self.current_run]
        run["hidden"][int(timestep)] = _to_cpu_float(hidden)

    def finalize_run(self, run_name: str):
        run = self.runs[run_name]
        finalized_layers = {}
        for layer_name, layer_steps in run["layers"].items():
            finalized_layers[layer_name] = {}
            for timestep, record in layer_steps.items():
                finalized_layers[layer_name][int(timestep)] = {
                    "module_name": record["module_name"],
                    "timestep": int(timestep),
                    "token_indices": record.get("token_indices"),
                    "param_token_indices": record.get("param_token_indices"),
                    "x_fp_sample": _finalize_tensor(record, "x_fp_sample"),
                    "x_q_sample": _finalize_tensor(record, "x_q_sample"),
                    "y_sample": _finalize_tensor(record, "y_sample"),
                    "scale_final": _finalize_tensor(record, "scale_final"),
                    "scale_raw": _finalize_tensor(record, "scale_raw"),
                    "zero_point_final": _finalize_tensor(record, "zero_point_final"),
                    "zero_point_raw": _finalize_tensor(record, "zero_point_raw"),
                }
        run["layers"] = finalized_layers
        return run


def mean_abs_log_diff(current: torch.Tensor, prev: torch.Tensor, eps: float = 1.0e-8):
    cur = _to_cpu_float(current).reshape(-1).clamp_min(eps)
    prv = _to_cpu_float(prev).reshape(-1).clamp_min(eps)
    diff = (torch.log(cur) - torch.log(prv)).abs()
    return float(diff.mean().item()), float(torch.quantile(diff, 0.9).item())


def mean_abs_diff(current: torch.Tensor, prev: torch.Tensor):
    cur = _to_cpu_float(current).reshape(-1)
    prv = _to_cpu_float(prev).reshape(-1)
    diff = (cur - prv).abs()
    return float(diff.mean().item()), float(torch.quantile(diff, 0.9).item())


def relative_l1_change(current: torch.Tensor, prev: torch.Tensor, eps: float = 1.0e-8):
    cur = _to_cpu_float(current).reshape(-1)
    prv = _to_cpu_float(prev).reshape(-1)
    return float((cur - prv).abs().sum().item() / (prv.abs().sum().item() + eps))


def relative_l2_error(q: torch.Tensor, fp: torch.Tensor, eps: float = 1.0e-8):
    q = _to_cpu_float(q).reshape(-1)
    fp = _to_cpu_float(fp).reshape(-1)
    diff = torch.norm(q - fp, p=2).item()
    base = torch.norm(fp, p=2).item()
    return float(diff / (base + eps))


def _rankdata(x: torch.Tensor):
    order = torch.argsort(x)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, x.numel() + 1, dtype=torch.float32)
    return ranks


def pearson_corr(x_vals, y_vals):
    if len(x_vals) < 2 or len(y_vals) < 2:
        return None
    x = torch.tensor(x_vals, dtype=torch.float32)
    y = torch.tensor(y_vals, dtype=torch.float32)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.norm(x, p=2) * torch.norm(y, p=2)
    if denom.item() == 0:
        return None
    return float((x * y).sum().item() / denom.item())


def spearman_corr(x_vals, y_vals):
    if len(x_vals) < 2 or len(y_vals) < 2:
        return None
    x = _rankdata(torch.tensor(x_vals, dtype=torch.float32))
    y = _rankdata(torch.tensor(y_vals, dtype=torch.float32))
    return pearson_corr(x.tolist(), y.tolist())


def compute_jitter_metrics(fp_run: dict, q_run: dict, eps: float = 1.0e-8):
    results = {"layers": {}, "latent_drift": [], "correlations": {}}
    fp_layers = fp_run["layers"]
    q_layers = q_run["layers"]
    hidden_fp = fp_run.get("hidden", {})
    hidden_q = q_run.get("hidden", {})

    all_hidden_ts = sorted(set(hidden_fp.keys()) & set(hidden_q.keys()), reverse=True)
    for timestep in all_hidden_ts:
        drift = relative_l2_error(hidden_q[timestep], hidden_fp[timestep], eps=eps)
        results["latent_drift"].append({"timestep": int(timestep), "latent_drift": drift})

    common_layers = sorted(set(fp_layers.keys()) & set(q_layers.keys()))
    for layer_name in common_layers:
        fp_steps = fp_layers[layer_name]
        q_steps = q_layers[layer_name]
        common_ts = sorted(set(fp_steps.keys()) & set(q_steps.keys()), reverse=True)
        if not common_ts:
            continue
        rows = []
        scale_vals = []
        zp_vals = []
        err_vals = []
        drift_vals = []
        for idx, timestep in enumerate(common_ts):
            fp_step = fp_steps[timestep]
            q_step = q_steps[timestep]
            x_fp = fp_step.get("x_fp_sample")
            y_fp = fp_step.get("y_sample")
            y_q = q_step.get("y_sample")
            scale = _prefer_tensor(q_step.get("scale_final"), q_step.get("scale_raw"))
            zp = _prefer_tensor(q_step.get("zero_point_final"), q_step.get("zero_point_raw"))
            if idx == len(common_ts) - 1:
                continue
            prev_timestep = common_ts[idx + 1]
            prev_fp_step = fp_steps[prev_timestep]
            prev_q_step = q_steps[prev_timestep]
            prev_x_fp = prev_fp_step.get("x_fp_sample")
            prev_scale = _prefer_tensor(prev_q_step.get("scale_final"), prev_q_step.get("scale_raw"))
            prev_zp = _prefer_tensor(prev_q_step.get("zero_point_final"), prev_q_step.get("zero_point_raw"))
            if x_fp is None or prev_x_fp is None or scale is None or prev_scale is None or zp is None or prev_zp is None:
                continue
            j_s_mean, j_s_p90 = mean_abs_log_diff(scale, prev_scale, eps=eps)
            j_z_mean, j_z_p90 = mean_abs_diff(zp, prev_zp)
            act_change = relative_l1_change(x_fp, prev_x_fp, eps=eps)
            layer_error = None
            if y_fp is not None and y_q is not None:
                layer_error = relative_l2_error(y_q, y_fp, eps=eps)
            latent_drift = None
            if int(timestep) in hidden_fp and int(timestep) in hidden_q:
                latent_drift = relative_l2_error(hidden_q[int(timestep)], hidden_fp[int(timestep)], eps=eps)
            rows.append(
                {
                    "layer_name": layer_name,
                    "timestep": int(timestep),
                    "prev_timestep": int(prev_timestep),
                    "scale_jitter_mean": j_s_mean,
                    "scale_jitter_p90": j_s_p90,
                    "zero_point_jitter_mean": j_z_mean,
                    "zero_point_jitter_p90": j_z_p90,
                    "activation_change_l1": act_change,
                    "layer_output_error_l2": layer_error,
                    "latent_drift": latent_drift,
                    "scale_over_response": float(j_s_mean / (act_change + eps)),
                    "zero_point_over_response": float(j_z_mean / (act_change + eps)),
                }
            )
            if layer_error is not None:
                scale_vals.append(j_s_mean)
                zp_vals.append(j_z_mean)
                err_vals.append(layer_error)
            if latent_drift is not None:
                drift_vals.append(latent_drift)
        error_list = [row["layer_output_error_l2"] for row in rows if row["layer_output_error_l2"] is not None]
        results["layers"][layer_name] = {
            "rows": rows,
            "error_time_variance": None if len(error_list) < 2 else float(torch.tensor(error_list).var(unbiased=False).item()),
        }
        latent_for_layer = [row["latent_drift"] for row in rows if row["latent_drift"] is not None]
        joint_jitter = [
            row["scale_jitter_mean"] + row["zero_point_jitter_mean"]
            for row in rows
            if row["latent_drift"] is not None
        ]
        results["correlations"][layer_name] = {
            "spearman_scale_vs_error": spearman_corr(scale_vals, err_vals),
            "pearson_scale_vs_error": pearson_corr(scale_vals, err_vals),
            "spearman_zp_vs_error": spearman_corr(zp_vals, err_vals),
            "pearson_zp_vs_error": pearson_corr(zp_vals, err_vals),
            "spearman_joint_jitter_vs_drift": spearman_corr(joint_jitter, latent_for_layer),
            "pearson_joint_jitter_vs_drift": pearson_corr(joint_jitter, latent_for_layer),
        }
    return results


def save_metric_tables(results: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "layer_metrics.csv")
    json_path = os.path.join(output_dir, "summary.json")
    fieldnames = [
        "layer_name",
        "timestep",
        "prev_timestep",
        "scale_jitter_mean",
        "scale_jitter_p90",
        "zero_point_jitter_mean",
        "zero_point_jitter_p90",
        "activation_change_l1",
        "layer_output_error_l2",
        "latent_drift",
        "scale_over_response",
        "zero_point_over_response",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for layer_name, payload in results["layers"].items():
            for row in payload["rows"]:
                writer.writerow(row)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return csv_path, json_path


def _plot_line(x, y, xlabel, ylabel, title, save_path):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def _plot_multi_line(x, series, xlabel, ylabel, title, save_path):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    for label, y in series:
        plt.plot(x, y, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_results(results: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for layer_name, payload in results["layers"].items():
        rows = payload["rows"]
        if not rows:
            continue
        slug = layer_name.replace(".", "__")
        x = [row["timestep"] for row in rows]
        _plot_line(
            x,
            [row["scale_jitter_mean"] for row in rows],
            xlabel="timestep",
            ylabel="J_s",
            title=f"{layer_name} scale jitter",
            save_path=os.path.join(output_dir, f"{slug}_scale_jitter.png"),
        )
        _plot_line(
            x,
            [row["zero_point_jitter_mean"] for row in rows],
            xlabel="timestep",
            ylabel="J_z",
            title=f"{layer_name} zero-point jitter",
            save_path=os.path.join(output_dir, f"{slug}_zero_point_jitter.png"),
        )
        _plot_multi_line(
            x,
            [
                ("A", [row["activation_change_l1"] for row in rows]),
                ("J_s", [row["scale_jitter_mean"] for row in rows]),
                ("J_z", [row["zero_point_jitter_mean"] for row in rows]),
            ],
            xlabel="timestep",
            ylabel="value",
            title=f"{layer_name} activation vs jitter",
            save_path=os.path.join(output_dir, f"{slug}_activation_vs_jitter.png"),
        )
        _plot_line(
            x,
            [0.0 if row["layer_output_error_l2"] is None else row["layer_output_error_l2"] for row in rows],
            xlabel="timestep",
            ylabel="E",
            title=f"{layer_name} output error",
            save_path=os.path.join(output_dir, f"{slug}_layer_error.png"),
        )
    if results["latent_drift"]:
        x = [row["timestep"] for row in results["latent_drift"]]
        y = [row["latent_drift"] for row in results["latent_drift"]]
        _plot_line(
            x,
            y,
            xlabel="timestep",
            ylabel="D",
            title="latent trajectory drift",
            save_path=os.path.join(output_dir, "latent_drift.png"),
        )


def load_quality_scores(path: str):
    if path is None:
        return None
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    if path.endswith(".csv"):
        scores = {}
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = row.get("sample_id") or row.get("prompt") or row.get("index")
                value = row.get("score") or row.get("quality")
                if key is not None and value is not None:
                    scores[str(key)] = float(value)
        return scores
    raise ValueError(f"Unsupported quality score file: {path}")


def summarize_quality_groups(sample_summaries, quality_scores):
    if not quality_scores:
        return None
    rows = []
    for sample_summary in sample_summaries:
        sample_id = str(sample_summary["sample_id"])
        if sample_id not in quality_scores:
            continue
        rows.append(
            {
                "sample_id": sample_id,
                "quality": float(quality_scores[sample_id]),
                "avg_scale_jitter": float(sample_summary.get("avg_scale_jitter", 0.0)),
                "avg_zero_point_jitter": float(sample_summary.get("avg_zero_point_jitter", 0.0)),
            }
        )
    if len(rows) < 2:
        return None
    rows = sorted(rows, key=lambda item: item["quality"])
    split = max(1, len(rows) // 2)
    low = rows[:split]
    high = rows[-split:]
    return {
        "low_quality_group": {
            "count": len(low),
            "avg_scale_jitter": sum(item["avg_scale_jitter"] for item in low) / len(low),
            "avg_zero_point_jitter": sum(item["avg_zero_point_jitter"] for item in low) / len(low),
        },
        "high_quality_group": {
            "count": len(high),
            "avg_scale_jitter": sum(item["avg_scale_jitter"] for item in high) / len(high),
            "avg_zero_point_jitter": sum(item["avg_zero_point_jitter"] for item in high) / len(high),
        },
    }
