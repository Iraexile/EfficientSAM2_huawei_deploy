"""Phase A separated stage diagnostics and torch.profiler kernel inventory.

This path is deliberately synchronized at every stage. It is a diagnostic path,
not a replacement for the formal A0/A1 ABBA timing in ``phase_a_timing.py``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from .d3_replay import CORRECTNESS, HISTORICAL_EVENTS, SUMMARY
from .io_utils import error_metrics, write_csv, write_json
from .phase_a_timing import fixed_selection, load_case, prepare_module, run_attention
from v3_mvp02_historical_src.runtime import condition_forward, p0  # noqa: E402
from build_model.window_bypass import apply_rotary_enc_prune  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
NQ = 4096
D_MODEL = 256
CHANNELS = 64


def tensor_layout(value) -> dict:
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape), "stride": list(value.stride()),
            "contiguous": value.is_contiguous(), "dtype": str(value.dtype),
        }
    if isinstance(value, (tuple, list)):
        return {str(index): tensor_layout(item) for index, item in enumerate(value)}
    if isinstance(value, dict):
        return {str(key): tensor_layout(item) for key, item in value.items()}
    return {"python_type": type(value).__name__}


class StageRecorder:
    def __init__(self, frame: int, layer: int):
        self.frame = frame
        self.layer = layer
        self.rows = []
        self.layouts = {}

    def run(self, name: str, function, *, read_bytes=0, write_bytes=0, flops=None):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        cpu_start = time.perf_counter_ns()
        value = function()
        end.record()
        end.synchronize()
        cpu_end = time.perf_counter_ns()
        cuda_ms = float(start.elapsed_time(end))
        self.rows.append({
            "frame": self.frame, "layer": self.layer, "stage": name,
            "cuda_ms": cuda_ms, "cpu_wall_ms": (cpu_end - cpu_start) / 1e6,
            "explicit_cuda_event_synchronizations": 1,
            "logical_read_bytes": int(read_bytes), "logical_write_bytes": int(write_bytes),
            "theoretical_flops": flops,
            "effective_gflops": (flops / (cuda_ms * 1e6)) if flops is not None and cuda_ms > 0 else None,
            "timing_path": "explicit_stage_diagnostic_not_formal_abba",
        })
        self.layouts[name] = tensor_layout(value)
        return value


def staged_condition_forward(module, case, event, recorder: StageRecorder):
    """Re-express condition_forward with identical numerical operator ordering."""
    layer = case["layer"]
    mem_mask = case["mask"]
    q, k, v = case["q"], case["k"], case["v"]
    num_excl = case["num_excl"]
    original_nk = k.shape[1]
    original_start, original_end = 4096, 24576

    def index_mapping():
        selection = fixed_selection(case, event)
        indices = torch.from_numpy(selection.original_token_indices).to(k.device)
        condition_mask = torch.zeros(NQ, dtype=torch.bool, device=k.device)
        condition_mask[indices] = True
        if int(condition_mask.sum()) != selection.selected_token_count:
            raise RuntimeError("Duplicate conditioning token IDs")
        combined = torch.cat((condition_mask, mem_mask), dim=0)
        return selection, indices, condition_mask, combined

    selection, token_indices, condition_mask, combined_mask = recorder.run(
        "index_mapping", index_mapping,
        read_bytes=2 * mem_mask.numel() + 2048 * 8,
        write_bytes=2048 * 8 + NQ + NQ + mem_mask.numel(),
    )
    actual_nk = selection.actual_nk
    history_count = int(mem_mask.sum())
    selected_tokens = selection.selected_token_count

    def gather_condition():
        return (
            k[:, :original_start, :].index_select(1, token_indices),
            v[:, :original_start, :].index_select(1, token_indices),
        )

    k_condition, v_condition = recorder.run(
        "condition_gather", gather_condition,
        read_bytes=2 * NQ * CHANNELS * 4,
        write_bytes=2 * selected_tokens * CHANNELS * 4,
    )
    k_history, v_history = recorder.run(
        "history_gather",
        lambda: (
            k[:, original_start:original_end, :][:, mem_mask, :],
            v[:, original_start:original_end, :][:, mem_mask, :],
        ),
        read_bytes=2 * (original_end - original_start) * CHANNELS * 4 + mem_mask.numel(),
        write_bytes=2 * history_count * CHANNELS * 4,
    )
    k_packed, v_packed = recorder.run(
        "pack_concat",
        lambda: (
            torch.cat((k_condition, k_history, k[:, original_end:, :]), dim=1),
            torch.cat((v_condition, v_history, v[:, original_end:, :]), dim=1),
        ),
        read_bytes=2 * actual_nk * CHANNELS * 4,
        write_bytes=2 * actual_nk * CHANNELS * 4,
    )
    if not k_packed.is_contiguous() or not v_packed.is_contiguous():
        raise RuntimeError("Packed K/V must be contiguous")
    module.drop_ratio_log.append(1 - actual_nk / original_nk)

    projection_flops = {
        "q_projection": 2 * NQ * D_MODEL * D_MODEL,
        "k_projection": 2 * actual_nk * CHANNELS * D_MODEL,
        "v_projection": 2 * actual_nk * CHANNELS * D_MODEL,
    }
    q_projected = recorder.run(
        "q_projection", lambda: module.q_proj(q),
        read_bytes=NQ * D_MODEL * 4 + D_MODEL * D_MODEL * 4,
        write_bytes=NQ * D_MODEL * 4, flops=projection_flops["q_projection"],
    )
    k_projected = recorder.run(
        "k_projection", lambda: module.k_proj(k_packed),
        read_bytes=actual_nk * CHANNELS * 4 + D_MODEL * CHANNELS * 4,
        write_bytes=actual_nk * D_MODEL * 4, flops=projection_flops["k_projection"],
    )
    v_projected = recorder.run(
        "v_projection", lambda: module.v_proj(v_packed),
        read_bytes=actual_nk * CHANNELS * 4 + D_MODEL * CHANNELS * 4,
        write_bytes=actual_nk * D_MODEL * 4, flops=projection_flops["v_projection"],
    )
    q_heads, k_heads, v_heads = recorder.run(
        "head_reshape",
        lambda: (
            module._separate_heads(q_projected, module.num_heads),
            module._separate_heads(k_projected, module.num_heads),
            module._separate_heads(v_projected, module.num_heads),
        ),
    )
    module.freqs_cis = module.freqs_cis.to(q.device)
    if module.freqs_cis.shape[0] != q_heads.shape[-2]:
        module.freqs_cis = module.compute_cis(end_x=64, end_y=64).to(q.device)
    num_k_rope = actual_nk - num_excl

    def rope():
        q_out, k_rope = apply_rotary_enc_prune(
            q_heads, k_heads[:, :, :num_k_rope], freqs_cis=module.freqs_cis,
            repeat_freqs_k=module.rope_k_repeat, prune_mask=combined_mask,
            N_k=original_nk, MTP_id_st=0, MTP_id_ed=original_end,
        )
        k_heads[:, :, :num_k_rope] = k_rope
        return q_out, k_heads

    q_heads, k_heads = recorder.run(
        "rope", rope, read_bytes=(NQ + num_k_rope) * D_MODEL * 4 + combined_mask.numel(),
        write_bytes=(NQ + num_k_rope) * D_MODEL * 4,
    )
    scale_factor = 1 / math.sqrt(q_heads.size(-1))
    qk_flops = 2 * NQ * actual_nk * D_MODEL
    scores = recorder.run(
        "qk_matmul", lambda: q_heads @ k_heads.transpose(-2, -1) * scale_factor,
        read_bytes=(NQ + actual_nk) * D_MODEL * 4,
        write_bytes=NQ * actual_nk * 4, flops=qk_flops,
    )
    probabilities = recorder.run(
        "softmax", lambda: torch.softmax(scores, dim=-1),
        read_bytes=NQ * actual_nk * 4, write_bytes=NQ * actual_nk * 4,
    )
    probabilities = recorder.run(
        "dropout_eval_identity",
        lambda: torch.dropout(probabilities, 0.0, train=module.training),
        read_bytes=NQ * actual_nk * 4, write_bytes=NQ * actual_nk * 4,
    )
    attn = recorder.run(
        "pv_matmul", lambda: probabilities @ v_heads,
        read_bytes=NQ * actual_nk * 4 + actual_nk * D_MODEL * 4,
        write_bytes=NQ * D_MODEL * 4, flops=qk_flops,
    )
    out = recorder.run(
        "output_projection",
        lambda: module.out_proj(module._recombine_heads(attn)),
        read_bytes=NQ * D_MODEL * 4 + D_MODEL * D_MODEL * 4,
        write_bytes=NQ * D_MODEL * 4, flops=2 * NQ * D_MODEL * D_MODEL,
    )
    recent_start = num_k_rope - 4096
    recent = (scores[0, 0, :, recent_start:num_k_rope], v_heads[:, :, recent_start:num_k_rope, :])
    return out, recent


def profile_actual_path(module, case, event, variant: str) -> tuple[dict, list[dict]]:
    # Warm up outside the profiler; profile exactly one actual frozen-state call.
    prepare_module(module, case)
    run_attention(module, case, event, variant)
    torch.cuda.synchronize()
    prepare_module(module, case)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run_attention(module, case, event, variant)
        torch.cuda.synchronize()
    averages = list(prof.key_averages())
    kernel_events = [item for item in averages if item.self_device_time_total > 0]
    sync_events = [
        item for item in averages
        if item.key in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize")
    ]
    memcpy_events = [item for item in averages if "Memcpy" in item.key or "memcpy" in item.key]
    known_scalar_reads = {"A0": 0, "A1": 3, "A2": 133}[variant]
    row = {
        "frame": 7, "layer": case["layer"], "variant": variant,
        "profiled_actual_calls": 1,
        "cuda_kernel_count": int(sum(item.count for item in kernel_events)),
        "unique_cuda_kernel_count": len(kernel_events),
        "observed_cuda_synchronization_api_count": int(sum(item.count for item in sync_events)),
        "observed_memcpy_api_count": int(sum(item.count for item in memcpy_events)),
        "known_explicit_gpu_scalar_reads_lower_bound": known_scalar_reads,
        "known_scalar_read_basis": (
            "A1: three int(bool_mask.sum()) reads; A2 adds 128 O2 denominator reads "
            "relative to the same mask checks and full/selected calls"
        ),
        "profiler_boundary": "one actual path call plus final torch.cuda.synchronize; separate from formal timing",
        "profiler_overhead_not_part_of_formal_samples": True,
    }
    top = sorted(kernel_events, key=lambda item: item.self_device_time_total, reverse=True)[:20]
    kernels = [{
        "frame": 7, "layer": case["layer"], "variant": variant, "rank": rank,
        "kernel": item.key, "count": int(item.count),
        "self_cuda_time_total_us": float(item.self_device_time_total),
        "self_cuda_time_avg_us": float(item.self_device_time_total / item.count),
    } for rank, item in enumerate(top, start=1)]
    return row, kernels


def main() -> None:
    gate = json.loads((CORRECTNESS / "phase_a_replay_gate.json").read_text(encoding="utf-8"))
    if not gate.get("profiling_eligible"):
        raise SystemExit("Fixed-ID equivalence gate has not passed")
    predictor = p0.build_predictor("topk")
    predictor.eval()
    events = {
        (item["frame"], item["layer"]): item
        for item in json.loads(HISTORICAL_EVENTS.read_text(encoding="utf-8"))
    }
    samples, correctness, layouts, profile_rows, kernel_rows = [], [], [], [], []
    with torch.inference_mode():
        for layer in (1, 2, 3):
            case = load_case(7, layer)
            module = predictor.memory_attention.layers[layer].cross_attn_image
            event = events[(7, layer)]
            prepare_module(module, case)
            reference, reference_recent, _ = condition_forward(
                module, case["q"], case["k"], case["v"], case["num_excl"], layer,
                fixed_selection(case, event),
            )
            for sample_index in range(13):
                prepare_module(module, case)
                recorder = StageRecorder(7, layer)
                output, recent = staged_condition_forward(module, case, event, recorder)
                if sample_index == 0:
                    output_metrics = error_metrics(
                        output.detach().float().cpu().numpy(), reference.detach().float().cpu().numpy()
                    )
                    recent_score_bitwise = torch.equal(recent[0], reference_recent[0])
                    recent_value_bitwise = torch.equal(recent[1], reference_recent[1])
                    correctness.append({
                        "frame": 7, "layer": layer, **output_metrics,
                        "recent_score_bitwise": recent_score_bitwise,
                        "recent_value_bitwise": recent_value_bitwise,
                        "stage_count": len(recorder.rows),
                        "allocation_stage": "N/A: allocator behavior is fused into producing operations and cannot be isolated reliably",
                        "status": "PASS" if output_metrics["bitwise"] and recent_score_bitwise and recent_value_bitwise else "FAIL",
                    })
                    layouts.append({"frame": 7, "layer": layer, "stages": recorder.layouts})
                if sample_index >= 3:
                    for row in recorder.rows:
                        samples.append({"sample_index": sample_index - 3, **row})
                del output, recent, recorder
            if not correctness[-1]["status"] == "PASS":
                raise RuntimeError(f"Explicit staged path mismatch at F7 L{layer}")
            for variant in ("A0", "A1", "A2"):
                profile_row, kernels = profile_actual_path(module, case, event, variant)
                profile_rows.append(profile_row)
                kernel_rows.extend(kernels)
            print(f"STAGES F7 L{layer}: 10 samples; A0/A1/A2 profiler inventories complete", flush=True)
            del case, reference, reference_recent
            torch.cuda.empty_cache()
    write_csv(SUMMARY / "phase_a_stage_samples.csv", samples)
    write_json(SUMMARY / "phase_a_stage_tensor_layouts.json", layouts)
    write_csv(SUMMARY / "phase_a_profiler_summary.csv", profile_rows)
    write_csv(SUMMARY / "phase_a_profiler_top_kernels.csv", kernel_rows)
    write_csv(CORRECTNESS / "phase_a_staged_path_checks.csv", correctness)
    summaries = []
    for layer in (1, 2, 3):
        stages = sorted({row["stage"] for row in samples if row["layer"] == layer})
        for stage in stages:
            selected = [row for row in samples if row["layer"] == layer and row["stage"] == stage]
            row = {
                "frame": 7, "layer": layer, "stage": stage, "sample_count": len(selected),
                "logical_read_bytes": selected[0]["logical_read_bytes"],
                "logical_write_bytes": selected[0]["logical_write_bytes"],
                "theoretical_flops": selected[0]["theoretical_flops"],
            }
            for metric in ("cuda_ms", "cpu_wall_ms"):
                values = np.asarray([item[metric] for item in selected], dtype=np.float64)
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_p50"] = float(np.quantile(values, 0.5))
                row[f"{metric}_min"] = float(values.min())
                row[f"{metric}_max"] = float(values.max())
                row[f"{metric}_std"] = float(values.std(ddof=1))
                row[f"{metric}_cv"] = float(values.std(ddof=1) / values.mean()) if values.mean() else None
            row["effective_gflops_mean"] = (
                row["theoretical_flops"] / (row["cuda_ms_mean"] * 1e6)
                if row["theoretical_flops"] is not None and row["cuda_ms_mean"] > 0 else None
            )
            summaries.append(row)
    write_csv(SUMMARY / "phase_a_stage_statistics.csv", summaries)
    validation = {
        "phase": "A-stage-diagnostics", "sample_count_per_layer_stage": 10,
        "layer_count": 3, "all_explicit_outputs_bitwise_condition_forward": all(row["bitwise"] for row in correctness),
        "all_recent_scores_and_values_bitwise": all(row["recent_score_bitwise"] and row["recent_value_bitwise"] for row in correctness),
        "profiled_variants_per_layer": ["A0", "A1", "A2"],
        "stage_path_is_not_formal_timing": True,
        "allocation_is_na_when_not_reliably_separable": True,
        "logical_bytes_not_dram_traffic": True,
        "status": "PASS" if (
            len(samples) == 3 * 14 * 10 and len(correctness) == 3
            and all(row["status"] == "PASS" for row in correctness)
            and len(profile_rows) == 9
        ) else "FAIL",
    }
    write_json(CORRECTNESS / "phase_a_stage_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    del predictor
    torch.cuda.empty_cache()
    if validation["status"] != "PASS":
        raise SystemExit("Stage diagnostic validation failed")


if __name__ == "__main__":
    main()
