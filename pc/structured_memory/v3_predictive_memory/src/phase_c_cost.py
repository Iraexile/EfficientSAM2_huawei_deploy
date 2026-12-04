"""Phase C selector cost, including aggregation, metadata, TopK, indexing and sync."""
from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch

from .d3_replay import RAW, SUMMARY
from .io_utils import write_csv, write_json
from .phase_a_timing import load_case, prepare_module
from .phase_b_skewing import load_qk
from .phase_c_quest import (
    BLOCK_BUDGET, CORRECTNESS, D_MODEL, METADATA, RANK, SCALE, SELECTIONS,
    aggregate_scores, quest_bounds, query64,
)
from v3_mvp02_historical_src.block_selection import (  # noqa: E402
    BLOCK_TOKENS, indices_from_blocks, select_scores,
)
from v3_mvp02_historical_src.runtime import p0  # noqa: E402
from build_model.window_bypass import reshape_for_broadcast  # noqa: E402

COST_METHODS = ("Q1_Q4096", "Q1_Q64", "Q2_B2r64_Q64", "Q3_B2r64_Q64")


def load_metadata(layer: int) -> dict:
    with np.load(METADATA / f"l{layer}.npz", allow_pickle=False) as source:
        # Deliberately exclude cached/full Keys: formal scoring can access only Q + Metadata.
        return {
            key: torch.from_numpy(source[key]).cuda()
            for key in ("full_min", "full_max", "low_min", "low_max", "basis", "rho")
        }


def score_selector(q: torch.Tensor, metadata: dict, method: str, stage_rows=None) -> np.ndarray:
    """Formal low-cost path: no full Key, full QK Score, O1, or X1 input is accepted."""
    def run_stage(name, function):
        if stage_rows is None:
            return function()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        cpu_start = time.perf_counter_ns()
        value = function()
        end.record()
        end.synchronize()
        stage_rows.append({
            "method": method, "stage": name, "cuda_ms": float(start.elapsed_time(end)),
            "cpu_wall_ms": (time.perf_counter_ns() - cpu_start) / 1e6,
            "explicit_synchronization_per_stage": 1,
            "metadata_read_fused_into_upper_bound": name == "upper_bound_including_metadata_read",
        })
        return value

    if method == "Q1_Q4096":
        representatives = run_stage("query_aggregation_identity", lambda: q)
        upper = run_stage(
            "upper_bound_including_metadata_read",
            lambda: quest_bounds(representatives, metadata["full_min"], metadata["full_max"]),
        )
    else:
        representatives = run_stage("query_aggregation_q64", lambda: query64(q))
        if method == "Q1_Q64":
            upper = run_stage(
                "upper_bound_including_metadata_read",
                lambda: quest_bounds(representatives, metadata["full_min"], metadata["full_max"]),
            )
        else:
            low = run_stage("low_rank_projection_b2_r64", lambda: representatives @ metadata["basis"])
            upper = run_stage(
                "upper_bound_including_metadata_read",
                lambda: quest_bounds(low, metadata["low_min"], metadata["low_max"]),
            )
            if method == "Q3_B2r64_Q64":
                def add_residual():
                    residual = representatives - low @ metadata["basis"].T
                    query_norm = torch.linalg.vector_norm(residual, dim=1)
                    return upper + query_norm[:, None] * metadata["rho"][None, :] / SCALE
                upper = run_stage("residual_compensation", add_residual)
            elif method != "Q2_B2r64_Q64":
                raise ValueError(method)
    scores = run_stage("softmax_and_query_aggregation", lambda: aggregate_scores(upper))
    # Preserve the reference's deterministic CPU tie-breaking and include D2H/sync cost.
    blocks = run_stage("topk_cpu_including_score_d2h", lambda: select_scores(scores.cpu().numpy(), BLOCK_BUDGET))
    run_stage("block_to_token_index_cpu", lambda: indices_from_blocks(blocks))
    return blocks


def timed_selector(q, metadata, method) -> dict:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    cpu_start = time.perf_counter_ns()
    blocks = score_selector(q, metadata, method)
    end.record()
    end.synchronize()
    return {
        "cuda_ms": float(start.elapsed_time(end)),
        "cpu_wall_ms": (time.perf_counter_ns() - cpu_start) / 1e6,
        "explicit_final_synchronizations": 1,
        "implicit_score_d2h_synchronizations": 1,
        "selected_block_count": len(blocks),
    }


def phase_a_budgets() -> dict:
    values = {layer: [] for layer in (1, 2, 3)}
    with (SUMMARY / "phase_a_paired_differences.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["protocol"] == "formal_abba":
                values[int(row["layer"])].append(float(row["t_available_cuda_ms"]))
    return {layer: float(np.mean(samples)) for layer, samples in values.items()}


def summarize_timing(samples: list[dict], init_summary: dict) -> list[dict]:
    budgets = phase_a_budgets()
    rows = []
    for layer in (1, 2, 3):
        for method in COST_METHODS:
            group = [row for row in samples if row["layer"] == layer and row["method"] == method]
            cuda = np.asarray([row["cuda_ms"] for row in group], dtype=np.float64)
            cpu = np.asarray([row["cpu_wall_ms"] for row in group], dtype=np.float64)
            init_ms = init_summary[layer]["total_initialization_ms"]
            query_count = 4096 if method == "Q1_Q4096" else 64
            dimension = 256 if method.startswith("Q1") else RANK
            unique_metadata_bytes = 2 * 256 * dimension * 4 + (256 * 4 if method.startswith("Q3") else 0)
            if method.startswith(("Q2", "Q3")):
                unique_metadata_bytes += 256 * RANK * 4  # Projection basis.
            operand_read_bytes = query_count * 256 * dimension * 2 * 4
            if method.startswith("Q3"):
                operand_read_bytes += query_count * 256 * 4
            rows.append({
                "frame": 7, "layer": layer, "method": method, "n": len(group),
                "cuda_ms_mean": float(cuda.mean()), "cuda_ms_std": float(cuda.std(ddof=1)),
                "cuda_ms_p50": float(np.quantile(cuda, 0.5)), "cuda_ms_p90": float(np.quantile(cuda, 0.9)),
                "cuda_ms_p99": float(np.quantile(cuda, 0.99)), "cuda_ms_min": float(cuda.min()),
                "cuda_ms_max": float(cuda.max()), "cpu_wall_ms_mean": float(cpu.mean()),
                "phase_a_t_available_cuda_ms": budgets[layer],
                "cuda_mean_minus_available_budget_ms": float(cuda.mean() - budgets[layer]),
                "metadata_initialization_ms": init_ms,
                "metadata_amortized_over_9_invariant_frames_ms": init_ms / 9,
                "cuda_mean_plus_amortized_initialization_ms": float(cuda.mean() + init_ms / 9),
                "query_logical_read_bytes": 4096 * 256 * 4,
                "metadata_unique_bytes": unique_metadata_bytes,
                "metadata_operand_logical_read_bytes": operand_read_bytes,
                "token_index_logical_write_bytes": BLOCK_BUDGET * 16 * 8,
                "logical_bytes_not_dram_traffic": True,
                "formal_path_accesses_only_q_and_metadata": True,
                "stage_synchronizations_in_formal_samples": False,
                "score_d2h_and_final_sync_included": True,
            })
    return rows


def metadata_from_projected_key(k: torch.Tensor, basis: torch.Tensor, block_tokens: torch.Tensor):
    def blocks(value):
        return value.index_select(0, block_tokens.reshape(-1)).reshape(256, 16, value.shape[-1])
    k_blocks = blocks(k)
    low = k @ basis
    low_blocks = blocks(low)
    residual = k - low @ basis.T
    rho = torch.linalg.vector_norm(residual, dim=1)
    rho = rho.index_select(0, block_tokens.reshape(-1)).reshape(256, 16).amax(dim=1)
    return k_blocks.amin(1), k_blocks.amax(1), low_blocks.amin(1), low_blocks.amax(1), rho


def timed_metadata_initialization(module, case, metadata, reference_k) -> tuple[list[dict], dict]:
    block_tokens = torch.from_numpy(BLOCK_TOKENS).cuda()
    samples = []
    for _ in range(13):
        stages = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        projected = module._separate_heads(module.k_proj(case["k"][:, :4096, :]), module.num_heads)
        end.record(); end.synchronize()
        stages.append(("key_projection", float(start.elapsed_time(end))))
        start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        start.record()
        module.freqs_cis = module.compute_cis(end_x=64, end_y=64).to(projected.device)
        complex_k = torch.view_as_complex(projected.float().reshape(*projected.shape[:-1], -1, 2))
        freqs = reshape_for_broadcast(module.freqs_cis, complex_k)
        k_rope = torch.view_as_real(complex_k * freqs).flatten(3).type_as(projected)[0, 0]
        end.record(); end.synchronize()
        stages.append(("key_rope", float(start.elapsed_time(end))))
        start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        start.record()
        metadata_from_projected_key(k_rope, metadata["basis"], block_tokens)
        end.record(); end.synchronize()
        stages.append(("metadata_build_full_low_and_residual", float(start.elapsed_time(end))))
        samples.append(stages)
    if not torch.equal(k_rope, reference_k):
        raise RuntimeError("Standalone condition K projection/RoPE is not bitwise identical")
    summary = {}
    for stage_index in range(3):
        values = np.asarray([sample[stage_index][1] for sample in samples[3:]], dtype=np.float64)
        summary[samples[0][stage_index][0]] = float(values.mean())
    summary["total_initialization_ms"] = float(sum(summary.values()))
    rows = [{
        "frame": 7, "stage": stage, "sample_index": index,
        "cuda_ms": value, "synchronized_diagnostic": True,
        "bitwise_key_match": True,
    } for index, sample in enumerate(samples[3:]) for stage, value in sample]
    return rows, summary


def main() -> None:
    predictor = p0.build_predictor("topk")
    predictor.eval()
    timing_samples, stage_rows, init_rows, init_summaries = [], [], [], {}
    with torch.inference_mode():
        for layer in (1, 2, 3):
            q, reference_k = load_qk(7, layer)
            metadata = load_metadata(layer)
            case = load_case(7, layer)
            module = predictor.memory_attention.layers[layer].cross_attn_image
            prepare_module(module, case)
            current_init_rows, init_summary = timed_metadata_initialization(
                module, case, metadata, reference_k,
            )
            init_rows.extend(current_init_rows)
            init_summaries[layer] = init_summary
            for method in COST_METHODS:
                for _ in range(3):
                    timed_selector(q, metadata, method)
                for sample_index in range(10):
                    timing_samples.append({
                        "frame": 7, "layer": layer, "method": method, "sample_index": sample_index,
                        **timed_selector(q, metadata, method),
                    })
                local_stages = []
                blocks = score_selector(q, metadata, method, stage_rows=local_stages)
                stage_rows.extend({"frame": 7, "layer": layer, **row} for row in local_stages)
                if len(blocks) != BLOCK_BUDGET:
                    raise RuntimeError("Selector budget mismatch")
            # One held-out Case verifies the timed implementation returns the audited selections.
            q_eval, _ = load_qk(12, layer)
            with np.load(SELECTIONS / f"f012_l{layer}.npz", allow_pickle=False) as source:
                for method in COST_METHODS:
                    actual = score_selector(q_eval, metadata, method)
                    expected = source[f"{method}_blocks"]
                    if not np.array_equal(actual, expected):
                        raise RuntimeError(f"Timed selector mismatch {method} F12 L{layer}")
            print(f"COST F7 L{layer}: four selectors + initialization complete", flush=True)
            del q, reference_k, metadata, case
            torch.cuda.empty_cache()
    write_csv(SUMMARY / "phase_c_selector_timing_samples.csv", timing_samples)
    write_csv(SUMMARY / "phase_c_selector_stage_diagnostic.csv", stage_rows)
    write_csv(SUMMARY / "phase_c_metadata_initialization_samples.csv", init_rows)
    timing_summary = summarize_timing(timing_samples, init_summaries)
    write_csv(SUMMARY / "phase_c_selector_cost_summary.csv", timing_summary)
    init_summary_rows = [{"frame": 7, "layer": layer, **values} for layer, values in init_summaries.items()]
    write_csv(SUMMARY / "phase_c_metadata_initialization_summary.csv", init_summary_rows)
    validation = {
        "phase": "C-cost", "formal_case": "F7-L1/L2/L3", "methods": list(COST_METHODS),
        "samples_per_method_layer": 10, "warmups_per_method_layer": 3,
        "formal_samples_include_query_projection_upper_softmax_topk_index_d2h_and_final_sync": True,
        "metadata_read_included_in_upper_bound": True,
        "metadata_initialization_measured_separately": True,
        "metadata_amortization_frames": 9,
        "held_out_selection_implementation_match": True,
        "standalone_condition_key_projection_rope_bitwise_match": True,
        "stage_diagnostic_not_additive_to_formal_timing": True,
        "logical_bytes_not_dram_traffic": True,
        "status": "PASS",
    }
    write_json(CORRECTNESS / "phase_c_cost_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    for row in timing_summary:
        print({key: row[key] for key in ("layer", "method", "cuda_ms_mean", "phase_a_t_available_cuda_ms", "cuda_mean_minus_available_budget_ms")}, flush=True)


if __name__ == "__main__":
    main()
