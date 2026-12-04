"""MVP04: scheduled temporal selection reuse on frozen O1/Q2 traces."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .mvp03_bridge import MVP03  # noqa: F401
from v3_mvp03_src.d3_replay import RAW as MVP03_RAW
from v3_mvp03_src.io_utils import sha256_array, write_csv, write_json
from v3_mvp03_src.phase_a_timing import load_case, prepare_module
from v3_mvp03_src.phase_c_quest import output_metrics
from v3_mvp02_historical_src.block_selection import indices_from_blocks, make_result, select_scores
from v3_mvp02_historical_src.replay import oracle_scores
from v3_mvp02_historical_src.runtime import condition_forward, p0

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"
TRACE = MVP03_RAW / "phase_d_trace"
FRAMES = tuple(range(7, 18))
LAYERS = (1, 2, 3)
TRACES = ("O1", "Q2")
BLOCK_BUDGET = 128
NQ = 4096
D_MODEL = 256
POLICIES = {
    "R1": tuple(FRAMES),
    "R2": (7, 9, 11, 13, 15, 17),
    "R4": (7, 11, 15),
    "RF": (7,),
}


def latest_refresh_frame(frame: int, schedule: tuple[int, ...]) -> int:
    eligible = [source for source in schedule if source <= frame]
    if not eligible:
        raise ValueError(f"No cold-start refresh available for F{frame}")
    return max(eligible)


def selection_set_metrics(current: np.ndarray, reused: np.ndarray) -> dict:
    current_set, reused_set = set(current.tolist()), set(reused.tolist())
    if len(current_set) != BLOCK_BUDGET or len(reused_set) != BLOCK_BUDGET:
        raise ValueError("Every MVP04 Active Set must contain 128 unique Blocks")
    intersection = len(current_set & reused_set)
    union = len(current_set | reused_set)
    return {
        "recall_at_128": intersection / BLOCK_BUDGET,
        "jaccard": intersection / union,
        "new_blocks_vs_current": len(current_set - reused_set),
        "replaced_blocks_vs_current": len(reused_set - current_set),
    }


def load_trace(frame: int, layer: int) -> dict:
    with np.load(TRACE / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_cost_model() -> tuple[dict, list[dict]]:
    """Reuse historical costs only; no timing is performed in MVP04."""
    quick = read_csv(MVP03 / "results" / "summary" / "phase_a_quick_statistics.csv")
    q2_cost = read_csv(MVP03 / "results" / "summary" / "phase_c_selector_cost_summary.csv")
    costs = {}
    rows = []
    for trace in TRACES:
        for layer in LAYERS:
            if trace == "O1":
                selected = [
                    row for row in quick
                    if row["protocol"] == "quick" and int(row["layer"]) == layer
                    and int(row["frame"]) in (7, 12, 17)
                ]
                by_frame = {}
                for row in selected:
                    by_frame.setdefault(int(row["frame"]), {})[row["variant"]] = float(row["cuda_ms_mean"])
                increments = [values["A2"] - values["A1"] for values in by_frame.values()]
                if len(increments) != 3:
                    raise RuntimeError(f"Incomplete O1 cost source for L{layer}")
                per_call = float(np.mean(increments))
                initialization = 0.0
                source = "MVP03 Phase A quick A2-A1 mean over F7/F12/F17; probe-inclusive incremental path proxy"
                init_included = False
            else:
                selected = [
                    row for row in q2_cost
                    if int(row["layer"]) == layer and row["method"] == "Q2_B2r64_Q64"
                ]
                if len(selected) != 1:
                    raise RuntimeError(f"Incomplete Q2 cost source for L{layer}")
                per_call = float(selected[0]["cuda_ms_mean"])
                initialization = float(selected[0]["metadata_initialization_ms"])
                source = "MVP03 Phase C formal F7 Q2 CUDA mean; metadata initialization counted once per layer"
                init_included = True
            for policy, schedule in POLICIES.items():
                calls = len(schedule)
                sequence_cost = calls * per_call + initialization
                key = (trace, layer, policy)
                costs[key] = {
                    "per_call_ms": per_call,
                    "initialization_ms": initialization,
                    "calls": calls,
                    "sequence_ms": sequence_cost,
                    "amortized_ms": sequence_cost / len(FRAMES),
                }
                rows.append({
                    "demand_trace": trace, "layer": layer, "reuse_policy": policy,
                    "selector_calls_per_layer": calls, "frames_per_layer": len(FRAMES),
                    "selector_call_reduction_vs_r1": 1.0 - calls / len(FRAMES),
                    "historical_per_call_cuda_ms": per_call,
                    "one_time_metadata_initialization_ms": initialization,
                    "metadata_initialization_included": init_included,
                    "sequence_theoretical_selector_cuda_ms": sequence_cost,
                    "theoretical_amortized_selector_cuda_ms_per_frame": sequence_cost / len(FRAMES),
                    "cost_source": source,
                    "new_profiling_executed": False,
                    "not_an_end_to_end_latency_prediction": True,
                })
    return costs, rows


def make_selection(frame: int, layer: int, method: str, blocks: np.ndarray, case: dict):
    non_conditioning = int(case["mask"].sum()) + NQ + case["num_excl"]
    return make_result(
        inference_frame_id=frame, layer_id=layer, method=method,
        block_budget=len(blocks), token_indices=indices_from_blocks(blocks),
        block_ids=blocks, block_scores=None, non_conditioning_tokens=non_conditioning,
    )


def relative_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    a, b = candidate.float(), reference.float()
    return float(torch.linalg.vector_norm(a - b) / (torch.linalg.vector_norm(b) + 1e-12))


def mass_metrics(blocks: np.ndarray, oracle: dict, probabilities: torch.Tensor) -> dict:
    indices = torch.from_numpy(indices_from_blocks(blocks)).to(probabilities.device)
    token_mass = oracle["token_mass"]
    query_condition_mass = oracle["query_cond_mass"]
    condition_mean = float(query_condition_mass.mean())
    selected_mass = float(token_mass[indices].sum())
    selected_per_query = probabilities.index_select(1, indices).sum(dim=1)
    query_loss = query_condition_mass - selected_per_query
    return {
        "condition_attention_mass": condition_mean,
        "selected_attention_mass": selected_mass,
        "retained_condition_mass": selected_mass / condition_mean,
        "global_mass_loss": condition_mean - selected_mass,
        "query_mass_loss_p90": float(torch.quantile(query_loss, 0.9)),
        "query_mass_loss_p99": float(torch.quantile(query_loss, 0.99)),
        "query_mass_loss_max": float(query_loss.max()),
    }


def evaluate_case(frame: int, layer: int, predictor, costs: dict) -> tuple[list[dict], list[dict]]:
    case = load_case(frame, layer)
    module = predictor.memory_attention.layers[layer].cross_attn_image
    prepare_module(module, case)
    traces = {trace: load_trace(frame, layer) for trace in TRACES}
    all_blocks = np.arange(256, dtype=np.int64)
    full_selection = make_selection(frame, layer, "MVP04-Full-Reference", all_blocks, case)
    rows, audit_rows = [], []
    with torch.inference_mode():
        full_output, _, details = condition_forward(
            module, case["q"], case["k"], case["v"], case["num_excl"], layer,
            full_selection, capture_details=True,
        )
        oracle = oracle_scores(details["probabilities"], details["v_post_rope"])
        probabilities = details["probabilities"][0, 0]
        o1_recomputed = select_scores(oracle["o1"].cpu().numpy(), BLOCK_BUDGET)
        o1_match = np.array_equal(o1_recomputed, traces["O1"]["o1_blocks"])
        if not o1_match:
            raise RuntimeError(f"O1 trace mismatch F{frame} L{layer}")

        current_outputs, output_cache = {}, {}
        for trace in TRACES:
            current = traces[trace][f"{trace.lower()}_blocks"]
            selection = make_selection(frame, layer, f"{trace}-R1-current", current, case)
            output, _, _ = condition_forward(
                module, case["q"], case["k"], case["v"], case["num_excl"], layer, selection,
            )
            current_outputs[trace] = output
            output_cache[(trace, current.tobytes())] = output
            audit_rows.append({
                "frame": frame, "layer": layer, "demand_trace": trace,
                "trace_path": f"results/raw/phase_d_trace/f{frame:03d}_l{layer}.npz",
                "current_blocks_sha256": sha256_array(current),
                "current_score_sha256": sha256_array(traces[trace][f"{trace.lower()}_scores"]),
                "current_block_count": len(current), "current_unique_block_count": len(set(current.tolist())),
                "o1_oracle_bitwise_match": o1_match if trace == "O1" else None,
                "frozen_candidate_state_path": case["source_path"],
                "new_tensor_capture_required": False,
            })

        for trace in TRACES:
            current = traces[trace][f"{trace.lower()}_blocks"]
            previous_current = load_trace(frame - 1, layer)[f"{trace.lower()}_blocks"] if frame > FRAMES[0] else None
            for policy, schedule in POLICIES.items():
                source_frame = latest_refresh_frame(frame, schedule)
                if source_frame == frame:
                    selected = current.copy()
                else:
                    selected = load_trace(source_frame, layer)[f"{trace.lower()}_blocks"].copy()
                # The source is always the scheduled refresh, never an implicit previous-frame Oracle chain.
                if not np.array_equal(selected, load_trace(source_frame, layer)[f"{trace.lower()}_blocks"]):
                    raise RuntimeError(f"Selection provenance mismatch {trace} {policy} F{frame} L{layer}")
                cache_key = (trace, selected.tobytes())
                if cache_key not in output_cache:
                    selection = make_selection(frame, layer, f"{trace}-{policy}-from-F{source_frame}", selected, case)
                    output, _, _ = condition_forward(
                        module, case["q"], case["k"], case["v"], case["num_excl"], layer, selection,
                    )
                    output_cache[cache_key] = output
                output = output_cache[cache_key]
                full_metrics = output_metrics(output, full_output)
                cost = costs[(trace, layer, policy)]
                cumulative_calls = sum(source <= frame for source in schedule)
                prefix_frames = frame - FRAMES[0] + 1
                row = {
                    "demand_trace": trace, "reuse_policy": policy, "frame": frame, "layer": layer,
                    "selection_source_frame": source_frame, "is_refresh_frame": frame in schedule,
                    "frames_since_refresh": frame - source_frame,
                    "selected_block_ids": json.dumps(selected.tolist(), separators=(",", ":")),
                    "selected_blocks_sha256": sha256_array(selected),
                    "current_blocks_sha256": sha256_array(current),
                    **selection_set_metrics(current, selected),
                    "active_new_vs_previous_frame": (
                        len(set(current.tolist()) - set(previous_current.tolist())) if previous_current is not None else None
                    ),
                    "active_replaced_vs_previous_frame": (
                        len(set(previous_current.tolist()) - set(current.tolist())) if previous_current is not None else None
                    ),
                    **mass_metrics(selected, oracle, probabilities),
                    "selector_called": frame in schedule,
                    "selector_calls_cumulative": cumulative_calls,
                    "selector_calls_total_per_layer": cost["calls"],
                    "historical_per_call_cuda_ms": cost["per_call_ms"],
                    "one_time_metadata_initialization_ms": cost["initialization_ms"],
                    "prefix_amortized_selector_cuda_ms_per_frame_including_cold_start": (
                        cumulative_calls * cost["per_call_ms"] + cost["initialization_ms"]
                    ) / prefix_frames,
                    "theoretical_amortized_selector_cuda_ms_per_frame_including_cold_start": cost["amortized_ms"],
                    "theoretical_cost_not_new_profiling": True,
                    "actual_nk": int(make_selection(frame, layer, "audit", selected, case).actual_nk),
                    "output_relative_l2_to_current_trace": relative_l2(output, current_outputs[trace]),
                    "output_relative_l2_increment_to_full_vs_current_trace": (
                        full_metrics["output_relative_l2"] - relative_l2(current_outputs[trace], full_output)
                    ),
                    "f14_special_case": frame == 14,
                    "real_compact_attention_replay": True,
                    "new_video_or_profiling_executed": False,
                    **full_metrics,
                }
                rows.append(row)
    del case, details, oracle, probabilities, full_output, current_outputs, output_cache
    torch.cuda.empty_cache()
    return rows, audit_rows


def main() -> None:
    SUMMARY.mkdir(parents=True, exist_ok=True)
    CORRECTNESS.mkdir(parents=True, exist_ok=True)
    costs, cost_rows = build_cost_model()
    predictor = p0.build_predictor("topk")
    predictor.eval()
    rows, audit_rows = [], []
    for frame in FRAMES:
        for layer in LAYERS:
            current_rows, current_audit = evaluate_case(frame, layer, predictor, costs)
            rows.extend(current_rows)
            audit_rows.extend(current_audit)
            print(f"TEMPORAL REUSE F{frame} L{layer}: 2 traces x 4 policies complete", flush=True)
    write_csv(SUMMARY / "temporal_reuse_metrics.csv", rows)
    write_csv(SUMMARY / "temporal_reuse_cost_model.csv", cost_rows)
    write_csv(SUMMARY / "temporal_reuse_trace_audit.csv", audit_rows)
    validation = {
        "phase": "MVP04-A-temporal-reuse",
        "base_commit": "92f444f3d2268b24d6b57ef19a65d71003445d00",
        "frames": list(FRAMES), "layers": list(LAYERS), "traces": list(TRACES),
        "policies": {key: list(value) for key, value in POLICIES.items()},
        "row_count": len(rows), "expected_row_count": 264,
        "trace_audit_row_count": len(audit_rows), "expected_trace_audit_row_count": 66,
        "all_o1_traces_match_full_probe": all(row["o1_oracle_bitwise_match"] for row in audit_rows if row["demand_trace"] == "O1"),
        "all_selections_128_unique_blocks": all(row["current_unique_block_count"] == BLOCK_BUDGET for row in audit_rows),
        "all_selection_sources_causal": all(row["selection_source_frame"] <= row["frame"] for row in rows),
        "all_selection_sources_on_fixed_schedule": all(row["selection_source_frame"] in POLICIES[row["reuse_policy"]] for row in rows),
        "all_refresh_rows_exact": all(row["recall_at_128"] == 1.0 and row["jaccard"] == 1.0 for row in rows if row["is_refresh_frame"]),
        "all_r1_rows_exact": all(row["recall_at_128"] == 1.0 and row["output_relative_l2_to_current_trace"] == 0.0 for row in rows if row["reuse_policy"] == "R1"),
        "all_outputs_finite": all(row["output_finite"] for row in rows),
        "all_real_compact_replays_available": all(row["real_compact_attention_replay"] for row in rows),
        "selector_calls_per_layer": {policy: len(schedule) for policy, schedule in POLICIES.items()},
        "actual_profiling_executed": False, "new_video_closed_loop_executed": False,
        "real_cache_or_async_prefetch_executed": False,
        "d3_mvp02_quality_gate_pass": False,
    }
    validation["status"] = "PASS" if all([
        validation["row_count"] == 264, validation["trace_audit_row_count"] == 66,
        validation["all_o1_traces_match_full_probe"], validation["all_selections_128_unique_blocks"],
        validation["all_selection_sources_causal"], validation["all_selection_sources_on_fixed_schedule"],
        validation["all_refresh_rows_exact"], validation["all_r1_rows_exact"],
        validation["all_outputs_finite"], validation["all_real_compact_replays_available"],
    ]) else "FAIL"
    write_json(CORRECTNESS / "temporal_reuse_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("MVP04 temporal reuse validation failed")


if __name__ == "__main__":
    main()
