"""Phase A real-video E0/fixed-ID/online-O1 timing boundary."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from .d3_replay import ACTIVE, BUDGETS, HISTORICAL_EVENTS, event_checks
from .historical import MVP02
from .io_utils import write_csv, write_json
from v3_mvp02_historical_src.assets import VIDEO  # noqa: E402
from v3_mvp02_historical_src.block_selection import indices_from_blocks, make_result  # noqa: E402
from v3_mvp02_historical_src.closed_loop import install_phase_d_selector  # noqa: E402
from v3_mvp02_historical_src.runtime import install_layer_budget_selector, p0  # noqa: E402

HERE = __import__("pathlib").Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results/summary"
CORRECTNESS = HERE / "results/correctness"
VARIANTS = ("E0", "D3-Fixed-ID", "D3-Online-O1")


def run_video(variant: str, repetition: int, expected_by_key) -> tuple[dict, list[dict], list[dict], list[dict]]:
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    events = []
    if variant == "D3-Online-O1":
        restore_selector = install_phase_d_selector(
            predictor, BUDGETS, events, frame_state, ACTIVE, {},
        )
    else:
        budgets = BUDGETS if variant == "D3-Fixed-ID" else [256] * 4

        def fixed_selector(frame, layer, non_conditioning, budget):
            reference = expected_by_key[(frame, layer)]
            blocks = np.asarray(reference["block_ids"], dtype=np.int64)
            return make_result(
                inference_frame_id=frame, layer_id=layer, method="D3-Fixed-ID",
                block_budget=budget, token_indices=indices_from_blocks(blocks),
                block_ids=blocks, block_scores=None, non_conditioning_tokens=non_conditioning,
            )

        restore_selector = install_layer_budget_selector(
            predictor, budgets, events, frame_state,
            selector=fixed_selector if variant == "D3-Fixed-ID" else None,
            active_frames=ACTIVE, capture_block_ids=True,
        )
    ma_records = []
    original_ma = predictor.memory_attention.forward

    def timed_ma(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        cpu_start = time.perf_counter_ns()
        output = original_ma(*args, **kwargs)
        end.record()
        end.synchronize()
        cpu_end = time.perf_counter_ns()
        ma_records.append({
            "repetition": repetition, "variant": variant, "frame": int(frame_state["frame"]),
            "cuda_ms": float(start.elapsed_time(end)), "cpu_wall_ms": (cpu_end - cpu_start) / 1e6,
            "boundary": "complete MemoryAttention; final CUDA Event synchronize included",
        })
        return output

    predictor.memory_attention.forward = timed_ma
    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        return original_track_step(self, frame_idx, *args, **kwargs)

    sb.SAM2Base.track_step = tracked_step
    masks, frame_records = [], []
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(VIDEO))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX,
            )
            torch.cuda.reset_peak_memory_stats()
            video_start = time.perf_counter_ns()
            previous = video_start
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(
                state, max_frame_num_to_track=17
            ):
                masks.append((video_res_masks[0, 0] > 0).detach().cpu().numpy().copy())
                now = time.perf_counter_ns()
                frame_records.append({
                    "repetition": repetition, "variant": variant, "frame": frame_idx,
                    "frame_cpu_wall_ms": (now - previous) / 1e6,
                    "boundary": "generator-yield wall time with synchronized MemoryAttention wrapper",
                })
                previous = now
            video_wall_ms = (time.perf_counter_ns() - video_start) / 1e6
    finally:
        sb.SAM2Base.track_step = original_track_step
        predictor.memory_attention.forward = original_ma
        restore_selector()
    actual_masks = np.stack(masks)
    reference_name = "D0_E0" if variant == "E0" else "D3_Protect_L0"
    with np.load(MVP02 / f"results/closed_loop/raw/{reference_name}.npz", allow_pickle=False) as source:
        masks_bitwise = bool(np.array_equal(actual_masks, source["masks"]))
    result = {
        "repetition": repetition, "variant": variant, "video_wall_ms": video_wall_ms,
        "frames": len(masks), "ma_call_count": len(ma_records),
        "expected_frames": 18, "expected_ma_call_count": 17,
        "ma_call_contract": "F0 has no MemoryAttention call; F1-F17 contribute exactly 17 calls",
        "selector_event_count": len(events), "final_masks_bitwise_historical": masks_bitwise,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_stream_id": torch.cuda.current_stream().stream_id,
        "temperature_gpu_c": "N/A: nvidia-smi unavailable in this environment",
        "gpu_frequency_mhz": "N/A: nvidia-smi unavailable in this environment",
        "model_build_and_video_decode_initialization_excluded": True,
    }
    result["status"] = "PASS" if (
        len(masks) == 18 and len(ma_records) == 17 and len(events) == 44 and masks_bitwise
    ) else "FAIL"
    print(
        f"VIDEO rep={repetition} {variant}: {video_wall_ms:.3f} ms, "
        f"MA={np.mean([r['cuda_ms'] for r in ma_records if r['frame'] in ACTIVE]):.3f} ms, "
        f"status={result['status']}", flush=True,
    )
    del predictor, state
    torch.cuda.empty_cache()
    return result, ma_records, frame_records, events


def distribution(values: list[float], prefix: str) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_mean": float(array.mean()), f"{prefix}_p50": float(np.quantile(array, 0.5)),
        f"{prefix}_min": float(array.min()), f"{prefix}_max": float(array.max()),
        f"{prefix}_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        f"{prefix}_cv": float(array.std(ddof=1) / array.mean()) if len(array) > 1 else 0.0,
    }


def main() -> None:
    expected_events = json.loads(HISTORICAL_EVENTS.read_text(encoding="utf-8"))
    expected_by_key = {(event["frame"], event["layer"]): event for event in expected_events}
    orders = [
        ("E0", "D3-Fixed-ID", "D3-Online-O1"),
        ("D3-Fixed-ID", "D3-Online-O1", "E0"),
        ("D3-Online-O1", "E0", "D3-Fixed-ID"),
    ]
    runs, ma_rows, frame_rows, event_rows = [], [], [], []
    for repetition, order in enumerate(orders):
        for variant in order:
            result, ma, frames, events = run_video(variant, repetition, expected_by_key)
            runs.append(result)
            ma_rows.extend(ma)
            frame_rows.extend(frames)
            if variant != "E0":
                event_rows.extend(event_checks(events, expected_events, result["variant"]))
    write_csv(SUMMARY / "phase_a_video_runs.csv", runs)
    write_csv(SUMMARY / "phase_a_video_memory_attention_times.csv", ma_rows)
    write_csv(SUMMARY / "phase_a_video_frame_times.csv", frame_rows)
    write_csv(CORRECTNESS / "phase_a_video_event_checks.csv", event_rows)
    summaries = []
    for variant in VARIANTS:
        selected = [run for run in runs if run["variant"] == variant]
        active_ma = [row["cuda_ms"] for row in ma_rows if row["variant"] == variant and row["frame"] in ACTIVE]
        active_frame = [row["frame_cpu_wall_ms"] for row in frame_rows if row["variant"] == variant and row["frame"] in ACTIVE]
        summaries.append({
            "variant": variant, "run_count": len(selected),
            **distribution([run["video_wall_ms"] for run in selected], "video_wall_ms"),
            **distribution(active_ma, "active_ma_cuda_ms_per_call"),
            **distribution(active_frame, "active_frame_cpu_wall_ms"),
        })
    write_csv(SUMMARY / "phase_a_video_statistics.csv", summaries)
    by_variant = {row["variant"]: row for row in summaries}
    budget = {
        "boundary": "real 18-frame video and complete MemoryAttention; independent from frozen single-layer boundary",
        "t_available_video_wall_ms_e0_minus_fixed": (
            by_variant["E0"]["video_wall_ms_mean"] - by_variant["D3-Fixed-ID"]["video_wall_ms_mean"]
        ),
        "t_available_complete_ma_cuda_ms_per_active_call_e0_minus_fixed": (
            by_variant["E0"]["active_ma_cuda_ms_per_call_mean"]
            - by_variant["D3-Fixed-ID"]["active_ma_cuda_ms_per_call_mean"]
        ),
        "online_o1_probe_inclusive_reported_separately": True,
        "not_addable_to_single_layer_budget": True,
    }
    write_json(SUMMARY / "phase_a_video_budget.json", budget)
    events_pass = all(
        all(value for key, value in row.items() if key.endswith("_match") or key.endswith("_bitwise"))
        for row in event_rows
    )
    validation = {
        "phase": "A-video", "status": "PASS" if all(run["status"] == "PASS" for run in runs) and events_pass else "FAIL",
        "run_count": len(runs), "expected_run_count": 9,
        "frames_per_run": 18, "memory_attention_calls_per_run": 17,
        "memory_attention_call_contract": "F0 has no MemoryAttention call; F1-F17 contribute exactly 17 calls",
        "balanced_latin_square_order": [list(order) for order in orders],
        "all_final_masks_bitwise_historical": all(run["final_masks_bitwise_historical"] for run in runs),
        "all_d3_event_checks_pass": events_pass,
        "synchronization_contract": "Every MemoryAttention call ends with CUDA Event synchronize; all variants share this instrumentation",
        "profiling_only_no_quality_rerun_claim": True,
        "temperature_frequency_unavailable_explicit": True,
    }
    write_json(CORRECTNESS / "phase_a_video_validation.json", validation)
    print(json.dumps({"validation": validation, "budget": budget}, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("Real-video timing validation failed")


if __name__ == "__main__":
    main()
