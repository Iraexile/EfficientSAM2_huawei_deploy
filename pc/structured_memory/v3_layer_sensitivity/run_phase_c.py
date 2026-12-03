"""V3-MVP02 Phase C: isolated F7/F14 single-layer causal interventions."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from src.assets import P0_ROOT, VIDEO, environment, sha256_array  # noqa: E402
from src.common import binary_metrics, boundary_f1, numpy_relative_l2, write_csv, write_json  # noqa: E402
from src.runtime import install_layer_budget_selector, p0  # noqa: E402
from src.trace import install_detailed_memory_trace, install_final_hook, install_reference_hooks  # noqa: E402

OUT = HERE / "results" / "sensitivity"
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
EPS = 1e-12
STAGES = ["layer_input", "self_delta", "self_residual", "ca_query", "ca_output", "residual_output", "ffn_delta", "layer_output"]


def error_row(candidate: np.ndarray, reference: np.ndarray) -> dict:
    delta = candidate.astype(np.float32) - reference.astype(np.float32)
    return {
        "relative_l2": numpy_relative_l2(candidate, reference),
        "rmse": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
        "delta_l2": float(np.linalg.norm(delta.ravel())),
        "reference_l2": float(np.linalg.norm(reference.ravel())),
        "max_absolute_error": float(np.abs(delta).max()),
        "bitwise": bool(np.array_equal(candidate, reference)),
    }


def run_one(frame: int, intervened_layer: int | None, mode: str, active_frames: set[int]) -> dict:
    run_id = "E0_" + mode if intervened_layer is None else f"F{frame:02d}_only_L{intervened_layer}"
    print(f"PHASE C START {run_id}", flush=True)
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    events, traces = [], {}
    reference_sink, final_sink = {}, {}
    restores = []
    budgets = [256] * 4 if intervened_layer is None else [128 if layer == intervened_layer else 256 for layer in range(4)]
    if mode == "detailed":
        restores.append(install_layer_budget_selector(
            predictor, budgets, events, frame_state, oracle_method="O1",
            active_frames=active_frames, capture_block_ids=True,
        ))
        restores.append(install_detailed_memory_trace(predictor, frame_state, active_frames, traces))
        restores.append(install_final_hook(predictor, frame_state, active_frames, final_sink))
    elif mode == "reference":
        restores.append(install_reference_hooks(predictor, frame_state, active_frames, reference_sink))
    else:
        raise ValueError(mode)

    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        return original_track_step(self, frame_idx, *args, **kwargs)

    sb.SAM2Base.track_step = tracked_step
    logits, masks = [], []
    condition_before = condition_after = None
    started = time.time()
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(VIDEO))
            predictor.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX)
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(state, max_frame_num_to_track=frame):
                current = video_res_masks[0, 0].detach().float().cpu().numpy().copy()
                logits.append(current)
                masks.append(current > 0)
                if frame_idx == 0:
                    condition = state["output_dict_per_obj"][0]["cond_frame_outputs"][0]
                    condition_before = condition["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
            condition_after = condition["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    finally:
        sb.SAM2Base.track_step = original_track_step
        for restore in reversed(restores):
            restore()
    expected = np.load(P0_ROOT / "topk" / "video_res_masks.npz")["masks"][:frame + 1]
    result = {
        "run_id": run_id, "frame": frame, "intervened_layer": intervened_layer,
        "mode": mode, "budgets": budgets, "events": events, "traces": traces,
        "reference_hooks": reference_sink, "final": final_sink,
        "logits": np.stack(logits), "masks": np.stack(masks),
        "condition_memory_unmodified": bool(np.array_equal(condition_before, condition_after)),
        "condition_memory_sha256_before": sha256_array(condition_before),
        "condition_memory_sha256_after": sha256_array(condition_after),
        "p0_final_masks_bitwise": bool(np.array_equal(np.stack(masks), expected)),
        "wall_time_s_quality_only_not_profiling": time.time() - started,
    }
    print(f"PHASE C END {run_id} events={len(events)}", flush=True)
    del predictor, state
    torch.cuda.empty_cache()
    return result


def validate_detailed_against_reference(reference: dict, detailed: dict) -> dict:
    common = []
    for frame in (7, 14):
        for layer in range(4):
            for stage in ("layer_input", "ca_output", "layer_output"):
                ordinary = reference["reference_hooks"][(frame, layer, stage)]
                traced = detailed["traces"][(frame, layer)][stage]
                common.append({"frame": frame, "layer": layer, "stage": stage, **error_row(traced, ordinary)})
        ordinary_final = reference["reference_hooks"][(frame, -1, "memory_attention_output")]
        traced_final = detailed["final"][frame]
        common.append({"frame": frame, "layer": -1, "stage": "memory_attention_output", **error_row(traced_final, ordinary_final)})
    checks = {
        "ordinary_reference_run": reference["run_id"], "detailed_e0_run": detailed["run_id"],
        "ordinary_p0_masks_bitwise": reference["p0_final_masks_bitwise"],
        "detailed_p0_masks_bitwise": detailed["p0_final_masks_bitwise"],
        "ordinary_detailed_masks_bitwise": bool(np.array_equal(reference["masks"], detailed["masks"])),
        "ordinary_detailed_logits_bitwise": bool(np.array_equal(reference["logits"], detailed["logits"])),
        "common_intermediates": common,
        "all_common_intermediates_bitwise": all(row["bitwise"] for row in common),
        "condition_memory_unmodified": detailed["condition_memory_unmodified"],
    }
    checks["status"] = "PASS" if all([
        checks["ordinary_p0_masks_bitwise"], checks["detailed_p0_masks_bitwise"],
        checks["ordinary_detailed_masks_bitwise"], checks["ordinary_detailed_logits_bitwise"],
        checks["all_common_intermediates_bitwise"], checks["condition_memory_unmodified"],
    ]) else "FAIL"
    return checks


def save_raw(result: dict) -> None:
    arrays = {"logits": result["logits"], "masks": result["masks"]}
    for (frame, layer), stages in result["traces"].items():
        for stage, value in stages.items():
            arrays[f"f{frame:02d}_l{layer}_{stage}"] = value
    for frame, value in result["final"].items():
        arrays[f"f{frame:02d}_memory_attention_output"] = value
    np.savez_compressed(RAW / f"{result['run_id']}.npz", **arrays)


def compare_candidate(candidate: dict, reference: dict) -> tuple[list[dict], dict, list[dict]]:
    frame = candidate["frame"]
    intervention = candidate["intervened_layer"]
    rows = []
    for layer in range(4):
        for stage in STAGES:
            actual = candidate["traces"][(frame, layer)][stage]
            expected = reference["traces"][(frame, layer)][stage]
            rows.append({
                "run_id": candidate["run_id"], "frame": frame, "intervened_layer": intervention,
                "observed_layer": layer, "stage": stage,
                "relative_layer_position": layer - intervention, **error_row(actual, expected),
            })
    final_metrics = error_row(candidate["final"][frame], reference["final"][frame])
    rows.append({
        "run_id": candidate["run_id"], "frame": frame, "intervened_layer": intervention,
        "observed_layer": 4, "stage": "memory_attention_output",
        "relative_layer_position": 4 - intervention, **final_metrics,
    })
    candidate_logits = candidate["logits"][frame]
    reference_logits = reference["logits"][frame]
    candidate_mask = candidate_logits > 0
    reference_mask = reference_logits > 0
    quality = binary_metrics(candidate_mask, reference_mask)
    logits_metrics = error_row(candidate_logits, reference_logits)
    events = candidate["events"]
    oracle_events = [event for event in events if event["method"] == "O1"]
    pre_intervention_bitwise = all(
        row["bitwise"] for row in rows
        if row["observed_layer"] < intervention and row["stage"] in STAGES
    )
    summary = {
        "run_id": candidate["run_id"], "frame": frame, "intervened_layer": intervention,
        "budget": 128, "iou": quality["iou"], "dice": quality["dice"],
        "boundary_f1_tolerance2px": boundary_f1(candidate_mask, reference_mask, tolerance=2),
        "mask_logits_relative_l2": logits_metrics["relative_l2"],
        "mask_logits_rmse": logits_metrics["rmse"],
        "mask_logits_max_absolute_error": logits_metrics["max_absolute_error"],
        "candidate_area": int(candidate_mask.sum()), "reference_area": int(reference_mask.sum()),
        "candidate_empty": not bool(candidate_mask.any()), "reference_empty": not bool(reference_mask.any()),
        "new_target_loss": bool(reference_mask.any() and not candidate_mask.any()),
        "memory_attention_relative_l2": final_metrics["relative_l2"],
        "memory_attention_rmse": final_metrics["rmse"],
        "local_ca_relative_l2": next(row["relative_l2"] for row in rows if row["observed_layer"] == intervention and row["stage"] == "ca_output"),
        "local_residual_relative_l2": next(row["relative_l2"] for row in rows if row["observed_layer"] == intervention and row["stage"] == "residual_output"),
        "local_ffn_delta_relative_l2": next(row["relative_l2"] for row in rows if row["observed_layer"] == intervention and row["stage"] == "ffn_delta"),
        "pre_intervention_features_bitwise": pre_intervention_bitwise,
        "p0_final_masks_bitwise": candidate["p0_final_masks_bitwise"],
        "condition_memory_unmodified": candidate["condition_memory_unmodified"],
        "event_count": len(events), "oracle_event_count": len(oracle_events),
        "oracle_layer": oracle_events[0]["layer"] if len(oracle_events) == 1 else None,
        "oracle_actual_nk": oracle_events[0]["actual_nk"] if len(oracle_events) == 1 else None,
        "wall_time_s_quality_only_not_profiling": candidate["wall_time_s_quality_only_not_profiling"],
        "quality_reference": "E0 agreement, not ground-truth accuracy",
    }
    event_rows = [{"run_id": candidate["run_id"], **event} for event in events]
    return rows, summary, event_rows


def main() -> None:
    started = time.time()
    ordinary = run_one(14, None, "reference", {7, 14})
    detailed = run_one(14, None, "detailed", {7, 14})
    controls = validate_detailed_against_reference(ordinary, detailed)
    write_json(OUT / "control_checks.json", controls)
    if controls["status"] != "PASS":
        raise RuntimeError("Detailed trace equivalence gate failed")
    save_raw(detailed)
    all_rows, summaries, event_rows = [], [], []
    for frame in (7, 14):
        for layer in range(4):
            candidate = run_one(frame, layer, "detailed", {frame})
            save_raw(candidate)
            rows, summary, events = compare_candidate(candidate, detailed)
            all_rows.extend(rows)
            summaries.append(summary)
            event_rows.extend(events)
            write_csv(OUT / "propagation_metrics.csv", all_rows)
            write_csv(OUT / "intervention_summary.csv", summaries)
            write_json(OUT / "selection_events.json", event_rows)
            print(f"QUALITY F{frame} L{layer} IoU={summary['iou']:.6f} logits_rel={summary['mask_logits_relative_l2']:.6f}", flush=True)
            del candidate
            torch.cuda.empty_cache()
    valid = (
        len(summaries) == 8 and controls["status"] == "PASS"
        and all(row["pre_intervention_features_bitwise"] for row in summaries)
        and all(row["condition_memory_unmodified"] for row in summaries)
        and all(row["event_count"] == 4 and row["oracle_event_count"] == 1 and row["oracle_layer"] == row["intervened_layer"] for row in summaries)
        and all(np.isfinite([row["iou"], row["mask_logits_relative_l2"], row["memory_attention_relative_l2"]]).all() for row in summaries)
    )
    validation = {
        "phase": "C", "status": "PASS" if valid else "FAIL",
        "intervention_count": len(summaries), "frames": [7, 14], "layers": [0, 1, 2, 3],
        "controls": controls, "c4_equal_amplitude_injection": "NOT RUN; only considered if C2 cannot distinguish local error from propagation sensitivity",
        "quality_reference": "E0 agreement; no ground truth", "phase_d": "NOT EXECUTED / NOT AUTHORIZED",
        "environment": environment(), "wall_time_s_quality_only_not_profiling": time.time() - started,
    }
    write_json(OUT / "validation.json", validation)
    print(json.dumps({"phase": "C", "status": validation["status"], "runs": len(summaries), "summaries": summaries}, indent=2), flush=True)
    if not valid:
        raise SystemExit("Phase C execution gate failed")


if __name__ == "__main__":
    main()
