"""V3-MVP02 Phase D: three authorized Top-K O1 18-frame closed loops.

D0 is an instrumented E0 control checked bitwise against the existing validated
MVP01/P0 baseline. Only D1, D2, and D3 are new candidate video runs.
"""
from __future__ import annotations

import hashlib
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
from src.closed_loop import install_phase_d_selector, install_phase_d_trace  # noqa: E402
from src.common import binary_metrics, boundary_f1, numpy_relative_l2, write_csv, write_json  # noqa: E402
from src.runtime import p0  # noqa: E402

OUT = HERE / "results" / "closed_loop"
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
ACTIVE = set(range(7, 18))
CONFIGS = {
    "D0_E0": [256, 256, 256, 256],
    "D1_Uniform_B75": [192, 192, 192, 192],
    "D2_Uniform_B62_5": [160, 160, 160, 160],
    "D3_Protect_L0": [256, 128, 128, 128],
}
CANDIDATES = ["D1_Uniform_B75", "D2_Uniform_B62_5", "D3_Protect_L0"]
MVP01_QUALITY = HERE.parent / "v3_selector" / "results" / "quality"


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum() / union)


def run_one(run_id: str) -> dict:
    budgets = CONFIGS[run_id]
    print(f"PHASE D START {run_id} budgets={budgets}", flush=True)
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    events, traces, generated, consumed, memory = [], {}, {}, {}, {}
    masks, logits = [], []
    restores = [
        install_phase_d_selector(predictor, budgets, events, frame_state, ACTIVE, consumed),
        install_phase_d_trace(predictor, frame_state, ACTIVE, traces),
    ]
    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        output = original_track_step(self, frame_idx, *args, **kwargs)
        stack = self.mem_info.get("mem_masks_stack", {}).get(0, [])
        if stack:
            generated[frame_idx] = [m.detach().cpu().numpy().copy() for m in stack[-1]]
        return output

    sb.SAM2Base.track_step = tracked_step
    condition_out = None
    condition_before = condition_after = None
    started = time.time()
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(VIDEO))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX,
            )
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(state, max_frame_num_to_track=17):
                current = video_res_masks[0, 0].detach().float().cpu().numpy().copy()
                logits.append(current)
                masks.append(current > 0)
                obj_output = state["output_dict_per_obj"][0]
                current_output = obj_output["cond_frame_outputs"].get(
                    frame_idx, obj_output["non_cond_frame_outputs"].get(frame_idx),
                )
                if current_output is not None and current_output.get("maskmem_features") is not None:
                    memory[frame_idx] = current_output["maskmem_features"].detach().float().cpu().numpy().copy()
                if frame_idx == 0:
                    condition_out = obj_output["cond_frame_outputs"][0]
                    condition_before = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
            if condition_out is None:
                raise RuntimeError("Conditioning memory missing")
            condition_after = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    finally:
        sb.SAM2Base.track_step = original_track_step
        for restore in reversed(restores):
            restore()
    result = {
        "run_id": run_id, "budgets": budgets, "masks": np.stack(masks), "logits": np.stack(logits),
        "events": events, "traces": traces, "generated": generated, "consumed": consumed,
        "memory": memory,
        "condition_memory_unmodified": bool(np.array_equal(condition_before, condition_after)),
        "condition_memory_sha256_before": sha256_array(condition_before),
        "condition_memory_sha256_after": sha256_array(condition_after),
        "wall_time_s_quality_only_not_profiling": time.time() - started,
    }
    save_raw(result)
    write_json(OUT / f"selection_events_{run_id}.json", events)
    print(f"PHASE D END {run_id} frames={len(masks)} events={len(events)}", flush=True)
    del predictor, state
    torch.cuda.empty_cache()
    return result


def save_raw(result: dict) -> None:
    arrays = {"masks": result["masks"], "logits": result["logits"]}
    for (frame, layer, stage), value in result["traces"].items():
        name = f"f{frame:03d}_memory_attention_output" if layer == -1 else f"f{frame:03d}_l{layer}_{stage}"
        arrays[name] = value
    for frame, value in result["memory"].items():
        arrays[f"f{frame:03d}_memory_encoder_output"] = value
    for frame, layers in result["generated"].items():
        for layer, value in enumerate(layers):
            arrays[f"f{frame:03d}_l{layer}_generated_fifo_mask"] = value
    for (frame, layer), value in result["consumed"].items():
        arrays[f"f{frame:03d}_l{layer}_consumed_fifo_mask"] = value
    np.savez_compressed(RAW / f"{result['run_id']}.npz", **arrays)


def p0_control(result: dict) -> dict:
    expected = np.load(P0_ROOT / "topk" / "video_res_masks.npz")["masks"]
    generated_checks = []
    for frame, layers in result["generated"].items():
        path = P0_ROOT / "topk" / "masks" / f"gen_f{frame:03d}_o0.npz"
        if path.exists():
            reference = np.load(path)
            generated_checks.extend(
                np.array_equal(actual, reference[f"layer{layer}"])
                for layer, actual in enumerate(layers)
            )
    consumed_checks = []
    for event in result["events"]:
        reference = np.load(P0_ROOT / "topk" / "masks" / f"consume_f{event['frame']:03d}_o0_l{event['layer']}.npy")
        consumed_checks.append(
            hashlib.sha256(reference.tobytes(order="C")).hexdigest() == event["smr_mask_sha256"]
        )
    checks = {
        "run_id": result["run_id"],
        "p0_final_masks_bitwise": bool(np.array_equal(result["masks"], expected)),
        "generated_fifo_count": len(generated_checks),
        "generated_fifo_bitwise": bool(all(generated_checks) and len(generated_checks) == 64),
        "consumed_fifo_count": len(consumed_checks),
        "consumed_fifo_bitwise": bool(all(consumed_checks) and len(consumed_checks) == 44),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "selector_event_count": len(result["events"]),
        "all_256_layers_original_without_probe": all(
            event["original_path"] and event["oracle_full_attention_probes"] == 0
            for event in result["events"] if event["block_budget"] == 256
        ),
    }
    historical_path = MVP01_QUALITY / "topk_E0_B100" / "video_res_masks.npz"
    if historical_path.exists():
        historical = np.load(historical_path)
        checks["mvp01_e0_masks_bitwise"] = bool(np.array_equal(result["masks"], historical["masks"]))
        checks["mvp01_e0_logits_bitwise"] = bool(np.array_equal(result["logits"], historical["logits"]))
    return checks


def recovery_episodes(ious: list[float]) -> list[dict]:
    episodes = []
    frame = 7
    while frame <= 17:
        if ious[frame] >= 0.98:
            frame += 1
            continue
        start = frame
        while frame <= 17 and ious[frame] < 0.98:
            frame += 1
        episodes.append({
            "start_frame": start, "last_low_iou_frame": frame - 1,
            "recovered_at_frame": frame if frame <= 17 else None,
            "frames_to_recovery": frame - start if frame <= 17 else None,
        })
    return episodes


def summarize(result: dict, frames: list[dict], feedback: list[dict], layers: list[dict]) -> dict:
    active_rows = [frames[frame] for frame in sorted(ACTIVE)]
    ious_all = [row["iou"] for row in frames]
    ious = [row["iou"] for row in active_rows]
    losses = [bool(row["new_target_loss"]) for row in active_rows]
    current = maximum = 0
    for loss in losses:
        current = current + 1 if loss else 0
        maximum = max(maximum, current)
    memory = [row["memory_encoder_relative_l2"] for row in active_rows]
    final_ma = [row["memory_attention_relative_l2"] for row in active_rows]
    generated = [row["fifo_mask_jaccard"] for row in feedback if row["feedback_type"] == "generated_fifo"]
    consumed = [row["fifo_mask_jaccard"] for row in feedback if row["feedback_type"] == "consumed_fifo"]
    summary = {
        "run_id": result["run_id"], "budgets": json.dumps(result["budgets"]),
        "total_condition_block_budget": sum(result["budgets"]),
        "selector_interval_mean_iou": float(np.mean(ious)),
        "selector_interval_median_iou": float(np.median(ious)),
        "selector_interval_min_iou": float(np.min(ious)),
        "selector_interval_p10_iou": float(np.quantile(ious, 0.1, method="linear")),
        "selector_interval_mean_dice": float(np.mean([row["dice"] for row in active_rows])),
        "selector_interval_mean_boundary_f1_tolerance2px": float(np.mean([row["boundary_f1_tolerance2px"] for row in active_rows])),
        "selector_interval_mean_logits_relative_l2": float(np.mean([row["mask_logits_relative_l2"] for row in active_rows])),
        "selector_interval_max_logits_relative_l2": float(np.max([row["mask_logits_relative_l2"] for row in active_rows])),
        "selector_interval_mean_abs_area_relative_deviation": float(np.mean([abs(row["area_relative_deviation"]) for row in active_rows])),
        "selector_interval_new_target_loss_count": int(sum(losses)),
        "max_consecutive_new_target_loss": int(maximum),
        "persistent_target_loss": bool(maximum >= 2),
        "worst_selector_frame": int(active_rows[int(np.argmin(ious))]["frame_id"]),
        "worst_selector_frame_iou": float(np.min(ious)),
        "frame7_iou": float(ious_all[7]), "frame14_iou": float(ious_all[14]),
        "frame15_iou": float(ious_all[15]), "frame16_iou": float(ious_all[16]), "frame17_iou": float(ious_all[17]),
        "recovery_episodes_threshold_0p98": recovery_episodes(ious_all),
        "memory_encoder_relative_l2_mean": float(np.mean(memory)),
        "memory_encoder_relative_l2_max": float(np.max(memory)),
        "memory_attention_relative_l2_mean": float(np.mean(final_ma)),
        "memory_attention_relative_l2_max": float(np.max(final_ma)),
        "generated_fifo_jaccard_mean": float(np.mean(generated)) if generated else None,
        "generated_fifo_jaccard_min": float(np.min(generated)) if generated else None,
        "consumed_fifo_jaccard_mean": float(np.mean(consumed)) if consumed else None,
        "consumed_fifo_jaccard_min": float(np.min(consumed)) if consumed else None,
        "local_ca_relative_l2_mean": float(np.mean([row["local_ca_relative_l2"] for row in layers])),
        "overall_ca_relative_l2_mean": float(np.mean([row["overall_ca_relative_l2"] for row in layers])),
        "selector_events": len(result["events"]),
        "oracle_full_attention_probes": int(sum(event["oracle_full_attention_probes"] for event in result["events"])),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
        "quality_reference": "E0 agreement, not ground-truth accuracy",
    }
    summary["quality_gate_pass"] = bool(
        summary["selector_interval_mean_iou"] >= 0.98
        and summary["selector_interval_min_iou"] >= 0.90
        and not summary["persistent_target_loss"]
    )
    return summary


def compare(candidate: dict, reference: dict) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    frames, feedback, layers, selection_dynamics = [], [], [], []
    is_self = candidate["run_id"] == reference["run_id"]
    for frame in range(18):
        mask = candidate["masks"][frame]
        ref_mask = reference["masks"][frame]
        primary = binary_metrics(mask, ref_mask)
        area = int(mask.sum())
        ref_area = int(ref_mask.sum())
        memory_error = 0.0 if is_self else numpy_relative_l2(candidate["memory"][frame], reference["memory"][frame])
        final_error = 0.0 if is_self or frame not in ACTIVE else numpy_relative_l2(
            candidate["traces"][(frame, -1, "memory_attention_output")],
            reference["traces"][(frame, -1, "memory_attention_output")],
        )
        frames.append({
            "run_id": candidate["run_id"], "frame_id": frame, "selector_active": frame in ACTIVE,
            **primary,
            "mask_logits_relative_l2": 0.0 if is_self else numpy_relative_l2(candidate["logits"][frame], reference["logits"][frame]),
            "mask_logits_max_absolute_error": 0.0 if is_self else float(np.abs(candidate["logits"][frame] - reference["logits"][frame]).max()),
            "boundary_f1_tolerance2px": 1.0 if is_self else boundary_f1(mask, ref_mask, tolerance=2),
            "candidate_area": area, "reference_area": ref_area,
            "area_absolute_deviation": area - ref_area,
            "area_relative_deviation": (area - ref_area) / ref_area if ref_area else (0.0 if area == 0 else None),
            "candidate_empty": not bool(area), "reference_empty": not bool(ref_area),
            "new_target_loss": bool(ref_area and not area),
            "memory_encoder_relative_l2": memory_error,
            "memory_encoder_max_absolute_error": 0.0 if is_self else float(np.abs(candidate["memory"][frame] - reference["memory"][frame]).max()),
            "memory_attention_relative_l2": final_error,
        })
    previous_blocks = {}
    for event in candidate["events"]:
        frame, layer = event["frame"], event["layer"]
        key = (frame, layer)
        if is_self:
            ca_error = layer_error = 0.0
        else:
            ca_error = numpy_relative_l2(candidate["traces"][(*key, "ca_output")], reference["traces"][(*key, "ca_output")])
            layer_error = numpy_relative_l2(candidate["traces"][(*key, "layer_output")], reference["traces"][(*key, "layer_output")])
        layers.append({
            "run_id": candidate["run_id"], "frame_id": frame, "layer_id": layer,
            **{k: v for k, v in event.items() if k not in ("block_ids", "event")},
            "overall_ca_relative_l2": ca_error,
            "overall_layer_output_relative_l2": layer_error,
            "local_error_reference": "candidate-current-state full attention; zero by construction for uncut original path",
            "overall_error_reference": "same-frame same-layer E0 output",
        })
        blocks = set(event["block_ids"])
        if layer in previous_blocks:
            previous = previous_blocks[layer]
            union = len(blocks | previous)
            selection_dynamics.append({
                "run_id": candidate["run_id"], "frame_id": frame, "layer_id": layer,
                "previous_frame": frame - 1,
                "selection_jaccard": len(blocks & previous) / union if union else 1.0,
                "new_block_count": len(blocks - previous), "evicted_block_count": len(previous - blocks),
            })
        previous_blocks[layer] = blocks
        if not is_self:
            consumed_jaccard = jaccard(candidate["consumed"][key], reference["consumed"][key])
            feedback.append({
                "run_id": candidate["run_id"], "frame_id": frame, "layer_id": layer,
                "feedback_type": "consumed_fifo", "fifo_mask_jaccard": consumed_jaccard,
                "candidate_kept_tokens": int(candidate["consumed"][key].sum()),
                "reference_kept_tokens": int(reference["consumed"][key].sum()),
            })
        elif frame in ACTIVE:
            feedback.append({
                "run_id": candidate["run_id"], "frame_id": frame, "layer_id": layer,
                "feedback_type": "consumed_fifo", "fifo_mask_jaccard": 1.0,
                "candidate_kept_tokens": int(candidate["consumed"][key].sum()),
                "reference_kept_tokens": int(candidate["consumed"][key].sum()),
            })
    for frame, actual_layers in candidate["generated"].items():
        if frame not in reference["generated"]:
            continue
        for layer, actual in enumerate(actual_layers):
            expected = reference["generated"][frame][layer]
            feedback.append({
                "run_id": candidate["run_id"], "frame_id": frame, "layer_id": layer,
                "feedback_type": "generated_fifo", "fifo_mask_jaccard": jaccard(actual, expected),
                "candidate_kept_tokens": int(actual.sum()), "reference_kept_tokens": int(expected.sum()),
            })
    return frames, feedback, layers, selection_dynamics, summarize(candidate, frames, feedback, layers)


def compute_rows(layer_rows: list[dict]) -> list[dict]:
    rows = []
    for run_id in CONFIGS:
        for frame in sorted(ACTIVE):
            selected = [row for row in layer_rows if row["run_id"] == run_id and row["frame_id"] == frame]
            if not selected:
                continue
            rows.append({
                "run_id": run_id, "frame_id": frame,
                "condition_tokens": sum(row["selected_condition_tokens"] for row in selected),
                "actual_nk_sum": sum(row["actual_nk"] for row in selected),
                "probe_nk_sum": sum(row["probe_nk"] for row in selected),
                "main_qk_flops": sum(row["main_qk_flops"] for row in selected),
                "main_pv_flops": sum(row["main_pv_flops"] for row in selected),
                "probe_qk_flops": sum(row["probe_qk_flops"] for row in selected),
                "probe_pv_flops": sum(row["probe_pv_flops"] for row in selected),
                "total_qk_flops_including_probe": sum(row["total_qk_flops_including_probe"] for row in selected),
                "total_pv_flops_including_probe": sum(row["total_pv_flops_including_probe"] for row in selected),
            })
            rows[-1]["main_qk_pv_flops"] = rows[-1]["main_qk_flops"] + rows[-1]["main_pv_flops"]
            rows[-1]["probe_qk_pv_flops"] = rows[-1]["probe_qk_flops"] + rows[-1]["probe_pv_flops"]
            rows[-1]["total_qk_pv_flops_including_probe"] = rows[-1]["main_qk_pv_flops"] + rows[-1]["probe_qk_pv_flops"]
    return rows


def main() -> None:
    started = time.time()
    reference = run_one("D0_E0")
    control = p0_control(reference)
    write_json(OUT / "d0_control_checks.json", control)
    required = [
        "p0_final_masks_bitwise", "generated_fifo_bitwise", "consumed_fifo_bitwise",
        "condition_memory_unmodified", "all_256_layers_original_without_probe",
        "mvp01_e0_masks_bitwise", "mvp01_e0_logits_bitwise",
    ]
    if not all(control.get(key) for key in required):
        raise RuntimeError(f"D0 control failed: {control}")
    all_frames, all_feedback, all_layers, all_dynamics, summaries = [], [], [], [], []
    frames, feedback, layers, dynamics, summary = compare(reference, reference)
    all_frames.extend(frames); all_feedback.extend(feedback); all_layers.extend(layers); all_dynamics.extend(dynamics); summaries.append(summary)
    for run_id in CANDIDATES:
        candidate = run_one(run_id)
        frames, feedback, layers, dynamics, summary = compare(candidate, reference)
        all_frames.extend(frames); all_feedback.extend(feedback); all_layers.extend(layers); all_dynamics.extend(dynamics); summaries.append(summary)
        write_csv(OUT / "per_frame_quality.csv", all_frames)
        write_csv(OUT / "feedback_metrics.csv", all_feedback)
        write_csv(OUT / "layer_metrics.csv", all_layers)
        write_csv(OUT / "selection_dynamics.csv", all_dynamics)
        write_csv(OUT / "closed_loop_summary.csv", summaries)
        write_csv(OUT / "compute_metrics.csv", compute_rows(all_layers))
        print(
            f"QUALITY {run_id} mean={summary['selector_interval_mean_iou']:.6f} "
            f"min={summary['selector_interval_min_iou']:.6f} gate={summary['quality_gate_pass']}", flush=True,
        )
        del candidate
        torch.cuda.empty_cache()
    compute = compute_rows(all_layers)
    d2d3 = [row for row in compute if row["run_id"] in CANDIDATES[1:]]
    execution_checks = {
        "d0_control": control,
        "candidate_count": len(CANDIDATES),
        "all_18_frames": all(len(np.load(RAW / f"{run_id}.npz")["masks"]) == 18 for run_id in CONFIGS),
        "all_44_events": all(summary["selector_events"] == 44 for summary in summaries),
        "expected_probe_counts": {
            summary["run_id"]: summary["oracle_full_attention_probes"] for summary in summaries
        },
        "all_condition_memory_unmodified": all(summary["condition_memory_unmodified"] for summary in summaries),
        "all_outputs_finite": all(
            np.isfinite(np.load(RAW / f"{run_id}.npz")["logits"]).all() for run_id in CONFIGS
        ),
        "d2_d3_condition_tokens_10240_every_frame": all(row["condition_tokens"] == 10240 for row in d2d3) and len(d2d3) == 22,
        "only_authorized_candidate_configs": list(CANDIDATES),
        "quality_gate_unchanged": "F7-F17 mean IoU>=0.98, min IoU>=0.90, no >=2-frame new target loss",
    }
    execution_pass = all([
        all(control.get(key) for key in required), execution_checks["all_18_frames"],
        execution_checks["all_44_events"], execution_checks["all_condition_memory_unmodified"],
        execution_checks["all_outputs_finite"], execution_checks["d2_d3_condition_tokens_10240_every_frame"],
        execution_checks["expected_probe_counts"] == {"D0_E0": 0, "D1_Uniform_B75": 44, "D2_Uniform_B62_5": 44, "D3_Protect_L0": 33},
    ])
    validation = {
        "phase": "D", "status": "PASS" if execution_pass else "FAIL",
        "execution_status_not_quality_pass": True,
        "quality_reference": "E0 agreement; no ground truth",
        "flops_contract": "Per layer NQ=4096, D=256; QK=2*NQ*Nk*D and PV=2*NQ*Nk*D. Main compact and O1 probe reported separately and summed.",
        "full_budget_mass_contract": "256-budget layers use original path with no extra probe; local compression error and mass loss are zero by construction, complete condition mass is not separately measured; overall E0 drift is measured independently.",
        "checks": execution_checks,
        "candidates": summaries[1:],
        "c4": "NOT RUN", "profiling_or_speedup": "NOT RUN / NO CONCLUSION",
        "environment": environment(),
        "wall_time_s_quality_only_not_profiling": time.time() - started,
    }
    write_json(OUT / "validation.json", validation)
    print(json.dumps({"phase": "D", "status": validation["status"], "summaries": summaries}, indent=2), flush=True)
    if not execution_pass:
        raise SystemExit("Phase D execution/correctness gate failed")


if __name__ == "__main__":
    main()
