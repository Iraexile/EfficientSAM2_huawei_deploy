"""B2: closed-loop quality, feedback drift, and predeclared screening gates."""
from __future__ import annotations

import json

import numpy as np

from .phase_b_common import (
    ACTIVE_FRAMES, CORRECTNESS, D3_EVENTS, D3_RAW, E0_RAW, RAW,
    relative_l2,
)
from .phase_b_closed_loop import RUN_ID, RUN_RAW
from v3_mvp03_src.io_utils import write_csv, write_json
from v3_mvp02_historical_src.common import binary_metrics, boundary_f1

QUALITY = RAW.parent / "quality"


def load_run(path, events_path, run_id: str) -> dict:
    events = json.loads(events_path.read_text(encoding="utf-8"))
    result = {
        "run_id": run_id, "events": events, "traces": {}, "generated": {},
        "consumed": {}, "memory": {},
    }
    with np.load(path, allow_pickle=False) as source:
        result["masks"] = source["masks"].copy()
        result["logits"] = source["logits"].copy()
        for frame in range(18):
            result["memory"][frame] = source[f"f{frame:03d}_memory_encoder_output"].copy()
            generated = []
            for layer in range(4):
                key = f"f{frame:03d}_l{layer}_generated_fifo_mask"
                if key in source:
                    generated.append(source[key].copy())
            if generated:
                result["generated"][frame] = generated
            if frame in ACTIVE_FRAMES:
                result["traces"][(frame, -1, "memory_attention_output")] = source[f"f{frame:03d}_memory_attention_output"].copy()
                for layer in range(4):
                    result["traces"][(frame, layer, "ca_output")] = source[f"f{frame:03d}_l{layer}_ca_output"].copy()
                    result["traces"][(frame, layer, "layer_output")] = source[f"f{frame:03d}_l{layer}_layer_output"].copy()
                    result["consumed"][(frame, layer)] = source[f"f{frame:03d}_l{layer}_consumed_fifo_mask"].copy()
    return result


def maximum_streak(values: list[bool]) -> int:
    current = maximum = 0
    for value in values:
        current = current + 1 if value else 0
        maximum = max(maximum, current)
    return maximum


def screening_decision(rf: dict, d3: dict) -> dict:
    """The four exploratory criteria were fixed before the RF video run."""
    checks = {
        "mean_iou_delta_at_least_minus_0p01": rf["selector_interval_mean_iou"] - d3["selector_interval_mean_iou"] >= -0.01,
        "min_iou_delta_at_least_minus_0p02": rf["selector_interval_min_iou"] - d3["selector_interval_min_iou"] >= -0.02,
        "new_target_loss_not_above_d3": rf["selector_interval_new_target_loss_count"] <= d3["selector_interval_new_target_loss_count"],
        "no_two_consecutive_frames_below_0p90": rf["max_consecutive_iou_below_0p90"] < 2,
    }
    return {
        "checks": checks, "exploratory_quality_screen_pass": all(checks.values()),
        "rf_mean_iou_minus_d3": rf["selector_interval_mean_iou"] - d3["selector_interval_mean_iou"],
        "rf_min_iou_minus_d3": rf["selector_interval_min_iou"] - d3["selector_interval_min_iou"],
        "deployment_quality_claimed": False,
        "rf_d3_difference_is_not_reuse_only": True,
        "reason_rf_d3_not_reuse_only": "No new Q2-R1 closed loop; scoring mechanism and temporal reuse both differ.",
    }


def summarize(run_id: str, reference_id: str, frames: list[dict], feedback: list[dict], layers: list[dict]) -> dict:
    active = [frames[frame] for frame in ACTIVE_FRAMES]
    ious = np.asarray([row["iou"] for row in active], dtype=np.float64)
    losses = [bool(row["new_target_loss"]) for row in active]
    generated = [row["fifo_mask_jaccard"] for row in feedback if row["feedback_type"] == "generated_fifo"]
    consumed = [row["fifo_mask_jaccard"] for row in feedback if row["feedback_type"] == "consumed_fifo"]
    l0 = [row for row in layers if row["layer_id"] == 0]
    summary = {
        "run_id": run_id, "reference_run_id": reference_id,
        "selector_interval_mean_iou": float(ious.mean()),
        "selector_interval_median_iou": float(np.median(ious)),
        "selector_interval_min_iou": float(ious.min()),
        "selector_interval_p10_iou": float(np.quantile(ious, 0.1)),
        "selector_interval_mean_dice": float(np.mean([row["dice"] for row in active])),
        "selector_interval_mean_boundary_f1_tolerance2px": float(np.mean([row["boundary_f1_tolerance2px"] for row in active])),
        "selector_interval_mean_logits_relative_l2": float(np.mean([row["mask_logits_relative_l2"] for row in active])),
        "selector_interval_max_logits_relative_l2": float(np.max([row["mask_logits_relative_l2"] for row in active])),
        "selector_interval_mean_abs_area_relative_deviation": float(np.mean([abs(row["area_relative_deviation"]) for row in active])),
        "selector_interval_new_target_loss_count": int(sum(losses)),
        "max_consecutive_new_target_loss": maximum_streak(losses),
        "persistent_target_loss": maximum_streak(losses) >= 2,
        "max_consecutive_iou_below_0p90": maximum_streak([bool(value < 0.90) for value in ious]),
        "worst_selector_frame": int(active[int(ious.argmin())]["frame_id"]),
        "worst_selector_frame_iou": float(ious.min()),
        "frame7_iou": float(frames[7]["iou"]), "frame14_iou": float(frames[14]["iou"]),
        "frame15_iou": float(frames[15]["iou"]), "frame16_iou": float(frames[16]["iou"]),
        "frame17_iou": float(frames[17]["iou"]),
        "memory_encoder_relative_l2_mean": float(np.mean([row["memory_encoder_relative_l2"] for row in active])),
        "memory_encoder_relative_l2_max": float(np.max([row["memory_encoder_relative_l2"] for row in active])),
        "memory_attention_relative_l2_mean": float(np.mean([row["memory_attention_relative_l2"] for row in active])),
        "memory_attention_relative_l2_max": float(np.max([row["memory_attention_relative_l2"] for row in active])),
        "generated_fifo_jaccard_mean": float(np.mean(generated)) if generated else None,
        "generated_fifo_jaccard_min": float(np.min(generated)) if generated else None,
        "consumed_fifo_jaccard_mean": float(np.mean(consumed)) if consumed else None,
        "consumed_fifo_jaccard_min": float(np.min(consumed)) if consumed else None,
        "l0_local_ca_relative_l2_mean": float(np.mean([row["local_ca_relative_l2"] for row in l0])),
        "l1_l3_local_compact_attention_error_measured": run_id == "D3",
        "l1_l3_local_compact_attention_error_reason": (
            "Historical D3 used candidate-current-state full O1 probes."
            if run_id == "D3" else
            "Real RF path has no additional full-attention oracle; overall drift is measured instead."
        ),
        "overall_ca_relative_l2_mean": float(np.mean([row["overall_ca_relative_l2"] for row in layers])),
        "overall_layer_output_relative_l2_mean": float(np.mean([row["overall_layer_output_relative_l2"] for row in layers])),
        "selector_events": sum(row["frame_id"] in ACTIVE_FRAMES for row in layers),
        "oracle_full_attention_probes": int(sum(row["oracle_full_attention_probes"] for row in layers)),
        "quality_reference": "mask agreement with reference run, not ground-truth accuracy",
    }
    summary["original_quality_gate_pass"] = bool(
        summary["selector_interval_mean_iou"] >= 0.98
        and summary["selector_interval_min_iou"] >= 0.90
        and not summary["persistent_target_loss"]
    ) if reference_id == "E0" else None
    return summary


def compare(candidate: dict, reference: dict, reference_id: str):
    frames, feedback, layers = [], [], []
    for frame in range(18):
        mask, ref_mask = candidate["masks"][frame], reference["masks"][frame]
        area, ref_area = int(mask.sum()), int(ref_mask.sum())
        frames.append({
            "run_id": candidate["run_id"], "reference_run_id": reference_id,
            "frame_id": frame, "selector_active": frame in ACTIVE_FRAMES,
            **binary_metrics(mask, ref_mask),
            "mask_logits_relative_l2": relative_l2(candidate["logits"][frame], reference["logits"][frame]),
            "mask_logits_max_absolute_error": float(np.abs(candidate["logits"][frame] - reference["logits"][frame]).max()),
            "boundary_f1_tolerance2px": boundary_f1(mask, ref_mask, tolerance=2),
            "candidate_area": area, "reference_area": ref_area,
            "area_absolute_deviation": area - ref_area,
            "area_relative_deviation": (area - ref_area) / ref_area if ref_area else (0.0 if area == 0 else None),
            "candidate_empty": not bool(area), "reference_empty": not bool(ref_area),
            "new_target_loss": bool(ref_area and not area),
            "memory_encoder_relative_l2": relative_l2(candidate["memory"][frame], reference["memory"][frame]),
            "memory_encoder_max_absolute_error": float(np.abs(candidate["memory"][frame] - reference["memory"][frame]).max()),
            "memory_attention_relative_l2": relative_l2(
                candidate["traces"][(frame, -1, "memory_attention_output")],
                reference["traces"][(frame, -1, "memory_attention_output")],
            ) if frame in ACTIVE_FRAMES else None,
        })
    for event in candidate["events"]:
        frame, layer = event["frame"], event["layer"]
        key = (frame, layer)
        layers.append({
            "run_id": candidate["run_id"], "reference_run_id": reference_id,
            "frame_id": frame, "layer_id": layer,
            **{key: value for key, value in event.items() if key not in ("event", "block_ids")},
            "overall_ca_relative_l2": relative_l2(candidate["traces"][(*key, "ca_output")], reference["traces"][(*key, "ca_output")]),
            "overall_layer_output_relative_l2": relative_l2(candidate["traces"][(*key, "layer_output")], reference["traces"][(*key, "layer_output")]),
            "overall_error_reference": f"same-frame same-layer {reference_id} output",
        })
        feedback.append({
            "run_id": candidate["run_id"], "reference_run_id": reference_id,
            "frame_id": frame, "layer_id": layer, "feedback_type": "consumed_fifo",
            "fifo_mask_jaccard": jaccard_bool(candidate["consumed"][key], reference["consumed"][key]),
            "candidate_kept_tokens": int(candidate["consumed"][key].sum()),
            "reference_kept_tokens": int(reference["consumed"][key].sum()),
        })
    for frame, actual_layers in candidate["generated"].items():
        for layer, actual in enumerate(actual_layers):
            expected = reference["generated"][frame][layer]
            feedback.append({
                "run_id": candidate["run_id"], "reference_run_id": reference_id,
                "frame_id": frame, "layer_id": layer, "feedback_type": "generated_fifo",
                "fifo_mask_jaccard": jaccard_bool(actual, expected),
                "candidate_kept_tokens": int(actual.sum()), "reference_kept_tokens": int(expected.sum()),
            })
    return frames, feedback, layers, summarize(candidate["run_id"], reference_id, frames, feedback, layers)


def jaccard_bool(left: np.ndarray, right: np.ndarray) -> float:
    union = int((left | right).sum())
    return 1.0 if union == 0 else float((left & right).sum() / union)


def main() -> None:
    b0 = json.loads((CORRECTNESS / "phase_b_causal_validation.json").read_text(encoding="utf-8"))
    b1_path = CORRECTNESS / "phase_b_closed_loop_validation.json"
    if not b1_path.exists():
        raise RuntimeError("B1 correctness result is missing")
    b1 = json.loads(b1_path.read_text(encoding="utf-8"))
    if b0["status"] != "PASS" or b1["status"] != "PASS":
        raise RuntimeError("Causal/correctness gates have not passed")
    e0 = load_run(E0_RAW, D3_EVENTS, "E0")
    # E0 needs its own events: derive L0-L3 full-budget event shell from D3 keys
    # only for trace loading; it is never used as a candidate in the quality gate.
    d3 = load_run(D3_RAW, D3_EVENTS, "D3")
    rf = load_run(RUN_RAW / f"{RUN_ID}.npz", RUN_RAW / f"selection_events_{RUN_ID}.json", "RF")
    all_frames, all_feedback, all_layers, summaries = [], [], [], []
    for candidate, reference, reference_id in ((rf, e0, "E0"), (d3, e0, "E0"), (rf, d3, "D3")):
        frames, feedback, layers, summary = compare(candidate, reference, reference_id)
        all_frames.extend(frames); all_feedback.extend(feedback); all_layers.extend(layers); summaries.append(summary)
    rf_summary = next(row for row in summaries if row["run_id"] == "RF" and row["reference_run_id"] == "E0")
    d3_summary = next(row for row in summaries if row["run_id"] == "D3" and row["reference_run_id"] == "E0")
    screen = screening_decision(rf_summary, d3_summary)
    QUALITY.mkdir(parents=True, exist_ok=True)
    write_csv(QUALITY / "phase_b_per_frame_quality.csv", all_frames)
    write_csv(QUALITY / "phase_b_feedback_metrics.csv", all_feedback)
    write_csv(QUALITY / "phase_b_layer_metrics.csv", all_layers)
    write_csv(QUALITY / "phase_b_quality_summary.csv", summaries)
    authorized = b0["status"] == "PASS" and b1["status"] == "PASS" and screen["exploratory_quality_screen_pass"]
    gate = {
        "phase": "MVP04-B2", "causal_status": b0["status"], "correctness_status": b1["status"],
        "rf_vs_e0": rf_summary, "d3_vs_e0": d3_summary, "exploratory_screen": screen,
        "original_quality_gate_pass": rf_summary["original_quality_gate_pass"],
        "exploratory_quality_screen_pass": screen["exploratory_quality_screen_pass"],
        "performance_authorized": authorized, "generalization_authorized": authorized,
        "performance_and_generalization_status_if_unauthorized": "NOT RUN",
        "stop_fixed_full_set_reuse_if_quality_fails": not screen["exploratory_quality_screen_pass"],
        "maximum_one_followup_if_quality_fails": "L1-only temporal reuse hypothesis" if not screen["exploratory_quality_screen_pass"] else None,
        "f14_review_only": True, "deployment_quality_claimed": False,
    }
    write_json(CORRECTNESS / "phase_b_quality_gate.json", gate)
    print(json.dumps({
        "rf_mean_iou": rf_summary["selector_interval_mean_iou"],
        "rf_min_iou": rf_summary["selector_interval_min_iou"],
        "rf_worst_frame": rf_summary["worst_selector_frame"],
        "rf_f14_iou": rf_summary["frame14_iou"],
        "d3_mean_iou": d3_summary["selector_interval_mean_iou"],
        "d3_min_iou": d3_summary["selector_interval_min_iou"],
        "original_quality_gate_pass": gate["original_quality_gate_pass"],
        "exploratory_quality_screen_pass": gate["exploratory_quality_screen_pass"],
        "performance_authorized": authorized,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
