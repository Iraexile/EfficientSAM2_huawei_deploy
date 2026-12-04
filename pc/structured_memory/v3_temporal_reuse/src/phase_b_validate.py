"""Independent CSV/NPZ/JSON consistency checks for MVP04 Phase B."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .phase_b_common import (
    ACTIVE_FRAMES, CORRECTNESS, D3_RAW, E0_RAW, LAYERS, RAW, SUMMARY,
)
from .phase_b_closed_loop import RUN_ID, RUN_RAW
from .phase_b_analyze import QUALITY
from v3_mvp02_historical_src.block_selection import indices_from_blocks
from v3_mvp03_src.io_utils import write_json


def iou(candidate: np.ndarray, reference: np.ndarray) -> float:
    a, b = candidate.astype(bool), reference.astype(bool)
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum() / union)


def main() -> None:
    b0 = json.loads((CORRECTNESS / "phase_b_causal_validation.json").read_text(encoding="utf-8"))
    provenance = json.loads((CORRECTNESS / "phase_b_closed_loop_provenance.json").read_text(encoding="utf-8"))
    b1 = json.loads((CORRECTNESS / "phase_b_closed_loop_validation.json").read_text(encoding="utf-8"))
    gate = json.loads((CORRECTNESS / "phase_b_quality_gate.json").read_text(encoding="utf-8"))
    events = json.loads((RUN_RAW / f"selection_events_{RUN_ID}.json").read_text(encoding="utf-8"))
    frozen = np.genfromtxt(SUMMARY / "phase_b_frozen_replay_metrics.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    quality = np.genfromtxt(QUALITY / "phase_b_per_frame_quality.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")

    with np.load(RUN_RAW / f"{RUN_ID}.npz", allow_pickle=False) as rf_npz, \
            np.load(E0_RAW, allow_pickle=False) as e0_npz, np.load(D3_RAW, allow_pickle=False) as d3_npz:
        rf_masks, e0_masks, d3_masks = rf_npz["masks"], e0_npz["masks"], d3_npz["masks"]
        early_masks = np.array_equal(rf_masks[:7], e0_masks[:7])
        early_logits = np.array_equal(rf_npz["logits"][:7], e0_npz["logits"][:7])
        rf_ious = [iou(rf_masks[frame], e0_masks[frame]) for frame in ACTIVE_FRAMES]
        d3_ious = [iou(d3_masks[frame], e0_masks[frame]) for frame in ACTIVE_FRAMES]
        rf_csv = quality[(quality["run_id"] == "RF") & (quality["reference_run_id"] == "E0")]
        rf_csv = rf_csv[np.argsort(rf_csv["frame_id"])]
        csv_ious = rf_csv["iou"][7:].astype(float).tolist()
        iou_max_error = max(abs(a - b) for a, b in zip(rf_ious, csv_ious))
        finite_outputs = bool(np.isfinite(rf_npz["logits"]).all())

    f7_hashes = {
        event["layer"]: event["block_ids_sha256"] for event in events
        if event["frame"] == 7 and event["layer"] in LAYERS
    }
    token_counts = [
        sum(event["selected_condition_tokens"] for event in events if event["frame"] == frame)
        for frame in ACTIVE_FRAMES
    ]
    basis_b0 = {row["layer"]: row["basis_sha256"] for row in b0["basis_diagnostics"]}
    basis_b1 = {row["layer"]: row["basis_sha256"] for row in provenance["basis_rows"]}
    mean_delta = float(np.mean(rf_ious) - np.mean(d3_ious))
    min_delta = float(np.min(rf_ious) - np.min(d3_ious))
    streak = current = 0
    for value in rf_ious:
        current = current + 1 if value < 0.90 else 0
        streak = max(streak, current)
    rf_losses = sum(bool(e0_masks[frame].any() and not rf_masks[frame].any()) for frame in ACTIVE_FRAMES)
    d3_losses = sum(bool(e0_masks[frame].any() and not d3_masks[frame].any()) for frame in ACTIVE_FRAMES)
    expected_screen = bool(mean_delta >= -0.01 and min_delta >= -0.02 and rf_losses <= d3_losses and streak < 2)
    frozen_f7_hashes = {}
    frozen_f7_blocks = {}
    for layer in LAYERS:
        with np.load(RAW / "phase_b_causal_frozen_selections" / f"f007_l{layer}.npz", allow_pickle=False) as source:
            frozen_f7_blocks[layer] = source["rf_blocks"].copy()
        frozen_f7_hashes[layer] = hashlib.sha256(indices_from_blocks(frozen_f7_blocks[layer]).tobytes()).hexdigest()
    real_f7_blocks = {event["layer"]: np.asarray(event["block_ids"], dtype=np.int64) for event in events if event["frame"] == 7 and event["layer"] in LAYERS}
    l3_intersection = len(set(frozen_f7_blocks[3]) & set(real_f7_blocks[3]))
    checks = {
        "b0_pass": b0["status"] == "PASS",
        "b1_pass": b1["status"] == "PASS",
        "f0_f6_masks_bitwise": early_masks,
        "f0_f6_logits_bitwise": early_logits,
        "basis_bitwise_across_independent_runs": basis_b0 == basis_b1,
        "all_44_events": len(events) == 44,
        "all_10240_condition_tokens": set(token_counts) == {10240},
        "three_f7_selector_calls": sum(event["selector_called"] for event in events) == 3,
        "all_reuse_hashes_match_f7": all(event["block_ids_sha256"] == f7_hashes[event["layer"]] for event in events if event["layer"] in LAYERS),
        "all_frozen_rows_33": len(frozen) == 33,
        "all_frozen_sources_f7": all(int(row["selection_source_frame"]) == 7 for row in frozen),
        "frozen_f7_l1_l2_match_real_rf": all(frozen_f7_hashes[layer] == f7_hashes[layer] for layer in (1, 2)),
        "real_f7_l3_legal_despite_upstream_trajectory_difference": len(real_f7_blocks[3]) == len(set(real_f7_blocks[3].tolist())) == 128,
        "per_frame_iou_csv_recomputed": iou_max_error <= 1e-15,
        "quality_mean_recomputed": abs(float(np.mean(rf_ious)) - gate["rf_vs_e0"]["selector_interval_mean_iou"]) <= 1e-15,
        "quality_min_recomputed": abs(float(np.min(rf_ious)) - gate["rf_vs_e0"]["selector_interval_min_iou"]) <= 1e-15,
        "mean_delta_recomputed": abs(mean_delta - gate["exploratory_screen"]["rf_mean_iou_minus_d3"]) <= 1e-15,
        "min_delta_recomputed": abs(min_delta - gate["exploratory_screen"]["rf_min_iou_minus_d3"]) <= 1e-15,
        "target_loss_counts_recomputed": rf_losses == gate["rf_vs_e0"]["selector_interval_new_target_loss_count"] and d3_losses == gate["d3_vs_e0"]["selector_interval_new_target_loss_count"],
        "four_frame_low_iou_streak_recomputed": streak == gate["rf_vs_e0"]["max_consecutive_iou_below_0p90"] == 4,
        "screen_fail_recomputed": not expected_screen and not gate["exploratory_quality_screen_pass"],
        "performance_not_run": not gate["performance_authorized"],
        "generalization_not_run": not gate["generalization_authorized"],
        "all_outputs_finite": finite_outputs,
    }
    result = {
        "phase": "MVP04-B-independent-validation",
        "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
        "rf_ious_f7_f17": rf_ious, "d3_ious_f7_f17": d3_ious,
        "per_frame_iou_csv_max_absolute_error": iou_max_error,
        "rf_mean_iou": float(np.mean(rf_ious)), "rf_min_iou": float(np.min(rf_ious)),
        "d3_mean_iou": float(np.mean(d3_ious)), "d3_min_iou": float(np.min(d3_ious)),
        "mean_delta": mean_delta, "min_delta": min_delta,
        "frozen_f7_l3_intersection_with_real_rf": l3_intersection,
        "frozen_f7_l3_difference_explanation": "Frozen states carry historical D3 upstream outputs; real F7 L3 sees RF L2 output. No cross-trajectory ID equality is required.",
        "validation_scope": "Independent NPZ/CSV/JSON consistency; no new model run and no ground-truth claim.",
    }
    write_json(CORRECTNESS / "phase_b_independent_validation.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError("Independent Phase B validation failed")


if __name__ == "__main__":
    main()
