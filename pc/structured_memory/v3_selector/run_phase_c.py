"""Phase C: minimal 18-frame closed loops with candidate-state online Oracle.

Runs G0 Full and same-harness E0 controls for logits, then S1 B50 for both SMR
policies and one O1 B50 Top-K diagnostic. No historical future state is injected.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.assets import P0_ROOT, VIDEO, environment, sha256_array  # noqa: E402
from src.block_selection import indices_from_blocks, make_result, make_spatial_prior, select_spatial  # noqa: E402
from src.runtime import install_condition_selector, p0  # noqa: E402

OUT = HERE / "results" / "quality"
RAW = HERE / "results" / "raw"
for directory in (OUT, RAW):
    directory.mkdir(parents=True, exist_ok=True)
EPS = 1e-12
SELECTOR_FRAMES = list(range(7, 18))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def binary_metrics(candidate: np.ndarray, reference: np.ndarray) -> dict:
    intersection = int((candidate & reference).sum())
    union = int((candidate | reference).sum())
    dice_denominator = int(candidate.sum()) + int(reference.sum())
    return {
        "iou": 1.0 if union == 0 else intersection / union,
        "dice": 1.0 if dice_denominator == 0 else 2 * intersection / dice_denominator,
    }


def boundary(mask: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    eroded = -F.max_pool2d(-tensor, kernel_size=3, stride=1, padding=1)
    return (tensor - eroded)[0, 0].numpy() > 0.5


def dilate(mask: np.ndarray, tolerance: int = 2) -> np.ndarray:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    return F.max_pool2d(
        tensor, kernel_size=2 * tolerance + 1, stride=1, padding=tolerance,
    )[0, 0].numpy() > 0.5


def boundary_f1(candidate: np.ndarray, reference: np.ndarray, tolerance: int = 2) -> float:
    a = boundary(candidate)
    b = boundary(reference)
    if not a.any() and not b.any():
        return 1.0
    if not a.any() or not b.any():
        return 0.0
    precision = float((a & dilate(b, tolerance)).sum() / a.sum())
    recall = float((b & dilate(a, tolerance)).sum() / b.sum())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def relative_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    a = candidate.astype(np.float32, copy=False).ravel()
    b = reference.astype(np.float32, copy=False).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + EPS))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum() / union)


def run_one(policy: str, method: str, budget: int | None, capture_intermediates: bool = True) -> dict:
    run_id = f"{policy}_{method}" + ("" if budget is None else f"_B{budget * 100 // 256}")
    print(f"PHASE C START {run_id}", flush=True)
    predictor = p0.build_predictor(policy)
    predictor.eval()
    frame_state = {"frame": -1}
    events, attention_sink = [], []
    masks, logits = [], []
    generated, memory_outputs = {}, {}
    condition_memory_before = None
    condition_out = None
    restore = None
    if method in ("S1", "E0"):
        if method == "S1":
            condition_mask = np.load(P0_ROOT / "full" / "video_res_masks.npz")["masks"][0]
            prior = make_spatial_prior(condition_mask)
            blocks = select_spatial(prior, budget)
            token_indices = indices_from_blocks(blocks)
        else:
            blocks = np.arange(256, dtype=np.int64)
            token_indices = indices_from_blocks(blocks)

        def selector(frame, layer, non_conditioning):
            return make_result(
                inference_frame_id=frame, layer_id=layer, method=method,
                block_budget=budget, token_indices=token_indices, block_ids=blocks,
                block_scores=None, non_conditioning_tokens=non_conditioning,
            )

        restore = install_condition_selector(
            predictor, selector, events, frame_state,
            output_sink=attention_sink if capture_intermediates else None,
        )
    elif method == "O1":
        restore = install_condition_selector(
            predictor, None, events, frame_state, oracle_method="O1",
            output_sink=attention_sink if capture_intermediates else None,
            capture_block_ids=True,
        )
    elif method != "G0":
        raise ValueError(method)

    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        output = original_track_step(self, frame_idx, *args, **kwargs)
        mem_info = getattr(self, "mem_info", None)
        if mem_info is not None and 0 in mem_info.get("mem_masks_stack", {}):
            stack = mem_info["mem_masks_stack"][0]
            # Read the current stack tail after every track call. Some original
            # updates occur in place, so identity/length-only detection can miss one.
            if stack:
                generated[frame_idx] = [m.detach().cpu().numpy().copy() for m in stack[-1]]
        return output

    sb.SAM2Base.track_step = tracked_step
    started = time.time()
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(VIDEO))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX,
            )
            generator = (
                predictor.propagate_in_video(state, max_frame_num_to_track=17)
                if policy == "full" else
                predictor.propagate_in_video_wj(state, max_frame_num_to_track=17)
            )
            for frame_idx, _, video_res_masks in generator:
                current_logits = video_res_masks[0, 0].detach().float().cpu().numpy().copy()
                logits.append(current_logits)
                masks.append(current_logits > 0)
                obj_output = state["output_dict_per_obj"][0]
                current = obj_output["cond_frame_outputs"].get(
                    frame_idx, obj_output["non_cond_frame_outputs"].get(frame_idx),
                )
                if current is not None and current.get("maskmem_features") is not None:
                    memory_outputs[frame_idx] = current["maskmem_features"].detach().float().cpu().numpy().copy()
                if frame_idx == 0:
                    condition_out = obj_output["cond_frame_outputs"][0]
                    condition_memory_before = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
                print(f"{run_id} frame {frame_idx} area={int(masks[-1].sum())}", flush=True)
            if condition_out is None:
                raise RuntimeError("Conditioning memory missing")
            condition_memory_after = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    finally:
        sb.SAM2Base.track_step = original_track_step
        if restore is not None:
            restore()
    result = {
        "run_id": run_id, "policy": policy, "method": method, "budget": budget,
        "masks": np.stack(masks), "logits": np.stack(logits), "events": events,
        "attention": {(r["frame"], r["layer"]): r["output"] for r in attention_sink},
        "generated": generated, "memory": memory_outputs,
        "condition_memory_unmodified": np.array_equal(condition_memory_before, condition_memory_after),
        "condition_memory_sha256_before": sha256_array(condition_memory_before),
        "condition_memory_sha256_after": sha256_array(condition_memory_after),
        "wall_time_s": time.time() - started,
    }
    target = OUT / run_id
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / "video_res_masks.npz", masks=result["masks"], logits=result["logits"])
    (target / "selection_events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    print(f"PHASE C END {run_id} wall={result['wall_time_s']:.2f}s events={len(events)}", flush=True)
    del predictor, attention_sink, state
    torch.cuda.empty_cache()
    return result


def p0_control_checks(result: dict) -> dict:
    policy = result["policy"]
    reference = np.load(P0_ROOT / policy / "video_res_masks.npz")["masks"]
    checks = {
        "p0_final_masks_bitwise": bool(np.array_equal(result["masks"], reference)),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
    }
    if policy != "full":
        generated_checks = []
        for frame, layers in result["generated"].items():
            path = P0_ROOT / policy / "masks" / f"gen_f{frame:03d}_o0.npz"
            if path.exists():
                expected = np.load(path)
                generated_checks.extend(
                    np.array_equal(actual, expected[f"layer{layer}"])
                    for layer, actual in enumerate(layers)
                )
        consumed_checks = []
        for event in result["events"]:
            expected = np.load(P0_ROOT / policy / "masks" / f"consume_f{event['frame']:03d}_o0_l{event['layer']}.npy")
            digest = hashlib.sha256(expected.tobytes(order="C")).hexdigest()
            consumed_checks.append(digest == event["smr_mask_sha256"])
        checks.update({
            "p0_generated_fifo_bitwise": bool(all(generated_checks) and len(generated_checks) == 64),
            "p0_consumed_fifo_bitwise": bool(all(consumed_checks) and len(consumed_checks) == 44),
            "selector_event_count": len(result["events"]),
        })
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


def compare(result: dict, reference: dict, full: dict) -> tuple[list[dict], list[dict], dict]:
    per_frame, feedback = [], []
    ious = []
    for frame in range(18):
        primary = binary_metrics(result["masks"][frame], reference["masks"][frame])
        auxiliary = binary_metrics(result["masks"][frame], full["masks"][frame])
        ious.append(primary["iou"])
        area_candidate = int(result["masks"][frame].sum())
        area_reference = int(reference["masks"][frame].sum())
        memory_relative = None
        memory_maxabs = None
        if frame in result["memory"] and frame in reference["memory"]:
            memory_relative = relative_l2(result["memory"][frame], reference["memory"][frame])
            memory_maxabs = float(np.abs(result["memory"][frame] - reference["memory"][frame]).max())
        per_frame.append({
            "run_id": result["run_id"], "video_id": "bedroom18", "smr_policy": result["policy"],
            "selector_method": result["method"], "block_budget": result["budget"], "frame_id": frame,
            "selector_active": frame in SELECTOR_FRAMES,
            **primary, **{f"{key}_vs_g0": value for key, value in auxiliary.items()},
            "mask_logits_relative_l2": relative_l2(result["logits"][frame], reference["logits"][frame]),
            "mask_logits_relative_l2_vs_g0": relative_l2(result["logits"][frame], full["logits"][frame]),
            "mask_logits_max_absolute_error": float(np.abs(result["logits"][frame] - reference["logits"][frame]).max()),
            "boundary_f1_tolerance2px": boundary_f1(result["masks"][frame], reference["masks"][frame], tolerance=2),
            "candidate_area": area_candidate, "reference_area": area_reference,
            "area_absolute_error": area_candidate - area_reference,
            "area_relative_error": (area_candidate - area_reference) / area_reference if area_reference else (0.0 if area_candidate == 0 else None),
            "candidate_empty": not bool(area_candidate), "reference_empty": not bool(area_reference),
            "new_target_loss": not bool(area_candidate) and bool(area_reference),
            "memory_relative_l2": memory_relative, "memory_max_absolute_error": memory_maxabs,
        })
    for (frame, layer), output in sorted(result["attention"].items()):
        baseline = reference["attention"][(frame, layer)]
        event = next(e for e in result["events"] if e["frame"] == frame and e["layer"] == layer)
        reference_event = next(e for e in reference["events"] if e["frame"] == frame and e["layer"] == layer)
        feedback.append({
            "run_id": result["run_id"], "frame_id": frame, "layer_id": layer,
            "feedback_type": "attention", "attention_relative_l2": relative_l2(output, baseline),
            "attention_max_absolute_error": float(np.abs(output - baseline).max()),
            "candidate_nk": event["actual_nk"], "reference_nk": reference_event["actual_nk"],
            "nk_delta": event["actual_nk"] - reference_event["actual_nk"],
            "oracle_probe_relative_l2": event.get("oracle_probe_relative_l2"),
            "oracle_condition_attention_mass": event.get("oracle_condition_attention_mass"),
        })
    for frame, layers in sorted(result["generated"].items()):
        if frame not in reference["generated"]:
            continue
        for layer, actual in enumerate(layers):
            expected = reference["generated"][frame][layer]
            feedback.append({
                "run_id": result["run_id"], "frame_id": frame, "layer_id": layer,
                "feedback_type": "generated_smr_mask", "smr_mask_jaccard": jaccard(actual, expected),
                "candidate_kept_tokens": int(actual.sum()), "reference_kept_tokens": int(expected.sum()),
                "kept_token_delta": int(actual.sum()) - int(expected.sum()),
                "new_token_count": int((actual & ~expected).sum()),
                "evicted_token_count": int((expected & ~actual).sum()),
            })
    attention_rows = [r for r in feedback if r["feedback_type"] == "attention"]
    fifo_rows = [r for r in feedback if r["feedback_type"] == "generated_smr_mask"]
    summary = {"run_id": result["run_id"], "smr_policy": result["policy"], "selector_method": result["method"], "block_budget": result["budget"]}
    for scope, frames in (("full_video", list(range(18))), ("selector_interval", SELECTOR_FRAMES)):
        rows = [per_frame[f] for f in frames]
        scope_ious = [r["iou"] for r in rows]
        summary.update({
            f"{scope}_mean_iou": float(np.mean(scope_ious)),
            f"{scope}_median_iou": float(np.median(scope_ious)),
            f"{scope}_min_iou": float(np.min(scope_ious)),
            f"{scope}_p10_iou": float(np.quantile(scope_ious, 0.1, method="linear")),
            f"{scope}_mean_dice": float(np.mean([r["dice"] for r in rows])),
            f"{scope}_mean_logits_relative_l2": float(np.mean([r["mask_logits_relative_l2"] for r in rows])),
            f"{scope}_max_logits_relative_l2": float(np.max([r["mask_logits_relative_l2"] for r in rows])),
            f"{scope}_mean_boundary_f1_tolerance2px": float(np.mean([r["boundary_f1_tolerance2px"] for r in rows])),
            f"{scope}_mean_iou_vs_g0": float(np.mean([r["iou_vs_g0"] for r in rows])),
            f"{scope}_new_target_loss_count": sum(r["new_target_loss"] for r in rows),
        })
    losses = [bool(per_frame[f]["new_target_loss"]) for f in SELECTOR_FRAMES]
    max_consecutive = current = 0
    for loss in losses:
        current = current + 1 if loss else 0
        max_consecutive = max(max_consecutive, current)
    worst = min(SELECTOR_FRAMES, key=lambda f: ious[f])
    summary.update({
        "worst_selector_frame": worst, "worst_selector_frame_iou": ious[worst],
        "worst_frame_previous_iou": ious[worst - 1] if worst > 0 else None,
        "worst_frame_next_iou": ious[worst + 1] if worst < 17 else None,
        "frame14_iou": ious[14], "max_consecutive_new_target_loss": max_consecutive,
        "persistent_target_loss": max_consecutive >= 2,
        "recovery_episodes_threshold_0p98": recovery_episodes(ious),
        "attention_relative_l2_mean": float(np.mean([r["attention_relative_l2"] for r in attention_rows])) if attention_rows else None,
        "attention_relative_l2_max": float(np.max([r["attention_relative_l2"] for r in attention_rows])) if attention_rows else None,
        "smr_generated_mask_jaccard_mean": float(np.mean([r["smr_mask_jaccard"] for r in fifo_rows])) if fifo_rows else None,
        "smr_generated_mask_jaccard_min": float(np.min([r["smr_mask_jaccard"] for r in fifo_rows])) if fifo_rows else None,
        "selector_events": len(result["events"]),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "ground_truth_j": "N/A", "ground_truth_boundary_f": "N/A", "ground_truth_j_and_f": "N/A",
        "wall_time_s_quality_only_not_profiling": result["wall_time_s"],
    })
    summary["exploratory_quality_gate_pass"] = bool(
        summary["selector_interval_mean_iou"] >= 0.98
        and summary["selector_interval_min_iou"] >= 0.90
        and not summary["persistent_target_loss"]
    )
    return per_frame, feedback, summary


def self_summary(result: dict, full: dict) -> tuple[list[dict], dict]:
    per_frame = []
    for frame in range(18):
        auxiliary = binary_metrics(result["masks"][frame], full["masks"][frame])
        per_frame.append({
            "run_id": result["run_id"], "video_id": "bedroom18", "smr_policy": result["policy"],
            "selector_method": result["method"], "block_budget": result["budget"], "frame_id": frame,
            "selector_active": frame in SELECTOR_FRAMES, "iou": 1.0, "dice": 1.0,
            **{f"{key}_vs_g0": value for key, value in auxiliary.items()},
            "mask_logits_relative_l2": 0.0,
            "mask_logits_relative_l2_vs_g0": relative_l2(result["logits"][frame], full["logits"][frame]),
            "boundary_f1_tolerance2px": 1.0,
            "candidate_area": int(result["masks"][frame].sum()),
            "reference_area": int(result["masks"][frame].sum()),
            "area_absolute_error": 0, "area_relative_error": 0.0,
            "candidate_empty": not bool(result["masks"][frame].any()),
            "reference_empty": not bool(result["masks"][frame].any()), "new_target_loss": False,
        })
    summary = {
        "run_id": result["run_id"], "smr_policy": result["policy"], "selector_method": result["method"],
        "block_budget": result["budget"], "selector_interval_mean_iou": 1.0,
        "selector_interval_min_iou": 1.0, "selector_interval_mean_iou_vs_g0": float(np.mean([r["iou_vs_g0"] for r in per_frame[7:18]])),
        "exploratory_quality_gate_pass": True, "condition_memory_unmodified": result["condition_memory_unmodified"],
        "selector_events": len(result["events"]), "ground_truth_j": "N/A", "ground_truth_boundary_f": "N/A", "ground_truth_j_and_f": "N/A",
    }
    summary.update(p0_control_checks(result))
    return per_frame, summary


def main() -> None:
    started = time.time()
    all_frames, all_feedback, summaries, controls = [], [], [], []
    full = run_one("full", "G0", None, capture_intermediates=False)
    frames, summary = self_summary(full, full)
    all_frames.extend(frames)
    summaries.append(summary)
    controls.append({"run_id": full["run_id"], **p0_control_checks(full)})
    for policy in ("topk", "mtp"):
        reference = run_one(policy, "E0", 256)
        frames, summary = self_summary(reference, full)
        all_frames.extend(frames)
        summaries.append(summary)
        control = {"run_id": reference["run_id"], **p0_control_checks(reference)}
        controls.append(control)
        if not all(bool(value) for key, value in control.items() if key != "run_id" and key != "selector_event_count"):
            raise RuntimeError(f"Same-harness E0 control failed: {control}")
        candidates = [("S1", 128)] + ([("O1", 128)] if policy == "topk" else [])
        for method, budget in candidates:
            result = run_one(policy, method, budget)
            frames, feedback, summary = compare(result, reference, full)
            all_frames.extend(frames)
            all_feedback.extend(feedback)
            summaries.append(summary)
            controls.append({"run_id": result["run_id"], "condition_memory_unmodified": result["condition_memory_unmodified"], "selector_event_count": len(result["events"])})
            print(f"QUALITY {result['run_id']} selector mean IoU={summary['selector_interval_mean_iou']:.6f} min={summary['selector_interval_min_iou']:.6f} gate={summary['exploratory_quality_gate_pass']}", flush=True)
            del result
        del reference
    write_csv(OUT / "per_frame_quality.csv", all_frames)
    write_csv(OUT / "feedback_metrics.csv", all_feedback)
    write_csv(OUT / "closed_loop_summary.csv", summaries)
    (OUT / "control_checks.json").write_text(json.dumps(controls, indent=2), encoding="utf-8")
    (OUT / "run_summaries.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    candidates = [s for s in summaries if s["selector_method"] in ("S1", "O1")]
    valid = (
        len(summaries) == 6 and all(s["condition_memory_unmodified"] for s in summaries)
        and all(s["selector_events"] == 44 for s in candidates)
        and all(s["selector_interval_mean_iou"] is not None for s in candidates)
    )
    final = {
        "phase": "C", "status": "PASS" if valid else "FAIL",
        "runs": len(summaries), "candidate_runs": len(candidates),
        "scope": "S1 B50 Top-K/MTP and one candidate-state O1 B50 Top-K diagnostic",
        "gt_metrics": "N/A: no ground truth; IoU/Dice are reference agreement only",
        "boundary_tolerance_pixels": 2, "mask_threshold": "logits > 0",
        "empty_iou_dice_convention": "both empty=1; exactly one empty=0",
        "quality_gate": "selector F7-F17 mean IoU>=0.98, min IoU>=0.90, no >=2-frame new target loss",
        "candidates": [{key: s[key] for key in ("run_id", "selector_interval_mean_iou", "selector_interval_min_iou", "exploratory_quality_gate_pass", "worst_selector_frame")} for s in candidates],
        "environment": environment(), "wall_time_s": time.time() - started,
    }
    (HERE / "validation_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"PHASE C {final['status']} runs={len(summaries)} wall={final['wall_time_s']:.1f}s", flush=True)
    if not valid:
        raise SystemExit("Phase C execution gate failed")


if __name__ == "__main__":
    main()
