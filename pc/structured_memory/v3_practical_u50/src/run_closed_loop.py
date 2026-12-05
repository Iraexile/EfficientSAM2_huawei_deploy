"""Execute MVP05 Phase-B causal DAVIS Train/Val tasks with atomic evidence."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from davis_runtime import run_video  # noqa: E402
from io_utils import canonical_hash, sha256_file, write_csv, write_json  # noqa: E402

EPS = 1e-12
CONFIGS = ["E0", "U50-O1", "U50-S256", "U50-S64"]
RESULTS = ROOT / "results" / "phase_b"
HISTORICAL = ROOT.parent / "v3_layer_sensitivity" / "src"
FEASIBILITY = ROOT.parent / "v3_feasibility_first"
DATASET_MANIFEST = FEASIBILITY / "manifests" / "dataset_manifest.json"
DATASET_CSV = FEASIBILITY / "manifests" / "dataset_manifest.csv"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def protocol() -> dict:
    return json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))


def manifests(subset: str) -> list[dict]:
    with DATASET_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["subset"] == subset and row["status"] == "PASS"]
    expected = protocol()["phase_b"]["development_sequences"] if subset == "train" else [
        line.strip() for line in (ROOT.parents[1] / "outputs" / "davis2017" / "DAVIS" / "ImageSets" / "2017" / "val.txt").read_text().splitlines() if line.strip()
    ]
    lookup = {row["sequence"]: row for row in rows}
    if set(expected) - set(lookup):
        raise RuntimeError(f"Dataset manifest misses {subset}: {sorted(set(expected) - set(lookup))}")
    ordered = [lookup[name] for name in expected]
    if subset == "train" and len(ordered) != 6:
        raise RuntimeError("Train requires the six preregistered videos")
    if subset == "val" and (len(ordered) != 30 or sum(int(row["object_count"]) for row in ordered) != 61):
        raise RuntimeError("Val requires 30 videos and 61 objects")
    return ordered


def source_hashes() -> dict:
    files = {
        "protocol": ROOT / "configs" / "protocol.json",
        "runner": HERE / "run_closed_loop.py",
        "adapter": HERE / "davis_runtime.py",
        "sampled_o1": HERE / "sampled_o1.py",
        "sampled_runtime": HERE / "sampled_runtime.py",
        "historical_block_selection": HISTORICAL / "block_selection.py",
        "historical_runtime": HISTORICAL / "runtime.py",
        "historical_closed_loop": HISTORICAL / "closed_loop.py",
        "historical_replay": HISTORICAL / "replay.py",
    }
    return {name: sha256_file(path) for name, path in files.items()}


def make_task(config_id: str, manifest: dict, sources: dict) -> dict:
    object_ids = [int(value) for value in manifest["first_frame_object_ids"].split(";")]
    identity = {
        "phase": "MVP05-Phase-B",
        "config_id": config_id,
        "subset": manifest["subset"],
        "sequence": manifest["sequence"],
        "object_ids": object_ids,
        "frame_count": int(manifest["frame_count"]),
        "budgets": [128, 128, 128, 128],
        "source_sha256": sources,
        "input_manifest_sha256": sha256_file(DATASET_MANIFEST),
    }
    identity["task_id"] = f"MVP05B__{manifest['subset']}__{config_id}__{manifest['sequence']}__{canonical_hash(identity)[:16]}"
    return identity


def evidence_dir(task: dict) -> Path:
    return RESULTS / "raw" / task["subset"] / task["config_id"] / task["sequence"]


def prediction_dir(task: dict) -> Path:
    return RESULTS / "predictions" / task["subset"] / task["config_id"] / task["sequence"]


def hash_predictions(path: Path, expected_names: list[str]) -> dict:
    expected = [f"{name}.png" for name in expected_names]
    actual = sorted(child.name for child in path.iterdir() if child.is_file()) if path.is_dir() else []
    if actual != expected:
        return {"valid": False, "reason": "PNG names/count differ", "file_count": len(actual)}
    digest = __import__("hashlib").sha256()
    total = 0
    for name in expected:
        payload = (path / name).read_bytes()
        digest.update(name.encode("utf-8"))
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
        total += len(payload)
    return {"valid": True, "file_count": len(expected), "bytes": total, "sha256": digest.hexdigest()}


def task_complete(task: dict) -> bool:
    try:
        summary = json.loads((evidence_dir(task) / "run_summary.json").read_text(encoding="utf-8"))
        names = [f"{index:05d}" for index in range(task["frame_count"])]
        published = hash_predictions(prediction_dir(task), names)
        return bool(
            summary["status"] == "PASS" and summary["task"] == task
            and published.get("valid") and summary["prediction"]["sha256"] == published["sha256"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def append_execution(task: dict, record: dict) -> None:
    path = RESULTS / "raw" / task["subset"] / "execution_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"time_utc": utc_now(), "task_id": task["task_id"], **record}, ensure_ascii=False, default=str) + "\n")


def relative_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    a, b = np.asarray(candidate, dtype=np.float32).ravel(), np.asarray(reference, dtype=np.float32).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + EPS))


def binary_iou(candidate: np.ndarray, reference: np.ndarray) -> float:
    a, b = np.asarray(candidate, dtype=bool), np.asarray(reference, dtype=bool)
    union = int((a | b).sum())
    return 1.0 if union == 0 else float(int((a & b).sum()) / union)


def maximum_streak(values: list[bool]) -> int:
    current = maximum = 0
    for value in values:
        current = current + 1 if value else 0
        maximum = max(maximum, current)
    return maximum


def compare_to_e0(candidate: dict, reference: dict) -> tuple[list[dict], list[dict], dict]:
    if candidate["frame_names"] != reference["frame_names"] or candidate["object_ids"] != reference["object_ids"]:
        raise RuntimeError("Candidate and E0 identities differ")
    rows = []
    for frame, frame_name in enumerate(candidate["frame_names"]):
        for obj_idx, object_id in enumerate(candidate["object_ids"]):
            actual_mask, reference_mask = candidate["masks"][frame, obj_idx], reference["masks"][frame, obj_idx]
            actual_logits, reference_logits = candidate["logits"][frame, obj_idx], reference["logits"][frame, obj_idx]
            actual_memory, reference_memory = candidate["memory"][frame][obj_idx], reference["memory"][frame][obj_idx]
            area, reference_area = int(actual_mask.sum()), int(reference_mask.sum())
            rows.append({
                "config_id": candidate["config_id"], "reference_config_id": "E0",
                "sequence": candidate["sequence"], "frame": frame, "frame_name": frame_name,
                "selector_active": frame >= 7, "obj_idx": obj_idx, "object_id": object_id,
                "mask_iou": binary_iou(actual_mask, reference_mask),
                "logits_relative_l2": relative_l2(actual_logits, reference_logits),
                "logits_max_absolute_error": float(np.abs(actual_logits - reference_logits).max()),
                "memory_encoder_relative_l2": relative_l2(actual_memory, reference_memory),
                "memory_encoder_max_absolute_error": float(np.abs(actual_memory - reference_memory).max()),
                "candidate_area": area, "reference_area": reference_area,
                "new_target_loss": bool(reference_area and not area),
            })
    fifo_rows = []
    if set(candidate["generated"]) != set(reference["generated"]) or set(candidate["consumed"]) != set(reference["consumed"]):
        raise RuntimeError("FIFO identities differ from E0")
    for (frame, obj_idx), layers in sorted(candidate["generated"].items()):
        for layer, actual in enumerate(layers):
            expected = reference["generated"][(frame, obj_idx)][layer]
            fifo_rows.append({
                "config_id": candidate["config_id"], "sequence": candidate["sequence"], "frame": frame,
                "selector_active": frame >= 7, "obj_idx": obj_idx, "object_id": candidate["object_ids"][obj_idx], "layer": layer,
                "feedback_type": "generated_fifo", "fifo_mask_jaccard": binary_iou(actual, expected),
                "candidate_kept_tokens": int(actual.sum()), "reference_kept_tokens": int(expected.sum()),
            })
    for (frame, obj_idx, layer), actual in sorted(candidate["consumed"].items()):
        expected = reference["consumed"][(frame, obj_idx, layer)]
        fifo_rows.append({
            "config_id": candidate["config_id"], "sequence": candidate["sequence"], "frame": frame,
            "selector_active": frame >= 7, "obj_idx": obj_idx, "object_id": candidate["object_ids"][obj_idx], "layer": layer,
            "feedback_type": "consumed_fifo", "fifo_mask_jaccard": binary_iou(actual, expected),
            "candidate_kept_tokens": int(actual.sum()), "reference_kept_tokens": int(expected.sum()),
        })
    summaries = {}
    for scope, selected in (("complete_video", rows), ("f7_to_end", [row for row in rows if row["selector_active"]])):
        ious = np.asarray([row["mask_iou"] for row in selected], dtype=np.float64)
        frame_means = [float(np.mean([row["mask_iou"] for row in selected if row["frame"] == frame])) for frame in sorted({row["frame"] for row in selected})]
        summaries[scope] = {
            "object_frame_pairs": len(selected), "mask_iou_macro_mean": float(ious.mean()),
            "mask_iou_min": float(ious.min()), "mask_iou_p10": float(np.quantile(ious, 0.1, method="linear")),
            "logits_relative_l2_mean": float(np.mean([row["logits_relative_l2"] for row in selected])),
            "logits_relative_l2_max": float(np.max([row["logits_relative_l2"] for row in selected])),
            "memory_encoder_relative_l2_mean": float(np.mean([row["memory_encoder_relative_l2"] for row in selected])),
            "memory_encoder_relative_l2_max": float(np.max([row["memory_encoder_relative_l2"] for row in selected])),
            "new_target_loss_count": int(sum(row["new_target_loss"] for row in selected)),
            "max_consecutive_frames_video_macro_iou_below_0p90": maximum_streak([value < 0.90 for value in frame_means]),
            "persistence_definition": "Consecutive frames with unweighted video mean per-object reference-mask IoU below 0.90; diagnostic only.",
        }
    summaries["fifo"] = {
        kind: {
            "count": len(values := [row["fifo_mask_jaccard"] for row in fifo_rows if row["feedback_type"] == kind]),
            "jaccard_mean": float(np.mean(values)) if values else None,
            "jaccard_min": float(np.min(values)) if values else None,
        } for kind in ("generated_fifo", "consumed_fifo")
    }
    summaries["early_f0_f6"] = {
        "masks_bitwise_e0": bool(np.array_equal(candidate["masks"][:7], reference["masks"][:7])),
        "logits_bitwise_e0": bool(np.array_equal(candidate["logits"][:7], reference["logits"][:7])),
    }
    return rows, fifo_rows, summaries


def diagnostic_frames(frame_count: int) -> set[int]:
    last = frame_count - 1
    return {7, (last + 7) // 2, last}


def validate_result(result: dict, task: dict, published: dict, reference_summary: dict | None) -> dict:
    frames, objects = int(task["frame_count"]), len(task["object_ids"])
    expected_events = (frames - 7) * 4 * objects
    candidate = task["config_id"] != "E0"
    expected_diagnostics = len(diagnostic_frames(frames)) * 4 * 3 * objects if task["subset"] == "train" and task["config_id"] == "U50-O1" else 0
    checks = {
        "complete_video": len(result["frame_names"]) == frames,
        "object_identity": result["object_ids"] == task["object_ids"],
        "native_multiobject_shape": result["logits"].shape[:2] == (frames, objects),
        "all_logits_finite": bool(np.isfinite(result["logits"]).all()),
        "all_memory_finite": all(np.isfinite(value).all() for frames_map in result["memory"].values() for value in frames_map.values()),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "prediction_png_hash_valid": published.get("valid", False),
        "expected_attention_call_count": len(result["shape_rows"]) == (frames - 1) * 4 * objects,
        "expected_active_event_count": len(result["events"]) == expected_events,
        "expected_diagnostic_count": len(result["diagnostics"]) == expected_diagnostics,
        "non_overlap_packed_output": result["non_overlap_masks"],
        "no_score_v_projection_or_output": all(int(event["score_full_v_projection_count"]) == 0 and int(event["score_attention_output_count"]) == 0 and int(event["score_pv_flops"]) == 0 for event in result["events"]),
        "candidate_compact_k_projection_accounted": all(bool(event["formal_compact_k_projection_repeated"]) for event in result["events"]) if candidate else True,
        "diagnostics_excluded_from_formal_cost": all(not bool(event["diagnostic_cost_in_formal_accounting"]) for event in result["events"]),
    }
    if reference_summary is not None:
        checks["f0_f6_masks_bitwise_e0"] = reference_summary["early_f0_f6"]["masks_bitwise_e0"]
        checks["f0_f6_logits_bitwise_e0"] = reference_summary["early_f0_f6"]["logits_bitwise_e0"]
    return checks


def execute_task(task: dict, davis_root: Path) -> dict:
    config_id, sequence = task["config_id"], task["sequence"]
    output_dir = evidence_dir(task)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "task.json", task)
    append_execution(task, {"event": "started"})
    names = [f"{index:05d}" for index in range(task["frame_count"])]
    partial = RESULTS / "predictions" / ".partial" / f"{task['subset']}__{config_id}__{sequence}__{os.getpid()}"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        result = run_video(
            config_id=config_id, subset=task["subset"], sequence=sequence,
            davis_root=davis_root, prediction_root=partial,
            diagnostic_frames=diagnostic_frames(task["frame_count"]) if task["subset"] == "train" and config_id == "U50-O1" else set(),
        )
        png_valid = True
        for name in names:
            with Image.open(partial / sequence / f"{name}.png") as image:
                labels = np.asarray(image)
                png_valid &= labels.shape == result["masks"].shape[-2:]
                png_valid &= set(map(int, np.unique(labels))).issubset({0, *task["object_ids"]})
        if not png_valid:
            raise RuntimeError("Decoded prediction PNG geometry or object IDs invalid")
        partial_hash = hash_predictions(partial / sequence, names)
        final_dir = prediction_dir(task)
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        stale = None
        if final_dir.exists():
            stale = final_dir.with_name(final_dir.name + f".stale-{os.getpid()}")
            os.replace(final_dir, stale)
        os.replace(partial / sequence, final_dir)
        if stale is not None:
            shutil.rmtree(stale)
        published = hash_predictions(final_dir, names)
        if published != partial_hash:
            raise RuntimeError("Published prediction hash differs from partial output")
        result["published_prediction"] = published
        return result
    except Exception as exc:
        failure = {"time_utc": utc_now(), "task_id": task["task_id"], "exception_type": type(exc).__name__, "exception": str(exc), "traceback": traceback.format_exc()}
        write_json(output_dir / f"failure-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S')}.json", failure)
        append_execution(task, {"event": "exception", **failure})
        raise
    finally:
        if partial.exists():
            shutil.rmtree(partial)


def save_success(result: dict, task: dict, davis_root: Path, reference: dict | None = None) -> dict:
    output_dir = evidence_dir(task)
    if reference is None:
        frame_rows, fifo_rows, agreement = [], [], None
    else:
        frame_rows, fifo_rows, agreement = compare_to_e0(result, reference)
    checks = validate_result(result, task, result["published_prediction"], agreement)
    attention_rows = [{key: value for key, value in event.items() if key not in ("event", "block_ids")} for event in result["events"]]
    write_csv(output_dir / "reference_frame_metrics.csv", frame_rows)
    write_csv(output_dir / "fifo_metrics.csv", fifo_rows)
    write_csv(output_dir / "attention_active.csv", attention_rows)
    write_csv(output_dir / "attention_shapes.csv", result["shape_rows"])
    write_csv(output_dir / "selector_diagnostics.csv", result["diagnostics"])
    write_json(output_dir / "selection_events.json", result["events"])
    sum_field = lambda field: int(sum(int(row.get(field, 0) or 0) for row in attention_rows))
    per_layer = {}
    for layer in range(4):
        selected = [row for row in attention_rows if int(row["layer"]) == layer]
        values = [int(row["actual_nk"]) for row in selected]
        per_layer[str(layer)] = {
            "calls": len(selected), "actual_nk_mean": float(np.mean(values)),
            "actual_nk_min": min(values), "actual_nk_max": max(values),
            "main_qk_flops": sum(int(row["main_qk_flops"]) for row in selected),
            "main_pv_flops": sum(int(row["main_pv_flops"]) for row in selected),
            "selector_qk_flops": sum(int(row["selector_qk_flops"]) for row in selected),
        }
    summary = {
        "stage": f"MVP05-Phase-B-DAVIS-{task['subset']}",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "status_meaning": "Runtime/evidence correctness only; official quality is evaluated separately.",
        "task": task, "config_id": task["config_id"], "subset": task["subset"], "sequence": task["sequence"],
        "frames": len(result["frame_names"]), "object_ids": result["object_ids"], "budgets": result["budgets"],
        "checks": checks,
        "prediction": {**result["published_prediction"], "path": str(prediction_dir(task))},
        "condition_memory_sha256_before": result["condition_memory_sha256_before"],
        "condition_memory_sha256_after": result["condition_memory_sha256_after"],
        "selector_events": len(result["events"]), "diagnostic_rows": len(result["diagnostics"]),
        "main_qk_flops_f7_to_end": sum_field("main_qk_flops"),
        "main_pv_flops_f7_to_end": sum_field("main_pv_flops"),
        "selector_qk_flops_f7_to_end": sum_field("selector_qk_flops"),
        "selector_softmax_flops_f7_to_end": sum_field("selector_softmax_flops"),
        "selector_block_reduction_flops_f7_to_end": sum_field("selector_block_reduction_flops"),
        "q_projection_flops_f7_to_end": sum_field("q_projection_flops"),
        "score_k_projection_flops_f7_to_end": sum_field("score_k_projection_flops"),
        "main_k_projection_flops_f7_to_end": sum_field("main_k_projection_flops"),
        "main_v_projection_flops_f7_to_end": sum_field("main_v_projection_flops"),
        "out_projection_flops_f7_to_end": sum_field("out_projection_flops"),
        "score_full_v_projection_count": sum_field("score_full_v_projection_count"),
        "score_attention_output_count": sum_field("score_attention_output_count"),
        "per_layer_attention": per_layer, "reference_agreement": agreement,
        "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
        "provenance": {"davis_root": str(davis_root), "source_sha256": task["source_sha256"], "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"},
        "completed_at_utc": utc_now(),
    }
    write_json(output_dir / "run_summary.json", summary)
    append_execution(task, {"event": "finished", "status": summary["status"], "prediction_sha256": result["published_prediction"]["sha256"]})
    print(json.dumps({"task_id": task["task_id"], "status": summary["status"], "wall_time_s": result["wall_time_s_quality_only_not_profiling"]}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--subset", choices=["train", "val"], required=True)
    parser.add_argument("--sequences", help="Comma-separated subset of the frozen manifest")
    parser.add_argument("--configs", help="Comma-separated config IDs; E0 is added for dependent comparisons")
    args = parser.parse_args()
    davis_root = args.davis_root.resolve()
    rows = manifests(args.subset)
    if args.sequences:
        names = args.sequences.split(",")
        unknown = set(names) - {row["sequence"] for row in rows}
        if unknown:
            raise ValueError(f"Unknown {args.subset} sequences: {sorted(unknown)}")
        rows = [row for row in rows if row["sequence"] in names]
    selected = args.configs.split(",") if args.configs else CONFIGS
    if set(selected) - set(CONFIGS):
        raise ValueError("Unknown config IDs")
    if args.subset == "val" and any(config in ("U50-S256", "U50-S64") for config in selected):
        freeze_path = RESULTS / "candidate_freeze.json"
        freeze = json.loads(freeze_path.read_text(encoding="utf-8")) if freeze_path.is_file() else {}
        sampled = [config for config in selected if config in ("U50-S256", "U50-S64")]
        if sampled != [freeze.get("frozen_candidate")] or not freeze.get("train_screen_pass"):
            raise RuntimeError("A sampled Val run requires the single matching Train-frozen candidate")
    execution = list(dict.fromkeys(["E0", *selected]))
    sources = source_hashes()
    failures = []
    for manifest in rows:
        sequence = manifest["sequence"]
        tasks = {config: make_task(config, manifest, sources) for config in execution}
        incomplete = [config for config in selected if not task_complete(tasks[config])]
        if not incomplete:
            print(f"SKIP complete {args.subset}/{sequence}: {','.join(selected)}", flush=True)
            continue
        print(f"START {args.subset}/{sequence}: incomplete={','.join(incomplete)}", flush=True)
        try:
            reference = execute_task(tasks["E0"], davis_root)
            e0_summary = save_success(reference, tasks["E0"], davis_root)
            if e0_summary["status"] != "PASS":
                raise RuntimeError("E0 runtime gate failed")
        except Exception as exc:
            failures.append(tasks["E0"]["task_id"])
            print(f"E0 FAILED {sequence}: {exc}", flush=True)
            continue
        for config in selected:
            if config == "E0" or config not in incomplete:
                continue
            try:
                result = execute_task(tasks[config], davis_root)
                summary = save_success(result, tasks[config], davis_root, reference)
                if summary["status"] != "PASS":
                    failures.append(tasks[config]["task_id"])
                del result
            except Exception as exc:
                failures.append(tasks[config]["task_id"])
                print(f"{config} FAILED {sequence}: {exc}", flush=True)
        del reference
        torch.cuda.empty_cache()
    write_json(RESULTS / "raw" / args.subset / "last_failures.json", {"time_utc": utc_now(), "task_ids": failures})
    if failures:
        raise SystemExit(f"Completed with {len(failures)} failed tasks")
    print(f"{args.subset} requested tasks completed with runtime/evidence PASS", flush=True)


if __name__ == "__main__":
    main()
