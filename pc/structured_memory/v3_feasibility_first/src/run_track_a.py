"""Execute the preregistered Track A DAVIS Val matrix with atomic outputs.

E0 is rebuilt in memory for each video that has unfinished dependent tasks. Large
logit/memory/FIFO tensors are compared immediately and then released; only PNGs
and scalar evidence are retained. A completed task is skipped only when its task
identity, source hashes and published prediction hash all match.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from davis_runtime import p0, run_video
from io_utils import sha256_file, write_csv, write_json
from run_development import provenance as base_provenance

EPS = 1e-12
CONFIG_ORDER = ["E0", "G0", "U50", "D2", "D3", "D1", "D4"]
PREDICTIONS = ROOT / "results" / "predictions" / "track_a"
RAW = ROOT / "results" / "raw" / "track_a"
EXECUTION_LOG = RAW / "execution_log.jsonl"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_protocol() -> dict:
    return json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))


def load_val_manifest() -> list[dict]:
    path = ROOT / "manifests" / "dataset_manifest.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["subset"] == "val"]
    if len(rows) != 30 or any(row["status"] != "PASS" for row in rows):
        raise RuntimeError("The validated Val manifest must contain exactly 30 PASS rows")
    return rows


def source_hashes() -> dict:
    files = {
        "protocol": ROOT / "configs" / "protocol.json",
        "runner": HERE / "run_track_a.py",
        "adapter": HERE / "davis_runtime.py",
        "development_gates": HERE / "run_development.py",
        "historical_selector": ROOT.parent / "v3_layer_sensitivity" / "src" / "closed_loop.py",
        "historical_runtime": ROOT.parent / "v3_layer_sensitivity" / "src" / "runtime.py",
        "historical_block_selection": ROOT.parent / "v3_layer_sensitivity" / "src" / "block_selection.py",
        "historical_replay": ROOT.parent / "v3_layer_sensitivity" / "src" / "replay.py",
    }
    return {name: sha256_file(path) for name, path in files.items()}


def make_task(config_id: str, manifest: dict, protocol: dict, sources: dict) -> dict:
    object_ids = [int(value) for value in manifest["first_frame_object_ids"].split(";")]
    identity = {
        "phase": "TrackA",
        "config_id": config_id,
        "subset": "val",
        "sequence": manifest["sequence"],
        "object_ids": object_ids,
        "frame_count": int(manifest["frame_count"]),
        "config": protocol["configs"][config_id],
        "config_sha256": canonical_hash(protocol["configs"][config_id]),
        "source_sha256": sources,
        "input_manifest_sha256": sha256_file(ROOT / "manifests" / "dataset_manifest.json"),
    }
    identity["task_id"] = (
        f"TrackA__{config_id}__{manifest['sequence']}__{canonical_hash(identity)[:16]}"
    )
    return identity


def evidence_dir(config_id: str, sequence: str) -> Path:
    return RAW / config_id / sequence


def prediction_sequence_dir(config_id: str, sequence: str) -> Path:
    return PREDICTIONS / config_id / sequence


def hash_prediction_sequence(path: Path, expected_names: list[str]) -> dict:
    expected = [f"{name}.png" for name in expected_names]
    actual = sorted(child.name for child in path.iterdir() if child.is_file()) if path.is_dir() else []
    if actual != expected:
        return {"valid": False, "reason": "PNG names/count differ", "file_count": len(actual)}
    digest = hashlib.sha256()
    total_bytes = 0
    for name in expected:
        payload = (path / name).read_bytes()
        digest.update(name.encode("utf-8"))
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
        total_bytes += len(payload)
    return {
        "valid": True,
        "file_count": len(expected),
        "bytes": total_bytes,
        "sha256": digest.hexdigest(),
    }


def task_complete(task: dict) -> bool:
    summary_path = evidence_dir(task["config_id"], task["sequence"]) / "run_summary.json"
    if not summary_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_names = [
            f"{index:05d}" for index in range(int(task["frame_count"]))
        ]
        published = hash_prediction_sequence(
            prediction_sequence_dir(task["config_id"], task["sequence"]), expected_names
        )
        return bool(
            summary.get("status") == "PASS"
            and summary.get("task") == task
            and published.get("valid")
            and summary.get("prediction", {}).get("sha256") == published["sha256"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def append_execution(record: dict) -> None:
    EXECUTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    with EXECUTION_LOG.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def relative_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    a = np.asarray(candidate, dtype=np.float32).ravel()
    b = np.asarray(reference, dtype=np.float32).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + EPS))


def binary_iou(candidate: np.ndarray, reference: np.ndarray) -> float:
    a = np.asarray(candidate, dtype=bool)
    b = np.asarray(reference, dtype=bool)
    union = int((a | b).sum())
    return 1.0 if union == 0 else float(int((a & b).sum()) / union)


def maximum_streak(values: list[bool]) -> int:
    current = maximum = 0
    for value in values:
        current = current + 1 if value else 0
        maximum = max(maximum, current)
    return maximum


def compare_to_e0(candidate: dict, reference: dict) -> tuple[list[dict], list[dict], dict]:
    if candidate["frame_names"] != reference["frame_names"]:
        raise RuntimeError("Candidate and E0 frame names differ")
    if candidate["object_ids"] != reference["object_ids"]:
        raise RuntimeError("Candidate and E0 object IDs differ")
    rows = []
    for frame, frame_name in enumerate(candidate["frame_names"]):
        for obj_idx, object_id in enumerate(candidate["object_ids"]):
            actual_mask = candidate["masks"][frame, obj_idx]
            reference_mask = reference["masks"][frame, obj_idx]
            actual_logits = candidate["logits"][frame, obj_idx]
            reference_logits = reference["logits"][frame, obj_idx]
            actual_memory = candidate["memory"][frame][obj_idx]
            reference_memory = reference["memory"][frame][obj_idx]
            area = int(actual_mask.sum())
            reference_area = int(reference_mask.sum())
            rows.append({
                "config_id": candidate["config_id"],
                "reference_config_id": "E0",
                "sequence": candidate["sequence"],
                "frame": frame,
                "frame_name": frame_name,
                "selector_active": frame >= 7,
                "obj_idx": obj_idx,
                "object_id": object_id,
                "mask_iou": binary_iou(actual_mask, reference_mask),
                "logits_relative_l2": relative_l2(actual_logits, reference_logits),
                "logits_max_absolute_error": float(np.abs(actual_logits - reference_logits).max()),
                "memory_encoder_relative_l2": relative_l2(actual_memory, reference_memory),
                "memory_encoder_max_absolute_error": float(np.abs(actual_memory - reference_memory).max()),
                "candidate_area": area,
                "reference_area": reference_area,
                "new_target_loss": bool(reference_area and not area),
            })

    fifo_rows = []
    if candidate["config_id"] != "G0":
        if set(candidate["generated"]) != set(reference["generated"]):
            raise RuntimeError("Generated FIFO frame/object keys differ from E0")
        if set(candidate["consumed"]) != set(reference["consumed"]):
            raise RuntimeError("Consumed FIFO frame/object/layer keys differ from E0")
        for (frame, obj_idx), layers in sorted(candidate["generated"].items()):
            for layer, actual in enumerate(layers):
                expected = reference["generated"][(frame, obj_idx)][layer]
                fifo_rows.append({
                    "config_id": candidate["config_id"], "reference_config_id": "E0",
                    "sequence": candidate["sequence"], "frame": frame,
                    "selector_active": frame >= 7, "obj_idx": obj_idx,
                    "object_id": candidate["object_ids"][obj_idx], "layer": layer,
                    "feedback_type": "generated_fifo", "fifo_mask_jaccard": binary_iou(actual, expected),
                    "candidate_kept_tokens": int(actual.sum()), "reference_kept_tokens": int(expected.sum()),
                })
        for (frame, obj_idx, layer), actual in sorted(candidate["consumed"].items()):
            expected = reference["consumed"][(frame, obj_idx, layer)]
            fifo_rows.append({
                "config_id": candidate["config_id"], "reference_config_id": "E0",
                "sequence": candidate["sequence"], "frame": frame,
                "selector_active": frame >= 7, "obj_idx": obj_idx,
                "object_id": candidate["object_ids"][obj_idx], "layer": layer,
                "feedback_type": "consumed_fifo", "fifo_mask_jaccard": binary_iou(actual, expected),
                "candidate_kept_tokens": int(actual.sum()), "reference_kept_tokens": int(expected.sum()),
            })

    summaries = {}
    for scope, selected in (
        ("complete_video", rows),
        ("f7_to_end", [row for row in rows if row["selector_active"]]),
    ):
        ious = np.asarray([row["mask_iou"] for row in selected], dtype=np.float64)
        frame_means = []
        for frame in sorted({row["frame"] for row in selected}):
            frame_means.append(float(np.mean([row["mask_iou"] for row in selected if row["frame"] == frame])))
        summaries[scope] = {
            "object_frame_pairs": len(selected),
            "mask_iou_macro_mean": float(ious.mean()),
            "mask_iou_min": float(ious.min()),
            "mask_iou_p10": float(np.quantile(ious, 0.1, method="linear")),
            "logits_relative_l2_mean": float(np.mean([row["logits_relative_l2"] for row in selected])),
            "logits_relative_l2_max": float(np.max([row["logits_relative_l2"] for row in selected])),
            "memory_encoder_relative_l2_mean": float(np.mean([row["memory_encoder_relative_l2"] for row in selected])),
            "memory_encoder_relative_l2_max": float(np.max([row["memory_encoder_relative_l2"] for row in selected])),
            "new_target_loss_count": int(sum(row["new_target_loss"] for row in selected)),
            "max_consecutive_frames_video_macro_iou_below_0p90": maximum_streak([value < 0.90 for value in frame_means]),
            "persistence_definition": "Consecutive frames with unweighted video mean of per-object reference-mask IoU below 0.90; diagnostic only.",
        }
    fifo_summary = {}
    for feedback_type in ("generated_fifo", "consumed_fifo"):
        values = [row["fifo_mask_jaccard"] for row in fifo_rows if row["feedback_type"] == feedback_type]
        fifo_summary[feedback_type] = {
            "count": len(values),
            "jaccard_mean": float(np.mean(values)) if values else None,
            "jaccard_min": float(np.min(values)) if values else None,
        }
    summaries["fifo"] = fifo_summary
    summaries["early_f0_f6"] = {
        "masks_bitwise_e0": bool(np.array_equal(candidate["masks"][:7], reference["masks"][:7])),
        "logits_bitwise_e0": bool(np.array_equal(candidate["logits"][:7], reference["logits"][:7])),
    }
    return rows, fifo_rows, summaries


def active_attention_rows(result: dict) -> list[dict]:
    rows = []
    if result["config_id"] == "G0":
        for shape in result["shape_rows"]:
            if shape["frame"] < 7:
                continue
            nk = int(shape["pre_smr_input_nk"])
            rows.append({
                "config_id": "G0", "sequence": result["sequence"],
                "frame": shape["frame"], "obj_idx": shape["obj_idx"],
                "object_id": result["object_ids"][int(shape["obj_idx"])], "layer": shape["layer"],
                "method": "G0-full-memory", "block_budget": 256,
                "pre_smr_input_nk": nk, "actual_nk": nk,
                "history_token_count": None, "non_conditioning_tokens": None,
                "num_obj_ptr_tokens": shape["num_obj_ptr_tokens"],
                "original_path": True, "oracle_full_attention_probes": 0,
                "main_qk_flops": 2 * 4096 * nk * 256,
                "main_pv_flops": 2 * 4096 * nk * 256,
                "probe_qk_flops": 0, "probe_pv_flops": 0,
            })
    else:
        for event in result["events"]:
            row = {key: value for key, value in event.items() if key not in ("event", "block_ids")}
            row.update({
                "config_id": result["config_id"], "sequence": result["sequence"],
                "object_id": result["object_ids"][int(event["obj_idx"])],
            })
            rows.append(row)
    return rows


def validate_result(result: dict, task: dict, published: dict, reference_summary: dict | None) -> dict:
    frames = int(task["frame_count"])
    objects = len(task["object_ids"])
    expected_events = 0 if task["config_id"] == "G0" else (frames - 7) * 4 * objects
    expected_probes = sum(
        int(event.get("oracle_full_attention_probes", 0)) for event in result["events"]
    )
    if task["config_id"] in ("G0", "E0"):
        required_probes = 0
    else:
        required_probes = (frames - 7) * objects * sum(budget < 256 for budget in result["budgets"])
    checks = {
        "complete_video": len(result["frame_names"]) == frames,
        "object_identity": result["object_ids"] == task["object_ids"],
        "native_multiobject_shape": result["logits"].shape[:2] == (frames, objects),
        "all_logits_finite": bool(np.isfinite(result["logits"]).all()),
        "all_memory_finite": all(np.isfinite(value).all() for frames_map in result["memory"].values() for value in frames_map.values()),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "prediction_png_hash_valid": published.get("valid", False),
        # F0 is conditioning initialization and has no Memory Attention call.
        "expected_attention_call_count": len(result["shape_rows"]) == (frames - 1) * 4 * objects,
        "expected_active_event_count": len(result["events"]) == expected_events,
        "expected_online_o1_probe_count": expected_probes == required_probes,
        "non_overlap_packed_output": result["non_overlap_masks"],
    }
    if reference_summary is not None and task["config_id"] != "G0":
        # Candidates share E0's original Top-K history pruning before F7. G0 is
        # a distinct full-memory path from F1 onward, so early bitwise equality
        # is recorded as a diagnostic for G0 but is not a validity requirement.
        checks["f0_f6_masks_bitwise_e0"] = reference_summary["early_f0_f6"]["masks_bitwise_e0"]
        checks["f0_f6_logits_bitwise_e0"] = reference_summary["early_f0_f6"]["logits_bitwise_e0"]
    return checks


def execute_task(task: dict, protocol: dict, davis_root: Path) -> tuple[dict, dict]:
    config_id, sequence = task["config_id"], task["sequence"]
    output_dir = evidence_dir(config_id, sequence)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "task.json", task)
    append_execution({"time_utc": utc_now(), "event": "started", "task_id": task["task_id"]})
    frame_names = [f"{index:05d}" for index in range(int(task["frame_count"]))]
    partial_root = PREDICTIONS / ".partial" / f"{config_id}__{sequence}__{os.getpid()}"
    if partial_root.exists():
        shutil.rmtree(partial_root)
    partial_root.mkdir(parents=True)
    try:
        result = run_video(
            config_id=config_id,
            budgets=protocol["configs"][config_id]["budgets"],
            subset="val",
            sequence=sequence,
            davis_root=davis_root,
            prediction_root=partial_root,
        )
        # Validate decoded PNG geometry and labels before the atomic publication.
        png_valid = True
        for frame_name in frame_names:
            with Image.open(partial_root / sequence / f"{frame_name}.png") as image:
                labels = np.asarray(image)
                png_valid &= labels.shape == result["masks"].shape[-2:]
                png_valid &= set(map(int, np.unique(labels))).issubset({0, *task["object_ids"]})
        if not png_valid:
            raise RuntimeError("Decoded prediction PNG geometry or object IDs are invalid")
        partial_hash = hash_prediction_sequence(partial_root / sequence, frame_names)
        if not partial_hash.get("valid"):
            raise RuntimeError(f"Partial prediction hash failed: {partial_hash}")
        final_dir = prediction_sequence_dir(config_id, sequence)
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        stale_dir = None
        if final_dir.exists():
            stale_dir = final_dir.with_name(final_dir.name + f".stale-{os.getpid()}")
            os.replace(final_dir, stale_dir)
        os.replace(partial_root / sequence, final_dir)
        if stale_dir is not None:
            shutil.rmtree(stale_dir)
        published = hash_prediction_sequence(final_dir, frame_names)
        if published != partial_hash:
            raise RuntimeError("Published prediction hash differs from validated partial output")
        result["published_prediction"] = published
        return result, task
    except Exception as exc:
        failure = {
            "time_utc": utc_now(), "task_id": task["task_id"],
            "exception_type": type(exc).__name__, "exception": str(exc),
            "traceback": traceback.format_exc(),
        }
        failure_path = output_dir / f"failure-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
        write_json(failure_path, failure)
        append_execution({"event": "exception", **failure})
        raise
    finally:
        if partial_root.exists():
            shutil.rmtree(partial_root)


def save_success(result: dict, task: dict, davis_root: Path, reference: dict | None = None) -> dict:
    output_dir = evidence_dir(task["config_id"], task["sequence"])
    if reference is None:
        frame_rows, fifo_rows, reference_summary = [], [], None
    else:
        frame_rows, fifo_rows, reference_summary = compare_to_e0(result, reference)
    checks = validate_result(result, task, result["published_prediction"], reference_summary)
    attention_rows = active_attention_rows(result)
    write_csv(output_dir / "reference_frame_metrics.csv", frame_rows)
    write_csv(output_dir / "fifo_metrics.csv", fifo_rows)
    write_csv(output_dir / "attention_active.csv", attention_rows)
    write_csv(output_dir / "attention_shapes.csv", result["shape_rows"])
    write_json(output_dir / "selection_events.json", result["events"])
    main_qk = sum(int(row["main_qk_flops"]) for row in attention_rows)
    main_pv = sum(int(row["main_pv_flops"]) for row in attention_rows)
    probe_qk = sum(int(row.get("probe_qk_flops", 0) or 0) for row in attention_rows)
    probe_pv = sum(int(row.get("probe_pv_flops", 0) or 0) for row in attention_rows)
    per_layer = {}
    for layer in range(4):
        selected = [row for row in attention_rows if int(row["layer"]) == layer]
        values = [int(row["actual_nk"]) for row in selected]
        per_layer[str(layer)] = {
            "calls": len(selected),
            "actual_nk_mean": float(np.mean(values)),
            "actual_nk_min": int(np.min(values)),
            "actual_nk_max": int(np.max(values)),
            "main_qk_flops": sum(int(row["main_qk_flops"]) for row in selected),
            "main_pv_flops": sum(int(row["main_pv_flops"]) for row in selected),
        }
    provenance = base_provenance(davis_root)
    provenance["source_sha256"] = task["source_sha256"]
    summary = {
        "stage": "TrackA-DAVIS-Val",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "status_meaning": "Runtime and evidence correctness only; official DAVIS quality is evaluated separately.",
        "task": task,
        "config_id": task["config_id"],
        "sequence": task["sequence"],
        "frames": len(result["frame_names"]),
        "object_ids": result["object_ids"],
        "budgets": result["budgets"],
        "checks": checks,
        "prediction": {
            **result["published_prediction"],
            "path": str(prediction_sequence_dir(task["config_id"], task["sequence"])),
        },
        "condition_memory_sha256_before": result["condition_memory_sha256_before"],
        "condition_memory_sha256_after": result["condition_memory_sha256_after"],
        "selector_events": len(result["events"]),
        "online_o1_full_attention_probes": sum(int(row.get("oracle_full_attention_probes", 0) or 0) for row in attention_rows),
        "attention_scope": "F7 to final frame; real main-path Nk; G0 uses full-memory input Nk.",
        "main_qk_flops_f7_to_end": main_qk,
        "main_pv_flops_f7_to_end": main_pv,
        "online_o1_probe_qk_flops_f7_to_end": probe_qk,
        "online_o1_probe_pv_flops_f7_to_end": probe_pv,
        "per_layer_attention": per_layer,
        "reference_agreement": reference_summary,
        "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
        "provenance": provenance,
        "completed_at_utc": utc_now(),
    }
    # The PASS/FAIL summary is written last; it is the resume completion marker.
    write_json(output_dir / "run_summary.json", summary)
    append_execution({
        "time_utc": utc_now(), "event": "finished", "task_id": task["task_id"],
        "status": summary["status"], "prediction_sha256": result["published_prediction"]["sha256"],
    })
    print(json.dumps({
        "task_id": task["task_id"], "status": summary["status"],
        "wall_time_s": result["wall_time_s_quality_only_not_profiling"],
    }, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--sequences", help="Comma-separated subset of preregistered Val sequence names")
    parser.add_argument("--configs", help="Comma-separated config IDs; E0 is added automatically as reference")
    args = parser.parse_args()
    davis_root = args.davis_root.resolve()
    protocol = load_protocol()
    manifests = load_val_manifest()
    if args.sequences:
        selected_names = args.sequences.split(",")
        unknown = set(selected_names) - {row["sequence"] for row in manifests}
        if unknown:
            raise ValueError(f"Unknown Val sequences: {sorted(unknown)}")
        manifests = [row for row in manifests if row["sequence"] in selected_names]
    selected_configs = args.configs.split(",") if args.configs else list(CONFIG_ORDER)
    unknown_configs = set(selected_configs) - set(CONFIG_ORDER)
    if unknown_configs:
        raise ValueError(f"Unknown configs: {sorted(unknown_configs)}")
    # E0 must be available in memory for every dependent comparison.
    execution_configs = list(dict.fromkeys(["E0", *selected_configs]))
    sources = source_hashes()
    failures = []
    for manifest in manifests:
        sequence = manifest["sequence"]
        tasks = {config: make_task(config, manifest, protocol, sources) for config in execution_configs}
        incomplete = [config for config in selected_configs if not task_complete(tasks[config])]
        if not incomplete:
            print(f"SKIP complete {sequence}: {','.join(selected_configs)}", flush=True)
            continue
        print(f"START {sequence}: incomplete={','.join(incomplete)}", flush=True)
        reference = None
        try:
            # Rebuild E0 if any dependent task is incomplete. Existing E0 evidence is
            # deterministically regenerated and revalidated rather than deserializing GBs of tensors.
            reference, e0_task = execute_task(tasks["E0"], protocol, davis_root)
            e0_summary = save_success(reference, e0_task, davis_root)
            if e0_summary["status"] != "PASS":
                raise RuntimeError("E0 correctness gate failed; dependent tasks for this video were not run")
        except Exception as exc:
            failures.append(tasks["E0"]["task_id"])
            print(f"E0 FAILED {sequence}: {exc}", flush=True)
            continue
        for config in selected_configs:
            if config == "E0" or config not in incomplete:
                continue
            try:
                result, task = execute_task(tasks[config], protocol, davis_root)
                summary = save_success(result, task, davis_root, reference)
                if summary["status"] != "PASS":
                    failures.append(task["task_id"])
                del result
            except Exception as exc:
                failures.append(tasks[config]["task_id"])
                print(f"{config} FAILED {sequence}: {exc}", flush=True)
        del reference
    if failures:
        write_json(RAW / "last_failures.json", {"time_utc": utc_now(), "task_ids": failures})
        raise SystemExit(f"Track A completed with {len(failures)} failed tasks; see execution log")
    write_json(RAW / "last_failures.json", {"time_utc": utc_now(), "task_ids": []})
    print("Track A requested tasks completed with runtime/evidence PASS", flush=True)


if __name__ == "__main__":
    main()
