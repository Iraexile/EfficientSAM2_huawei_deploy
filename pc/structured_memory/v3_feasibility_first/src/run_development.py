"""A0 development gates: bedroom18 E0 regression and two fixed Train smokes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from davis_runtime import p0, run_video
from io_utils import sha256_array, sha256_file, write_csv, write_json

HISTORICAL_E0 = ROOT.parent / "v3_layer_sensitivity" / "results" / "closed_loop" / "raw" / "D0_E0.npz"


def provenance(davis_root: Path) -> dict:
    return {
        "base_commit": "8e238e8c71d9b0264f537aaf2cf9383b8b6857a1",
        "checkpoint_sha256": sha256_file(Path(p0.CKPT)),
        "input_manifest_sha256": sha256_file(ROOT / "manifests" / "dataset_manifest.json"),
        "adapter_sha256": sha256_file(HERE / "davis_runtime.py"),
        "historical_selector_sha256": sha256_file(ROOT.parent / "v3_layer_sensitivity" / "src" / "closed_loop.py"),
        "historical_runtime_sha256": sha256_file(ROOT.parent / "v3_layer_sensitivity" / "src" / "runtime.py"),
        "davis_root": str(davis_root),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "future_ground_truth_used": False,
    }


def png_checks(result: dict, prediction_root: Path) -> dict:
    paths = sorted((prediction_root / result["sequence"]).glob("*.png"))
    valid = len(paths) == len(result["frame_names"])
    ids_valid = True
    dimensions_valid = True
    for path, frame_name in zip(paths, result["frame_names"]):
        if path.stem != frame_name:
            valid = False
            continue
        with Image.open(path) as image:
            labels = np.asarray(image)
            dimensions_valid &= labels.shape == result["masks"][0, 0].shape
            ids_valid &= set(map(int, np.unique(labels))).issubset({0, *result["object_ids"]})
    return {
        "png_count_and_names": bool(valid),
        "png_dimensions": bool(dimensions_valid),
        "png_object_ids": bool(ids_valid),
    }


def save_run_evidence(result: dict, output_dir: Path) -> None:
    write_json(output_dir / "selection_events.json", result["events"])
    write_csv(output_dir / "attention_shapes.csv", result["shape_rows"])
    summary = {
        "config_id": result["config_id"],
        "subset": result["subset"],
        "sequence": result["sequence"],
        "frames": len(result["frame_names"]),
        "object_ids": result["object_ids"],
        "objects": len(result["object_ids"]),
        "budgets": result["budgets"],
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "condition_memory_sha256_before": result["condition_memory_sha256_before"],
        "condition_memory_sha256_after": result["condition_memory_sha256_after"],
        "non_overlap_masks": result["non_overlap_masks"],
        "selector_events": len(result["events"]),
        "oracle_full_attention_probes": sum(event["oracle_full_attention_probes"] for event in result["events"]),
        "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
    }
    write_json(output_dir / "run_summary.json", summary)


def regression(davis_root: Path) -> None:
    prediction_root = ROOT / "results" / "predictions" / "development" / "bedroom18_E0"
    result = run_video(
        config_id="E0",
        budgets=[256, 256, 256, 256],
        subset="bedroom18",
        sequence="bedroom18",
        davis_root=davis_root,
        prediction_root=prediction_root,
        regression_video=Path(p0.FRAME_DIR),
        regression_box=p0.BOX,
        max_frame_num_to_track=17,
    )
    with np.load(HISTORICAL_E0, allow_pickle=False) as reference:
        expected_masks = reference["masks"]
        expected_logits = reference["logits"]
        masks_equal = np.array_equal(result["masks"][:, 0], expected_masks)
        logits_equal = np.array_equal(result["logits"][:, 0], expected_logits)
        early_masks_equal = np.array_equal(result["masks"][:7, 0], expected_masks[:7])
        early_logits_equal = np.array_equal(result["logits"][:7, 0], expected_logits[:7])
    checks = {
        "historical_e0_masks_bitwise": bool(masks_equal),
        "historical_e0_logits_bitwise": bool(logits_equal),
        "f0_f6_masks_bitwise": bool(early_masks_equal),
        "f0_f6_logits_bitwise": bool(early_logits_equal),
        "all_18_frames": len(result["frame_names"]) == 18,
        "all_44_layer_events": len(result["events"]) == 44,
        "single_object_event_identity": all(event["object_id"] == 1 and event["obj_idx"] == 0 for event in result["events"]),
        "all_full_budget_original_path": all(event["original_path"] for event in result["events"]),
        "zero_oracle_probes": not any(event["oracle_full_attention_probes"] for event in result["events"]),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "all_logits_finite": bool(np.isfinite(result["logits"]).all()),
        **png_checks(result, prediction_root),
    }
    report = {
        "stage": "A0-bedroom18-E0-regression",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "reference": str(HISTORICAL_E0),
        "reference_sha256": sha256_file(HISTORICAL_E0),
        "actual_masks_sha256": sha256_array(result["masks"][:, 0]),
        "reference_masks_sha256": sha256_array(expected_masks),
        "actual_logits_sha256": sha256_array(result["logits"][:, 0]),
        "reference_logits_sha256": sha256_array(expected_logits),
        "provenance": provenance(davis_root),
    }
    output_dir = ROOT / "results" / "validation" / "bedroom18_E0"
    save_run_evidence(result, output_dir)
    write_json(output_dir / "validation.json", report)
    raw_dir = ROOT / "results" / "raw" / "development"
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        raw_dir / "bedroom18_E0.npz",
        masks=result["masks"][:, 0],
        logits=result["logits"][:, 0],
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


def train_smoke(davis_root: Path) -> None:
    manifest = json.loads((ROOT / "manifests" / "dataset_summary.json").read_text(encoding="utf-8"))
    selections = manifest["development_smoke"]
    sequences = [selections["single_object"], selections["multi_object"]]
    if sequences != ["bear", "bmx-bumps"]:
        raise RuntimeError(f"Pre-registered Train Smoke selection changed: {sequences}")
    for sequence in sequences:
        prediction_root = ROOT / "results" / "predictions" / "development" / f"train_{sequence}_E0"
        result = run_video(
            config_id="E0",
            budgets=[256, 256, 256, 256],
            subset="train",
            sequence=sequence,
            davis_root=davis_root,
            prediction_root=prediction_root,
        )
        expected_events = (len(result["frame_names"]) - 7) * 4 * len(result["object_ids"])
        checks = {
            "complete_video": len(result["frame_names"]) == len(list((davis_root / "JPEGImages" / "480p" / sequence).glob("*.jpg"))),
            "all_objects_present": len(result["object_ids"]) == (1 if sequence == "bear" else 2),
            "all_full_budget_original_path": all(event["original_path"] for event in result["events"]),
            "expected_e0_event_count": len(result["events"]) == expected_events,
            "zero_oracle_probes": not any(event["oracle_full_attention_probes"] for event in result["events"]),
            "condition_memory_unmodified": result["condition_memory_unmodified"],
            "all_logits_finite": bool(np.isfinite(result["logits"]).all()),
            "native_multiobject_output_shape": result["logits"].shape[1] == len(result["object_ids"]),
            **png_checks(result, prediction_root),
        }
        report = {
            "stage": "A0-Train-Smoke",
            "sequence": sequence,
            "status": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks,
            "provenance": provenance(davis_root),
        }
        output_dir = ROOT / "results" / "validation" / f"train_{sequence}_E0"
        save_run_evidence(result, output_dir)
        write_json(output_dir / "validation.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if report["status"] != "PASS":
            raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["regression", "train-smoke"])
    parser.add_argument("--davis-root", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "regression":
        regression(args.davis_root.resolve())
    else:
        train_smoke(args.davis_root.resolve())


if __name__ == "__main__":
    main()
