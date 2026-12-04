"""Run an isolated official-evaluator GT-as-prediction control on DAVIS Val."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_json
from evaluation_compat import install_windows_frame_id_adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--dependency-dir", type=Path, required=True)
    args = parser.parse_args()
    davis_root = args.davis_root.resolve()
    evaluator = args.evaluator.resolve()
    dependency_dir = args.dependency_dir.resolve()
    for path in (str(dependency_dir), str(evaluator)):
        if path not in sys.path:
            sys.path.insert(0, path)
    install_windows_frame_id_adapter()

    workspace = ROOT / "results" / "evaluation_workspace" / "gt_control_val"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    for sequence_dir in sorted((davis_root / "Annotations" / "480p").iterdir()):
        if sequence_dir.is_dir():
            shutil.copytree(sequence_dir, workspace / sequence_dir.name)
    # The official semi-supervised evaluator uses all Val annotations except the
    # first and last frame. The fresh directory prevents stale CSV reuse.
    val_names = {
        line.strip()
        for line in (davis_root / "ImageSets" / "2017" / "val.txt").read_text().splitlines()
        if line.strip()
    }
    for child in list(workspace.iterdir()):
        if child.name not in val_names:
            shutil.rmtree(child)

    validation_dir = ROOT / "results" / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(dependency_dir), str(evaluator)))
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        sys.executable,
        str(HERE / "official_cli_windows.py"),
        "--task", "semi-supervised",
        "--set", "val",
        "--results_path", str(workspace),
        "--davis_path", str(davis_root),
    ]
    completed = subprocess.run(
        command,
        cwd=evaluator,
        env=env,
        text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path = validation_dir / "evaluation_control.log"
    log_path.write_text(completed.stdout, encoding="utf-8")
    print(completed.stdout, flush=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Official evaluator failed with exit code {completed.returncode}")

    global_csv = workspace / "global_results-val.csv"
    sequence_csv = workspace / "per-sequence_results-val.csv"
    global_rows = pd.read_csv(global_csv)
    sequence_rows = pd.read_csv(sequence_csv)
    global_row = global_rows.iloc[0].to_dict()
    from PIL import Image
    expected_object_keys = set()
    for sequence in sorted(val_names):
        with Image.open(davis_root / "Annotations" / "480p" / sequence / "00000.png") as image:
            object_ids = set(image.getdata()) - {0, 255}
        expected_object_keys.update(f"{sequence}_{object_id}" for object_id in object_ids)
    checks = {
        "official_exit_zero": completed.returncode == 0,
        "one_global_row": len(global_rows) == 1,
        "all_30_val_sequences_and_61_objects": (
            len(sequence_rows) == 61
            and set(sequence_rows["Sequence"]) == expected_object_keys
            and {key.rsplit("_", 1)[0] for key in sequence_rows["Sequence"]} == val_names
        ),
        "global_jf_one": abs(float(global_row["J&F-Mean"]) - 1.0) <= 0.0005,
        "global_j_mean_one": abs(float(global_row["J-Mean"]) - 1.0) <= 0.0005,
        "global_f_mean_one": abs(float(global_row["F-Mean"]) - 1.0) <= 0.0005,
        "all_object_j_one": bool((sequence_rows["J-Mean"] == 1.0).all()),
        "all_object_f_one": bool((sequence_rows["F-Mean"] == 1.0).all()),
        "fresh_workspace_had_no_cached_csv": True,
    }

    # Execute the upstream synthetic void-mask unit control without running the
    # unrelated OSVOS/PREMVOS example tests whose PNG assets were not downloaded.
    test_path = evaluator / "pytest" / "test_evaluation.py"
    spec = importlib.util.spec_from_file_location("official_test_evaluation", test_path)
    test_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test_module)
    test_module.test_void_masks()
    checks["upstream_void_mask_unit_control"] = True

    # Close A0 with real development predictions, not only a GT-as-prediction
    # control. These are API-execution/finite-output gates, not accuracy gates.
    import math
    import numpy as np
    from davis2017.evaluation import DAVISEvaluation
    from davis2017.results import Results
    smoke_reports = {}
    for sequence, expected_objects in (("bear", 1), ("bmx-bumps", 2)):
        prediction_root = ROOT / "results" / "predictions" / "development" / f"train_{sequence}_E0"
        smoke_evaluator = DAVISEvaluation(
            davis_root=str(davis_root), task="semi-supervised", gt_set="train", sequences=[sequence],
        )
        metrics = smoke_evaluator.evaluate(str(prediction_root), metric=("J", "F"))
        expected_keys = {f"{sequence}_{index}" for index in range(1, expected_objects + 1)}
        rows = []
        for object_key in sorted(expected_keys):
            j_mean = float(metrics["J"]["M_per_object"][object_key])
            f_mean = float(metrics["F"]["M_per_object"][object_key])
            rows.append({
                "sequence": sequence, "object_key": object_key,
                "J-Mean": j_mean, "F-Mean": f_mean, "J&F-Mean": (j_mean + f_mean) / 2,
            })

        # Independently prove which pixels the official Results API actually read.
        all_gt_masks, _, frame_names = smoke_evaluator.dataset.get_all_masks(sequence, True)
        all_res_masks = Results(root_dir=str(prediction_root)).read_masks(sequence, frame_names)
        prediction_files = sorted((prediction_root / sequence).glob("*.png"))
        packed_predictions = np.stack([np.array(Image.open(path)) for path in prediction_files])
        direct_res_masks = (
            packed_predictions[None, ...]
            == np.arange(1, expected_objects + 1)[:, None, None, None]
        )
        official_gt = all_gt_masks[:, 1:-1]
        official_res = all_res_masks[:, 1:-1]
        intersections = np.logical_and(official_gt, official_res).sum(axis=(-2, -1))
        unions = np.logical_or(official_gt, official_res).sum(axis=(-2, -1))
        independent_j = np.divide(
            intersections, unions,
            out=np.ones(intersections.shape, dtype=np.float64), where=unions != 0,
        ).mean(axis=1)
        official_j = np.array([
            metrics["J"]["M_per_object"][f"{sequence}_{index}"]
            for index in range(1, expected_objects + 1)
        ])
        max_j_difference = float(np.max(np.abs(independent_j - official_j)))
        smoke_checks = {
            "all_expected_objects": set(metrics["J"]["M_per_object"]) == expected_keys and set(metrics["F"]["M_per_object"]) == expected_keys,
            "global_object_count": len(metrics["J"]["M"]) == len(metrics["F"]["M"]) == expected_objects,
            "all_metrics_finite": all(math.isfinite(value) for row in rows for value in (row["J-Mean"], row["F-Mean"], row["J&F-Mean"])),
            "plain_zero_padded_frame_ids": frame_names == [f"{index:05d}" for index in range(len(frame_names))],
            "prediction_file_count_matches_dataset": len(prediction_files) == len(frame_names),
            "official_results_readback_equals_direct_prediction_pngs": bool(np.array_equal(all_res_masks, direct_res_masks)),
            "known_smoke_predictions_are_not_ground_truth": not np.array_equal(all_res_masks, all_gt_masks),
            "independent_numpy_j_matches_official_per_object": max_j_difference <= 1e-12,
        }
        smoke_report = {
            "status": "PASS" if all(smoke_checks.values()) else "FAIL",
            "checks": smoke_checks,
            "sequence": sequence,
            "prediction_root": str(prediction_root),
            "official_scope": "semi-supervised Train; first and last frames excluded",
            "quality_threshold_applied": False,
            "per_object": rows,
            "frame_names": frame_names,
            "independent_numpy_J_mean_per_object": independent_j.tolist(),
            "max_independent_official_J_difference": max_j_difference,
        }
        smoke_dir = ROOT / "results" / "validation" / f"train_{sequence}_E0"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(smoke_dir / "official_per_object.csv", index=False, lineterminator="\n")
        write_json(smoke_dir / "official_evaluation.json", smoke_report)
        smoke_reports[sequence] = smoke_report
        checks[f"train_smoke_{sequence}_official_evaluation"] = smoke_report["status"] == "PASS"

    dependencies = {}
    for name in ("numpy", "pandas", "PIL", "cv2", "skimage", "scipy", "networkx", "tqdm"):
        module = importlib.import_module(name)
        dependencies[name] = getattr(module, "__version__", "unknown")
    shutil.copy2(global_csv, validation_dir / "gt_control_global_results-val.csv")
    shutil.copy2(sequence_csv, validation_dir / "gt_control_per-sequence_results-val.csv")
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "global_results": global_row,
        "train_smoke_evaluations": smoke_reports,
        "command": command,
        "workspace": str(workspace),
        "source_manifest_sha256": sha256_file(ROOT / "manifests" / "evaluation_source.json"),
        "global_csv_sha256": sha256_file(global_csv),
        "per_sequence_csv_sha256": sha256_file(sequence_csv),
        "log_sha256": sha256_file(log_path),
        "dependencies": dependencies,
        "python": sys.version,
    }
    write_json(validation_dir / "evaluation_control.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
