"""Official DAVIS evaluation and explicitly separated frame-range metrics.

The official semi-supervised CLI excludes the first and last frame and writes
three-decimal CSVs. Complete-video and F7-to-end values are independently computed
with the same pinned ``db_eval_iou``/``db_eval_boundary`` implementation, with
``void_pixels=None`` to match the official semi-supervised path. They are not
called leaderboard scores.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_json
from evaluation_compat import install_windows_frame_id_adapter

CONFIGS = ["G0", "E0", "U50", "D2", "D3", "D1", "D4"]
SCOPES = {
    "official_semisupervised": "Frames 1:-1; official leaderboard scope",
    "complete_video": "Frames 0:end; includes the GT-prompt frame; diagnostic scope",
    "f7_to_end": "Frames 7:end; structured-selection active interval; diagnostic scope",
}


def val_sequences(davis_root: Path) -> list[str]:
    return [
        line.strip()
        for line in (davis_root / "ImageSets" / "2017" / "val.txt").read_text().splitlines()
        if line.strip()
    ]


def validate_completed_predictions(config_id: str, sequences: list[str]) -> Path:
    source = ROOT / "results" / "predictions" / "track_a" / config_id
    for sequence in sequences:
        summary_path = ROOT / "results" / "raw" / "track_a" / config_id / sequence / "run_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["status"] != "PASS" or summary["task"]["input_manifest_sha256"] != sha256_file(ROOT / "manifests" / "dataset_manifest.json"):
            raise RuntimeError(f"Unvalidated or stale task: {config_id}/{sequence}")
        if not (source / sequence).is_dir():
            raise FileNotFoundError(source / sequence)
    return source


def run_official_cli(config_id: str, sequences: list[str], davis_root: Path, evaluator: Path, dependency_dir: Path) -> dict:
    source = validate_completed_predictions(config_id, sequences)
    workspace = ROOT / "results" / "evaluation_workspace" / "track_a" / config_id
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    for sequence in sequences:
        shutil.copytree(source / sequence, workspace / sequence)
    command = [
        sys.executable, str(HERE / "official_cli_windows.py"),
        "--task", "semi-supervised", "--set", "val",
        "--results_path", str(workspace), "--davis_path", str(davis_root),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(dependency_dir), str(evaluator)))
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        command, cwd=evaluator, env=env, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )
    output_dir = ROOT / "results" / "raw" / "track_a" / "quality" / config_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "official_cli.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"Official CLI failed for {config_id}; see {output_dir / 'official_cli.log'}")
    global_csv = workspace / "global_results-val.csv"
    per_sequence_csv = workspace / "per-sequence_results-val.csv"
    shutil.copy2(global_csv, output_dir / "official_global.csv")
    shutil.copy2(per_sequence_csv, output_dir / "official_per_sequence.csv")
    global_table = pd.read_csv(global_csv)
    sequence_table = pd.read_csv(per_sequence_csv)
    expected_object_keys = set()
    for sequence in sequences:
        summary = json.loads((ROOT / "results" / "raw" / "track_a" / config_id / sequence / "run_summary.json").read_text(encoding="utf-8"))
        expected_object_keys.update(f"{sequence}_{index}" for index in range(1, len(summary["object_ids"]) + 1))
    checks = {
        "official_exit_zero": completed.returncode == 0,
        "one_global_row": len(global_table) == 1,
        "all_61_val_objects": len(sequence_table) == 61 and set(sequence_table["Sequence"]) == expected_object_keys,
        "fresh_workspace": True,
    }
    return {
        "workspace": workspace, "output_dir": output_dir, "command": command,
        "global": global_table.iloc[0].to_dict(), "per_sequence": sequence_table,
        "checks": checks,
    }


def frame_slice(frame_count: int, scope: str) -> list[int]:
    if scope == "official_semisupervised":
        return list(range(1, frame_count - 1))
    if scope == "complete_video":
        return list(range(frame_count))
    if scope == "f7_to_end":
        return list(range(7, frame_count))
    raise ValueError(scope)


def detailed_metrics(config_id: str, sequences: list[str], davis_root: Path, official: dict) -> dict:
    install_windows_frame_id_adapter()
    from davis2017.davis import DAVIS
    from davis2017.evaluation import DAVISEvaluation
    from davis2017.results import Results

    dataset = DAVIS(root=str(davis_root), task="semi-supervised", subset="val", sequences=sequences)
    results = Results(root_dir=str(official["workspace"]))
    frame_rows, object_rows, video_rows = [], [], []
    official_lookup = official["per_sequence"].set_index("Sequence")
    max_official_sequence_difference = 0.0
    for sequence in sequences:
        all_gt, _, frame_names = dataset.get_all_masks(sequence, True)
        all_res = results.read_masks(sequence, frame_names)
        object_count = all_gt.shape[0]
        for scope in SCOPES:
            indices = frame_slice(len(frame_names), scope)
            gt = all_gt[:, indices]
            res = all_res[:, indices]
            j_values, f_values = DAVISEvaluation._evaluate_semisupervised(
                gt, res, None, ["J", "F"],
            )
            if j_values.shape != (object_count, len(indices)):
                raise RuntimeError(f"Unexpected metric shape for {config_id}/{sequence}/{scope}: {j_values.shape}")
            for obj_idx in range(object_count):
                object_key = f"{sequence}_{obj_idx + 1}"
                j_mean = float(j_values[obj_idx].mean())
                f_mean = float(f_values[obj_idx].mean())
                object_rows.append({
                    "config_id": config_id, "sequence": sequence, "scope": scope,
                    "object_id": obj_idx + 1, "object_key": object_key, "frames": len(indices),
                    "J-Mean": j_mean, "F-Mean": f_mean, "J&F-Mean": (j_mean + f_mean) / 2,
                })
                if scope == "official_semisupervised":
                    max_official_sequence_difference = max(
                        max_official_sequence_difference,
                        abs(j_mean - float(official_lookup.loc[object_key, "J-Mean"])),
                        abs(f_mean - float(official_lookup.loc[object_key, "F-Mean"])),
                    )
                for local_index, frame in enumerate(indices):
                    frame_rows.append({
                        "config_id": config_id, "sequence": sequence, "scope": scope,
                        "frame": frame, "frame_name": frame_names[frame], "object_id": obj_idx + 1,
                        "J": float(j_values[obj_idx, local_index]),
                        "F": float(f_values[obj_idx, local_index]),
                        "J&F": float((j_values[obj_idx, local_index] + f_values[obj_idx, local_index]) / 2),
                    })
            scoped_objects = [row for row in object_rows if row["config_id"] == config_id and row["sequence"] == sequence and row["scope"] == scope]
            video_rows.append({
                "config_id": config_id, "sequence": sequence, "scope": scope,
                "objects": object_count, "frames": len(indices),
                "J-Mean": float(np.mean([row["J-Mean"] for row in scoped_objects])),
                "F-Mean": float(np.mean([row["F-Mean"] for row in scoped_objects])),
                "J&F-Mean": float(np.mean([row["J&F-Mean"] for row in scoped_objects])),
                "aggregation": "Unweighted video-level macro mean of per-object temporal means",
            })
    frame_frame = pd.DataFrame(frame_rows)
    object_frame = pd.DataFrame(object_rows)
    video_frame = pd.DataFrame(video_rows)
    frame_frame.to_csv(official["output_dir"] / "frame_metrics.csv", index=False, lineterminator="\n")
    object_frame.to_csv(official["output_dir"] / "object_metrics.csv", index=False, lineterminator="\n")
    video_frame.to_csv(official["output_dir"] / "video_metrics.csv", index=False, lineterminator="\n")

    direct_official = object_frame[object_frame["scope"] == "official_semisupervised"]
    direct_global = {
        "J-Mean": float(direct_official["J-Mean"].mean()),
        "F-Mean": float(direct_official["F-Mean"].mean()),
        "J&F-Mean": float(direct_official["J&F-Mean"].mean()),
    }
    global_difference = {
        key: abs(direct_global[key] - float(official["global"][key])) for key in direct_global
    }
    checks = {
        "direct_official_per_object_matches_cli_rounding": max_official_sequence_difference <= 0.0005000001,
        "direct_official_global_matches_cli_rounding": all(value <= 0.0005000001 for value in global_difference.values()),
        "all_frame_metrics_finite": bool(np.isfinite(frame_frame[["J", "F", "J&F"]].to_numpy()).all()),
        "all_30_videos_all_scopes": len(video_frame) == 90 and set(video_frame["sequence"]) == set(sequences),
        "all_61_objects_all_scopes": len(object_frame) == 183,
    }
    return {
        "checks": checks,
        "max_official_per_object_difference_due_to_csv_rounding": max_official_sequence_difference,
        "direct_official_global_unrounded": direct_global,
        "official_global_difference_due_to_csv_rounding": global_difference,
        "scope_object_macro": {
            scope: {
                "J-Mean": float(object_frame[object_frame["scope"] == scope]["J-Mean"].mean()),
                "F-Mean": float(object_frame[object_frame["scope"] == scope]["F-Mean"].mean()),
                "J&F-Mean": float(object_frame[object_frame["scope"] == scope]["J&F-Mean"].mean()),
            } for scope in SCOPES
        },
        "scope_video_macro": {
            scope: {
                "J&F-Mean": float(video_frame[video_frame["scope"] == scope]["J&F-Mean"].mean()),
            } for scope in SCOPES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--dependency-dir", type=Path, required=True)
    parser.add_argument("--configs", help="Comma-separated subset; each must have all 30 completed videos")
    args = parser.parse_args()
    davis_root = args.davis_root.resolve()
    evaluator = args.evaluator.resolve()
    dependency_dir = args.dependency_dir.resolve()
    for path in (str(dependency_dir), str(evaluator)):
        if path not in sys.path:
            sys.path.insert(0, path)
    sequences = val_sequences(davis_root)
    if len(sequences) != 30:
        raise RuntimeError("Expected 30 Val sequences")
    configs = args.configs.split(",") if args.configs else CONFIGS
    if set(configs) - set(CONFIGS):
        raise ValueError("Unknown config ID")
    summaries = {}
    for config_id in configs:
        print(f"EVALUATE {config_id}: official 30-video CLI", flush=True)
        official = run_official_cli(config_id, sequences, davis_root, evaluator, dependency_dir)
        print(f"EVALUATE {config_id}: detailed frame ranges", flush=True)
        detailed = detailed_metrics(config_id, sequences, davis_root, official)
        checks = {**official["checks"], **detailed["checks"]}
        report = {
            "stage": "TrackA-official-and-range-evaluation",
            "config_id": config_id,
            "status": "PASS" if all(checks.values()) else "FAIL",
            "status_meaning": "Evaluation integrity only; low quality never fails or stops the matrix.",
            "checks": checks,
            "official_global_cli_three_decimals": official["global"],
            "scopes": SCOPES,
            "void_mask_semantics": "void_pixels=None for all scopes, matching official semi-supervised _evaluate_semisupervised",
            "evaluation_source_manifest_sha256": sha256_file(ROOT / "manifests" / "evaluation_source.json"),
            "evaluation_compat_sha256": sha256_file(HERE / "evaluation_compat.py"),
            "input_manifest_sha256": sha256_file(ROOT / "manifests" / "dataset_manifest.json"),
            "command": official["command"],
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            **{key: value for key, value in detailed.items() if key != "checks"},
        }
        write_json(official["output_dir"] / "evaluation.json", report)
        summaries[config_id] = report
        print(json.dumps({
            "config_id": config_id, "status": report["status"],
            "official_J&F": report["official_global_cli_three_decimals"]["J&F-Mean"],
        }, ensure_ascii=False), flush=True)
    if any(report["status"] != "PASS" for report in summaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
