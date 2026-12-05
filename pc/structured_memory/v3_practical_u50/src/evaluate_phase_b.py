"""Pinned official DAVIS evaluation for the dynamic MVP05 Train/Val manifests."""
from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FEASIBILITY = ROOT.parent / "v3_feasibility_first"
FEASIBILITY_SRC = FEASIBILITY / "src"
if str(FEASIBILITY_SRC) not in sys.path:
    sys.path.insert(0, str(FEASIBILITY_SRC))
from evaluation_compat import install_windows_frame_id_adapter  # noqa: E402
from io_utils import sha256_file, write_json  # noqa: E402

RESULTS = ROOT / "results" / "phase_b"
CONFIGS = ["E0", "U50-O1", "U50-S256", "U50-S64"]
SCOPES = {
    "official_semisupervised": "Frames 1:-1; official leaderboard scope",
    "complete_video": "Frames 0:end; includes the GT-prompt frame; diagnostic scope",
    "f7_to_end": "Frames 7:end; structured-selection active interval; diagnostic scope",
}


def subset_sequences(subset: str, davis_root: Path) -> list[str]:
    if subset == "val":
        names = [line.strip() for line in (davis_root / "ImageSets" / "2017" / "val.txt").read_text().splitlines() if line.strip()]
    else:
        import json
        names = list(json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))["phase_b"]["development_sequences"])
    return names


def restricted_davis_root(sequences: list[str], davis_root: Path, subset: str) -> Path:
    if subset == "val":
        return davis_root
    # The untouched official CLI reads every name in train.txt. Give it an
    # isolated six-video manifest; image/annotation bytes remain the originals.
    target = RESULTS / "evaluation_dataset" / subset
    expected = "\n".join(sequences) + "\n"
    manifest = target / "ImageSets" / "2017" / "train.txt"
    if not manifest.is_file() or manifest.read_text(encoding="utf-8") != expected:
        if target.exists():
            shutil.rmtree(target)
        manifest.parent.mkdir(parents=True)
        manifest.write_text(expected, encoding="utf-8", newline="\n")
    for category in ("JPEGImages", "Annotations"):
        for sequence in sequences:
            source = davis_root / category / "480p" / sequence
            link = target / category / "480p" / sequence
            if link.exists():
                continue
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(source, link, target_is_directory=True)
            except OSError:
                shutil.copytree(source, link)
    return target


def validate_completed(config_id: str, subset: str, sequences: list[str]) -> Path:
    source = RESULTS / "predictions" / subset / config_id
    for sequence in sequences:
        summary_path = RESULTS / "raw" / subset / config_id / sequence / "run_summary.json"
        summary = __import__("json").loads(summary_path.read_text(encoding="utf-8"))
        if summary["status"] != "PASS" or summary["task"]["input_manifest_sha256"] != sha256_file(FEASIBILITY / "manifests" / "dataset_manifest.json"):
            raise RuntimeError(f"Unvalidated or stale task: {subset}/{config_id}/{sequence}")
        if not (source / sequence).is_dir():
            raise FileNotFoundError(source / sequence)
    return source


def run_official(config_id: str, subset: str, sequences: list[str], evaluation_root: Path, evaluator: Path, dependency_dir: Path) -> dict:
    source = validate_completed(config_id, subset, sequences)
    workspace = RESULTS / "evaluation_workspace" / subset / config_id
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    for sequence in sequences:
        shutil.copytree(source / sequence, workspace / sequence)
    command = [
        sys.executable, str(FEASIBILITY_SRC / "official_cli_windows.py"),
        "--task", "semi-supervised", "--set", subset,
        "--results_path", str(workspace), "--davis_path", str(evaluation_root),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(dependency_dir), str(evaluator)))
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(command, cwd=evaluator, env=env, text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    output_dir = RESULTS / "raw" / subset / "quality" / config_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "official_cli.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"Official CLI failed for {subset}/{config_id}; see {output_dir / 'official_cli.log'}")
    global_csv = workspace / f"global_results-{subset}.csv"
    per_sequence_csv = workspace / f"per-sequence_results-{subset}.csv"
    shutil.copy2(global_csv, output_dir / "official_global.csv")
    shutil.copy2(per_sequence_csv, output_dir / "official_per_sequence.csv")
    global_table, sequence_table = pd.read_csv(global_csv), pd.read_csv(per_sequence_csv)
    expected_keys = set()
    expected_objects = 0
    for sequence in sequences:
        summary = __import__("json").loads((RESULTS / "raw" / subset / config_id / sequence / "run_summary.json").read_text(encoding="utf-8"))
        expected_keys.update(f"{sequence}_{index}" for index in range(1, len(summary["object_ids"]) + 1))
        expected_objects += len(summary["object_ids"])
    checks = {
        "official_exit_zero": completed.returncode == 0,
        "one_global_row": len(global_table) == 1,
        "all_subset_objects": len(sequence_table) == expected_objects and set(sequence_table["Sequence"]) == expected_keys,
        "fresh_workspace": True,
    }
    return {"workspace": workspace, "output_dir": output_dir, "command": command, "global": global_table.iloc[0].to_dict(), "per_sequence": sequence_table, "checks": checks, "expected_objects": expected_objects}


def frame_slice(frame_count: int, scope: str) -> list[int]:
    if scope == "official_semisupervised":
        return list(range(1, frame_count - 1))
    if scope == "complete_video":
        return list(range(frame_count))
    if scope == "f7_to_end":
        return list(range(7, frame_count))
    raise ValueError(scope)


def detailed_metrics(config_id: str, subset: str, sequences: list[str], evaluation_root: Path, official: dict) -> dict:
    install_windows_frame_id_adapter()
    from davis2017.davis import DAVIS
    from davis2017.evaluation import DAVISEvaluation
    from davis2017.results import Results

    dataset = DAVIS(root=str(evaluation_root), task="semi-supervised", subset=subset, sequences=sequences)
    results = Results(root_dir=str(official["workspace"]))
    frame_rows, object_rows, video_rows = [], [], []
    lookup = official["per_sequence"].set_index("Sequence")
    max_official_difference = 0.0
    for sequence in sequences:
        all_gt, _, frame_names = dataset.get_all_masks(sequence, True)
        all_res = results.read_masks(sequence, frame_names)
        object_count = all_gt.shape[0]
        for scope in SCOPES:
            indices = frame_slice(len(frame_names), scope)
            j_values, f_values = DAVISEvaluation._evaluate_semisupervised(all_gt[:, indices], all_res[:, indices], None, ["J", "F"])
            if j_values.shape != (object_count, len(indices)):
                raise RuntimeError(f"Metric shape mismatch: {config_id}/{sequence}/{scope}")
            for obj_idx in range(object_count):
                object_key = f"{sequence}_{obj_idx + 1}"
                j_mean, f_mean = float(j_values[obj_idx].mean()), float(f_values[obj_idx].mean())
                object_rows.append({"config_id": config_id, "subset": subset, "sequence": sequence, "scope": scope, "object_id": obj_idx + 1, "object_key": object_key, "frames": len(indices), "J-Mean": j_mean, "F-Mean": f_mean, "J&F-Mean": (j_mean + f_mean) / 2})
                if scope == "official_semisupervised":
                    max_official_difference = max(max_official_difference, abs(j_mean - float(lookup.loc[object_key, "J-Mean"])), abs(f_mean - float(lookup.loc[object_key, "F-Mean"])))
                for local_index, frame in enumerate(indices):
                    frame_rows.append({"config_id": config_id, "subset": subset, "sequence": sequence, "scope": scope, "frame": frame, "frame_name": frame_names[frame], "object_id": obj_idx + 1, "J": float(j_values[obj_idx, local_index]), "F": float(f_values[obj_idx, local_index]), "J&F": float((j_values[obj_idx, local_index] + f_values[obj_idx, local_index]) / 2)})
            scoped = [row for row in object_rows if row["config_id"] == config_id and row["sequence"] == sequence and row["scope"] == scope]
            video_rows.append({"config_id": config_id, "subset": subset, "sequence": sequence, "scope": scope, "objects": object_count, "frames": len(indices), "J-Mean": float(np.mean([row["J-Mean"] for row in scoped])), "F-Mean": float(np.mean([row["F-Mean"] for row in scoped])), "J&F-Mean": float(np.mean([row["J&F-Mean"] for row in scoped])), "aggregation": "Unweighted video-level macro mean of per-object temporal means"})
    frame_frame, object_frame, video_frame = pd.DataFrame(frame_rows), pd.DataFrame(object_rows), pd.DataFrame(video_rows)
    frame_frame.to_csv(official["output_dir"] / "frame_metrics.csv", index=False, lineterminator="\n")
    object_frame.to_csv(official["output_dir"] / "object_metrics.csv", index=False, lineterminator="\n")
    video_frame.to_csv(official["output_dir"] / "video_metrics.csv", index=False, lineterminator="\n")
    direct = object_frame[object_frame["scope"] == "official_semisupervised"]
    direct_global = {key: float(direct[key].mean()) for key in ("J-Mean", "F-Mean", "J&F-Mean")}
    global_difference = {key: abs(direct_global[key] - float(official["global"][key])) for key in direct_global}
    checks = {
        "direct_official_per_object_matches_cli_rounding": max_official_difference <= 0.0005000001,
        "direct_official_global_matches_cli_rounding": all(value <= 0.0005000001 for value in global_difference.values()),
        "all_frame_metrics_finite": bool(np.isfinite(frame_frame[["J", "F", "J&F"]].to_numpy()).all()),
        "all_subset_videos_all_scopes": len(video_frame) == len(sequences) * 3 and set(video_frame["sequence"]) == set(sequences),
        "all_subset_objects_all_scopes": len(object_frame) == official["expected_objects"] * 3,
    }
    return {
        "checks": checks,
        "max_official_per_object_difference_due_to_csv_rounding": max_official_difference,
        "direct_official_global_unrounded": direct_global,
        "official_global_difference_due_to_csv_rounding": global_difference,
        "scope_object_macro": {scope: {key: float(object_frame[object_frame["scope"] == scope][key].mean()) for key in ("J-Mean", "F-Mean", "J&F-Mean")} for scope in SCOPES},
        "scope_video_macro": {scope: {"J&F-Mean": float(video_frame[video_frame["scope"] == scope]["J&F-Mean"].mean())} for scope in SCOPES},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--subset", choices=["train", "val"], required=True)
    parser.add_argument("--evaluator", type=Path, default=ROOT.parents[1] / "vendor" / "davis2017-evaluation")
    parser.add_argument("--dependency-dir", type=Path, default=ROOT.parents[1] / "vendor" / "davis2017-evaluation-deps")
    parser.add_argument("--configs")
    args = parser.parse_args()
    davis_root, evaluator, dependency_dir = args.davis_root.resolve(), args.evaluator.resolve(), args.dependency_dir.resolve()
    for path in (str(dependency_dir), str(evaluator)):
        if path not in sys.path:
            sys.path.insert(0, path)
    sequences = subset_sequences(args.subset, davis_root)
    evaluation_root = restricted_davis_root(sequences, davis_root, args.subset)
    configs = args.configs.split(",") if args.configs else CONFIGS
    if set(configs) - set(CONFIGS):
        raise ValueError("Unknown config ID")
    summaries = {}
    for config_id in configs:
        print(f"EVALUATE {args.subset}/{config_id}: official {len(sequences)}-video CLI", flush=True)
        official = run_official(config_id, args.subset, sequences, evaluation_root, evaluator, dependency_dir)
        detailed = detailed_metrics(config_id, args.subset, sequences, evaluation_root, official)
        checks = {**official["checks"], **detailed["checks"]}
        report = {
            "stage": "MVP05-Phase-B-official-and-range-evaluation", "config_id": config_id, "subset": args.subset,
            "status": "PASS" if all(checks.values()) else "FAIL",
            "status_meaning": "Evaluation integrity only; quality screening is a separate decision.",
            "checks": checks, "videos": len(sequences), "objects": official["expected_objects"],
            "official_global_cli_three_decimals": official["global"], "scopes": SCOPES,
            "void_mask_semantics": "void_pixels=None for all scopes, matching official semi-supervised evaluation",
            "evaluation_root": str(evaluation_root), "source_davis_root": str(davis_root),
            "evaluation_source_manifest_sha256": sha256_file(FEASIBILITY / "manifests" / "evaluation_source.json"),
            "evaluation_compat_sha256": sha256_file(FEASIBILITY_SRC / "evaluation_compat.py"),
            "input_manifest_sha256": sha256_file(FEASIBILITY / "manifests" / "dataset_manifest.json"),
            "command": official["command"],
            **{key: value for key, value in detailed.items() if key != "checks"},
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        write_json(official["output_dir"] / "evaluation.json", report)
        summaries[config_id] = report
        print(__import__("json").dumps({"config_id": config_id, "status": report["status"], "official": report["official_global_cli_three_decimals"]}), flush=True)
    if any(report["status"] != "PASS" for report in summaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
