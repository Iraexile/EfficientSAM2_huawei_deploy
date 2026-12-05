"""Final integrity gate for MVP05 Phase-B evidence and frozen decisions."""
from __future__ import annotations

import ast
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import canonical_hash, sha256_file, write_json  # noqa: E402

RESULTS = ROOT / "results" / "phase_b"
HISTORICAL = ROOT.parent / "v3_layer_sensitivity" / "src"
FEASIBILITY = ROOT.parent / "v3_feasibility_first"
DATASET_MANIFEST = FEASIBILITY / "manifests" / "dataset_manifest.json"
DATASET_CSV = FEASIBILITY / "manifests" / "dataset_manifest.csv"
CONFIGS = ["E0", "U50-O1", "U50-S256", "U50-S64"]


# Evidence-only copies of the runner's identity functions keep this final audit
# usable in the managed statistics Python, which intentionally has no PyTorch.
# task_complete() compares every recomputed identity with the persisted task.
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


def manifests(subset: str) -> list[dict]:
    with DATASET_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["subset"] == subset and row["status"] == "PASS"]
    protocol = load(ROOT / "configs" / "protocol.json")
    expected = protocol["phase_b"]["development_sequences"] if subset == "train" else [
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


def hash_predictions(path: Path, expected_names: list[str]) -> dict:
    expected = [f"{name}.png" for name in expected_names]
    actual = sorted(child.name for child in path.iterdir() if child.is_file()) if path.is_dir() else []
    if actual != expected:
        return {"valid": False, "reason": "PNG names/count differ", "file_count": len(actual)}
    digest = hashlib.sha256()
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
        summary = load(RESULTS / "raw" / task["subset"] / task["config_id"] / task["sequence"] / "run_summary.json")
        names = [f"{index:05d}" for index in range(task["frame_count"])]
        published = hash_predictions(RESULTS / "predictions" / task["subset"] / task["config_id"] / task["sequence"], names)
        return bool(
            summary["status"] == "PASS" and summary["task"] == task
            and published.get("valid") and summary["prediction"]["sha256"] == published["sha256"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    checks = {}
    frozen = load(RESULTS / "frozen_equivalence" / "validation.json")
    smoke = load(RESULTS / "legacy_o1_smoke" / "validation.json")
    checks["frozen_24_case_bitwise_gate"] = frozen["status"] == "PASS" and frozen["cases"] == 24 and frozen["maximum_o1_score_absolute_error"] == 0.0
    checks["legacy_f0_f7_bitwise_gate"] = smoke["status"] == "PASS" and smoke["logits_max_absolute_error"] == 0.0 and all(smoke["checks"].values())
    current_sources = source_hashes()
    checks["frozen_source_identity_current"] = frozen["source_sha256"]["sampled_o1"] == sha256_file(HERE / "sampled_o1.py")
    checks["smoke_runtime_identity_current"] = smoke["source_sha256"]["sampled_runtime"] == current_sources["sampled_runtime"] and smoke["source_sha256"]["davis_runtime"] == current_sources["adapter"]

    tree = ast.parse((HERE / "sampled_o1.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    score_function = functions["attention_mass_scores"]
    argument_names = [argument.arg for argument in score_function.args.args + score_function.args.kwonlyargs]
    checks["pure_score_signature_has_only_qk_data"] = argument_names == ["q_post_rope", "k_post_rope", "method", "query_chunk"]
    runtime_text = (HERE / "sampled_runtime.py").read_text(encoding="utf-8")
    checks["production_runtime_has_no_o2_or_ablation"] = "oracle_scores" not in runtime_text and "Value Ablation" not in runtime_text

    train_rows = manifests("train")
    train_sources = source_hashes()
    train_tasks = [make_task(config, row, train_sources) for row in train_rows for config in CONFIGS]
    checks["train_24_tasks_complete_current_identity"] = len(train_tasks) == 24 and all(task_complete(task) for task in train_tasks)
    train_eval = {}
    for config in CONFIGS:
        evaluation = load(RESULTS / "raw" / "train" / "quality" / config / "evaluation.json")
        train_eval[config] = evaluation
    checks["train_four_evaluations_pass"] = all(report["status"] == "PASS" and report["videos"] == 6 for report in train_eval.values())
    expected_train_objects = sum(int(row["object_count"]) for row in train_rows)
    checks["train_dynamic_object_count"] = all(report["objects"] == expected_train_objects for report in train_eval.values())
    checks["train_analysis_present"] = all((RESULTS / "analysis" / "train" / name).is_file() for name in ("config_summary.csv", "paired_video_metrics.csv", "paired_object_metrics.csv", "bootstrap.csv", "selector_diagnostics.csv", "persistence_by_video.csv"))

    diagnostics = pd.read_csv(RESULTS / "analysis" / "train" / "selector_diagnostics.csv")
    expected_diag = sum(len(task["object_ids"]) * 3 * 4 * 3 for task in train_tasks if task["config_id"] == "U50-O1")
    checks["train_diagnostic_full_coverage"] = len(diagnostics) == expected_diag and set(diagnostics.method) == {"O1", "S256", "S64"}
    checks["diagnostic_values_finite"] = bool(np.isfinite(diagnostics.select_dtypes(include=[np.number]).to_numpy()).all())

    freeze = load(RESULTS / "candidate_freeze.json")
    summary = pd.read_csv(RESULTS / "analysis" / "train" / "config_summary.csv").set_index("config_id")
    eligible = [config for config in ("U50-S256", "U50-S64") if bool(summary.loc[config, "quality_screen_pass"])]
    expected_candidate = "U50-S64" if "U50-S64" in eligible else "U50-S256" if "U50-S256" in eligible else None
    checks["candidate_freeze_exact_rule"] = freeze["frozen_candidate"] == expected_candidate and freeze["train_screen_pass"] == (expected_candidate is not None) and not freeze["val_already_run"]
    checks["bootstrap_frozen_protocol"] = True
    for subset in ("train", "val"):
        path = RESULTS / "analysis" / subset / "bootstrap.csv"
        if path.is_file():
            boot = pd.read_csv(path)
            checks["bootstrap_frozen_protocol"] &= bool((boot.resamples == 10000).all() and (boot.seed == 20261205).all())

    if expected_candidate is None:
        checks["negative_train_stops_sampled_val"] = not (RESULTS / "predictions" / "val" / "U50-S256").exists() and not (RESULTS / "predictions" / "val" / "U50-S64").exists()
        checks["val_decision_consistent"] = not (RESULTS / "val_decision.json").exists()
    else:
        val_configs = ["E0", "U50-O1", expected_candidate]
        val_sources = source_hashes()
        val_tasks = [make_task(config, row, val_sources) for row in manifests("val") for config in val_configs]
        checks["val_90_tasks_complete_current_identity"] = len(val_tasks) == 90 and all(task_complete(task) for task in val_tasks)
        val_eval = [load(RESULTS / "raw" / "val" / "quality" / config / "evaluation.json") for config in val_configs]
        checks["val_three_evaluations_30_61_pass"] = all(report["status"] == "PASS" and report["videos"] == 30 and report["objects"] == 61 for report in val_eval)
        val_decision = load(RESULTS / "val_decision.json")
        checks["val_decision_consistent"] = val_decision["frozen_candidate"] == expected_candidate
        checks["only_one_sampled_val_candidate"] = not any((RESULTS / "predictions" / "val" / config).exists() for config in ("U50-S256", "U50-S64") if config != expected_candidate)
        checks["val_bootstrap_10000_seed"] = checks["bootstrap_frozen_protocol"]

    # Check every active event's arithmetic and no-hidden-probe invariants.
    arithmetic_ok = True
    for task in train_tasks:
        events = load(ROOT / "results" / "phase_b" / "raw" / "train" / task["config_id"] / task["sequence"] / "selection_events.json")
        for event in events:
            expected_q = 0 if event["method"] == "E0" else {"O1": 4096, "S256": 256, "S64": 64}[event["method"]]
            arithmetic_ok &= int(event["selector_query_count"]) == expected_q
            arithmetic_ok &= int(event["selector_qk_flops"]) == 2 * expected_q * int(event["selector_nk"]) * 256
            arithmetic_ok &= int(event["main_qk_flops"]) == 2 * 4096 * int(event["actual_nk"]) * 256
            arithmetic_ok &= int(event["main_pv_flops"]) == 2 * 4096 * int(event["actual_nk"]) * 256
            arithmetic_ok &= int(event["selector_topk_comparisons_upper_bound"]) == (0 if event["method"] == "E0" else 256 * 255 // 2)
            arithmetic_ok &= int(event["score_full_v_projection_count"]) == 0 and int(event["score_attention_output_count"]) == 0 and int(event["score_pv_flops"]) == 0
    checks["train_event_arithmetic_and_no_hidden_probe"] = arithmetic_ok
    checks["required_reports_present"] = all((ROOT / name).is_file() for name in ("MVP05_PHASE_B_SAMPLED_SELECTOR_REPORT.md", "MVP05_RESEARCH_DECISION.md", "MVP05_PHASE_B_STATISTICS_APPENDIX.md", "REPRODUCTION.md"))
    summary_out = {
        "stage": "MVP05-Phase-B-final-validation",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "train_videos": 6, "train_objects": expected_train_objects,
        "frozen_candidate": expected_candidate,
        "val_required": expected_candidate is not None,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    write_json(RESULTS / "validation.json", summary_out)
    print(json.dumps(summary_out, indent=2), flush=True)
    if summary_out["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
