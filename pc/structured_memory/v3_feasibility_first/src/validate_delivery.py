"""Final cross-artifact validation before staging the Feasibility-First delivery."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_json

CONFIGS = ["G0", "E0", "U50", "D2", "D3", "D1", "D4"]
REQUIRED_REPORTS = [
    "analysis-report.md", "stats-appendix.md", "figure-catalog.md",
    "V3_FEASIBILITY_A_DAVIS_QUALITY.md", "V3_FEASIBILITY_B_HARDWARE.md",
    "V3_FEASIBILITY_C_JOINT_DECISION.md", "REPRODUCTION.md",
]


def prediction_hash(path: Path, frame_count: int) -> str:
    digest = hashlib.sha256()
    for index in range(frame_count):
        name = f"{index:05d}.png"
        payload = (path / name).read_bytes()
        digest.update(name.encode("utf-8"))
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def main() -> None:
    checks = {}
    checks["required_reports"] = all((ROOT / name).is_file() and (ROOT / name).stat().st_size > 100 for name in REQUIRED_REPORTS)
    regression = json.loads((ROOT / "results/validation/bedroom18_E0/validation.json").read_text(encoding="utf-8"))
    bear = json.loads((ROOT / "results/validation/train_bear_E0/validation.json").read_text(encoding="utf-8"))
    bmx = json.loads((ROOT / "results/validation/train_bmx-bumps_E0/validation.json").read_text(encoding="utf-8"))
    checks["development_runtime_gates"] = all(item["status"] == "PASS" for item in (regression, bear, bmx))
    evaluation_control_path = ROOT / "results/validation/evaluation_control.json"
    evaluation_control = json.loads(evaluation_control_path.read_text(encoding="utf-8"))
    checks["official_gt_and_smoke_controls"] = evaluation_control["status"] == "PASS"

    sequences = [
        line.strip() for line in (ROOT.parents[2] / "pc/outputs/davis2017/DAVIS/ImageSets/2017/val.txt").read_text().splitlines() if line.strip()
    ]
    task_count = 0
    task_failures = []
    for config in CONFIGS:
        for sequence in sequences:
            summary_path = ROOT / "results/raw/track_a" / config / sequence / "run_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            task_count += 1
            expected_prediction = ROOT / "results/predictions/track_a" / config / sequence
            actual_hash = prediction_hash(expected_prediction, int(summary["task"]["frame_count"]))
            valid = (
                summary["status"] == "PASS"
                and all(summary["checks"].values())
                and summary["prediction"]["sha256"] == actual_hash
                and summary["task"]["source_sha256"]["runner"] == sha256_file(HERE / "run_track_a.py")
                and summary["task"]["source_sha256"]["adapter"] == sha256_file(HERE / "davis_runtime.py")
                and summary["task"]["input_manifest_sha256"] == sha256_file(ROOT / "manifests/dataset_manifest.json")
            )
            if not valid:
                task_failures.append(f"{config}/{sequence}")
    checks["all_210_runtime_tasks_and_prediction_hashes"] = task_count == 210 and not task_failures

    quality_reports = []
    for config in CONFIGS:
        report = json.loads((ROOT / "results/raw/track_a/quality" / config / "evaluation.json").read_text(encoding="utf-8"))
        quality_reports.append(report)
    checks["all_7_official_evaluations"] = all(report["status"] == "PASS" and all(report["checks"].values()) for report in quality_reports)
    analysis = json.loads((ROOT / "results/analysis/validation.json").read_text(encoding="utf-8"))
    checks["analysis_and_figures"] = analysis["status"] == "PASS" and all(analysis["checks"].values())
    last_failures = json.loads((ROOT / "results/raw/track_a/last_failures.json").read_text(encoding="utf-8"))
    checks["no_unresolved_matrix_failures"] = not last_failures["task_ids"]

    compression = json.loads((ROOT / "manifests/evidence_compression.json").read_text(encoding="utf-8"))
    compression_valid = compression["all_decompression_verified"]
    for row in compression["files"]:
        archive = ROOT / row["archive"]
        source = ROOT / row["source"]
        compression_valid &= archive.is_file() and sha256_file(archive) == row["archive_sha256"]
        compression_valid &= gzip.decompress(archive.read_bytes()) == source.read_bytes()
    expected_selection_events = len(list(ROOT.glob("results/raw/track_a/*/*/selection_events.json"))) + len(list(ROOT.glob("results/validation/*/selection_events*.json")))
    checks["selection_event_archives_complete_and_verified"] = compression_valid and compression["archive_count"] == expected_selection_events

    hardware = json.loads((ROOT / "results/validation/hardware/connection.json").read_text(encoding="utf-8"))
    measured = hardware["status"] == "MEASURED_WITH_LIMITATIONS"
    checks["hardware_state_explicit"] = (
        hardware["status"] in ("BLOCKED", "READY_FOR_EXPLICIT_DEVICE_RUN", "MEASURED_WITH_LIMITATIONS")
        and not hardware["historical_results_promoted_to_current"]
        and not hardware["gpu_substitution_used"]
    )
    if hardware["status"] == "BLOCKED":
        checks["blocked_hardware_not_claimed_as_measured"] = not hardware["cpu_new_measurements_run"] and not hardware["npu_new_measurements_run"]
    if measured:
        track_b_path = ROOT / "results/validation/hardware/track_b_acceptance.json"
        track_b = json.loads(track_b_path.read_text(encoding="utf-8")) if track_b_path.is_file() else {"status": "MISSING"}
        checks["track_b_cpu_matrix_and_outputs_validated"] = (
            track_b.get("status") == "PASS"
            and track_b.get("cpu_smoke_cases_valid") == 16
            and track_b.get("all_cpu_outputs_pc_validated") is True
            and set(track_b.get("cpu_complete_pair_ids", [])) == set(track_b.get("cpu_expected_pair_ids", []))
        )
        checks["track_b_scope_limits_explicit"] = (
            track_b.get("online_selector_speedup_claimed") is False
            and track_b.get("end_to_end_davis_speedup_claimed") is False
            and track_b.get("internal_padding_claimed_absent") is False
            and track_b.get("theoretical_flops_used_as_latency") is False
        )

    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "runtime_task_count": task_count,
        "task_failures": task_failures,
        "official_quality_configs": CONFIGS,
        "hardware_status": hardware["status"],
        "selection_event_archive_count": compression["archive_count"],
        "prediction_pngs_not_staged": True,
        "large_tensors_not_staged": True,
    }
    write_json(ROOT / "results/validation/delivery_validation.json", report)

    track_b_core = [
        "manifests/track_b_evidence.json",
        "results/validation/hardware/track_b_acceptance.json",
        "results/validation/hardware/track_b_export_manifest.json",
        "results/validation/hardware/track_b_model_manifest.csv",
        "results/validation/hardware/device_execution_environment.json",
        "results/validation/hardware/onnx_validation.csv",
        "results/analysis/track_b/smoke_summary.csv",
        "results/analysis/track_b/performance_summary.csv",
        "results/analysis/track_b/paired_rounds.csv",
        "results/analysis/track_b/pair_decisions.csv",
        "results/analysis/track_b/device_output_validation.csv",
    ] if measured else []
    core_files = REQUIRED_REPORTS + track_b_core + [
        "EXPERIMENT_PROTOCOL.md", "configs/protocol.json", "manifests/dataset_manifest.json",
        "manifests/evaluation_source.json", "manifests/evidence_compression.json",
        "results/analysis/config_summary.csv", "results/analysis/paired_video_metrics.csv",
        "results/analysis/bootstrap.csv", "results/analysis/paired_statistics.csv",
    ]
    write_json(ROOT / "manifests/delivery_manifest.json", {
        "validation_report": "results/validation/delivery_validation.json",
        "validation_status": report["status"],
        "core_files": [{"path": name, "sha256": sha256_file(ROOT / name)} for name in core_files],
        "hardware_status": hardware["status"],
    })
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
