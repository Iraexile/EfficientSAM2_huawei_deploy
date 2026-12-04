"""Track B0 live connection check and read-only historical asset inventory."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_csv, write_json

ASSETS = {
    "cpu_device_runbook": "experiments/DEVICE_RUNBOOK.md",
    "cpu_historical_error_audit": "experiments/CPU_AUDIT.md",
    "cpu_mslite_runner": "entry/src/main/cpp/mslite_runner.cpp",
    "cpu_p2a_native_benchmark": "experiments/native/p2a_bench.cpp",
    "cpu_p2a_runner": "experiments/p2a_run.sh",
    "p4_replay_readme": "pc/p4/P4_REPRODUCTION.md",
    "p4_shape_scan": "pc/p4/checkpoint2/analysis/equal_flops_shape_scan.csv",
    "p4_numerical_validation": "pc/p4/results/independent_numerical_validation.csv",
    "p4_dynamic_assets": "pc/p4/checkpoint2/assets/dynamic_topk_f007_l0_qk/meta.json",
    "npu_cann_probe": "experiments/native/npu_cann_probe.cpp",
    "npu_cann_inventory": "experiments/npu_cann_inventory.py",
    "npu_cann_batch_runner": "experiments/run_npu_cann_batch.sh",
    "npu_conversion_report": "experiments/NPU_21_GRAPH_CONVERSION_REPORT.md",
    "npu_device_report": "experiments/NPU_21_GRAPH_REPORT.md",
    "npu_warm_diagnostic_report": "experiments/NPU_DIAG_STAGE_REPORT.md",
    "npu_warm_raw_summary": "experiments/logs/npu_diag_summary.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hdc", type=Path,
        default=Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe"),
    )
    args = parser.parse_args()
    hdc = args.hdc.resolve()
    checked_at = dt.datetime.now(dt.timezone.utc).isoformat()
    if hdc.is_file():
        completed = subprocess.run(
            [str(hdc), "list targets"], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=False,
        )
        output = completed.stdout
        normalized = output.strip()
        target_count = 0 if normalized in ("", "[Empty]") else len([line for line in normalized.splitlines() if line.strip()])
        connection = {
            "hdc_path": str(hdc), "hdc_sha256": sha256_file(hdc),
            "command": [str(hdc), "list targets"], "exit_code": completed.returncode,
            "target_count": target_count,
            "output_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
            "empty_output_normalized": normalized if target_count == 0 else "[redacted target identifiers]",
            "device_identity_rechecked": False,
        }
    else:
        target_count = 0
        connection = {
            "hdc_path": str(hdc), "command": [str(hdc), "list targets"],
            "exit_code": None, "target_count": 0, "error": "HDC executable not found",
            "device_identity_rechecked": False,
        }
    inventory = []
    for name, relative in ASSETS.items():
        path = WORKSPACE / relative
        exists = path.is_file()
        inventory.append({
            "asset": name, "path": relative, "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "sha256": sha256_file(path) if exists else None,
            "role": "Historical/reusable asset only; not a current compact-shape performance result",
        })
    ready = connection.get("exit_code") == 0 and target_count > 0
    report = {
        "stage": "TrackB0-live-connection-and-assets",
        "checked_at_utc": checked_at,
        "status": "READY_FOR_EXPLICIT_DEVICE_RUN" if ready else "BLOCKED",
        "blocking_reason": None if ready else "No HDC target is currently visible; CPU/NPU timing and numerical validation cannot be executed.",
        "connection": connection,
        "cpu_status": "READY_FOR_EXPLICIT_DEVICE_RUN" if ready else "BLOCKED",
        "npu_status": "READY_FOR_EXPLICIT_DEVICE_RUN" if ready else "BLOCKED",
        "cpu_new_measurements_run": False,
        "npu_new_measurements_run": False,
        "gpu_substitution_used": False,
        "historical_results_promoted_to_current": False,
        "required_when_ready": [
            "Recheck Mate 80 identity and permissions without publishing serial identifiers",
            "Numerical correctness before every timing shape",
            "Real compact contiguous K/V and fixed block IDs; zero online selector",
            "Separate single-layer and serial four-layer paths",
            "ABBA, 3 rounds, normally 10 samples per run; retain raw timing and temperature/frequency evidence",
        ],
        "asset_count": len(inventory),
        "assets_present": sum(row["exists"] for row in inventory),
    }
    output_dir = ROOT / "results" / "validation" / "hardware"
    write_csv(output_dir / "asset_inventory.csv", inventory)
    write_json(output_dir / "connection.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not ready:
        print("Track B remains BLOCKED; Track A may continue.", flush=True)


if __name__ == "__main__":
    main()
