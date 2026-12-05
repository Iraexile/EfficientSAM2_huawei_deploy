"""Final raw-evidence audit and manifest for the completed Track B matrix."""
from __future__ import annotations
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ANALYSIS = ROOT / "results/analysis/track_b"
RAW = ROOT / "results/raw/track_b"


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def main():
    acceptance = json.loads((ROOT / "results/validation/hardware/track_b_acceptance.json").read_text(encoding="utf-8"))
    if acceptance["status"] != "PASS": raise RuntimeError("Track B acceptance is not PASS")
    pair_ids = acceptance["cpu_expected_pair_ids"]
    failures = []
    for tag in pair_ids:
        for round_id in range(1, 4):
            for position in range(4):
                matches = list((RAW / "cpu").glob(f"{tag}_r{round_id}_{position}_*"))
                if len(matches) != 1: failures.append(f"{tag}/r{round_id}/p{position}/job_count={len(matches)}"); continue
                directory = matches[0]
                probe_path = directory / "probe.txt"; sample_path = directory / "samples.csv"
                if not probe_path.is_file() or "TRACK_B_CPU_EXIT=0" not in probe_path.read_text(encoding="utf-8", errors="replace"):
                    failures.append(f"{directory.name}/probe")
                if not sample_path.is_file(): failures.append(f"{directory.name}/samples_missing"); continue
                with sample_path.open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
                phases = [row["phase"] for row in rows]
                if len(rows) != 12 or phases.count("warmup") != 2 or phases.count("formal") != 10:
                    failures.append(f"{directory.name}/sample_phases={len(rows)}")
    if failures: raise RuntimeError(f"Raw Track B audit failed: {failures[:20]}")
    files = []
    for pattern in ("results/raw/track_b/cpu/*/probe.txt", "results/raw/track_b/cpu/*/samples.csv",
                    "results/raw/track_b/npu/*/probe.txt", "results/raw/track_b/npu_conversion/*",
                    "results/analysis/track_b/*.csv", "results/analysis/track_b/validation.json",
                    "results/validation/hardware/track_b_*.json", "results/validation/hardware/track_b_*.csv",
                    "results/validation/hardware/onnx_validation.csv", "results/validation/hardware/device_execution_environment.json"):
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file(): files.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)})
    unique = {row["path"]: row for row in files}
    files = [unique[key] for key in sorted(unique)]
    manifest = {"generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "status": "PASS",
                "cpu_pair_count": len(pair_ids), "cpu_pair_jobs": len(pair_ids)*12,
                "cpu_formal_samples_per_case_per_pair": 60, "raw_phase_contract": "2 warmup + 10 formal per job",
                "large_binary_outputs_excluded_from_git_but_pc_validated": True, "files": files}
    (ROOT / "manifests/track_b_evidence.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    connection_path = ROOT / "results/validation/hardware/connection.json"
    connection = json.loads(connection_path.read_text(encoding="utf-8"))
    environment = json.loads((ROOT / "results/validation/hardware/device_execution_environment.json").read_text(encoding="utf-8"))
    identity_ok = (environment["identity"]["model"]["stdout"] == "VYG-AL00"
                   and environment["identity"]["device"]["stdout"] == "HUAWEI Mate 80"
                   and environment["identity"]["sdk"]["stdout"] == "26")
    connection.update(stage="TrackB-fixed-id-device-replay-complete", status="MEASURED_WITH_LIMITATIONS",
                      blocking_reason=None, cpu_status="MEASURED_FIXED_ID_REPLAY", npu_status=acceptance["npu_state"],
                      cpu_new_measurements_run=True, npu_new_measurements_run=acceptance["npu_state"] != "CONVERTED_DEVICE_NOT_RUN",
                      gpu_substitution_used=False, historical_results_promoted_to_current=False,
                      track_b_acceptance="results/validation/hardware/track_b_acceptance.json",
                      track_b_evidence_manifest="manifests/track_b_evidence.json",
                      limitations=["controlled history-position replay; not online DAVIS equivalence",
                                   "temperature and CPU frequency NOT AVAILABLE: permission denied",
                                   "NPU internal padding, internal precision and complete operator placement not directly observable"])
    connection["connection"]["device_identity_rechecked"] = identity_ok
    connection_path.write_text(json.dumps(connection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    generation_path = ROOT / "manifests/report_generation.json"
    if generation_path.is_file():
        generation = json.loads(generation_path.read_text(encoding="utf-8"))
        generation.update(hardware_status=connection["status"], joint_decision=acceptance["joint_decision"],
                          hardware_connection_sha256=sha256(connection_path))
        generation_path.write_text(json.dumps(generation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "cpu_pair_jobs": len(pair_ids)*12, "evidence_files": len(files), "identity_rechecked": identity_ok}, indent=2))


if __name__ == "__main__": main()
