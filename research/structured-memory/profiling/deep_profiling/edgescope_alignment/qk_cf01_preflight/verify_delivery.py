from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence_hashes.csv"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


with EVIDENCE.open("r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    assert reader.fieldnames == ["path", "bytes", "sha256"]
    assert all(None not in row and all(value is not None for value in row.values()) for row in rows)
paths = [row["path"] for row in rows]
assert len(paths) == len(set(paths)), "duplicate evidence paths"
actual = {
    str(path.relative_to(ROOT)).replace("\\", "/")
    for path in ROOT.rglob("*")
    if path.is_file() and path != EVIDENCE and "__pycache__" not in path.parts
}
assert set(paths) == actual, f"evidence file set mismatch: missing={sorted(actual-set(paths))}, stale={sorted(set(paths)-actual)}"
for row in rows:
    path = ROOT / row["path"]
    assert path.stat().st_size == int(row["bytes"]), f"size mismatch: {row['path']}"
    assert sha256(path) == row["sha256"], f"hash mismatch: {row['path']}"

csv_count = 0
for path in ROOT.rglob("*.csv"):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames, f"missing header: {path}"
        for line_number, row in enumerate(reader, 2):
            assert None not in row, f"extra fields: {path}:{line_number}"
            assert all(value is not None for value in row.values()), f"missing fields: {path}:{line_number}"
    csv_count += 1

required = {
    "QK_CF01_PREFLIGHT_REPORT.md",
    "QK_CF01_PREFLIGHT_MANIFEST.json",
    "QK_CF01_HASH_AUDIT.csv",
    "QK_CF01_DEVICE_CAPABILITIES.json",
    "QK_CF01_CORRECTNESS_SMOKE_REPORT.md",
    "validation_summary.json",
    "validation_run.log",
}
assert required.issubset(actual), f"missing required delivery: {sorted(required-actual)}"
manifest = json.loads((ROOT / "QK_CF01_PREFLIGHT_MANIFEST.json").read_text(encoding="utf-8"))
summary = json.loads((ROOT / "validation_summary.json").read_text(encoding="utf-8"))
assert manifest["overall_status"] == summary["overall_status"] == "FAIL"
assert manifest["wave1_all_prerequisites_satisfied"] is False
assert summary["wave1_prerequisites_satisfied"] is False
assert manifest["scope"]["formal_measured_samples"] == 0
assert manifest["scope"]["wave1_started"] is False
assert manifest["scope"]["wave2_started"] is False
assert summary["standard_csv_parser_validation"]["QK_CF01_HASH_AUDIT.csv"]["rows"] == 54
for case in ("dynamic_topk_f007_l0_qk", "dynamic_mtp_f007_l1_qk"):
    data = manifest["cases"][case]
    assert data["status"] == "FAIL" and data["exit_code"] == 21
    assert data["failure"] == "unknown_exception"
    assert data["input_readback"]["pass"] is True
    assert data["output_parts"] == []
    assert data["violations"] is None and data["nonfinite"] is None
    assert data["timestamp_ok_marker_count"] == 0

print(json.dumps({
    "delivery_verification": "PASS",
    "preflight_status": "FAIL",
    "evidence_files_verified": len(rows),
    "csv_files_parsed": csv_count,
    "formal_measured_samples": 0,
    "wave1_prerequisites_satisfied": False,
}, indent=2))
