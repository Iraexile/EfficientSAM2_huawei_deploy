"""Cross-file Phase A acceptance; fails closed on missing or stale evidence."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    protocol = json.loads((ROOT / "configs/protocol.sha256.json").read_text(encoding="utf-8"))
    onnx = json.loads((ROOT / "results/onnx_validation/summary.json").read_text(encoding="utf-8"))
    abba_path = ROOT / "results/abba/summary.json"
    abba = json.loads(abba_path.read_text(encoding="utf-8"))
    raw = rows(ROOT / "results/abba/raw_samples.csv")
    paired = rows(ROOT / "results/abba/paired_rounds.csv")
    models = rows(ROOT / "results/model_manifest.csv")
    exports = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "results/replay_export").glob("*.json"))]
    current_sources = {"replay_graph": sha256(HERE / "replay_graph.py"), "export_replay": sha256(HERE / "export_replay.py")}
    checks = {
        "protocol_identity": protocol["sha256"] == sha256(ROOT / "configs/protocol.json") == "fa8ecdb3042bad9e4961430ca3b79e0a842fb3351d1df28bffaaab7a179739ff",
        "onnx_93_pass": onnx["status"] == "PASS" and onnx["rows"] == 93 and not onnx["failures"] and not onnx["dynamic_identity_failures"],
        "five_export_manifests": len(exports) == 5 and all(item["status"] == "PASS" for item in exports),
        "export_source_identity": all(item["source_sha256"][key] == value for item in exports for key, value in current_sources.items()),
        "twenty_model_identities": len(models) == 20,
        "device_16_smoke": abba["smoke_jobs"] == 16 and abba["all_smoke_pass"],
        "device_192_formal_jobs": abba["formal_jobs"] == 192,
        "device_1920_formal_samples": abba["formal_samples"] == 1920 and sum(row["phase"] == "formal" for row in raw) == 1920,
        "device_384_warmup_samples": abba["warmup_samples"] == 384 and sum(row["phase"] == "warmup" for row in raw) == 384,
        "forty_eight_paired_rounds": len(paired) == 48,
        "dynamic_ids_same_build": abba["all_dynamic_ids_same_build_pass"],
        "strict_device_numerics": abba["max_absolute_error"] is not None and abba["status"] == "PASS",
        "phase_a_report_present": (ROOT / "MVP05_PHASE_A_REAL_REPLAY_REPORT.md").is_file(),
    }
    result = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
              "formal_samples": 1920, "warmup_samples": 384, "paired_rounds": 48,
              "performance_gate_all_cases_rounds": abba["overall_all_cases_rounds_budget_10_positive"]}
    output = ROOT / "results/phase_a_validation.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
