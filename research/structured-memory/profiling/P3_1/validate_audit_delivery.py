#!/usr/bin/env python3
"""Validate audit CSV structure and evidence-claim boundaries using stdlib csv."""
from pathlib import Path
import csv
import json

OUT = Path(__file__).resolve().parent
EXPECTED = {
    "evidence_hashes.csv": (10, 447),
    "baseline_correctness.csv": (None, 27),
    "model_semantics.csv": (7, None),
    "controlled_comparison_precheck.csv": (5, None),
    "flash_feasibility.csv": (4, None),
}


def parse_standard_csv(name, expected_columns, expected_rows):
    path = OUT / name
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream, strict=True))
    assert len(rows) >= 2, f"{name}: no data rows"
    header = rows[0]
    assert len(header) == len(set(header)), f"{name}: duplicate headers"
    assert all(header), f"{name}: empty header"
    if expected_columns is not None:
        assert len(header) == expected_columns, f"{name}: expected {expected_columns} columns, got {len(header)}"
    bad = [(index + 2, len(row)) for index, row in enumerate(rows[1:]) if len(row) != len(header)]
    assert not bad, f"{name}: inconsistent column counts {bad}"
    data_rows = len(rows) - 1
    if expected_rows is not None:
        assert data_rows == expected_rows, f"{name}: expected {expected_rows} rows, got {data_rows}"
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        dictionaries = list(csv.DictReader(stream, strict=True))
    assert all(None not in row and None not in row.values() for row in dictionaries), f"{name}: overflow fields"
    return {"file": name, "columns": len(header), "data_rows": data_rows, "csv_parse": "PASS"}, header, dictionaries


def main():
    validation = []
    parsed = {}
    for name, (columns, rows) in EXPECTED.items():
        result, header, dictionaries = parse_standard_csv(name, columns, rows)
        validation.append(result)
        parsed[name] = (header, dictionaries)

    hashes = parsed["evidence_hashes.csv"][1]
    recorded = [row for row in hashes if row["recorded_sha256"]]
    computed_only = [row for row in hashes if not row["recorded_sha256"]]
    assert len(hashes) == 447
    assert len(recorded) == 148 and all(row["hash_match"] == "TRUE" for row in recorded)
    assert len(computed_only) == 299
    assert all(row["hash_evidence_status"] == "VERIFIED_AGAINST_RECORDED_SHA256" for row in recorded)
    assert all(row["hash_evidence_status"] == "COMPUTED_THIS_AUDIT_NO_PRIOR_HASH" for row in computed_only)
    assert not [row for row in hashes if row["hash_match"] in ("FALSE", "MISSING")]

    baseline = parsed["baseline_correctness.csv"][1]
    assert len(baseline) == 27
    assert sum(row["strict_pass"] == "TRUE" for row in baseline) == 25
    assert {row["case"] for row in baseline if row["strict_pass"] == "FALSE"} == {"memattn_k07", "memattn_steady"}
    assert all(row["historical_runs_total"] == "14" for row in baseline)
    assert all(row["historical_measured_iterations"] == "10" for row in baseline)
    assert all(row["saved_outputs_independently_recomputed"] == "1" for row in baseline)
    assert all(row["saved_output_iteration"] == "13" for row in baseline)
    assert all(row["new_device_inferences_this_audit"] == "0" for row in baseline)
    assert all(row["recompute_violations_match_csv"] == "TRUE" for row in baseline)
    for row in baseline:
        if row["case"] in ("memattn_k07", "memattn_steady"):
            assert row["formal_correctness_set"] == "FALSE"
            assert "Diagnostic only" in row["notes"]

    summary = json.loads((OUT / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary["evidence_hash_entries_computed_this_audit"] == 447
    assert summary["evidence_hash_entries_verified_against_recorded_sha256"] == 148
    assert summary["evidence_hash_entries_computed_only_no_prior_hash"] == 299
    assert summary["new_device_inferences_this_audit"] == 0
    assert summary["saved_device_outputs_independently_recomputed"] == 27
    assert summary["historical_device_measured_records_reused_not_rerun"] == 270

    report = (OUT / "FLASH_ATTENTION_PHASE0_2_AUDIT.md").read_text(encoding="utf-8")
    assert "447 项全部匹配" not in report
    assert "148" in report and "299" in report
    assert "没有重新执行这 270 次 measured 设备推理" in report
    assert "G0 原始 PyTorch→原始 ONNX" in report
    assert "K07、steady" in report and "严格 FAIL" in report

    result = {
        "status": "PASS",
        "csv_files": validation,
        "hash_claim": {"computed": 447, "prior_hash_comparisons": 148, "matched": 148, "computed_only": 299, "mismatches": 0},
        "saved_outputs_recomputed": 27,
        "historical_measured_device_records_reused": 270,
        "new_device_inferences": 0,
        "strict_fail_diagnostic_only": ["memattn_k07", "memattn_steady"],
    }
    (OUT / "csv_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
