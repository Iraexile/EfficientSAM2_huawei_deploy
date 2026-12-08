"""Validate public KVR-00 outputs without accessing private tensors or models."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    offline = read_json("offline_check_summary.json")
    graph = read_json("graph_projection_summary.json")
    native = read_csv(RESULTS / "native_condition_invariance.csv")
    pc = read_csv(RESULTS / "pc_projection_reuse_checks.csv")
    costs = read_csv(ROOT / "THEORETICAL_COSTS.csv")
    assert offline["status"] == "PASS"
    assert offline["native_checks"] == len(native) == 58
    assert offline["pc_checks"] == len(pc) == 16
    assert offline["native_all_byte_equal"] is True
    assert offline["pc_all_within_existing_tolerance"] is True
    assert offline["pc_all_byte_equal"] is False
    assert offline["new_video_or_device_execution"] is False
    assert offline["raw_tensors_published"] is False
    assert all(row["pass"] == "True" and int(row["different_bytes"]) == 0 for row in native)
    assert all(row["pass"] == "True" and int(row["violations"]) == 0 and int(row["nonfinite"]) == 0 for row in pc)
    byte_equal = [row for row in pc if row["byte_equal"] == "True"]
    assert len(byte_equal) == 8
    assert all(row["check"].startswith("real_e0_gather") and float(row["max_absolute_error"]) == 0 for row in byte_equal)
    numpy_rows = [row for row in pc if row["check"].startswith("numpy_condition")]
    assert len(numpy_rows) == 8 and all(row["byte_equal"] == "False" for row in numpy_rows)
    assert graph["projection_initializer_count"] == 24
    assert graph["all_kv_weights_256_by_64"] is True
    assert graph["weights_published"] is False
    assert all(graph[f"{kind}_weight_hashes_distinct_across_four_layers"] is True for kind in "qkv")

    unit = 2 * 64 * 256
    full_k = 4 * 4096 * unit
    selected_v = 4 * 2048 * unit
    assert (unit, full_k, selected_v) == (32768, 536870912, 268435456)
    n = 11
    expected = {
        "N11 K-only example": (n - 1) * full_k,
        "N11 V-only eager example": (n - 2) * selected_v,
        "N11 K+V eager example": (n - 1) * full_k + (n - 2) * selected_v,
    }
    cost_by_variant = {row["variant"]: row for row in costs}
    for variant, value in expected.items():
        assert int(cost_by_variant[variant]["cumulative_projection_savings_formula"].split()[0]) == value
    assert 4 * 4096 * 256 * 4 == 16 * 1024 * 1024
    assert 2 * 4 * 4096 * 64 * 4 == 8 * 1024 * 1024

    csv_counts = {}
    for path in sorted(ROOT.glob("*.csv")) + sorted(RESULTS.glob("*.csv")):
        rows = read_csv(path)
        assert rows, f"Empty CSV: {path.name}"
        csv_counts[path.name] = len(rows)

    private_patterns = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]",
        r"/" + "Users" + r"/",
        r"(?i)" + "gh" + "p_[A-Za-z0-9]+",
        r"(?i)" + "github" + "_pat_[A-Za-z0-9]+",
    ]
    scanned = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.suffix not in (".md", ".py", ".csv", ".json") and path.name != ".gitignore":
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in private_patterns:
            assert not re.search(pattern, text), f"Public-boundary pattern {pattern!r} in {path.name}"
        scanned.append(path.relative_to(ROOT).as_posix())

    output = {
        "schema": "kvr00-deliverable-validation/v1",
        "status": "PASS",
        "native_checks_passed": len(native),
        "pc_checks_passed_within_tolerance": len(pc),
        "pc_byte_equal_checks": len(byte_equal),
        "pc_non_byte_equal_numpy_checks": len(numpy_rows),
        "csv_row_counts": csv_counts,
        "public_boundary_files_scanned": len(scanned),
        "private_absolute_path_or_token_patterns_found": 0,
        "device_or_video_executed": False,
    }
    (RESULTS / "deliverable_validation.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
