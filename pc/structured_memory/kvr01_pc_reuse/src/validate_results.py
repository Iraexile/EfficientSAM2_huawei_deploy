"""Validate archived KVR-01 results and the public evidence boundary."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEQUENCES = ("bike-packing", "drift-straight")
VARIANTS = ("R0", "R1", "R2", "R3", "R4")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    numerical = read_json(OUT / "numerical_aggregate.json")
    assert numerical["status"] == "PASS" and numerical["atol"] == numerical["rtol"] == 1e-4
    for sequence in SEQUENCES:
        result = numerical["sequences"][sequence]
        assert result["metric_checks"] == 1916
        assert result["metric_violations"] == result["nonfinite"] == 0
        assert result["variant_id_comparisons"] == result["variant_id_exact"] == 176
        assert result["captured_p1_cpu_r0_id_comparisons"] == result["captured_p1_cpu_r0_id_exact"] == 44
        assert result["captured_p1_cpu_r0_metrics_within_tolerance"] is True
        invalidation = read_json(OUT / f"{sequence}_invalidation_tests.json")
        assert invalidation["status"] == "PASS" and len(invalidation["tests"]) == 11
        rows = read_csv(OUT / f"{sequence}_performance_raw.csv")
        assert len(rows) == 165
        for round_id in range(3):
            expected_order = VARIANTS if round_id % 2 == 0 else tuple(reversed(VARIANTS))
            for order_index, variant in enumerate(expected_order):
                selected = [row for row in rows if int(row["round"]) == round_id and row["variant"] == variant]
                assert len(selected) == 11
                assert {int(row["order_index"]) for row in selected} == {order_index}
                assert [int(row["frame"]) for row in selected] == list(range(7, 18))
                assert [int(row["online_N"]) for row in selected] == list(range(1, 12))
                assert all(float(row["frame_ms"]) > 0 and float(row["cumulative_ms"]) > 0 for row in selected)
        environment = read_json(OUT / f"{sequence}_performance_environment.json")
        assert environment["torch_threads"] == 4 and environment["interop_threads"] == 1
        assert environment["float32_matmul_precision"] == "highest"
        assert environment["cuda_used_for_replay_or_performance"] is False
    selection = read_json(OUT / "sample_selection.json")
    assert selection["frozen_before_performance"] is True
    assert [row["sequence"] for row in selection["selected"]] == list(SEQUENCES)
    assert len(selection["all_videos"]) == 6 and selection["future_ground_truth_used"] is False
    performance = read_json(OUT / "performance_aggregate.json")
    assert len(read_csv(OUT / "performance_run_summary.csv")) == 30
    assert len(read_csv(OUT / "performance_paired_rounds.csv")) == 30
    assert len(read_csv(OUT / "performance_cumulative_by_n.csv")) == 110
    assert len(read_csv(OUT / "theoretical_condition_projection_by_n.csv")) == 110
    assert performance["measurement_boundary"].endswith("not E2E")
    assert (OUT / "kvr01_amortization.png").stat().st_size > 0
    assert (OUT / "kvr01_theoretical_projection.png").stat().st_size > 0
    assert (ROOT / "KVR01_REPORT.md").is_file() and (ROOT / "REPRODUCTION.md").is_file()

    forbidden_suffixes = {".npy", ".npz", ".pt", ".pth", ".onnx", ".om", ".zip", ".hap"}
    private_files = [path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*")
                     if path.is_file() and "artifacts" not in path.parts and path.suffix.lower() in forbidden_suffixes]
    assert not private_files, private_files
    leaked = []
    pattern = re.compile(r"(?:[A-Za-z]:[\\/]Users[\\/]|" + r"/Us" + r"ers/|ghp_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+)")
    for path in ROOT.rglob("*"):
        if not path.is_file() or "artifacts" in path.parts or path.suffix.lower() not in {".md", ".py", ".json", ".csv"}:
            continue
        match = pattern.search(path.read_text(encoding="utf-8"))
        if match:
            leaked.append({"path": path.relative_to(ROOT).as_posix(), "match": match.group(0)})
    assert not leaked, leaked
    result = {
        "schema": "kvr01-deliverable-validation/v1",
        "status": "PASS",
        "numerical_metric_checks": 3832,
        "numerical_violations": 0,
        "nonfinite": 0,
        "performance_raw_rows": 330,
        "paired_rounds_per_variant_per_sequence": 3,
        "videos": list(SEQUENCES),
        "private_tensor_model_dataset_or_credential_files": [],
        "absolute_local_path_or_token_patterns": [],
        "causal_closed_loop_quality_claim": False,
        "mobile_or_cat_performance_claim": False,
    }
    (OUT / "deliverable_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
