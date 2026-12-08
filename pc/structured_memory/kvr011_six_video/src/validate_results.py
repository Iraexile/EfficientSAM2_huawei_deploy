"""Validate KVR-01.1 coverage, fixed-input copies and public evidence boundary."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
PRIOR = ROOT.parent / "kvr01_pc_reuse" / "results"
SEQUENCES = ("dog", "bike-packing", "drift-straight", "kite-surf", "goat", "soapbox")
OLD = ("bike-packing", "drift-straight")
NEW = ("dog", "kite-surf", "goat", "soapbox")
VARIANTS = ("R0", "R1", "R2", "R3", "R4")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    numerical = read_json(OUT / "numerical_aggregate.json")
    assert numerical["status"] == "PASS" and numerical["atol"] == numerical["rtol"] == 1e-4
    total_raw = 0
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
        total_raw += len(rows)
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
        if sequence in NEW:
            smr = read_json(OUT / f"{sequence}.smr_summary.json")
            assert smr["status"] == "PASS" and smr["same_backend_comparisons"] == 176
            assert smr["same_backend_exact_order"] == smr["same_backend_exact_set"] == 176
            assert smr["same_backend_mass_violations"] == 0
            assert len(read_csv(OUT / f"{sequence}.smr_diagnostics.csv")) == 220
            assert read_json(OUT / f"{sequence}_performance_preflight.json")["status"] == "PASS"
            assert environment["mkl_available"] is True
            assert "system_before_sequence" in environment and "system_after_sequence" in environment

    fixed_copy_files = []
    for sequence in OLD:
        names = [f"{sequence}.{suffix}" for suffix in (
            "numerical_metrics.csv", "id_diagnostics.csv", "cache_events.csv", "capture_vs_cpu_r0.csv", "numerical_summary.json")]
        names += [f"{sequence}_{suffix}" for suffix in (
            "invalidation_tests.json", "performance_raw.csv", "performance_environment.json", "capture_validation.json")]
        for name in names:
            source, copied = PRIOR / name, OUT / name
            assert source.read_bytes() == copied.read_bytes(), f"Old result changed: {name}"
            fixed_copy_files.append({"path": name, "sha256": hashlib.sha256(copied.read_bytes()).hexdigest()})
    for name in ("sample_selection.json", "p0_cumulative_union_by_frame.csv"):
        assert (PRIOR / name).read_bytes() == (OUT / name).read_bytes()
        fixed_copy_files.append({"path": name, "sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest()})
    write_json = lambda value: (OUT / "fixed_input_copy_validation.json").write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_json({"schema": "kvr011-fixed-copy-validation/v1", "status": "PASS", "files": fixed_copy_files})

    capture = read_json(OUT / "capture_asset_verification.json")
    assert capture["status"] == "PASS" and set(capture["sequences"]) == set(NEW)
    assert sum(item["npy_files_sha256_verified"] for item in capture["sequences"].values()) == 1276
    assert all(item["recent_smr_fifo_set_exact"] == 44 and item["raw_assets_published"] is False
               for item in capture["sequences"].values())

    selection = read_json(OUT / "sample_selection.json")
    assert selection["frozen_before_performance"] is True
    assert [row["sequence"] for row in selection["selected"]] == list(OLD)
    assert len(selection["all_videos"]) == 6 and selection["future_ground_truth_used"] is False
    performance = read_json(OUT / "performance_aggregate.json")
    assert len(read_csv(OUT / "performance_run_summary.csv")) == 90
    assert len(read_csv(OUT / "performance_paired_rounds.csv")) == 90
    assert len(read_csv(OUT / "performance_cumulative_by_n.csv")) == 330
    assert len(read_csv(OUT / "theoretical_condition_projection_by_n.csv")) == 330
    assert len(read_csv(OUT / "video_level_paired_summary.csv")) == 24
    assert len(read_csv(OUT / "mechanism_by_video.csv")) == 24
    assert len(read_csv(OUT / "performance_incremental_r4_pairs.csv")) == 36
    assert performance["measurement_boundary"].endswith("not E2E")
    assert read_json(OUT / "video_level_aggregate.json")["video_count"] == 6
    smr = read_json(OUT / "smr_aggregate.json")
    assert smr["status"] == "PASS" and smr["totals"]["same_backend_comparisons"] == 704
    assert smr["totals"]["same_backend_exact_order"] == smr["totals"]["same_backend_exact_set"] == 704
    assert smr["totals"]["same_backend_mass_violations"] == 0
    assert all(item["status"] == "MISSING" for item in smr["old_sequences"].values())
    for name in ("kvr011_cumulative_absolute.png", "kvr011_cumulative_paired_rounds.png", "kvr011_video_level_summary.png"):
        assert (OUT / name).stat().st_size > 0
    assert (ROOT / "KVR011_REPORT.md").is_file() and (ROOT / "REPRODUCTION.md").is_file()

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
        "schema": "kvr011-deliverable-validation/v1", "status": "PASS",
        "numerical_metric_checks": 11496, "numerical_violations": 0, "nonfinite": 0,
        "dynamic_block_id_comparisons": 1056, "captured_p1_block_id_comparisons": 264,
        "new_same_backend_smr_comparisons": 704, "old_smr_status": "MISSING",
        "performance_raw_rows": total_raw, "paired_rounds_per_variant_per_sequence": 3,
        "videos": list(SEQUENCES), "old_result_copies_byte_equal": True,
        "private_tensor_model_dataset_or_credential_files": [],
        "absolute_local_path_or_token_patterns": [],
        "causal_closed_loop_quality_claim": False, "mobile_or_cat_performance_claim": False,
    }
    assert total_raw == 990
    (OUT / "deliverable_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
