"""Independent delivery validation using only saved raw files and standard parsers."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import statistics

H = Path(__file__).resolve().parent
A = H / "analysis"
D = H / "device_results"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def p50(xs):
    return statistics.median(xs)


def p90(xs):
    return sorted(xs)[max(0, math.ceil(0.9 * len(xs)) - 1)]


def close(a, b, label):
    a, b = float(a), float(b)
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8):
        raise AssertionError(f"{label}: {a} != {b}")


checks = {}

def record(name, fn):
    fn()
    checks[name] = "PASS"


def csv_structure():
    files = sorted(set(A.glob("*.csv")) | set(D.glob("**/*.csv")))
    empty = []
    malformed = []
    rows = 0
    used_dirs = set()
    for summary_name, sample_name in (("matrix_summary.csv", "fine_calibration_samples.csv"), ("schedule_summary.csv", "fine_schedule_samples.csv")):
        for r in read_csv(A / summary_name):
            used_dirs.add((D / r["run"] / r["job"]).resolve())
    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rr = list(csv.reader(f))
        if not rr:
            empty.append(str(path.relative_to(H)))
            continue
        width = len(rr[0])
        for line, row in enumerate(rr[1:], 2):
            if len(row) != width:
                item = {"path": str(path.relative_to(H)), "line": line, "fields": len(row), "expected": width}
                malformed.append(item)
                if path.parent.resolve() in used_dirs:
                    raise AssertionError(f"Malformed CSV in used result: {item}")
        rows += max(0, len(rr) - 1)
    checks["csv_files"] = len(files)
    checks["csv_data_rows"] = rows
    checks["csv_empty_files_preserved"] = empty
    # Early smoke/failed assets are immutable evidence. Structural defects are
    # reported explicitly; no malformed file from a used formal run is accepted.
    checks["csv_malformed_unused_preserved"] = malformed


def matrix_statistics():
    rr = read_csv(A / "matrix_summary.csv")
    assert len(rr) == 48
    for row in rr:
        path = D / row["run"] / row["job"] / "fine_calibration_samples.csv"
        raw = [r for r in read_csv(path) if int(r["variant"]) == int(row["variant"])]
        assert len(raw) == 12, (path, len(raw))
        values = [float(r["gpu_compute_ms"]) for r in raw]
        close(row["gpu_p50"], p50(values), f'{path} P50')
        close(row["gpu_p90"], p90(values), f'{path} P90')
        checks_file = path.with_name("fine_calibration_checks.csv")
        check = {int(r["variant"]): r for r in read_csv(checks_file)}[int(row["variant"])]
        assert check["pass"] == "1" and check["violations"] == "0" and check["nonfinite"] == "0"
        inputs = read_csv(path.with_name("fine_input_checks.csv"))
        assert inputs and all(r["pass"] == "1" for r in inputs)
    checks["matrix_groups_recomputed"] = len(rr)


def schedule_statistics():
    summary = read_csv(A / "schedule_summary.csv")
    assert len(summary) == 6
    for row in summary:
        path = D / row["run"] / row["job"] / "fine_schedule_samples.csv"
        raw_all = read_csv(path)
        raw = [r for r in raw_all if int(r["round"]) >= 0 and int(r["mode"]) == int(row["mode"])]
        assert len(raw_all) == 42 and len(raw) == 12
        for col, prefix in (("pair_wall_ms", "pair_wall_"), ("sum_gpu_ms", "gpu_sum_"), ("sum_encode_ms", "encode_sum_"), ("sum_submit_wait_ms", "wait_sum_")):
            values = [float(r[col]) for r in raw]
            close(row[prefix + "p50"], p50(values), f"{path} {col} P50")
            close(row[prefix + "p90"], p90(values), f"{path} {col} P90")
        assert all(r["pass"] == "1" for r in raw)
        expected_submits = 6 if int(row["mode"]) == 0 else 2
        assert int(row["submissions_per_pair"]) == expected_submits
        for worker in (0, 1):
            cc = read_csv(path.with_name(f"fine_schedule_checks_w{worker}.csv"))
            assert len(cc) == 6 and all(r["pass"] == "1" and r["violations"] == "0" and r["nonfinite"] == "0" for r in cc)
    validation = read_csv(A / "schedule_validation.csv")
    usable = [r for r in validation if r["usable"] == "True"]
    assert len(usable) == 2 and all(r["run"] == "c2-20261129-231626-schedule" for r in usable)
    failed = [r for r in validation if r["run"] == "c2-20261129-230801-schedule"]
    assert len(failed) == 2 and all(r["usable"] == "False" and r["formal_sample_rows"] == "0" for r in failed)
    checks["schedule_groups_recomputed"] = len(summary)
    checks["failed_schedule_attempt_excluded"] = True


def gap_statistics():
    expected = read_csv(A / "gpu_gap_summary.csv")
    assert len(expected) == 6
    for row in expected:
        gaps = []
        for worker in (0, 1):
            path = D / row["run"] / row["job"] / f"fine_schedule_timeline_w{worker}.csv"
            by_submission = defaultdict(list)
            for r in read_csv(path):
                if int(r["round"]) >= 0 and int(r["mode"]) == int(row["mode"]):
                    by_submission[(r["round"], r["repeat"], r["worker"], r["submission"])].append(r)
            for rr in by_submission.values():
                rr.sort(key=lambda r: int(r["dispatch"]))
                for prev, cur in zip(rr, rr[1:]):
                    gaps.append((int(cur["begin_tick"]) - int(prev["end_tick"])) * 156.25 / 1e6)
        assert len(gaps) == int(row["gap_n"])
        close(row["gap_p50"], p50(gaps), "gap P50")
        close(row["gap_p90"], p90(gaps), "gap P90")
    checks["gap_groups_recomputed"] = len(expected)


def slm_statistics():
    rr = read_csv(A / "slm_comparison.csv")
    assert len(rr) == 4
    for r in rr:
        close(r["speedup_slm1_over_slm0"], float(r["slm0_p50_ms"]) / float(r["slm1_p50_ms"]), "SLM speedup")
        close(r["change_percent"], (float(r["slm1_p50_ms"]) / float(r["slm0_p50_ms"]) - 1) * 100, "SLM change")
    checks["slm_pairs_recomputed"] = len(rr)


def derived_tables():
    shapes = read_csv(A / "equal_flops_shape_scan.csv")
    assert len(shapes) == 24
    assert len({r["FLOPs"] for r in shapes}) == 1
    for r in shapes:
        if r["implementation"] == "ncnn GEMM":
            assert r["workgroups"] == "N/A" and r["thread_output_tile"] == "N/A" and r["B_neighbor_stride_bytes"] == "N/A"
    dynamic = read_csv(A / "dynamic_qkpv_attribution.csv")
    assert len(dynamic) == 2
    for r in dynamic:
        close(r["QK_over_PV_latency"], float(r["QK_SLM0_p50_ms"]) / float(r["PV_SLM0_p50_ms"]), "QK/PV ratio")
    matrix = read_csv(A / "bottleneck_evidence_matrix.csv")
    assert [r["factor"] for r in matrix] == ["计算量", "计算单元利用率", "内存带宽", "Cache与数据复用", "算子调度", "GPU线程调度", "同步等待"]
    counters = read_csv(A / "hardware_counter_status.csv")
    assert len(counters) == 9 and all(r["status"] == "N/A" and r["dispatch_aligned"] == "no" for r in counters)
    checks["derived_tables"] = "PASS"


def source_integrity():
    manifest = json.loads((H / "source_manifest.json").read_text(encoding="utf-8"))
    root = H.parents[2]
    for rel, item in manifest.items():
        path = root / rel
        assert path.stat().st_size == item["bytes"]
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"], rel
    assert (H / "source_changes.patch").stat().st_size > 0
    checks["source_files_hashed"] = len(manifest)


def deliverables():
    docs = [
        "P4_CHECKPOINT2_DEEP_PROFILING_REPORT.md", "P4_OPERATOR_SCHEDULING_REPORT.md",
        "P4_QK_PV_BOTTLENECK_ANALYSIS.md", "P4_HARDWARE_COUNTER_AUDIT.md",
        "P4_REFERENCE_ROOFLINE.md", "REPRODUCTION.md",
    ]
    for name in docs:
        assert (H / name).stat().st_size > 1000, name
    figures = sorted((H / "figures").glob("*.png"))
    assert len(figures) == 8
    assert sorted(p.name[:2] for p in figures) == [f"{i:02d}" for i in range(1, 9)]
    assert all(p.stat().st_size > 10000 for p in figures)
    checks["required_reports"] = len(docs)
    checks["figures"] = len(figures)


record("csv_structure", csv_structure)
record("matrix_statistics", matrix_statistics)
record("schedule_statistics", schedule_statistics)
record("gap_statistics", gap_statistics)
record("slm_statistics", slm_statistics)
record("derived_tables", derived_tables)
record("source_integrity", source_integrity)
record("deliverables", deliverables)

summary = {
    "status": "PASS",
    "scope": "P4 checkpoint2 saved-evidence audit; no device execution in this validator",
    "definitions": {
        "p50": "sample median", "p90": "nearest rank ceil(0.9*n)",
        "schedule_formal_rows": "round>=0; excludes two warmup rows per mode",
        "host_gpu_accounting": "separate scopes; never added",
        "mode2": "two independent batched workers; not a same-graph async speedup",
        "roofline": "measured-reference map, not hardware peak or DRAM roof",
    },
    "checks": checks,
    "hardware_counter_values_obtained": 0,
    "hardware_counter_fields": "N/A; absence of data is not a hardware-support claim",
    "historical_k07_steady": "strict FAIL unchanged; diagnostic only; not rerun here",
    "failed_schedule_run_preserved_and_excluded": "c2-20261129-230801-schedule",
    "valid_schedule_run": "c2-20261129-231626-schedule",
}
(H / "validation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

# Hash every preserved artifact in this independent directory, including large
# inputs and raw outputs. The self-referential hash list is the sole exclusion.
evidence_path = H / "evidence_hashes.csv"
files = sorted(p for p in H.rglob("*") if p.is_file() and p != evidence_path)
with evidence_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["path", "bytes", "sha256"])
    w.writeheader()
    for path in files:
        with path.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        w.writerow({"path": path.relative_to(H).as_posix(), "bytes": path.stat().st_size, "sha256": digest})
with evidence_path.open(newline="", encoding="utf-8") as f:
    rr = list(csv.reader(f))
assert len(rr) == len(files) + 1 and all(len(r) == 3 for r in rr)
print(json.dumps({"status": "PASS", "checks": checks, "evidence_files_hashed": len(files)}, indent=2, ensure_ascii=False))
