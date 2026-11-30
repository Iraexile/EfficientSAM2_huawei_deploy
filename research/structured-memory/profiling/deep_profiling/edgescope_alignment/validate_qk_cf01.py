from pathlib import Path
import csv
import hashlib
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
checks = []


def check(name, condition, detail):
    if not condition:
        raise AssertionError(f"{name}: {detail}")
    checks.append({"check": name, "status": "PASS", "detail": detail})


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

files = ["EXPERIMENT_PROTOCOL_V2.md","KIMI_TESTER_HANDOFF.md","DATA_GAP_MATRIX.csv",
         "QK_CF01_SAMPLE_MATRIX.csv","QK_CF01_EXECUTION_ORDER.csv"]
for name in files:
    path = HERE / name
    check("exists:" + name, path.is_file() and path.stat().st_size > 100, f"{path.stat().st_size} bytes")

# Parse every changed CSV with the standard parser and verify rectangular rows.
for name in ["DATA_GAP_MATRIX.csv","QK_CF01_SAMPLE_MATRIX.csv","QK_CF01_EXECUTION_ORDER.csv"]:
    raw = (HERE / name).read_bytes()
    check("encoding:" + name, not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in raw, "UTF-8 no BOM, LF")
    with (HERE / name).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    check("csv_rectangular:" + name, len({len(r) for r in rows}) == 1, f"{len(rows)-1} rows, {len(rows[0])} columns")

matrix = pd.read_csv(HERE / "QK_CF01_SAMPLE_MATRIX.csv")
order = pd.read_csv(HERE / "QK_CF01_EXECUTION_ORDER.csv")
expected = {
    "dynamic_topk_f007_l0_qk": (1,4096,9240,256,1,"real_dynamic"),
    "dynamic_mtp_f007_l1_qk": (1,4096,14767,256,1,"real_dynamic"),
    "shape_m4096_n256_k8192_t0": (2,4096,256,8192,0,"equal_flops_shape"),
    "shape_m4096_n8192_k256_t1": (2,4096,8192,256,1,"equal_flops_shape"),
}
check("matrix:four_cases", len(matrix) == 4 and set(matrix.case_id) == set(expected), "exactly four approved cases")
check("matrix:one_experiment", set(matrix.experiment_id) == {"QK-CF-01"}, "QK-CF-01 only")
check("matrix:one_implementation", set(matrix.implementation_id) == {"QK_CURRENT"}, "current QK implementation only")
for _, row in matrix.iterrows():
    case = row.case_id
    exp = expected[case]
    actual = (int(row.execution_wave),int(row.M),int(row.N),int(row.K),int(row.transB),row.workload_class)
    check("matrix:shape:" + case, actual == exp, str(actual))
    check("matrix:counts:" + case, int(row.batches) == 3 and int(row.warmup_per_batch) == 3 and
          int(row.measured_per_batch) == 20 and int(row.total_warmup) == 9 and
          int(row.total_measured) == 60 and int(row.total_timed_runs) == 69,
          "3 batches; 9 warmup; 60 measured; 69 timed runs")
    check("matrix:pool:" + case, row.statistics_pool == case + "_only", "independent case pool")
    for field in ["input_hash_requirement","shader_hash_requirement","build_hash_requirement"]:
        check("matrix:hash:" + case + ":" + field, "required" in row[field] and "same_for_69_runs" in row[field], row[field])

check("matrix:totals", int(matrix.total_warmup.sum()) == 36 and int(matrix.total_measured.sum()) == 240 and
      int(matrix.total_timed_runs.sum()) == 276, "36 warmup + 240 measured = 276 timed runs")
check("matrix:no_deferred_impl", not matrix.astype(str).apply(lambda s: s.str.contains("SLM1|GEMM", regex=True)).any().any(),
      "SLM1/GEMM absent from sample matrix")

check("order:row_count", len(order) == 276, "276 explicit timed runs")
check("order:identity", set(order.experiment_id) == {"QK-CF-01"} and set(order.implementation_id) == {"QK_CURRENT"},
      "single experiment and implementation")
check("order:kind_span", set(order.run_kind) == {"micro.kernel"} and set(order.span_name) == {"qk.current"},
      "micro.kernel/qk.current only")
for case in expected:
    part = order[order.case_id == case]
    check("order:case_count:" + case, len(part) == 69 and list(part.case_run_index) == list(range(1,70)), "run indices 1..69")
    check("order:case_phases:" + case, int((part.phase == "warmup").sum()) == 9 and
          int((part.phase == "measured").sum()) == 60 and int(part.counts_toward_measured.sum()) == 60,
          "9 warmup and 60 measured")
    for batch in range(1,4):
        b = part[part.batch_index == batch]
        check("order:batch_count:" + case + ":B" + str(batch), len(b) == 23 and list(b.sequence_index) == list(range(1,24)),
              "exact sequence 1..23")
        check("order:warmup:" + case + ":B" + str(batch), list(b[b.phase == "warmup"].phase_iteration) == [0,1,2] and
              list(b[b.phase == "warmup"].sequence_index) == [1,2,3], "three leading warmup runs")
        m = b[b.phase == "measured"]
        check("order:measured:" + case + ":B" + str(batch), list(m.phase_iteration) == list(range(20)) and
              list(m.sequence_index) == list(range(4,24)) and set(m.counts_toward_measured) == {1},
              "twenty measured runs at positions 4..23")
        check("order:warmup_excluded:" + case + ":B" + str(batch), set(b[b.phase == "warmup"].counts_toward_measured) == {0},
              "warmup excluded from measured statistics")
for case, exp in expected.items():
    check("order:wave:" + case, set(order[order.case_id == case].execution_wave) == {exp[0]},
          f"execution wave {exp[0]} only")
check("order:wave_separation", set(order[order.execution_wave == 1].case_id) ==
      {case for case, exp in expected.items() if exp[5] == "real_dynamic"} and
      set(order[order.execution_wave == 2].case_id) ==
      {case for case, exp in expected.items() if exp[5] == "equal_flops_shape"},
      "real workloads in wave 1; equal-FLOPs shapes in wave 2")

protocol = (HERE / "EXPERIMENT_PROTOCOL_V2.md").read_text(encoding="utf-8")
handoff = (HERE / "KIMI_TESTER_HANDOFF.md").read_text(encoding="utf-8")
for token in ["QK-CF-01", "(A B B A) × 10", "ABBA × 5", "shader_sha256", "build_sha256", "input_sha256",
              "GPU Timestamp", "CPU Encode", "Submit/Wait", "Pair Wall", "禁止相加", "timestampValidBits > 0",
              "severe/critical/emergency/shutdown", "abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref)",
              "perf_manifest.json", "ops_summary.csv", "尚未执行"]:
    check("protocol:required_text:" + token, token in protocol, token)
for token in ["QK-CF-01", "(A B B A) × 10", "shader_sha256", "build_sha256", "input_sha256",
              "当前禁止启动手机实验", "禁止相加", "SUITE_COMPLETE.txt"]:
    check("handoff:required_text:" + token, token in handoff, token)

# Scope flags in the gap matrix must not leave SM4/video/GPU-counter batches active.
gap = pd.read_csv(HERE / "DATA_GAP_MATRIX.csv", dtype=str, keep_default_na=False)
for experiment in ["SM4-B","video"]:
    subset = gap[gap.experiment == experiment]
    check("gap:deferred:" + experiment, len(subset) > 0 and set(subset.status) == {"deferred_out_of_scope"} and
          set(subset.must_recapture) == {"not_in_QK_CF01"}, "all deferred outside QK-CF-01")
slm = gap[gap.metric == "SLM0/SLM1/GEMM"]
check("gap:slm_gemm_deferred", len(slm) == 1 and slm.iloc[0].status == "deferred_out_of_scope", "future independent comparison only")
for metric in ["input/shader/build hashes","per-case order","GPU/Encode/SubmitWait/PairWall","per-run/per-batch thermal",
               "atol=rtol=1e-4 and timestamp"]:
    check("gap:qk_cf01:" + metric, ((gap.experiment == "QK-CF-01") & (gap.metric == metric)).any(), metric)

# Confirm all previously inventoried historical inputs remain byte-identical.
source_rows = list(csv.DictReader((HERE / "SOURCE_HASHES.csv").open("r", encoding="utf-8", newline="")))
for row in source_rows:
    path = ROOT / row["path"]
    if not path.is_file() or path.stat().st_size != int(row["bytes"]) or sha256(path) != row["sha256"]:
        raise AssertionError("Historical input changed: " + row["path"])
check("history:immutable", len(source_rows) == 119, "119/119 historical source hashes and sizes match")

summary = {
    "status": "PASS",
    "experiment_id": "QK-CF-01",
    "checks_passed": len(checks),
    "cases": len(matrix),
    "batches": int(matrix.batches.sum()),
    "warmup_runs_planned": int(matrix.total_warmup.sum()),
    "measured_runs_planned": int(matrix.total_measured.sum()),
    "timed_runs_planned": len(order),
    "execution_order_rows": len(order),
    "implementation_ids": sorted(set(matrix.implementation_id)),
    "slm1_gemm_in_scope": False,
    "device_experiments_run": 0,
    "historical_sources_verified_unchanged": len(source_rows),
    "checks": checks,
}
summary_path = HERE / "QK_CF01_VALIDATION.json"
summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

# Refresh the complete output inventory after all revised/new deliverables are final.
hash_files = sorted(p for p in HERE.rglob("*") if p.is_file() and p.name != "OUTPUT_HASHES.csv" and "__pycache__" not in p.parts)
with (HERE / "OUTPUT_HASHES.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["path","sha256","bytes"])
    for path in hash_files:
        writer.writerow([str(path.relative_to(HERE)), sha256(path), path.stat().st_size])
print(json.dumps({k:v for k,v in summary.items() if k != "checks"}, ensure_ascii=False, indent=2))
print("output_files_hashed:", len(hash_files))
