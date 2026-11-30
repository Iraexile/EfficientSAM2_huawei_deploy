from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
import pandas as pd

# Independent delivery checks: do not import recompute_historical.py or build_reports.py.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A = HERE / "analysis"
checks = []


def record(name, condition, detail):
    if not condition:
        raise AssertionError(f"{name}: {detail}")
    checks.append({"check": name, "status": "PASS", "detail": detail})


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def close(actual, expected, label, tol=1e-9):
    if not math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol):
        raise AssertionError(f"{label}: {actual} != {expected}")


def independent_desc(values):
    x = np.asarray(values, dtype=np.float64)
    return {
        "n": len(x), "mean": np.mean(x), "std_pop": np.std(x, ddof=0),
        "min": np.min(x), "p50": np.quantile(x, 0.5, method="linear"),
        "p90": np.quantile(x, 0.9, method="linear"),
        "p99": np.quantile(x, 0.99, method="linear"), "max": np.max(x),
    }


def compare_stats(raw_values, stored, label):
    expected = independent_desc(raw_values)
    for key, value in expected.items():
        close(stored[key], value, f"{label}.{key}")
    return expected


required = ["EDGESCOPE_METHOD_MAPPING.md", "HISTORICAL_PROFILING_AUDIT.md",
            "EXPERIMENT_PROTOCOL_V2.md", "KIMI_TESTER_HANDOFF.md", "DATA_GAP_MATRIX.csv"]
for name in required:
    path = HERE / name
    record("deliverable:" + name, path.is_file() and path.stat().st_size > 500,
           f"exists, {path.stat().st_size} bytes")

# Standard CSV parser and consistent row widths for every tabular delivery/analysis file.
csv_files = sorted(A.glob("*.csv")) + [HERE / "DATA_GAP_MATRIX.csv", HERE / "SOURCE_HASHES.csv"]
for path in csv_files:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    widths = {len(r) for r in rows}
    record("csv:" + path.name, len(rows) >= 2 and len(widths) == 1,
           f"{len(rows)-1} data rows, {len(rows[0])} columns")
record("gap:columns", list(pd.read_csv(HERE / "DATA_GAP_MATRIX.csv").columns) ==
       ["area","experiment","metric","existing_evidence","sample_count","status","can_recompute",
        "recomputed_asset","must_recapture","priority","reason"], "11 required columns")
record("gap:utf8_lf", not (HERE / "DATA_GAP_MATRIX.csv").read_bytes().startswith(b"\xef\xbb\xbf") and
       b"\r\n" not in (HERE / "DATA_GAP_MATRIX.csv").read_bytes(), "UTF-8 no BOM, LF")

stats = pd.read_csv(A / "UNIFIED_STATS.csv")
pairs = pd.read_csv(A / "PAIRED_COMPARISONS.csv")

# P3.1: independent raw sample stats for every case/variant and all three metrics.
p31 = pd.read_csv(ROOT / "pc/structured_memory/flash_attention/phase3_1/all_raw_samples.csv")
p31 = p31[(p31.layer_type == "SDPA") & (p31.phase == "measured")].copy()
p31["variant"] = p31.variant.replace({"flash": "C0_flash"})
metric_map = {"gpu_ms":"gpu_ms", "host_encode_ms":"encode_ms", "host_submit_wait_ms":"submit_wait_ms"}
p31_checks = 0
for (case, variant), group in p31.groupby(["case", "variant"]):
    record("p31:n:" + case + ":" + variant, len(group) == 60, f"N={len(group)}")
    for raw_metric, out_metric in metric_map.items():
        stored = stats[(stats.dataset == "P3.1") & (stats.case == case) &
                       (stats.variant == variant) & (stats.metric == out_metric)]
        record("p31:row:" + case + ":" + variant + ":" + out_metric, len(stored) == 1, "one unified row")
        compare_stats(group[raw_metric], stored.iloc[0], f"P31 {case}/{variant}/{out_metric}")
        p31_checks += 1
record("p31:independent_statistics", p31_checks == 12, "12 metric groups independently recomputed with NumPy linear/ddof=0")

# P3.1 pairing: independently recover ABBA and compare mean delta.
for case in sorted(p31.case.unique()):
    deltas = []
    for round_id, part in p31[p31.case == case].groupby("round"):
        for ap, bp in [(1, 2), (4, 3)]:
            a = part[(part.variant == "baseline") & (part.abba_position == ap)].sort_values("iteration")
            b = part[(part.variant == "C0_flash") & (part.abba_position == bp)].sort_values("iteration")
            record("p31:abba_block", len(a) == len(b) == 10 and list(a.iteration) == list(b.iteration),
                   f"{case} round={round_id} {ap}->{bp}")
            deltas.extend((b.gpu_ms.to_numpy() - a.gpu_ms.to_numpy()).tolist())
    stored = pairs[(pairs.dataset == "P3.1") & (pairs.case == case) & (pairs.metric == "gpu_ms")].iloc[0]
    record("p31:pairs:n:" + case, len(deltas) == int(stored.n_pairs) == 60, "60 ABBA pairs")
    close(np.mean(deltas), stored.paired_delta_mean, "P31 paired mean " + case)

# P4-A/B: every measured dynamic dispatch has N=10; independently check all QK stats and one Softmax sum case.
dispatch = pd.read_csv(ROOT / "pc/p4/results/dispatch_samples.csv")
dyn = dispatch[(dispatch.phase == "measured") & dispatch.graph.str.contains("dynamic")].copy()
qk_checks = 0
for (case, name), group in dyn.groupby(["case", "name"]):
    record("p4:n:" + case + ":" + name, len(group) == 10, f"N={len(group)}")
    if name == "sdpa_cross_QK":
        stored = stats[(stats.dataset == "P4-A/B") & (stats.case == case) &
                       (stats.name == name) & (stats.metric == "gpu_dispatch_ms")].iloc[0]
        compare_stats(group.gpu_dispatch_ms, stored, f"P4 {case}/{name}")
        qk_checks += 1
record("p4:independent_qk", qk_checks == 24, "24 QK groups independently recomputed")

case_name = "p4_dynamic_mtp_f007_l1"
pivot = dyn[dyn.case == case_name].pivot_table(index="iteration", columns="name", values="gpu_dispatch_ms", aggfunc="first")
softmax = pivot[["softmax_reduce_max","softmax_exp_sub_max","softmax_reduce_sum","softmax_div_sum"]].sum(axis=1)
case_stats = pd.read_csv(A / "P4_CASE_COMPONENTS_RECOMPUTED.csv").set_index("case").loc[case_name]
close(np.quantile(softmax, 0.5, method="linear"), case_stats.Softmax_four_sum_ms_p50, "P4 per-iteration Softmax P50")
close(np.quantile(pivot.sdpa_cross_QK, 0.9, method="linear"), case_stats.QK_ms_p90, "P4 QK P90")
record("p4:softmax_aggregation", True, "four components summed per iteration before quantiles")

# SM4-B: formal and BF16 sample counts, independent stats, B3 exclusion.
sm4_dir = ROOT / "pc/structured_memory_v2/vulkan/final_results"
life = pd.read_csv(sm4_dir / "lifecycle_samples.csv")
record("sm4:no_b3_formal", not life.baseline.eq(3).any(), "B3 absent from lifecycle formal samples")
for (policy, baseline), group in life.groupby(["policy", "baseline"]):
    record("sm4:n:" + policy + ":B" + str(baseline), len(group) == 60, f"N={len(group)}")
    stored = stats[(stats.dataset == "SM4-B") & (stats.policy == policy) &
                   (stats.baseline == baseline) & (stats.metric == "wall_ms")].iloc[0]
    compare_stats(group.wall_ms, stored, f"SM4 {policy}/B{baseline}/wall")

storage = pd.read_csv(sm4_dir / "storage_samples.csv")
for (policy, baseline, size), group in storage.groupby(["policy", "baseline", "storage_bytes"]):
    record("sm4:bf16:n", len(group) == 12, f"{policy}/B{baseline}/{size}B N={len(group)}")
record("sm4:bf16:configs", storage.groupby(["policy","baseline","storage_bytes"]).ngroups == 8,
       "8 supplementary configurations, each N=12")
record("sm4:no_b3_single", not pd.read_csv(sm4_dir / "single_operator_samples.csv").baseline.eq(3).any(),
       "B3 absent from single-operator performance samples")
record("sm4:no_b3_pairs", not (((pairs.dataset.astype(str).str.startswith("SM4-B")) &
       ((pairs.a.astype(str) == "B3") | (pairs.b.astype(str) == "B3"))).any()),
       "B3 absent from all performance paired comparisons")

# Independently recover one SM4 paired comparison per policy.
for policy in sorted(life.policy.unique()):
    a = life[(life.policy == policy) & (life.baseline == 0)]
    b = life[(life.policy == policy) & (life.baseline == 1)]
    merged = a.merge(b, on=["policy","round","repeat"], suffixes=("_a","_b"), validate="one_to_one")
    stored = pairs[(pairs.dataset == "SM4-B-Lifecycle") & (pairs.policy == policy) &
                   (pairs.metric == "wall_ms") & (pairs.a == "B0") & (pairs.b == "B1")].iloc[0]
    record("sm4:pairs:n:" + policy, len(merged) == int(stored.n_pairs) == 60, "60 policy/round/repeat pairs")
    close(np.mean(merged.wall_ms_b - merged.wall_ms_a), stored.paired_delta_mean, "SM4 B0->B1 " + policy)

# Correctness counts independently from raw records.
correct_raw = [
    ("P3.1", pd.read_csv(ROOT / "pc/structured_memory/flash_attention/phase3_1/all_correctness.csv"), "pass", 72),
    ("P4 saved", pd.read_csv(ROOT / "pc/p4/results/correctness.csv"), "pass", 50),
    ("P4 independent", pd.read_csv(ROOT / "pc/p4/results/independent_numerical_validation.csv"), "pass_strict", 25),
    ("SM4 numeric", pd.read_csv(sm4_dir / "numeric_validation.csv"), "bitwise_feature_ID_position", 16),
    ("SM4 faults", pd.read_csv(sm4_dir / "faults.csv"), "status", 8),
]
for name, frame, col, expected_n in correct_raw:
    values = frame[col]
    passed = values.astype(str).str.upper().eq("PASS") if values.dtype == object else values.astype(bool)
    record("correctness:" + name, len(frame) == expected_n and passed.all(), f"{expected_n}/{expected_n} PASS")

# Verify all historical input hashes again.
source_rows = list(csv.DictReader((HERE / "SOURCE_HASHES.csv").open("r", encoding="utf-8", newline="")))
record("sources:count", len(source_rows) == 119, f"{len(source_rows)} source files")
for row in source_rows:
    path = ROOT / row["path"]
    record("source:present:" + row["path"], path.is_file(), "present")
    if digest(path) != row["sha256"] or path.stat().st_size != int(row["bytes"]):
        raise AssertionError("Historical source changed: " + row["path"])
record("sources:immutable", True, "119/119 SHA-256 and byte sizes match")

# Key report claims must be reconstructible from the recomputed tables.
audit = (HERE / "HISTORICAL_PROFILING_AUDIT.md").read_text(encoding="utf-8")
for _, row in stats[(stats.dataset == "P3.1") & (stats.metric == "gpu_ms")].iterrows():
    for key in ["mean","std_pop","min","p50","p90","p99","max"]:
        token = f"{row[key]:.4f}"
        record("audit:number:" + token, token in audit, f"P3.1 {key} present")
for token in ["1544.2218", "1025.1261", "−1165.756", "2308.121", "243.393", "553.232",
              "B3 无正式性能样本", "不支持 B2 相对 B0/B1 的稳定完整生命周期净加速"]:
    record("audit:key_claim", token in audit, token)

manifest = json.loads((A / "analysis_manifest.json").read_text(encoding="utf-8"))
record("manifest:scale", manifest["unified_stat_rows"] == len(stats) == 1646 and
       manifest["paired_comparison_rows"] == len(pairs) == 176 and
       manifest["paired_sample_rows"] == len(pd.read_csv(A / "PAIRED_SAMPLES.csv")) == 18552,
       "1646 stats, 176 comparisons, 18552 paired samples")

# Validation summary first, then a complete final output hash inventory (excluding the inventory itself).
summary = {
    "status": "PASS",
    "checks_passed": len(checks),
    "five_deliverables": required,
    "independent_method": "NumPy linear quantiles and population std ddof=0 directly from raw samples; no recompute-script import",
    "csv_files_validated": len(csv_files),
    "source_files_verified": len(source_rows),
    "p31_metric_groups_recomputed": p31_checks,
    "p4_qk_groups_recomputed": qk_checks,
    "b3_performance_excluded": True,
    "device_experiments_run_in_this_task": 0,
    "checks": checks,
}
(HERE / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

hash_files = sorted(p for p in HERE.rglob("*") if p.is_file() and p.name != "OUTPUT_HASHES.csv" and "__pycache__" not in p.parts)
with (HERE / "OUTPUT_HASHES.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["path","sha256","bytes"])
    for path in hash_files:
        writer.writerow([str(path.relative_to(HERE)), digest(path), path.stat().st_size])
record("output:hash_inventory", (HERE / "OUTPUT_HASHES.csv").is_file(), f"{len(hash_files)} output files hashed")
# Update summary with final inventory count without invalidating its recorded hash: rewrite then regenerate inventory once more.
summary["checks_passed"] = len(checks)
summary["output_files_hashed"] = len(hash_files)
summary["checks"].append(checks[-1])
(HERE / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
with (HERE / "OUTPUT_HASHES.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["path","sha256","bytes"])
    for path in hash_files:
        writer.writerow([str(path.relative_to(HERE)), digest(path), path.stat().st_size])
print(json.dumps({k: v for k, v in summary.items() if k != "checks"}, ensure_ascii=False, indent=2))
