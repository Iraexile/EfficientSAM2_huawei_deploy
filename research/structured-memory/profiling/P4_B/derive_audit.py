"""Derive audit tables from preserved checkpoint-2 measurements; no device execution."""
from pathlib import Path
from collections import defaultdict
import csv
import difflib
import hashlib
import json
import math

H = Path(__file__).resolve().parent
R = H.parents[2]
A = H / "analysis"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"refusing empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


matrix = read_csv(A / "matrix_summary.csv")
schedule = read_csv(A / "schedule_summary.csv")
slm = read_csv(A / "slm_comparison.csv")
gaps = read_csv(A / "gpu_gap_summary.csv")
micro = read_csv(A / "microbenchmark_summary.csv")

# Controlled equal-FLOP shape scan. Only formal all/fill runs are used here;
# smoke and SLM runs remain separate to avoid mixing experiment populations.
shape_rows = []
for r in matrix:
    if r["run"] not in ("c2-20261129-224319-all", "c2-20261129-230224-fill"):
        continue
    if not r["case"].startswith("shape_"):
        continue
    M, N, K = (int(r[k]) for k in ("M", "N", "K"))
    tx, ty = math.ceil(N / 4), math.ceil(M / 4)
    gx, gy = math.ceil(tx / 8), math.ceil(ty / 8)
    is_sdpa = r["implementation"] == "SDPA SLM0"
    shape_rows.append({
        "case": r["case"], "implementation": r["implementation"], "M": M, "N": N, "K": K,
        "transB": r["transB"], "FLOPs": r["FLOPs"],
        "workgroups": gx * gy if is_sdpa else "N/A",
        "groups": f"{gx}x{gy}x1" if is_sdpa else "N/A",
        "threads_launched": gx * gy * 64 if is_sdpa else "N/A",
        "active_threads": tx * ty if is_sdpa else "N/A",
        "thread_output_tile": "4x4" if is_sdpa else "N/A", "reduction_length": K,
        "output_bytes": 4 * M * N, "A_bytes": 4 * M * K, "B_bytes": 4 * N * K,
        "B_neighbor_stride_bytes": (K * 4 if int(r["transB"]) else 16) if is_sdpa else "N/A",
        "gpu_p50_ms": r["gpu_p50"], "gpu_p90_ms": r["gpu_p90"],
        "effective_GFLOPs": r["effective_GFLOPs"],
        "scope": "same M=4096 and 17179869184 FLOPs; WG/thread/B mapping is SDPA source-only, not GEMM mapping or an occupancy counter",
    })
shape_rows.sort(key=lambda r: (r["transB"], int(r["N"]), r["implementation"]))
write_csv(A / "equal_flops_shape_scan.csv", shape_rows)

# Real dynamic QK/PV comparison with all measured implementations.
real = [r for r in matrix if r["case"].startswith("dynamic_") and r["run"] in ("c2-20261129-224319-all", "c2-20261129-225817-slm")]
by_case_impl = {(r["case"], r["implementation"]): r for r in real}
dynamic_rows = []
for stem in ("dynamic_topk_f007_l0", "dynamic_mtp_f007_l1"):
    q = by_case_impl[(stem + "_qk", "SDPA SLM0")]
    p = by_case_impl[(stem + "_pv", "SDPA SLM0")]
    row = {
        "case": stem, "FLOPs_each": q["FLOPs"],
        "QK_shape": f'M{q["M"]},N{q["N"]},K{q["K"]},transB=1',
        "PV_shape": f'M{p["M"]},N{p["N"]},K{p["K"]},transB=0',
        "QK_SLM0_p50_ms": q["gpu_p50"], "PV_SLM0_p50_ms": p["gpu_p50"],
        "QK_over_PV_latency": float(q["gpu_p50"]) / float(p["gpu_p50"]),
        "QK_SLM0_GFLOPs": q["effective_GFLOPs"], "PV_SLM0_GFLOPs": p["effective_GFLOPs"],
        "QK_GEMM_p50_ms": by_case_impl[(stem + "_qk", "ncnn GEMM")]["gpu_p50"],
        "PV_GEMM_p50_ms": by_case_impl[(stem + "_pv", "ncnn GEMM")]["gpu_p50"],
        "QK_SLM1_p50_ms": by_case_impl.get((stem + "_qk", "SDPA SLM1"), {}).get("gpu_p50", "N/A"),
        "PV_SLM1_p50_ms": by_case_impl.get((stem + "_pv", "SDPA SLM1"), {}).get("gpu_p50", "N/A"),
        "scope": "single dispatch GPU timestamps; identical theoretical FLOPs does not imply identical memory access or kernel mapping",
    }
    dynamic_rows.append(row)
write_csv(A / "dynamic_qkpv_attribution.csv", dynamic_rows)

# Explicit hardware-counter status. Extension enumeration is not counter data.
counter_rows = []
for metric in ("GPU Busy/Idle", "GPU Frequency", "ALU Utilization", "Memory Bandwidth", "Cache Hit/Miss", "DRAM Read/Write", "Memory/Execution Stall", "Occupancy", "Register Spill"):
    counter_rows.append({
        "metric": metric, "status": "N/A", "dispatch_aligned": "no",
        "available_evidence": "No GPU hardware-counter value obtained; controlled kernel timestamps/microbenchmarks only",
        "must_not_claim": "Do not infer hardware support or a hardware limit from absence of data",
    })
write_csv(A / "hardware_counter_status.csv", counter_rows)

seq256 = next(float(r["logical_GBs"]) for r in micro if r["kind"] == "memory" and int(r["words"]) == 67108864 and int(r["stride"]) == 1 and int(r["variant"]) == 0)
s17 = next(float(r["logical_GBs"]) for r in micro if r["kind"] == "memory" and int(r["words"]) == 67108864 and int(r["stride"]) == 17)
s257 = next(float(r["logical_GBs"]) for r in micro if r["kind"] == "memory" and int(r["words"]) == 67108864 and int(r["stride"]) == 257)
slm_max = max(slm, key=lambda r: float(r["speedup_slm1_over_slm0"]))
qk_top = dynamic_rows[0]
qk_mtp = dynamic_rows[1]
sched = {(r["job"], int(r["mode"])): r for r in schedule}
mtp0 = sched[("schedule_dynamic_mtp_f007_l1", 0)]
mtp1 = sched[("schedule_dynamic_mtp_f007_l1", 1)]
top0 = sched[("schedule_dynamic_topk_f007_l0", 0)]
top1 = sched[("schedule_dynamic_topk_f007_l0", 1)]
mtp_batch = (1 - float(mtp1["pair_wall_p50"]) / float(mtp0["pair_wall_p50"])) * 100
top_batch = (1 - float(top1["pair_wall_p50"]) / float(top0["pair_wall_p50"])) * 100
max_gap = max(float(r["gap_p90"]) for r in gaps)

evidence = [
    {
        "factor": "计算量", "status": "已证实（工作量集中），但不是充分根因",
        "supporting_evidence": "历史动态SDPA外层GPU区间中QK占73.92%–76.48%；Top-K与MTP的QK、PV各为19.3777/30.9686 GFLOP。",
        "counter_evidence": "相同理论FLOPs下PV远快于QK；同Shape GEMM和SLM1也改变耗时，说明FLOPs数量本身不能解释实现差距。",
        "quantified_impact": f'Top-K QK/PV={qk_top["QK_over_PV_latency"]:.4f}x；MTP={qk_mtp["QK_over_PV_latency"]:.4f}x，均为等FLOPs对照。',
        "confidence": "高（时间占比与算量）；低（以算量推断硬件瓶颈）",
        "optimization_potential": "算法减算有理论空间，但本轮不实施；不能由占比换算可恢复收益。",
    },
    {
        "factor": "计算单元利用率", "status": "间接支持（Kernel实现效率不足）",
        "supporting_evidence": "Top-K QK SLM0仅13.2170 GFLOP/s，SLM1为64.6403，GEMM为43.5966；等FLOPs扫描中transB=1的SLM0约12–13 GFLOP/s。",
        "counter_evidence": "FMA微基准最高12.9696 GFLOP/s反而更低，不能当设备峰值；无ALU利用率、发射率或寄存器计数器。",
        "quantified_impact": f'Top-K QK从SLM0到GEMM的P50差距为{(1-float(qk_top["QK_GEMM_p50_ms"])/float(qk_top["QK_SLM0_p50_ms"]))*100:.4f}%；到SLM1为{(1-float(qk_top["QK_SLM1_p50_ms"])/float(qk_top["QK_SLM0_p50_ms"]))*100:.4f}%。这些是诊断差距，不是保证收益。',
        "confidence": "高（当前实现低于其他实现）；实际ALU利用率未知",
        "optimization_potential": "高优先级：先审Kernel映射/循环/复用；不是直接增加硬件算力。",
    },
    {
        "factor": "内存带宽", "status": "间接支持（访问敏感），DRAM饱和尚未确定",
        "supporting_evidence": f'256 MiB工作集顺序/stride17/stride257逻辑读取带宽为{seq256:.4f}/{s17:.4f}/{s257:.4f} GB/s；QK的B访问跨行，PV相邻lane连续。',
        "counter_evidence": "QK/PV数学最小总字节相同；无实际DRAM读写、Cache或Memory Stall计数；微基准stride不等同QK地址流。",
        "quantified_impact": f'大工作集stride17与stride257相对顺序逻辑带宽分别为1/{seq256/s17:.3f}和1/{seq256/s257:.3f}；不可直接换算QK收益。',
        "confidence": "中（局部性敏感）；低（DRAM带宽是主瓶颈）",
        "optimization_potential": "中到高，但应先结合数据复用与Kernel映射；不能宣称带宽已达上限。",
    },
    {
        "factor": "Cache与数据复用", "status": "间接支持（整分支消融强证据）",
        "supporting_evidence": "SLM1引入显式共享复用、K展开和组内barrier后四案例全部正确且显著加速；原SLM0重复读取依赖寄存器/编译器/Cache。",
        "counter_evidence": "SLM分支同时改变多个变量；无Cache命中率、DRAM流量或编译后ISA，不能把效果单独归给Shared Memory或Cache。",
        "quantified_impact": f'最大整分支加速{float(slm_max["speedup_slm1_over_slm0"]):.4f}x（{slm_max["case"]}，P50 {slm_max["slm0_p50_ms"]}→{slm_max["slm1_p50_ms"]} ms）；Top-K QK为4.8907x，PV为1.8138x。',
        "confidence": "高（整分支效果）；中低（单独的Cache/Shared归因）",
        "optimization_potential": "高优先级诊断方向；需进一步单变量拆分才可形成生产优化结论。",
    },
    {
        "factor": "算子调度", "status": "已证实（本轮两重图不是主瓶颈）",
        "supporting_evidence": "相同图、输入、FP32 Shader下，逐层与整图批量均完成12个正式pair样本且严格输出通过；每图3次提交降为1次。",
        "counter_evidence": "仅覆盖两个动态Replay重图；小Kernel或正式整模型可能更敏感。mode2是两个独立Worker并发，不是同图异步收益。",
        "quantified_impact": f'批量相对逐层pair-wall P50：Top-K {top_batch:.4f}%（负值表示略慢），MTP {mtp_batch:.4f}%；每对提交6→2。',
        "confidence": "高（本轮范围）；不可外推为所有图的上限",
        "optimization_potential": "当前重图低；不应优先于QK Kernel内部优化。",
    },
    {
        "factor": "GPU线程调度", "status": "间接支持（映射与依赖可疑），Occupancy尚未确定",
        "supporting_evidence": "SLM0为8x8 local、每线程4x4输出；Top-K QK/PV分别36992/1024 WG，归约256/9240，等FLOPs但映射、地址和读写比例不同。",
        "counter_evidence": "更多WG并未使QK更快，但无Occupancy、寄存器、Spill、Stall或实际Subgroup发射计数，不能断言占用率低或Subgroup效率差。",
        "quantified_impact": f'等FLOPs实际QK/PV延迟比Top-K {qk_top["QK_over_PV_latency"]:.4f}x、MTP {qk_mtp["QK_over_PV_latency"]:.4f}x；该差距由多因素共同形成。',
        "confidence": "中（源码映射影响）；低（具体硬件线程瓶颈）",
        "optimization_potential": "中到高；优先做映射/数据复用单变量审计，Occupancy需专用工具才能确认。",
    },
    {
        "factor": "同步等待", "status": "已证实（本轮提交同步不是主成本）；Shader内SLM1同步未隔离",
        "supporting_evidence": "逐层submit-and-wait与批量提交的墙钟/GPU区间几乎相同；CPU Encode P50每对约2.84–3.59 ms，远小于秒级GPU区间。",
        "counter_evidence": "Submit/Wait包含GPU执行，不能与GPU Kernel相加；mode2等待区间重叠。SLM1 barrier与展开/复用耦合，不能独立计价。",
        "quantified_impact": f'同一Command Buffer内Dispatch间隙P50约0.0075–0.0081 ms，所有组P90最大{max_gap:.6f} ms；批量化收益仅{top_batch:.4f}%/{mtp_batch:.4f}%。',
        "confidence": "高（本轮同步路径）；Shader内部和驱动等待细项未知",
        "optimization_potential": "当前重图低；减少Fence不会消除QK计算/访存成本。",
    },
]
write_csv(A / "bottleneck_evidence_matrix.csv", evidence)

# Preserve exact diagnostic integration differences without touching the source.
snapshot_map = {
    "entry/src/main/cpp/CMakeLists.txt": "entry_src_main_cpp_CMakeLists.txt",
    "entry/src/main/module.json5": "entry_src_main_module.json5",
    "entry/src/main/resources/base/profile/main_pages.json": "entry_src_main_resources_base_profile_main_pages.json",
}
patch = []
for rel, snap in snapshot_map.items():
    before = (H / "snapshots" / snap).read_text(encoding="utf-8").splitlines(True)
    after = (R / rel).read_text(encoding="utf-8").splitlines(True)
    patch.extend(difflib.unified_diff(before, after, fromfile="a/" + rel, tofile="b/" + rel))
(H / "source_changes.patch").write_text("".join(patch), encoding="utf-8")
source_files = [
    H / "native/c2_bridge.cpp", H / "native/calibration.cpp", H / "native/raw_micro.cpp", H / "native/scheduling.cpp",
    H / "build_analysis.py", H / "derive_audit.py", H / "validate_delivery.py",
    H / "set_raw_jobs.py", H / "set_slm_jobs.py", H / "set_missing_jobs.py", H / "set_schedule_jobs.py",
    R / "pc/p4/native/p4_hook.h", R / "pc/p4/native/command_p4.cpp",
]
source_manifest = {}
for p in source_files:
    source_manifest[str(p.relative_to(R)).replace("\\", "/")] = {"bytes": p.stat().st_size, "sha256": hashlib.file_digest(p.open("rb"), "sha256").hexdigest()}
(H / "source_manifest.json").write_text(json.dumps(source_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

summary = {
    "equal_flops_rows": len(shape_rows), "dynamic_cases": len(dynamic_rows),
    "hardware_metrics_with_values": 0, "bottleneck_rows": len(evidence),
    "schedule_batch_change_percent": {"topk": top_batch, "mtp": mtp_batch},
    "max_intra_command_gap_p90_ms": max_gap,
}
print(json.dumps(summary, indent=2, ensure_ascii=False))
