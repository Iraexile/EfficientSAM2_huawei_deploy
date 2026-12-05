"""Write the three B.1 reports from validated raw evidence; no plots or hand-entered timings."""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results/b1"
RAW = ROOT / "results/raw/b1/cpu"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
KERNEL_ORDER = [
    "query_sampling", "score_k_projection_rope", "s64_qk", "softmax",
    "block_mass_reduction", "top128", "dynamic_id_conversion", "gather_pack",
    "selector_combined", "compact_cross_attention", "self_attention", "ffn",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def f(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def samples(suite: str) -> list[dict]:
    rows = read_csv(RAW / suite / "samples.csv")
    for row in rows:
        row["ms"] = float(row["ms"])
    return rows


def formal(suite: str, model: str | None = None) -> list[float]:
    key = "component" if suite == "memory_management" else "model"
    return [r["ms"] for r in samples(suite) if r["phase"] == "formal" and (model is None or r[key] == model)]


def mean(suite: str, model: str) -> float:
    return statistics.mean(formal(suite, model))


def stats(values: list[float]) -> dict:
    return {
        "n": len(values), "mean_ms": statistics.mean(values),
        "p50_ms": float(np.percentile(values, 50)), "p90_ms": float(np.percentile(values, 90)),
        "p99_ms": float(np.percentile(values, 99)),
        "sd_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def p01_rounds() -> list[dict]:
    rows = read_csv(OUT / "p0_p1_paired_rounds.csv")
    for r in rows:
        for key in ["p0_mean_ms", "p1_mean_ms", "p0_minus_p1_ms", "p1_reduction_fraction"]:
            r[key] = float(r[key])
        r["layer"] = int(r["layer"])
        r["round"] = int(r["round"])
    return rows


def latency_summary() -> dict[tuple[str, str], dict]:
    result = {}
    for row in read_csv(OUT / "device_latency_summary.csv"):
        for key in ["n", "mean_ms", "p50_ms", "p90_ms", "p99_ms", "sd_ms"]:
            row[key] = float(row[key])
        result[(row["suite"], row["model"])] = row
    return result


def logical_bytes() -> list[dict]:
    manifest = json.loads((OUT / "export_manifest.json").read_text(encoding="utf-8"))
    records = {(r["case_id"], int(r["layer"])): r for r in manifest["records"] if r["name"] == "p0"}
    rows = []
    for case in CASES:
        for layer in range(4):
            record = records[(case, layer)]
            nfull = int(record["input_shapes"]["k_pre"][1])
            num_ptr = int(record["num_obj_ptr_tokens"])
            nc = nfull - 2048
            nrope = nc - num_ptr
            compact_pack = 2 * nc * 64 * 4
            projection = nc * (64 + 256) * 4 + 256 * 64 * 4
            rope = 2 * nrope * 256 * 4 + 2 * nrope * 128 * 4
            reuse_pack = 2 * nc * 256 * 4
            p0 = compact_pack + projection + rope
            rows.append({
                "case_id": case, "layer": layer, "n_full": nfull, "n_compact": nc,
                "n_rope": nrope, "num_obj_ptr_tokens": num_ptr,
                "p0_compact_k_pack_bytes": compact_pack, "p0_k_projection_bytes": projection,
                "p0_rope_bytes": rope, "p0_incremental_logical_bytes": p0,
                "p1_post_rope_gather_pack_bytes": reuse_pack,
                "p1_incremental_logical_bytes": reuse_pack,
                "p0_minus_p1_logical_bytes": p0 - reuse_pack,
                "logical_not_dram_traffic": True,
            })
    write_csv(OUT / "p0_p1_logical_bytes.csv", rows)
    return rows


def memory_pairs() -> list[dict]:
    probes = {}
    for case in CASES:
        for layer in range(4):
            for mode in ["p0", "p1"]:
                name = f"memory_{case}_L{layer}_{mode}"
                text = (RAW / name / "probe.txt").read_text(encoding="utf-8", errors="replace")
                hwm = [int(x) for x in re.findall(r"PROCESS stage=\S+ vmrss_kb=\d+ vmhwm_kb=(\d+)", text)]
                pids = sorted(set(re.findall(r"PID stage=\S+ pid=(\d+)", text)))
                if not hwm or len(pids) != 1:
                    raise RuntimeError(f"Fresh-process memory evidence missing: {name}")
                probes[(case, layer, mode)] = {"vmhwm_kb": max(hwm), "pid": pids[0]}
    rows = []
    for case in CASES:
        for layer in range(4):
            p0, p1 = probes[(case, layer, "p0")], probes[(case, layer, "p1")]
            if p0["pid"] == p1["pid"]:
                raise RuntimeError(f"P0/P1 were not fresh processes: {case} L{layer}")
            rows.append({
                "case_id": case, "layer": layer, "p0_pid": p0["pid"], "p1_pid": p1["pid"],
                "p0_vmhwm_kb": p0["vmhwm_kb"], "p1_vmhwm_kb": p1["vmhwm_kb"],
                "p0_minus_p1_vmhwm_kb": p0["vmhwm_kb"] - p1["vmhwm_kb"],
                "single_variant_fresh_process": True,
            })
    write_csv(OUT / "p0_p1_memory_pairs.csv", rows)
    return rows


def module_report(summary: dict) -> str:
    lines = [
        "# V3-MVP05 Phase B.1：CPU Inference Cost Breakdown", "",
        "## 1. 测量边界与验收", "",
        "基准 Commit：`0da23b3c886de4014e0b6e1ada7734b9c429d5b4`。真机为 Mate 80，MindSpore Lite CPU、FP32、4 线程；正式计时边界仅为 `OH_AI_ModelPredict`，不含 Build、输入加载、动态预检和文件传输。所有输出先通过 `atol=rtol=1e-4`；整数 IDs 精确一致。", "",
        "本报告是**分模块诊断，不是端到端测量**。Image Encoder、Mask Decoder、Memory Encoder、四层 Memory Attention 和 Memory Management 不处在一次完整在线视频闭环中，禁止将其延迟相加冒充 E2E。旧四层 A3 使用 O1 IDs；S64 分核测量是另一组真实 Trace 重放，二者也不拼接为同一 E2E。", "",
        "## 2. 可运行模块的实测延迟", "",
    ]
    rows = []
    for model, boundary in [
        ("image_encoder", "现有 image_encoder_000 单图图"),
        ("mask_decoder", "samheads_005 track 单次解码图"),
        ("memory_encoder", "memenc_006 sigmoid 单帧图"),
    ]:
        s = summary[("modules_legacy", model)]
        rows.append([model, boundary, int(s["n"]), f(s["mean_ms"]), f(s["p50_ms"]), f(s["p90_ms"]), f(s["sd_ms"])])
    lines += [table(["模块", "边界", "n", "Mean ms", "P50 ms", "P90 ms", "SD ms"], rows), "",
              "### 真实串行四层 Memory Attention（Phase A A3 资产）", "",
              "每项为同一真实 post-SMR 输入上的四层串行 O1-ID 紧凑重放；不是 S64 在线 Selector 闭环。", ""]
    rows = []
    for case in CASES:
        s = summary[("modules_legacy", "memory_attention_" + case)]
        rows.append([case, int(s["n"]), f(s["mean_ms"]), f(s["p50_ms"]), f(s["p90_ms"]), f(s["sd_ms"])])
    lines += [table(["Case", "n", "Mean ms", "P50 ms", "P90 ms", "SD ms"], rows), "",
              "## 3. Memory Attention 内部分解", "",
              "Self-Attention 使用各层真实 base；Cross-Attention 为运行时 IDs 的紧凑 K/V Gather/Pack、K/V Projection、RoPE、Attention 与 out_proj；FFN 输入由真实 Self 输出和捕获的 E0 Cross 输出构造。Data Preparation 单列 `gather_pack`，它已经包含在 Cross-Attention 内，不能再加到 Cross-Attention 上。", ""]
    rows = []
    for case in CASES:
        for layer in range(4):
            suite = f"kernels_{case}_L{layer}"
            rows.append([case, layer] + [f(summary[(suite, name)]["mean_ms"]) for name in ["self_attention", "compact_cross_attention", "ffn", "gather_pack"]])
    lines += [table(["Case", "Layer", "Self Mean ms", "Compact Cross Mean ms", "FFN Mean ms", "其中 Gather/Pack Mean ms"], rows), "",
              "## 4. Memory Management 原生真实 Bank 诊断", "",
              "覆盖 BF16 rounding、条件帧、最近 6 个 mask 帧、最近 15 个 pointer、FIFO 选择、temporal position、pointer sine PE 与 Projection。每帧 Assembly 在帧 1/4/7/17 与真实参考 Tensor 对拍。下表各项独立报告，不与网络模块相加。", ""]
    rows = []
    mm = [r for r in samples("memory_management") if r["phase"] == "formal"]
    for frame in [1, 4, 7, 17]:
        values = [r["ms"] for r in mm if r["component"] == "memory_management" and int(r["frame"]) == frame]
        s = stats(values)
        rows.append([f"assembly frame={frame}", s["n"], f(s["mean_ms"]), f(s["p50_ms"]), f(s["p90_ms"]), f(s["sd_ms"])])
    s = stats([r["ms"] for r in mm if r["component"] == "bank_append_bf16"])
    rows.append(["bank_append_bf16（独立诊断）", s["n"], f(s["mean_ms"]), f(s["p50_ms"]), f(s["p90_ms"]), f(s["sd_ms"])])
    lines += [table(["组件", "n", "Mean ms", "P50 ms", "P90 ms", "SD ms"], rows), "",
              "## 5. 解释限制", "",
              "- 当前资产支持的是上述分模块与真实四层重放诊断；没有完整在线 E2E 闭环数字。", "- `Self + Cross + FFN` 未覆盖每层所有归一化、残差与外围 glue；即使四层算术合计也只可作下界诊断，本报告不将其作为整层或 E2E 实测。", "- NDK 接口不能完整观察内部 Padding、逐内部算子精度或所有调度细节；只声明已验证的图级 FP32 配置与数值结果。", "- 原始 warmup/formal、Build、冷 Predict、进程内存与证据 SHA 均保留在 `results/raw/b1/cpu/` 和 `results/b1/`。", ""]
    return "\n".join(lines)


def kernel_report(summary: dict, pairs: list[dict], bytes_rows: list[dict], mem_rows: list[dict]) -> str:
    lines = [
        "# V3-MVP05 Phase B.1：S64 Individual Kernel Latency Breakdown", "",
        "## 1. 数值契约与组合路径", "",
        "224 个导出图的 ORT 验收全部 PASS；四个 Case × 四层 × 14 图的真机 smoke 全部 PASS。动态 IDs 在同一 Build 上完成 primary→alternate→primary 恢复。TopK 曾暴露后端排序方向差异，最终图在 TopK 后显式构造升序 IDs；失败证据保留，未通过放宽容差消除问题。", "",
        "`selector_combined` 的实测边界为：S64 Query Sampling → 完整 K Projection＋RoPE → S64 QK → Softmax → Block Mass Reduction → Top-128 → 动态 K/V Gather/Pack。紧凑 Cross-Attention 另测。独立算子之和只用于观察构成，**不等于组合路径实测**。", "",
        "## 2. 独立算子与组合路径实测", "",
        "每单元为 20 个 formal 样本的 Mean；组合路径与紧凑 Cross 同表列出，完整分布见 `device_latency_summary.csv`。", "",
    ]
    short = ["query_sampling", "score_k_projection_rope", "s64_qk", "softmax", "block_mass_reduction", "top128", "dynamic_id_conversion", "gather_pack"]
    rows = []
    for case in CASES:
        for layer in range(4):
            suite = f"kernels_{case}_L{layer}"
            rows.append([case, layer] + [f(summary[(suite, name)]["mean_ms"]) for name in short + ["selector_combined", "compact_cross_attention"]])
    lines += [table(["Case", "L", "Q Samp", "K Proj+RoPE", "QK", "Softmax", "Mass", "Top128", "ID Conv", "Gather", "Selector 组合", "Compact Cross"], rows), "",
              "## 3. P0/P1：K Projection 复用对照", "",
              "P0 在评分后对紧凑 K 再做 Projection＋RoPE；P1 直接 Gather 评分阶段 post-RoPE K。二者真实输入、S64 IDs、V 处理和输出计算一致；每个 Case／层为 3 轮 ABBA、每模式 60 个 formal。下表先合并全部正式样本描述总体延迟，逐轮配对差值见 `p0_p1_paired_rounds.csv`，不以独立算子和替代配对结果。", ""]
    rows = []
    for case in CASES:
        for layer in range(4):
            suite = f"p01_{case}_L{layer}"
            rr = [r for r in pairs if r["case_id"] == case and r["layer"] == layer]
            p0s, p1s = summary[(suite, "p0")], summary[(suite, "p1")]
            deltas = [r["p0_minus_p1_ms"] for r in rr]
            rows.append([case, layer, f(p0s["mean_ms"]), f(p1s["mean_ms"]), f(statistics.mean(deltas)), f(min(deltas)), f(max(deltas)), f(100 * statistics.mean(r["p1_reduction_fraction"] for r in rr), 2) + "%"])
    lines += [table(["Case", "L", "P0 Mean ms", "P1 Mean ms", "逐轮 P0−P1 均值 ms", "最小差 ms", "最大差 ms", "逐轮降低比例均值"], rows), "",
              "### 数值等价", "",
              "16 组 P0/P1 均在同一进程内对输出做直接对拍，输出满足 `atol=rtol=1e-4`，Block IDs 与共同参考逐位一致。P0/P1 的差异仅是 K 获取路径，不改变 S64 规则或预算。", "",
              "## 4. 增量逻辑搬运字节", "",
              "这里只按导出图的增量张量读写边界计数，不等同 DRAM 流量。`Nc=Nfull−2048`，`Nrope=Nc−num_obj_ptr_tokens`。P0 增量包括 compact K pack、K Projection（含一次权重读取）和 RoPE；P1 增量为 post-RoPE K Gather/Pack。完整评分阶段产生的 full post-RoPE K 是共同上游结果；P1 的保留代价由下方独立进程 VmHWM 观察，不能用字节公式代替。", ""]
    rows = []
    for r in bytes_rows:
        rows.append([r["case_id"], r["layer"], r["n_full"], r["n_compact"], r["p0_compact_k_pack_bytes"], r["p0_k_projection_bytes"], r["p0_rope_bytes"], r["p1_post_rope_gather_pack_bytes"], r["p0_minus_p1_logical_bytes"]])
    lines += [table(["Case", "L", "Nfull", "Nc", "P0 pack B", "P0 projection B", "P0 RoPE B", "P1 reuse pack B", "P0−P1 B"], rows), "",
              "## 5. 独立新进程内存对照", "",
              "每个 P0/P1 单变体套件都 force-stop 后重新启动，恰好记录一个 PID；同层两者 PID 必须不同。VmHWM 是进程历史高水位，不是精确 Tensor 分配量，也不代表稳定 RSS。", ""]
    rows = [[r["case_id"], r["layer"], r["p0_pid"], r["p1_pid"], f(r["p0_vmhwm_kb"] / 1024, 2), f(r["p1_vmhwm_kb"] / 1024, 2), f(r["p0_minus_p1_vmhwm_kb"] / 1024, 2)] for r in mem_rows]
    lines += [table(["Case", "L", "P0 PID", "P1 PID", "P0 VmHWM MiB", "P1 VmHWM MiB", "P0−P1 MiB"], rows), "",
              "## 6. 结论边界", "",
              "P1 的延迟收益必须同时结合逐轮波动、VmHWM 和下一报告的真实剩余预算判断。本轮没有修改 S64 坐标／预算，没有新增 Kernel、Cache、Prefetch 或 Group-wise 路径，也没有据此宣称 Phase A 性能判定反转。", ""]
    return "\n".join(lines)


def variability_report(pairs: list[dict]) -> str:
    phase_summary = json.loads((OUT / "variability/phase_a_variability_summary.json").read_text(encoding="utf-8"))
    phase_budget = read_csv(ROOT / "results/abba/paired_rounds.csv")
    same = read_csv(OUT / "same_process_a0_a3_rounds.csv")
    for r in same:
        for key in ["a0_mean_ms", "a3_mean_ms", "T_available_ms", "T_budget_10_ms"]:
            r[key] = float(r[key])
        r["round"] = int(r["round"])
    diagnostic = read_csv(OUT / "selector_budget_diagnostic.csv")
    numeric_keys = ["four_layer_online_cross_ms", "four_layer_compact_cross_ms", "four_layer_selector_overhead_ms", "phase_a_T_available_ms", "phase_a_T_budget_10_ms", "diagnostic_net_available_ms", "diagnostic_net_budget_10_ms"]
    for r in diagnostic:
        for key in numeric_keys:
            r[key] = float(r[key])
        r["round"] = int(r["round"])
    same_diagnostic = read_csv(OUT / "same_process_selector_budget_diagnostic.csv")
    for r in same_diagnostic:
        for key in ["same_process_T_available_ms", "same_process_T_budget_10_ms", "four_layer_selector_overhead_ms", "diagnostic_net_available_ms", "diagnostic_net_budget_10_ms"]:
            r[key] = float(r[key])
        r["round"] = int(r["round"])
    lines = [
        "# V3-MVP05 Phase B.1：Performance Variability and Selector Budget Report", "",
        "## 1. 判定", "",
        "**Phase A FAIL 保持不变，本轮不是完整 Phase C。** 历史全部 192 个作业、1920 个 formal 与 384 个 warmup 均保留；没有删除不利轮次或事后替换主统计。新增同进程实验用于诊断波动，不覆盖原始结果。", "",
        "## 2. Phase A 原始波动证据", "",
        "最保守在线 Selector 预算沿用 `T_available=T_E0−T_A3`、`T_budget_10=0.9×T_E0−T_A3`。这些是未扣在线 Selector 的历史四层重放预算。", "",
    ]
    rows = []
    for case in CASES:
        rr = [r for r in phase_budget if r["case_id"] == case and r["pair"] == "A0/A3"]
        for r in rr:
            rows.append([case, r["round"], f(float(r["T_available_ms"])), f(float(r["T_budget_10_ms"]))])
    lines += [table(["Case", "Round", "历史 T_available ms", "历史 T_budget_10 ms"], rows), "",
              "### 延迟区间与作业相关性", "",
              "三中心聚类只描述原始 formal 样本的低／中／高区间，不用于筛选。Build／冷 Predict 与 formal 均值的相关系数只是相关证据，不能单独证明因果。", ""]
    regimes = read_csv(OUT / "variability/phase_a_latency_regimes.csv")
    rows = [[r["case_id"], r["mode"], r["cluster"], r["count"], f(float(r["center_ms"])), f(float(r["min_ms"])), f(float(r["max_ms"]))] for r in regimes]
    lines += [table(["Case", "Mode", "区间", "n", "中心 ms", "Min ms", "Max ms"], rows), ""]
    rows = []
    for r in phase_summary["jobs"]:
        rows.append([r["case_id"], r["mode"], f(r["job_order_mean_correlation"], 4), f(r["build_vs_formal_mean_correlation"], 4), f(r["cold_vs_formal_mean_correlation"], 4), f(r["mean_iteration_slope_ms_per_sample"]), f(r["job_mean_range_ms"][0]) + "–" + f(r["job_mean_range_ms"][1])])
    lines += [table(["Case", "Mode", "作业顺序相关", "Build 相关", "冷 Predict 相关", "平均迭代斜率 ms/sample", "作业均值范围 ms"], rows), "",
              "## 3. 同进程预构建 A0/A3 配对", "",
              "A0/A3 均在同一 Ability 进程中预 Build、输入一次加载后执行 3 轮 ABBA，每轮每模式两个作业、每作业 2 warmup＋10 formal。这样消除重复进程与重复 Build 的干扰，但不声称消除所有系统调度／频率影响。", ""]
    rows = [[r["case_id"], r["round"], f(r["a0_mean_ms"]), f(r["a3_mean_ms"]), f(r["T_available_ms"]), f(r["T_budget_10_ms"])] for r in same]
    lines += [table(["Case", "Round", "A0 Mean ms", "A3 Mean ms", "同进程 T_available ms", "同进程 T_budget_10 ms"], rows), "",
              "## 4. 扣除真实在线路径后的预算诊断", "",
              "每层在线开销诊断 = 同轮 P0 或 P1 实测 − 同 Case／层 compact Cross 全部 formal Mean；再对四层做算术合计。P0 差值反映在线 Selector 加入；P1 差值还包含 K Projection 复用收益。**四层合计不是串行在线闭环，也不是 E2E 实测或新的性能 Gate。**", ""]
    rows = []
    for r in diagnostic:
        rows.append([r["case_id"], r["round"], r["mode"].upper(), f(r["four_layer_selector_overhead_ms"]), f(r["phase_a_T_budget_10_ms"]), f(r["diagnostic_net_budget_10_ms"])])
    lines += [table(["Case", "Round", "Mode", "四层开销诊断 ms", "历史预算 ms", "扣开销后预算诊断 ms"], rows), ""]
    worst = {mode: min(r["diagnostic_net_budget_10_ms"] for r in diagnostic if r["mode"] == mode) for mode in ["p0", "p1"]}
    worst_avail = {mode: min(r["diagnostic_net_available_ms"] for r in diagnostic if r["mode"] == mode) for mode in ["p0", "p1"]}
    lines += ["### 历史 Phase A 口径的最保守结果", "",
              table(["路径", "最小净 T_available 诊断 ms", "最小净 T_budget_10 诊断 ms"], [[m.upper(), f(worst_avail[m]), f(worst[m])] for m in ["p0", "p1"]]), "",
              "### 同进程预构建口径的逐轮净预算", ""]
    rows = [[r["case_id"], r["round"], r["mode"].upper(), f(r["same_process_T_budget_10_ms"]), f(r["four_layer_selector_overhead_ms"]), f(r["diagnostic_net_budget_10_ms"])] for r in same_diagnostic]
    same_worst = {mode: min(r["diagnostic_net_budget_10_ms"] for r in same_diagnostic if r["mode"] == mode) for mode in ["p0", "p1"]}
    lines += [table(["Case", "Round", "Mode", "同进程预算 ms", "四层开销诊断 ms", "同进程净预算诊断 ms"], rows), "",
              table(["路径", "同进程最小净 T_budget_10 诊断 ms"], [[m.upper(), f(same_worst[m])] for m in ["p0", "p1"]]), "",
              "两种口径的最小值均跨四个 Case 和三轮取保守下界，不是置信区间；同进程诊断不覆盖历史 Phase A。P1 的预算必须结合其独立进程 VmHWM 共同解读。", "",
              "## 5. 系统可观察性", "",
              "应用内温度与 `/proc/stat`、loadavg 读取均为 Permission denied，因此整机热状态和系统负载标为不可见。记录了应用可见的 `/proc/self/sched`、进程 VmRSS/VmHWM/threads，以及八个 CPU 的 `scaling_cur_freq` 可见节点；这些瞬时频率不能证明锁频，也不能单独解释延迟区间。明细见 `device_observability.csv`、`device_cpu_frequencies.csv` 和 `device_process_memory.csv`。", "",
              "## 6. 是否授权 Phase C", "",
              "不建议仅依据本轮诊断授权完整 Phase C。原始 Phase A FAIL 未改变，且真实在线 Selector／P1 路径须在最保守轮次中保留正预算，并解决跨区间漂移后才适合进入下一阶段。若后续继续，应先冻结一个同进程、预构建、包含真实 Selector 的串行四层在线验收协议；该建议不等于已执行或已通过 Phase C。", ""]
    return "\n".join(lines)


def main() -> None:
    strict = json.loads((OUT / "strict_validation.json").read_text(encoding="utf-8"))
    if strict.get("status") != "PASS":
        raise RuntimeError("Strict B.1 validation must pass before reports are written")
    summary = latency_summary()
    pairs = p01_rounds()
    byte_rows = logical_bytes()
    mem_rows = memory_pairs()
    reports = {
        "MVP05_B1_CPU_INFERENCE_COST_BREAKDOWN.md": module_report(summary),
        "MVP05_B1_S64_INDIVIDUAL_KERNEL_LATENCY_BREAKDOWN.md": kernel_report(summary, pairs, byte_rows, mem_rows),
        "MVP05_B1_PERFORMANCE_VARIABILITY_SELECTOR_BUDGET.md": variability_report(pairs),
    }
    for name, text in reports.items():
        (ROOT / name).write_text(text, encoding="utf-8", newline="\n")
        print("B1_REPORT_WRITTEN", name)


if __name__ == "__main__":
    main()
