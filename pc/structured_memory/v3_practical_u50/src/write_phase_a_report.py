"""Generate the Phase A report directly from validated raw-result summaries."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
MODES = ["A0", "A1", "A2", "A3"]


def read_csv(name):
    with (RESULTS / "abba" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def num(row, key):
    return float(row[key])


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def group_stats(values):
    return {"mean": statistics.mean(values), "min": min(values), "max": max(values),
            "median": statistics.median(values)}


def main():
    summary = read_json(RESULTS / "abba/summary.json")
    onnx = read_json(RESULTS / "onnx_validation/summary.json")
    latency = read_csv("latency_summary.csv")
    paired = read_csv("paired_rounds.csv")
    jobs = read_csv("job_metrics.csv")
    smoke = read_csv("smoke_summary.csv")
    protocol = read_json(ROOT / "configs/protocol.json")
    traces = [read_json(RESULTS / "trace_manifest" / f"{case}.json") for case in
              ["development_dogagility_f07_o0", *CASES]]
    assert len(jobs) == 192 and len(paired) == 48 and len(smoke) == 16
    assert summary["all_smoke_pass"] and summary["all_dynamic_ids_same_build_pass"]
    assert all(trace["status"] == "PASS" and len(trace["tensors"]) == 105 for trace in traces)

    lines = [
        "# V3-MVP05 Phase A：真实结构化重放验证报告",
        "",
        "## 1. 结论与证据边界",
        "",
        f"证据完整性状态为 **{summary['status']}**：四个真实视频 Case、四种路径、四组配对、三轮 ABBA 均已回收；"
        f"共 {summary['formal_jobs']} 个正式作业、{summary['formal_samples']} 个 formal 样本和 {summary['warmup_samples']} 个 warmup 样本。",
        "",
    ]
    if summary["overall_all_cases_rounds_budget_10_positive"]:
        lines.append("四个 Case 的全部三个 A0/A3 正式轮次均满足 `T_budget_10 > 0`：在本轮真实输入、真实映射和固定 Shape 重放范围内，动态 IDs 路径达到了预登记的至少 10% 延迟降低门槛。")
    else:
        lines.append("并非四个 Case 的全部三个 A0/A3 正式轮次都满足 `T_budget_10 > 0`：本轮证据不支持把动态 IDs 路径描述为跨 Case、跨轮次稳定达到至少 10% 的延迟降低。连续数值和负面轮次完整保留。")
    lines += [
        "",
        "该结论仅针对真实四层 Memory Attention 的固定 Shape 重放。A0–A3 不含在线 Selector 评分、主机到设备 IDs 传输、完整视频其他模块、Cache/Prefetch 或异步机制，不能直接等同于完整在线系统加速。共同 history SMR 已在输入构造前完成，不计入四条路径的差值。",
        "",
        "## 2. 冻结协议与正确性链",
        "",
        f"- 基准 Commit：`{protocol['base_commit']}`；U50 `[128,128,128,128]`，真实空间 4×4 Block，每层 128 Blocks。",
        "- Block 契约：256 个 Block 无重叠覆盖 4,096 Token，每块 16 Token，使用原始 row-major RoPE 坐标；history/recent/pointer 尾部不变。",
        "- 历史 Track B 使用替代映射，不能作为本轮真实空间 Gather 收益证据；详细差异保留在 `TRACK_B_ERRATA.md`。",
        f"- 五个因果 U50-O1 Trace 全部 PASS，每个 105 个 Tensor，共 {sum(len(t['tensors']) for t in traces)} 个；四个正式硬件 Case 独立统计。",
        f"- ONNX Runtime 独立复核 {onnx['rows']} 项全部 PASS；最大绝对误差 {onnx['max_absolute_error']:.9g}，最大 Relative L2 {onnx['max_relative_l2']:.9g}。",
        f"- Mate 80 最终 16 组 smoke 全部 PASS；最大绝对误差 {max(num(r, 'max_absolute_error') for r in smoke):.9g}，最大 Relative L2 {max(num(r, 'max_relative_l2') for r in smoke):.9g}，容差 `atol=rtol=1e-4`。",
        "- 四个 A3 均在同一 Build 中完成 primary→alternate→primary：两组动态 IDs 分别通过、输出不同、恢复主 IDs 后再次通过。源 int64 IDs 经验证后显式转换为 converter 暴露的运行时 int32；没有重建图。",
        "- MindSpore Lite CPU、FP32、4 线程；Build、输入加载和动态预检不计入正式 `ModelPredict` 样本。温度和频率 Permission denied，均为 NOT AVAILABLE，不声称锁频。",
        "",
        "### 路径定义",
        "",
        *table(["路径", "含义"], [
            ["A0", "原始 E0，同一真实 post-SMR 输入"],
            ["A1", "U50，预准备紧凑条件 Token，尾部相同"],
            ["A2", "U50，固定常量 Block IDs Gather"],
            ["A3", "U50，运行时动态 Block IDs，同步 Gather K/V 与原始 RoPE IDs"],
        ]),
        "",
        "A2/A3 不是物理 Block-major Memory Bank；A3 的同步 K/V 置换在数学上不改变 Attention 输出，正式图没有动态 TopK 排序。",
        "",
        "## 3. 全部正式延迟统计",
        "",
        "每个单元来自对应配对的 3 轮 × 2 个作业 × 10 个 formal 样本，即 n=60；不同配对中的 A0/A2 不跨配对混合。单位均为 ms。",
        "",
    ]
    latency_rows = []
    for row in latency:
        latency_rows.append([row["case_id"], row["pair"], row["mode"], row["n"], fmt(row["mean_ms"]),
                             fmt(row["p50_ms"]), fmt(row["p90_ms"]), fmt(row["p99_ms"]), fmt(row["sd_ms"])])
    lines += table(["Case", "Pair", "Mode", "n", "Mean", "P50", "P90", "P99", "SD"], latency_rows)

    lines += ["", "### 各路径相对同配对 A0 的 Mean 延迟变化", ""]
    path_rows = []
    for case in CASES:
        for pair in ["A0/A1", "A0/A2", "A0/A3"]:
            selected = [r for r in latency if r["case_id"] == case and r["pair"] == pair]
            a0 = next(r for r in selected if r["mode"] == "A0")
            other = next(r for r in selected if r["mode"] != "A0")
            reduction = (num(a0, "mean_ms") - num(other, "mean_ms")) / num(a0, "mean_ms") * 100
            path_rows.append([case, pair, fmt(a0["mean_ms"]), fmt(other["mean_ms"]), fmt(reduction) + "%"])
    lines += table(["Case", "Pair", "A0 Mean", "候选 Mean", "降低比例"], path_rows)

    lines += [
        "",
        "## 4. 逐轮在线 Selector 可用预算",
        "",
        "主统计按每轮两个作业合并后的 formal Mean 计算：`T_available=T_E0−T_A3`，`T_budget_10=0.9×T_E0−T_A3`。Median 仅作敏感性分析，不替换预登记主统计。单位均为 ms。",
        "",
    ]
    budget_rows = []
    for row in paired:
        if row["pair"] != "A0/A3":
            continue
        budget_rows.append([row["case_id"], row["round"], fmt(row["A0_mean_ms"]), fmt(row["A3_mean_ms"]),
                            fmt(num(row, "latency_reduction_mean_fraction") * 100) + "%",
                            fmt(row["T_available_ms"]), fmt(row["T_budget_10_ms"]),
                            fmt(row["T_available_median_sensitivity_ms"]), fmt(row["T_budget_10_median_sensitivity_ms"])])
    lines += table(["Case", "轮次", "E0 Mean", "A3 Mean", "Mean 降低", "T_available", "T_budget_10",
                    "Median Avail.", "Median Budget"], budget_rows)
    lines += ["", "### 最保守正式轮次", ""]
    conservative_rows = []
    for row in summary["case_decisions"]:
        conservative_rows.append([row["case_id"], row["conservative_round"], fmt(row["conservative_T_available_ms"]),
                                  fmt(row["conservative_T_budget_10_ms"]), str(row["all_three_rounds_budget_10_positive"])])
    lines += table(["Case", "最保守轮次", "最小 T_available", "最小 T_budget_10", "三轮均过门槛"], conservative_rows)

    lines += [
        "",
        "## 5. 动态 IDs 的运行时索引管理开销",
        "",
        "以下差值为同配对 `A3−A2`，只表示本导出图中运行时动态 IDs 相对固定常量 IDs 的索引管理成本；不包含在线评分、选择或主机到设备传输。负值保留，不强制解释为正开销。单位均为 ms。",
        "",
    ]
    dynamic_rows = []
    for case in CASES:
        rounds = [r for r in paired if r["case_id"] == case and r["pair"] == "A2/A3"]
        means = [num(r, "runtime_index_management_mean_ms") for r in rounds]
        selected = [r for r in latency if r["case_id"] == case and r["pair"] == "A2/A3"]
        pooled_delta = num(next(r for r in selected if r["mode"] == "A3"), "mean_ms") - num(next(r for r in selected if r["mode"] == "A2"), "mean_ms")
        dynamic_rows.append([case, fmt(pooled_delta), *[fmt(v) for v in means], fmt(statistics.median(means))])
    lines += table(["Case", "全部 formal Mean 差", "Round 1", "Round 2", "Round 3", "三轮中位数"], dynamic_rows)
    lines += [
        "",
        "A2/A3 的逐轮差值范围为 −686.905 至 +439.101 ms，且多个配对的 E0/A2 基线也发生数百毫秒漂移。在相对稳定的 blackswan 三轮中，该差值为 +3.814、+5.876、−8.520 ms；但其他 Case 的大正负差值说明当前证据不能分离出一个跨 Case 稳定的纯动态索引成本。上述数值是含运行时漂移的配对观测，不是算子级 profiling，也不用于事后剔除轮次。",
        "",
    ]

    lines += [
        "",
        "## 6. Build 与冷 Predict",
        "",
        "Build 和 primary 冷 Predict 来自每个正式作业的未计时预检；它们不计入 formal Mean。下表用于暴露初始化和首次执行成本，不用其替代稳态配对结论。单位均为 ms。",
        "",
    ]
    cold_rows = []
    for case in CASES:
        for mode in MODES:
            selected = [r for r in jobs if r["case_id"] == case and r["mode"] == mode]
            build = group_stats([num(r, "build_ms") for r in selected])
            cold = group_stats([num(r, "cold_primary_predict_ms") for r in selected])
            cold_rows.append([case, mode, len(selected), fmt(build["mean"]), fmt(cold["mean"]), fmt(cold["min"]), fmt(cold["max"])])
    lines += table(["Case", "Mode", "作业数", "Build Mean", "冷 Predict Mean", "冷 Predict Min", "冷 Predict Max"], cold_rows)

    initial = read_json(RESULTS / "failures/device_smoke_initial.json")
    lines += [
        "",
        "## 7. 失败记录与修正",
        "",
        "所有失败均保留在 `results/failures/`；只有最终重新通过的证据进入上述性能统计。",
        "",
        "1. 初始 A3 图转换和 Build 成功，但输出严重违反严格容差，未接受任何 A3 计时。最终改为按动态 Block 顺序同步 Gather K/V 与原始 RoPE IDs，重新完成导出、ORT、转换和设备验收。",
        "",
    ]
    initial_rows = [[case, fmt(metrics["max_absolute_error"], 6), fmt(metrics["relative_l2"], 6), metrics["violations"]]
                    for case, metrics in initial["a3_primary_metrics"].items()]
    lines += table(["Case", "初始 Max Abs", "初始 Relative L2", "Violations"], initial_rows)
    lines += [
        "",
        "2. 动态输入修正前，converter 将源 int64 IDs 暴露为运行时 int32。第一版加载器错误要求运行时必须是 1024 字节 int64；第二版虽接受 int32，却直接读取源 int64 文件的前 512 字节，唯一性检查正确拒绝。两版 A3 均在 Predict 前退出码 8，没有任何计时被接受。最终版完整读取源 int64、检查唯一性和范围后逐元素窄化，并记录两种 dtype。",
        "",
        "3. 锁屏导致 Ability 启动失败；blackswan A2 smoke 出现一次结果上传断连，cows A0/A2 与 A2/A3 正式配对各出现一次最终输出延迟到达，但对应探针数值均通过。两个 cows 的 4,194,304 字节输出随后均完整到达，已完成的配对均未重跑。这些传输事件均不被解释为模型质量或性能负面结果。",
        "",
        "4. 主机 smoke 检查曾错误要求第 10 个 formal 样本，实际 smoke 协议只有 1 个；已修正为按模式检查样本数，并额外要求零容差违规、零非有限值及 A3 动态往返通过。",
        "",
        "## 8. 对 Phase B/C 的含义",
        "",
        "Phase B 只能用本轮 A0/A3 的最保守 `T_budget_10` 讨论理论剩余时间，并须另外扣除真实在线评分、K Projection、Softmax、Reduction、Top-K 和 IDs 准备/传输成本；理论 FLOPs 不能替代这些延迟。即使固定重放通过性能门槛，也不自动授权完整在线部署或 Phase C。",
        "",
        "本轮未生成非必要图件；核心结论由上述表格、`results/abba/raw_samples.csv`、逐作业 probe 和 SHA-256 证据清单支持。复现步骤见 `REPRODUCTION.md`。",
        "",
    ]
    output = ROOT / "MVP05_PHASE_A_REAL_REPLAY_REPORT.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"PHASE_A_REPORT_WRITTEN {output}")


if __name__ == "__main__":
    main()
