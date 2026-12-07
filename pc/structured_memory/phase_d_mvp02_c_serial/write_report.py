#!/usr/bin/env python3
"""Generate the public report from validated raw statistics; no new analysis choices."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STATS = json.loads((RESULTS / "device/statistics.json").read_text(encoding="utf-8"))
PAIRS = ["A0_A1", "A0_A2", "B0_B1", "B0_B2"]


def us(value):
    return f"{value / 1000:.3f}"


def ms(value):
    return f"{value / 1_000_000:.6f}"


def time_value(pair, value):
    return ms(value) if pair.startswith("B") else us(value)


def unit(pair):
    return "ms/20 Case" if pair.startswith("B") else "µs/四层"


def main():
    lines = [
        "# Phase D MVP-02-C：Mate 80 CPU 串行访存实验报告",
        "",
        "## 1. 研究结论",
        "",
        "四组实验均先通过 PC 与 Mate 80 的逐位正确性预检，随后完成冻结的三轮 ABBA。所有原始 warmup、pilot、正式样本和执行顺序均保留。配对差定义为 **baseline−candidate**，正值代表候选获益。",
        "",
        "| Pair | 合并完整路径差 | 合并延迟变化 | 三轮差 | 预登记主筛选 |",
        "|---|---:|---:|---|---|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        diffs = "、".join(f"{time_value(pair, row['difference_ns'])}" for row in item["rounds"])
        change = -item["overall_full_read_reduction_fraction"] * 100
        lines.append(f"| {pair} | {time_value(pair, item['overall_full_read_difference_ns'])} {unit(pair)} | "
                     f"{change:+.6f}% | {diffs} | {'PASS' if item['preregistered_main_screen_pass'] else 'FAIL'} |")
    lines += [
        "",
        "- **A0/A1：FAIL。** Block-major＋Block Gather＋Strict Order 的完整读取路径反而增加 46.944 µs/四层，即相对 A0 增加 23.823%；三轮全部为负。A1 的 512 KiB scratch Gather 后还需 512 KiB Strict 重排写入，不能只用连续 Block Gather 判断净收益。",
        "- **A0/A2：FAIL（合并均值改善但不满足逐轮规则）。** 合并差为 +26.612 µs/四层，对应延迟降低 11.294%，但第三轮为 −19.891 µs/四层，三轮并未一致为正。A2 只证明 Block Order 原始 Feature 微路径，不能宣称真实下游 Attention 加速。",
        "- **B0/B1：PASS。** 双向 Selection Table 的 20 历史 Case 完整 `Prepare+Read` 合并节省 10.413474 ms，延迟降低 91.896%，三轮均为正。每次正式 Prepare 都真实重建表。",
        "- **B0/B2：PASS。** 直接复用 SMR IDs 的完整路径合并节省 12.394299 ms，延迟降低 92.259%，三轮均为正。零复制仅指 ID 索引，校验、Feature、Position 和输出搬运均保留。",
        "",
        "B1 与 B2 属于各自独立的 B0 配对，本文不计算或宣称 B1/B2 的整体加速排名。A 与 B 使用异源资产，禁止跨组合并。",
        "",
        "## 2. 固定身份与范围",
        "",
        "- Issue #9 Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`。",
        "- Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。",
        "- 科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`。",
        "- A 固定成果：`a3f741cf1b903a383fb35b832ddfdb3e5c8abd80`；B 固定成果：`e153320130240282d46ab741c92f9b5805c1d35b`。",
        "- A 使用既有 R2 dog-agility F0 未舍入 Encoder 输出、F0 stored Bank 和 F7 四层 Block IDs；B 使用既有 M2 的五个历史帧×四层，共 20 个正式 Case。F0/F6 两个控制只用于预检，不进入性能样本。",
        "- 未执行完整模型推理、MVP-03、F17 扩展、GPU/NPU、新 Kernel、Rolling Pool、跨帧 Cache 或其他架构优化。",
        "",
        "## 3. 正确性与真实计时边界",
        "",
        "PC 集成预检通过四层 A0/A1 Strict 逐位一致、A2 按原 ID 对齐、A1 诊断 Gather＋Strict 与固定 `ReadA1` 逐位一致；B 的 22 Case 中 B1/B2 与 B0 的 Feature、Position、int64 IDs 和 capacity 全部一致。Mate 80 在正式计时前再次执行同一预检并通过。",
        "",
        "每个正式样本的完整路径均输出非空 Checksum；同一 Pair／Variant 的 60 个正式完整路径 Checksum 完全稳定。A0/A1 的 Checksum 相同；A2 因 Block Order 不同而使用对齐预检。B0/B1/B2 的输出 Checksum 相同。",
        "",
        "A 每 iteration 真实串行四层，完整路径直接连续执行原固定 `Prepare+Read`。A1 联合路径调用原 `ReadA1`，不是 Gather 与 Strict 分项求和。B 每 iteration 真实串行 20 Case，完整路径逐 Case 连续执行 `Prepare+Read`。输出 Snapshot、Checksum、CSV 和对拍均在计时外。",
        "",
        "## 4. 完整读取路径统计",
        "",
        "下表 Mean/P50/P90/SD 均为每变体 60 个正式样本，batch 归一化后的完整读取路径。",
        "",
        "| Pair | Variant | Mean | P50 | P90 | SD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        for variant in (item["baseline"], item["candidate"]):
            stats = item["phases"][variant]["full_read"]
            lines.append(f"| {pair} | {variant} | {time_value(pair, stats['mean_ns'])} | "
                         f"{time_value(pair, stats['p50_ns'])} | {time_value(pair, stats['p90_ns'])} | "
                         f"{time_value(pair, stats['sd_ns'])} |")
    lines += [
        "",
        "A 表单位为 µs/四层；B 表单位为 ms/20 Case。逐样本精确纳秒值和 batch 见 `results/device/*_raw.csv`，P50/P90 使用线性插值。",
        "",
        "### 逐轮差与不确定性",
        "",
        "| Pair | Round 1 | Round 2 | Round 3 | 三轮差 SD | t 95% CI（描述性） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        values = [time_value(pair, row["difference_ns"]) for row in item["rounds"]]
        ci = item["round_difference_t95_ci_ns"]
        lines.append(f"| {pair} | {values[0]} | {values[1]} | {values[2]} | "
                     f"{time_value(pair, item['round_difference_sd_ns'])} | "
                     f"[{time_value(pair, ci[0])}, {time_value(pair, ci[1])}] |")
    lines += [
        "",
        "CI 使用三个逐轮差、df=2 的 t 分布，仅描述不确定性，不构成新增门槛。主筛选仍严格按“每轮及合并差均为正”。",
        "",
        "## 5. 分项与联合路径",
        "",
        "下表为独立分项 Mean；完整路径另行列出，**不能把分项相加冒充联合路径**。",
        "",
        "| Pair | Variant | Write | Prepare | Gather／Gather+Position | Strict | Full Read |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        for variant in (item["baseline"], item["candidate"]):
            phases = item["phases"][variant]
            gather = phases.get("gather", phases.get("gather_position"))
            strict = phases.get("strict_reorder")
            values = [time_value(pair, phases["write"]["mean_ns"]),
                      time_value(pair, phases["prepare"]["mean_ns"]),
                      time_value(pair, gather["mean_ns"]),
                      time_value(pair, strict["mean_ns"]) if strict else "N/A",
                      time_value(pair, phases["full_read"]["mean_ns"])]
            lines.append(f"| {pair} | {variant} | " + " | ".join(values) + " |")
    lines += [
        "",
        "A 单位 µs/四层，B 单位 ms/20 Case。A1 的 Strict 分项为 50.195 µs/四层，其 Gather 为 60.346 µs/四层；联合完整路径为 244.001 µs/四层，高于 A0 的 197.057 µs/四层。",
        "",
        "### A 的一次性 Write 与 break-even",
        "",
        "| Pair | Candidate−A0 Write | 净读取节省 | break-even |",
        "|---|---:|---:|---|",
    ]
    for pair in ("A0_A1", "A0_A2"):
        item = STATS["pairs"][pair]
        if item["write_break_even_reads"] is None:
            breakeven = "无：完整读取无净节省"
        else:
            breakeven = f"{item['write_break_even_reads']:.6f} 次（逻辑公式）"
        lines.append(f"| {pair} | {us(item['write_cost_delta_ns'])} µs/四层 | "
                     f"{us(item['overall_full_read_difference_ns'])} µs/四层 | {breakeven} |")
    lines += [
        "",
        "A0/A2 的 Write 均值差与净读取节省都为正方向时，公式给出 0；这不改变其第三轮反转和主筛选 FAIL，也不证明真实下游收益。A 的 Prepare 为三者共同路径，A2 不需要的 Strict 排序、逆表和 Scratch 仍保守保留，未隐藏或错误归因。",
        "",
        "## 6. 逻辑容量与生命周期",
        "",
        "### A",
        "",
        "- 每变体 Bank：1,048,576 字节；每层 Plan：33,280 字节。",
        "- 每变体 Workspace 预留：1,056,768 字节＝512 KiB Feature＋8 KiB int32 IDs＋512 KiB Scratch。A0/A2 虽不使用 Scratch，也保留相同 Workspace 类型。",
        "- A1 每次读取真实写入 512 KiB scratch，再执行 512 KiB Strict 重排写入；每层输出逻辑 payload 为 532,480 字节。",
        "",
        "### B",
        "",
        "- 每 Case／Variant Bank：1,048,576 字节；每历史 Case 输出逻辑 payload：106,080 字节。",
        "- B1 每 Case 双向表：17,200 字节；构造写入 4,300 项，每次 Build reset＋填充 4,708 项。对象构造和首次初始化在样本外，**每次计时的 Prepare 都重新 Build**，不是复用已建表后隐藏准备成本。",
        "- B2 ID 索引元数据与 ID 值复制均为 0，但 204 项校验、Feature Gather、Position 计算与输出搬运完整保留。",
        "",
        "以上全部是逻辑容量，不是 RSS、DRAM 或物理分配峰值。",
        "",
        "## 7. 环境、波动与限制",
        "",
        "- 目标：用户指定 Mate 80，设备公开型号 VYG-AL00；OpenHarmony 7.0.0.111，aarch64。唯一 HDC 目标，签名 Ability 内原生单线程执行。",
        "- 编译器：OHOS clang 15.0.4；C++17，最终目标参数 `-O2 -ffp-contract=off -Wall -Wextra -pedantic`，无 fast-math。签名 HAP 和 ARM64 `.so` 的 SHA-256 见 `results/build_evidence.json`。",
        "- 温度与 CPU 频率节点均 Permission denied，记为 `NOT AVAILABLE`；不声称锁频。独立 `/data/local/tmp` 原生执行受 noexec 限制，因此使用签名应用，不改变计时语义。",
        "- A 的轮间波动明显：A0/A2 第三轮反转，因此不能只报告合并改善。B0/B1 的 B0 均值在第三轮上升，所有轮次均原样保留；B0/B2 三轮非常稳定。不同 Pair 的基线区间不能互相拼接。",
        "- 本实验只覆盖原始 Feature／Position 访存微路径。没有证明 Attention Kernel 可直接消费 A2 Block Order，没有端到端分割质量或整模型性能结论，也没有跨帧摊销或真实 Cache 结论。",
        "",
        "## 8. 审核决策",
        "",
        "保留 A0/A1 的负面结果和 A0/A2 的不稳定结果，二者均不通过主筛选。B0/B1、B0/B2 通过既定微路径筛选，可提交科研审核与独立统计复核；本轮不据此自动启动后续实验。",
        "",
        "本成果为 ordinary artifact，不是正式 GACP Result／Approval／Claim，不推进 Issue #9 状态。历史 trust-anchor 边界保持不变。",
        "",
        "## 9. 证据索引",
        "",
        "- `PROTOCOL.md`：正式运行前冻结的 ABBA、pilot、统计、break-even 和停止规则。",
        "- `results/device/*_raw.csv`：全部 warmup＋正式样本及执行顺序。",
        "- `results/device/*_pilot.csv`：独立 batch pilot，不混入正式统计。",
        "- `results/device/statistics.json`：逐 Variant／Phase、逐轮、合并差和 CI。",
        "- `results/device/phase_summary.csv`：分项统计表。",
        "- `results/device/correctness.json`、`run_summary.json`：真机预检与完成状态。",
        "- `results/input_manifest.json`：32 份同源输入的原始 SHA-256，不含 Tensor payload。",
        "- `results/source_manifest.json`、`build_evidence.json`、`device/evidence_manifest.json`：源码、构建与公开文件证据链。",
    ]
    (ROOT / "MVP02_C_SERIAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("MVP02C_REPORT_WRITTEN")


if __name__ == "__main__":
    main()
