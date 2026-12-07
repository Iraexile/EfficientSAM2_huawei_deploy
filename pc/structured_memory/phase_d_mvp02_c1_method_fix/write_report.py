#!/usr/bin/env python3
"""Generate the C.1 report only from validated statistics and fixed evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKTREE = ROOT.parents[2]
RESULTS = ROOT / "results"
STATS = json.loads((RESULTS / "device/statistics.json").read_text(encoding="utf-8"))
ORIGINAL = json.loads((WORKTREE / "pc/structured_memory/phase_d_mvp02_c_serial/results/device/statistics.json").read_text(encoding="utf-8"))
PC = json.loads((RESULTS / "pc_build_evidence.json").read_text(encoding="utf-8"))
PAIRS = ["A0_A1", "A0_A2"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def us(value):
    return f"{value / 1000:.6f}"


def verdict(item):
    return "PASS" if item["preregistered_main_screen_pass"] else "FAIL"


def main():
    lines = [
        "# Phase D MVP-02-C.1：实验方法修正与 Mate 80 重测报告",
        "",
        "## 1. 结论",
        "",
        "本轮只修正 A 组 Runner 的生命周期、Strict 分项语义和输出可观察性，没有修改 A0/A1/A2 算法、输入或 Block IDs。PC 与 Mate 80 的全部逐位正确性门通过，两组重新完成独立 pilot 和三轮 ABBA，共 240 个正式完整四层读取样本。配对差均为 **baseline−candidate**。",
        "",
        "| Pair | C.1 基线／候选 Mean | 合并差 | 合并延迟变化 | 三轮差（µs/四层） | 主筛选 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        base = item["phases"][item["baseline"]]["full_read"]["mean_ns"]
        cand = item["phases"][item["candidate"]]["full_read"]["mean_ns"]
        rounds = "、".join(us(row["difference_ns"]) for row in item["rounds"])
        change = -item["overall_full_read_reduction_fraction"] * 100
        lines.append(f"| {pair} | {us(base)}／{us(cand)} µs/四层 | {us(item['overall_full_read_difference_ns'])} µs/四层 | {change:+.6f}% | {rounds} | **{verdict(item)}** |")
    a1 = STATS["pairs"]["A0_A1"]
    a2 = STATS["pairs"]["A0_A2"]
    lines += [
        "",
        f"- **A0/A1：FAIL。** 合并差为 {us(a1['overall_full_read_difference_ns'])} µs/四层，即候选延迟增加 {-a1['overall_full_read_reduction_fraction']*100:.6f}%；三轮全部为负。",
        f"- **A0/A2：FAIL。** 原实验的合并正收益在修正 Runner 后未复现；本轮合并差为 {us(a2['overall_full_read_difference_ns'])} µs/四层，即候选延迟增加 {-a2['overall_full_read_reduction_fraction']*100:.6f}%。第二轮为正，但第一、第三轮为负，严格保留全部轮次。",
        "- 两组完整读取均无净节省，因此单次 Write 的 break-even 均为“无”。本结果不支持 A1 或 A2 当前微路径获得正向净收益。",
        "- 原 MVP-02-C 的 A0/A1、A0/A2 FAIL 及 B0/B1、B0/B2 PASS 历史结论均保留；本轮未重测 B，也不跨 Runner 或跨 A/B 组计算整体加速比。",
        "",
        "## 2. 固定身份与修正范围",
        "",
        "- Issue #9 Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`。",
        "- Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。",
        "- 原始实验：`f67d650cbd83ff48d3208addb0b8e7aeaacb131d`；Codex 复核：`09cb7732a00633123aad8fae1af8c62be5105871`。",
        "- 冻结科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`；U50-S64-P1 不变。",
        "- A 使用原 R2 dog-agility F0/F7 资产；三份生成 fixture 与原实验 SHA-256 完全一致。",
        "",
        "### C1-Fix-01：Bank Write 生命周期",
        "",
        "原 `AOperation(kWrite)` 在四层循环内对同一 F0 输入和同一 Bank 写四次。修正后每 iteration 只调用一次真实 NCHW→Bank Write。完整读取仍单独执行四层 `Prepare+Read`。Write 单位是一次条件帧 Bank 写入，Full Read 单位是一次四层读取循环。",
        "",
        "### C1-Fix-02：Strict 分项语义",
        "",
        "每变体在计时外预分配四套同型 Workspace。层 L 的 Gather 和 Strict 均使用层 L 的 Workspace／Scratch；Strict 每个样本开始前在计时外按本层 Plan 预置 Scratch。Strict 不修改 Scratch，batch 内重复语义不变。完整路径继续直接调用固定 `ReadA1`，未以分项求和替代。",
        "",
        "### C1-Fix-03：完整输出可观察性",
        "",
        "每层和每次 Write iteration 后均使用相同的 GNU/Clang `volatile asm` 空指令、`memory` clobber 及对象地址／字节数输入，阻止死存储与 batch 重复计算消除。四层 Feature＋Original-ID 分别计算 FNV-1a 校验和，另记录组合校验和；全部哈希在计时外。A0/A1/A2 使用同一观测机制。",
        "",
        "逐层差异见 `RUNNER_FIX.diff`；该 diff 同时显示 C.1 移除 B 执行路径，未修改固定 `block_memory.cpp`。",
        "",
        "## 3. 正确性与编译核查",
        "",
        "PC 和 Mate 80 均通过：单次 Bank Write 对 stored R2 Bank 逐位一致；四层 A0/A1 Strict 逐位一致；A2 按原 ID 对齐逐位一致；逐层 Gather＋Strict 与固定 `ReadA1` 逐位一致。两端 `correctness.json` 原始字节 SHA-256 完全相同：`" + sha256(RESULTS / "local/device/correctness.json") + "`。",
        "",
        "统计脚本另外验证 pilot 首个合格 batch、ABBA 顺序、原始行唯一性、每 Variant／Phase 60 个正式样本、四层及组合校验和稳定性；A0/A1 的对应层校验和完全一致。",
        "",
        f"- PC：`{PC['compiler']}`；参数 `{' '.join(PC['flags'])}`；无 fast-math、无 LTO，仅正确性预检。",
        "- Mate 80：OHOS clang 15.0.4，目标 `aarch64-linux-ohos`；`compile_commands.json` 中两个实际编译单元均为宿主编译默认 `-O0 -g` 后出现目标专用 `-std=gnu++17 -fPIC -O2 -ffp-contract=off -Wall -Wextra -pedantic`，最终优化为 `-O2`，无 fast-math、无 LTO。",
        "- 签名 HAP SHA-256：`39faa78f358cb9a7228361722738ffbfbd5123bfc1d40b202d4e60b9e21595c9`；ARM64 probe SHA-256：`8f40a6a65c2f0efdc85089e1ad995b1fa742d4fb300f6a81483be927ecece678`。",
        "",
        "## 4. 完整四层读取统计",
        "",
        "Mean/P50/P90/SD 均来自每变体 60 个正式样本，并按冻结 batch 归一化为一次四层读取循环。",
        "",
        "| Pair | Variant | Mean（µs） | P50（µs） | P90（µs） | SD（µs） |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        for variant in (item["baseline"], item["candidate"]):
            stats = item["phases"][variant]["full_read"]
            lines.append(f"| {pair} | {variant} | {us(stats['mean_ns'])} | {us(stats['p50_ns'])} | {us(stats['p90_ns'])} | {us(stats['sd_ns'])} |")
    lines += [
        "",
        "### 逐轮差与不确定性",
        "",
        "| Pair | Round 1 | Round 2 | Round 3 | 三轮差 SD | t 95% CI（µs，描述性） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        values = [us(row["difference_ns"]) for row in item["rounds"]]
        ci = item["round_difference_t95_ci_ns"]
        lines.append(f"| {pair} | {values[0]} | {values[1]} | {values[2]} | {us(item['round_difference_sd_ns'])} | [{us(ci[0])}, {us(ci[1])}] |")
    lines += [
        "",
        "CI 使用三个逐轮差和 df=2 的 t 临界值 `4.302652729749463`，仅描述不确定性，不构成新增门槛。A0/A2 的 CI 跨零且两轮为负，主筛选严格 FAIL。",
        "",
        "## 5. 独立分项与完整路径",
        "",
        "下表仅为各阶段 Mean，单位均为 µs／对应 iteration。**分项不得相加冒充完整路径。**",
        "",
        "| Pair | Variant | 单次 Write | 四层 Prepare | 四层 Gather | 四层 Strict | 四层 Full Read |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        for variant in (item["baseline"], item["candidate"]):
            phases = item["phases"][variant]
            strict = phases.get("strict_reorder")
            lines.append(f"| {pair} | {variant} | {us(phases['write']['mean_ns'])} | {us(phases['prepare']['mean_ns'])} | {us(phases['gather']['mean_ns'])} | {us(strict['mean_ns']) if strict else 'N/A'} | {us(phases['full_read']['mean_ns'])} |")
    lines += [
        "",
        f"修正后的 A1 Strict 分项为 {us(a1['phases']['A1']['strict_reorder']['mean_ns'])} µs/四层，每层输入均为本层 Gather 输出；Gather 为 {us(a1['phases']['A1']['gather']['mean_ns'])} µs/四层，固定完整 `ReadA1` 路径为 {us(a1['phases']['A1']['full_read']['mean_ns'])} µs/四层。",
        "",
        "### 单次 Write 与 break-even",
        "",
        "| Pair | Candidate−A0 单次 Write（µs） | 四层读取净节省（µs） | break-even |",
        "|---|---:|---:|---|",
    ]
    for pair in PAIRS:
        item = STATS["pairs"][pair]
        cycles = item["write_break_even_four_layer_read_cycles"]
        label = "无：四层读取无净节省" if cycles is None else f"{cycles:.6f} 次四层读取循环／{4*cycles:.6f} 次等效单层读取"
        lines.append(f"| {pair} | {us(item['single_write_cost_delta_ns'])} | {us(item['overall_full_read_difference_ns'])} | {label} |")
    lines += [
        "",
        "本轮不把原“四次写入”均值当作真实一次条件帧写入。只有 C.1 单次 Write 用于本轮摊销；由于两组 `S <= 0`，不计算正数 break-even，也不设置新性能门槛。",
        "",
        "## 6. 修正前后描述性对比",
        "",
        "| Pair | 原基线／候选 Mean（µs） | 原合并差（µs） | 原判定 | C.1 基线／候选 Mean（µs） | C.1 合并差（µs） | C.1 判定 |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for pair in PAIRS:
        old = ORIGINAL["pairs"][pair]
        new = STATS["pairs"][pair]
        old_means = [old["phases"][v]["full_read"]["mean_ns"] for v in (old["baseline"], old["candidate"])]
        new_means = [new["phases"][v]["full_read"]["mean_ns"] for v in (new["baseline"], new["candidate"])]
        lines.append(f"| {pair} | {us(old_means[0])}／{us(old_means[1])} | {us(old['overall_full_read_difference_ns'])} | {verdict(old)} | {us(new_means[0])}／{us(new_means[1])} | {us(new['overall_full_read_difference_ns'])} | {verdict(new)} |")
    lines += [
        "",
        "A0/A2 从原合并正收益变为 C.1 合并负收益，是本轮需要保留的关键修正结果。原 Strict 分项使用错误跨层 Scratch，不作为有效语义数据并置；原 Write 是四次写入，也不与 C.1 单次 Write 直接作生命周期加速比。",
        "",
        "由于 C.1 新增四套输出、逐层内存屏障及计时外四层哈希，工作区足迹和 Cache 状态改变，跨 Runner 的绝对延迟变化不能解释为算法本身变快或变慢。修正后的结论只由 C.1 同进程 ABBA 配对决定。",
        "",
        "## 7. 逻辑容量、环境与限制",
        "",
        "- 每变体 Bank 1,048,576 字节；四层 Plan 共 133,120 字节。",
        "- 每套 Workspace 1,056,768 字节；每变体四套共 4,227,072 字节，比原单套多 3,170,304 字节。A0/A1/A2 数量、类型和计时外预分配政策一致。",
        "- 四层输出逻辑 payload 2,129,920 字节；Scratch 逻辑总量 2,097,152 字节。以上不是 RSS／DRAM 高水位。",
        "- Strict 预置在计时外，可能使 Scratch 处于暖 Cache；四层哈希虽不计时，也会影响后续样本 Cache。这些影响已固定并披露，不能将分项和当作联合路径。",
        "- 设备：VYG-AL00，OpenHarmony 7.0.0.111，aarch64，签名 Ability 内原生单线程。温度和 CPU 频率节点均 Permission denied，不声称锁频。",
        "- A2 仍只表示原始 64 维 Feature 的 Block Order 微路径，未证明 post-RoPE K／真实下游 Attention 可消费或获益。无完整模型推理、视频质量、E2E、GPU/NPU 或 MVP-03 结论。",
        "- B 未编译进 C.1 Runner、未传输 B 资产、未执行 B；B 的历史成果由原固定 Commit 独立保留。",
        "",
        "## 8. 研究决策与证据",
        "",
        "保留两组 C.1 FAIL，不扩大算法矩阵，不根据单轮或分项筛选有利样本。本轮作为 ordinary artifact 关联 Issue #9，不是正式 GACP Result／Approval／Claim，不推进任务状态；既有 trust-anchor `unverified` 边界不变。",
        "",
        "主要证据：`PROTOCOL.md`、`RUNNER_FIX.diff`、`results/pc_correctness.json`、`results/device/correctness.json`、两对 `*_raw.csv`／`*_pilot.csv`、`results/device/statistics.json`、`results/source_manifest.json`、`results/build_evidence.json` 和 `results/evidence_index.json`。",
    ]
    (ROOT / "MVP02_C1_METHOD_FIX_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("MVP02C1_REPORT_WRITTEN")


if __name__ == "__main__":
    main()
