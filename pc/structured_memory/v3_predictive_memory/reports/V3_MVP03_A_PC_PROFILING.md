---
type: results-report
date: 2026-12-04
experiment_line: EfficientSAM2-V3
round: 3
purpose: pc-profiling
status: complete
source_artifacts:
  - phase_a/analysis-report.md
  - phase_a/stats-appendix.md
  - phase_a/figure-catalog.md
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - V3-MVP02 frozen D3 quality FAIL
---

# EfficientSAM2 V3 / Round 3 / PC Profiling / 2026-12-04

## 1. Executive Summary

Phase A 验证了 D3 `[256,128,128,128]` 固定 ID 重放的数值等价性，并测量真实 Gather + 紧凑 Attention 的计算潜力。F7 的 L1/L2/L3 正式 ABBA 均值分别节省 0.284032、0.388357、0.198446 ms，对应 1.055055×、1.080709×、1.041865× 加速；但 9 个快速压缩 Case 只有 2 个均值为正，完整 Memory Attention 每个活跃调用反而增加 0.101428 ms。

因此，H1 仅得到有限、条件性的支持，而不是普遍加速结论。按停止规则，继续 Phase B–D 的低成本冻结数学诊断，暂停实际系统实现。D3 的 MVP02 质量判定保持 **FAIL**：Mean IoU 0.9478029343、Median 0.9818430301、Min 0.6947801986，`quality_gate_pass=false`；本阶段不将其包装为部署质量合格。

## 2. Experiment Identity and Decision Context

本阶段回答：D3 已记录选择集合在相同当前状态下能释放多少实际时间，后续 Selector 还剩多少成本预算。此前风险是原始 E0 Trace 与 D3 选择来自不同状态，不能直接拼接；本轮先补采 D3 自身 Q/K/V 和输出，再用固定 ID 逐位等价门控解锁 Profiling。

A0 是原始完整条件帧 SMR；A1 使用 D3 已记录 Block IDs，执行真实条件 Gather、历史 Gather、Pack 和紧凑 Attention，不在线评分；A2 是完整 probe + O1/O2 继承评分 + 紧凑 Attention 的 Oracle 对照。

## 3. Setup and Evaluation Protocol

### 状态与正确性

- bedroom18，D3 活跃帧 F7–F17；L1–L3 全部 11 帧，L0 补采 F7/F12/F17。
- 36 个状态 NPZ 和 11 个最终 MA 输出；大型原始 Tensor 留在未提交的 `results/raw/`。
- 44 个 Events 完全匹配；99 项 CA/层/最终 MA 输出、64 项生成 FIFO、18 帧最终 Mask 逐位一致。
- 条件 Memory 前后 SHA-256 均为 `966a7860fdce213fade63fb06ccefb5dfd82439d9db472b7e700fb6371ef8e94`。

### 计时

- 快速筛选：F7/F12/F17 × L0–L3 × A0/A1/A2，3 次预热 + 10 次采样，共 360 个样本。
- 正式 ABBA：F7 L1–L3，3 轮，每块 3 次预热 + 10 次采样；每层每 Variant 60 个正式样本。
- 真实视频：E0、D3-Fixed-ID、D3-Online-O1 各 3 次，采用平衡顺序。每次 18 帧、17 次 MA 调用；F0 无 MA 调用。
- 阶段诊断：F7 L1–L3，14 个阶段，3 次预热 + 10 次采样；逐阶段同步，独立于正式 ABBA。
- Profiler：每层 A0/A1/A2 各一次实际路径调用，独立于正式计时。

环境为 Python 3.12.16、PyTorch 2.11.0+cu128、CUDA 12.8、RTX 5070 Ti Laptop、24 CPU 线程。`nvidia-smi` 不可用，温度与频率明确记为 N/A。

## 4. Main Findings

### 4.1 固定 ID 重放可用于性能估计

所有选择 ID、Mask、数值输出和最终分割 Mask 均逐位一致，且条件 Memory 未修改。这消除了“不同状态拼接”的主要混淆因素，但只证明该冻结路径的重放等价，不证明其他视频或其他选择集合的质量。

### 4.2 正式单层收益为正，剩余预算很小

| 层 | 实际 Nk A0/A1 | 主 QK+PV GFLOP A0/A1 | A0 ms | A1 ms | T_available ms | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 9240/7192 | 38.755369/30.165434 | 5.443081 | 5.159049 | 0.284032 | 1.055055× |
| L2 | 9240/7192 | 38.755369/30.165434 | 5.200162 | 4.811805 | 0.388357 | 1.080709× |
| L3 | 9240/7192 | 38.755369/30.165434 | 4.938567 | 4.740122 | 0.198446 | 1.041865× |

A1 已包含固定 ID 到 Token ID 映射、Mask 检查、真实 Gather、Concat/Pack、Q/K/V Projection、RoPE、完整注意力和 Output Projection。上述预算只是各自单层边界，不能与完整 MA 或视频时间相加。

### 4.3 A2 不是可行的低成本 Selector

9 个压缩 Case 的 A2/A1 平均耗时比范围为 7.935811–12.452401×，A2−A1 为 41.999676–48.255654 ms。Profiler 中 A0/A1/A2 分别为 59/91/4941 个 CUDA Kernel；A2 有 148 次观察到的同步 API、300 次 Memcpy API 和 133 次已知 GPU 标量读取下界。继承实现同时计算 O2，128 次 denominator 标量读取被完整计入。

### 4.4 完整 MA 与视频边界不一致

| 边界 | E0 | D3-Fixed-ID | E0−Fixed |
|---|---:|---:|---:|
| 整段 18 帧 Wall，ms | 1836.459167 | 1821.806800 | +14.652367 |
| 完整 MA CUDA/活跃调用，ms | 40.779973 | 40.881401 | −0.101428 |
| D3-Online-O1 同边界 | 3309.461567 | 183.301243 | 单列，不用于 A1 预算 |

视频 Wall 的小幅正收益不能抵消或改写完整 MA 的负收益；在线 O1 明显更慢。

## 5. Statistical Validation

正式每层 n=60 技术重复。配对 A0−A1 的 Mean ± SD 为：L1 0.284032 ± 0.997048 ms、L2 0.388357 ± 0.632449 ms、L3 0.198446 ± 0.763688 ms；正差分别为 44/60、52/60、51/60。标准差大于均值，且最小配对差均为负，因此只报告描述性均值，不做显著性宣称。

快速筛选每 Case/Variant n=10；真实视频每 Variant n=3，完整 MA 活跃调用每 Variant n=33。未进行推断统计、p 值或多重比较校正。所有 Mean/P50/P90/P99/Min/Max/SD/CV 和逐样本序列保留在 CSV。

阶段显式路径的三层输出、Recent Score 和 Recent Value 均与 `condition_forward` 逐位一致。Allocation 融合在产生 Tensor 的操作中，无法可靠单拆，记为 N/A。逻辑字节数不是 DRAM 流量。

## 6. Figure-by-Figure Interpretation

![Phase A 单层性能与预算](../figures/phase_a_single_layer.png)

- **为什么展示**：一张图连接实际输入缩短、正式耗时、在线 probe 成本和跨 Case 剩余预算。
- **观察**：Panel a 证明真实 Nk 下降；Panel b 的正式均值偏向 A1；Panel c 显示 A2 约 50 ms 的 probe-inclusive 成本；Panel d 显示多数快速 Case 的预算非正。
- **支持的解释**：D3 有局部计算潜力，但当前收益对 Case、运行状态和测量边界敏感；Oracle O1 成本不可接受。
- **决策含义**：后续只研究低成本数学机制，不开始实际缓存、异步 Prefetch 或系统部署。

图件通过源码预检、1.5 pt Panel Alignment、6 pt 最小 PDF 字号、零碰撞/零警告和逐 Panel 视觉检查。

## 7. Failure Cases / Negative Results / Limitations

1. 快速筛选 9 个压缩 Case 中 7 个均值非正，不能宣称普遍加速。
2. 完整 MA 边界的 E0−Fixed 为负，不能仅引用单层或视频 Wall 正面结果。
3. L0 原路径控制也随帧和顺序出现波动，说明存在不可忽略的运行噪声。
4. 阶段路径逐阶段同步，Index 等阶段时间不能当作无插桩实际成本，也不能与正式时间拼接。
5. 只有同机、同模型、同视频的技术重复，没有跨视频、跨硬件或独立种子泛化证据。
6. 温度和频率不可用；功耗未测量。
7. D3 的 MVP02 质量 FAIL 原样保留，本阶段不重新评价分割质量。

## 8. What Changed Our Belief

- **H1 从“未知”变为“有限支持”**：真实缩短 K/V 可在部分冻结状态降低平均耗时，但不是稳定普遍收益。
- **在线 O1 作为实际 Selector 的设想被削弱**：完整 probe、O2 评分和标量同步造成数量级成本。
- **后续 Selector 的约束更明确**：必须远低于约 0.20–0.39 ms 的 F7 单层均值预算，并且还要通过完整 MA 边界验证。
- **仍未解决**：低维评分质量、QUEST 上界松紧、访问可预测性和缓存逻辑收益，需由 Phase B–D 分别判断。

## 9. Next Actions

1. 执行 Phase B：F7–F9 校准、F12–F17 评价；只比较 B0/B1/B2 和 r=32/64。
2. 执行 Phase C：先验证条件帧投影 Key/Metadata 的跨帧不变性，再比较 X1/Q1/Q2/Q3；正式低成本评分禁止访问完整 QK。
3. 执行 Phase D：分离 O1 与低成本 Selector Trace，只做严格因果预测和 128/192 缓存仿真。
4. 暂停真实异步 Prefetch、V2 Storage、新 Kernel、移动端实现和 Phase E 视频闭环，等待阶段审核。

## 10. Artifact and Reproducibility Index

- 严格分析包：`reports/phase_a/analysis-report.md`、`stats-appendix.md`、`figure-catalog.md`。
- 主要脚本：`src/d3_replay.py`、`phase_a_timing.py`、`phase_a_video.py`、`phase_a_stages.py`、`phase_a_validate.py`、`plot_phase_a.py`。
- 正确性门：`results/correctness/phase_a_replay_gate.json`、`phase_a_video_validation.json`、`phase_a_stage_validation.json`、`phase_a_validation.json`。
- 统计与预算：`results/summary/phase_a_analysis_summary.json`、`phase_a_single_layer_budget.csv`、`phase_a_video_budget.json`。
- 图件与 QA：`figures/phase_a_single_layer.{pdf,svg,png,tiff}` 及 alignment/collision JSON。
- 复现命令：`REPRODUCTION.md`。本仓库未绑定 Obsidian，因此未执行 Obsidian 写回。
