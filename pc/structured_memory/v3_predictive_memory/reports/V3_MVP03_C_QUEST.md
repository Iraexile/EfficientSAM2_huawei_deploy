---
type: results-report
date: 2026-12-04
experiment_line: EfficientSAM2-V3
round: 3
purpose: quest-skewing-selection-and-replay
status: complete
source_artifacts:
  - phase_c/analysis-report.md
  - phase_c/stats-appendix.md
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - V3-MVP02 frozen D3 quality FAIL
  - V3_MVP03_A_PC_PROFILING.md
  - V3_MVP03_B_SKEWING.md
---

# EfficientSAM2 V3 / Round 3 / QUEST 联合评分 / 2026-12-04

## 1. Executive Summary

Phase C 完成 18 个评价 Case、144 次真实紧凑 Replay 和完整 Selector 成本测量。正确性门全部通过：所有候选恰选 128 个唯一 Block、输出有限，O1 集合及输出与历史记录逐位一致；Q1/Q3 未观测到上界违反，Q2 的低维子空间上界未违反。

QUEST 候选相对随机基线明显更好，但没有恢复 O1。Q1_Q64 的平均 O1 Recall@128、Retained Condition Mass、Output Relative L2 分别为 0.857639、0.839093、0.055190；Q2 为 0.839844、0.834726、0.062163；Q3 为 0.839410、0.834416、0.062889。残差补偿没有带来平均集合或输出增益。

**实际成本判定为 FAIL**：12 个 Method×Layer 组合的 Selector CUDA 均值全部超过 Phase A 可用预算，且尚未包含摊销初始化。因此数学机制可继续用于 Phase D 的访问规律诊断，但当前实现没有实际加速依据，不进入 Phase E。

## 2. Experiment Identity and Decision Context

Phase B 表明 B2-r64 能保持较好的低维 Score，但真实价值取决于 QUEST 上界、全局 Block 集合和紧凑输出，而非低维点积本身。本阶段固定 D3 `[256,128,128,128]`、4×4 Block、B2-r64、Q64 和 128 Blocks，隔离目标失配、QUEST 松弛、低维截断及残差补偿。

本阶段不重新开放 Rank、Query Group、预算或缓存参数搜索，不实现异步 Prefetch、新 Kernel、V2 Storage、移动端部署或训练。D3 仍是探索性基线，MVP02 分割质量 **FAIL** 不变。

## 3. Setup and Evaluation Protocol

| ID | 定义 |
|---|---|
| O1 | 完整 Attention Mass 参考集合 |
| R0 | 固定确定性种子的等预算随机集合 |
| X1_Q4096 / X1_Q64 | 真实 Block 最大点积经相同 Softmax 聚合后的参考 |
| Q1_Q4096 / Q1_Q64 | 完整维度 QUEST 上界评分 |
| Q2_B2r64_Q64 | B2-r64 低维 QUEST，无残差补偿 |
| Q3_B2r64_Q64 | Q2 加 Block 最大 Key 残差范数补偿 |

- 校准 F7–F9，评价 F12–F17；L1–L3 共 18 个评价 Case。
- 所有候选使用相同 128 Block 预算，真实 Gather 完整 K/V 并执行原始 Attention。
- 低成本正式评分不访问完整 QK；完整 QK 与 O1 仅用于离线评价。
- Q64 上界只对 64 个 8×8 Query Group 的均值代表成立，不是组内逐 Query 保证。
- 正式成本在 F7-L1/L2/L3 测量，每组合 3 次预热、10 次采样；逐阶段插桩独立记录，不能加到正式样本上。

## 4. Main Findings

### 4.1 Metadata 复用仅在已验证九帧中成立

27 项检查覆盖三层和 F7/F8/F9/F12–F17。原始条件 K 与 RoPE 后投影 K 均相对 F7 逐位不变，独立 Projection+RoPE 初始化也逐位匹配。因此这九个已观测帧可复用 Metadata；该结论不能推广到未验证视频、条件帧更新或其它模型路径。

### 4.2 上界有效，但松弛明显且不保证 Top-K

| 方法 | Mean Gap | P99 Gap | Max Gap | 观测违反数 |
|---|---:|---:|---:|---:|
| Q1_Q4096 | 6.193438 | 10.076098 | 13.206124 | 0 |
| Q1_Q64 | 4.603769 | 7.674905 | 9.538840 | 0 |
| Q2 | 3.106008 | 5.628054 | 7.392979 | 0；完整空间无数学保证 |
| Q3 | 3.666441 | 6.240677 | 8.085293 | 0 |

Q1/Q3 在容差和零容差下均无观测违反。Q2 只保证低维子空间上界；即使这些 Case 的完整空间也未违反，也不能提升为完整空间定理。上界正确性与 Top-128 集合正确性是两个不同命题。

### 4.3 误差不能只归因于 QUEST

| 同 Case 配对 | Recall@128 Mean | 所隔离的问题 |
|---|---:|---|
| X1_Q4096 vs O1 | 0.851997 | 最大点积目标与平均 Mass 的目标失配 |
| Q1_Q4096 vs X1_Q4096 | 0.838542 | 完整 Query 下的 QUEST 松弛 |
| Q1_Q64 vs X1_Q64 | 0.810330 | Q64 下的 QUEST 松弛 |
| Q2 vs X1_Q64 | 0.860677 | 低维表示的集合保持 |
| Q3 vs X1_Q64 | 0.859375 | 残差补偿后的集合保持 |
| Q3 vs Q2 | 0.990885 | 残差补偿的最终增量 |

X1 与 O1 已存在明显差距，说明仅改进上界不足以恢复 O1。Q3/Q2 高度重合，且 Q3 的平均 Recall、Mass 和输出误差均未改善。

### 4.4 真实紧凑 Replay 保留尾部和分层失败

| 方法 | O1 Recall@128 | Retained Condition Mass | Output Relative L2 |
|---|---:|---:|---:|
| O1 | 1.000000 | 0.871194 | 0.044219 |
| R0 | 0.509549 | 0.525986 | 0.103798 |
| X1_Q4096 | 0.851997 | 0.836621 | 0.071928 |
| X1_Q64 | 0.804688 | 0.814759 | 0.075822 |
| Q1_Q4096 | 0.863281 | 0.838834 | 0.057877 |
| Q1_Q64 | 0.857639 | 0.839093 | 0.055190 |
| Q2 | 0.839844 | 0.834726 | 0.062163 |
| Q3 | 0.839410 | 0.834416 | 0.062889 |

最差输出 Replay 是 F16-L1 的 X1_Q64：Output Relative L2 0.157589、O1 Recall 0.554688、Query Mass Loss P99/Max 0.812656/0.955320，最差 Query 为 `(y=50,x=39)`。Q2 在 L1 的 Output Relative L2 为 0.109915，明显高于 L2/L3 的 0.021565/0.055010；全层均值不能掩盖该失败边界。

### 4.5 完整 Selector 成本超过全部预算

| 层 | 可用预算 ms | Q1_Q4096 | Q1_Q64 | Q2 | Q3 |
|---|---:|---:|---:|---:|---:|
| L1 | 0.284032 | 10.264947 | 0.513680 | 0.547424 | 0.535613 |
| L2 | 0.388357 | 9.686185 | 0.499389 | 0.515395 | 0.660362 |
| L3 | 0.198446 | 10.101174 | 0.504858 | 0.552595 | 0.687104 |

计时包含 Q 聚合/投影、Metadata 读取与上界、残差、Softmax、CPU TopK、Score D2H、Block→Token 索引和最终同步。Metadata 初始化总时间为 L1/L2/L3 = 1.287693/1.158771/1.259248 ms；九帧摊销为 0.143077/0.128752/0.139916 ms。加入摊销后仍全部超预算。

这些数字只适用于当前 PC 实现与测量边界，不证明优化后的 Kernel 永远无法达标；但现阶段不能宣称加速。逻辑读取字节不等于 DRAM 流量。

## 5. Statistical Validation

Replay 每方法 n=18 Case，逐层 n=6；集合配对每角色 n=18；成本每 Method/Layer n=10。表中均为描述统计，不做推断统计或跨视频泛化。R0 使用固定确定性种子，不是随机分布估计。

完整 Mean、样本 SD、P50、Min、Max 和逐 Case 数据保存在 `results/summary/phase_c_*.csv`；严格统计附录为 `reports/phase_c/stats-appendix.md`。按当前交付要求不新增 Phase C 图件。

## 6. Failure Cases / Negative Results / Limitations

1. 最大点积目标与 O1 平均 Mass 不一致，存在独立于 QUEST 的目标失配。
2. 上界无违反但 Gap 较大，且集合 Recall 仍不足；上界正确不等于 Top-K 正确。
3. Q2 没有完整空间数学上界保证；Q64 没有组内逐 Query 保证。
4. Q3 残差补偿对最终集合和输出的平均增量很小，且总体成本更高。
5. 最差 Query、L1 和 F16-L1 X1_Q64 显示显著尾部退化。
6. 所有 Selector 成本均超预算；当前结果不支持在线加速。
7. 仅同视频探索性验证，没有跨视频、跨模型、跨硬件或分割质量结论。
8. 未执行真实异步 Prefetch、V2 Storage、新 Kernel、训练或 Phase E；D3 质量 FAIL 原样保留。

## 7. What Changed Our Belief

- **H3 获得有限的数学与 Replay 支持，但实际性能假设失败**：QUEST 候选优于随机选择，却未恢复 O1，且完整实现超过预算。
- **H4 由 Q3 的残差公式支持并已做观测验证**：Q2 的无残差版本必须保留低维保证边界。
- **主要误差来源被拆开**：目标失配、上界松弛与低维表示均存在，不能混为单一 Metadata 问题。
- **Phase D 仍有独立诊断价值**：访问是否可预测、驻留是否减少逻辑准备量，与当前 Selector 是否加速是不同问题。

## 8. Next Actions

1. Phase D 的低成本 Trace 固定使用 Q2_B2r64_Q64；O1 需求 Trace 单独保存与计算。
2. 补齐 F7–F11 的 Q2 集合及 T1 所需历史 Score，不能把 F12–F17 文件当作完整 Trace。
3. 严格执行 T0/T1/T2 因果预测、层间可用性检查与 128/192 容量的 C0/C1/C2 缓存仿真。
4. Active Set 不受 Resident/Prefetched 影响；只报告逻辑成本和可提前量，不宣称真实异步收益。
5. 完成 Phase D 后暂停审核，不进入 Phase E。

## 9. Artifact and Reproducibility Index

- 主脚本：`src/phase_c_quest.py`、`src/phase_c_cost.py`；严格汇总：`src/analyze_phase_c.py`。
- 验证门：`results/correctness/phase_c_validation.json`、`phase_c_cost_validation.json`。
- 原始汇总：`results/summary/phase_c_replay_metrics.csv`、`phase_c_bound_metrics.csv`、`phase_c_selector_cost_summary.csv` 及配套长表。
- 严格分析：`reports/phase_c/`；复现步骤见 `REPRODUCTION.md`。
- 大型 Metadata 和逐 Case 集合保留在未提交的 `results/raw/`；本仓库未绑定 Obsidian，因此未执行 Obsidian 写回。
