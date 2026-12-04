---
type: results-report
date: 2026-12-04
experiment_line: EfficientSAM2-V3
round: 3
purpose: causal-access-prediction-and-cache-simulation
status: complete
source_artifacts:
  - phase_d/analysis-report.md
  - phase_d/stats-appendix.md
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - V3-MVP02 frozen D3 quality FAIL
  - V3_MVP03_C_QUEST.md
---

# EfficientSAM2 V3 / Round 3 / 访问预测与缓存仿真 / 2026-12-04

## 1. Executive Summary

Phase D 完成 F7–F17、L1–L3 的独立 O1/Q2 Trace、198 行严格因果预测、99 行层间诊断和 1584 行缓存仿真。所有正确性门通过，Active Set 未被 Resident/Prefetched 改变，F7 冷启动计入 Miss 和成本。

跨帧时间局部性很强：热启动 Q2-T0/T1 的 Recall@128 为 0.992448/0.989062，O1-T0/T1 为 0.983333/0.970052。目标层早期 `norm2(layer_input)` 对实际 Q2 的 Recall 为 0.967330，具有结构提前量；完成 Self-Attention 后的完美控制没有提前量。

但缓存的净逻辑收益不成立：128 容量下，预取的小幅命中提升伴随更多总准备事件；192 容量下，Q2 的各 Prefetch 模式与无预取完全相同。每帧仍需完整 Repack 128 Blocks。因此 H5 获得同视频支持，H6 未获得净准备量支持；不据此实现真实 Prefetch，也不进入 Phase E。

## 2. Experiment Identity and Decision Context

Phase C 的 QUEST 数学机制有研究价值，但完整 Selector 成本全部超过预算。本阶段不再评价 Selector 在线速度，而是独立回答访问需求是否可预测、驻留是否减少逻辑数据准备。低成本 Trace 固定为 Q2_B2r64_Q64，不采用增量很小且总体更贵的 Q3。

D3 `[256,128,128,128]` 仅为探索性基线，MVP02 分割质量 **FAIL** 不变。本阶段没有异步线程、真实多级缓存、Vulkan/新 Kernel、V2 Storage、移动端部署或训练。

## 3. Setup and Evaluation Protocol

- 33 个 Trace Case 覆盖 F7–F17 × L1–L3。F7–F11 补采 O1 Score 与 Q2 集合，F10/F11 补齐 RoPE 后状态；F12–F17 的 Q2 重算结果与 Phase C 逐位一致。
- T0 复用上一帧集合；T1 固定 Score EMA λ=0.8；T2 使用上一帧 Q64 和当前可用 Metadata。预测 t 时不读取 t 的真实 Query 或 Score。
- 层间诊断使用目标层自己的投影与 RoPE，明确检查 Self-Attention、LayerNorm 和实际可用位置。
- 缓存容量固定 128/192，策略固定 C0/C1/C2，Prefetch 有/无作为独立变量；每层独立仿真。
- Active Set 永远为当前真实需求的 128 Blocks；Prefetch 只改变准备状态，不改变计算集合。

## 4. Main Findings

### 4.1 时间预测高精度主要在热启动后成立

| Trace | Predictor | Recall，含 F7 冷启动 | Recall，F8–F17 | 热启动最小值 |
|---|---|---:|---:|---:|
| O1 | T0 | 0.893939 | 0.983333 | 0.929688 |
| O1 | T1 | 0.881866 | 0.970052 | 0.906250 |
| O1 | T2 | 0.762074 | 0.838281 | 0.648438 |
| Q2 | T0 | 0.902225 | 0.992448 | 0.968750 |
| Q2 | T1 | 0.899148 | 0.989062 | 0.968750 |
| Q2 | T2 | 0.902225 | 0.992448 | 0.968750 |

T2 在 Q2 Trace 上与 T0 的全部集合完全相同，因为二者都由同一上一帧 Q2 Score 决定；T2 没有信息增量，只有重算成本。最差热启动 O1-T2 是 F10-L1，Recall 0.648438、45 Miss，不能把平均时间局部性推广到所有层和方法。

### 4.2 早期层输入对 Q2 有效，但相对 O1 仍有目标差距

| Variant | Query Relative L2 | Q64 Score Relative L2 | Q2 Recall@128 | O1 Recall@128 | 提前量 |
|---|---:|---:|---:|---:|---|
| E0_raw_projection | 0.523025 | 0.496123 | 0.935606 | 0.847064 | 目标 Self-Attention 前 |
| E1_norm2_projection | 0.201565 | 0.121632 | 0.967330 | 0.847538 | 目标 Self-Attention 前 |
| E2_self_attention_control | 0.000000 | 0.000000 | 1.000000 | 0.839725 | 零 |

E2 在 33 Case 中的投影前输入全部逐位匹配真实值，验证目标层参数、Self-Attention、LayerNorm 和 RoPE 顺序正确。E1 明显优于省略 LayerNorm 的 E0，但最差 Q2 Recall 仍为 F8-L1 的 0.921875，对 O1 的 Recall 仅 0.847538；没有实测延迟或可重叠时长。

### 4.3 高驻留命中没有转化为更少的新增准备量

| Trace | 容量 | 策略 | Prefetch | Hit Rate | Miss Blocks | New Prepare Events |
|---|---:|---|---|---:|---:|---:|
| Q2 | 128 | C1 | 无 | 0.899384 | 12.878788 | 12.878788 |
| Q2 | 128 | C1 | T0 | 0.902225 | 12.515152 | 13.272727 |
| Q2 | 128 | C1 | T1 | 0.897017 | 13.181818 | 15.393939 |
| Q2 | 128 | C2 | 无 | 0.900331 | 12.757576 | 12.757576 |
| Q2 | 128 | C2 | T0 | 0.902225 | 12.515152 | 13.303030 |
| Q2 | 192 | C1/C2 | 无/T0/T1/T2 | 0.905540 | 12.090909 | 12.090909 |
| O1 | 128 | C1 | 无 | 0.886600 | 14.515152 | 14.515152 |
| O1 | 128 | C1 | T0 | 0.893939 | 13.575758 | 15.181818 |
| O1 | 128 | C1 | T2 | 0.777225 | 28.515152 | 64.393939 |
| O1 | 192 | C1/C2 | 无/T0/T1 | 0.901989 | 12.545455 | 12.545455 |
| O1 | 192 | C1/C2 | T2 | 0.905303 | 12.121212 | 14.030303 |

128 容量下，T0 虽减少当前 Miss，却把更多非需求 Block 纳入准备，事件总量反而增加；T1 没有改善 Q2-C1。192 容量提供足够空余后，Q2 的所有预取模式与无预取相同。C0 的无预取每帧 Miss 128；有预取只移动准备时点，平均总准备事件不低于 128，不能据此宣称加速。

### 4.4 Repack 和复用距离保留系统边界

每帧紧凑 Repack 固定 128 Blocks，原始 64 维 Memory 为 524,288 bytes，逐层投影后 K/V 为 4,194,304 bytes。逻辑字节不等于 DRAM 流量；即使命中率很高，也未证明可以省略 Repack 或获得异步收益。

Q2 的有限复用距离中位数在三层均为 0，均值分别为 1.018125/0.100939/0.300469，但最大值为 134/129/128。时间局部性与长尾同时存在。

## 5. Statistical Validation

时间预测每 Trace/Predictor 含冷启动 n=33、热启动 n=30；层间每 Variant n=33；缓存每配置 n=33。所有结果为描述统计，没有推断统计或跨视频泛化。完整均值、样本 SD、分位数和最差 Case 保存在 `results/summary/phase_d_*.csv`。

四个验证 JSON 均为 PASS：33 个 Trace 完整、198 个预测无未来信息、99 个层间结果控制正确、1584 个缓存行满足容量与 Active Set 契约。按当前交付要求不新增 Phase D 图件。

## 6. Failure Cases / Negative Results / Limitations

1. F7 空预测产生 128 Miss，热启动高 Recall 不能隐藏冷启动成本。
2. T2 对 Q2 与 T0 完全等集合，不具备额外信息价值；对 O1 的热启动最差仅 0.648438。
3. E1 有结构提前量但未测量实际时间；E2 的完美结果没有提前量。
4. 128 容量下预取增加总准备事件；192 容量下 Q2 预取无增量。
5. 每帧仍需完整 Repack，逻辑字节不是 DRAM 流量。
6. 仅单视频固定序列，没有跨视频、独立种子或硬件 Cache 证据。
7. 未执行真实异步 Prefetch、移动端部署、训练或 Phase E；D3 质量 FAIL 不变。

## 7. What Changed Our Belief

- **H5 获得同视频支持**：Q2/O1 的历史集合具有高热启动可预测性，目标层早期输入也能近似 Q2。
- **T1 不优于简单 T0**：固定 EMA 没有带来集合增量，不支持增加复杂度。
- **H6 未获得净逻辑收益支持**：驻留命中很高，但预取冗余和完整 Repack 抵消直接系统收益推断。
- **总体停止条件满足**：Phase C 成本 FAIL 与 Phase D 净准备量无收益同时存在，应暂停而非继续实现系统。

## 8. Next Actions

1. 汇总 H1–H6 的最终证据、失败原因和局限，保留所有负面结果。
2. 重跑全部数学与缓存契约测试、Phase A 一致性和 Phase D 验证门。
3. 独立提交并回读远程 SHA，然后暂停审核。
4. 若未来重新开启，最小验证应先针对“避免完整 Repack 且能真实重叠”的单层原型；当前不执行该原型或 Phase E。

## 9. Artifact and Reproducibility Index

- 主脚本：`src/phase_d_access.py`、`src/phase_d_cache.py`、`src/phase_d_layers.py`；汇总：`src/analyze_phase_d.py`。
- 验证：`results/correctness/phase_d_access_validation.json`、`phase_d_cache_validation.json`、`phase_d_layer_validation.json`、`phase_d_validation.json`。
- 严格分析：`reports/phase_d/`；复现命令见 `REPRODUCTION.md`。
- 大型 Trace 与预测集合位于未提交的 `results/raw/`；本仓库未绑定 Obsidian，因此未执行 Obsidian 写回。
