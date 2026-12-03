---
type: results-report
date: 2026-12-03
experiment_line: structured-memory
round: 3
purpose: v3d-profiling-gate-decision
status: skipped-by-prespecified-quality-gate
source_artifacts:
  - results/analysis/analysis-report.md
  - results/analysis/stats-appendix.md
  - results/quality/closed_loop_summary.csv
linked_experiments:
  - EXPERIMENT_PROTOCOL.md
linked_results:
  - reports/V3C_CLOSED_LOOP_REPORT.md
---

# V3-D PC Profiling

**状态：NOT EXECUTED / SKIPPED BY PRESPECIFIED QUALITY GATE**

## 1. 停止原因

Phase D 没有执行。Phase C 的三条 B50 候选均未达到协议预设的 F7–F17 Mean IoU≥0.98、Min IoU≥0.90 质量门槛：

| 候选 | F7–F17 Mean IoU | F7–F17 Min IoU | 质量门槛 |
|---|---:|---:|---|
| Top-K S1 B50 | 0.878867 | 0.747258 | FAIL |
| Top-K O1 B50 | 0.878100 | 0.716564 | FAIL |
| MTP S1 B50 | 0.882636 | 0.761677 | FAIL |

因此没有质量合格候选可进入正式 Profiling。对失败候选进行速度测量不能改变本轮质量判定，也不能支撑部署或加速结论。

## 2. 未执行范围

以下项目均为 NOT EXECUTED：

- Selector、Gather、Projection、SDPA 的分层正式计时。
- CPU wall time 与 CUDA Event GPU time 的正式对照。
- 预热、正式重复采样、ABBA 配对、时间序列和漂移统计。
- Attention-only、Joint Pipeline、Full Memory Attention、Video E2E Speedup。
- 峰值显存、实际 GFLOP/s、Quality–Latency Pareto。
- 协议图 10–14；未生成性能占位图或虚构性能表。

## 3. 数据使用边界

Phase C NPZ 中的 `wall_time_s_quality_only_not_profiling` 只是质量运行记录。它没有正式预热、CUDA Events、ABBA 或重复采样，不得被解释为 Attention Latency、端到端加速比或 Selector/Gather 净收益。

Phase B 的 FLOPs 与逻辑字节仅是理论计算规模；Phase D 未执行意味着 H6 仍未验证。不能宣称 Selector 与 Gather 开销能够被计算节省覆盖，也不能把 PC 结果外推到移动 CPU/NPU。

## 4. 决策与重新进入条件

本轮不创建独立 V3-D 代码或性能结果提交，停止决策随最终 V3-E 归档。只有后续独立实验先出现满足相同质量门槛的候选，才可按协议重新申请 Phase D；届时必须包含实际 Selector、Gather 和 Attention 的联合成本，O1/O2 的完整 Attention 评分成本不得被忽略。

当前下一步不是 Profiling，而是最终报告所建议的单条 Top-K O1 B75 闭环诊断；该建议未在本轮执行。
