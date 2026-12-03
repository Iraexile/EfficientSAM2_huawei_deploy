---
type: results-report
date: 2026-12-03
experiment_line: structured-memory
round: 3
purpose: v3c-closed-loop-quality
status: complete
source_artifacts:
  - results/analysis/analysis-report.md
  - results/analysis/stats-appendix.md
  - results/analysis/figure-catalog.md
linked_experiments:
  - EXPERIMENT_PROTOCOL.md
linked_results:
  - results/quality/per_frame_quality.csv
  - results/quality/feedback_metrics.csv
  - results/quality/closed_loop_summary.csv
---

# V3-C Closed-loop Quality Validation

## 1. Executive Summary

Phase C 的实验执行和控制检查通过，但三条 B50 候选全部未通过预设闭环质量门槛。Top-K S1、Top-K O1、MTP S1 在 Selector 实际启用的 F7–F17 上，Mean IoU 分别为 0.878867、0.878100、0.882636，Min IoU 分别为 0.747258、0.716564、0.761677；门槛要求 Mean IoU≥0.98 且 Min IoU≥0.90。

三条候选的最差帧均为 Frame 14，且从 F7 到 F17 的 11/11 帧都低于 0.98。后段虽然从最低点回升，但没有一条在视频结束前恢复到门槛。失败形态不是目标完全消失：三条候选均无新增空 Mask 或持续目标丢失；主要问题是 Mask、Logits、Attention、Memory Encoder 输出及后续 SMR 集合的持续漂移。

因此正式 Phase D Profiling 按预设质量门槛停止，不生成加速结论。这里的 IoU/Dice 均是相对同策略 E0 的一致性，不是真实 GT 分割准确率。

## 2. Experiment Identity and Decision Context

本报告对应 V3-MVP01 的 Phase C。Phase B 已显示 O1/O2 能在冻结重放中降低 Attention 输出误差，但 S1 的平均误差高于随机；仍待回答的是，这些离线差异在允许后续状态自然变化的在线闭环中是否会放大，以及是否值得进入性能测量。

最小闭环仅包含协议允许的 Top-K S1 B50、MTP S1 B50，以及一个 Top-K O1 B50 诊断。后者用于判断“更准确的候选状态在线评分是否足以保持闭环”，不是低成本部署候选。所有结论属于 `structured-memory` 第 3 轮；本仓库未绑定 Obsidian，因此未进行 Obsidian 写回。

## 3. Setup and Evaluation Protocol

- 数据与模型：bedroom18 共 18 帧，SAM2.1 Hiera Tiny，原始 Prompt、预处理、权重及 FP32 PC 路径保持不变。
- 六条运行：`full_G0`、`topk_E0_B100`、`topk_S1_B50`、`topk_O1_B50`、`mtp_E0_B100`、`mtp_S1_B50`。
- Selector 仅从 Frame 7 启用；F0–F6 保持原始推理。三条候选各有 44 个 Selector 事件，即 11 帧 × 4 层。
- B50 选择 128 个固定 4×4 Block，共 2048 个条件帧 Token；真实 Gather 后的 K/V 缩短，不使用 Padding 回填。
- 主参考为相同 SMR 策略的 E0；G0 Full 为辅助参考。Top-K/MTP E0 在 F7–F17 相对 G0 的 Mean IoU 分别为 0.978717/0.984315。
- 二值化为 Logits>0；Boundary F1 容差为 2 像素；IoU/Dice 双空为 1、仅一空为 0。
- 主判定仅使用 F7–F17，全视频 F0–F17 结果另列，避免未启用 Selector 的前七帧稀释损失。
- O1 每次先基于候选自身当前 q/k/v 做完整 Attention probe，再真实 Gather 和紧凑重放；44 次 probe 和在线 Block ID 均已保存，未读取 P0 后续状态。
- 无 GT，因此 Ground-truth J、Boundary F、J&F 均为 N/A。

## 4. Main Findings

### 4.1 三条候选均未达到质量门槛

| 候选 | 全视频 Mean IoU | F7–F17 Mean IoU | Median IoU | P10 IoU | Min IoU | Mean Dice | Mean Logits L2 | Mean Boundary F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Top-K S1 B50 | 0.925974 | 0.878867 | 0.900216 | 0.773854 | 0.747258 | 0.934027 | 0.401862 | 0.635702 |
| Top-K O1 B50 | 0.925505 | 0.878100 | 0.930473 | 0.737993 | 0.716564 | 0.932705 | 0.306647 | 0.659796 |
| MTP S1 B50 | 0.928277 | 0.882636 | 0.900322 | 0.782756 | 0.761677 | 0.936239 | 0.361728 | 0.632502 |

全视频 Mean IoU 约为 0.926–0.928，但启用区间均值只有约 0.878–0.883，说明只报告全视频会掩盖实际损失。即使允许额外完整 Attention 的 O1 诊断，也没有达到质量门槛；这削弱了“仅靠当前 Attention Mass 评分即可在 B50 保持闭环”的设想。

### 4.2 Frame 14 是共同最差帧，但没有持续目标丢失

Top-K S1、Top-K O1、MTP S1 的 Frame 14 IoU 分别为 0.747258、0.716564、0.761677。对应 Frame 13→14→15 的 IoU 分别为 0.900216→0.747258→0.773854、0.930473→0.716564→0.737993、0.900322→0.761677→0.782756。

三条候选的新增目标丢失计数均为零，持续目标丢失均为 False。结果不能描述为“目标被完全丢失”，而应描述为“显著且持续的参考一致性退化”。

### 4.3 反馈误差跨状态传播

| 候选 | Attention Relative L2 均值 | Memory Relative L2 逐帧范围 | 生成 SMR Mask Jaccard 均值 | Jaccard 最小值 |
|---|---:|---:|---:|---:|
| Top-K S1 B50 | 0.435536 | 0.113267–0.173548 | 0.692484 | 0.392491 |
| Top-K O1 B50 | 0.170105 | 0.055227–0.130173 | 0.854107 | 0.494505 |
| MTP S1 B50 | 0.361939 | 0.077647–0.164314 | 0.776361 | 0.296875 |

O1 的 Attention 与 Memory 漂移低于两条 S1，但最终 Mask IoU 并未优于 S1，且最差帧更低。这说明当前冻结重放的局部误差指标不能单独代表闭环质量，反馈路径必须纳入筛选。

## 5. Statistical Validation

Phase C 每条候选只有一个确定性在线运行；11 个启用帧和 4 个层来自同一视频轨迹，不是独立视频或独立重复实验。本阶段只报告描述性均值、分位数、最小值、逐帧轨迹和胜出／失败状态，不计算 p 值或跨视频置信区间，也不宣称统计非劣性。

质量门槛是预设的探索性筛选规则，不是产品指标。三条候选同时违反 Mean 与 Min 两个条件，因此失败判定不依赖事后阈值或异常样本删除。控制侧，G0/E0 与 P0 最终 Mask 逐位一致；两个 E0 的 64 项生成 FIFO、44 项消费 FIFO 均逐位一致；所有条件 Memory 前后不变。完整定义见 `results/analysis/stats-appendix.md`。

## 6. Figure-by-Figure Interpretation

### C01 Budget–Mask IoU

![C01](../figures/C01_budget_mask_iou.png)

- **目的：** 将实际执行预算与 Mean/Min IoU 门槛放在同一视图中。
- **观察：** 三条 B50 候选的 Mean 点均低于 0.98，Min 点均低于 0.90；B100 E0 为一致性控制。
- **支持：** 当前实际运行的 B50 点全部失败；图中没有 B25/B75 闭环数据，因此不插值成完整曲线。
- **决策：** 不基于推测的预算曲线选择性能候选，也不擅自增加闭环组合。

### C02 逐帧一致性与误差累积

![C02](../figures/C02_per_frame_quality_and_accumulation.png)

- **目的：** 区分启用前后的输出，并观察 Frame 14 前后的误差轨迹。
- **观察：** F0–F6 保持一致；F7 起立即下降，三条曲线均在 F14 达到最低点，随后仅部分回升。
- **支持：** 质量损失贯穿整个启用区间，不能由单一异常帧解释；累计 Logits 误差在后段继续处于高水平。
- **决策：** 以 F7–F17 而非全视频作为门槛区间，并将“无恢复”纳入停止依据。

### C03 反馈与 FIFO 漂移

![C03](../figures/C03_feedback_and_fifo_drift.png)

- **目的：** 检查 Attention、Memory Encoder 和新生成 SMR Mask 是否共同偏离参考轨迹。
- **观察：** 三条候选都有非零 Attention/Memory 漂移，生成 SMR Mask 与参考集合的 Jaccard 也持续低于 1。
- **支持：** 闭环误差会进入后续状态；冻结重放不能替代在线闭环。该图是附加诊断，不是时间局部性或缓存收益证据。
- **决策：** 后续若继续，应先研究 Query/state-aware 选择与反馈稳定性，而不是直接扩大存储系统或 Router。

### C04 最差帧与对应 Block Selection

![C04](../figures/C04_worst_frames_and_selections.png)

- **目的：** 保留三条候选共同最差帧的原图、E0 Mask、候选 Mask 和真实 Block 集合。
- **观察：** 三行均为 Frame 14，Selection 面板标出的 IoU 与汇总表一致；S1 使用静态集合，O1 使用候选状态在线 L0 集合。
- **支持：** 最差帧及其选择可以回溯到具体运行；可视化用于定位，不构成真实 GT 质量判断。
- **决策：** 保留 Frame 14 作为后续唯一 B75 诊断的重点检查帧，但不围绕该帧调参或删除其他失败帧。

## 7. Failure Cases / Negative Results / Limitations

- 两条低成本 S1 和一条 O1 诊断全部失败，是本轮正式负面结果；不得以全视频均值替代启用区间判定。
- O1 需要完整 Attention probe，不能作为无成本 Selector；其结果也不证明其他预算、粒度或组合 Oracle 必然失败。
- 三条候选都没有新增空 Mask，因此“无持续目标丢失”这一项通过，但不能抵消 Mean/Min IoU 失败。
- 只有一个 18 帧视频、一个条件帧和每条候选一次确定性运行；不能外推到其他场景、模型或移动设备。
- 无 GT，所有 Mask/Boundary 指标只表示相对参考的一致性。
- 质量运行中的 wall time 没有预热、CUDA Events、ABBA 和正式重复采样，不能作为 Profiling 或加速数据。

## 8. What Changed Our Belief

- 从“Oracle 离线误差更低可能足以进入性能阶段”调整为“B50 在线闭环仍明显失效，局部 Attention 误差不是充分质量保证”。
- 从“Frame 14 可能是孤立异常”调整为“Frame 14 是共同最低点，但失败从 F7 持续至 F17”。
- 从“没有目标丢失即可继续”调整为“无目标丢失仅是必要条件之一，Mean/Min 一致性仍必须同时满足”。
- O1 的诊断价值体现在证伪当前 B50 闭环，而不是提供一个可部署的加速方案。

## 9. Next Actions

1. 按预设规则跳过 Phase D，不测量或宣称失败候选的净加速。
2. 不运行 S1 B25，不扩展 88 组相邻帧实验，不启动 V2 Storage、Working Set、Router 或 Kernel 工作。
3. 若后续获得单独授权，只增加 Top-K O1 B75 一条闭环诊断，以区分“B50 预算不足”与“当前固定 Block 路线本身不足”。本轮不执行该建议。
4. 若 B75 仍失败，停止当前固定 Block 路线；若通过，才研究低成本 Query/state-aware 近似及后续性能测量。

## 10. Artifact and Reproducibility Index

- 执行与分析：`run_phase_c.py`、`src/runtime.py`、`analyze_phase_c.py`。
- 逐帧与反馈：`results/quality/per_frame_quality.csv`、`results/quality/feedback_metrics.csv`。
- 汇总与控制：`results/quality/closed_loop_summary.csv`、`results/quality/run_summaries.json`、`results/quality/control_checks.json`、`validation_summary.json`。
- 在线选择：各候选目录下的 `selection_events.json`；大型 Mask/Logits NPZ 仅保留本地。
- 严格分析：`results/analysis/analysis-report.md`、`results/analysis/stats-appendix.md`、`results/analysis/figure-catalog.md`。
- 图形：C01–C04 的 PNG/PDF/SVG，目录为 `figures/`。
- 复现入口：`REPRODUCTION.md`。日志、NPZ 和大 Tensor 不进入公开归档。
