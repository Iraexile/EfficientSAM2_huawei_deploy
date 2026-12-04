---
type: results-report
date: 2026-12-04
experiment_line: v3-layer-sensitivity
round: 4
purpose: layer-aware-equal-budget-closed-loop
status: complete
execution_status: pass
quality_gate: all_candidates_failed
source_artifacts:
  - ../results/closed_loop/analysis-report.md
  - ../results/closed_loop/stats-appendix.md
  - ../results/closed_loop/figure-catalog.md
linked_results:
  - ../results/closed_loop/strict_d_closed_loop_summary.csv
  - ../results/closed_loop/strict_d_per_frame_quality.csv
  - ../results/closed_loop/strict_d_layer_metrics.csv
  - ../results/closed_loop/paired_comparison.json
---

# V3-MVP02 Phase D：Layer-aware Budget 闭环验证

## 1. Executive Summary

Phase D 只执行了本次明确授权的三条候选：`[192,192,192,192]`、`[160,160,160,160]` 和 `[256,128,128,128]`。固定 Top-K SMR、O1、4×4 Block、bedroom18 和 18 帧；D0 复用 E0 全预算参考。执行与正确性验证为 PASS，但这不代表质量通过。

**三条候选均未达到原定质量门槛。**D1 Uniform-B75、D2 Uniform-B62.5、D3 Protect-L0 的 F7–F17 Mean IoU 分别为 0.940519、0.880534、0.947803，Min IoU 分别为 0.692722、0.702824、0.694780；门槛为 Mean IoU≥0.98、Min IoU≥0.90，且不得出现持续至少 2 帧的新增目标丢失。

等预算 D3−D2 配对显示，保护 L0 带来平均质量改善并降低 Logits、Memory Encoder、Memory Attention 和 FIFO 漂移：Mean IoU 增加 0.067269，9/11 帧优于统一预算，F15 最大改善 0.255555。但 Min IoU 反而下降 0.008044，F14 从 0.702824 降为 0.694780，D3 仍未合格。

因此，本阶段获得的是**“逐层分配有平均收益但质量门槛失败”的负向质量结论**，不是可交付的 Oracle 质量参考，更不是低成本 Selector 或加速结论。没有执行 C4、Profiling、SVD/QUEST Selector、V2 Storage、Router、Cache、Kernel 或移动端实验。

## 2. Experiment Identity and Decision Context

Phase B/C 支持“L0 对条件帧依赖和真实干预敏感性较高”，但冻结 Replay 与单帧干预不能回答跨帧等预算闭环是否改善质量。Phase D 因此只检验：

1. B75 统一预算能否达到预设 Mask 一致性门槛；
2. 在相同 640 Blocks 总条件预算下，保护 L0 是否优于四层统一 B62.5；
3. 候选误差是否进入 Memory、FIFO 和后续帧，并在误差后恢复。

所有 Mask 指标都是相对 E0 的一致性，不是 GT 分割准确率。单视频逐帧配对是描述性证据，不是独立视频统计检验。

## 3. Setup and Evaluation Protocol

| 配置 | L0 | L1 | L2 | L3 | 总条件 Blocks | 每帧条件 Tokens | O1 probes |
|---|---:|---:|---:|---:|---:|---:|---:|
| D0 / E0 | 256 | 256 | 256 | 256 | 1024 | 16384 | 0 |
| D1 Uniform-B75 | 192 | 192 | 192 | 192 | 768 | 12288 | 44 |
| D2 Uniform-B62.5 | 160 | 160 | 160 | 160 | 640 | 10240 | 44 |
| D3 Protect-L0 | 256 | 128 | 128 | 128 | 640 | 10240 | 33 |

- 原始 Top-K SMR；O1 使用候选自身当前状态的完整 Attention 作为选择 Oracle。
- 4×4 Block，每个 Block 16 个条件 Token；四层顺序执行并保留候选自身后续状态。
- 每个候选覆盖 18 帧、44 个条件预算事件；质量汇总区间为 F7–F17，共 11 帧。
- 256 预算层直接走原始路径，不增加 O1 probe；其局部裁剪误差和 Mass Loss 按定义为零，但仍实测相对 E0 的整体漂移。
- 质量门槛：Mean IoU≥0.98、Min IoU≥0.90、无连续至少 2 帧新增完全目标丢失。
- 不修改 A/B/C 原始结果和 MVP01 归档，不增加第四条预算组合。

## 4. Control and Execution Validation

执行验证全部通过：

- D0 与 P0 的 18 帧最终 Mask、64 项生成 FIFO、44 项消费 FIFO 逐位一致；与 MVP01 E0 的 Mask 和 Logits 也逐位一致。
- D0/D1/D2/D3 的 O1 probe 数分别为 0/44/44/33，事件数与预算配置一致。
- 所有运行均覆盖 18 帧，输出有限，条件 Memory 前后逐位不变。
- D2/D3 每帧跨层条件 Token 都严格为 10240；D3 L0 始终使用原始路径且无额外 probe。
- 严格分析包包含 3 条候选、72 个逐帧行、176 个层行、44 个计算行和 11 个 D2/D3 配对帧。

机器可读证据见 `results/closed_loop/validation.json`、`strict_d_validation.json`、`d0_control_checks.json` 和四个 `selection_events_*.json`。这里的 PASS 只表示执行、控制和数据完整性通过。

## 5. Main Quality Results

| 配置 | Mean IoU | Median IoU | Min IoU | P10 IoU | Mean Dice | Mean Boundary F1 | Mean Logits Rel. L2 | 质量门槛 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 Uniform-B75 | 0.940519 | 0.958020 | 0.692722 | 0.948633 | 0.967410 | 0.851660 | 0.124009 | FAIL |
| D2 Uniform-B62.5 | 0.880534 | 0.937884 | 0.702824 | 0.720034 | 0.933430 | 0.707236 | 0.306597 | FAIL |
| D3 Protect-L0 | 0.947803 | 0.981843 | 0.694780 | 0.919008 | 0.971130 | 0.873886 | 0.101325 | FAIL |

三条候选都没有新增空 Mask 或新增完全目标丢失，因此没有触发“持续目标丢失”这一项；但 Mean 和 Min IoU 均失败，不能据此把整体质量判定为通过。

### 5.1 F14 是共同最差帧，后续恢复不足以合格

| 配置 | F7 | F14 | F15 | F16 | F17 |
|---|---:|---:|---:|---:|---:|
| D1 Uniform-B75 | 0.951509 | 0.692722 | 0.948633 | 0.953342 | 0.956590 |
| D2 Uniform-B62.5 | 0.921611 | 0.702824 | 0.720034 | 0.776307 | 0.834244 |
| D3 Protect-L0 | 0.919008 | 0.694780 | 0.975590 | 0.961561 | 0.956936 |

D1/D2 从 F7 起未恢复到 0.98；D3 在 F8 从 F7 的低于 0.98 状态恢复，但 F14 再次跌落后，F15–F17 虽明显恢复仍未达到 0.98。故 D3 的“缓解反馈漂移”不等于消除持续低 IoU。

## 6. Equal-Budget D3−D2 Pairing

| 指标 | D3−D2 | 解释 |
|---|---:|---|
| Mean IoU | +0.0672692436 | D3 平均 Mask 一致性更高 |
| Min IoU | -0.0080440089 | 最差帧略退化 |
| D3 优于 / 劣于 D2 | 9 / 2 帧 | 不是全帧一致改善 |
| 最大改善 | F15：+0.2555554726 | 反馈后的恢复改善最明显 |
| 最大退化 | F14：-0.0080440089 | 共同最差帧上 D3 更低 |
| Logits Relative L2 平均差 | -0.2052717636 | D3 最终 Logits 漂移更小 |
| Memory Encoder Relative L2 平均差 | -0.0344450379 | D3 编码反馈漂移更小 |
| Memory Attention Relative L2 平均差 | -0.1057617671 | D3 最终注意力漂移更小 |
| FIFO drift 平均差 | -0.0563186019 | D3 的 1−Jaccard 漂移更小 |

这些结果支持“当前等预算配置中，保护 L0 产生平均改善并缓解反馈漂移”。它们不支持“最差帧也改善”“达到非劣质量”或“已经可部署”。

## 7. Layer and Feedback Diagnostics

### 7.1 未裁剪 L0 仍出现相对 E0 的跨帧漂移

D3 L0 没有局部裁剪，局部 CA 误差为零且无额外 O1 probe；但其相对 E0 的整体 CA 漂移在 F8–F17 共 10 帧非零，最大为 0.0329787694（F15），F7 为零。

这直接说明：**“预算 256”只保证该层当前步不裁剪，不保证闭环输出与 E0 一致。**前面层和候选历史状态仍可把偏差传入 L0。

### 7.2 压缩层风险没有消失

D3 的压缩层平均局部 CA Relative L2 为：L1 0.066517、L2 0.025154、L3 0.052897。L1 是三个压缩层中最大者，仍构成质量风险。

不过 D3 同时改变四层预算并保留闭环反馈，不能从这个联合配置隔离 L1 的独立因果贡献，也不能把 F14/F15 的响应完全归因于某一层。

## 8. Compute Accounting Boundary

D2/D3 的实际 Nk 总和逐帧完全相同，均值均为 30894.545455；主路径 QK+PV 均值也都约为 129.5811 GFLOP。二者每帧条件 Token 都严格为 10240，因此这是真正的等条件预算、等主路径理论计算量配对。

含 O1 probe 的总量不同：D2 约 284.9320 GFLOP，D3 约 246.0943 GFLOP，因为 D3 的 L0 不需要 11 次完整 Attention probe。该差异只描述 Oracle 插桩成本，**不是实际系统加速收益**。O1 本身也不是低成本 Selector。

FLOPs 按 NQ=4096、D=256，QK=2·NQ·Nk·D、PV=2·NQ·Nk·D 计算；主路径和 probe 分列于 `strict_d_compute_metrics.csv`。没有 Profiling、wall-time 对比或加速结论。

## 9. Figure-by-Figure Evidence

- D01–D03：逐帧质量、已执行预算点和 D3−D2 等预算配对，直接支撑全部候选失败及平均改善／最差帧退化。
- D04–D05：局部 O1 误差、相对 E0 整体漂移和条件 Mass Loss，区分“当前层未裁剪”与“闭环无漂移”。
- D06–D07：Memory/FIFO 反馈及 F7/F14 真实 Logits、Mask 轮廓和 Block 选择，展示误差到达最终输出与后续状态。
- D08：实际 Nk、主路径与 probe-inclusive 理论 FLOPs，限定计算量解释边界。

八图均完成严格静态、面板对齐、PDF 字号／碰撞和最终尺寸目视检查。详见 `figures/qa/D_qa_summary.json` 和 `D_VISUAL_QA.md`。

## 10. Limitations and Stop Condition

- 仅一个 bedroom18 视频；11 个配对帧不是 11 个独立视频，不给出跨视频显著性、置信区间或普遍化结论。
- 无 GT；IoU、Dice、Boundary F1 都是 E0 一致性。
- 只执行三条授权候选，不搜索更多预算组合，不据此拟合预算—质量曲线。
- 联合闭环不能分离每层的独立贡献；C4 等幅真实方向注入未执行。
- O1 使用完整 Attention，当前结果不构成低成本选择器质量或速度证据。

**Phase D 到此停止并提交审核。没有质量合格候选，没有值得直接进入低成本 Selector 开发的 Oracle 质量参考；不自动增加预算组合或进入下一阶段。**

## 11. Artifact and Reproducibility Index

- 执行：`run_phase_d.py`、`src/closed_loop.py`。
- 分析与图件：`analyze_phase_d.py`、`qa_figures.py`；D01–D08 提供 PNG/PDF/SVG，本地 TIFF 不上传。
- 严格表格：`results/closed_loop/strict_d_*.csv/json`、`paired_comparison.json`。
- 分析说明：`analysis-report.md`、`stats-appendix.md`、`figure-catalog.md`。
- 总复现与门槛：`REPRODUCTION.md`、`validate_all.py`、`validation_summary.json`。
- 独立研究决策：`reports/V3_MVP02_D_RESEARCH_DECISION.md`。
