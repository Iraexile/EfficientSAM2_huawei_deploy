---
type: results-report
date: 2026-12-04
experiment_line: v3-layer-sensitivity
round: 3
purpose: single-layer-causal-intervention
status: complete
source_artifacts:
  - ../results/sensitivity/analysis-report.md
  - ../results/sensitivity/stats-appendix.md
  - ../results/sensitivity/figure-catalog.md
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - ../results/sensitivity/intervention_summary.csv
---

# V3 Layer Sensitivity / Round 3 / Layer Intervention / 2026-12-04

## 1. Executive Summary

Phase C 完成了 F7/F14 的 8 个单层因果干预，固定 Top-K、O1、4×4 Block 和实际 B50 裁剪。每个 Case 只将一层的条件帧预算从 256 降为 128，其余三层保持 256；每次运行从相同初始 Prompt 独立开始。普通 E0 与详细插桩 E0 的最终 Logits/Mask 和共同中间特征逐位一致，全部控制门槛通过。

**在当前真实 B50 干预下，L0 对最终 Memory Attention、Mask Logits 和二值 Mask 的下游影响在两帧中都最大。**F7 Only-L0 的 IoU/Dice/Boundary F1 为 0.889379/0.941451/0.596849；F14 降为 0.699593/0.823248/0.337419。L2/L3 的对应 Mask 一致性接近 1，L1 则呈帧依赖的中间响应。

F14 与 F7 的 L0 局部 CA Relative L2 几乎相同（0.274010 对 0.271112），最终 Memory Attention 误差也接近（0.214544 对 0.208234），但 F14 Logits Relative L2 为 0.688789，是 F7 0.071825 的 9.59 倍。这直接表明：**仅用局部或最终特征误差范数不能预测 Mask 恶化，Decoder／当前状态对误差方向的响应不可忽略。**

这些结果支持把“保护 L0”作为审核后的等预算闭环假设，但不证明保护 L0 必然改善跨帧质量，也不回答等幅误差下的层间传播系数。C4 未执行，Phase D 未授权、未执行，没有 Profiling 或加速结论。

## 2. Experiment Identity and Decision Context

Phase B 发现 L0 的高条件帧依赖和 Mass Loss 伴随较大的局部 Attention 误差，但冻结 Trace 无法判断后续网络是否放大或吸收这些误差。Phase C 因此区分三个问题：

1. 单层真实裁剪是否改变后续层与最终 Memory Attention；
2. 改变是否到达 Mask Decoder Logits 与二值 Mask；
3. 相似的局部／特征误差是否在不同帧产生不同 Mask 响应。

本阶段不是 GT 分割质量评估，也不是跨帧预算闭环。所有 IoU、Dice 和 Boundary F1 都是相对 E0 的一致性。

## 3. Setup and Evaluation Protocol

| 配置 | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| E0 | 256 | 256 | 256 | 256 |
| Only-L0 | 128 | 256 | 256 | 256 |
| Only-L1 | 256 | 128 | 256 | 256 |
| Only-L2 | 256 | 256 | 128 | 256 |
| Only-L3 | 256 | 256 | 256 | 128 |

- 选择器：原始 Top-K SMR、O1、固定 4×4 Block；B50=128。
- 目标帧：F7、F14；每帧四个单层干预，共 8 个。
- 每次从相同初始 Prompt 重新传播，干预之间不共享候选状态。
- 目标层之后按候选自身真实状态继续计算，不以 E0 中间特征替换后续网络。
- 记录 CA、Residual、FFN、后续层、最终 Memory Attention、Mask Logits 和 Mask 指标。
- F7/F14 实际 Nk 分别为 7192/7220；每次目标帧有 4 个预算事件，仅目标层执行 1 次 O1。
- 没有 GT、独立视频重复、显著性检验、跨帧候选闭环或性能测量。

## 4. Control Validation

普通 forward hooks E0 与详细插桩 E0 均与既有 P0 Top-K 参考一致；两者 F0–F14 最终 Logits/Mask 逐位一致，F7/F14 的 26 个共同中间张量也逐位一致。因此详细插桩本身没有改变参考输出。

8/8 候选均满足：

- 干预层之前的全部已记录共同特征逐位一致；
- 条件 Memory 前后逐位一致；
- 4 个预算事件、1 个 O1 事件，且 O1 位于目标层；
- 指标有限，无空 Mask 或新增完全目标丢失。

候选的 `p0_final_masks_bitwise=false` 是干预生效后的预期现象，不是控制失败。机器可读证据见 `control_checks.json`、`selection_events.json`、`validation.json` 和 `strict_c_validation.json`。

## 5. Main Findings

### 5.1 实际 B50 下 L0 的 Mask 干预敏感性最高

| 帧 | 层 | 局部 CA Relative L2 | 最终 MA Relative L2 | Logits Relative L2 | IoU | Dice | Boundary F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F7 | L0 | 0.271112 | 0.208234 | 0.071825 | 0.889379 | 0.941451 | 0.596849 |
| F7 | L1 | 0.076741 | 0.054874 | 0.059007 | 0.922490 | 0.959683 | 0.763355 |
| F7 | L2 | 0.035685 | 0.011494 | 0.002066 | 0.991969 | 0.995968 | 0.989842 |
| F7 | L3 | 0.058804 | 0.015120 | 0.003119 | 0.998455 | 0.999227 | 0.999604 |
| F14 | L0 | 0.274010 | 0.214544 | 0.688789 | 0.699593 | 0.823248 | 0.337419 |
| F14 | L1 | 0.053666 | 0.035450 | 0.042643 | 0.988145 | 0.994037 | 0.980026 |
| F14 | L2 | 0.020605 | 0.007985 | 0.009611 | 0.997476 | 0.998736 | 0.999517 |
| F14 | L3 | 0.050038 | 0.012807 | 0.003047 | 0.999130 | 0.999565 | 0.999517 |

L0 在两帧均具有最大局部 CA、最终 MA 和 Logits 误差，并具有最低 Mask 一致性。这把 Phase B 的“L0 局部误差最大”推进为当前实际干预下的下游因果证据。

但 F7 L1 的 IoU 仍为 0.922490，明显低于 L2/L3；因此不能简化为“只有 L0 重要”。

### 5.2 L0 误差穿过后续层，而不是立即衰减

F7 Only-L0 的 L0/L1/L2/L3 输出 Relative L2 分别为 0.217729、0.206630、0.177785、0.182271，最终 MA 为 0.208234。F14 分别为 0.221469、0.211969、0.179397、0.178877，最终 MA 为 0.214544。

C01 显示 Only-L0 行在全部后续列保持较大误差；Only-L1/L2/L3 行整体低一个量级以上。该现象支持 L0 实际扰动持续存在，但不同阶段的 Relative L2 分母不同，不能把每个数值当作统一尺度的能量保留率。

### 5.3 F14 暴露 Decoder／状态依赖响应

L0 的 F14/F7 比值为：局部 CA 1.0107、最终 MA 1.0303、Logits 9.5899。F14 的 Logits/MA Relative L2 比值为 3.2105，而 F7 为 0.3449。

这些比值不是通用传播系数，却足以反对“相近特征误差必然产生相近 Mask Logits 误差”的简单解释。当前状态、Decoder 非线性和误差方向共同决定最终响应；C2 没有分离这些因素。

### 5.4 Mask 面积方向与边界退化

F7 L0 候选面积为 21740，E0 为 19388，增加 2352；F14 L0 候选为 20132，E0 为 24122，减少 3990。面积变化方向随帧改变，不支持统一的“裁剪总是扩张/收缩 Mask”叙事。

八个候选都未出现空 Mask 或新增完全目标丢失，但 F14 L0 的 Boundary F1 仅 0.337419，说明“目标仍存在”远不等于边界或区域一致性可接受。

## 6. Figure-by-Figure Interpretation

### C01 Layer-to-Layer Error Propagation Matrix

- **观察**：Only-L0 在 L0–L3 输出和最终 MA 上均保持较大误差；其他层干预影响更局部且幅度较小。
- **支持解释**：L0 实际 B50 扰动可传播到完整 Memory Attention 输出。
- **边界**：每格只有一次运行，灰色零表示干预前逐位一致；不是传播矩阵的统计估计。

### C02 Intervention Layer–Mask Agreement

- **观察**：两帧 L0 的 IoU、Dice、Boundary F1 均最低，F14 最严重。
- **支持解释**：L0 的下游扰动确实到达二值 Mask，而不只停留在特征空间。
- **边界**：参考为 E0；高一致性不是 GT 准确率，也不证明闭环门槛。

### C03 Intermediate Feature Error Trajectories

- **观察**：L0 轨迹在后续阶段维持较高水平；F14 Only-L0 从最终 MA 到 Logits 明显上升，其他干预未出现同等放大。
- **支持解释**：最终 Mask 响应包含 Decoder／当前状态的额外作用。
- **边界**：阶段参考范数不同，轨迹不是等幅方向注入、Jacobian 或独立贡献分解。

## 7. Failure Cases / Negative Results / Limitations

- “局部 Relative L2 或最终 MA 范数可单独预测 Mask 恶化”被 F14/F7 L0 对比反对。
- “只需关注 L0，L1 可忽略”未获支持，F7 L1 仍有明显 Mask 偏离。
- “误差随层单调衰减”不成立，Self-Attention、FFN 与后续 CA 可改变误差范数。
- 两帧来自同一视频，每层仅一次运行，不能估计跨视频分布或显著性。
- 当前干预使用真实 B50 产生的不同局部误差幅度和方向，不能回答等幅传播敏感性。
- C4 未执行；若需主张相同局部误差下的层间传播差异，必须先补充预先规定幅度的真实方向注入，并保留方向特定限制。
- 每次运行虽从同一初始 Prompt 独立开始，但不是 Phase D 跨帧候选 Memory/FIFO 闭环；不能推断后续恢复或持续目标丢失。
- 没有 Phase D、GT、Profiling、Kernel 或移动端结果。

## 8. What Changed Our Belief

项目信念从“L0 局部 Attention 误差最大，因此它可能重要”推进为：**在 F7/F14 的真实 B50 单层干预中，L0 确实造成最大下游特征和 Mask 偏离。**同时，F14 的异常响应使机制模型从单纯“逐层误差传播”修正为“局部误差、后续层、当前状态与 Decoder 方向响应共同作用”。

因此，保护 L0 值得作为下一阶段等预算对照的候选假设，但尚不是已验证的质量改善方案。

## 9. Next Actions and Stop Condition

本轮停在 A/B/C 审核点，不自动执行新实验。审核时可分别判断：

1. 是否需要 C4 等幅真实方向注入，以分离局部幅度与传播敏感性；
2. 是否授权 Phase D 的 Top-K O1 B75 诊断；
3. 是否授权 640 Blocks 的 `[160,160,160,160]` 与 `[256,128,128,128]` 等预算闭环对照。

以上均未在本轮执行。不得由当前结果直接开发 SVD/QUEST Selector、训练、V2 Storage、Router、Cache、Kernel 或移动端方案。

## 10. Artifact and Reproducibility Index

- 严格分析包：`results/sensitivity/analysis-report.md`、`stats-appendix.md`、`figure-catalog.md`。
- 数值表：`propagation_metrics.csv`、`intervention_summary.csv`、`strict_c_*.csv/json`。
- 控制：`control_checks.json`、`selection_events.json`、`validation.json`。
- 图：`figures/C01_*.png` 至 `figures/C03_*.png`，并有 PDF/SVG；本地 TIFF 和大型逐层 Tensor 不上传。
- 执行：`run_phase_c.py`、`src/trace.py`；分析：`analyze_phase_c.py`；QA：`qa_figures.py`、`figures/qa/`。

**Phase D 未授权、未执行；本轮没有加速结论。下一步是提交 A/B/C 并暂停审核。**
