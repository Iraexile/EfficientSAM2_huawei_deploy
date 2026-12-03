---
type: results-report
date: 2026-12-04
experiment_line: v3-layer-sensitivity
round: 2
purpose: error-attribution
status: active
source_artifacts:
  - ../results/attribution/analysis-report.md
  - ../results/attribution/stats-appendix.md
  - ../results/attribution/figure-catalog.md
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - ../results/attribution/analysis-report.md
---

# V3 Layer Sensitivity / Round 2 / Error Attribution / 2026-12-04

## 1. Executive Summary

本轮复用 24 组冻结动态 Replay，对 Top-K/MTP、F7/F12/F17、L0–L3 的 B50/B75 做数学归因，没有生成新 Trace。最高置信度结果是：**L0 在全部现有 Case 中都更依赖条件帧，其较大局部 Attention 误差首先伴随更高的完整 Softmax Mass Loss；但 L0 的单 Query Attention 并不最分散，Query 需求异质性也不是 L0 独有。**

B50 六 Case 均值下，L0 的全局 Mass Loss 为 0.233385、Pre-projection Relative L2 为 0.282159；L1–L3 分别为 0.086268/0.058422、0.013137/0.025264、0.031849/0.056462。L0 的 Value Difference 不是最大，Output Projection 也不是其误差偏大的原因。B75 保持相同层间趋势，但误差整体下降。

这些结果把下一步决策收敛为已授权的 F7/F14 单层因果干预：检验 L0 局部误差是否真正造成更大的下游 Logits/Mask 变化。它们不支持直接执行 Phase D、宣称保护 L0 必然改善视频质量，或开发 SVD/QUEST Selector。

## 2. Experiment Identity and Decision Context

MVP01 的三条 B50 闭环均未通过质量门槛，且局部 Attention 误差呈明显层间差异。MVP02 Phase B 的任务是解释这些差异的可观测来源，并区分：

1. 条件帧依赖程度；
2. 单 Query 集中性与全局集中性；
3. 不同 Query 对共享 Block 集合的需求冲突；
4. Mass Loss、Value Difference、原始输出范数与 Output Projection 的误差分解；
5. Q/K/V 特征低维性线索。

本阶段只提供冻结 Q/K/V 上的观测和数学恒等式。下游传播、Mask Decoder 和跨帧反馈必须由 Phase C 或后续闭环判断。

## 3. Setup and Evaluation Protocol

- 输入：已有 `dynamic_topk/mtp_f{007,012,017}_l{0..3}` 共 24 组，不重新捕获。
- 完整 Attention：所有 Key 参与 Softmax；来源拆分使用 P0 消费 Mask 的 `5×4096` 历史边界。
- 预算：B50=128 Blocks、B75=192 Blocks；Block 为固定 4×4 Token。
- 共享选择：全局 O1。独立选择：逐 Query 离线诊断，不是部署候选。
- Query Group：64 个固定 8×8 Query Window。
- 误差：直接紧凑 Attention 重放验证 `o−oS=δ(oD−oS)`，分别记录 Projection 前后误差。
- 统计单位：每层 6 个冻结 Case；每 Case 4096 Query。图均值为六 Case 均值，阴影为最小–最大范围。
- 没有 GT、跨视频独立样本、显著性检验、质量门槛或 Profiling。

## 4. Main Findings

### 4.1 L0 条件帧依赖在全部 Case 中成立

L0 条件 Mass 均值 0.749259，六个 Case 范围 0.730374–0.774395；L1/L2/L3 均值为 0.400146/0.310292/0.231927。L0 最小值仍高于其他层最大值 0.475108。按 Token 数归一化不改变结论。

L1 更依赖 Recent Frame（0.440469），L2/L3 对 Object Pointer 和五段历史的依赖更高。这描述 Attention 来源，不等同于“身份识别/修正”的功能证明。

### 4.2 全局分散不等于单 Query 分散

L0 全局条件 Block Normalized Entropy 为 0.966537，四层最高；达到全局 90% Mass 平均需 198.67 Blocks。可是逐 Query Normalized Entropy 仅为 0.468101，低于 L2 的 0.666242 和 L3 的 0.732745；L0 单 Query 达到 90% Mass 平均只需 24.08 Blocks。

因此，L0 的全局需求分散更符合“不同 Query 关注不同区域”，而不是“每个 Query 自身都很分散”。

### 4.3 Query 异质性显著，但并非 L0 特异性最高

B50 共享/独立 Top-K 的平均重合格为 L0 0.551517、L1 0.544344、L2 0.806439、L3 0.686713。共享相对独立选择的条件内 Mass Loss 差为 L0 0.313373、L1 0.399930、L2 0.026257、L3 0.080286，L1 反而最大。四层所有 Case 的 64 组 Top-K 并集均覆盖 256 Blocks。

这支持研究共享评分和 Query Group，但不支持把 L0 误差全部归因于最高的 Query 异质性。

### 4.4 L0 误差的主要伴随因素是高 Mass Loss

B50 下，L0 的 Value Difference 为 1.638554，低于 L2 的 3.947965 和 L3 的 2.802070；但 L0 的 δ 远大于其他层，所以实际误差最大。L0 原始输出范数 2.091865，略低于 L1/L2 的 2.297369/2.392513，却高于 L3 的 1.657033，说明相对分母不是充分解释。

B75 下 L0 δ 降至 0.087089、Pre-projection Relative L2 降至 0.120921；L1–L3 的 Relative L2 分别为 0.018825、0.010206、0.022413。趋势一致不等于闭环质量已达标。

### 4.5 Projection 与低维特征假设未获支持

L0 B50 Post-projection Relative L2 为 0.267268，略低于 Pre-projection 的 0.282159。L2/L3 的 Projection 放大更高，但误差仍较小。所有 Case 均满足 Output Projection 的谱范数上界。

L0 Q/K/V Effective Rank 分别为 103.31/92.51/30.95，均为四层最高；r=16 能量均低于后续层。按本轮定义，L0 并非更低维。SVD 能量不能转换为 Attention Score 可预测性的结论。

## 5. Statistical Validation

24/24 完整输出与冻结参考逐位一致；来源 Mass 总和最大误差为 `4.77e-7`。48 个 Case-budget 的误差恒等式最大绝对偏差小于 `4e-6`；零 δ、零 Pre/Post 分母均为 0。所有 Projection 放大均通过算子谱范数上界。

没有跨视频独立重复，因此不报告 p 值、置信区间、统计非劣性或跨视频泛化。逐 Query 大数组保存在本地，公开 CSV 保存逐 Case 和必要汇总；不混用逐 Case 分位数的均值与合并样本分位数。

## 6. Figure-by-Figure Interpretation

### B01 Memory Source Attention Mass

- **目的**：确认层间依赖是否来自 Memory 来源差异。
- **观察**：L0 Conditioning Mass 在全部 Case 最高；L1 Recent Mass 更高。
- **支持解释**：L0 对条件信息具有更高的实际 Attention 暴露。
- **决策含义**：将 L0 条件裁剪作为 Phase C 干预对象，但不预设下游结果。

### B02 Token/Block Entropy

- **目的**：拆开 Query 内分散与聚合全局分散。
- **观察**：L0 全局熵最高，Query 内熵却不是最高。
- **支持解释**：全局需求差异是关键线索，不能用单一“注意力分散”概括。
- **决策含义**：后续共享评分应考虑 Query 间覆盖，而非只压低单 Query 熵。

### B03 Budget–Retained Mass

- **目的**：量化共享 O1 相对逐 Query 理想诊断的覆盖差距。
- **观察**：B50→B75 各层保持率均提高，但 L0/L1 共享与独立曲线差距显著。
- **支持解释**：预算增加减少 Mass Loss，但不能消除共享集合冲突。
- **决策含义**：B75 只能作为未来诊断，不在本轮执行闭环。

### B04 Query-wise Block Demand

- **目的**：定位条件 Block 需求在 Query 空间上的差异。
- **观察**：不同层的 Block 需求纹理和空间分布明显不同。
- **支持解释**：统一全局 Top-K 会牺牲部分 Query 的局部需求。
- **决策含义**：保留 Group 诊断价值；均值热图不能代替逐 Case 极值检查。

### B05 Query Group Overlap Matrix

- **目的**：检验固定空间组是否共享 Top-K 需求。
- **观察**：近组重合格较高，远组较低；B75 重合格整体提高。
- **支持解释**：空间局部性存在但不充分。
- **决策含义**：未来可研究共享评分目标，本轮不开发动态聚类或 Kernel。

### B06 Mass Loss–Value Difference

- **目的**：联合观察两个误差因子，而非分别排名。
- **观察**：L0 高误差区域主要由较大 δ 主导；L2/L3 可出现较大 Value Difference 但 δ 很小。
- **支持解释**：只看 Value-aware 分数无法解释当前层间误差。
- **决策含义**：Phase C 应同时记录局部误差和下游传播，避免用单一因子替代因果验证。

### B07 Attention Error Decomposition

- **目的**：验证恒等式并展示因子乘积与实际误差一致。
- **观察**：实线与 `δ×Value Difference` 虚线吻合，最大数值偏差低于 `4e-6`。
- **支持解释**：紧凑重放与误差分解在冻结输入上成立。
- **决策含义**：可将局部误差作为 Phase C 的干预起点，但不能分配独立因果百分比。

### B08 Projection Error Comparison

- **目的**：排除 Projection 与相对分母是 L0 最大误差主因的简单解释。
- **观察**：L0 Projection 后全局误差略降；L3 原始范数更小。
- **支持解释**：Projection 改变误差幅度，但不改变 L0 最大这一排序。
- **决策含义**：优先研究条件依赖和传播，而非仅调整 `out_proj`。

### B09 Q/K/V Singular Spectra

- **目的**：检查是否存在层间低维特征线索。
- **观察**：L0 Q/K/V Effective Rank 更高、低秩能量集中更弱。
- **支持解释**：若未来研究 SVD，必须 Layer-aware，且需另证 Score 预测精度。
- **决策含义**：本轮不进入 SVD/QUEST Selector。

### B10 Worst Query Spatial Distribution

- **目的**：检验最差 Query 是否只在单个 Case 偶然出现。
- **观察**：最差 1% Query 在六 Case 间呈空间聚集与层间差异。
- **支持解释**：局部区域承担更高误差，但频次不是统计显著性。
- **决策含义**：Phase C 的最差 Mask 分析应保留空间误差信息。

## 7. Failure Cases / Negative Results / Limitations

- “L0 单 Query 最分散”被反对。
- “L0 Query 异质性最高”未获唯一支持，L1 的共享/独立覆盖差更大。
- “L0 Value 最异质”未获支持，L2 Value Difference 和 Block 内/间差异更大。
- “L0 更低维”被本轮 Effective Rank 与能量指标反对。
- 单视频、三层帧点和两种 SMR 策略不构成跨视频统计证据。
- 冻结 Replay 无法回答 Memory 更新、FIFO 反馈和 Mask Decoder 敏感性。
- 没有 Phase D 质量结果，也没有延迟或加速结论。

## 8. What Changed Our Belief

项目信念从“L0 可能单纯因为注意力本身分散而误差大”修正为更具体的可检验模型：**L0 的高条件依赖使共享 B50 裁剪造成更大的全局 Mass Loss；全局分散主要来自 Query 间需求不同，而不是单 Query 内分布最散。**同时，L1 的共享集合冲突与 L2/L3 的 Value 差异仍是重要反例，阻止了单机制叙事。

是否保护 L0 仍取决于下游因果结果。局部误差大不等于 Mask 敏感性最高。

## 9. Next Actions

继续且仅继续已授权 Phase C：Top-K、O1、B50，在 F7/F14 分别执行 Only-L0/L1/L2/L3，并从同一初始 Prompt 独立运行。记录 CA、Residual、FFN、后续 Query/CA、最终 Logits 和 Mask 指标，再决定是否需要 C4 等幅方向注入。

停止在本轮自动进入 Phase D B75 或等预算 Layer-aware 闭环；停止把当前 SVD 结果扩展为 Selector。所有后续研究建议须在 A/B/C 审核后重新授权。

## 10. Artifact and Reproducibility Index

- 严格分析包：`results/attribution/analysis-report.md`、`stats-appendix.md`、`figure-catalog.md`。
- 数值表：`results/attribution/*.csv`、`analysis_metadata.json`、`strict_validation.json`。
- 图：`figures/B01_*.png` 至 `figures/B10_*.png`，并有 PDF/SVG；本地 TIFF 不上传。
- 计算：`run_phase_b.py`；分析绘图：`analyze_phase_b.py`；QA：`qa_figures.py`、`figures/qa/`。
- 溯源：`evidence_hashes.csv`、`environment.txt`、`run_meta.json`。
- 本仓库未绑定 Obsidian 项目知识库，未尝试 Obsidian 写回。

**Phase D 未授权、未执行。下一步是完成 Phase C 单层因果干预并提交 A/B/C 审核。**
