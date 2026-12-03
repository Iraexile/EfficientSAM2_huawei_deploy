---
type: results-report
date: 2026-12-03
experiment_line: structured-memory
round: 3
purpose: v3b-selector-evaluation
status: complete
source_artifacts:
  - results/analysis/analysis-report.md
  - results/analysis/stats-appendix.md
  - results/analysis/figure-catalog.md
linked_experiments:
  - EXPERIMENT_PROTOCOL.md
linked_results:
  - results/raw/phase_b_cases.csv
  - results/correctness/phase_b3b_full_path.csv
---

# V3-B Conditioning Block Selector Evaluation

## 1. Executive Summary

本阶段完成 24 个冻结 Case、504 次真实紧凑候选重放及 36 项胜出配置完整路径验证。结果支持“条件帧存在可被 Oracle 利用的离线计算冗余”，但不支持“前景覆盖率与距离已经构成可靠低成本 Selector”。

B50 下，Top-K 的 O1/O2/S1/R0/T0 平均 Relative L2 分别为 0.105139/0.101184/0.210904/0.169557/0.069765；MTP 分别为 0.095842/0.094040/0.187358/0.159585/0.064719。O1/O2 在两种策略的 12/12 Case 中均优于随机，S1 的平均误差反而高于随机。

因此下一步只做 S1 B50 的两种策略最小闭环，并增加一个 Top-K O1 B50 Oracle 诊断；不盲目穷举预算，不提前宣称加速。

## 2. Experiment Identity and Decision Context

V3-MVP01 承接 V1/V2/P4：历史结果说明真实 Gather 位于 Projection 前，单纯结构化存储并未自动产生净收益。本轮需要回答的是，固定 4×4 Block 是否能减少真正进入 Attention 的条件帧 Token，以及哪种选择信号值得进入闭环和性能阶段。

本报告对应 `EXPERIMENT_PROTOCOL.md` 的 Phase B；Phase A 的 24/24 离线控制和两条 18 帧全量闭环均已通过。本仓库未绑定 Obsidian，因此未进行 Obsidian 写回。

## 3. Setup and Evaluation Protocol

- 数据：bedroom18，条件帧 0；Top-K/MTP × F7/F12/F17 × L0–L3。
- 方法：E0、R0（42/123/2026）、S1、O1、O2、T0；预算 B25/B50/B75，E0 为 B100。
- 主指标：Output Projection 后相对同 Case E0 的 Relative L2，epsilon=`1e-12`，越低越好。
- 实际计算：真实 Gather 并缩短 K/V；无 Padding 回填；预算全部精确；无 NaN/Inf。
- 统计单元：每种策略 12 个 Case；R0 种子先在 Case 内平均，不能当作独立样本。
- B3b：对 S1 B50 两策略及 O1 B50 Top-K 共 36 项，从投影前输入执行完整路径，与 B3a 输出全部逐位一致。
- 数值验证：O2 的 96 项直接单 Block 删除检查通过，最大绝对差 `1.4901161193847656e-08`。

## 4. Main Findings

### 4.1 Oracle 有效不等于低成本 Selector 有效

B50 的 O1/O2 相对 R0 平均误差差为 Top-K `-0.064417/-0.068372`、MTP `-0.063742/-0.065544`，Case Bootstrap 区间均低于零。O1 与 O2 之间差异很小，不支持当前数据下“Value-aware O2 明显优于 O1”。

S1−R0 在 B50 的均值差为 Top-K `+0.041347`、MTP `+0.027773`，两者都只有 6/12 Case 优于随机。该结果削弱 H5，但样本来自一个视频，不能扩张为所有空间先验均无效。

### 4.2 固定 Block 有一致的信息选择代价

B50 的 T0−O1 差值为 Top-K `-0.035374`、MTP `-0.031123`，12/12 Case 都是逐 Token 参考误差更低。这说明在相同条件 Token 数下，4×4 固定结构相对于非结构化 Mass Top-K 存在代价；T0 不是部署候选。

### 4.3 必须区分条件帧与完整 K/V 压缩

B50 减少 50% 条件帧 Token，但完整 Nk 平均只减少 Top-K 22.12%、MTP 18.87%。条件帧占总 Attention Mass 的 Case 范围为 0.2040–0.7744。任何后续性能分析都必须使用完整 Nk，而不是把 50% 直接当作整层算力减少。

## 5. Statistical Validation

O1/O2 在 B50 对 R0 的 12/12 配对优势是最稳定的筛选证据。S1 的区间跨零且 Case 方向分裂，因此保留为待闭环证伪候选，而不是包装成有效先验。O2−O1 的效应很小且方向不统一。

区间以 12 个 Case 为重采样单元、10,000 次百分位 Bootstrap，仅用于描述当前样本稳定性；未做 p 值、总体显著性或非劣性宣称。完整效应表和其他预算见 `results/summary/phase_b_paired_differences.csv` 与 `results/analysis/stats-appendix.md`。

## 6. Figure-by-Figure Interpretation

### B01 Block Importance Heatmap

![B01](../figures/B01_block_importance_heatmap.png)

- **目的：** 检查重要性是否在固定空间 Block 中聚集。
- **观察：** 四层都出现局部高值，但分布形态与 O1/O2 关系不同；颜色为各面板自身归一化。
- **支持：** 空间聚集值得研究，但不能直接推出前景 Mask 是充分评分。
- **决策：** 保留结构化 Oracle 诊断，不以 Heatmap 代替真实重放。

### B02 前景／背景对照

![B02](../figures/B02_foreground_background_importance.png)

- **目的：** 定位 S1 遗漏的信息类型。
- **观察：** 高 O1/O2 区域不完全贴合 Mask；O1 前 64 Block 中大量 Token 属于非边界背景。
- **支持：** 前景覆盖率不是计算贡献的充分条件。
- **决策：** 后续若继续 Selector 研究，应优先 Query-aware 或状态相关信号，而不是继续微调同一静态排序。

### B03 O1/O2 秩相关

![B03](../figures/B03_o1_o2_rank_relationship.png)

- **目的：** 检验 Attention Mass 能否预测实际 Ablation 贡献。
- **观察：** Top-K F7 L0 的 ρ=0.591，而 L3 为 0.976；层级均值从 L0 0.5872 升至 L3 0.9750。
- **支持：** Mass 在 L1–L3 更有解释力，在 L0 不能视为可靠替代。
- **决策：** 不用高相关层代表全部层；后续诊断保留 L0。

### B04 Budget–Mass

![B04](../figures/B04_budget_attention_mass.png)

- **目的：** 比较不同预算下保留的条件帧 Attention Mass。
- **观察：** O1/O2/T0 高于随机；S1 虽高于随机，却未转化为更低输出误差。
- **支持：** Mass 保留不是最终质量的充分指标。
- **决策：** 闭环必须看 Mask 和 Logits，不能仅按 Mass 选胜者。

### B05 Budget–Relative L2

![B05](../figures/B05_budget_relative_l2.png)

- **目的：** 保留完整压缩—误差曲线。
- **观察：** 误差随预算降低而增加；Oracle 与 T0 优于随机，S1 曲线最弱。
- **支持：** B50 是值得最小闭环的探索点，但不是已证明的质量非劣点。
- **决策：** 暂不扩展 B25，先检验 B50 的真实反馈稳定性。

### B06 跨层重合

![B06](../figures/B06_cross_layer_overlap_b50.png)

- **目的：** 判断不同层是否可能共享选择。
- **观察：** B50 的 O1/O2 跨层平均两两 Jaccard 约为 0.49/0.56；S1=1 来自静态定义。
- **支持：** 动态集合只有中等跨层重合，尚不足以证明共享读取收益。
- **决策：** 暂不引入 Router、Working Set 或 V2 存储集成。

## 7. Failure Cases / Negative Results / Limitations

- S1 B50 平均误差高于随机，是正式负面结果；不得删除高误差的 L0 Case。
- O1/O2 都不是全局最优组合选择器；其结果不能证明条件帧冗余的上限。
- O2 恒等式早期验证误用了全元素均值，产生 16 倍口径差；正式结果已使用协议定义并通过直接重算。
- 只有单视频和冻结 Case；没有 GT，不能宣称真实分割准确率。
- F7/F12/F17 不相邻，H4 尚未验证；S1 的静态重合不构成时间局部性证据。
- 本阶段没有 Latency，H6 未验证；PC 结果不能外推移动端。

## 8. What Changed Our Belief

- 从“前景／距离可能直接提供低成本选择”调整为“当前静态先验不足，重要背景不可忽略”。
- 从“Attention Mass 可统一代表贡献”调整为“其有效性明显依赖层”。
- 从“50% 条件帧压缩可能带来同量级整层收益”调整为“完整 K/V 仅下降约 19%–22%，还需真实计时”。
- Oracle 的可研究价值上升，但其在线成本和部署边界也更明确。

## 9. Next Actions

1. 运行 Top-K S1 B50、MTP S1 B50 两条真实 18 帧闭环，分别报告全视频与 F7–F17。
2. 仅运行 Top-K O1 B50 一条 Oracle 闭环；评分来自候选自身当前状态，完整 Attention 成本单列。
3. 记录相对 E0/G0 的 IoU、Dice、Logits、面积、边界、空 Mask、Frame 14、FIFO 变化及恢复情况；GT 指标保持 N/A。
4. 只有出现达到 Mean IoU≥0.98、Min IoU≥0.90 且无持续目标丢失的低成本候选，或具有明确定位价值的候选，才进入 Phase D。
5. 若 S1 B50 未显示继续价值，不运行 S1 B25；H4 的 88 组扩展也继续保持未执行。

## 10. Artifact and Reproducibility Index

- 协议与配置：`EXPERIMENT_PROTOCOL.md`、`configs/mvp01.json`。
- 执行：`run_phase_b.py`、`run_phase_b3b.py`、`analyze_phase_b.py`。
- 原始结果：`results/raw/phase_b_cases.csv`、`results/raw/ablation_identity_checks.csv`。
- 正确性：`results/correctness/phase_b3b_full_path.csv`、`results/correctness/phase_b3b_summary.json`。
- 汇总：`results/summary/phase_b_summary.csv`、`results/summary/phase_b_case_metrics.csv`、`results/summary/phase_b_paired_differences.csv`。
- 空间／层级：`results/locality/importance_summary.csv`、`results/locality/cross_layer_overlap.csv`、`results/locality/temporal_nonadjacent.csv`。
- 分析包：`results/analysis/analysis-report.md`、`results/analysis/stats-appendix.md`、`results/analysis/figure-catalog.md`。
- 溯源：`evidence_hashes.csv`、`run_meta.json`、`environment.txt`。
- 本地大 Tensor、NPZ 和日志不进入公开归档；规范 CSV/JSON 与哈希清单为复现入口。
