---
type: results-report
date: 2026-12-04
experiment_line: EfficientSAM2-V3
round: 3
purpose: skewing-diagnosis
status: complete
source_artifacts:
  - phase_b/analysis-report.md
  - phase_b/stats-appendix.md
  - phase_b/figure-catalog.md
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - V3-MVP02 frozen D3 quality FAIL
  - V3_MVP03_A_PC_PROFILING.md
---

# EfficientSAM2 V3 / Round 3 / Skewing Diagnosis / 2026-12-04

## 1. Executive Summary

Phase B 在 F7–F9 校准、F12–F17 评价的隔离协议下比较 B0/B1/B2 与 r=32/64。SVD 后的 B1/B2 明显优于原始坐标 B0：Score Relative L2 从 B0 的 0.520408/0.347661 降至 B1 的 0.110706/0.042806 和 B2 的 0.096742/0.040186；B1/B2 的 Query Top128 Token Recall 均值为 0.9136–0.9673。

B2 的联合显著性重排在全部 36 个同 Case 配对中降低 Score Relative L2，但平均 Token/Block Recall 没有提高。因此，本阶段支持把 SVD 表示带入 Phase C，不支持把 B2 宣称为普遍更优 Selector。所有结果仅是同视频数学诊断；MVP02 的 D3 质量 **FAIL** 不变。

## 2. Experiment Identity and Decision Context

Phase A 表明在线完整 O1 probe 的成本远超可用预算，需要不访问完整 QK 的低成本表示。本阶段回答两个独立问题：坐标 Skewing 是否确实集中 Score 信息，以及联合 Q/K 显著性重排是否比单纯 SVD 前 r 维更有价值。

该结论只决定是否值得进入 QUEST 上界与紧凑 Replay，不直接决定部署，也不重新开放 Rank、显著性或预算搜索。

## 3. Setup and Evaluation Protocol

- 30 个 RoPE 后状态：F7/F8/F9 校准，F12–F17 评价，L1–L3；每个含 `q[4096,256]` 与 `k_condition[4096,256]`。
- 每层 SVD 使用 12,288 个校准 Query，得到完整 256×256 正交基；K 使用同一基。
- B0：原始坐标按 `||Q_:j||2 ||K_:j||2` 选列；B1：SVD 前 r 维；B2：变换后按同一联合显著性重排。
- 正式 Attention 始终为 256 维，近似 Score 仍除以 `sqrt(256)=16`；评价帧不参与基或排名构造。
- 记录 Score RMSE/MAE/Relative L2、逐 Query Spearman、Top128 Token/Top8 Block Recall、条件内部 Softmax 全局 Top128 Block Recall/排名误差、极值 Score 偏差、最差 Query、SVD 能量与理论成本。
- 完整变换检查共 21 项，使用 `atol=rtol=1e-4`。未执行真实耗时、跨视频或分割质量评价。

## 4. Main Findings

### 4.1 完整正交变换正确，截断误差单独量化

所有 21 项完整变换均通过容差且有限；评价集最大绝对误差为 0.0000419617、最大 Relative L2 为 0.000000646282。这只证明完整 256 维变换保持 Score，不掩盖后续 r=32/64 的截断误差。

### 4.2 SVD 表示是主要收益来源

| 方法 | r=32 Relative L2 | r=64 Relative L2 | r=32 Query Top128 | r=64 Query Top128 | r=32 全局 Block Recall | r=64 全局 Block Recall |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.520408 | 0.347661 | 0.632718 | 0.774676 | 0.806424 | 0.825521 |
| B1 | 0.110706 | 0.042806 | 0.913735 | 0.967271 | 0.956163 | 0.981337 |
| B2 | 0.096742 | 0.040186 | 0.913577 | 0.967012 | 0.957031 | 0.982639 |

B0 在 L1 的 Relative L2 高达 0.702261/0.510293，说明原始坐标联合显著性不是可靠替代。B1/B2 在三层均保持更低误差。

### 4.3 B2 改善幅值和尾部误差，不改善平均召回

B2−B1 的 Score Relative L2 平均变化在 r=32/64 分别为 −0.013963/−0.002620，18/18 Case 均为负；最差 Query Relative L2 的均值变化为 −0.099575/−0.020070。相对地，Query Top128 Recall 变化为 −0.000158/−0.000260，Query Top8 Block Recall 变化为 −0.000556/−0.000402，全局 Block Recall 仅增加 0.000868/0.001302。

### 4.4 理论成本下降尚不是加速证据

r=32/64 的低维 Score FLOPs 分别比完整 Score 少 87.5%/75%；计入 B1/B2 投影后，理论变换加 Score FLOPs 分别少 85.9375%/71.875%。Q/K 特征逻辑读取字节分别少 87.5%/75%。这些数字不包括 QUEST、TopK、Gather、同步或真实 Kernel 成本，也不等于 DRAM 流量。

## 5. Statistical Validation

每 Method/Rank 使用全部 18 个评价 Case，表中为跨 Case Mean 与样本 SD；逐层每层 n=6，B2−B1 每 Rank n=18 对。所有原始 Case 保留，无随机抽样。

未执行推断统计、置信区间或 p 值；同一视频的冻结 Case 不是独立泛化样本。逐 Query 最小召回仍可能明显低于均值，例如 B1/B2-r64 的单 Query Top128 全局最小值分别为 0.742188/0.750000，Top8 Block 最小值均为 0.5。

## 6. Figure-by-Figure Interpretation

![Phase B SVD Skewing 与配对收益](../figures/phase_b_skewing.png)

- **为什么展示**：同一图区分 Score 幅值、逐 Query 排序、条件内部聚合和 B2 配对增量，避免只用单一误差指标挑选方法。
- **观察**：Panel a–c 中 B1/B2 明显优于 B0；Panel d 中 B2−B1 的 Relative L2 全部为负，但 r=64 改善较小。
- **支持的解释**：SVD 坐标是当前低维评分的主要有效机制；联合显著性重排更像幅值/尾部修正，而非排序增强。
- **决策含义**：Phase C 固定使用既定 SVD Rank 和投影，不继续穷举坐标方案；必须进一步验证 QUEST 上界、O1 Recall 和真实紧凑输出。

图件通过 21 项源码预检、1.5 pt Panel Alignment、6 pt PDF 最小字号、零碰撞/零警告和逐 Panel 视觉检查。

## 7. Failure Cases / Negative Results / Limitations

1. B0 原始坐标选择在 L1 明显失败，不能作为统一低成本近似。
2. B2 没有提高平均 Token/Block Recall；其额外收益应限定为幅值和最差 Query 误差。
3. 高平均召回仍存在低召回 Query；没有逐 Query 正确性保证。
4. 条件内部 Softmax Mass 只作诊断，不是完整 O1 Mass，也没有执行真实紧凑 Replay。
5. 理论 FLOPs/字节不含完整 Selector 成本，不宣称实际加速。
6. 仅同视频探索性验证，无跨视频、跨模型或跨硬件泛化证据。
7. 本阶段不重新评价 D3 分割质量；MVP02 质量 FAIL 原样保留。

## 8. What Changed Our Belief

- **H2 的 SVD Skewing 部分获得同视频支持**：低维 B1/B2 能较好近似完整条件 Score 与排序。
- **原始坐标显著性路线被削弱**：尤其 L1 误差和召回不足。
- **联合显著性额外重排的价值被限定**：幅值改善稳定，但排序收益缺失。
- **仍未解决**：QUEST 上界松紧、残差修正、O1 集合保持、紧凑 Replay 输出误差和 Selector 实际成本。

## 9. Next Actions

1. 执行 Phase C，先验证投影 Key/Metadata 的跨推理帧不变性，再比较 X1/Q1/Q2/Q3。
2. Q2/Q3 固定使用相同的已校准 Rank、基、聚合与 128 Block 预算；不扩展参数搜索。
3. 对所有候选执行真实紧凑 Replay，并把 Selector 成本与 Phase A 各层预算比较。
4. 若上界或输出质量失败，保留失败结论，不进入任何实际 Prefetch 或 Phase E 闭环。

## 10. Artifact and Reproducibility Index

- 主脚本：`src/phase_b_skewing.py`；严格汇总：`src/analyze_phase_b.py`；图件：`src/plot_phase_b.py`。
- 原始汇总：`results/summary/phase_b_score_metrics.csv`、`phase_b_transform_checks.csv`、`phase_b_joint_saliency.csv`。
- 严格分析：`reports/phase_b/`；验证门：`results/correctness/phase_b_validation.json`。
- 大型 RoPE 后 Tensor 与基保留在未提交的 `results/raw/`；复现步骤见 `REPRODUCTION.md`。
- 本仓库未绑定 Obsidian，因此未执行 Obsidian 写回。
