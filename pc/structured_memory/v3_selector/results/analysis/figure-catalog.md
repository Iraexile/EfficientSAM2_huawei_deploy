# V3 图表目录与 QA

绘图环境：`pubfig 0.3.0` 可用；图由 `analyze_phase_b.py` 从规范 CSV/NPZ 生成，并导出 PNG、PDF、SVG。PNG 为 300 dpi 导出，所有最终 PNG 均已人工检查。首次 QA 发现 B01/B02 标题拥挤和留白问题，已缩短标题、统一子图并重新导出；最终版本无裁切。

## 已执行：Phase B

### B01 Block Importance Heatmap

- 文件：`figures/B01_block_importance_heatmap.{png,pdf,svg}`。
- 数据：Top-K F7 L0–L3 的 `o1_block`，来源 `results/raw/importance/`。
- 读法：每面板分别除以自身最大值，颜色不能跨层比较绝对值；标题给出该 Case 的 O1/O2 Spearman。
- 目的：展示重要性的空间聚集和层间形态差异。

### B02 Foreground / Background 与 Block Importance

- 文件：`figures/B02_foreground_background_importance.{png,pdf,svg}`。
- 数据：Top-K F7 L1 的 Mask、边界、O1、O2；右侧为 Top-K 三帧均值。
- 读法：右侧是 O1 前 64 Block 内 Token 的前景／边界／其他背景组成，不是输出准确率。
- 目的：解释为什么仅依靠前景先验会遗漏重要背景。

### B03 O1 vs O2 秩关系

- 文件：`figures/B03_o1_o2_rank_relationship.{png,pdf,svg}`。
- 数据：Top-K F7 L0/L3 的 256 个 Block 秩；右图含两种策略的三帧范围。
- 读法：秩越高表示评分越高；右图阴影为帧间最小–最大范围，不是置信区间。
- 目的：保留 L0 的弱相关反例，避免只展示高层。

### B04 Budget–Attention Mass

- 文件：`figures/B04_budget_attention_mass.{png,pdf,svg}`。
- 数据：B25/B50/B75；R0 先在 Case 内对三个种子取均值。
- 读法：纵轴为条件帧原始 Attention Mass 的保留比例；阴影为 12 个 Case 的最小–最大范围。
- 目的：比较等条件 Token 预算下的信息保留，不代表最终 Mask 质量。

### B05 Budget–Relative L2

- 文件：`figures/B05_budget_relative_l2.{png,pdf,svg}`。
- 数据：与 B04 相同；误差在 Output Projection 后相对 E0 计算。
- 读法：越低越好；阴影为 Case 最小–最大范围；横轴不是完整 K/V 压缩率。
- 目的：形成 Oracle、随机、空间先验和逐 Token 参考的完整离线 Pareto 趋势。

### B06 Cross-layer Overlap

- 文件：`figures/B06_cross_layer_overlap_b50.{png,pdf,svg}`。
- 数据：B50 的 O1/O2/S1，四个层两两 Jaccard 再取均值。
- 读法：柱为帧均值，误差线为帧间最小–最大范围；S1=1 是静态定义的平凡结果。
- 目的：评估共享 Block 读取的可能性，不证明缓存或时间复用收益。

## 协议 15 类图的执行状态

| 编号 | 图 | 当前状态 |
|---|---|---|
| 1 | Block Importance Heatmap | B01 已执行 |
| 2 | Foreground/Background 对照 | B02 已执行 |
| 3 | O1/O2 散点与秩相关 | B03 已执行 |
| 4 | Budget–Mass | B04 已执行 |
| 5 | Budget–Relative L2 | B05 已执行 |
| 6 | Budget–Mask IoU | Phase C 未执行 |
| 7 | 逐帧一致性与误差累积 | Phase C 未执行 |
| 8 | 真正相邻帧 Temporal Jaccard/Reuse | NOT EXECUTED |
| 9 | Working Set Size | NOT EXECUTED |
| 10 | Nk–Attention Latency | Phase D 未执行 |
| 11 | Selector/Gather/Projection/SDPA 分解 | Phase D 未执行 |
| 12 | FLOPs 减少与实际延迟减少 | Phase D 未执行 |
| 13 | ABBA 配对差与时间序列 | Phase D 未执行 |
| 14 | Quality–Latency Pareto | Phase C/D 未执行 |
| 15 | 最差帧与对应 Block Selection | Phase C 未执行 |

未执行项目没有生成虚构占位图。本目录会随后续真实结果更新。
