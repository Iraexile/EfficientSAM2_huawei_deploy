# V3 图表目录与 QA

绘图环境：`pubfig 0.3.0` 可用；Phase B 图由 `analyze_phase_b.py` 从规范 CSV/NPZ 生成，Phase C 图由 `analyze_phase_c.py` 从实际闭环结果生成。全部导出 PNG、PDF、SVG，PNG 为 300 dpi。所有最终 PNG 均已人工检查；Phase B 的标题拥挤／留白和 Phase C 的 C01 标注遮挡已修正，最终版本无裁切。未执行项目没有生成虚构占位图。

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

## 已执行：Phase C

### C01 Budget–Mask IoU（实际预算点）

- 文件：`figures/C01_budget_mask_iou.{png,pdf,svg}`。
- 数据：B100 E0 与三条 B50 候选的 F7–F17 Mean/Min IoU，来源 `results/quality/closed_loop_summary.csv`。
- 读法：仅画实际执行的 B50/B100 点，不连接或插值出 B25/B75 曲线；点旁文字标出方法和 Mean/Min。
- 目的：直接显示三条候选均低于 Mean 0.98 与 Min 0.90 门槛。

### C02 逐帧一致性与误差累积

- 文件：`figures/C02_per_frame_quality_and_accumulation.{png,pdf,svg}`。
- 数据：`results/quality/per_frame_quality.csv` 的逐帧 IoU 与 F7–F17 累积平均 Logits Relative L2。
- 读法：灰底为 Selector 启用区间，竖虚线标出 Frame 14；F0–F6 的 IoU=1 不参与质量门槛。
- 目的：展示共同最差帧、后段部分回升以及截至 F17 未恢复。

### C03 反馈与 FIFO 漂移（附加图）

- 文件：`figures/C03_feedback_and_fifo_drift.{png,pdf,svg}`。
- 数据：`results/quality/feedback_metrics.csv` 和逐帧 Memory Encoder 输出。
- 读法：依次为四层平均 Attention Relative L2、Memory Relative L2、生成 SMR Mask 四层平均 Jaccard；均为相对同策略 E0。
- 目的：将闭环失败定位为 Attention、Memory 与后续 SMR 状态的持续漂移，而非新增空 Mask。

### C04 最差帧与对应 Block Selection

- 文件：`figures/C04_worst_frames_and_selections.{png,pdf,svg}`。
- 数据：三条候选各自的 Frame 14 原图、E0 Mask、候选 Mask 和真实在线 Block 集合。
- 读法：每行是一条候选，Selection 面板同时标出对应 IoU；S1 为静态集合，O1 为 Frame 14 Layer 0 的候选状态在线集合。
- 目的：保留最差帧的视觉证据和选择集合，不用视觉图替代数值门槛。

## 协议 15 类图的执行状态

| 编号 | 图 | 最终状态 |
|---|---|---|
| 1 | Block Importance Heatmap | B01 已执行 |
| 2 | Foreground/Background 对照 | B02 已执行 |
| 3 | O1/O2 散点与秩相关 | B03 已执行 |
| 4 | Budget–Mass | B04 已执行 |
| 5 | Budget–Relative L2 | B05 已执行 |
| 6 | Budget–Mask IoU | C01 已执行；仅实际 B50/B100 点，不插值 |
| 7 | 逐帧一致性与误差累积 | C02 已执行 |
| 8 | 真正相邻帧 Temporal Jaccard/Reuse | NOT EXECUTED；不扩展 88 组 |
| 9 | Working Set Size | NOT EXECUTED |
| 10 | Nk–Attention Latency | N/A；Phase D 因质量门槛未通过而未执行 |
| 11 | Selector/Gather/Projection/SDPA 分解 | N/A；Phase D 未执行 |
| 12 | FLOPs 减少与实际延迟减少 | N/A；Phase D 未执行 |
| 13 | ABBA 配对差与时间序列 | N/A；Phase D 未执行 |
| 14 | Quality–Latency Pareto | N/A；Phase D 未执行，不使用质量运行 wall time 生成 |
| 15 | 最差帧与对应 Block Selection | C04 已执行 |

C03 是协议之外的反馈诊断图。所有图形只来自已执行实验；性能图、相邻帧图和占位图均不存在。
