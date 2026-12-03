# Phase B Figure Catalog

所有图使用 Python/Matplotlib，183 mm 初始宽度，PNG 600 dpi、PDF、SVG 和本地 TIFF。多面板图均在最终布局 draw 后执行 1.5 pt 对齐门槛。六 Case 均值阴影均为最小–最大范围，不是置信区间。

| 图 | 科学问题 | 数据与聚合 | 主要解读边界 |
|---|---|---|---|
| B01 Memory Source Attention Mass | 各层读取哪类 Memory？ | 24 Case；来源总 Mass 与每 Token Mass | 来源大小与单 Token 重要性分开 |
| B02 Token/Block Entropy | 单 Query 与全局集中性是否相同？ | 条件内归一化；Query/Global 分开 | 不混用两种熵 |
| B03 Budget–Retained Mass | 共享 O1 与独立诊断差距多大？ | 全部 1–256 Block 曲线，六 Case 均值/范围 | 独立 Top-K 不可部署 |
| B04 Query-wise Block Demand | 哪些 Query/Block 被访问？ | 每层六 Case 的 4096×256 条件内 Mass 均值 | 均值可能隐藏单 Case 极值，原始 NPZ 保留 |
| B05 Query Group Overlap | 固定空间组的需求是否一致？ | B50/B75；64×64 矩阵再跨六 Case 平均 | 空间组不是学习聚类 |
| B06 Mass Loss–Value Difference | 两个误差因子如何共同变化？ | 每面板全部 24,576 Query；hexbin 对数计数 | 非独立样本，不作相关因果解释 |
| B07 Attention Error Decomposition | 恒等式及因子幅度是否吻合？ | 48 个 Case-budget；逐 Query 恒等式验证 | 数学分解不是独立因果贡献 |
| B08 Projection Comparison | Projection 与相对分母改变多少？ | Pre/Post Relative L2、原始范数、谱范数上界 | 不将权重范数当功能证明 |
| B09 Q/K/V Spectra | 特征低维性是否逐层不同？ | 24 Case × 3 特征完整 256 奇异值 | SVD 能量不等于 Score 可预测性 |
| B10 Worst Query Spatial Distribution | 最差 Query 是否在空间上复现？ | 每 Case 最差 1%；六 Case 频次图 | 不挑选单例，不做显著性检验 |

机器可读来源：`memory_source_mass.csv`、`entropy_summary.csv`、`block_topk_curves.csv`、`query_overlap.csv`、`error_decomposition.csv`、`feature_summary.csv`、`feature_singular_values.csv` 及本地逐 Query NPZ。对齐和最终 PDF 审计结果保存在 `figures/qa/`。
