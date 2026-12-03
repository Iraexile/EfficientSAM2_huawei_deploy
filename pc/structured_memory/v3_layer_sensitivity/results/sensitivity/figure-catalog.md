# Phase C Figure Catalog

所有图使用 Python/Matplotlib，183 mm 初始宽度，PNG 600 dpi、PDF、SVG 和本地 TIFF。最终布局执行 1.5 pt 面板对齐门槛；PDF 文本最低 5 pt，并完成碰撞与最终尺寸目视检查。

| 图 | 科学问题 | 数据与聚合 | 主要解读边界 |
|---|---|---|---|
| C01 Layer-to-Layer Error Propagation Matrix | 单层干预在哪些后续层留下误差？ | `propagation_metrics.csv`；每帧 4×5 矩阵，层输出加最终 MA；对数色标 | 每格一次运行；灰色为干预前精确零；无跨视频重复 |
| C02 Intervention Layer–Mask Agreement | 哪层干预造成最大 Mask 偏离？ | `intervention_summary.csv`；IoU、Dice、2 px Boundary F1 | 相对 E0，不是 GT；Dice/IoU 高不证明闭环质量达标 |
| C03 Intermediate Feature Error Trajectories | CA→Residual→FFN→后续层→MA→Logits 如何演变？ | 八个干预的完整阶段轨迹；对数纵轴 | 各阶段参考分母不同；不是等幅敏感性或独立效应分解 |

补充机器可读表：`strict_c_intervention_summary.csv`、`strict_c_layer_output_matrix.csv`、`strict_c_decoder_response.csv`。严格检查位于 `strict_c_validation.json`，图件 QA 位于 `figures/qa/`。
