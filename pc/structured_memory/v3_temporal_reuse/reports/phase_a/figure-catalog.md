# V3-MVP04 Phase A Figure Catalog

## 图件决策

按任务要求，本阶段**不生成任何图件**。核心结论已经由逐帧 CSV、描述统计表和源码审计表充分支持，不执行绘图、视觉审计或图件 QA。

## 替代表格索引

| 表格 | 文件 | 支持的问题 |
|---|---|---|
| T1 总体复用结果 | `results/summary/temporal_reuse_summary.csv` | Recall、Mass、Query 尾部、两类输出误差与理论摊销成本 |
| T2 逐层结果 | `results/summary/temporal_reuse_by_layer.csv` | L1 漂移集中、Q2-R4 L3 成本越界、Q2-RF 全层预算关系 |
| T3 复用年龄 | `results/summary/temporal_reuse_by_age.csv` | 距最近刷新帧数与指标变化 |
| T4 F14 特殊情况 | `results/summary/temporal_reuse_f14.csv` | F14 的 24 条完整记录 |
| T5 最差 Case | `results/summary/temporal_reuse_worst_cases.csv` | 最差 Recall、Mass、输出误差及其 Frame/Layer/Source |
| T6 源码能力 | `results/summary/memory_preparation_source_audit.csv` | 连续 Buffer、固定区域、位置/RoPE 与失效检测 |
| T7 逻辑字节 | `results/summary/memory_preparation_logical_bytes.csv` | Gather/Pack/Projection 逻辑量及其不随选择复用改变 |

`figures_generated=false` 已记录在 `temporal_reuse_analysis_facts.json`。本文件仅为严格分析包的完整性说明，不代表存在图件交付。
