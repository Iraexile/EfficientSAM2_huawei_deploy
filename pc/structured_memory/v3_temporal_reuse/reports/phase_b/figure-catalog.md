# V3-MVP04 Phase B 图表目录

## Figure Catalog

无图件。本阶段不要求图件，且核心结论是质量门失败与停止后续阶段；不生成装饰性或冗余图。

## 核心数值表索引

| 表 | 位置 | 支持的结论 |
|---|---|---|
| 质量主比较 | `analysis-report.md` 的“真实 RF 未通过…”表 | Mean/Min、目标丢失、持续低 IoU 与门控 |
| 逐帧 IoU | `stats-appendix.md` 第 2 节 | F14 最差、F14–F17 连续退化、D3 恢复 |
| 反馈漂移 | `stats-appendix.md` 第 3 节 | Memory、MA、FIFO 和逐层整体漂移 |
| 冻结诊断 | `stats-appendix.md` 第 4 节 | L1 风险及冻结证据边界 |
| 正确性 | `stats-appendix.md` 第 5 节 | 因果校准、RoPE、选择和独立复核 |
| 机器可读逐帧数据 | `results/quality/phase_b_per_frame_quality.csv` | 所有质量与面积指标 |
| 机器可读逐层数据 | `results/quality/phase_b_layer_metrics.csv` | 44 个真实 RF 事件及参考比较 |
| 冻结逐 Case 数据 | `results/summary/phase_b_frozen_replay_metrics.csv` | 33 个离线诊断 Case |
| 最终门控 | `results/correctness/phase_b_quality_gate.json` | Quality FAIL，B3/B4 NOT RUN |
