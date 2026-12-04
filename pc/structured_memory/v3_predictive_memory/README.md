# V3-MVP03：Layer-aware Predictive Structured Memory

本目录执行 `EXPERIMENT_PROTOCOL.md` 定义的 PC 端最小可验证实验。研究基线固定为 D3 `[256,128,128,128]`，Block 为 4×4 Token。

## 当前边界

- 仅执行 Phase 0 → A → B → C → D。
- D3 是探索性研究基线；MVP02 的质量判定仍为 **FAIL**。
- 不执行 Phase E 视频闭环，不实现真实异步 Prefetch、V2 Storage、新 Kernel、移动端部署或训练。
- 大型补采 Tensor 保存在 `results/raw/`，不提交到 Git。

## 阶段状态

| 阶段 | 状态 | 主要证据 |
|---|---|---|
| Phase 0 | 完成 | 1047 个资产的路径、大小和 SHA-256；8 项数学契约测试 |
| Phase A | 未执行 | D3 固定 ID 等价性验证后才能计时 |
| Phase B | 未执行 | 仅 r=32/64；校准与评价隔离 |
| Phase C | 未执行 | QUEST、低维残差和真实紧凑 Replay |
| Phase D | 未执行 | 仅因果 Trace 诊断与缓存仿真 |

## 关键结论边界

InfiniGen 的原始跨层预取、QUEST 的 Page 最大点积上界、本项目 O1 平均 Attention Mass 和跨帧预测是不同机制。所有实现与报告必须保持这些目标函数、信息可用时间和测量边界的区别，详见 `reports/V3_MVP03_PHASE0.md`。

复现命令见 `REPRODUCTION.md`。
