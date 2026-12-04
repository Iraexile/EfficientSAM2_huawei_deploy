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
| Phase A | 完成 | 固定 ID 逐位等价；360 个快速 + 360 个正式单层样本；9 次真实视频运行；独立阶段诊断与 Profiler |
| Phase B | 完成 | 18 个评价 Case、108 行指标；21 项完整正交变换检查全部通过；B1/B2 显著优于 B0 |
| Phase C | 未执行 | QUEST、低维残差和真实紧凑 Replay |
| Phase D | 未执行 | 仅因果 Trace 诊断与缓存仿真 |

## Phase A 结论边界

- 固定 ID 重放的 44 个 Events、99 项中间输出、64 项生成 FIFO 和 18 帧最终 Mask 均通过一致性检查。
- F7 的 L1/L2/L3 正式 A0/A1 均值差分别为 +0.284032/+0.388357/+0.198446 ms，但配对差波动明显。
- 9 个快速压缩 Case 仅 2 个均值预算为正，不能宣称普遍加速。
- 在线 O1 的 A2 probe-inclusive 成本为 A1 的约 8–12 倍，不是低成本 Selector。
- 单层、完整 Memory Attention 和整段视频是不同边界，不可相加；最新结果详见 `reports/V3_MVP03_A_PC_PROFILING.md` 和对应 CSV/JSON。

## 关键机制边界

InfiniGen 的原始跨层预取、QUEST 的 Page 最大点积上界、本项目 O1 平均 Attention Mass 和跨帧预测是不同机制。所有实现与报告必须保持这些目标函数、信息可用时间和测量边界的区别，详见 `reports/V3_MVP03_PHASE0.md`。

复现命令见 `REPRODUCTION.md`。
