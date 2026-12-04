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
| Phase C | 完成；成本 FAIL | 27 项 Key 不变性检查；18 Case、144 次真实紧凑 Replay；12 个成本组合全部超预算 |
| Phase D | 完成；H6 未支持 | 33 个 Trace Case、198 行时间预测、99 行层间诊断、1584 行缓存仿真；12 项数学与缓存契约测试通过 |

Phase 0–D 已全部完成，总报告见 `reports/V3_MVP03_FINAL_REPORT.md`。Phase C 的 Selector 成本 FAIL 与 Phase D 的净准备量无收益同时满足停止条件，本轮止于 Phase D，不进入 Phase E。

## Phase D 结论边界

- 热启动 Q2-T0/T1 的 Recall@128 为 0.992448/0.989062，O1-T0/T1 为 0.983333/0.970052；F7 冷启动单列，不能据此推广到跨视频泛化。
- E1 使用目标层 `q_proj(norm2(layer_input))` 与 RoPE，在目标 Self-Attention 前有结构提前量，对实际 Q2 的 Recall 为 0.967330；未测延迟或可重叠时长。
- 128 容量下，预取的小幅命中提升伴随更多总准备事件；192 容量下 Q2 的各预取模式与无预取相同，H6 的净准备量收益未获支持。
- Active Set 始终为真实需求的 128 Blocks；每帧完整 Repack 仍存在，逻辑字节不等于 DRAM 流量。
- 详见 `reports/V3_MVP03_D_ACCESS_PREDICTION.md`；按当前交付要求不新增 Phase D 图件。

## Phase C 结论边界

- 原始条件 K 与 RoPE 后投影 K 在已观测九帧中逐位不变，Metadata 复用仅限该验证范围。
- Q1/Q3 未观测到上界违反；Q2 仅保证低维子空间上界，Q64 仅保证均值代表向量。
- Q3 相对 Q2 没有平均集合或输出增益；目标失配、QUEST 松弛和低维表示均贡献误差。
- 当前 Selector 的全部 Method×Layer 组合超过 Phase A 预算，不支持实际加速宣称。
- 详见 `reports/V3_MVP03_C_QUEST.md`；按当前交付要求不新增 Phase C 图件。

## Phase A 结论边界

- 固定 ID 重放的 44 个 Events、99 项中间输出、64 项生成 FIFO 和 18 帧最终 Mask 均通过一致性检查。
- F7 的 L1/L2/L3 正式 A0/A1 均值差分别为 +0.284032/+0.388357/+0.198446 ms，但配对差波动明显。
- 9 个快速压缩 Case 仅 2 个均值预算为正，不能宣称普遍加速。
- 在线 O1 的 A2 probe-inclusive 成本为 A1 的约 8–12 倍，不是低成本 Selector。
- 单层、完整 Memory Attention 和整段视频是不同边界，不可相加；最新结果详见 `reports/V3_MVP03_A_PC_PROFILING.md` 和对应 CSV/JSON。

## 关键机制边界

InfiniGen 的原始跨层预取、QUEST 的 Page 最大点积上界、本项目 O1 平均 Attention Mass 和跨帧预测是不同机制。所有实现与报告必须保持这些目标函数、信息可用时间和测量边界的区别，详见 `reports/V3_MVP03_PHASE0.md`。

复现命令见 `REPRODUCTION.md`。
