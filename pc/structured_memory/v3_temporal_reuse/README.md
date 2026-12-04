# V3-MVP04 Phase A：Temporal Selection Reuse

本目录仅分析 MVP03 已冻结的 O1/Q2 连续 Trace，评价降低 Selector 刷新频率能否保留重要 Blocks，并审计当前 Memory Preparation 是否具备跨帧物理复用条件。

- 基准 Commit：`92f444f3d2268b24d6b57ef19a65d71003445d00`。
- 固定 D3 `[256,128,128,128]`、4×4 Blocks、Top-K SMR；只分析 L1/L2/L3，每层 128 Blocks。
- R1/R2/R4/RF 每层分别调用 Selector 11/6/3/1 次；非刷新帧严格使用最近一次调度刷新的集合。
- 2 Trace × 4 Policy × 33 Case 共 264 行；33 个冻结 Case 均有完整 Q/K/V，因此执行了真实紧凑 Attention Replay，没有补采视频。
- 所有成本均来自 MVP03 历史测量并计入冷启动摊销，不是本轮 Profiling，也不是端到端延迟预测。
- MVP02 的 D3 分割质量 **FAIL** 与 MVP03 联合系统性能未获支持的结论保持不变。

## 核心观察

| Trace | Policy | Recall@128 均值 | 相对当前 Trace 输出 Relative L2 均值 | 含冷启动理论摊销 Selector CUDA ms/帧 |
|---|---|---:|---:|---:|
| O1 | R1 | 1.000000 | 0.000000 | 44.486693 |
| O1 | R2 | 0.991004 | 0.005745 | 24.265469 |
| O1 | R4 | 0.981534 | 0.010089 | 12.132734 |
| O1 | RF | 0.957386 | 0.016303 | 4.044245 |
| Q2 | R1 | 1.000000 | 0.000000 | 0.650766 |
| Q2 | R2 | 0.996212 | 0.004837 | 0.406006 |
| Q2 | R4 | 0.992661 | 0.008786 | 0.259150 |
| Q2 | RF | 0.984375 | 0.015183 | 0.161246 |

Q2-RF 是本轮唯一在 L1/L2/L3 的理论摊销值均低于 MVP03 Phase A 可用预算的配置，但其最差 Recall 为 F15-L1 的 0.953125，最大相对当前 Trace 输出漂移为 F16-L1 的 0.056514。Q2-R4 的 Recall 更高，但 L3 摊销成本仍超过预算。上述结果只支持保留一个后续闭环验证建议，不支持宣称系统加速或部署收益。

## Memory Preparation 审计

当前路径没有预分配连续输入 Buffer、条件帧固定物理区域、非条件帧独立物理更新或通用 Memory 版本失效检测。即使选择 ID 不变，条件 K/V Gather、完整紧凑 Pack 和 K/V Projection 仍逐次执行；时间位置与对象指针位置也随当前帧构造。冻结紧凑 Replay 的原坐标 RoPE Mask 已确认存在。逻辑字节计数不等于 DRAM 流量。

## 交付与复现

- 正式报告：`reports/V3_MVP04_TEMPORAL_REUSE_REPORT.md`。
- 严格分析包：`reports/phase_a/analysis-report.md`、`stats-appendix.md`、`figure-catalog.md`。
- 逐帧结果与汇总：`results/summary/`；验证门：`results/correctness/`。
- 复现顺序与预期输出见 `REPRODUCTION.md`。
- 按任务要求不生成图件；核心结论由表格和逐 Case CSV 支持。
- 本轮未执行新视频闭环、实际 Profiling、真实缓存、异步 Prefetch、V2 Storage、新 Kernel、移动端实验或训练。

---

# V3-MVP04 Phase B：Causal Q2-RF Closed-loop

Phase B 以 `7748c0b771b7af06cfcbcc38a1b43c08b283dded` 为基准，只验证因果 Q2-RF，不修改上述 Phase A 历史结论。

- 旧 F7/F8/F9 校准对 F7 含未来信息；本轮改用真实 F1–F6 Post-RoPE Q/K。
- B0 因果校准与 RoPE 逐位检查 PASS；B1 真实 18 帧闭环正确性 PASS。
- 质量 FAIL：RF→E0 Mean/Min IoU=`0.891175/0.697226`，F14 最差，F14–F17 连续四帧 IoU<0.90。
- RF 相对 D3 的 Mean IoU 差为 `-0.056627`，未通过预登记探索性筛选。F7 尚未复用就已下降，不能把全部差异归因于复用。
- Performance=NOT RUN，Generalization=NOT RUN；没有执行 B3/B4。
- 停止固定全集合复用，仅保留“L1 完整、L2/L3 Q2-RF”的一个未执行后续假设。

Phase B 正式报告位于 `reports/V3_MVP04_B_CAUSAL_CALIBRATION.md`、`V3_MVP04_B_CLOSED_LOOP.md` 和 `V3_MVP04_B_RESEARCH_DECISION.md`；严格分析包位于 `reports/phase_b/`。按任务边界不生成 Performance/Generalization 报告或图件。
