---
type: final-results-report
date: 2026-12-04
experiment_line: EfficientSAM2-V3
round: 3
status: complete-stopped-after-phase-d
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - V3-MVP02 frozen D3 quality FAIL
  - V3_MVP03_PHASE0.md
  - V3_MVP03_A_PC_PROFILING.md
  - V3_MVP03_B_SKEWING.md
  - V3_MVP03_C_QUEST.md
  - V3_MVP03_D_ACCESS_PREDICTION.md
---

# EfficientSAM2 V3-MVP03 最终报告

## 1. 结论

V3-MVP03 已按固定协议完成 Phase 0、A、B、C、D。研究没有发现支持当前系统实现或 Phase E 的联合证据：固定 D3 在部分冻结单层状态有小幅平均时间余量，但收益不稳定；SVD 低维表示有效；QUEST 上界与残差公式具有数学价值，却没有恢复 O1 集合，完整 Selector 成本全部超过预算；跨帧与层间访问具有同视频局部性，但缓存预取没有减少净新增准备事件，完整 Repack 也仍未消除。

因此，本轮在 Phase D 后停止，保留所有负面结果，不进入 Phase E，不实现真实异步 Prefetch、V2 Storage、新 Kernel、移动端部署或训练。D3 `[256,128,128,128]` 仅作为探索性基线，MVP02 分割质量 **FAIL** 原样保留。

## 2. 证据范围与共同边界

- 实验基于 bedroom18 固定序列与 D3 探索性基线；Block 为 4×4 Token，L1/L2/L3 各保留 128 Blocks。
- Phase A 的固定 ID 路径通过逐位等价门：44 个 Events、99 项中间输出、64 项生成 FIFO 和 18 帧最终 Mask 一致，条件 Memory 未修改。
- Phase B/C 使用 F7–F9 校准、F12–F17 评价；Phase B 有 18 个评价 Case，Phase C 有 18 Case、144 次真实紧凑 Replay。
- Phase D 覆盖 F7–F17 × L1–L3 共 33 Case，包含 198 行时间预测、99 行层间诊断和 1584 行缓存仿真；O1 与 Q2 Trace 始终分离。
- 全部 12 项数学与缓存契约测试通过，Phase A 跨结果一致性验证通过，Phase C/D 正确性门均为 PASS。
- 技术重复不是独立视频样本；所有统计均为描述统计，不做推断显著性、跨视频、跨模型或跨硬件泛化。
- 逻辑 FLOPs、字节数、驻留命中和准备事件不等于实测 DRAM 流量或系统延迟。不同单层、完整 Memory Attention 和视频边界不可相加。

## 3. H1：D3 缩短 K/V 能否降低 Dense Attention 时间

**判定：有限、条件性支持；不是普遍加速。**

F7 正式 ABBA 中，L1/L2/L3 的 A0−A1 CUDA 均值分别为 +0.284032/+0.388357/+0.198446 ms，对应 1.055055×/1.080709×/1.041865×。A1 已包含真实 Gather、Concat/Pack、Q/K/V Projection、RoPE、完整 Attention 和 Output Projection，说明真实缩短 K/V 在这些冻结状态具有计算潜力。

但配对差 SD 分别为 0.997048/0.632449/0.763688 ms，均大于对应均值，且最小差均为负。9 个快速压缩 Case 只有 2 个均值为正；完整 Memory Attention 每个活跃调用的 E0−Fixed 为 −0.101428 ms。整段视频 Wall 的 +14.652367 ms 不能抵消或改写完整 MA 的负结果。

在线 O1 也不可行：A2/A1 快速均值比为 7.935811–12.452401×，A2−A1 为 41.999676–48.255654 ms。H1 只证明某些固定 ID 单层路径存在时间余量，不证明加入 Selector 后的端到端加速。

证据：`V3_MVP03_A_PC_PROFILING.md`、`results/summary/phase_a_analysis_summary.json`。

## 4. H2：正交变换及联合 Q/K 特征选择能否改善低维 Score

**判定：SVD 部分获得同视频支持；联合重排的增量仅限幅值和尾部，不支持普遍排序增益。**

r=32/64 时，B0 原始坐标的 Score Relative L2 为 0.520408/0.347661；B1 SVD 降至 0.110706/0.042806，B2 联合重排降至 0.096742/0.040186。B1/B2 的 Query Top128 Token Recall 为 0.9136–0.9673，明显优于 B0 的 0.632718/0.774676。21 项完整正交变换检查全部通过，证明完整变换保持点积；截断误差另行报告。

B2 相对 B1 在全部 36 个同 Case 配对中降低 Score Relative L2，但平均 Query Top128 Recall 变化仅 −0.000158/−0.000260，Query Top8 Block Recall 变化为 −0.000556/−0.000402。B2 不能宣称比单纯 SVD 截断具有更好的平均排序能力。单 Query 最小召回仍明显低于均值，且理论 FLOPs 减少不是实测加速。

证据：`V3_MVP03_B_SKEWING.md`、`results/summary/phase_b_score_metrics.csv`、`phase_b_transform_checks.csv`。

## 5. H3：QUEST Metadata 能否以较低代价近似重要 Block 选择

**判定：相对随机与数学诊断有支持；“较低代价”及实际性能假设失败。**

真实紧凑 Replay 中，Q1_Q64/Q2/Q3 的 O1 Recall@128 分别为 0.857639/0.839844/0.839410，明显高于随机 R0 的 0.509549；Output Relative L2 分别为 0.055190/0.062163/0.062889，优于 R0 的 0.103798。但候选没有恢复 O1，Q3 残差补偿也没有改善平均集合、Mass 或输出。

误差来源不能混为一谈：X1_Q4096 与 O1 的 Recall 已为 0.851997，显示最大点积目标与 O1 平均 Mass 存在目标失配；Q1_Q4096 与 X1_Q4096 的 Recall 为 0.838542，显示 QUEST 松弛；Q2 与 X1_Q64 的 Recall 为 0.860677，显示低维表示还引入集合误差。上界成立不等于 Top-K 正确。

成本门明确失败：Q2 在 L1/L2/L3 的 Selector CUDA 均值为 0.547424/0.515395/0.552595 ms，均超过 Phase A 的 0.284032/0.388357/0.198446 ms 预算；12 个 Method×Layer 组合全部超预算，且这些正式均值尚未包含摊销初始化。最差尾部也仍存在，例如 F16-L1 X1_Q64 的 Output Relative L2 为 0.157589、O1 Recall 为 0.554688。

证据：`V3_MVP03_C_QUEST.md`、`results/summary/phase_c_replay_metrics.csv`、`phase_c_bound_metrics.csv`、`phase_c_selector_cost_summary.csv`。

## 6. H4：低维 Metadata 加残差能否建立完整最大点积上界

**判定：公式层面支持，观测验证通过；保证范围必须严格限定。**

对正交列基投影 \(P=R_rR_r^\top\)，Q3 使用

\[
U_b^{(r)}(q)=\sum_j\max(\hat q_j\hat m_{b,j},\hat q_j\hat M_{b,j})
+\|(I-P)q\|_2\rho_b,
\qquad
\rho_b=\max_{k\in B_b}\|(I-P)k\|_2.
\]

低维 QUEST 项界定投影部分，Cauchy–Schwarz 残差项界定正交补部分，因此该公式提供完整空间 Block 最大点积上界。Q1/Q3 在已评价 Case 中未观测到违反；Q3 的 Mean Gap 为 3.666441，仍说明上界松弛，不保证 Top-128 排名正确。

Q2 不含残差项，仅对低维子空间上界有保证；即使观测中完整空间也未违反，也不能提升为完整空间定理。Q64 的上界只适用于 64 个均值代表向量，不构成组内逐 Query 保证。27 项 Key/Metadata 不变性检查仅覆盖已观测九帧，不能推广到条件更新或其他视频。

证据：`V3_MVP03_C_QUEST.md`、`tests/test_math_reference.py`。

## 7. H5：重要 Block 是否具有时间或层间可预测性

**判定：同视频、固定序列范围内支持；不泛化，也不构成延迟收益。**

热启动 F8–F17 的 Q2-T0/T1/T2 Recall@128 为 0.992448/0.989062/0.992448，O1-T0/T1/T2 为 0.983333/0.970052/0.838281。含 F7 冷启动后，Q2 三者降至 0.902225/0.899148/0.902225，O1 降至 0.893939/0.881866/0.762074；F7 空预测必须计为 128 Miss。

T1 没有优于简单 T0。T2 对 Q2 与 T0 在全部 33 Case 中集合完全相同，因为二者都由同一上一帧 Q64/Q2 Score 决定；T2 只有重算成本，没有信息增量。最差热启动 O1-T2 为 F10-L1，Recall 0.648438、45 Miss，显示层间和方法间差异。

层间真实顺序为 `layer_input → Self-Attention 残差 → norm2 → q_proj → RoPE`。E1 在目标 Self-Attention 前使用 `q_proj(norm2(layer_input))` 与 RoPE，Query/Q64 Score Relative L2 为 0.201565/0.121632，对实际 Q2 Recall 为 0.967330，优于省略 LayerNorm 的 E0。E1 最差 Q2 为 F8-L1 的 0.921875，对 O1 Recall 仅 0.847538。E2 的 33 Case 投影前输入逐位匹配，但完成 Self-Attention 后提前量为零。E1 只有结构提前量，没有实测延迟或可重叠时长。

证据：`V3_MVP03_D_ACCESS_PREDICTION.md`、`results/summary/phase_d_prediction_summary.csv`、`phase_d_layer_prediction_summary.csv`。

## 8. H6：历史访问能否减少关键路径新增数据准备

**判定：未支持。高命中没有转化为净准备量收益，完整 Repack 仍存在。**

Q2、容量 128、C1 下，无预取的 Hit Rate/New Prepare Events 为 0.899384/12.878788；T0 为 0.902225/13.272727，T1 为 0.897017/15.393939。T0 虽略减少 Demand Miss，却因准备非需求 Block 而增加总准备事件；T1 连命中也未改善。容量 192 时，Q2 的 C1/C2 与所有 Prefetch 模式均为 Hit 0.905540、New Prepare Events 12.090909，与无预取相同。

O1 也未形成净收益：容量 128、C1 下，无预取/T0/T2 的 New Prepare Events 为 14.515152/15.181818/64.393939；容量 192 时，无预取/T0/T1 均为 12.545455，T2 为 14.030303。C0 无预取每帧 Miss 128；有预取只移动准备时点，平均总准备事件不低于 128。

每帧 Active Set 始终是真实需求 128 Blocks，Resident/Prefetched 不改变计算集合。每帧完整 Repack 的逻辑量为原始 64 维 Memory 524,288 bytes、逐层投影后 K/V 4,194,304 bytes。Q2 在 L1/L2/L3 的有限复用距离中位数均为 0，但最大值为 134/129/128，局部性与长尾并存。上述均为逻辑计数，不是 DRAM 流量、真实 Cache Hit 或异步延迟。

证据：`V3_MVP03_D_ACCESS_PREDICTION.md`、`results/summary/phase_d_cache_summary.csv`、`phase_d_reuse_summary.csv`。

## 9. 综合判定与停止条件

| 假设 | 最终判定 | 不能外推的结论 |
|---|---|---|
| H1 | 特定冻结单层边界有限支持 | 普遍、端到端或在线 Selector 加速 |
| H2 | SVD 支持；B2 仅幅值/尾部增量 | 联合重排普遍提高平均 Recall |
| H3 | 优于随机；低成本与性能 FAIL | 当前实现可实际加速或恢复 O1 |
| H4 | Q3 完整空间公式支持；观测通过 | Q2 完整空间保证、Q64 逐 Query 保证或 Top-K 保证 |
| H5 | 同视频时间局部性与 E1 结构提前量支持 | 跨视频泛化、实测延迟或异步重叠收益 |
| H6 | 未支持 | 高命中即可减少净准备量、省略 Repack 或加速系统 |

Phase C 已触发“Selector 成本超过计算节省”的停止规则；Phase D 又显示“高驻留命中仍需完整 Repack”，且净新增准备量没有下降。多个机制没有形成可联合验证的正面系统证据，因此最终决策为 **停止并提交审核**。

## 10. 失败原因与局限

1. **目标失配**：QUEST 最大点积与 O1 平均 Attention Mass 不是同一目标。
2. **上界松弛与低维误差**：上界正确不保证集合正确；Q3 的残差补偿没有带来平均 Replay 增量。
3. **实现成本**：完整 Selector 的投影、Metadata、Softmax、TopK、同步与索引成本超过可用时间预算。
4. **测量边界不稳定**：单层、完整 MA 和视频 Wall 的结果方向并不一致，技术重复波动不可忽略。
5. **访问冗余与 Repack**：预取可移动准备时点，却增加总准备事件；驻留没有消除紧凑 Tensor 重建。
6. **泛化不足**：仅同视频、固定模型、固定序列和单 PC 环境，无独立视频、模型、硬件或种子证据。
7. **质量边界**：D3 的 MVP02 质量 FAIL 不变；本轮没有重新评价或改善部署分割质量。

## 11. 若未来重新开启的最小验证

当前不执行以下事项，仅记录审核后的最小验证顺序：

1. 先以独立单层原型验证能否避免每帧完整 Repack，并在不计未来信息的条件下形成真实可重叠区间；若不能，停止 Prefetch/Cache 方向。
2. 只有当完整 Selector 在完整 MA 边界内稳定低于实测预算时，才重新评价在线选择；不以低维 FLOPs 或逻辑字节替代真实成本。
3. 在任何候选视频闭环前，先另行确定质量门槛并使用独立视频验证；D3 质量 FAIL 未解决前不作部署结论。

## 12. 交付索引

- 阶段报告：`V3_MVP03_PHASE0.md`、`V3_MVP03_A_PC_PROFILING.md`、`V3_MVP03_B_SKEWING.md`、`V3_MVP03_C_QUEST.md`、`V3_MVP03_D_ACCESS_PREDICTION.md`。
- 严格统计：各阶段 `reports/phase_*/analysis-report.md` 与 `stats-appendix.md`。
- 正确性：`results/correctness/`；描述统计与逐 Case 数据：`results/summary/`。
- 复现：`../REPRODUCTION.md`；数学与缓存契约：`../tests/`。
- 大型原始 Tensor、Trace 和预测集合仅保留在未提交的 `results/raw/`；本最终报告不新增图件，未执行 Phase E。
