# Phase B Statistics Appendix

## Sample structure

- 24 frozen cases: Top-K/MTP × Frames 7/12/17 × Layers 0–3.
- 4096 queries per case; 98,304 case-query observations across all cases, or 24,576 per layer across six cases.
- B50/B75 each have 48 case-budget summaries; no new parameter sweep.
- No held-out videos, seeds or independent biological/statistical replicates. No p-values, confidence intervals or non-inferiority tests are appropriate.

## Definitions

1. **Full-softmax source mass**：完整 Key 维度 Softmax 后，对来源区域求和；分母包含所有条件、历史、最近帧和对象指针 Key。
2. **Mass per token**：逐 Query 来源 Mass 除以来源 Token 数，再按 Case 汇总。
3. **Condition-normalized mass**：条件帧内部重新归一化，仅用于熵、Top-K 覆盖和共享/独立需求比较。它与完整 Softmax 的全局 Mass Loss 不同。
4. **Entropy**：自然对数 Shannon Entropy；Normalized Entropy 除以 `log(4096)` 或 `log(256)`；Effective Count 为 `exp(entropy)`。
5. **Shared O1**：所有 Query 的平均条件 Token Mass，再按固定 4×4 Block 求和并统一排序。
6. **Query-independent diagnostic**：每个 Query 独立排序，仅作离线参照，不是可部署方法。
7. **Query overlap/Jaccard**：同预算 Top-K 集合的交集/预算与交集/并集。邻近为水平或垂直 1 Token；远距离为水平、垂直或对角 32 Token。
8. **Group**：64 个不重叠 8×8 Query Window；组内 Block Mass 求和后选择 Top-K。
9. **Error identity**：`δ=sum(Dropped A)`，`oD` 为被排除条件 Key 的归一化 Value 输出，`oS` 为直接紧凑 Attention 输出；验证 `||o−oS||=δ||oD−oS||`。
10. **Relative L2**：全局或逐 Query 误差 L2 范数除以原始输出 L2 范数；零分母单独计数，不做除零。
11. **Effective Rank**：奇异值归一化分布的熵指数；能量使用奇异值平方。
12. **Token cosine**：每隔 8 个 Token 取一个，共 512 个；上三角排除自相似，非全 4096² 对。
13. **History labels**：`history_0` 至 `history_4` 是五段紧凑历史区的时间顺序边界；不是额外推断的语义角色。

## Numerical validation

- 24/24 完整 Attention 输出与冻结 `ref_0.bin` 逐位一致。
- 来源 Mass 逐 Query 求和与 1 的最大绝对误差为 `4.76837158203125e-07`。
- 48/48 B50/B75 紧凑重放完成；零 δ、零 Pre-projection 分母和零 Post-projection 分母均为 0。
- 误差恒等式最大绝对偏差小于 `4e-06`，运行门槛为 `<1e-4`。
- 每个 Case 的 Projection 误差放大均通过 `||W_O Δo|| / ||Δo|| <= ||W_O||_2` 数值上界检查。
- 所有 24 组 `5×4096` 历史 Mask 的保留数与 `status.json::mask_kept` 一致，紧凑 K/V 长度一致。

## Descriptive uncertainty and effect reporting

图中线条为六 Case 均值，阴影为最小–最大范围，不是置信区间。文本优先给出实际效应量与范围，不以形容词替代。逐 Case 分位数与合并 Query 分位数不混用；表内 `mass_loss_*`、`value_difference_*` 等为先逐 Case 计算再跨 Case 平均的指标。

## Missing evidence

- 其他视频、其他对象类别、模型尺寸与 Checkpoint。
- 局部误差传播到后续层、Decoder Logits 和 Mask 的因果结果。
- 跨帧 Memory/FIFO 反馈下的质量与恢复。
- 任何实际延迟、吞吐、内存收益或移动端结论。
