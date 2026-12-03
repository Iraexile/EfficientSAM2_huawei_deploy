# Phase B Strict Analysis Report

## Primary comparison question

在 Top-K/MTP × F7/F12/F17 × L0–L3 的 24 组冻结 Trace 上，哪些可观测因素与 B50/B75 的局部 Attention 误差共同出现？本分析不回答下游 Mask 的因果敏感性。

## Unit of analysis and claim boundary

- Case 是归因汇总单位：2 种 SMR 策略 × 3 个帧 × 4 层，共 24 个；每层 6 个 Case。
- Query 是 Case 内技术观测，每 Case 4096 个；不视为独立视频样本。
- 所有汇总均为描述性统计。跨 Case 展示均值与最小–最大范围，不做跨视频显著性、非劣性或因果泛化。
- 没有 GT，没有新增视频 Trace，没有 Phase D、Profiling、SVD Selector 或加速结论。

## Claim candidates

### C-B1：L0 更依赖条件帧（observed，本视频冻结 Case 内稳定）

24/24 Case 的完整 Softmax 条件帧 Mass 均满足 L0 高于同 Case 的其他层。按层跨 6 Case：L0 均值 0.749259、范围 0.730374–0.774395；L1 0.400146，L2 0.310292，L3 0.231927。L0 最小值仍高于其他层最大值 0.475108。按 Token 数归一化后结论不变。

反对证据：无 Case 反例。缺失证据：其他视频、其他模型尺寸和干预后的新状态。

### C-B2：L0 的信息更分散（mixed，必须区分 Query 内与全局）

全局条件 Block 归一化熵均值为 L0 0.966537、L1 0.939370、L2 0.702635、L3 0.886811，L0 最高；达到全局 90% Mass 平均需要 198.67 Blocks，亦为四层最多。

但逐 Query 条件 Block 归一化熵为 L0 0.468101、L1 0.403656、L2 0.666242、L3 0.732745，L0 并不分散，反而低于 L2/L3；逐 Query 达到 90% Mass 的平均 Block 数为 L0 24.08、L1 17.18、L2 50.44、L3 81.05。

因此支持的是“L0 聚合需求全局分散”，不支持“L0 单个 Query 的 Attention 最分散”。

### C-B3：L0 的 Query 需求异质性最高（not uniquely supported）

B50 逐 Query 独立 Top-K 与共享集合的平均重合格为 L0 0.551517、L1 0.544344、L2 0.806439、L3 0.686713；L0 与 L1 接近，L1 略低。共享与独立选择的条件内 Mass Loss 差为 L0 0.313373、L1 0.399930、L2 0.026257、L3 0.080286，最大者是 L1。

64 个固定 8×8 Query Group 的 Top-K 并集在四层所有 Case 均覆盖全部 256 Blocks（Union Ratio=1），说明组间需求并不相同，但不构成 L0 特异性。邻近 Query 重合格高于远距离 Query，空间局部性存在。

### C-B4：L0 局部误差由多因素共同作用，首要伴随因素是高 Mass Loss（observed + mathematical identity）

B50 六 Case 均值：

| 层 | 全局 Mass Loss δ | Value Difference | 实际 Pre-proj Error | 原始输出范数 | Pre-proj Relative L2 |
|---|---:|---:|---:|---:|---:|
| L0 | 0.233385 | 1.638554 | 0.417496 | 2.091865 | 0.282159 |
| L1 | 0.086268 | 1.088465 | 0.076118 | 2.297369 | 0.058422 |
| L2 | 0.013137 | 3.947965 | 0.050925 | 2.392513 | 0.025264 |
| L3 | 0.031849 | 2.802070 | 0.081562 | 1.657033 | 0.056462 |

L0 的 δ 最大，Value Difference 不是最大；L2 的 Value Difference 最大但 δ 很小，实际误差仍低。L0 原始输出范数略低于 L1/L2，但高于 L3，因此相对误差分母不是 L0 相对误差最大的充分解释。恒等式 `o−oS=δ(oD−oS)` 已逐 Query 直接紧凑 Attention 验证，最大绝对偏差小于 4×10⁻⁶。

这些是共同出现因素与数学分解，不是独立因果贡献估计。

### C-B5：Output Projection 解释 L0 最大误差（not supported）

B50 Post-projection Relative L2 均值为 L0 0.267268、L1 0.058020、L2 0.027405、L3 0.049271。L0 的全局误差范数经 Projection 后相对 Pre-projection 略降；L2/L3 的放大更明显但绝对误差仍较低。所有 Case 的实测误差范数放大均不超过对应 `out_proj` Spectral Norm 上界。

### C-B6：L0 Q/K/V 更低维（opposed for the tested energy/rank definition）

L0 的 Q/K/V Effective Rank 均值分别为 103.31/92.51/30.95，均为四层最高；r=16 能量分别为 0.7139/0.7231/0.8905，均低于对应后续层。按该定义，L0 不是更低维，而是低秩能量集中较弱。此结果不等于 Attention Score 更难预测，也不授权 SVD Selector。

## Decision implication

Phase B 支持把“L0 高条件依赖 + 共享裁剪造成的高全局 Mass Loss”作为 Phase C 的优先因果检验对象，同时保留 Query Group/共享评分目标作为机制线索。它不支持仅凭冻结 Trace 直接保护 L0、进入等预算闭环或开发 SVD/QUEST。下一步只能是已授权的 F7/F14 单层干预。
