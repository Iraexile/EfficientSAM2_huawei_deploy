# Phase A 严格分析：D3 固定压缩是否产生可用时间预算

## Primary comparison question

在相同 D3 当前 Q、原始 Memory、历史 SMR 集合、对象指针和已记录 Block IDs 下，真实 Gather + 紧凑 Attention（A1）相对原始完整条件帧路径（A0）是否降低执行时间；在线 O1 完整 probe（A2）需要多少额外成本。

## Unit of analysis and evidence hierarchy

- 主要分析单位是单一冻结状态内的 CUDA Event 技术重复样本，不是独立视频或独立随机种子。
- 正式证据：F7 的 L1/L2/L3，A0/A1 三轮 ABBA，每个 Variant 每层 60 个正式样本。
- 稳健性证据：F7/F12/F17 × L0–L3 的快速筛选，每 Case/Variant 10 个样本。
- 外部边界：bedroom18 真实视频，每个 Variant 3 次平衡顺序运行；18 帧、17 次 Memory Attention 调用。
- 诊断证据：与正式计时分离的逐阶段同步路径和单次 torch.profiler 调用。

## Claim candidates

### Observed：固定 ID 重放等价

44 个 Events 的 Block IDs、SMR Mask、历史计数、对象指针计数和 Nk 一致；99 项 CA/层/最终 Memory Attention 输出、64 项生成 FIFO 和 18 帧最终 Mask 均逐位一致。条件 Memory 前后 SHA-256 相同。该结果支持使用固定 ID 重放估计 D3 的计算潜力。

### Observed：F7 正式均值为正，但样本间有波动

| 层 | A0 均值 ms | A1 均值 ms | T_available 均值 ms | 均值加速比 | 配对差 SD ms | 正配对数 / 60 |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 5.443081 | 5.159049 | 0.284032 | 1.055055× | 0.997048 | 44 |
| L2 | 5.200162 | 4.811805 | 0.388357 | 1.080709× | 0.632449 | 52 |
| L3 | 4.938567 | 4.740122 | 0.198446 | 1.041865× | 0.763688 | 51 |

这些是同机技术重复的描述统计。未执行显著性检验，不将均值正收益提升为普遍或统计显著结论。

### Observed：快速筛选否定普遍加速

9 个压缩 Case 中仅 F7-L1 和 F12-L1 的 A0−A1 均值为正；其余 7 个非正。L0 全量路径控制也随运行顺序产生波动，说明机器状态噪声不可忽略。

### Observed：在线 O1 远超剩余预算

9 个压缩 Case 的 A2/A1 平均耗时比为 7.94–12.45×，A2−A1 为 42.00–48.26 ms。继承的 `oracle_scores` 同时计算 O2，含 128 次 denominator 标量读取；这些成本没有被隐藏。A2 是 Oracle 对照，不是低成本 Selector。

### Observed：不同真实视频边界方向不一致

最新三次平衡顺序运行中，E0−Fixed 的整段视频 Wall 为 +14.652367 ms，而完整 Memory Attention 每个活跃调用为 −0.101428 ms。完整 MA 边界没有正收益，不能用单层或整段视频结果替代它；三个边界不可相加。

## Analysis decision

H1 只获得有限、条件性的支持：真实压缩能降低部分冻结 Case 的平均耗时，但不是普遍加速，且完整 MA 边界为负。按协议继续低成本冻结数学诊断，暂停实际系统实现。D3 的 MVP02 质量判定仍为 FAIL；本阶段不重跑质量验收，也不宣称部署质量合格。
