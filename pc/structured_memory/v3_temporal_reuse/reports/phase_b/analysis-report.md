# V3-MVP04 Phase B 严格分析：Causal Q2-RF

## Primary comparison question

在 D3 `[256,128,128,128]`、4×4 Blocks、L1/L2/L3 B2-r64/Q64 的固定条件下，只于 F7 进行一次因果 Q2 选择并在 F8–F17 复用其 IDs，能否在真实闭环中保持与 E0/D3 的分割一致性，并获得继续性能和独立视频研究的资格。

## Unit of analysis and evidence hierarchy

- B0 的冻结分析单位为 Frame×Layer，F7–F17×L1–L3 共 33 个 Case；它们来自既有 D3 冻结状态，不是 RF 自身闭环。
- B1/B2 的主要分析单位是真实 RF 视频的帧；质量门使用 F7–F17 共 11 帧。层漂移为 44 个 Frame×Layer 事件。
- 只有同一 bedroom18 序列的一次 RF 闭环，没有独立视频重复或 Ground Truth 质量实验。IoU 表示相对参考运行的一致性，不是数据集精度。
- 证据优先级为：因果来源与真实执行正确性、真实闭环质量、反馈漂移、冻结离线诊断。所有统计均为描述统计，不作推断统计或泛化声明。

## Protocol and causal control

旧 MVP03 B2 基由 F7/F8/F9 的 Q 做 SVD，并以这些帧的 Q/K 确定联合显著性，对 F7 首次选择含未来信息。Phase A 的 Q2-RF 因而只保留为同视频离线诊断，历史报告不改写。

本轮新基只使用真实 RF 路径的 F1–F6 Post-RoPE Q/K；F0 没有同定义 Memory Attention Q/K，不补造。每层按帧顺序连接 24576 个 Query，完整 SVD 后以变换坐标上的 `||Q_j||2×||K_j||2` 取 Top-64，再按坐标 ID 升序排列。F7 Metadata 只由当前 F7 条件 K 与该基建立；Q2 只消费 Q64、低维 Min/Max 和基，不读取完整 Attention Oracle。

B0 与 B1 两次独立运行所得三层 Basis 哈希完全相同。F0–F6 Masks/Logits 与 E0 逐位一致，条件 Memory 不变。F7 独立 Q/K Projection+RoPE 与 `condition_forward` 三层均逐位一致，最大绝对误差为 0。

真实 RF 中，L0 始终走原始完整路径；L1/L2/L3 各只有 F7 一次 Selector 调用，F8–F17 不读取当前 Q2/O1。11 个启用帧每层预算和跨层 Token 数固定，所有输出有限，未运行隐藏完整 Attention Probe。

## Claim candidates

### Observed：因果机制可执行，但冻结诊断不能替代真实反馈闭环

冻结 33 Case 中，相对当前 Q2 的 Recall@128 均值在 L1/L2/L3 分别为 0.973011/0.993608/0.988636；相对完整 Attention 输出的 Relative L2 均值为 0.117257/0.025611/0.056938。L1 明显最弱，最大完整输出误差为 F8-L1 的 0.126262。

F7 的 L1/L2 冻结集合与真实 RF 完全一致，L3 仅有 127/128 交集。差异来自上游轨迹：冻结 Case 保留历史 D3 上游输出，而真实 F7-L3 接收 RF-L2 的输出。该差异是闭环必要性的直接证据，不能通过强制跨轨迹集合相等来消除。

### Observed：真实 RF 未通过原始质量门或预登记探索性筛选

| 指标（F7–F17） | RF→E0 | D3→E0 | RF−D3 |
|---|---:|---:|---:|
| Mean IoU | 0.891175 | 0.947803 | -0.056627 |
| Median IoU | 0.952603 | 0.981843 | -0.029240 |
| Min IoU | 0.697226 | 0.694780 | +0.002445 |
| P10 IoU | 0.737960 | 0.919008 | -0.181048 |
| Mean Dice | 0.939336 | 0.971130 | -0.031794 |
| Mean Boundary F1（2 px） | 0.713766 | 0.873886 | -0.160120 |
| 新增完全目标丢失 | 0 | 0 | 0 |
| 连续 IoU<0.90 最大帧数 | 4 | 1 | +3 |

原始质量门要求 Mean IoU≥0.98、Min IoU≥0.90、无连续至少两帧新增完全目标丢失；RF 前两项失败，第三项通过。预登记探索性筛选中，Mean IoU 差和持续低 IoU 两项失败，Min IoU 差与目标丢失两项通过。因此探索性筛选整体 FAIL，且不代表部署质量。

最差帧为 F14，RF→E0 IoU=0.697226，D3→E0 为 0.694780。F14–F17 的 RF IoU 分别为 0.697226/0.737960/0.796126/0.858964，连续四帧低于 0.90；同期 D3 仅 F14 低于 0.90，后续恢复到 0.975590/0.961561/0.956936。

### Observed：退化伴随完整 Memory Attention 与 FIFO 反馈漂移，但不可全部归因于复用

RF→E0 的 Memory Encoder Relative L2 均值/最大值为 0.077253/0.127131，最终 Memory Attention 为 0.099195/0.109368；Generated/Consumed FIFO Jaccard 均值为 0.874999/0.899452。逐层整体 CA Relative L2 均值在 L0/L1/L2/L3 为 0.031992/0.132631/0.059124/0.074648。L0 没有局部压缩，其非零整体漂移来自前面层与历史状态，不是伪造的局部裁剪误差。

F7 尚未发生时间复用，RF IoU 已为 0.881755，低于 D3 的 0.919008。这说明 Q2 评分机制及因果校准本身已造成差异。由于没有新增 Q2-R1 闭环，RF−D3 同时包含评分机制、因果基和复用影响，不能将全部损失归因于固定 ID 复用。

## Analysis decision

Correctness=PASS；Quality=FAIL；Performance=NOT RUN；Generalization=NOT RUN。按预登记顺序，质量失败后不执行 B3/B4，不生成性能或泛化结论，也不以同视频重复运行冒充独立验证。

停止固定全集合复用路线。只保留一个后续假设：**L1 保持完整 256-Block 条件帧，L2/L3 才使用因果 Q2-RF**。该假设针对冻结与闭环均突出的 L1 风险，但尚未执行，不能预设质量或性能通过。
