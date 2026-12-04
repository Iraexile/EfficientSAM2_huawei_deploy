# V3-MVP04 Phase B：Q2-RF Closed-loop 报告

## 结论

**真实因果闭环正确性 PASS；原始质量门 FAIL，预登记探索性质量筛选 FAIL。B3/B4 未执行。**

## 1. 实际执行路径

候选固定为 D3 `[256,128,128,128]`、4×4 Blocks、L1/L2/L3 B2-r64/Q64。RF 自己从 F0 运行，使用 F1–F6 当前状态建立因果基，F7 每层只选择一次，F8–F17 固定复用该层 F7 Block IDs。正式 Attention 使用完整 256 维 K/V；主 Attention 的 Projection 重复保留，本轮没有 Payload Reuse。

F7 的选择只使用无 Attention 的 Q/K Projection+RoPE、Q64 和低维 Metadata。后续帧不计算当前 Q2/O1 辅助选择，不读取冻结 D3 的后续状态、Logits 或 FIFO。L0 始终走原始完整路径。

正确性检查全部通过：18 帧、44 个层事件、每帧跨层 10240 条件 Tokens、仅 3 次 F7 Selector、后续 IDs/哈希与 F7 一致、F0–F6 与 E0 逐位一致、条件 Memory 不变、输出有限、Full Oracle=0。

## 2. 质量主结果

质量参考是相对 E0 的 Mask 一致性，不是 Ground Truth 精度。

| F7–F17 指标 | RF→E0 | D3→E0 | RF−D3 |
|---|---:|---:|---:|
| Mean IoU | **0.891175** | 0.947803 | **-0.056627** |
| Median IoU | 0.952603 | 0.981843 | -0.029240 |
| Min IoU | 0.697226 | 0.694780 | +0.002445 |
| P10 IoU | 0.737960 | 0.919008 | -0.181048 |
| Mean Dice | 0.939336 | 0.971130 | -0.031794 |
| Mean Boundary F1（2 px） | 0.713766 | 0.873886 | -0.160120 |
| Mean Logits Relative L2 | 0.303463 | 0.101325 | +0.202137 |
| 新增完全目标丢失数 | 0 | 0 | 0 |
| 最大连续 IoU<0.90 | **4** | 1 | +3 |

原始质量门为 Mean IoU≥0.98、Min IoU≥0.90、无连续至少两帧新增完全目标丢失。RF 前两项失败，目标丢失项通过。

探索性筛选的四项结果：

1. Mean IoU 差≥−0.01：**FAIL**，实际 −0.056627。
2. Min IoU 差≥−0.02：PASS，实际 +0.002445。
3. 新增完全目标丢失不超过 D3：PASS，双方均为 0。
4. 无连续至少两帧 RF IoU<0.90：**FAIL**，F14–F17 连续四帧。

因此整体探索性筛选 FAIL；即使个别指标通过，也不构成部署合格。

## 3. 最差帧与时间过程

| Frame | RF IoU | D3 IoU |
|---:|---:|---:|
| F7 | 0.881755 | 0.919008 |
| F8 | 0.970831 | 0.983998 |
| F9 | 0.967987 | 0.988090 |
| F10 | 0.986091 | 0.991238 |
| F11 | 0.977422 | 0.981843 |
| F12 | 0.975965 | 0.987662 |
| F13 | 0.952603 | 0.985125 |
| F14 | **0.697226** | 0.694780 |
| F15 | **0.737960** | 0.975590 |
| F16 | **0.796126** | 0.961561 |
| F17 | **0.858964** | 0.956936 |

RF 和 D3 的最差帧均为 F14，但 D3 在 F15 恢复，RF 没有。F14 仅作审查，没有据此调参。

F7 尚未复用就已低于 D3，说明评分机制和因果校准已带来差异。没有新增 Q2-R1 闭环，因此 RF−D3 不能被解释为纯时间复用效应。

## 4. Memory 与反馈漂移

RF→E0 的 Memory Encoder Relative L2 均值/最大值为 0.077253/0.127131；最终 Memory Attention 为 0.099195/0.109368。Generated FIFO Jaccard 均值/最小值为 0.874999/0.563218，Consumed FIFO 为 0.899452/0.746575。

| Layer | Overall CA Relative L2 Mean | Overall Layer Output Relative L2 Mean |
|---:|---:|---:|
| L0 | 0.031992 | 0.018744 |
| L1 | 0.132631 | 0.067107 |
| L2 | 0.059124 | 0.071463 |
| L3 | 0.074648 | 0.075714 |

L0 的局部裁剪误差按原路径定义为零，非零整体漂移来自上游和历史反馈。真实 RF 没有为评价增加 Full Oracle，因此不伪造 L1–L3 的局部完整 Attention 误差；此处只报告实测整体漂移。

## 5. 门控动作

因果性 PASS 且正确性 PASS，但探索性质量筛选 FAIL，所以 Performance=NOT RUN、Generalization=NOT RUN。未生成性能或泛化报告，未执行 CPU/NPU、缓存、异步 Prefetch 或额外视频实验。

独立 NPZ/CSV/JSON 复核为 PASS，逐帧 IoU 重算与 CSV 最大绝对误差为 0。详见 `phase_b_quality_gate.json` 和 `phase_b_independent_validation.json`。
