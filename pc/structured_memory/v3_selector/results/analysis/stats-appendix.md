# V3-MVP01 统计附录

## Phase B：数据与口径

- 原始表：`results/raw/phase_b_cases.csv`，528 行；24 行 E0，504 行候选。
- Case 定义：Top-K/MTP × F7/F12/F17 × L0–L3。
- 候选在每个 Case、每个 B25/B50/B75 下均存在；R0 每格 3 个种子，其他方法每格 1 次确定性重放。
- 主误差为 `||O_candidate-O_E0||_F/(||O_E0||_F+1e-12)`，在原始 Output Projection 后计算；越低越好。
- Query-wise 分位数使用线性插值；最差 Query 坐标、P50/P90/P99/Max 均在原始逐行结果中。
- 完整 K/V 与 QK/PV 的理论 FLOPs 减少比例均为 `1-Nk_selected/Nk_base`；逻辑字节不是实际 DRAM 流量。
- S1 前景对齐后有 220 个前景 Token；本视频未触发前景为空分支。

## Phase B：配对、区间与重复测量

随机种子是同一 Case 的重复测量，不是独立视频或独立 Case。分析先在 Case 内对 R0 的三个种子求均值，再进行同 Case 配对。每个区间以 12 个 Case 为重采样单元，使用固定种子的 10,000 次百分位 Bootstrap。该区间只描述当前小样本的稳定性，不是跨视频总体泛化区间，也不是非劣效检验。

未执行显著性假设检验，因此没有 p 值或多重比较校正。报告使用效应差、Case 范围和胜出 Case 数，不把区间跨零解释为“证明无效”。

### B50 配对效应

差值均为“左方法 Relative L2 − 右方法 Relative L2”，负数表示左方法更好。

| 策略 | 比较 | 均值差 | 95% Case Bootstrap 区间 | 左方法更好 Case |
|---|---|---:|---:|---:|
| Top-K | O1−R0 | -0.064417 | [-0.078460, -0.049436] | 12/12 |
| Top-K | O2−R0 | -0.068372 | [-0.084523, -0.051411] | 12/12 |
| Top-K | S1−R0 | +0.041347 | [-0.021473, +0.112180] | 6/12 |
| Top-K | T0−R0 | -0.099792 | [-0.126045, -0.072865] | 12/12 |
| Top-K | O2−O1 | -0.003955 | [-0.008110, -0.000219] | 4/12 |
| Top-K | T0−O1 | -0.035374 | [-0.059245, -0.014152] | 12/12 |
| Top-K | T0−O2 | -0.031419 | [-0.055305, -0.009068] | 12/12 |
| MTP | O1−R0 | -0.063742 | [-0.080463, -0.046523] | 12/12 |
| MTP | O2−R0 | -0.065544 | [-0.083739, -0.046096] | 12/12 |
| MTP | S1−R0 | +0.027773 | [-0.034729, +0.096349] | 6/12 |
| MTP | T0−R0 | -0.094866 | [-0.119600, -0.068532] | 12/12 |
| MTP | O2−O1 | -0.001802 | [-0.006509, +0.003489] | 7/12 |
| MTP | T0−O1 | -0.031123 | [-0.054000, -0.010754] | 12/12 |
| MTP | T0−O2 | -0.029321 | [-0.053542, -0.006305] | 12/12 |

全部 42 个配对比较（含 B25/B75）见 `results/summary/phase_b_paired_differences.csv`。Case 内 R0 均值及其他方法的逐 Case 数据见 `results/summary/phase_b_case_metrics.csv`。

## Phase B：秩相关与空间统计

Spearman 在 256 个 Block 的 O1/O2 分数上逐 Case 计算。层级均值为 L0 0.5872、L1 0.9128、L2 0.9589、L3 0.9750；这些 Case 来自同一视频，不作为独立视频推断。

空间统计保留前景、四邻域双侧边界和其他背景三类。O1/O2 Top-64 组成、Token 块聚集度、距离相关及连通指标位于 `results/locality/importance_summary.csv`。相关性不能证明空间前景是因变量，也不能证明实际访存局部性。

跨层 Jaccard 的源实现使用原始 Token 集合；对于固定 4×4 方法，每个 Block 都含相同 16 Token，因此与对应 Block 集合 Jaccard 等价。T0 是 Token 集合，不能与 Block 方法混作同粒度结构指标，故 B06 只展示 O1/O2/S1。

## Phase B：O2 数值验证

协议分数为 `sqrt(sum_{query,channel}(o-o_-b)^2/Nq)`。96 个抽样 Block 使用真实删除后的 Attention 直接重算，最大绝对差 `1.4901161193847656e-08`，全部满足 `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`。O2 只是单 Block Ablation 排名，不是全局最优组合选择器。

## Phase C：闭环数据与统计单元

- 原始逐帧表：`results/quality/per_frame_quality.csv`，6 条运行 × 18 帧，共 108 行。
- 反馈表：`results/quality/feedback_metrics.csv`；每条候选含 44 项 Attention 事件和 64 项生成 SMR Mask 事件，包含 Selector 启用前的一致性项。
- 运行汇总：`results/quality/closed_loop_summary.csv` 与 `results/quality/run_summaries.json`。
- 候选为 Top-K S1 B50、Top-K O1 B50、MTP S1 B50；每条只有一个确定性在线运行。帧和层属于同一视频轨迹，不作为独立视频或独立重复实验。
- Phase C 不计算 p 值、置信区间或跨视频泛化估计；逐帧曲线、均值、分位数、最小值和失败帧均为描述性统计。
- 主要参考为相同 SMR 策略的 E0，G0 Full 只作辅助参考。全视频统计使用 F0–F17；门槛统计只使用实际启用 Selector 的 F7–F17。

## Phase C：Mask、Logits、边界与空 Mask 约定

- 最终 Mask 由 `mask_logits > 0` 二值化；IoU 为交集／并集，Dice 为 `2×intersection/(candidate_area+reference_area)`。
- IoU/Dice 双空约定为 1，仅一者为空约定为 0。所有结果按此同一约定计算。
- 新增目标丢失定义为本帧候选 Mask 为空而同策略 E0 非空；持续目标丢失定义为至少连续 2 帧发生新增目标丢失。三条候选均无新增空 Mask 或持续目标丢失。
- Boundary F1 使用二值 Mask 边界，距离容差为 2 像素；双空边界为 1，仅一空边界为 0。它是相对参考的一致性指标，不是 GT Boundary F。
- Mask Logits Relative L2 为 `||logits_candidate-logits_E0||_2/(||logits_E0||_2+1e-12)`；Attention 与 Memory Encoder 输出漂移采用相同 Relative L2 形式。
- 面积误差保留 `candidate_area-reference_area` 的符号及相对值，避免绝对误差掩盖扩张与收缩方向。

## Phase C：恢复与反馈定义

- 恢复事件以单帧 IoU 重新回到 `>=0.98` 为标准；从首次低于门槛开始记录，到再次达到门槛结束。
- 三条候选从 F7 到 F17 每帧均低于 0.98，因此 `recovered_at_frame=None`、`frames_to_recovery=None`。Frame 14 后回升不等于达到恢复标准。
- 生成 SMR Mask 使用同策略 E0 的对应帧／层集合计算 Jaccard，同时记录保留 Token 数、新增数和淘汰数。
- O1 的 44 个事件均记录在线完整 Attention probe 的 Relative L2 与条件帧 Attention Mass；Block ID 来自候选当前状态，而非 P0 分叉后的状态。
- 质量运行记录的 wall time 只用于本地运行追踪，字段为 `wall_time_s_quality_only_not_profiling`。没有 CUDA Events、预热、ABBA 或重复正式采样，故不进入性能统计。

## 缺失、未执行与外推边界

- 相邻帧 Temporal Jaccard、Working Set、Reuse Distance：NOT EXECUTED；F7/F12/F17 仅作非相邻描述。
- Latency、ABBA、Quality–Latency：Phase D 因无质量合格候选而 NOT EXECUTED / SKIPPED BY PRESPECIFIED QUALITY GATE。
- GT J/F/J&F：N/A，无合法 GT。所有 IoU/Dice 只能称为相对 E0/G0 的一致性。
- 单视频、单条件帧、单模型与 FP32 PC 路径不足以支持跨视频、跨模型或移动 CPU/NPU 泛化。
