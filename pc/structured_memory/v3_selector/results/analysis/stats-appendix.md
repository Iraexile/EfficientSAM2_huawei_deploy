# V3B 统计附录

## 数据与口径

- 原始表：`results/raw/phase_b_cases.csv`，528 行；24 行 E0，504 行候选。
- Case 定义：Top-K/MTP × F7/F12/F17 × L0–L3。
- 候选在每个 Case、每个 B25/B50/B75 下均存在；R0 每格 3 个种子，其他方法每格 1 次确定性重放。
- 主误差为 `||O_candidate-O_E0||_F/(||O_E0||_F+1e-12)`，在原始 Output Projection 后计算；越低越好。
- Query-wise 分位数使用线性插值；最差 Query 坐标、P50/P90/P99/Max 均在原始逐行结果中。
- 完整 K/V 与 QK/PV 的理论 FLOPs 减少比例均为 `1-Nk_selected/Nk_base`；逻辑字节不是实际 DRAM 流量。
- S1 前景对齐后有 220 个前景 Token；本视频未触发前景为空分支。

## 配对、区间与重复测量

随机种子是同一 Case 的重复测量，不是独立视频或独立 Case。分析先在 Case 内对 R0 的三个种子求均值，再进行同 Case 配对。每个区间以 12 个 Case 为重采样单元，使用固定种子的 10,000 次百分位 Bootstrap。该区间只描述当前小样本的稳定性，不是跨视频总体泛化区间，也不是非劣效检验。

未执行显著性假设检验，因此没有 p 值或多重比较校正。报告使用效应差、Case 范围和胜出 Case 数，不把区间跨零解释为“证明无效”。

## B50 配对效应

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

## 秩相关与空间统计

Spearman 在 256 个 Block 的 O1/O2 分数上逐 Case 计算。层级均值为 L0 0.5872、L1 0.9128、L2 0.9589、L3 0.9750；这些 Case 来自同一视频，不作为独立视频推断。

空间统计保留前景、四邻域双侧边界和其他背景三类。O1/O2 Top-64 组成、Token 块聚集度、距离相关及连通指标位于 `results/locality/importance_summary.csv`。相关性不能证明空间前景是因变量，也不能证明实际访存局部性。

跨层 Jaccard 的源实现使用原始 Token 集合；对于固定 4×4 方法，每个 Block 都含相同 16 Token，因此与对应 Block 集合 Jaccard 等价。T0 是 Token 集合，不能与 Block 方法混作同粒度结构指标，故 B06 只展示 O1/O2/S1。

## O2 数值验证

协议分数为 `sqrt(sum_{query,channel}(o-o_-b)^2/Nq)`。96 个抽样 Block 使用真实删除后的 Attention 直接重算，最大绝对差 `1.4901161193847656e-08`，全部满足 `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`。O2 只是单 Block Ablation 排名，不是全局最优组合选择器。

## 缺失与未执行

- Mask IoU/Dice/Logits、Memory 漂移：Phase C 执行前为 NOT EXECUTED。
- 相邻帧 Temporal Jaccard、Working Set、Reuse Distance：NOT EXECUTED；F7/F12/F17 仅作非相邻描述。
- Latency、ABBA、Quality–Latency：Phase D 执行前为 NOT EXECUTED。
- GT J/F/J&F：N/A，无合法 GT。
