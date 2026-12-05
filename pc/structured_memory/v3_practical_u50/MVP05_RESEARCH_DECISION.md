# V3-MVP05 研究决策

生成时间：2026-12-05T11:42:45.447447+00:00。Phase A/B 均按各自独立证据验收；本文件不替代两份详细报告。

## 五个最终问题

### 1. 修正空间 Block 映射并采用真实输入后，U50 是否仍有稳定 CPU 性能收益？

**不能宣称四 Case 稳定收益。** blackswan、dogs-jump、cows 三轮均满足 `T_budget_10>0`，bike 三轮为 −137.472、−207.377、+105.849 ms，未通过。结论只覆盖真实四层固定 Shape 重放，不是完整在线系统。

### 2. 动态 Block IDs 的数据准备成本是多少？

A3−A2 的逐轮观测范围为 **-686.905 至 +439.101 ms**，受显著运行漂移影响，不能给出跨 Case 稳定的单一纯动态 IDs 成本。相对稳定的 blackswan 三轮为 +3.814、+5.876、−8.520 ms。以上不含在线评分或 IDs 主机到设备传输。

### 3. S64/S256 能否减少评分计算并保持真实分割质量？

Train 冻结 `U50-S64`；Val 筛选为 PASS。评分 QK 相对 O1 的理论减少比例见 Phase B 报告，质量结论仅覆盖本轮数据与阈值。 24 个冻结 Case 和新旧 O1 F0–F7 逐位对拍均通过；采样候选的质量由自身完整闭环决定，而非 Recall 单独决定。

### 4. 实际在线 Selector 还剩多少可用时间预算？

| case_id          |   conservative_round |   conservative_T_available_ms |   conservative_T_budget_10_ms | all_three_rounds_budget_10_positive   |
|:-----------------|---------------------:|------------------------------:|------------------------------:|:--------------------------------------|
| bike_f07_o0      |                    2 |                       164.101 |                      -207.377 | False                                 |
| blackswan_f25_o0 |                    2 |                       538.51  |                        97.532 | True                                  |
| dogsjump_f33_o2  |                    2 |                       531.55  |                        93.7   | True                                  |
| cows_f52_o0      |                    3 |                       546.022 |                       106.532 | True                                  |

这些只是 A0/A3 重放留下的最保守理论预算。真实 Selector 的评分、Projection、Softmax、Reduction、Top-K、IDs 准备与传输均须另行扣除；本轮没有其实测 CPU 延迟，所以净剩余预算仍为 **未知**。

### 5. 是否值得进入 Phase C，实施完整在线 CPU 系统？

**当前不进入，暂停审核。** 总性能门槛未通过，且净在线成本未知。采样质量结果不会抵消 bike 的负面轮次，也不会把 GPU 闭环耗时或理论 FLOPs 转化为 Mate 80 收益。

## 保留事项

- 保留 MVP01–MVP04、Phase A 及本轮全部历史与负面结果。
- 不扩展 SVD/QUEST、Temporal Reuse、Cache/Prefetch、Group-wise、物理 Block-major Bank、NPU、新 GPU Kernel 或新预算搜索。
- 若后续获准继续，首先需要审核真实在线 CPU Selector 的端到端实现与测量方案，而不是直接宣称部署加速。
