# V3-MVP05 Phase C：Research Decision

## 1. 决策

**四层在线性能主判据：PASS。** 冻结规则要求四 Case 的每轮 C0−C2 均值差与合并差都为正，结果为 True。这不修改历史 Phase A FAIL，也不以理论 FLOPs 替代真实延迟。

**10% 次级目标：MET（四 Case 合并口径）。** 逐 Case 结果为 {"bike_f07_o0": true, "blackswan_f25_o0": false, "dogsjump_f33_o2": false, "cows_f52_o0": true}。未达到 10% 不直接解释为算法无效；达到正向收益也不自动表示达到部署目标。

**四层数值门：PASS；移动端短视频严格语义门：FAIL。** C0／C1／C2 已通过独立 Runtime、ORT 和真机严格 FP32 验收，P0／P1 直接等价。预登记 `dog-agility` F0–F7 已完整执行，但最终记录为 `PHASE_C_VIDEO_SMOKE_FAIL frames=8 violations=50 clip_wall_ms=104500`；F07 四层在线 Block IDs 全部精确一致，F07 layer1 SMR 则有 78／204 个 ID 不同。因而性能主判据通过不等于 Phase C 全部验收通过，也不声称重新完成 DAVIS 全量质量实验。

## 2. 主判据逐 Case 证据

| Case | 三轮 C0−C2 差值 ms | 合并差值 ms | 可重复正向 |
|---|---|---:|---|
| bike_f07_o0 | 341.913, 339.298, 1059.935 | 580.382 | True |
| blackswan_f25_o0 | 115.392, 454.001, 531.619 | 367.004 | True |
| dogsjump_f33_o2 | 362.308, 446.219, 257.878 | 355.468 | True |
| cows_f52_o0 | 803.526, 563.070, 537.518 | 634.705 | True |


三轮差值的不确定性以 Mean／SD／Min／Max 完整公布于性能报告。没有删除不利轮次、按运行区间筛选或用独立算子求和取代串行测量。

## 3. 研究解释

C2 是完整在线 U50-S64-P1，而不是固定 IDs 的紧凑重放。评分使用真实 S64 Query 和完整 post-SMR K Axis，Top-128 在每层图内发生，当前层输出真实送入下一层，正式 Cross-Attention 使用全部 4,096 Query。P1 复用的是评分阶段已经计算的 Post-RoPE K，P0／P1 的直接等价排除了以数值差异换取性能的解释。

实测延迟是唯一性能主证据；逻辑字节和 VmHWM 用于解释成本与资源边界。四层 ModelPredict 不是视频 E2E，移动端八帧 wall time 也不与四层 ABBA 混算。运行漂移保留在全部样本和逐轮统计中，因此结论只覆盖当前 Mate 80、MindSpore Lite CPU、FP32、4 线程及冻结输入。

## 4. 后续研究处置

C2 可保留为已验证的四层在线性能基线，但移动端严格语义门为 FAIL，不得称为完整移动端验收通过。后续优化必须继续以真实串行净收益和相同数值门验收。若 10% 未达成，应将其作为独立优化目标而非修改本轮主判据；本结果不等于完整视频应用已获得同比例收益。

本轮结束并暂停审核。任何后续 Group-wise、Temporal Reuse、缓存、NPU 或新 Kernel 工作均不属于本轮授权，也不能回写本轮数据。全部原始样本、失败记录、哈希、模型清单和复现命令保留；严格执行验收与算法性能结论分开记录。
