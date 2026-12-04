# EfficientSAM2 V3 — Track C：质量—性能联合决策

## 当前决策

**联合质量—性能可行交集：BLOCKED，尚不能判定。**

Track A 已提供真实 DAVIS 质量与理论主路径计算量；Track B 因当前 HDC 无目标而 BLOCKED，CPU/NPU 本轮均未执行。因此不能把理论 FLOPs 减少解释为 Mate 80 延迟收益，也不能在协议的情况 A–D 中作出有硬件依据的最终选择。

## 核心决策表

| config_id   |   official_JF |   official_delta_JF_vs_E0 |   main_qkpv_flops_reduction_vs_E0 | CPU_MA_Latency    | NPU_MA_Latency    | Available_Budget   |
|:------------|--------------:|--------------------------:|----------------------------------:|:------------------|:------------------|:-------------------|
| G0          |         0.877 |                     0.002 |                          -2.09859 | BLOCKED / NOT RUN | BLOCKED / NOT RUN | NOT COMPUTABLE     |
| E0          |         0.875 |                     0     |                           0       | BLOCKED / NOT RUN | BLOCKED / NOT RUN | NOT COMPUTABLE     |
| U50         |         0.876 |                     0.001 |                           0.22086 | BLOCKED / NOT RUN | BLOCKED / NOT RUN | NOT COMPUTABLE     |
| D2          |         0.876 |                     0.001 |                           0.16564 | BLOCKED / NOT RUN | BLOCKED / NOT RUN | NOT COMPUTABLE     |
| D3          |         0.876 |                     0.001 |                           0.16564 | BLOCKED / NOT RUN | BLOCKED / NOT RUN | NOT COMPUTABLE     |
| D1          |         0.876 |                     0.001 |                           0.11043 | BLOCKED / NOT RUN | BLOCKED / NOT RUN | NOT COMPUTABLE     |
| D4          |         0.876 |                     0.001 |                           0.11043 | BLOCKED / NOT RUN | BLOCKED / NOT RUN | NOT COMPUTABLE     |

`Available_Budget = T_base − T_compact` 需要同设备、同路径、固定 ID 的配对实测；当前没有合法的 `T_base` 或 `T_compact`，故全部保持 NOT COMPUTABLE。

## 已成立与未成立的部分

- 质量探索性筛选通过项：**U50, D2, D3, D1, D4**。
- 仅按真实 DAVIS 质量与理论 QK+PV 计算量构成的 Pareto 集合：**G0, U50**。这不是质量—实测性能 Pareto。
- 预登记“完整四层固定 ID 路径至少 10% 可重复延迟降低”：**NOT RUN**。
- CPU 性能边界：**BLOCKED / NOT RUN**。
- NPU 性能边界：**BLOCKED / NOT RUN**。
- 在线 Selector 部署收益：**未主张**；O1 仅为诊断参考。

## 对研究纪律的影响

不能因为硬件未连接而宣称“质量与硬件收益均不足”（情况 D），也不能因为理论 FLOPs 减少而宣称“存在明确可行交集”（情况 A）。当前合法结论是：质量边界已量化，硬件收益证据缺失，联合决策暂停。

## 唯一后续实验入口

连接 Mate 80 后，按 `V3_FEASIBILITY_B_HARDWARE.md` 的顺序先完成数值正确性，再对与 Track A 匹配的 E0/D2/D3/D1/D4 Shape 执行真实紧凑、零在线 Selector、单层及串行四层 ABBA 测量。完成后才更新本表的 CPU/NPU 延迟和 Available Budget，并作情况 A–D 决策。
