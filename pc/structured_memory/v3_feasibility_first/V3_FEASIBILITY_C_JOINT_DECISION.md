# EfficientSAM2 V3 — Track C：质量—性能联合决策

## 当前决策

**情况 A。** 优先保留 U50 进入下一轮审核；它们同时在预准备和完整准备路径通过三轮 10% 筛选。

本决策将 Track A 的真实 DAVIS 质量与 Track B 的 Mate 80 固定 ID 重放延迟对照。主性能筛选采用包含 Gather/Pack/Projection 的 `prep` 串行四层路径，并要求三轮每轮降幅均至少 10%；`pre` 理想收益另列，不替代完整准备结果。NPU 缺证不阻塞合法 CPU 结论。

## 核心决策表

| config_id   |   official_JF |   official_delta_JF_vs_E0 |   main_qkpv_flops_reduction_vs_E0 | CPU_MA_ms   | CPU_available_pre_ms   | CPU_available_prep_ms   |   CPU_pre_reduction_pct |   CPU_prep_reduction_pct | CPU_pre_performance_screen   | CPU_performance_screen   | NPU_MA_ms   |
|:------------|--------------:|--------------------------:|----------------------------------:|:------------|:-----------------------|:------------------------|------------------------:|-------------------------:|:-----------------------------|:-------------------------|:------------|
| G0          |         0.877 |                     0.002 |                          -2.09859 | NOT RUN     | NOT RUN                | NOT RUN                 |                         |                          | False                        | False                    | NOT RUN     |
| E0          |         0.875 |                     0     |                           0       | 3873.681    | NOT RUN                | NOT RUN                 |                         |                          | False                        | False                    | NOT RUN     |
| U50         |         0.876 |                     0.001 |                           0.22086 | 3289.014    | 584.668                | 789.317                 |                15.0933  |                  18.5737 | True                         | True                     | NOT RUN     |
| D2          |         0.876 |                     0.001 |                           0.16564 | 4898.335    | -311.082               | 499.160                 |                -6.78143 |                  11.2818 | False                        | False                    | NOT RUN     |
| D3          |         0.876 |                     0.001 |                           0.16564 | 3769.851    | 569.503                | 1393.434                |                13.1242  |                  24.924  | False                        | True                     | NOT RUN     |
| D1          |         0.876 |                     0.001 |                           0.11043 | 4046.494    | 297.306                | 841.892                 |                 6.84436 |                  17.2327 | False                        | False                    | NOT RUN     |
| D4          |         0.876 |                     0.001 |                           0.11043 | 5064.886    | -720.271               | 1600.647                |               -16.5785  |                  28.8059 | False                        | True                     | NOT RUN     |

G0 没有匹配的全预算 Top-K 固定 ID 硬件图，保持 NOT RUN。CPU_MA_ms 是 `pre` 串行四层候选值，E0 为同协议基线；Available Budget 分别给出预准备和完整准备路径，单位 ms。理论 FLOPs Reduction 只作计算量参照。

## 质量边界（未被硬件实验改写）

- 官方 J&F：G0=0.877，E0=0.875，U50/D2/D3/D1/D4=0.876；U50 官方 J=0.850。
- 探索性质量筛选通过项：U50、D2、D3、D1、D4。
- U50 主路径 QK/PV 理论削减 22.0858%，该数字不是延迟。
- D3−D2、D4−D1 暂无明确跨视频 GT 质量优势。

## 性能与可行交集

| config_id   | quality_screen   |   CPU_pre_reduction_pct | CPU_pre_performance_screen   |   CPU_prep_reduction_pct | CPU_performance_screen   | CPU_available_prep_ms   |
|:------------|:-----------------|------------------------:|:-----------------------------|-------------------------:|:-------------------------|:------------------------|
| E0          | True             |                         | False                        |                          | False                    | NOT RUN                 |
| U50         | True             |                  15.093 | True                         |                   18.574 | True                     | 789.317                 |
| D2          | True             |                  -6.781 | False                        |                   11.282 | False                    | 499.160                 |
| D3          | True             |                  13.124 | False                        |                   24.924 | True                     | 1393.434                |
| D1          | True             |                   6.844 | False                        |                   17.233 | False                    | 841.892                 |
| D4          | True             |                 -16.578 | False                        |                   28.806 | True                     | 1600.647                |

完整准备性能筛选通过项：D4、D3、U50。同时在预准备和完整准备路径通过的优先候选：U50。其余只列为条件候选，不以单次高均值掩盖跨路径不一致。

连续关系保留在表中，不只报告二元结果。这里的 Pareto/筛选只覆盖匹配的受控 Shape 和预算配置，不能冒充完整 DAVIS 在线端到端 Pareto。

## 边界与下一步纪律

固定 ID 排除了在线 O1 成本，但 Track A history 位置缺失使本轮是受控重放而非完整在线 Trace 等价。温度/频率因权限不可用；NPU 的内部 Padding、内部精度及纯算子放置没有超出探针能力的断言。

下一轮最多围绕上述优先候选研究最低成本 Selector、Temporal Reuse 或 Payload Reuse，并先证明在线成本小于 Available Budget。
