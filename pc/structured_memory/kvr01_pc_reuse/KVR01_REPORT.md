# KVR-01：条件帧跨帧 K/V Projection 复用 PC 最小验证

状态：**完成，等待人工科研审核**。本成果为普通研究证据，不是 GACP Result／Approval／Claim，不推进正式任务状态。

## 1. 结论摘要

1. **数值正确性通过。** 两个 Val 视频、F7–F17、四层、五种策略共完成 3,832 项变体数值检查，0 violations、0 非有限值；四种缓存策略相对 R0 的动态 Top-128 Block IDs 均为 176/176 完全一致，Recall 与 Jaccard 均为 1。固定 R0 IDs 的 224 项纯算子检查全部逐字节一致。
2. **真实缓存复用发生。** R1／R3／R4 在 11 个在线帧中不再执行完整条件 K Projection；R4 首帧后的选中 V 缓存命中率分别为 98.203125% 和 96.19140625%。缓存键、失效和动态尾部隔离检查 22/22 通过。
3. **理论 Projection 大幅降低，但没有形成跨视频一致的实际净收益。** `drift-straight` 上 R1、R4 三轮均为正收益，N=11 平均降时分别为 2.909% 和 8.819%；`bike-packing` 上对应结果为 +0.634% 和 −4.554%，正向轮次均只有 1/3。
4. **R4 是有条件候选，不是已证明的通用优化。** 它在 `drift-straight` 上从 N=7 起持续三轮快于 R0，但在 `bike-packing` 上只有短暂交叉且最终退化。R2／R3 的 eager V 也未显示稳定优势。
5. 本轮是 PC Replay 筛选，不是在线视频因果质量、完整模型 E2E、Mate 80 或 CAT 性能验证。建议保留 R1 作为简单低开销对照、R4 作为后续受控候选；本轮结束后暂停，不自动扩展实验。

## 2. 实验身份与测量边界

研究基线为 U50-S64-P1。PC R0 是保留同帧 P1 Post-RoPE K 复用、但不跨帧缓存的 PyTorch 四层 Replay；原生 B2 Direct SMR IDs 不属于这条 PC 路径，因此本报告不把结果冒称完整原生 SCMA=U50-S64-P1+B2 二进制性能。

- 数据：DAVIS 2017 Val，`bike-packing` 与 `drift-straight`，对象 1，F7–F17。
- 计算：Windows 11、PyTorch 2.11.0、CPU、FP32、四个 intra-op 线程、一个 inter-op 线程、MKLDNN、`float32_matmul_precision=highest`；CUDA 未用于采集后的 Replay 或性能实验。
- 实测边界：四层真实串行 Self-Attention → 动态 S64 Selector → 紧凑 Cross-Attention → FFN → recent；当前层输出传入下一层。
- 不包含：Image Encoder、Mask Decoder、Memory Encoder、完整视频因果闭环和模型 E2E。
- 帧输入文件加载在帧计时之外；一次性 Bank 初始化单独记录并计入累计成本；进程内存采样在计时之外。

正式性能前单次系统采样为 CPU 6.9%、空闲内存 11.96 GiB。该记录不是持续系统隔离、温度或频率控制。

## 3. 冻结样本与既有 P0 拓扑

先用 CAT-00 固定的六个 Val 视频既有 P0 Block IDs 计算逐对象、逐层累计并集，不使用相邻帧平均 Jaccard 代替累计并集。性能前冻结规则选择 N=11 平均累计并集比例最小和最大的视频：

| 视频 | N=11 平均并集／4096 | 首帧后平均命中率 | 平均最大四连通块占比 | 平均行内连续段数 |
|---|---:|---:|---:|---:|
| bike-packing | 58.984375% | 98.203125% | 76.3671875% | 41.00 |
| drift-straight | 69.04296875% | 96.19140625% | 76.7578125% | 41.25 |

完整六视频结果见 `results/sample_selection.json`、`results/p0_cumulative_union_by_frame.csv` 和 `results/p0_video_union_summary.csv`。P0 来自 Phase-B U50-S64，拓扑只用于选样和接口筛选，不等同于实际 SCMA 在线 IDs。

两个 Replay 序列分别使用一次新的 P1 因果采集，保留 F7–F17 动态 Query、Memory、历史 Mask、Block Score 和参考输出。采集只用于诊断，不计入性能。原始 F0 MA 输入未保存，因此使用 F7 中经检查保持不变的 F0 派生条件区域；该限制未被隐藏。

## 4. 五种缓存策略

| ID | 初始化 | 每在线帧条件 K/V 路径 | 四层分配 |
|---|---|---|---:|
| R0 | 无 Bank | 完整 K Projection＋RoPE；选中 V Projection | 0 |
| R1 | 完整 K Projection＋RoPE | 读完整 K；选中 V Projection | 16 MiB |
| R2 | 完整 V Projection | 完整 K Projection＋RoPE；按 ID 读 V | 16 MiB |
| R3 | 完整 K＋V Projection | 读完整 K；按 ID 读 K/V | 32 MiB |
| R4 | 完整 K；完整 V 容量＋有效位 | 读完整 K；V miss 才 Projection 并置有效位 | 32.015625 MiB |

K 是 Post-RoPE K，消费时不二次旋转；V 是 Projected V，不使用 RoPE。完整 K 仍用于当前 Query 的全局归一化与 Block Mass，动态历史、recent、Pointer 和紧凑 K/V 不进入条件 Bank。

缓存键绑定对象、层、条件 Feature／Position 版本、K 与 V 权重、RoPE、dtype、layout 和 generation。详细契约见 `CACHE_INTERFACE.md`。

## 5. 数值正确性

### 5.1 动态 Selector 与固定 ID 算子

| 视频 | 数值检查 | Byte-equal | 最大绝对误差 | 最大 Relative L2 | ID 完全一致 |
|---|---:|---:|---:|---:|---:|
| bike-packing | 1,916 | 1,712 | 1.1444091796875e-05 | 8.13379457919891e-07 | 176/176 |
| drift-straight | 1,916 | 1,770 | 8.58306884765625e-06 | 6.191017302291696e-07 | 176/176 |
| 合计 | 3,832 | 3,482 | 1.1444091796875e-05 | 8.13379457919891e-07 | 352/352 |

容差保持 `atol=rtol=1e-4`，没有放宽。检查覆盖完整 Post-RoPE K、S64 Score、稳定 log-domain Softmax 分母、Block Mass、Top-128 IDs 与边界间隔、选中 V、紧凑 K/V、Cross-Attention Output、recent scores／V 和四层最终 MA 输出。容差通过不等于全部逐位一致。

固定 R0 IDs 的纯算子测试与动态 Selector 测试分开；前者 224/224 全部逐字节一致。CPU R0 对采集 P1 的 ID 比较均为 44/44 完全一致；参考数值也均在原容差内，采集对照的最大绝对误差分别为 1.5735626220703125e-05 和 1.0967254638671875e-05。

**缺失项：recent scores 与 recent V 已比较，但 recent SMR IDs 没有独立重算和比较，标记为 MISSING，不以 scores 接近替代 ID 契约证明。**

### 5.2 缓存生命周期与失效

每个视频 11 项、合计 22 项结构检查全部通过：对象、层、条件版本、K 权重、V 权重、RoPE、dtype、layout、generation 和显式失效均拒绝错误读取；只更新动态尾部不会改变条件版本，旧 Bank 仍有效。

正式逐帧记录显示：

- R0／R2 每 11 帧完整条件 K Projection 为 180,224 Token；R1／R3／R4 为 0。
- R4 在 N=11 的四层累计 V Token 并集：`bike-packing` 为 9,664，`drift-straight` 为 11,312；eager V 则初始化 16,384 Token。
- R4 首帧后的 V miss 分别为 1,472 和 3,120 Token，对应命中率 98.203125% 和 96.19140625%。

原始记录见 `results/*.cache_events.csv`，汇总见 `results/cache_behavior_summary.json`。

## 6. 性能协议与失败保留

每个视频、每个变体先预热一次。正式实验三轮，顺序为 `R0→R4`、`R4→R0`、`R0→R4`；每次运行重新初始化 Bank 并连续执行 11 帧。每个变体每轮与同轮 R0 配对，保留全部样本和执行顺序。

每个视频得到 `3×5×11=165` 条逐帧记录，两个视频共 330 条；`performance_aggregate.json` 中的 `status=PASS` 只表示实验和统计完整，不表示性能收益通过。

首次性能尝试在首条正式记录追加前因 `RuntimeError: GetProcessMemoryInfo failed` 失败，没有可用计时样本。根因是 Windows ctypes 句柄和函数签名未声明；修正后独立 smoke 通过，并完整重跑三轮。失败和修复记录见 `results/performance_failure_history.json`，未用部分失败数据补齐正式样本。

早期 `bike-packing` 采集也曾在 F12 写入大型 recent 参考 Tensor 时因磁盘不足失败，F0–F11 的部分 Run 被判定不可用且未与后续采集混合。只删除该部分私有采集，后续改为保留 recent scores／V 哈希，并在同后端 R0–R4 Replay 中直接比较 recent 数值。该失败不影响正式性能样本，记录见 `results/failures/bike_packing_initial_capture.json`。

## 7. 实测结果

下表净收益为“同轮 R0 − 变体”，正值表示更快。累计成本包含初始化；稳态帧为 N=2…11。不确定度为三轮样本 SD，n=3，不应解释为高置信度普遍结论。

### 7.1 bike-packing

| 策略 | N=11 累计均值 ms | 配对净收益 ms，均值±SD | 降时 %，均值±SD | 正向轮次 | 稳态帧均值 ms | 初始化均值 ms | 持续交叉点 |
|---|---:|---:|---:|---:|---:|---:|---|
| R0 | 9,433.792 | 0 | 0 | — | 858.016 | 0.131 | — |
| R1 | 9,350.623 | +83.170 ± 394.749 | +0.634 ± 3.921 | 1/3 | 850.944 | 8.255 | 无；N=5–8 短暂三轮更快 |
| R2 | 9,495.638 | −61.846 ± 611.685 | −1.065 ± 6.269 | 1/3 | 859.131 | 4.460 | 无 |
| R3 | 9,560.743 | −126.950 ± 675.526 | −1.716 ± 7.279 | 2/3 | 870.333 | 11.454 | 无 |
| R4 | 9,819.578 | −385.786 ± 701.362 | −4.554 ± 7.599 | 1/3 | 896.075 | 8.126 | 无；N=5–7 短暂三轮更快 |

R4 三轮降时分别为 −5.182%、−11.819% 和 +3.341%。没有删除任何不利轮次，也没有用中途短暂交叉替代 N=11 结果。

### 7.2 drift-straight

| 策略 | N=11 累计均值 ms | 配对净收益 ms，均值±SD | 降时 %，均值±SD | 正向轮次 | 稳态帧均值 ms | 初始化均值 ms | 持续交叉点 |
|---|---:|---:|---:|---:|---:|---:|---|
| R0 | 10,871.762 | 0 | 0 | — | 986.770 | 0.121 | — |
| R1 | 10,558.699 | +313.063 ± 135.613 | +2.909 ± 1.357 | 3/3 | 953.389 | 9.050 | N=7–11 |
| R2 | 10,437.538 | +434.224 ± 678.047 | +4.152 ± 6.410 | 2/3 | 952.328 | 3.768 | 无；仅 N=2 三轮更快 |
| R3 | 10,406.889 | +464.872 ± 806.970 | +4.455 ± 7.632 | 2/3 | 949.216 | 9.075 | 无；仅 N=5 三轮更快 |
| R4 | 9,920.924 | +950.838 ± 841.522 | +8.819 ± 8.048 | 3/3 | 902.410 | 10.253 | N=7–11 |

R4 三轮降时分别为 +1.259%、+7.919% 和 +17.279%，方向一致但幅度差异大。R1 的收益较小却更集中。实际交叉点定义为同一 N 下三轮均快于 R0；“持续”还要求从该 N 到 N=11 每帧累计均满足，不把单点均值交叉当作 break-even。

### 7.3 成本分解与解释

| 视频 | 指标 | R0 | R1 | R2 | R3 | R4 |
|---|---|---:|---:|---:|---:|---:|
| bike-packing | Selector＋K/V 准备 ms | 59.679 | 52.634 | 63.769 | 54.335 | 60.548 |
| bike-packing | 完整 Cross-Attention ms | 457.295 | 449.828 | 463.580 | 462.719 | 477.672 |
| drift-straight | Selector＋K/V 准备 ms | 80.109 | 59.092 | 66.261 | 58.030 | 57.353 |
| drift-straight | 完整 Cross-Attention ms | 533.146 | 510.076 | 504.716 | 502.343 | 476.765 |

准备路径包含 Q/K 准备、动态 S64、选择、V miss、Gather／Pack 等，不是单纯 Projection 微基准；完整 Cross-Attention 还包含正式 4,096 Query 的 Attention。各分项来自同次串行运行，未用独立算子求和冒充完整路径。

R4 在 `drift-straight` 的准备和稳态读取均下降，但在 `bike-packing` 的动态管理、Cache 状态及后续计算中未形成收益。完整 Attention、紧凑 Tensor 和共同动态路径仍占主要时间，因此理论 Projection 削减不能等比例转化为帧延迟。三轮运行区间和 SD 也表明系统波动不可忽略；本实验不把全部差异归因于单一算子。

## 8. 理论摊销与实测对照

| 策略 | N=11 条件 Projection GFLOPs，bike-packing | N=11 条件 Projection GFLOPs，drift-straight |
|---|---:|---:|
| R0 | 8.858370048 | 8.858370048 |
| R1 | 3.489660928 | 3.489660928 |
| R2 | 6.442450944 | 6.442450944 |
| R3 | 1.073741824 | 1.073741824 |
| R4 | 0.853540864 | 0.907542528 |

R4 使用实际 Replay 的四层累计 Token 并集。理论值只覆盖 dense Projection，不含 bias、RoPE、选择、Gather、Softmax、Attention、分配、调度或复制。理论 N=2 的 R2 持平点不是实测延迟交叉点。

![实测累计成本与 P0 拓扑](results/kvr01_amortization.png)

![理论条件 Projection 成本](results/kvr01_theoretical_projection.png)

## 9. 容量与逻辑数据量

| 项目 | 结果 |
|---|---:|
| R1／R2 已分配 Bank | 16 MiB |
| R3 已分配 Bank | 32 MiB |
| R4 已分配 Bank＋有效位 | 32.015625 MiB |
| R4 有效载荷，bike-packing | 25.4375 MiB |
| R4 有效载荷，drift-straight | 27.046875 MiB |
| 进程 Working Set 高水位，bike-packing | 1,508.137 MiB |
| 进程 Working Set 高水位，drift-straight | 1,521.164 MiB |

R4 必须按完整分配容量报告，不能只报有效 Token。进程高水位是整次 Python 进程的全局单调峰值，包含模型和共同工作区，不能作为单变体增量内存。

每帧四层逻辑 Tensor 大小约为：完整 K 37.9 MB、紧凑 K/V 59.1 MB、Attention Scores 472.6 MB。它们是按 shape×dtype 计算的逻辑量，不是实测物理内存流量；硬件计数和真实流量为 UNKNOWN。

## 10. CAT 潜在协同价值

R3 的完整 token-major Post-RoPE K／Projected V Bank 结构简单稳定；R4 额外提供原始 Token ID 有效位，可减少未使用 V 的初始化 Projection。两者都可与 CAT 共用对象／层／条件版本、原始 IDs 和失效元数据。

但本轮没有实施 CAT Gather、Block-major 布局或零拷贝。两个样本的最大四连通块占比约 76%，行内连续段约 41 段／层，不能据此承诺紧凑连续读取或 CAT 加速。R4 的动态管理成本及跨视频差异必须在任何联合优化前计入。

## 11. 研究决策与停止规则

- **数值语义：PASS。** 支持在固定条件区域上复用完整 Post-RoPE K，以及 eager／按需 Projected V。
- **跨视频性能：未形成一致正收益。** 不用 `drift-straight` 的 R4 结果覆盖 `bike-packing` 的负面结果。
- **R1：** 16 MiB、实现简单，`drift-straight` 三轮稳定小收益；保留为后续对照。
- **R2／R3：** 当前短序列 PC Replay 中 eager V 收益不稳定，可暂停优先扩展；这不构成对移动端或更长序列的永久淘汰。
- **R4：** 理论成本最低且在一个样本上收益最大，但另一个样本退化；只作为有条件候选，需后续审核后做更长序列、更多样本及原生路径验证。
- **唯一建议的后续方向：** 经人工审核后，将 R1 与 R4 放入同一更长时间窗的原生因果／真机联合筛选，重点验证收益随 N 的持续性和动态管理成本。本轮不自动启动 KVR-02、Mate 80 或 CAT 实验。

## 12. 局限与证据索引

1. 仅两个 Val 视频、一个对象、11 个在线帧、三轮配对；样本量和运行波动限制了泛化。
2. Replay 使用采集的历史 Mask 和真实连续输入，不证明在线视频因果质量；未执行 GT J／F 评价。
3. 原始 F0 MA 输入缺失，使用 F7 中已验证不变的 F0 派生条件区域。
4. recent SMR IDs 未独立重算，属于明确缺失项。
5. PC 路径不是原生 B2 二进制；无 Mate 80、CAT、GPU、NPU 或完整 E2E 结论。
6. 物理流量和部分 workspace 增量不可分离；进程高水位不是变体独占内存。
7. 系统负载仅做单次前置采样，没有持续频率、温度或功耗控制。

核心证据：

- `results/numerical_aggregate.json`
- `results/numerical_worst_by_metric.csv`
- `results/cache_behavior_summary.json`
- `results/performance_aggregate.json`
- `results/performance_run_summary.csv`
- `results/performance_paired_rounds.csv`
- `results/performance_cumulative_by_n.csv`
- `results/theoretical_condition_projection_by_n.csv`
- `results/cat_synergy_analysis.json`
- `results/performance_failure_history.json`
- `REPRODUCTION.md`
- `EVIDENCE_MANIFEST.json`

原始 Tensor、模型、数据集、预测和采集资产仅保留在本地 `artifacts/`，未进入公开提交。
