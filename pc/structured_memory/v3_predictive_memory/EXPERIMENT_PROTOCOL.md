# EfficientSAM2 V3-MVP03
## Layer-aware Predictive Structured Memory：最小可验证实验协议

## 0. 任务定位

本任务承接 V1、V2、P4 Profiling、V3-MVP01 和 V3-MVP02，研究 InfiniGen-inspired Skewing、Speculative Prefetch 和 QUEST-inspired Block Selection 在 EfficientSAM2 中的可行性。

目标仓库：

https://github.com/Iraexile/EfficientSAM2_huawei_deploy

基准 Commit：

`649f547f2fdefc78c7ea4fa730f8de99a0a8da96`

建议实验分支：

`research/v3-predictive-structured-memory-mvp03`

导师原始任务要求：

> 移动 SoC 的结构化内存：选择单元从 ∀token 改为固定 block/window，以保持连续内存和有限 tensor shape，让移动 CPU/NPU 的 dense kernel 吃到压缩收益。

本轮仅在 PC 端执行。

最高优先级是建立可独立验证的机制证据，而非实现完整系统。

---

## 1. 已有事实与研究基线

### 1.1 必须继承的历史结论

- V1：固定 Window 选择可实现，但 Any-hit 等扩张方法导致额外 Token 读入。
- P2-B：原始 SMR 在 K/V Projection 前已经完成 Token Gather 与 Concat。
- V2：同 Token 集合、同计算量条件下，结构化存储未获得生命周期净收益。
- P4：QK 是已有移动 GPU Replay 的主要计算瓶颈，Kernel 实现和数据布局影响有效吞吐。
- MVP01：O1/O2 优于随机选择，静态前景先验 S1 不足以可靠描述计算价值。
- MVP02：不同 Memory Attention 层具有明显的信息访问异质性；L0 的条件帧 Attention Mass 最高，真实裁剪产生较大下游误差。

### 1.2 固定 D3 为研究基线

逐层条件帧预算：

`[256,128,128,128]`

Block Size：

`4×4 = 16 Tokens`

L0 完整保留，L1/L2/L3 分别保留128个 Block。

已知结果：

- Mean IoU：0.947803。
- Median IoU：0.981843。
- Min IoU：0.694780。
- 等预算 D3−D2 Mean IoU：+0.0672692436。
- Top-K F7 主路径 QK/PV 理论计算量减少约16.62%。

保留 MVP02 原始质量 FAIL 判定。

允许 D3 作为探索性研究基线继续执行性能、评分与访问规律实验。

不将 D3 宣称为已经通过部署质量验收的算法。

---

## 2. 研究假设

H1：D3 实际缩短的 K/V Tensor 能够降低现有 Dense Attention 的执行时间。

H2：InfiniGen-inspired 正交变换及联合 Q/K 特征选择能够改善低维 Attention Score 预测。

H3：QUEST-inspired Block Metadata 能够以较低代价近似重要 Block 的选择需求。

H4：低维 Metadata 加残差补偿可以建立对完整维度最大点积分数的数学上界。

H5：重要 Block 的访问需求具有时间或层间可预测性。

H6：历史访问规律可以指导数据驻留，减少关键路径上的新增数据准备。

所有假设均允许失败，不预设正面结论。

---

# Phase 0：环境与实验资产预检查

阅读 InfiniGen 和 QUEST 原始论文的方法部分，记录采用机制及其适用条件。

明确区分：

- InfiniGen 原始跨层预测。
- 本项目提出的跨帧预测。
- QUEST 的最大点积上界。
- MVP01 O1 的平均 Attention Mass。

不得将以上不同目标函数混为一谈。

检查本地：

- 模型及实际 vendor 源码。
- P0/P1/P4 冻结 Replay。
- MVP01、MVP02 全部原始数据。
- D3 的逐帧 Block Selection Events。
- D3 候选状态的 Q/K/V、历史 Memory Mask 和对象指针记录。
- 真实相邻帧数据可用性。

记录文件路径、哈希、版本、硬件和软件环境。

优先复用已存在数据。

只补采后续实验确实需要的缺失 Tensor。

禁止为了统一目录结构而重跑全部历史实验。

---

# Phase A：D3 主路径 PC Profiling

## A1. 实验目的

验证固定 D3 选择集合能够提供多少实际计算收益，并确定后续 Selector 的额外成本预算。

## A2. 实验组

| ID | 配置 |
|---|---|
| A0 | 原始完整条件帧 SMR |
| A1 | D3 已记录 Block IDs，真实 Gather + 紧凑 Attention |
| A2 | D3 在线 O1，完整 probe + 真实紧凑 Attention |

A0/A1 的单 Case 配对必须使用相同的当前 Q、原始 Memory、历史 SMR 集合和对象指针。

A1 不进行在线重要性评分，仅用于隔离计算压缩收益。

A2 必须包含完整 O1 成本。

禁止使用原始全长 Tensor 加 Attention Mask 冒充真实压缩。

## A3. 两类测量边界

### 边界 I：冻结状态单层 Replay

优先覆盖：

- Top-K F7/F12/F17。
- L1/L2/L3。
- 合计9个主要 Case。
- L0 作为全量路径控制。

如果原始 E0 Trace 与 D3 实际选择 ID 来自不同状态，不能直接将其拼接作为真实 D3 性能和质量联合证据。

优先采集或复用 D3 自身当前状态的输入。

所有正式比较记录状态来源。

### 边界 II：真实视频运行

复用 bedroom18。

比较原始 E0、D3 固定 ID 重放及在线 O1。

验证固定 ID 重放在相同输入和数值条件下能够复现 D3 原始选择及输出。

若不能复现，报告原因，不能直接将该重放性能当作 D3 的性能潜力。

## A4. 计时内容

- Selector。
- Block ID 到 Token ID 映射。
- Gather / Concat / Pack。
- Tensor Allocation。
- Q/K/V Projection。
- RoPE。
- QK / Softmax / PV。
- Output Projection。
- Cross-Attention 总耗时。
- 完整 Memory Attention 总耗时。
- 单帧及整段视频耗时。
- CUDA Event GPU Time。
- CPU Wall Time。
- 峰值 GPU allocated/reserved memory。
- Tensor Shape、stride、contiguous。
- Kernel 数量与同步次数。
- 实际 Nk、理论 FLOPs、逻辑字节数及 Effective GFLOP/s。

融合计算内部阶段不能可靠拆分时，标记 N/A。

真实路径计时与替代诊断路径必须分开。

## A5. 采样协议

快速筛选：

- 3次预热。
- 10次正式采样。

正式验证：

优先选择 F7 的 L1–L3。

如结果具有明显 Shape 或帧依赖性，再增加一个代表性 Case。

A0/A1 使用3轮 ABBA 配对。

每个 Run：

- 3次预热。
- 10次正式采样。

每个 Variant 共60个正式样本。

记录 Mean、P50、P90、P99、Min、Max、标准差、CV、配对延迟差及时间序列。

A2 的 probe-inclusive 成本单独记录，不与 A1 混淆。

记录温度、频率、CPU线程、CUDA Stream、驱动、CUDA 和 PyTorch 版本。

正式计时与详细 profiler 插桩分离。

## A6. 性能预算

定义：

\[
T_{\mathrm{available}}=T_{A0}-T_{A1}
\]

该数值表示指定测量边界下，可用于新增 Selector、Metadata 和管理机制的剩余时间预算。

明确 A1 已经包含哪些索引和数据准备成本。

分别计算：

- 各压缩层的可用预算。
- 完整 Memory Attention 可用预算。
- 视频运行可用预算。

不得直接相加不同边界的耗时。

若 A1 没有可重复的正向收益，则继续完成低成本冻结数学诊断，但暂停实际系统实现。

---

# Phase B：InfiniGen-inspired Skewing 最小数学实验

## B1. 实验范围

仅使用 D3 的 L1/L2/L3。

L0 不参与 Selector 降维。

优先使用已有9个冻结 Case，以及必要的候选状态补采数据。

正式 Attention 保留完整256维 Q/K/V。

低维特征只用于预测和选择。

不修改原模型权重。

## B2. 校准与评价隔离

优先使用独立校准视频。

若当前只有 bedroom18：

- 使用预先固定的早期帧构建校准基。
- 使用后续帧进行评价。
- 不使用评价帧拟合其自身的投影基或通道排序。

如果早期帧尚未进入 SMR 稳态，必须记录校准与评价分布差异。

仅能称为同视频探索性验证，不能宣称跨视频泛化。

## B3. 正交基构建

对于每一层：

\[
Q_{\mathrm{cal}}=U\Sigma R^\top
\]

构造完整正交基 R。

在 RoPE 后空间验证：

\[
(QR)(KR)^\top=QK^\top
\]

记录完整变换的最大绝对误差、Relative L2 和严格数值容差结果。

注意 RoPE 与一般正交变换不交换。

本轮不将 R 直接融合进原模型 RoPE 前的 Projection 权重。

## B4. 特征选择方法

固定维度 r=32、64。

仅比较三种方法：

| ID | 方法 |
|---|---|
| B0 | 原始坐标通道联合 Q/K 显著性选择 |
| B1 | SVD 正交基前 r 个方向 |
| B2 | SVD 正交基 + 联合 Q/K 通道重新排序 |

B0 与 B2 使用相同联合显著性定义。

本轮建议的显著性分数：

\[
s_j=\|Q_{:,j}\|_2\|K_{:,j}\|_2
\]

B2 在变换后的 Q/K 上计算该指标。

若使用 InfiniGen 原论文不同的通道显著性定义，必须明确列出并说明差异。

不得混淆本项目候选公式与原论文复现。

所有排序及基构建仅使用校准数据。

B2 与 B1 用于隔离联合通道重排的增量价值。

B2 与 B0 用于检验正交特征变换的贡献。

## B5. 评分诊断

计算完整及低维条件帧点积分数：

\[
S=QK_c^\top/\sqrt{256}
\]

\[
\hat S=(QR_r)(K_cR_r)^\top/\sqrt{256}
\]

保留原始 Attention Scale。

记录：

- Score RMSE、MAE、Relative L2。
- Score Spearman。
- 逐 Query Top-K Token Recall。
- 逐 Query Top-K Block Recall。
- 全局 Block Ranking 误差。
- 极值 Score 偏差。
- SVD 能量保留率。
- 联合显著性集中程度。
- 低维变换与特征读取理论成本。

为了单独评价条件帧低维 Score 近似，可使用条件帧内部 Softmax，但必须标记为条件内部诊断。

若计算全局 O1 Mass，需要完整非条件帧 logits 作为诊断参考；该额外完整计算不得隐含计入实际低成本 Selector。

## B6. 交付

回答：

1. SVD 是否改善相同 Rank 下的 Score 预测？
2. 联合 Q/K 重排是否优于单纯截断 SVD？
3. L1/L2/L3 是否需要不同 Rank？
4. 低维近似是否存在严重的最差 Query 退化？

本阶段不据此直接推断最终分割质量。

---

# Phase C：QUEST 与 Skewing 联合评分

## C1. Metadata 定义

每个条件帧共有256个4×4 Block。

基于各层 RoPE 后的 Key 建立：

- 逐维最小值。
- 逐维最大值。
- 必要的低维特征。
- Block 最大 Key 残差范数。

检查同一条件帧的投影 Key 是否随推理帧变化。

包括：

- 原始 Memory。
- Memory Position Encoding。
- 时间位置编码。
- RoPE。
- 各层投影权重。

只有实际验证相同或具有正确失效机制时，才允许复用 Metadata。

记录完整 Metadata 构建、Key Projection 和刷新成本。

## C2. 原始完整维度 QUEST

\[
U_b(q)=\sum_j\max(q_jm_{b,j},q_jM_{b,j})
\]

比较真实 Block 最大点积分数：

\[
Z_b(q)=\max_{k\in B_b}q^\top k
\]

统一使用原始维度缩放。

验证：

\[
Z_b(q)\le U_b(q)
\]

记录浮点容差及 Upper Bound Violation。

## C3. 低维 QUEST

采用 Phase B 中表现较好的低维特征方案。

不穷举全部特征方案、Rank 和评分方法。

对于正交列基 Rr：

\[
P=R_rR_r^\top
\]

定义：

\[
\rho_b=\max_{k\in B_b}\|(I-P)k\|_2
\]

构建：

\[
U_b^{(r)}(q)=
\sum_j\max(\hat q_j\hat m_{b,j},\hat q_j\hat M_{b,j})
+\|(I-P)q\|_2\rho_b
\]

验证完整维度真实 Block 最大点积上界。

不含残差补偿的低维版本，仅对低维子空间最大点积成立，不保证完整空间上界。

不得宣称上界成立就保证 Top-K 排名正确。

## C4. 多 Query 聚合

第一轮固定：

- 4096个完整 Query。
- 64个8×8空间 Query Group 的均值代表向量。

Q64 上界仅对代表向量成立。

禁止将代表向量上界解释为整个 Group 的所有 Query 上界。

所有 Query/Group 最终共享一个128 Blocks 的全局计算集合。

为了将 QUEST 最大点积转换为全局排序，可采用：

\[
s_b=\frac1{N_g}
\sum_g
\frac{\exp(U_b(q_g)/\sqrt d)}
{\sum_{b'}\exp(U_{b'}(q_g)/\sqrt d)}
\]

使用数值稳定 Softmax 实现。

这是候选 Block 评分归一化，不是原始 Attention Mass。

真实最大点积参考必须采用相同的聚合方式。

## C5. 最小对照矩阵

| ID | 方法 |
|---|---|
| E0 | 原始完整条件帧 |
| O1 | 完整 Attention Mass 选择 |
| R0 | 等预算随机 Block |
| X1 | 真实 Block 最大点积评分 |
| Q1 | 完整维度 QUEST |
| Q2 | 最佳低维特征 + QUEST |
| Q3 | Q2 + 残差补偿 |

Q1 优先比较完整 Query 与64组代表向量两种版本。

之后选择具有研究价值的 Query 方式进行 Q2/Q3。

Q2/Q3 保持完全相同的 Rank、特征基、聚合与预算，单独隔离残差补偿。

若 Q1 与 X1 差异很大，重点分析上界松弛。

若 X1 本身与 O1 差异很大，说明最大点积评分目标与平均 Mass 存在差距，不能仅归咎于 QUEST 上界。

## C6. 真实紧凑 Replay

每个候选输出固定128个 Block。

真实 Gather 完整维度的 K/V，执行原始 Attention。

必须记录：

- O1 Recall@128。
- Block Jaccard。
- Retained Condition Mass。
- Excluded Global Mass。
- 逐 Query Mass Loss P50/P90/P99/Max。
- Output Relative L2、RMSE、Cosine Similarity。
- 相对于 O1 的额外误差。
- 最差 Query 空间位置。
- Upper Bound Gap 与违反数量。

所有低成本候选的正式评分路径禁止访问完整 QK Score。

完整 Score 只用于离线评价。

## C7. 评分成本

记录：

- Query Group 聚合。
- 低维投影。
- Metadata 读取。
- 上界计算。
- 残差计算。
- Score 聚合。
- Top-K。
- Block 索引构建。
- Metadata 初始化及摊销。
- CPU/GPU 数据传输及同步。

比较联合 Selector 成本与 Phase A 的剩余时间预算。

不能仅报告低维点积本身的速度。

---

# Phase D：因果访问预测与缓存仿真

## D1. 实验目标

本阶段只判断 Prefetch 和 Cache 是否值得真正实现。

不开发异步线程、真实多级缓存、Vulkan Kernel 或复杂 Router。

## D2. 真实连续访问 Trace

优先复用 D3 已保存的 F7–F17、L1–L3 Block Selection Events。

若需要低维 Query 或 Score，只补采对应缺失数据。

明确区分：

- O1 访问需求 Trace。
- 低成本 Selector 访问需求 Trace。

不得混合两者计算同一个缓存命中率。

## D3. 时间预测基线

预测帧 t+1 时只允许使用 t 及以前的信息。

比较：

- T0：直接复用上一帧 Block 集合。
- T1：历史 Block Score 的固定 EMA。
- T2：上一帧低维 Query 与当前可用条件 Metadata 评分。

EMA 首轮固定 λ=0.8，不进行大规模调参。

第一帧或无历史数据时，明确采用固定冷启动方式，并计入成本。

记录：

- Prediction Recall@128。
- Precision。
- Jaccard。
- Miss Blocks。
- False-prefetch Blocks。
- 最差帧预测效果。
- 按层及逐帧结果。

跨帧预测必须使用严格时间顺序。

不得使用未来帧真实 Query 构建上一时刻的预测。

## D4. 层间预测诊断

验证 InfiniGen-inspired 的相邻层预测是否适用于 SAM2。

对于目标层 L1/L2/L3：

- 记录目标层真实 Cross-Attention Query。
- 记录在目标 Query 生成前已经可以获得的输入特征。
- 使用目标层自身的投影参数构造预测特征。
- 检查 LayerNorm、Self-Attention、RoPE 对预测精度的影响。

不能直接将 L0 的投影后 Query 与 L1 的 Key 相乘，并视为 L1 的有效 Query 预测。

比较早期预测 Query 与目标层真实 Query 的相似度、Score Error 和 Block Recall。

同时记录预测输入真正可用的时间位置。

若预测只能在目标 Query 已生成后执行，则不存在有效的提前量。

## D5. Resident Set 与 Active Set

最终 Active Set 仍由当前 Query 的 Selector 决定。

Prefetch 只提前准备可能需要的数据，不改变最终计算集合。

定义：

- Active Set：当前真正参与 Attention 的128个 Block。
- Resident Set：已经准备、可复用的 Block。
- Prefetched Set：预测提前准备的 Block。

不得将缓存驻留集合直接全部送入 Attention。

不得永久删除原始条件帧数据。

## D6. 缓存仿真

逐层、独立计算缓存状态。

首轮采用固定容量：

- 128 Blocks。
- 192 Blocks。

比较三种机制：

| ID | 策略 |
|---|---|
| C0 | 无跨帧驻留，每次重新准备 |
| C1 | LRU |
| C2 | 历史热度计数与衰减 |

计数策略必须明确更新、饱和、衰减、淘汰和冷启动规则。

若引入 Prefetch，将有/无 Prefetch 作为独立变量。

不允许改变最终 Active Set 以人为提高命中率。

所有策略使用相同需求 Trace。

记录：

- Demand Hit Rate。
- Prefetch Accuracy。
- Prefetch Coverage。
- Cache Miss。
- Eviction Count。
- Reuse Distance。
- Working Set Size。
- 冗余预取。
- 峰值驻留容量。
- 新增准备数据的逻辑字节。
- 紧凑 Tensor Repack 的逻辑字节。

分别考虑原始64维 Memory Block 与投影后 K/V Block 的存储容量。

投影后 K/V 缓存按层区分，不默认跨层共享。

逻辑搬运量不等于实际 DRAM 流量。

## D7. 预取收益边界

分析：

- 理论可提前准备的 Block 数。
- 关键路径上仍需补充的 Block 数。
- 可复用数据与仍需重新 Pack 的数据。
- 预测及管理开销。

本阶段只能提供访问规律与逻辑成本证据。

不得宣称真实预取延迟、硬件 Cache Hit 或移动端异步重叠收益。

---

# Phase E：下一阶段规划，暂不执行

若 Phase B/C 存在有研究价值的低成本 Selector，再执行候选视频闭环：

- 固定 D3 预算。
- 当前真实 Query 负责最终选择。
- 不使用 E0 或 O1 未来状态。
- 与 D3 在线 O1 比较质量和实际延迟。

候选需要同时报告：

1. 原始 E0 参考一致性。
2. 相对于 D3 的增量质量变化。
3. 原始0.98/0.90门槛状态。
4. Quality–Latency Pareto。

探索性质量筛选门槛需在闭环执行前另行确定。

若 Phase D 具有明显预测及驻留收益，再设计真实 Prefetch/Router/Cache 实验。

不得将整个系统一次性实现。

---

# 3. 实验判定与停止规则

## 3.1 硬性正确性要求

- 全量路径通过原有数值控制。
- 真实缩短 K/V。
- Block Budget 精确。
- 原始 Token ID 与 RoPE 正确。
- 对象指针处理不变。
- 非条件帧 SMR 语义不变。
- 无未来信息泄漏。
- 校准与评价明确隔离。
- 条件帧原始 Memory 保持完整。
- 无新增 NaN/Inf。
- 所有评分成本可追溯。

## 3.2 研究判定

若 SVD 不优于原始通道：

保留负面结果，不强行采用 SVD。

若 QUEST 上界过松：

区分最大点积目标失配、Metadata 误差和降维残差，不继续盲目增加复杂机制。

若联合 Selector 成本超过计算节省：

报告实际成本构成，不宣称加速。

若预测命中率低：

暂停对应 Prefetch 方向。

若缓存命中率高但仍需完整 Repack：

不得宣称真实缓存系统收益。

若多个机制均显示正面潜力：

提出后续联合实验的最小配置，等待审核。

---

# 4. 图表与报告

至少提供：

1. D3 实际 Nk、FLOPs 与耗时对照。
2. 主路径与 O1 probe-inclusive 耗时分解。
3. 各层 Selector 剩余成本预算。
4. SVD 前后联合 Q/K 显著性分布。
5. Rank–Score Error 曲线。
6. 原始通道与 Skewing 消融。
7. QUEST Upper Bound Gap 分布。
8. 等预算 Block Selection 对照。
9. 逐 Query Mass Loss 分位数。
10. Attention 输出误差与 Selector 成本。
11. 跨帧预测命中率及最差帧。
12. 层间预测精度与实际提前量可用性。
13. Working Set Size 与 Reuse Distance。
14. 缓存容量—命中率—逻辑搬运量关系。

仅对实际执行的内容生成图表。

沿用历史实验严格统计、数据溯源及图件 QA 标准。

---

# 5. GitHub 交付

建议新增：

`pc/structured_memory/v3_predictive_memory/`

目录包括：

- `EXPERIMENT_PROTOCOL.md`
- `README.md`
- `REPRODUCTION.md`
- `src/`
- `tests/`
- `configs/`
- `results/raw/`
- `results/summary/`
- `results/correctness/`
- `figures/`
- `reports/`

阶段报告：

- `V3_MVP03_A_PC_PROFILING.md`
- `V3_MVP03_B_SKEWING.md`
- `V3_MVP03_C_QUEST.md`
- `V3_MVP03_D_ACCESS_PREDICTION.md`
- `V3_MVP03_FINAL_REPORT.md`

各阶段独立 Commit。

保留原始负面结果，不覆盖历史实验。

不上传权重、大型原始 Tensor、未授权视频及敏感信息。

推送后回读远程 SHA。

---

# 6. 本次执行授权

执行顺序：

Phase 0 → Phase A → Phase B → Phase C → Phase D。

采用逐阶段筛选和停止机制：

- Phase 0/A 优先执行。
- Phase B 复用冻结资产。
- Phase C 根据 B 的结果收敛方法数量。
- Phase D 只执行访问 Trace 诊断与仿真。

不得穷举 Rank、Query Group、预算和缓存参数的笛卡尔积。

不得执行 Phase E 视频闭环。

不得开发真实异步 Prefetch、V2 Storage 集成、新 Kernel、移动端部署或模型训练。

完成各项可执行最小实验、阶段报告和 GitHub 归档后暂停审核。

最终报告必须分别给出每个机制的证据、局限、失败原因及下一步最小验证建议。

不要求所有机制得到正面结果。