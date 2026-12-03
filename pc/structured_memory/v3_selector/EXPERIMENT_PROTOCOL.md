# EfficientSAM2 Structured Memory V3-MVP01
## 条件帧 Block Selector 可行性验证与 PC Profiling

**执行者：Kimi**

**实验平台：PC / PyTorch / RTX 5070 Ti Laptop（以实际环境探测为准）**

**目标仓库：https://github.com/Iraexile/EfficientSAM2_huawei_deploy**

---

## 0. 研究背景与任务定位

导师的原始任务要求：

> 移动 SoC 的结构化内存：选择单元从 ∀token 改为固定 block/window，以保持连续内存和有限 tensor shape，让移动 CPU/NPU 的 dense kernel 吃到压缩收益。

目前已有 V1、V2 和 P4 Profiling 的研究基础。

### V1 的主要发现

- 将离散 Token 选择扩张为 Window 选择，能够在部分配置下保持较好的分割结果。
- Any-hit 等扩张方式引入了大量额外 Token。
- P2-B 确认原始 SMR 在 K/V Projection 之前已经完成 Gather 和 Concat，进入后续计算的是连续紧凑的 Tensor。
- 因此，仅改变空间选择粒度，不保证 Kernel 内部的访存效率提高。

### V2 的主要发现

- CASM Union Strict 实现了原始选择语义下的结构化存储与生命周期管理。
- 相同 Token 集合、顺序及计算规模下，Union 未获得 Memory 子系统生命周期净加速。
- 局部读取收益不足以抵消额外迁移和管理成本。

### P4 Profiling 的主要发现

- QK 占已测动态 Cross SDPA GPU 时间约74%～76%。
- 相同数学计算量下，不同 Kernel 实现、布局及工作映射存在明显执行效率差距。
- 尚未充分隔离 Coalescing、Cache、Occupancy、SLM 和线程协作各因素的独立贡献。

基于以上结果，V3 将研究重点转向：

**在完整保存必要 Memory 信息的前提下，通过固定 Block 的选择性访问，进一步减少实际参与 Attention 计算的 Token 数量。**

本轮只验证条件帧 Selector，不开展新的存储管理系统及 Kernel 优化。

---

## 1. 科学问题与研究假设

### H1：条件帧计算冗余假设

条件帧中的全部 Token 不一定需要参与每一次 Memory Attention。

在完整保存条件帧的情况下，选择部分固定空间 Block 参与计算，可能保持可接受的分割质量，同时降低实际 Attention 计算规模。

### H2：空间局部性假设

条件帧中具有较高计算贡献的 Token，在空间上可能具有一定聚集性，因此固定 Block Selection 可以在有限预算下保留主要信息。

### H3：重要性估计假设

Attention Mass 与移除 Block 后产生的 Attention 输出误差存在一定关联，但二者不一定完全一致。

需要验证哪种指标更适合描述 Block 的计算价值。

### H4：时间局部性假设

连续视频帧对于同一条件帧 Memory 的访问需求可能具有较高重合度。

若成立，可为未来基于时间先验的 Selector、Active Working Set 和 TLB-like 地址映射缓存提供依据。

### H5：空间先验假设

利用条件帧自身的前景 Mask、目标边界及空间邻域，可以低成本预测具有较高计算价值的 Block。

### H6：计算收益假设

在其他计算条件不变的情况下，减少实际进入现有 Dense Attention 的 K/V 长度，可以降低 Attention 耗时，并可能覆盖 Selector 与 Gather 的额外开销。

所有假设均为待验证假设，不预设实验结果必须为正。

---

## 2. 实验范围与禁止事项

本轮限定：

- SAM2.1 Hiera Tiny 原始模型。
- PC 端 PyTorch FP32。
- 沿用 P0/P1 原始动态 SMR 路径。
- Top-K 和 MTP 两种原始策略分别测试。
- 只改变条件帧参与 Cross-Attention 的空间 Token 集合。
- 最近帧、中间历史帧的 SMR 算法及对象指针处理保持原样。
- 条件帧原始 Memory 始终完整保存。
- Self-Attention、FFN、模型权重及其他计算路径保持不变。

禁止：

- 修改或重新训练模型权重。
- 修改 vendor 原始源码。
- 修改、覆盖历史 P0/P1/P2/V2/P4 数据。
- 开发新的 GPU Attention Kernel。
- 引入 CASM Migration、复杂 Router、TLB-like Cache。
- 启动 Mate 80、NPU 或移动端部署实验。
- 为获得更好的结果而事后修改评价门槛、删除异常样本。
- 将离线 Oracle 的筛选能力描述为实际部署性能。
- 将 PC GPU 性能直接外推至移动 CPU/NPU。

允许通过独立 wrapper、monkey-patch 和新增实验脚本完成接入。

---

## 3. 历史资产复用

优先检查并复用以下资产：

```text
pc/checkpoints/sam2.1_hiera_tiny.pt

pc/golden/video18/

pc/structured_memory/p0/
    full/
    topk/
    mtp/

pc/structured_memory/p1/
    layer_io/topk/
    layer_io/mtp/

pc/structured_memory/gpu_fine_profile/
    dynamic_models/
    prepare_dynamic_replay.py

pc/structured_memory/
    p0_smr_trace.py
    p1_capture_layer_io.py
    p1_replay_attn.py
    p1_closed_loop.py
```

优先阅读：

- P0_ACCEPTANCE_REPORT.md
- P1_ACCEPTANCE_REPORT.md
- P2B_PATH_REVIEW_REPORT
- HISTORICAL_RESULTS_ERRATA.md
- QUERY_SPARSITY_Q0_PLAN.md
- SM4B_PERFORMANCE_REPORT.md
- P4_CHECKPOINT2_DEEP_PROFILING_REPORT.md
- HISTORICAL_PROFILING_AUDIT.md

路径、文件名及历史配置必须在本地实际核实。

所有历史资产只读使用，记录输入文件 SHA-256、Git Commit、代码版本及环境信息。

缺少必要 Tensor 或元数据时，仅补采缺失部分，不重新生成整套历史实验。

---

# Phase A：实验基础与正确性验证

## A1. 原始计算路径审计

确认真实执行路径：

```text
Original Memory Bank
    ↓
SMR Token Selection
    ↓
Gather / Concat
    ↓
K/V Projection (64 → 256)
    ↓
RoPE
    ↓
Cross-Attention
    ↓
Output Projection
```

记录：

- 条件帧真实 Memory Frame ID。
- 条件帧 Token 在完整 Memory 及 SMR 后 Tensor 中的索引范围。
- 最近帧的索引范围。
- 对象指针数量及 RoPE 排除范围。
- 各层 Q/K/V Shape、dtype、stride、contiguous 状态。
- 当前 SMR 消费 Mask 与生成 Mask 的时序关系。
- 条件帧选择机制插入位置。
- 实际 PyTorch Attention 路径及使用的计算后端。

不能仅依据固定前缀长度猜测条件帧位置，必须通过代码、Trace 和 Frame ID 交叉验证。

特别注意：

原始 SMR 使用最近帧对应的 Attention Score 生成后续历史 Memory Mask。

条件帧裁剪改变序列长度后，必须确保最近帧 Score 的提取位置仍然正确，不能误取其他 Memory 区域。

## A2. 固定 Block 定义

首轮仅采用4×4空间 Block。

条件帧：

```text
空间网格：64 × 64
Token 数：4096
Block Size：4 × 4
Block 内 Token 数：16
Block 总数：256
```

采用固定、不重叠的空间划分。

对于 Token 坐标 `(x,y)`：

```text
block_x = floor(x / 4)
block_y = floor(y / 4)
block_id = block_y × 16 + block_x
```

必须保留原始 Token ID 和二维空间坐标。

注意：空间上连续的4×4 Block，不等于原始光栅序内存中16个 Token 全部物理连续。

本轮不得提前宣称 Block 已经改善 GPU Coalescing。

## A3. Selector 输出契约

设计统一接口：

```text
SelectionResult
    conditioning_frame_id
    inference_frame_id
    layer_id
    method
    block_size
    block_budget
    block_ids
    original_token_indices
    selected_token_count
    block_scores
    actual_nk
    target_tensor_shape
```

如字段不适用于某个方法，应明确标记 N/A。

所有 Selector 必须输出完整 Block，不允许：

- 选中部分 Block 后继续执行内部 Token 剪枝。
- 用原始全长 Tensor 加 Mask 冒充实际计算压缩。
- 通过 Padding 恢复原始计算长度却声称减少 FLOPs。

Gather 后必须真实缩短 K/V 计算长度。

保留 Block ID 及原始 Token 索引，以支持后续 V2 Storage 和 Kernel Co-design。

## A4. 全量正确性对照

设置预算为256 Blocks，即完整4096个条件帧 Token。

比较：

- E0：未经修改的原始 SMR。
- E0-Block：经过新增 Block Selector 和 Gather 路径，但保留全部条件帧 Block。

要求：

1. 条件帧 Token 完整性检查通过。
2. 无重复或越界 Token ID。
3. 保留原始 Token 顺序。
4. 非条件帧 K/V 集合、顺序和数值不变。
5. RoPE 使用原始空间位置。
6. 对象指针不受影响。
7. 最近帧 ATM 提取范围正确。
8. 全量路径优先要求逐位一致；若计算路径产生合法浮点差异，须独立说明并满足既有严格对拍标准。
9. 全量视频闭环复现原始结果，并记录 SMR Mask FIFO 一致性。
10. 条件帧原始 Memory 未被覆盖、修改或删除。

建议复用历史严格阈值：

```text
abs(actual-reference)
    <= 1e-4 + 1e-4 × abs(reference)
```

NaN、Inf 单独检查。

Phase A 未通过，不允许进入正式 Selector 实验。

---

# Phase B：冻结 Trace 与 Selector 可行性实验

## B1. 最小实验矩阵

第一轮复用24组真实动态 Cross-Attention Case：

```text
Top-K / MTP
× Frame 7 / 12 / 17
× Layer 0 / 1 / 2 / 3
= 24 Cases
```

使用相同的原始 Q/K/V 和其他 Memory 内容。

只改变条件帧的计算访问集合。

预算：

| Budget | Blocks | 条件帧计算 Token | 保留比例 |
|---|---:|---:|---:|
| B100 | 256 | 4096 | 100% |
| B75 | 192 | 3072 | 75% |
| B50 | 128 | 2048 | 50% |
| B25 | 64 | 1024 | 25% |

B100 作为全量正确性控制，不需要对所有 Selector 重复执行相同配置。

每个预算下，所有 Block Selector 必须具有相同的实际计算 Token 数。

## B2. 实验组

| ID | 方法 | 性质 |
|---|---|---|
| E0 | 完整条件帧 | 原始基线 |
| R0 | Random Block | 随机对照 |
| S1 | Spatial Prior | 可部署候选 |
| O1 | Attention Mass Oracle | 离线参考 |
| O2 | Block Ablation Oracle | 离线参考 |
| T0 | Token-level Mass Top-K | 等量非结构化参考 |

T0 仅用于衡量固定 Block 粒度相对于逐 Token 选择的代价，不作为最终结构化方案。

### R0：随机 Block

采用至少3个固定随机种子，例如42、123、2026。

对同一条件帧生成随机 Block 排列，不同预算取该排列的前缀。

默认跨帧保持随机排列不变，避免额外引入随机时序扰动。

### S1：基于空间先验的 Selector

使用原始 Prompt 对应的条件帧分割 Mask，或原始模型在条件帧实际生成并保存的 Mask。

不得使用后续帧 GT、未来帧预测或完整 Attention Score 作为 S1 输入。

将 Mask 正确对齐至64×64特征网格。

定义 Block 前景覆盖率：

\[
r_b=\frac{1}{|B_b|}\sum_{j\in B_b}M_0(j)
\]

同时计算 Block 到前景区域的最小空间距离 \(d_b\)。

第一版采用无训练、确定性排序：

1. 优先选择前景覆盖率较高的 Block。
2. 覆盖率相同时，优先选择距离前景较近的 Block。
3. 最终以 Block ID 处理并列。

不进行大规模参数搜索。

记录前景区域超过预算、前景为空等情况及处理方法。

### O1：Attention Mass Oracle

使用原始完整条件帧参与计算时的真实 Attention 权重。

设：

\[
A=\operatorname{Softmax}(QK^\top/\sqrt d)
\]

Softmax 必须在原始完整 K/V 范围内计算，包括其他历史 Memory 和对象指针。

条件帧 Block \(B_b\) 的评分：

\[
s_{\mathrm{mass}}(b)
=
\frac{1}{N_q}
\sum_{i=1}^{N_q}\sum_{j\in B_b}A_{ij}
\]

按照评分选取固定数量的完整 Block。

保存完整条件帧在总 Attention 中获得的质量占比，不能仅使用条件帧内部重新归一化后的权重代替。

O1 是离线诊断参考。由于其使用完整 Attention，不能将其称为低成本实际 Selector。

### O2：Block Ablation Oracle

目标：测量排除单个 Block 后对 Attention 输出造成的影响。

朴素实现需要对256个 Block 分别执行 Attention，成本较高。

本轮优先利用以下数学恒等式降低实验成本。

对于 Query \(i\)，定义完整 Attention 输出：

\[
o_i=\sum_j A_{ij}v_j
\]

Block 的注意力质量：

\[
m_{i,b}=\sum_{j\in B_b}A_{ij}
\]

Block 的加权 Value 贡献：

\[
c_{i,b}=\sum_{j\in B_b}A_{ij}v_j
\]

排除该 Block 并重新归一化后：

\[
o_{i,-b}=\frac{o_i-c_{i,b}}{1-m_{i,b}}
\]

因此：

\[
o_i-o_{i,-b}
=
\frac{c_{i,b}-m_{i,b}o_i}{1-m_{i,b}}
\]

定义：

\[
s_{\mathrm{abl}}(b)
=
\sqrt{
\frac{1}{N_q}
\sum_i\|o_i-o_{i,-b}\|_2^2
}
\]

必要时同时记录经过原始 Output Projection 后的输出差异。

要求：

- 使用固定 Q/K/V。
- 分母接近零时进行稳定性检查，必要时直接重算。
- 随机选择部分 Block，与真实删除后重新执行 Attention 的结果进行数值验证。
- 避免一次性创建过大的中间 Tensor，按 Block 或 Query 分批计算。
- 排名后选中的多个 Block，仍需实际执行紧凑 Attention 验证。
- 不假设单 Block Ablation 分数可线性累加。
- 不将 O2 描述为全局最优组合选择。

### T0：逐 Token 参考

按照 O1 的逐 Token Attention Mass，选择与 Block 方法相同数量的条件帧 Token。

用于回答：

在同一计算预算下，固定 Block 约束造成了多少信息选择损失？

## B3. 实际 Attention 重放

所有候选选择完成后，必须真实 Gather 选中 Token，并使用原始计算路径重放 Attention。

不能仅根据保留 Attention Mass 推断输出质量。

区分两个实验层次：

- B3a：RoPE 后的固定 Q/K/V Attention Replay。
- B3b：对胜出配置复用投影前输入，重新验证 Gather、Projection、RoPE、Attention 完整路径。

B3a 用于快速筛选，B3b 用于确保实际接入正确。

---

# Phase B 评价指标

## B4. 计算规模与结构化指标

逐 Case、逐 Layer 记录：

| 指标 | 定义 |
|---|---|
| Nq | 实际 Query 数量 |
| Nk_base | 原始完整 K/V 长度 |
| Nk_selected | 新方案真实 K/V 长度 |
| N_cond | 条件帧参与计算的 Token |
| N_recent | 最近帧 Token |
| N_history | 中间历史 Token |
| N_pointer | 对象指针 Token |
| Block Budget | 选中 Block 数量 |
| Budget Error | 实际数量与目标预算之差 |
| KV Reduction | 完整 K/V 长度减少比例 |
| FLOPs Reduction | 实际 QK/PV 理论算量减少比例 |
| Padding Tokens | 为后端对齐引入的额外 Token |
| Shape Count | 不同完整 Tensor Shape 的数量 |

采用历史 FLOPs 口径：

\[
F_{\mathrm{QK}}=2N_qN_kd
\]

\[
F_{\mathrm{PV}}=2N_qN_kd
\]

\[
F_{\mathrm{SDPA,matmul}}=4N_qN_kd
\]

1 MAC = 2 FLOPs。

必须使用完整 Attention K/V 长度，而不是只计算条件帧区域的压缩比例。

同时报告：

- 原始64维 Memory 逻辑读取字节数。
- 投影后256维 K/V 逻辑字节数。
- Score 矩阵逻辑元素数及字节数。

理论逻辑字节数不得直接称为实际 DRAM 流量。

## B5. Attention 输出正确性与近似误差

相对于相同 Case 的 E0：

- Max Absolute Error。
- Mean Absolute Error。
- RMSE。
- Relative L2 Error。
- Cosine Similarity。
- Query-wise Error 的 P50/P90/P99/Max。
- NaN/Inf 数量。
- 最差 Query 的原始空间位置。

Relative L2：

\[
E_{\mathrm{relL2}}
=
\frac{\|O_S-O_0\|_F}
{\|O_0\|_F+\varepsilon}
\]

其中 \(\varepsilon\) 的取值必须记录。

严格阈值用于检验实现正确性及全量控制。

对实际改变选择集合的近似计算，不要求逐位等价。

## B6. Attention 信息保留指标

记录：

- 完整条件帧获得的 Attention Mass。
- 选中 Block 保留的 Attention Mass。
- 相对于条件帧原始 Mass 的保留比例。
- 相对于全部 K/V 的被排除 Attention Mass。
- 逐 Query 的丢失 Mass 分布。
- O1/O2 评分的 Spearman 秩相关系数。
- O1/O2 在相同预算下的 Top-K Block 重合率。
- S1 相对于 O1/O2 的 Block Recall。
- T0 与 Block 方法在同预算下的 Attention 输出误差差距。

零分母情形必须单独处理并记录。

分析 Attention Mass 是否能够解释实际 Ablation 误差，不能仅展示相关性较高的 Case。

## B7. 空间局部性指标

对不同 Selector 保存64×64空间重要性图和16×16 Block 评分图。

测量：

- 选中 Block 的前景覆盖率。
- 条件帧前景 Token 召回率。
- 选中背景 Token 比例。
- 前景边界邻域的覆盖率。
- Block 评分随目标空间距离的变化。
- 高分 Token 在固定 Block 内的聚集程度。
- 选中 Block 的四邻域连通分量数量。
- O1/O2 高重要性 Block 中前景、边界、背景各自占比。

目的：

判断前景/背景分类能否成为可靠的计算选择依据，以及空间先验遗漏的重要信息主要位于哪里。

## B8. 时间局部性与缓存潜力

针对同一个固定条件帧、同一层、同一策略和预算，定义：

\[
J(S_t,S_{t-1})
=
\frac{|S_t\cap S_{t-1}|}
{|S_t\cup S_{t-1}|}
\]

测量：

- Temporal Jaccard。
- Top-K 集合复用率。
- Block 新增数量。
- Block 淘汰数量。
- 重要性评分的跨帧秩相关性。
- Working Set Size：连续若干帧访问过的不同 Block 总数。
- Reuse Distance：同一 Block 两次访问之间的帧数。
- 跨层 Block Selection Overlap。
- 四层选择集合的 Union Ratio。

特别注意：

第一轮24组 Replay 仅包含 F7/F12/F17，不能称为相邻帧局部性实验。

若第一轮发现有意义的压缩候选，则扩展至已有88组连续逐层 Trace，计算真正的相邻帧指标。

S1 由于采用静态选择，其集合重合度天然较高，不能用来证明动态访问需求具有时间局部性。

应主要使用 O1/O2 动态选择集合进行该假设验证。

---

# Phase C：PC 视频闭环实验

## C1. 进入条件

仅在以下条件满足后进入：

- Phase A 全量正确性通过。
- Phase B 至少发现一个具有可研究价值的压缩—误差配置。
- 真实 K/V Tensor 已经缩短。
- 最近帧 ATM 与对象指针处理正确。

若所有候选均表现较差，应提交负面结果及原因分析，不强行开展复杂实现。

## C2. 实验范围

首先使用 P0 的原始 bedroom 18帧视频。

沿用：

- 相同初始 Prompt。
- 相同预处理。
- 相同模型权重。
- 相同原始 Top-K/MTP 配置。
- 相同视频帧序列。
- 相同数值精度。

首轮仅针对已经进入原始 SMR 稳态选择区间、且条件帧与最近帧明确区分的预测帧启用 Selector。

默认从 Frame 7 开始；前提须通过实际 Trace 核实。

此前帧保持原始推理，避免短 Memory 和条件帧/最近帧重叠引入额外变量。

冻结 Trace 中固定其他 Memory 的实际数据；在线闭环中保持其他 Memory 的算法不变，但允许因当前输出变化而自然产生后续状态差异。

不得通过持续注入原始模型的后续 Mask 或 Memory 来伪造闭环稳定性。

## C3. 最小闭环配置

必须包含：

- G0：原始 Full 参考。
- E0-TopK：原始 Top-K SMR。
- E0-MTP：原始 MTP SMR。
- Phase B 中胜出的低成本 S1 配置，每种策略最多两个预算。
- 必要时增加一个代表性随机对照。

若 O1/O2 表现良好而 S1 较差，可增加最多一个 Oracle 闭环诊断配置。

Oracle 闭环必须基于候选自身当前状态生成评分，不得直接读取未来信息或原始模型在分叉后的状态替代候选状态。

Oracle 的额外完整 Attention 计算不参与实际低成本方案的加速排名。

不开展所有组合的盲目闭环穷举。

## C4. 分割质量指标

无 GT 情况下，以相同 SMR 策略的 E0 为主要输出一致性参考，以 G0 Full 为辅助参考。

记录：

- Mean IoU。
- Median IoU。
- Minimum IoU。
- P10 IoU。
- Dice。
- 每帧面积偏差。
- Mask Logits Relative L2。
- 边界一致性指标。
- 空 Mask 和目标丢失次数。
- 最差帧及前后相邻帧表现。
- 从异常帧恢复所需的帧数。

说明 IoU/Dice 的空 Mask 约定、二值化阈值及边界容差。

必须分别报告：

1. 全视频指标。
2. 实际启用 Selector 的帧区间指标。

不能用未启用 Selector 的前几帧稀释质量损失。

若本地已有可用的带标注视频，可以增加小规模独立验证集，报告：

- Ground-truth J。
- Boundary F。
- J&F。
- 每视频指标及最差视频退化。
- 遮挡、快速运动、大目标、小目标等不同场景结果。

如没有合法可用的 GT 数据，明确标注本轮仅验证相对原模型的一致性，不能宣称真实分割准确率得到保持或提升。

## C5. 闭环反馈与鲁棒性指标

记录：

- 当前帧 Mask 误差。
- 后续 Memory Encoder 输出偏差。
- 各层 Attention 输出偏差。
- 新生成的 SMR Mask 与 E0 的重合率。
- Top-K/MTP 实际历史 Token 数变化。
- 误差是否跨帧累积。
- 是否出现短时失败或持续目标丢失。
- 异常帧之后能否恢复。

重点检查历史 V1 曾出现异常的 Frame 14，但不允许只围绕该帧调参。

---

# Phase D：PC 性能 Profiling

## D1. Profiling 原则

参照历史 P3.1、P4 和 HISTORICAL_PROFILING_AUDIT 的统计口径。

正式性能比较必须满足：

- 同一硬件。
- 同一软件环境。
- 同一原始 Case。
- 同一模型权重。
- 同一 dtype。
- 同一 Dense Attention 实现。
- 相同 CPU 线程、CUDA Stream 和执行条件。
- 仅改变 Selector 及其实际选择集合。

禁止将不同历史运行的时间拼接成新方案加速比。

## D2. 分层计时

性能测量分为四个层级。

### Level 1：Selector

测量：

- Metadata 初始化时间。
- Mask 对齐及空间特征计算。
- Block 评分。
- Top-K/排序。
- Block ID 到 Token ID 映射。
- Selector 总耗时。
- Metadata 内存容量。
- CPU/GPU 同步和数据传输。

S1 若可提前计算并缓存静态选择结果，应分别报告首次构建成本及后续复用成本，并按真实视频长度计算摊销。

不能将一次性成本完全忽略。

### Level 2：Memory Preparation

测量：

- 索引构建。
- Gather。
- Concat / Pack。
- Position Encoding 读取与索引处理。
- Tensor allocation。
- CPU→GPU / GPU→CPU 传输。
- 数据准备总耗时。

记录 Tensor Shape、stride、contiguous 状态。

此阶段不实现新的 V2 Storage，仅获得未来 Router 优化的真实参考基线。

### Level 3：Attention Compute

测量：

- Q Projection。
- K Projection。
- V Projection。
- RoPE。
- QK MatMul。
- Softmax。
- PV MatMul。
- Output Projection。
- Cross-Attention 总耗时。

仅在真实计算路径允许分离的情况下记录 QK/Softmax/PV。

若后端使用融合 Attention 或无法可靠隔离内部阶段，标记 N/A，并说明原因。不得将替代诊断路径的时间当成实际生产路径时间。

计算：

\[
P_{\mathrm{effective}}=\frac{F}{T}
\]

分别报告实际 GFLOP/s 和理论 FLOPs 变化。

### Level 4：联合及视频耗时

独立测量：

- Selector + Memory Preparation + Cross-Attention。
- 完整四层 Memory Attention。
- 单帧端到端耗时。
- 整段视频运行耗时。
- FPS。
- 峰值 GPU allocated/reserved memory。

CPU wall time 与 CUDA event GPU time 分开记录。

若组件之间存在重叠，不得直接相加。

## D3. 采样方案

快速筛选：

- 每配置3次预热。
- 10次正式采样。
- 仅作为诊断和候选筛选。

正式 Profiling：

至少选择：

- Top-K F7 L0。
- MTP F7 L1。
- E0 与对应胜出配置。

采用 ABBA 配对测试：

```text
A = 原始 E0
B = 候选 Selector

Round 1: A → B → B → A
Round 2: A → B → B → A
Round 3: A → B → B → A
```

每个 Run：

- 3次预热。
- 10次正式采样。

总计每 Case、每 Variant 60个正式样本。

保留全部原始记录及运行顺序。

记录环境：

- GPU 型号、驱动、CUDA、PyTorch 版本。
- GPU 温度、频率及显存占用（若可获取）。
- CPU 型号及线程配置。
- FP32、TF32、确定性及后端设置。
- Cold/Warm 测量边界。

必须正确处理 PyTorch CUDA 异步执行，使用 CUDA Events 和必要同步；计时前后的同步成本按测量边界明确记录。

详细 torch.profiler 插桩与正式无插桩性能测量分开。

## D4. 统计指标

每个测量区间报告：

- Sample Count。
- Mean。
- Population Standard Deviation。
- Min。
- P50。
- P90。
- P99。
- Max。
- Coefficient of Variation。
- 配对延迟差。
- 配对相对变化。
- 95% Confidence Interval。
- 时间序列及漂移分析。

统一使用明确记录的分位数插值方法，优先沿用历史线性插值口径。

置信区间需考虑 Run/Round 内样本的相关性，报告所用配对及重采样方法。不得将同一视频的多帧、多层或同一 Run 内样本简单视为完全独立的总体样本。

少量样本的 P99 只作为描述性统计，不作为稳定尾延迟保证。

## D5. 核心性能评价

真实净收益：

\[
\Delta T=T_{\mathrm{E0}}-T_{\mathrm{V3}}
\]

\[
Speedup=\frac{T_{\mathrm{E0}}}{T_{\mathrm{V3}}}
\]

其中联合耗时应包含实际 Selector、Gather 和 Attention 计算。

分别报告：

- Attention-only Speedup。
- Memory Preparation Speedup。
- Joint Pipeline Speedup。
- Full Memory Attention Speedup。
- Video E2E Speedup。

各指标不得混用。

不得把 O1/O2 预先完成完整 Attention 后得到的选择结果，作为无成本的在线 Selector 来宣称净加速。

---

# Phase E：结果判定与研究决策

## E1. 硬性通过条件

以下条件必须全部满足：

- 全量控制通过正确性验证。
- 完整条件帧始终可恢复且未被修改。
- 固定 Block 选择预算准确。
- 非条件帧处理机制不变。
- 原始空间位置和 RoPE 正确。
- 最近帧 ATM 提取正确。
- 实际 Tensor 长度减少。
- 无新增 NaN/Inf。
- 可复现脚本、原始结果和运行记录完整。

## E2. 初始筛选标准

以下为本轮预设的探索性门槛，不代表正式产品指标。

优先寻找：

- 条件帧计算 Token 减少至少50%的候选。
- 若无法达到50%，保留减少25%的可行候选。
- 实际启用 Selector 区间内，相对于 E0 的 Mean Mask IoU ≥ 0.98。
- Minimum Mask IoU ≥ 0.90。
- 无新增持续目标丢失。
- 联合 PC 耗时存在可重复的正向收益，或能够明确定位阻碍收益的组件。

若存在 GT，可额外采用以下初步非劣化筛选标准：

- 平均 J&F 相较 E0 下降不超过1个百分点。
- 单视频 J&F 下降不超过3个百分点。

必须同时保留完整 Pareto 曲线，不得因为未达到某个预设门槛而删除实验结果。

如果数据规模不足以支持统计推断，只能判定为探索性候选，不能宣布已证明质量非劣性。

## E3. 结果解释

| 实验现象 | 后续研究方向 |
|---|---|
| O1/O2 有效，S1 也有效 | 优先保留低成本空间 Selector |
| O1/O2 有效，S1 无效 | 研究 Query-aware、时间先验与似然估计 |
| O2 明显优于 O1 | 优先研究 Value-aware 计算贡献预测 |
| T0 有效，Block 方法明显较差 | 研究空间粒度、Block 内重要性聚集 |
| 动态 Oracle 跨帧重合度高 | 研究 Working Set、缓存与增量更新 |
| 跨层 Block Union 较小 | 研究共享读取与 V2 存储协同 |
| Selector 有效，但数据准备过慢 | 研究 V2 Storage 与 Router |
| 实际计算量减少，但 Kernel 耗时下降不足 | 研究 Tensor Shape、Tile 和 Kernel 映射 |
| O1/O2 均无有效压缩配置 | 当前评分和预算下证据不足，暂停扩大实现 |

最后一种结果不能证明条件帧绝对不存在计算冗余，因为 O1/O2 都不是全局最优组合选择器。

---

# 4. 必须生成的可视化结果

至少生成以下图表：

1. 条件帧 Block Importance Heatmap。
2. Foreground / Background 与 Block Importance 对照图。
3. O1 vs O2 重要性散点图与秩相关图。
4. Block Budget vs Attention Mass 曲线。
5. Block Budget vs Relative L2 曲线。
6. Block Budget vs Mask IoU 曲线。
7. 逐帧分割一致性及误差累积曲线。
8. Temporal Jaccard / Block Reuse 曲线。
9. Working Set Size 曲线。
10. 实际 Nk vs Attention Latency 曲线。
11. Selector / Gather / Projection / SDPA 耗时分解。
12. 理论 FLOPs 减少比例与实际延迟减少比例对照。
13. ABBA 配对延迟差及时间序列。
14. Quality–Latency Pareto Front。
15. 最差帧可视化及对应 Block Selection 图。

无数据支撑的图表标记 NOT EXECUTED 或 N/A，不生成虚构占位结果。

---

# 5. 交付目录

建议新建独立目录：

```text
pc/structured_memory/v3_selector/
    README.md
    EXPERIMENT_PROTOCOL.md
    REPRODUCTION.md

    src/
    tests/
    configs/

    results/
        raw/
        summary/
        correctness/
        quality/
        locality/
        profiling/

    figures/
    reports/
        V3A_BASELINE_REPORT.md
        V3B_SELECTOR_REPORT.md
        V3C_CLOSED_LOOP_REPORT.md
        V3D_PROFILING_REPORT.md
        V3_MVP01_FINAL_REPORT.md

    run_meta.json
    evidence_hashes.csv
    validation_summary.json
    environment.txt
```

原始数据、逐样本数据、汇总数据必须分离。

所有统计表和图表应能够通过脚本从原始数据重新生成。

建议 CSV 主键包含：

```text
run_id
video_id
frame_id
layer_id
smr_policy
selector_method
block_size
block_budget
seed
round_id
variant
iteration
```

各文件应记录测量单位、数据来源和实验边界。

---

# 6. GitHub 阶段性归档要求

核实本地 Git Remote、当前分支及工作区状态。

目标仓库：

https://github.com/Iraexile/EfficientSAM2_huawei_deploy

建议创建独立实验分支：

```text
research/v3-conditioning-selector-mvp01
```

不得覆盖既有 V1/V2/P4 分支或直接合并主分支。

每个阶段完成正确性检查及报告后，进行独立 Commit 和 Push。

建议提交边界：

```text
V3-A: baseline and selector invariants
V3-B: conditioning block selector evaluation
V3-C: closed-loop quality validation
V3-D: PC profiling and reproducibility audit
V3-E: final findings and research decision
```

提交：

- 新增实验代码。
- 配置文件。
- 测试脚本。
- Markdown 实验报告。
- 可公开的小型 CSV/JSON 结果。
- 实验图表。
- 环境、复现及哈希清单。

禁止上传：

- 模型权重。
- 大型原始 Q/K/V Tensor。
- 未经授权的视频和数据集。
- 密钥、Token、个人路径及敏感环境信息。
- 与当前实验无关的本地修改。

大文件保留本地，并通过哈希及清单进行溯源。

每次 Push 后核对远程 Commit SHA，最终提供分支链接、Commit 链接及报告入口。

如果权限、网络、仓库状态或资产问题导致无法提交，记录 BLOCKED，不得通过强推或覆盖历史解决。

---

# 7. 最终报告必须回答的问题

1. 条件帧是否存在可利用的计算冗余？
2. 在4×4固定 Block 约束下，能够达到怎样的质量—压缩关系？
3. Attention Mass 是否能有效预测 Block Ablation 贡献？
4. 前景及空间距离能否成为低成本 Selector 的可靠依据？
5. 动态重要 Block 是否存在空间聚集性及相邻帧时间局部性？
6. 固定 Block 相对于逐 Token 选择造成了多少信息损失？
7. 实际进入 Dense Attention 的 Nk 与 Tensor Shape 发生了什么变化？
8. Selector 与 Gather 开销能否被计算节省覆盖？
9. 当前结果是否支持进一步研究 V2 Storage、Working Set、Router 或概率 Selector？
10. 下一阶段最小实验应该是什么？

最终报告需要区分：

- 已验证事实。
- 实验支持的假设。
- 被实验削弱的假设。
- 尚未验证的机制。
- 实验局限。
- 下一阶段建议。

---

# 8. 执行与停止规则

先完成 Phase A，再执行24组 Case 的 Phase B 快速实验。

不得一开始就开展全部88组 Trace、全部预算的在线闭环及正式 Profiling。

按照阶段结果筛选候选，再决定是否扩大验证。

如果某阶段出现正确性失败，停止后续依赖实验，修复或报告原因。

如果某阶段获得负面结果，应将负面结果视为正式科研成果，完成记录与归档。

完成可执行的 V3-MVP01 实验后，提交阶段性成果并暂停等待审核。

未经进一步授权，不进入概率模型训练、V2 存储集成、GPU Kernel 开发及移动端部署。

本任务的最高优先级不是得到正面结果，而是以最小实验成本获得可信、有效、可复现且具有明确归因边界的研究结论。