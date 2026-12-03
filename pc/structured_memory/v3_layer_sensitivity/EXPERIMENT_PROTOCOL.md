# V3-MVP02：Layer-wise Sensitivity & Error Attribution

## 0. 任务定位

本任务承接已经完成的 V3-MVP01。

基准分支：

`research/v3-conditioning-selector-mvp01`

基准 Commit：

`e6b330e5eb49ba955982d806d0b70f757f08a3d4`

目标仓库：

https://github.com/Iraexile/EfficientSAM2_huawei_deploy

本轮仅开展 PC 端源码审计、数学分析、因果干预及最小视频闭环实验。

不开展正式性能 Profiling，不开发 SVD/QUEST Selector，不引入 V2 Storage、Router、Cache 或新 Kernel，不连接 Mate 80。

核心任务是解释 V3-MVP01 中发现的显著层间差异，并验证这种差异能否指导逐层计算预算分配。

---

## 1. 已有实验事实

V3-MVP01 的三条 B50 闭环候选全部未达到质量门槛。

重新分析远程 `phase_b_cases.csv` 后发现：

### Top-K O1 B50 逐层统计

| 指标 | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| 条件帧 Attention Mass | 0.76063 | 0.43211 | 0.29913 | 0.25038 |
| 条件 Mass 保留率 | 0.68826 | 0.78360 | 0.95807 | 0.86155 |
| 全局 Mass 损失 | 0.23717 | 0.09381 | 0.01258 | 0.03470 |
| Output Relative L2 | 0.27439 | 0.06625 | 0.02664 | 0.05328 |
| Query Mass 损失 P90 | 0.53920 | 0.21991 | 0.02540 | 0.07555 |
| Query Mass 损失 P99 | 0.74901 | 0.50709 | 0.03590 | 0.10624 |

MTP 表现出类似的层间趋势。

O1/O2 Spearman 秩相关性的逐层均值：

- L0：0.5872
- L1：0.9128
- L2：0.9589
- L3：0.9750

以上为已有观测证据，不是因果结论。

必须区分：

1. 局部 Attention 对裁剪的敏感性。
2. 局部误差向后续层传播的敏感性。
3. 最终 Mask Decoder 对特征误差的敏感性。
4. 视频 Memory 更新与 SMR FIFO 引起的跨帧反馈效应。

---

# Phase A：源码、参数与数据流审计

## A1. 真实执行路径

检查本地实际执行版本：

- `sam2/modeling/memory_attention.py`
- `build_model/window_bypass.py`
- `sam2/modeling/sam/transformer.py`
- `sam2/modeling/sam2_base.py`
- `sam2/modeling/sam2_utils.py`
- SAM2.1 Tiny 实际 YAML 配置
- V3-MVP01 `src/runtime.py`
- 原始模型 Checkpoint

明确回答：

1. L0–L3 是否具有相同计算结构？
2. 是否存在针对特定层的特殊分支？
3. 四层是否拥有独立的已训练参数？
4. 四层 Query 分别来自什么状态？
5. 四层是否共享原始 Memory？
6. 各层 K/V Projection、RoPE、时间位置编码有何区别？
7. 原始 SMR Mask 如何按层读取与更新？
8. 条件帧信息如何进入后续层及 Mask Decoder？

记录源码文件、行号及版本哈希。

不能仅凭层级顺序断言 L0 负责身份识别、L1–L3 负责修正。若提出功能分工解释，标注为待验证假设。

## A2. 模型权重分析

逐层记录以下模块：

- q_proj
- k_proj
- v_proj
- out_proj
- Self-Attention Projection
- FFN
- LayerNorm

计算：

- Weight Frobenius Norm。
- Spectral Norm。
- 奇异值谱。
- Effective Rank。
- Bias Norm。
- 累计奇异值能量。

对于 Q/K/V Projection，重点比较 L0 与 L1–L3 的特征变换差异。

权重统计只能作为机制线索，不得仅凭范数或奇异值大小解释实际模型功能。

## A3. 正确性检查

复用已有全量对拍结果，并验证本轮新增插桩不会改变原模型输出。

特别检查 `src/runtime.py` 中在线 Oracle 的128 Blocks 硬编码问题。

新增逐层预算参数：

```text
condition_block_budget = [B0, B1, B2, B3]
```

支持256、192、160、128等实际 Block 数。

预算256时优先走原始未裁剪路径。

任何非全量预算必须真实缩短 K/V Tensor，保留原始空间坐标、RoPE、对象指针和最近帧 Score 提取语义。

---

# Phase B：基于已有 Trace 的数学归因

优先复用已有24组动态 Replay。

Top-K/MTP × F7/F12/F17 × L0–L3。

首先分析 B50 和 B75，不开展大规模新参数扫描。

## B1. 条件帧依赖程度

将完整 Attention Mass 按 Memory 来源拆分：

- Conditioning Frame。
- 五个中间历史帧，分别统计。
- Recent Frame。
- Object Pointer。

注意使用完整 Key 维度的 Softmax。

记录逐层、逐帧及逐 Query 的 Mass 分布。

同时计算按 Token 数量归一化后的平均 Mass，以区分 Memory 区域大小与单 Token 重要性的影响。

验证 L0 是否在所有现有 Case 中均表现出较高的条件帧依赖。

## B2. 注意力集中程度

在条件帧内部归一化后计算：

- Shannon Entropy。
- Normalized Entropy。
- Effective Number of Tokens。
- Effective Number of Blocks。
- Top-K 累计 Mass 曲线。
- 达到90%、95%、99% Mass 所需的最小 Block 数。

分别测量：

1. 单个 Query 的重要性分布。
2. 聚合全部 Query 后的全局重要性分布。

不能混淆“单个 Query 的 Attention 分散”与“多个 Query 关注不同区域导致全局分散”。

## B3. Query 需求异质性

这是本轮重点。

将条件帧的逐 Query Block Mass 组织为：

\[
M^{(l)}\in\mathbb R^{4096\times256}
\]

其中：

\[
M^{(l)}_{i,b}
=
\sum_{j\in B_b}A^{(l)}_{ij}
\]

分析不同 Query 对条件帧 Block 的访问需求是否一致。

至少测量：

- Query-wise Top-K Block 集合的平均重合率。
- Query-wise Jaccard。
- 邻近 Query 与远距离 Query 的集合重合率。
- 全局共享 Top-K 对各 Query 的 Mass 覆盖。
- P50/P90/P99/Max 的逐 Query Mass 损失。
- 不同 Query Group 的 Block 需求重合度。
- 各组选择集合的 Union Ratio。

空间 Group 首轮采用固定8×8 Query Window，即64组，不引入训练或动态聚类。

另使用逐 Query 独立 Top-K 作为离线诊断参考，比较全局共享选择与独立选择的 Mass 损失差距。

独立 Top-K 不作为可部署方案，不开发对应 Kernel。

## B4. Attention 输出误差分解

对于固定 Q/K/V，令 S 为保留集合、D 为排除集合。

利用数学恒等式：

\[
o_i-o_{i,S}
=
\delta_i(o_{i,D}-o_{i,S})
\]

其中：

\[
\delta_i=\sum_{j\in D}A_{ij}
\]

逐 Query 计算：

- Mass 损失 \(\delta_i\)。
- Value 差异 \(D_i=\|o_{i,D}-o_{i,S}\|_2\)。
- 实际输出误差 \(\delta_iD_i\)。
- 原始输出范数。
- Projection 前后的绝对误差与 Relative L2。

通过直接紧凑 Attention 重放验证恒等式。

处理零分母及数值稳定性问题。

重点回答：

L0 的误差较大主要是由于 Mass 损失较高、Value 差异较大、原始输出范数较小，还是多个因素共同作用？

对 Output Projection 后的误差，可利用其线性性质进一步分析：

\[
\Delta o_{\mathrm{proj}}=W_O\Delta o
\]

分别记录误差范数变化及相对误差分母。

不得将不同因素的相关性直接解释为独立因果贡献。

## B5. 特征空间分析

利用原始投影及 RoPE 后的 Q/K/V：

- Q：当前帧4096×256。
- 条件帧 K/V：4096×256。

逐层计算：

- 奇异值谱。
- 累计能量。
- Effective Rank。
- Feature Norm 分布。
- Token 间余弦相似度。
- Block 内与 Block 间 Value 差异。

累计奇异值能量：

\[
E_l(r)=
\frac{\sum_{i=1}^{r}\sigma_{l,i}^2}
{\sum_{i=1}^{256}\sigma_{l,i}^2}
\]

记录 r=16、32、64、128 时的能量保留率。

该阶段只分析 SVD 特征可压缩性，不开发 SVD Selector，不将奇异值能量等同于 Attention Score 预测精度。

## B6. Phase B 交付

必须生成：

1. 逐层 Memory Source Attention Mass。
2. 逐层 Token/Block Entropy。
3. Block Budget–Retained Mass 曲线。
4. Query-wise Block Demand Heatmap。
5. Query Group Overlap Matrix。
6. Mass Loss 与 Value 差异散点图。
7. Attention 误差数学分解图。
8. Projection 前后误差比较。
9. Q/K/V 奇异值谱。
10. 逐层最差 Query 空间分布。

报告每个假设的支持证据、反对证据及尚缺证据。

---

# Phase C：单帧、单层因果干预

## C1. 实验目标

区分：

- L0 本身产生的误差是否更大。
- 相同局部误差是否在不同层产生不同的下游影响。
- L0 是否真正决定最终 Mask 质量。

## C2. 最小实验矩阵

固定原始 Top-K SMR、O1、4×4 Block。

选择 F7 和 F14。

每次均从未经干预的同一 E0 帧前状态开始。

| 配置 | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| E0 | 256 | 256 | 256 | 256 |
| Only-L0 | 128 | 256 | 256 | 256 |
| Only-L1 | 256 | 128 | 256 | 256 |
| Only-L2 | 256 | 256 | 128 | 256 |
| Only-L3 | 256 | 256 | 256 | 128 |

表中为各层保留的 Block 数量。

每个干预只改变一个 Cross-Attention 层的条件帧访问集合。

其余层按当前干预后的真实状态继续运行，不使用保存的 E0 中间特征替换正常计算。

每个分支运行结束后恢复原始状态，不允许不同干预之间相互污染。

共8个单层干预 Case，外加必要的 E0 控制。

## C3. 误差传播指标

从被干预层开始，逐层记录：

- Cross-Attention 输出 Relative L2、RMSE。
- Residual 后特征误差。
- FFN 后特征误差。
- 下一层 Query 特征偏差。
- 下一层 Attention 输出偏差。
- 最终 Memory Attention 输出偏差。
- Mask Decoder Logits Relative L2。
- Mask IoU、Dice、Boundary F1。

绘制：

- Layer-to-Layer Error Propagation Matrix。
- 干预层与最终 Mask IoU 的关系。
- 中间特征误差传播轨迹。

注意当前误差大小与下游误差传播能力不是同一个概念。

## C4. 可选的等幅误差干预

仅当 C2 无法区分“局部误差大”和“传播敏感性高”时执行。

使用真实 B50 裁剪产生的 Attention 输出误差方向：

\[
\Delta_l=O_{l,\mathrm{B50}}-O_{l,\mathrm{E0}}
\]

将其缩放为预先规定的相同 Relative L2 幅度，注入各层原始 Cross-Attention 输出。

比较不同干预位置对最终输出的影响。

若误差方向不同，必须明确其仍是特定方向下的敏感性实验，不是完整 Jacobian 或普遍敏感性证明。

该实验仅用于归因，不属于真实 Selector 质量或加速结果。

---

# Phase D：最小视频闭环

## D1. B75 诊断

执行已经提出的单条 Top-K O1 B75 闭环：

```text
[192, 192, 192, 192]
```

沿用原始18帧视频及 F7–F17 启用区间。

质量门槛保持：

- Mean IoU ≥ 0.98。
- Min IoU ≥ 0.90。
- 无新增持续目标丢失。

必须使用候选自身当前状态计算 O1。

不得使用未来帧或原始模型分叉后的状态辅助选择。

B75 无论成功或失败，都不能直接判定整个固定 Block 路线的可行性。

## D2. Layer-aware 等预算比较

仅当 Phase B/C 对保护 L0 提供足够支持时执行以下一对闭环。

| 配置 | L0 | L1 | L2 | L3 | Block 总数 |
|---|---:|---:|---:|---:|---:|
| Uniform-B62.5 | 160 | 160 | 160 | 160 | 640 |
| Protect-L0 | 256 | 128 | 128 | 128 | 640 |

两种配置均保留640个跨层条件帧 Block，共10240个跨层条件 Token。

原始全量四层共16384个条件 Token。

两种方案的条件帧理论计算压缩率均为37.5%。

在 Top-K F7 的完整 K/V 口径下，四层 QK/PV 理论算量削减约16.62%。

必须依据各层实际 Nk 重新计算，不将理论预算直接当作实际加速。

该对照用于验证：

同样的计算预算，保护 L0 是否比均匀分配预算获得更好的分割质量？

如果 Phase C 表明其他层更敏感，不擅自修改实验配置，先提交证据并申请审核。

## D3. 闭环指标

沿用 V3-MVP01 的完整质量口径，包括：

- F7–F17 Mean/Median/Min/P10 IoU。
- Dice。
- Logits Relative L2。
- Boundary F1。
- 逐帧面积偏差。
- Memory Encoder 漂移。
- SMR FIFO Jaccard。
- 目标丢失及恢复情况。
- 逐层 Attention 误差。
- 实际 Nk 与完整 FLOPs。

重点分析 F7 首次干预、F14 最差帧及后续恢复，但不得针对单帧调参。

无 GT 时，所有质量指标必须表述为相对 E0/G0 的一致性。

---

# Phase E：研究决策

最终报告必须回答：

1. 源码中是否存在能够解释层间异质性的结构因素？
2. L0 是否更依赖条件帧？
3. L0 的重要信息是否更分散？
4. L0 是否具有更高的 Query 需求异质性？
5. Mass Loss 和 Value 差异分别如何影响局部误差？
6. Output Projection 和相对误差分母是否影响层间比较？
7. L0 是否对最终 Mask 具有更高的干预敏感性？
8. 等预算逐层分配是否优于统一预算？
9. Q/K/V 是否呈现不同的低维特征潜力？
10. 是否值得进入 SVD + QUEST 的低成本动态 Selector 实验？

研究决策：

- 若 L0 的主要问题是条件帧高度依赖，优先考虑保护 L0 或提高 L0 Budget。
- 若主要问题是 Query 需求分散，优先研究共享 Block 评分目标及 Query Group。
- 若主要问题是 Value 异质性，研究 Value-aware 评分。
- 若主要问题是下游误差传播，研究 Layer-aware Sensitivity Budget。
- 若低维特征存在明显层间差异，未来研究 Layer-aware SVD Rank。
- 若没有可靠的质量改善证据，不扩大系统实现。

所有机制结论必须区分观测、数学推导与因果干预证据。

---

# 2. 统计、可靠性与实验纪律

延续既有 Profiling 审计标准：

- 记录实际环境、模型哈希、输入哈希和源码版本。
- 保存逐 Case、逐 Layer、逐 Query 的原始或必要汇总数据。
- 不覆盖历史结果。
- 不删除负面或异常样本。
- 区分绝对误差、Relative L2 和输出范数。
- 不混用逐 Case 分位数的均值与合并样本分位数。
- 不将同一视频中的帧、层或 Query 当作独立视频样本。
- 不将单视频结果包装为统计非劣性。
- 不使用质量运行 wall time 作为 Profiling 数据。

本轮不要求 ABBA 性能测试，因为当前任务是质量机制归因，而不是性能比较。

---

# 3. 交付与 GitHub 归档

建议建立独立分支：

`research/v3-layer-sensitivity-mvp02`

新增目录：

```text
pc/structured_memory/v3_layer_sensitivity/
    EXPERIMENT_PROTOCOL.md
    README.md
    REPRODUCTION.md
    src/
    tests/
    configs/
    results/
        raw/
        summary/
        correctness/
        attribution/
        sensitivity/
        quality/
    figures/
    reports/
        V3_MVP02_A_SOURCE_AUDIT.md
        V3_MVP02_B_ERROR_ATTRIBUTION.md
        V3_MVP02_C_LAYER_INTERVENTION.md
        V3_MVP02_D_CLOSED_LOOP.md
        V3_MVP02_FINAL_REPORT.md
    evidence_hashes.csv
    validation_summary.json
    environment.txt
```

各阶段独立 Commit 和 Push。

不得修改或覆盖 MVP01 已归档报告。

不上传权重、大型 Q/K/V Tensor、未授权数据及敏感信息。

每次提交后回读远程 SHA。

---

# 4. 执行授权与停止条件

当前只授权 Phase A、B、C。

完成源码审计、冻结 Trace 归因及单帧单层干预后，提交 GitHub 并暂停审核。

Phase D 的 B75 和 Layer-aware 等预算闭环作为已规划的下一阶段，不在本次授权范围内自动执行。

未经审核不得进入 SVD/QUEST Selector、概率模型、存储系统、Kernel 优化或移动端部署。

本轮最高目标是解释已观察到的层间差异，而不是强行寻找一个正面压缩结果。