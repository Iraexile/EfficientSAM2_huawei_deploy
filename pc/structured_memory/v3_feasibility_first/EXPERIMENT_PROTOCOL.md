# EfficientSAM2 V3 — Feasibility-First Study
## 多视频质量边界与目标硬件性能边界验证

## 0. 研究决策

暂停此前 V3-MVP01–MVP04 的全面复测计划，保留已经完成的数据、代码、报告及负面结果。

此前研究已经发现空间冗余、层间异质性、低维特征结构和时间局部性，但尚未形成同时满足质量、性能和移动端部署要求的解决方案。

本轮不再以增加机制或实验数量为目标，而是优先判断当前结构化压缩路线的实际可行性。

导师原始要求：

> 移动 SoC 的结构化内存：选择单元从 ∀token 改为固定 block/window，以保持连续内存和有限 tensor shape，让移动 CPU/NPU 的 dense kernel 吃到压缩收益。

基准 Commit：

`8e238e8c71d9b0264f537aaf2cf9383b8b6857a1`

如 DAVIS Benchmark 已有新增提交，先核查并继承合法成果，记录实际 HEAD。

建议分支：

`research/v3-feasibility-first`

---

# Track A：Algorithm Feasibility

## A0. DAVIS Benchmark 适配

使用 DAVIS 2017 Semi-supervised 480p，完整 Val 集30个视频。

数据集：

https://davischallenge.org/davis2017/code.html

官方评价器：

https://github.com/davisvideochallenge/davis2017-evaluation

复用已有 V3 实现，最小化代码改动。

固定：

- SAM2.1 Hiera Tiny。
- 原 checkpoint。
- FP32、TF32 关闭。
- 原始 Top-K SMR。
- 固定4×4 Block。
- 首帧 GT Mask 初始化。
- 全部指定对象。
- 完整视频序列。
- F7 起启用条件帧裁剪。

除首帧初始化外，禁止使用后续 GT 参与推理。

完成多目标、动态视频长度、状态隔离及官方评价器适配。

使用 bedroom18 与 DAVIS Train 开发样本完成回归及正确性检查。

正式评价采用全部30个 Val 视频。

## A1. 最小质量实验矩阵

| ID | Block Budget | 方法 |
|---|---|---|
| G0 | 完整原始 Memory | 原始 SAM2.1 |
| E0 | [256,256,256,256] | 原始 Top-K SMR |
| U50 | [128,128,128,128] | 在线 O1 |
| D2 | [160,160,160,160] | 在线 O1 |
| D3 | [256,128,128,128] | 在线 O1 |
| D1 | [192,192,192,192] | 在线 O1 |
| D4 | [256,256,128,128] | 在线 O1 |

优先复用全部历史 Selector、Runtime 和闭环实现。

D4 属于新增的最小预算候选，其余均已有历史实验基础。

研究目的：

- U50：检验较激进压缩的质量边界。
- D2/D3：验证等预算逐层分配价值。
- D1/D4：验证保护 L0/L1 的等预算价值。
- G0/E0：建立真实任务质量参考。

所有 O1 使用候选自身当前状态。

O1 是高成本诊断参考，不是数学意义上的最优选择器，也不是实际部署候选。

不得因某个视频表现较差而提前停止完整 Val 评价。

## A2. 评价指标

主要指标：

- 官方 J Mean。
- 官方 F Mean。
- 官方 J&F。
- 相对于 E0 的 ΔJ&F。
- 每视频、每对象质量。
- 每视频实际 Nk 和理论 QK/PV FLOPs。

辅助指标：

- 相对 E0 的 Mask IoU。
- Min/P10 IoU。
- Logits Relative L2。
- 持续性质量退化。
- Memory Encoder 和 FIFO 漂移。

真实 GT 质量和参考一致性严格区分。

保留历史一致性门槛，但不将其作为 DAVIS 真实精度门槛。

以视频为主要统计单位，提供配对差值、描述统计及视频级 Bootstrap 区间。

报告完整视频及 F7 至末帧的启用区间，避免未裁剪帧稀释结果。

## A3. 质量边界分析

绘制：

1. 条件帧保留比例—J&F。
2. 完整 QK/PV FLOPs—J&F。
3. D3−D2 等预算逐视频质量差。
4. D4−D1 等预算逐视频质量差。
5. 不同视频中的质量退化分布。

不围绕 bedroom18 F14 调参。

本轮不复测全部 SVD、QUEST、Prefetch 和缓存机制。

首先回答：

- 在真实 DAVIS 任务上，固定 Block 压缩是否具有质量可行性？
- Layer-aware 预算是否普遍优于 Uniform？
- 在可接受的真实质量损失下，能够获得多少计算压缩？

---

# Track B：Hardware Feasibility

## B0. 目标硬件与历史资产核查

目标：

Huawei Mate 80 / Kirin 9020。

优先验证：

1. CPU Dense Kernel。
2. NPU Dense Kernel。

回顾并复用现有：

- MindSpore Lite CPU 路径。
- NPU 转换与构图实验。
- 历史静态 Memory Attention 图。
- 已有 Shape 扫描。
- P1/P4 冻结 Replay。
- 数值对拍及端侧计时工具。

历史 CPU Shape 扫描不满足严格变量控制时，只作为背景证据，不直接用于本轮加速结论。

NPU 若构图、转换或数值验证失败，记录具体原因。

不得把当前软件路径失败直接解释为硬件不支持。

不开发新 Vulkan Kernel，不以 GPU 结果替代 CPU/NPU。

## B1. 零 Selector 成本诊断

本阶段不实现任何在线选择器。

直接准备连续、紧凑的合法 K/V Tensor，验证现有 Dense Kernel 对缩短 Shape 的响应。

优先使用 Top-K F7 的真实 Shape：

- Query 数量：4096。
- Attention 特征维度：256。
- 原始 Nk：9240。
- B75 Nk：8216。
- B62.5 Nk：7704。
- B50 Nk：7192。

补充从 DAVIS 实际 Trace 获得的少量代表性长度。

所有 Shape 必须来自真实模型约束或明确标注的受控微基准。

保持：

- 相同模型参数。
- 相同数值精度。
- 相同算子语义。
- 相同 Backend。
- 相同线程配置。
- 相同计时边界。
- 相同数据布局策略。

不使用全长 Tensor 加 Mask 冒充实际缩短 Shape。

## B2. 两级实测边界

### Level 1：单层 Dense Cross-Attention

隔离 Nk 对实际计算耗时的影响。

记录：

- QK。
- Softmax。
- PV。
- 完整 Cross-Attention。
- Projection/RoPE（若测量路径包含）。
- 峰值内存。
- 实际吞吐。

### Level 2：完整四层 Memory Attention

验证：

- E0。
- D2。
- D3。
- D1。
- D4。

固定选中 Block IDs，排除在线 Selector 成本。

实际串行执行四层，而非简单相加不同单层结果。

优先使用预准备连续数据测量理想计算收益，再测量包含真实 Gather/Pack/Projection 的现有实现路径。

两者之间的差异用于评估数据准备开销。

固定 ID 仅为受控性能诊断，不能宣称为在线算法加速。

## B3. 性能实验规范

沿用历史严格 Profiling 协议：

- 充分预热。
- ABBA 配对测量。
- 3轮正式重复。
- 每 Run 原则上10个正式样本。
- 保存全部原始计时。
- Mean/P50/P90/P99/SD。
- 配对延迟差。
- 频率与温度记录。
- 冷启动和稳态分离。

记录 CPU/NPU Backend、线程、运行时版本和实际设备执行证据。

每个 Shape 必须首先通过数值正确性检查。

如果当前 NPU 路径无法通过正确性验证，不报告其性能为有效结果。

若硬件未连接或相关权限不可用，明确标记 BLOCKED，继续 Track A，不编造结果。

## B4. 性能边界

定义：

T_base：原始完整 MA 实际耗时。

T_compact：固定 ID 紧凑 MA 实际耗时。

可用于新增选择和管理机制的预算：

T_available = T_base − T_compact。

分别报告：

- 理想预准备计算收益。
- 实际数据准备后的剩余收益。
- 各预算对应的时间余量。
- CPU 与 NPU 的差异。
- 不同 Shape 的有效吞吐变化。

不以理论 FLOPs 替代实际时间。

---

# Track C：质量—性能可行性交集

将 Track A 的 DAVIS 质量和 Track B 的目标硬件耗时进行对照。

只有硬件 Shape、模型路径及预算配置匹配时，才能建立联合质量—性能关系；冻结微基准不得冒充完整 DAVIS 端到端测试。

形成核心决策表：

| Config | J&F | ΔJ&F | FLOPs Reduction | CPU MA Latency | NPU MA Latency | Available Budget |
|---|---|---|---|---|---|---|

第一轮建议预登记探索性筛选参考：

- ΔJ&F 不低于 E0 超过1个百分点。
- 完整 MA 固定 ID 路径获得至少10%的可重复延迟降低。

这两个数值只是候选筛选目标，不是已有实验确定的最优阈值，也不是最终部署验收标准。

同时报告连续 Pareto 关系，不能只给出二元 PASS/FAIL。

## 决策规则

### 情况 A：存在明确可行交集

选择最多两个有潜力的预算。

下一轮才研究最低成本 Selector、Temporal Reuse 或 Payload Reuse。

### 情况 B：质量可接受，但硬件收益很小

暂停优化当前全局 Block Selector。

优先研究是否需要改变计算组织方式，例如 Group-wise Dense Attention。

### 情况 C：硬件收益充分，但质量明显不足

重点研究信息选择粒度和算法质量。

不优先开发缓存系统。

### 情况 D：质量与硬件收益均不足

停止当前 V3 全局共享 Block 压缩路线的继续扩展。

总结证据并重新审视研究方向。

---

# 交付与研究纪律

沿用历史实验的严格标准：

- 预登记实验协议。
- 原始数据和逐 Case CSV。
- 数值验证。
- 统计分析及必要图件。
- 复现说明。
- 源码及配置哈希。
- 独立 Commit。
- Push 并回读远程 SHA。

核心报告：

- `V3_FEASIBILITY_A_DAVIS_QUALITY.md`
- `V3_FEASIBILITY_B_HARDWARE.md`
- `V3_FEASIBILITY_C_JOINT_DECISION.md`

允许 Track A/B 独立推进，不相互阻塞。

不重复证明已经成立的数学恒等式。

不扩大 SVD、QUEST、缓存或刷新参数搜索。

不实施未经验证的新系统架构。

保留所有负面结果。

最终必须明确回答：

**在当前模型、结构化 Block 约束和 Mate 80 执行路径下，是否存在值得继续投入的质量—性能可行交集？**

完成后暂停审核。