# EfficientSAM2 V3-Benchmark01
## DAVIS 2017 Val 全量复测与跨视频机制验证

## 0. 研究决策与任务定位

此前 V3-MVP01、MVP02、MVP03、MVP04 全部基于 bedroom18 单一视频开展。

现有数学、实现正确性和受控实验结果继续有效，但模型行为、质量、时间局部性及压缩策略的普遍性尚未获得充分验证。

本轮将已有 V3 实验迁移至 DAVIS 2017 Val 完整数据集，系统检验历史研究发现是否具有跨视频一致性。

本轮属于复现与泛化研究，不是新算法开发。

### 基准仓库

https://github.com/Iraexile/EfficientSAM2_huawei_deploy

基准 Commit：

`8e238e8c71d9b0264f537aaf2cf9383b8b6857a1`

新建独立分支：

`research/v3-davis2017-benchmark01`

建议新增目录：

`pc/structured_memory/v3_davis2017_benchmark/`

完整保留 MVP01–MVP04 的历史实验、代码、图件、数据及研究决策。

暂停此前计划中针对 bedroom18 的 Phase C 预算扩展和 F14 专项优化。

---

# 1. 总体研究目标

重新验证以下八类历史发现：

- H1：条件帧是否普遍存在可利用的空间计算冗余。
- H2：固定 Block 与逐 Token 选择之间是否存在稳定的信息保持差异。
- H3：Memory Attention 各层是否具有不同的条件帧依赖及裁剪敏感性。
- H4：Layer-aware Budget 是否在等预算下优于 Uniform Budget。
- H5：InfiniGen-inspired SVD Skewing 是否具有跨视频低维 Score 近似价值。
- H6：QUEST-inspired Selector 的质量和计算成本是否具有跨视频一致性。
- H7：Block 访问需求是否具有普遍的时间局部性及层间可预测性。
- H8：Temporal Selection Reuse 是否能够保持真实分割质量，并具有成本摊销价值。

所有假设均允许失败。

不预设 bedroom18 上的现象一定能够推广至 DAVIS。

---

# Phase 0：Benchmark 基础设施

## 0.1 数据集下载与验证

使用 DAVIS 2017：

- Semi-supervised VOS。
- 480p。
- 官方 TrainVal 数据包。
- 正式评价采用 `ImageSets/2017/val.txt` 中全部30个视频。
- Train 集仅允许用于独立校准和开发测试。

官方下载页面：

https://davischallenge.org/davis2017/code.html

官方评价工具：

https://github.com/davisvideochallenge/davis2017-evaluation

EfficientSAM2 官方实现：

https://github.com/jingjing0419/Efficient-SAM2

优先检查本地是否已有完整数据集，避免重复下载。

记录下载来源、压缩包 SHA-256、官方视频列表哈希及解压后数据完整性。

生成 Dataset Manifest：

- 视频名称。
- 帧数量及完整帧索引。
- 图像尺寸。
- 标注尺寸。
- 首帧 Object IDs。
- 每视频对象数量。
- 原图和 Annotation 对应关系。
- 缺失、损坏或异常文件。

正式数据集必须包含全部30个 Val 视频。

不能根据模型表现排除困难视频。

数据集不提交 GitHub。

## 0.2 统一模型和环境

保持历史 V3 设置：

- SAM2.1 Hiera Tiny。
- 使用既有 checkpoint，并核对 SHA-256。
- PyTorch FP32。
- TF32 关闭。
- 原始模型权重不变。
- 原始 Image Encoder 路径。
- 禁用此前 V3 未使用的额外 SWR/WB 近似模块。
- Memory 选择、FIFO 和 Object Pointer 语义与历史实验一致。
- 固定4×4 Memory Block。
- Top-K drop ratio = 0.95。
- MTP threshold = 0.5。
- 其他参数严格继承原实验配置。

检查实际源码与配置，不仅凭参数名称推断启用状态。

若官方 DAVIS 推理入口的默认配置与历史 V3 不同，不能直接混用。

本轮复现的是当前项目的 Tiny/SMR/V3 路线，不是 EfficientSAM2 原论文 Base+/Large 精度复现。

## 0.3 多目标适配

优先复用现有 predictor 及 EfficientSAM2 官方 VOS 推理入口。

必须正确处理 DAVIS 多目标场景。

每个视频使用首帧 GT Mask 初始化全部指定 Object IDs。

保证：

- Object ID 映射正确。
- 不遗漏多目标。
- 每个对象的 Memory、选择集合、FIFO、校准基等状态按照实际模型语义正确管理。
- 视频之间完全隔离状态。
- 不允许前一视频的 Block IDs、FIFO 或在线校准状态进入下一视频。
- 重叠 Mask 的处理规则与统一参考推理路径一致。
- 正式输出为 DAVIS 官方评价器支持的逐帧索引 PNG。
- 输出尺寸与官方 Annotation 对齐。

如果现有 V3 实现仅支持 batch=1 或单对象，允许增加薄适配层，逐对象独立推理并使用统一规则合成预测。

所有比较组必须使用完全相同的对象处理和 Mask 合成方式。

若逐对象独立推理与原官方多目标路径不等价，必须独立标注该测量边界，不得混报性能和质量。

除首帧初始化外，推理、校准、Selector、刷新和状态更新均禁止读取后续 GT。

## 0.4 历史代码复用与适配

优先复用：

- MVP01 Selector 和真实紧凑 Replay。
- MVP02 Layer-aware Budget Runtime。
- MVP03 SVD、QUEST、Profiling、访问预测和缓存仿真。
- MVP04 Temporal Reuse、Causal Calibration 与闭环实现。
- 历史数学及数值契约测试。

允许修改：

- 视频加载。
- 多视频任务调度。
- 多目标兼容。
- 动态视频长度。
- Trace 索引。
- 状态隔离。
- 评价器接口。
- 结果汇总及可恢复运行。

不允许改变原有算法定义、评分规则、模型权重和实验历史结果。

如发现历史实现缺陷，须独立记录 Errata，并区分历史复现与修正后结果。

## 0.5 适配验收

先从 bedroom18 与少量 DAVIS 开发视频执行 Smoke Test。

DAVIS 开发视频优先取自 Train 集。

通过以下检查后才开始正式 Val 实验：

- 历史 bedroom18 回归测试。
- 全量 Block 控制与原始参考输出等价。
- 真实 Gather 和缩短 K/V Shape。
- RoPE 原坐标正确。
- 对象指针处理正确。
- 非条件帧 SMR 语义不变。
- 原始条件帧 Memory 未被修改。
- 视频切换状态完全清理。
- 多对象输出完整。
- 官方 DAVIS 评价器能够正常读取预测。
- 预测文件、帧数、对象数与 Manifest 一致。

适配工作优先采用最小代码改动。

---

# 2. 统一实验协议

## 2.1 两种时间评价范围

### A. 历史对齐范围

F0–F17。

其中 F7–F17 为 V3 历史启用区间。

用于与 bedroom18 历史实验进行直接对照。

保留 F7、F12、F17 诊断位置。

如视频不足对应长度，记录不可用位置，不复制、插值或删除整个视频。

### B. 完整视频范围

从首帧初始化运行至视频结束。

沿用历史 V3 的 F7 启用策略，此后按各算法定义持续运行。

不得在 F17 提前停止。

DAVIS 官方评价结果使用完整视频和官方评价器规定的有效帧范围。

额外单独报告 F7 至末帧的启用区间指标，防止前期未启用帧稀释压缩误差。

如启用条件在某些实际对象状态下不满足，记录真实跳过事件。

## 2.2 冻结诊断采样

所有30个视频均进入冻结诊断。

固定采样：

- F7。
- F12。
- F17。
- 启用区间中点。
- 启用区间末段代表帧。

相对位置采样公式必须在正式运行前登记，重复帧去重。

不根据 IoU 或输出误差挑选正式评价帧。

全部对象纳入质量评价和机制诊断；若算力限制要求对详细机制插桩进行对象采样，必须事先固定规则，保留所有视频覆盖，并明确其与完整 Benchmark 的区别。

相邻帧局部性必须使用真正连续的访问 Trace。

禁止用稀疏采样帧冒充相邻帧。

## 2.3 评价指标

### 真实任务质量：主要评价依据

使用官方 DAVIS Evaluation Toolkit：

- J Mean。
- F Mean。
- J&F Mean。
- J Recall。
- F Recall。
- J Decay。
- F Decay。

保持官方对象级聚合方式。

不得用自行实现的简单 IoU 代替官方 J&F。

### 历史一致性：辅助评价依据

保持 MVP01–MVP04 的既有指标：

- Mask IoU vs 同策略 E0。
- Mean、Median、Min、P10 IoU。
- Dice。
- 历史定义的 Boundary F1。
- Logits Relative L2。
- 完全目标丢失。
- 连续低一致性帧数。
- Mask 面积偏差。
- Memory Encoder 漂移。
- Memory Attention 漂移。
- FIFO Jaccard。

官方 Boundary F 与历史固定像素容差 Boundary F1 不得混用。

### 性能与资源

- 实际 Nk。
- Tensor Shape。
- QK/PV 理论 FLOPs。
- Selector Cost。
- Gather/Concat/Pack。
- Projection/RoPE。
- Cross-Attention Latency。
- 完整 Memory Attention Latency。
- E2E Latency。
- FPS。
- 峰值 GPU 内存。
- 初始化与校准成本。
- 逻辑读写字节。

Oracle probe-inclusive 成本与真实紧凑主路径成本分开统计。

## 2.4 多视频统计

正式 Benchmark 至少提供以下三个层次的结果：

1. 官方 DAVIS 对象级聚合指标。
2. 每个视频的独立结果。
3. 以视频为单位的跨视频统计及配对差值。

记录 Mean、Median、SD、P10/P90、Min/Max。

关键对照提供视频级配对 Bootstrap 95% 区间，固定随机种子及10000次重采样。

同一视频的对象、帧、层不得作为彼此独立的视频样本执行推断统计。

技术重复用于性能波动评价，不替代独立视频。

报告改进、持平和退化的视频数量。

所有失败视频必须保留。

原始历史质量门槛继续报告，但它们是参考一致性门槛，并非 DAVIS GT 精度门槛。

本轮不事后制定有利于某个候选的真实质量阈值。

---

# Phase 1：DAVIS 原始基线

对全部30个 Val 视频建立：

| ID | 配置 |
|---|---|
| G0 | 原始完整 Memory SAM2.1 Tiny |
| E0-TK | 原始 Top-K SMR，完整条件帧 |
| E0-MTP | 原始 MTP SMR，完整条件帧 |

三条基线使用统一 Image Encoder、Prompt、精度和多目标推理协议。

G0 不额外引入 SWR 或其他未控制近似。

保存：

- 完整视频预测。
- 官方 J&F 结果。
- 每视频、每对象质量结果。
- 同状态 Q/K/V 冻结 Trace。
- 条件帧和历史帧来源映射。
- 实际 Nk。
- FIFO 生成与消费事件。
- 必要的性能基线。

尽可能通过一次基线运行采集后续所有阶段共同需要的数据。

不要为每一个阶段重新采集相同 E0。

首先完成全量路径数值控制，建立后续研究的统一参考。

---

# Phase 2：V3-MVP01 多视频复测

## 2.1 空间冗余与 Selector 对照

沿用 MVP01 原始定义：

- E0：完整条件帧。
- R0：等预算随机 Block。
- S1：前景及距离静态选择。
- O1：完整 Attention Mass。
- O2：单 Block Ablation 贡献。
- T0：逐 Token Attention Mass。

保留原始随机种子和预算：

- B25：64 Blocks。
- B50：128 Blocks。
- B75：192 Blocks。
- B100：256 Blocks。

T0 使用对应相同 Token 数量。

对 Top-K 和 MTP 的全部正式采样 Case 执行原始合法实验矩阵。

不随意增加历史协议未定义的组合。

原有 O2 精确实现若成本较高，可以分批执行或采用数学等价的向量化实现，但必须通过原实现数值对拍，不得静默替换为其他指标。

## 2.2 评价

保持历史：

- Attention Output Relative L2。
- Attention Mass 保留率。
- Global Mass Loss。
- 逐 Query Mass Loss 分布。
- O1/O2 Spearman。
- Block 空间聚集性。
- 前景/背景重要性分布。
- T0/O1 等 Token 对照。
- 不同 Layer 的预算—误差关系。
- 实际 Nk 与 FLOPs。

重点回答：

1. O1/O2 优于随机是否具有跨视频一致性？
2. S1 的失败是否只是 bedroom18 特例？
3. 固定 Block 的信息保持代价是否普遍存在？
4. 不同 Layer 的敏感性是否重复出现？

## 2.3 历史闭环复测

对全部30个视频执行：

- Top-K S1 B50。
- Top-K O1 B50。
- MTP S1 B50。

从各自真实候选状态运行完整视频。

计算官方 J&F，同时保留历史 E0 一致性指标。

不得因某个视频质量 FAIL 而停止其他视频的正式评价。

MVP01 原来未执行的 Phase D 不伪造历史复现结果。

---

# Phase 3：V3-MVP02 多视频复测

## 3.1 Phase A：结构与运行正确性

复用四层结构、独立参数、投影和 RoPE 的既有源码审计。

模型权重未发生变化时，不重复执行所有权重静态分析。

重新检查多视频、多对象及动态 Shape 下的实际运行契约。

## 3.2 Phase B：逐层归因

复现：

- 各层 Memory Source Attention Mass。
- 条件帧依赖比例。
- Block Attention Entropy。
- 全局与逐 Query 的稀疏性。
- 90%条件 Mass 覆盖所需 Block 数。
- Shared Selection 与 Independent Selection 差距。
- Query Group 选择与并集覆盖率。
- Value Difference。
- Attention 裁剪误差恒等式。
- Output Projection 前后误差。
- Q/K/V 特征有效秩与能量分布。

使用跨视频统计回答：

- L0 是否仍然具有最高条件帧依赖？
- L1 是否普遍存在较强的 Query 间需求异质性？
- L2/L3 是否普遍具有较低裁剪风险？
- 单 Query 稀疏与全局集合稀疏之间的差距是否稳定？

不得将单视频的层间排序预设为普遍结论。

## 3.3 Phase C：单层真实干预

保持原始设计：

- Only-L0。
- Only-L1。
- Only-L2。
- Only-L3。

目标层 B50，其他层完整。

至少在每视频的 F7、F14（若存在）和预登记的中后段位置执行真实串行干预。

所有干预从同一个 E0 帧前状态开始。

其他层按候选真实当前状态运行。

记录：

- 局部 CA 误差。
- 逐层传播。
- 最终 MA。
- Decoder Logits。
- Mask IoU vs E0。
- GT J/F。
- Boundary Error。

各视频的 F14 只是相同索引对照，不是预设关键帧。

不要针对 F14 调参或增加保护机制。

## 3.4 Phase D：等预算闭环

对全部30个视频执行以下已存在的历史配置：

| ID | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| D0 | 256 | 256 | 256 | 256 |
| D1 | 192 | 192 | 192 | 192 |
| D2 | 160 | 160 | 160 | 160 |
| D3 | 256 | 128 | 128 | 128 |

D0 复用已验证的 E0-TK 基线。

D1/D2/D3 使用候选自身状态在线 O1。

重点比较 D3 和 D2 的等预算质量差，以及不同视频中的改进方向。

保存完整官方 J&F 和参考一致性结果。

本阶段不加入尚未执行的 D4 或其他新的 L2/L3 预算搜索。

先验证原有 Layer-aware 结论是否具有普遍性。

---

# Phase 4：V3-MVP03 多视频复测

## 4.1 Phase A：PC Profiling

复现历史三条路径：

- A0：完整条件帧 SMR。
- A1：D3 固定真实 Block IDs。
- A2：D3 在线 O1。

A1 不计 Oracle 选择，但必须包含真实 Gather、Pack、Projection、RoPE 和 Attention。

优先执行覆盖全部30个视频的快速单层计时。

正式 ABBA 样本采用预登记的代表性视频/Shape 分层选取，不得根据快速计时的有利结果选样。

沿用：

- 3次预热。
- 10次正式采样。
- 正式比较3轮 ABBA。
- CUDA Events 与 CPU Wall Time 分离。
- 正式计时与详细插桩分离。

复测完整 Memory Attention、固定 ID 路径及在线 O1 的实际性能。

完整视频计时可复用质量运行的无干扰计时，但正式性能结论必须遵守统一配对协议。

记录：

- Nk 与有效吞吐。
- 各算子耗时。
- 实际 Selector 成本预算。
- 单层及完整 MA 收益。
- 视频长度、对象数与性能之间的关系。

不能将单层时间差直接相加为完整 MA 收益。

## 4.2 Phase B：SVD Skewing

沿用：

- B0：原始坐标联合 Q/K 显著性选择。
- B1：SVD 前 r 个方向。
- B2：SVD + 联合 Q/K 重排。

Rank 固定32和64。

保持原始范数乘积评分定义。

所有变换在 Post-RoPE 空间执行。

建立两条明确区分的校准协议：

### 校准协议 S1：历史对齐

每视频使用 F7–F9 校准，仅评价 F12 及以后未参与校准的帧。

允许作为历史数学实验的复现。

禁止将此特征基用于 F7 在线首次选择。

### 校准协议 S2：严格因果

使用每个评价视频 F1–F6 已实际获得的 Q/K，或另行固定的 DAVIS Train 校准基。

用于后续在线 Q2 和 RF。

优先复现 MVP04-B 的 F1–F6 在线校准协议。

不能读取当前视频未来帧或后续 GT。

若采用 DAVIS Train 离线校准作为附加实验，必须与同视频因果校准分开报告，固定校准清单及方法。

记录：

- Score Relative L2/RMSE。
- Top-K Recall。
- Feature Energy。
- 尾部误差。
- 完整正交变换数值验证。
- 联合通道重排的增量贡献。
- 跨视频及逐层结果。
- 实际校准成本。

## 4.3 Phase C：QUEST

沿用 MVP03 实际执行的原始 Selector 矩阵：

- O1。
- R0。
- X1 真实最大点积参考。
- Q1 完整维度 QUEST。
- Q2 低维 QUEST。
- Q3 低维 QUEST + 残差补偿。
- 原有 Q4096/Q64 组合。

使用原始 Rank、聚合规则、Block Budget 和公式。

不增加新的评分方法。

完整 Attention 只用于诊断和参考，不得隐藏在低成本 Selector 内。

复测：

- Upper Bound Violation。
- Upper Bound Gap。
- O1 Recall。
- Mass Retention。
- 逐 Query Mass Loss。
- 真实紧凑 Attention 输出误差。
- Metadata 不变性与缓存有效范围。
- Metadata 初始化。
- Query Projection。
- 实际评分、聚合、Top-K 与索引成本。

重新判断：

- QUEST 是否普遍优于随机。
- 最大点积与平均 Mass 的目标失配是否普遍。
- Q3 的数学保证是否带来质量收益。
- Selector 成本是否普遍超过压缩余量。

上界保证范围不得因观测结果而扩大。

## 4.4 Phase D：时间与层间预测

对所有视频采集 F7 至末帧的真实连续访问 Trace。

O1、Q2 Trace 始终分开。

复现：

- T0 上一帧集合复用。
- T1 原始 EMA 评分。
- T2 上一帧低维 Query 评分。
- 原始层间 E0/E1/E2 预测诊断。

记录：

- Recall@K。
- Jaccard。
- Miss Blocks。
- False Prefetch。
- Working Set Size。
- Reuse Distance。
- Query/Score Error。
- 冷启动与热启动。
- 层间实际可用预测位置。

时间局部性必须分别报告：

- 视频前段。
- 视频中段。
- 视频后段。
- 不同对象和层。
- 短期与长期访问变化。

不能仅用30个视频的整体均值掩盖个别困难序列。

## 4.5 缓存仿真

复现历史容量128/192 Blocks、无驻留/LRU/Counter 及原始预取策略。

使用同一需求 Trace 比较。

Active Set 不因缓存策略变化。

记录：

- Hit Rate。
- Demand Miss。
- 新增准备事件。
- 冗余预取。
- Eviction。
- 逻辑搬运字节。
- 完整 Repack 成本边界。

不得把缓存仿真描述为硬件 Cache 实测。

本轮不实现真实异步 Prefetch 或新缓存系统。

---

# Phase 5：V3-MVP04 多视频复测

## 5.1 Phase A：Temporal Selection Reuse

使用新的多视频连续 Trace。

保留 R1/R2/R4/RF：

- R1：每帧刷新。
- R2：每2帧刷新。
- R4：每4帧刷新。
- RF：F7 选择一次，持续复用至视频结束。

刷新规则根据实际视频长度自然延伸。

分别报告：

- 历史 F7–F17 对齐区间。
- 完整启用区间。
- 随复用年龄变化的 Recall。
- 逐层集合稳定性。
- Mass 保留率。
- 相对完整 Attention 输出误差。
- 相对当前 Trace 输出漂移。
- Selector 调用次数。
- 实际视频长度下的成本摊销。
- 最差视频、对象与帧。

历史同视频未来校准的 Trace 结果只能作为离线复现。

正式因果评价必须使用合法校准基。

## 5.2 Phase B：因果 Q2-RF 闭环

复现历史真实候选：

`[256,128,128,128]`

固定：

- B2-r64。
- Q64。
- F1–F6 因果校准。
- F7 每个压缩层首次选择。
- 后续帧持续复用。
- 完整维度正式 Attention。
- 无隐藏 O1。
- 无未来信息。
- 无冻结候选状态注入。

全部30个 Val 视频完成真实闭环。

与 E0-TK、D3 在线 O1 比较：

- 官方 J&F。
- ΔJ&F。
- 逐视频质量差。
- 参考一致性。
- 最差帧与持续退化。
- 长视频复用表现。
- Memory Encoder 与 FIFO 漂移。

历史 RF 在 bedroom18 的 FAIL 不改变本轮全量复测授权。

额外增加一条严格配对的因果 Q2-R1 闭环对照。

Q2-R1 与 Q2-RF 使用相同校准、评分方式和预算，仅改变刷新频率。

该对照属于补充归因实验，需与历史原样复现结果区分。

用于回答历史实验无法回答的问题：RF 的质量变化究竟有多少来自固定复用，而不是初始 Selector 本身。

不增加 Q2-R2/R4 的真实视频闭环。

## 5.3 实际成本边界

记录 Q2-R1/RF 的真实：

- SVD 校准成本。
- Metadata 初始化。
- Selector 调用成本。
- 复用管理开销。
- 完整 Gather/Pack/Projection。
- 完整 MA。
- E2E Latency。

质量较差的候选仍保留必要的成本诊断，但不得宣称其为部署候选。

不得使用旧单层成本和长视频帧数直接推导实测加速。

---

# Phase 6：跨视频综合分析

## 6.1 历史发现验证矩阵

对 MVP01–MVP04 每一项历史结论建立表格：

| 历史结论 | bedroom18 证据 | DAVIS 证据 | 当前判定 | 局限 |
|---|---|---|---|---|

判定使用：

- Supported：获得多视频支持。
- Conditional：在部分条件下成立。
- Not Supported：未获得支持。
- Contradicted：观察到与历史假设相反的证据。
- Not Tested：缺少必要实验。

不得仅因为 DAVIS 平均值方向一致，就忽略跨视频异质性。

## 6.2 关键质量—成本比较

至少包含：

- 原始 G0。
- E0-TK。
- E0-MTP。
- MVP01 三个历史闭环。
- D1/D2/D3。
- 因果 Q2-R1。
- 因果 Q2-RF。

形成：

- 官方 J&F 排名。
- 每视频 ΔJ&F。
- 等预算质量比较。
- 理论计算量—质量关系。
- 实测延迟—质量 Pareto。
- 实际 Selector 成本分析。

Oracle 诊断方案与真实在线候选必须区分。

不得将排除 Oracle 开销的时间当作完整 Oracle 系统的真实性能。

## 6.3 失败案例分析

不再将 bedroom18 F14 作为整个研究中心。

对 DAVIS 中实际出现的困难状态进行系统统计，包括：

- 快速运动。
- 形变。
- 遮挡与重新出现。
- 多对象干扰。
- 边界不确定性。
- 长时间 Memory 反馈。

失败类型必须基于原图、GT、预测及实际状态证据。

如果缺少官方属性标签，明确说明属于预定义规则或人工描述性分类。

选择代表性成功与失败案例，不能只展示有利结果。

本轮不执行新的事件触发刷新或特定帧调参。

---

# 3. 数据管理与实验调度

由于视频数量和长度显著增加，应提供可恢复的批量实验调度器。

要求：

- 以 Phase/Config/Video/Object 为明确任务单位。
- 任务具备唯一 ID。
- 记录 Pending/Running/Pass/Fail 状态。
- 支持断点续跑。
- 已完成且哈希匹配的任务不得重复执行。
- 配置变更后不得误用旧结果。
- 每个视频结束后落盘。
- 异常退出保存失败原因。
- 正式结果汇总时检查任务完整性。

先根据 Dataset Manifest 计算真实 Case 数量、预计计算资源和本地存储需求。

使用小规模开发 Smoke Test 估算实际耗时。

若资源不足：

- 保留全部30个视频的完整质量评价。
- 优先复用 Trace。
- 对昂贵机制诊断采用事先登记的分层采样。
- 明确报告未执行矩阵及覆盖率。
- 不得静默缩小数据集或声称完成未执行实验。

大型 Q/K/V 不要求全部长期驻留磁盘。可以按视频分批采集、复用、计算并归档必要统计，但必须保证关键结果可复现。

不上传数据集、模型权重、大型 Tensor 和未授权图像。

---

# 4. 统计报告及图件要求

沿用历史 V3 的严格分析标准。

每阶段保存：

- 原始配置。
- 逐 Case CSV。
- 汇总 CSV/JSON。
- 数值正确性验证。
- `analysis-report.md`
- `stats-appendix.md`
- `figure-catalog.md`
- 实验环境与源码哈希。
- 复现命令。

本轮正式生成以下核心图件：

1. DAVIS 基线逐视频 J&F。
2. MVP01 Selector 质量与预算曲线。
3. 固定 Block/逐 Token 配对差异。
4. 各层 Memory Source Attention Mass 跨视频分布。
5. 全局/逐 Query 稀疏性对照。
6. 单层干预敏感性分布。
7. D3−D2 等预算逐视频质量差。
8. 理论 FLOPs 与实际 Latency。
9. SVD Rank–Score Error。
10. SVD 联合重排消融。
11. QUEST 上界误差与 Selector 成本。
12. 相邻帧访问 Recall 分布。
13. 长期复用 Recall–Age 曲线。
14. 缓存命中与净准备量对照。
15. Q2-R1/RF 真实 J&F 对照。
16. 多视频质量—延迟 Pareto。

实际未执行的实验不生成占位结果。

图件要求与历史图件 QA 对齐：

- 数值可追溯。
- 单位、参考模型与评价范围明确。
- 坐标范围合理。
- 图例、标签及字号清晰。
- 不隐藏失败样本。
- 导出 PNG/PDF/SVG。
- 通过图件数值及视觉检查。

---

# 5. 研究纪律与停止规则

本轮属于预登记的多视频复测。

以下情况必须停止对应运行并修复：

- 状态污染。
- 多目标结果错误。
- 未来信息泄漏。
- 数值契约失败。
- 数据集缺失。
- 预算不正确。
- RoPE 或原始 SMR 语义被破坏。

以下情况不是提前终止正式多视频评价的理由：

- 某个视频质量差。
- 某个候选未通过历史一致性门槛。
- 某个视频存在特殊失败帧。
- 初步结果与历史结论相反。
- 某方法暂时未观察到性能收益。

保留完整负面结果。

不在 DAVIS Val 结果出来之后反复调参，再将同一结果称为独立验证。

DAVIS Val 本轮用于广泛复测与研究决策；未来最终候选仍需在未参与方案选择的独立数据集上验证。

---

# 6. GitHub 交付

建议目录：

```text
v3_davis2017_benchmark/
  README.md
  EXPERIMENT_PROTOCOL.md
  REPRODUCTION.md
  configs/
  src/
  tests/
  manifests/
  results/
    summary/
    per_video/
    correctness/
  reports/
  figures/
```

阶段报告：

- `V3_DAVIS_PHASE0_INFRASTRUCTURE.md`
- `V3_DAVIS_PHASE1_BASELINE.md`
- `V3_DAVIS_PHASE2_MVP01_REPLICATION.md`
- `V3_DAVIS_PHASE3_MVP02_REPLICATION.md`
- `V3_DAVIS_PHASE4_MVP03_REPLICATION.md`
- `V3_DAVIS_PHASE5_MVP04_REPLICATION.md`
- `V3_DAVIS_FINAL_REPORT.md`
- `V3_DAVIS_RESEARCH_DECISION.md`

每个阶段独立 Commit、Push。

提交后回读远程 SHA。

保留实验任务状态、配置哈希、源码 provenance 及完整结果索引。

---

# 7. 本轮执行授权

授权按顺序执行：

Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6。

Phase 0 完成正确性检查后才允许启动正式 Benchmark。

先完整固化实验协议，再执行 Val。

本轮不授权：

- 新的 Block Budget 搜索。
- D4 等未执行新配置的扩展闭环。
- 新 Selector 设计。
- 自适应刷新机制。
- 真实缓存系统。
- 异步 Prefetch。
- 新 GPU Kernel。
- 模型训练。
- CPU/NPU 移动端部署。

完成全部可执行的复测、严格统计、图件、复现说明和远程归档后暂停审核。

最终报告必须回答：

**此前基于 bedroom18 得到的哪些 V3 结论能够在 DAVIS 2017 Val 的30个视频上重复出现？哪些只是特定视频现象？哪些机制具有真实任务质量和系统性能方面的进一步研究价值？**