# KVR-01 / KVR-02 后续验证协议草案

本文件只是后续协议，不是实施授权，也不代表实验已经运行。

## 1. 共同冻结项

- U50-S64-P1 + B2；4×4 Block、Top-128、全部 4096 Query、SMR、BF16 Bank 和原始 RoPE 坐标不变。
- 每对象固定 F0 条件帧；非条件 FIFO、recent 和 Pointer 独立逐帧更新。
- 参考路径关闭跨帧缓存，候选路径只改变条件 K/V 的跨帧物化位置。
- 同一后端、同一模型、同一真实输入、同一编译与线程配置。
- 禁止参考状态注入、参考写回、冻结后续 Memory 或冻结下游 Query。
- 固定输入 Replay 可以冻结真实 Block IDs；因果实验不得冻结。

候选对照：

| ID | 条件 K | 条件 V |
|---|---|---|
| R0 | 每帧完整计算 | 每帧选中部分计算 |
| R1 | 完整 Post-RoPE K 跨帧缓存 | 每帧选中部分计算 |
| R2 | 每帧完整计算 | 全量 Projected V eager 缓存 |
| R3 | 完整 Post-RoPE K 跨帧缓存 | 全量 Projected V eager 缓存 |
| R4 | 完整 Post-RoPE K 跨帧缓存 | 首次被选中时计算并缓存 |

R2/R3 是理论对照；R4 需要把动态索引、扩容、校验和回收全部纳入实现与成本。

## 2. KVR-01：固定输入数值 Replay

### 2.1 输入

优先复用 KVR-00 已检查的 PC Trace 和同源 Mate 80 资产。原生 Post-Projection Bank 缺失时，先新增诊断采集；不得混入旧 M2、R2 或不同 Run 的 Tensor。

### 2.2 逐层检查

对四层分别比较：

1. F0 有效 Bank Feature、空间位置和 `tpos[6]`。
2. K Projection 输入、K weight/bias 和原始 Token IDs。
3. 完整 Post-RoPE K；候选缓存读取不得二次 RoPE。
4. 完整 Projected V；V 不得施加 RoPE。
5. S64 Score、完整 Softmax 分母、Block Mass、Top-128 边界和整数 Block IDs。
6. 紧凑 K/V、原位置、Attention 概率、Recent scores／V。
7. 各层 Attention 输出、FFN 输出和四层最终 MA 输出。
8. 非有限值、shape、dtype、stride、generation 和失效行为。

同后端确定性复用可额外要求缓存 Bank 字节保持一致；跨后端沿用既有同输入算子数值门 `atol=rtol=1e-4`，并分别报告 byte equality、最大绝对误差、Relative L2、violations 和首个差异位置。不得把容差通过写成跨后端逐位一致，也不得事后放宽容差。

### 2.3 故障注入

只在独立结构测试中验证失效：

- 修改 F0 Feature／Position／RoPE／权重／层／对象／dtype／generation，缓存必须拒绝或失效。
- 只改变当前 Q、SMR 或 Block IDs，完整 Bank 必须保持有效，紧凑输出必须更新。
- 修改 FIFO、recent 或 Pointer，条件 Bank 必须保持有效，动态尾部必须更新。

故障注入不进入真实因果质量或性能结果。

### 2.4 通过条件

四层所有结构契约、整数 ID 契约和既有数值门通过；无新增崩溃、非有限值或错误缓存命中。若失败，保留原始证据并停止性能实验。

## 3. KVR-02：真实因果闭环

### 3.1 运行方式

先用 dog-agility F0–F17，首帧 GT 初始化，后续各路径独立因果推理；在线算法启用帧与既有冻结 M2 协议保持一致。以 F7–F17 为 11 个在线帧时，缓存从第一次在线使用建立，后续不得参考写回。

R0/R1/R2/R3/R4 使用相同输入和相同 B2 语义。完整保存逐帧 Mask、Logits、Memory、Pointer、FIFO、SMR IDs 和 Block IDs。重点检查真实 FIFO 滑窗及缓存 generation，不只检查 F7。

首个片段通过后，才按与 CAT-00 共同确认的少量 Train 视频做泛化筛选；不直接展开全量 Val 真机实验。

### 3.2 数值与质量

诊断：

- Logits Relative L2、Memory／Pointer 误差、BF16 Bank bit mismatch。
- SMR 和 Block IDs Recall／Jaccard、Top-K 边界评分间隔。
- 非有限值、FIFO producer／consumer、shape／ID／generation 契约。

任务质量：

- GT IoU（J）、Boundary F、J&F。
- F7 后变化、最差帧、连续退化及后续 Memory 误差传播。
- 同时比较各候选与同源无缓存参考，不能只用两个候选彼此接近证明部署正确。

沿用此前 J 和 J&F 相对同源参考不下降超过 1 个百分点的探索性筛选门槛；运行前补充冻结最差帧与连续退化规则。短片段不是 DAVIS 官方全量评价。

### 3.3 性能仅在数值和因果门通过后启动

先固定输入 Replay，再完整视频同进程交替 ABBA。分别测量：

- 一次性缓存构建及每帧命中／失效。
- 完整条件 K/V 准备、动态索引、校验和 Gather。
- 四层 BuildVideoMemory、Memory Attention、ModelPredict。
- 帧级 E2E 和完整片段推理；初始化、加载和稳态分开报告。
- 逻辑 Payload、实际 Workspace、索引、进程内存高水位、温度和频率。

保留所有正式样本、执行顺序和三轮配对差。独立组件耗时不得相加冒充组合路径或 E2E。若没有可重复净收益，保留负面结果并停止，不通过删除不利轮次或新增变体重测。

## 4. 停止规则

任一后端出现新增数值差异、ID 错误、结构异常、质量不可接受退化或缓存失效错误，即停止对应性能组。KVR-01/02 不引入 Group-wise、Temporal Reuse、SVD／QUEST、新预算、新 Kernel、异步 Prefetch 或 NPU／GPU 优化。
