# Phase 3 最小 FP32 Cross Attention 原型实施方案

## 0. 批准边界与目标

**本文件仅为实施方案。当前不开发 Shader、不修改 ncnn、不编译新原型、不运行设备实验。提交后暂停，等待审核。**

目标是验证：在 24 个已经严格通过的动态 Cross Replay 上，能否用一个**只替换 SDPA Kernel、其余语义与执行条件不变**的 FP32 Online Softmax 实现，建立可靠的直接 SDPA 输出对拍；只有正确性、资源与计时条件全部满足后，才冻结配置开展正式 A/B。

本方案不预设 FP32 FlashAttention 一定能在 Maleoon 920 上高效运行，也不由现有 FP16/BF16 Shader 的静态条件推导 FP32 设备可行性。

### 明确不做

- 不修改原始 PyTorch、Checkpoint、原始 ONNX/PNNX 或历史 ncnn 基线。
- 不修改 Mate 80 现有 GPU 工程的历史结果。
- 不切换 FP16/BF16，不改变 Head 数、维度、Scale、Mask、RoPE 或 Token 顺序。
- 不实现完整动态 Memory Attention、Self Attention、Selection、QKV Projection、RoPE、FFN 或视频闭环。
- 不把 G0 K07/steady 转成正式 PASS，不用它们替代 24 个动态 Replay。
- 不在参数调优结果中挑选最快数字冒充正式 A/B。

---

## 1. 基线、输入与正式样本

### 1.1 基线选择

正式基线优先使用：

```text
pc/structured_memory/gpu_fine_profile/dynamic_models/
pc/device_results/gpu_fine_profile/dynamic_run1/
```

共 24 个 Case：Top-K/MTP × Frame 7/12/17 × Layer 0/1/2/3。它们均已有：

- 原始 WB Trace 来源及来源 NPZ 哈希。
- 相同 PC 重建参考。
- FP32 Q/K/V 二进制输入。
- ncnn FP32 非融合 SDPA + Output Projection 模型。
- 历史 1 cold + 3 warmup + 10 measured 设备记录。
- 最终输出严格 PASS。

本轮新的设备执行若获批，必须生成新的独立运行目录，不能覆盖 `dynamic_run1`。

### 1.2 Smoke 与正式集合

**正确性 Smoke（诊断，不直接作为正式性能结果）：**

1. `dynamic_topk_f007_l0`：Nk=9240。
2. `dynamic_mtp_f007_l1`：Nk=14767，且不是 32 的整数倍，可覆盖尾部 Tile。

**正式集合：** Smoke 和直接 SDPA 输出对拍通过、资源方案冻结后，重新按冻结配置执行全部 24 个 Case。调优阶段的 Smoke 时间不得直接并入正式 A/B。

### 1.3 实际 Shape 与 Nk

ncnn 输入均为 contiguous FP32、`dims=3`、`c=1`、`n=1`：

| Tensor | ncnn Shape | 元素数 |
|---|---|---:|
| Q | `w=256, h=4096, c=1` | 4096×256 |
| K | `w=256, h=Nk', c=1` | Nk'×256 |
| V | `w=256, h=Nk', c=1` | Nk'×256 |
| SDPA 原始输出 | `w=256, h=4096, c=1` | 4096×256 |

Nk' 是动态选择后的实际 Key/Value 长度，不是选择前的原始 Nk：

| Mask | Frame | 原始 Nk | L0 Nk' | L1 Nk' | L2 Nk' | L3 Nk' | 对象指针数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top-K | 7 | 28700 | 9240 | 9240 | 9240 | 9240 | 28 |
| Top-K | 12 | 28720 | 9260 | 9260 | 9260 | 9260 | 48 |
| Top-K | 17 | 28736 | 9276 | 9276 | 9276 | 9276 | 64 |
| MTP | 7 | 28700 | 11088 | 14767 | 8736 | 10590 | 28 |
| MTP | 12 | 28720 | 10988 | 14725 | 8642 | 10457 | 48 |
| MTP | 17 | 28736 | 11276 | 14713 | 8639 | 10413 | 64 |

共同条件：

- Head 数 1，Head Dimension=256。
- Scale=`1/sqrt(256)=0.0625`。
- SDPA 内无 Additive/Padding Mask；SMR Bool Mask 已在 Replay 前消费。
- Q/K 已施加 RoPE；对象指针 suffix 未施加 RoPE。
- V 未加位置编码。
- Q/K/V 和 Token 顺序直接来自同一 Replay 输入，不重新选择、不排序、不去重。
- 原始 Memory 的 64 维只用于理解选择路径；本原型接收的是投影后 256 维 K/V。

---

## 2. FP32 Online Softmax 数学定义与稳定性

### 2.1 数学语义

对每个 Query 行 `i`，定义：

```text
s_j = 0.0625 * dot(Q_i, K_j)
P_j = exp(s_j) / sum_t exp(s_t)
O_i = sum_j P_j * V_j
```

实际采用分块 Online Softmax。初始化：

```text
m = -infinity
l = 0
acc[0:256] = 0
```

对第 `r` 个有效 KV Tile：

```text
S_r[j]       = 0.0625 * dot(Q_i, K_j)
tile_max     = max(valid S_r[j])
m_new        = max(m, tile_max)
alpha        = exp(m - m_new)
P_tile[j]    = exp(S_r[j] - m_new)
l_new        = alpha * l + sum(valid P_tile[j])
acc_new      = alpha * acc + sum(valid P_tile[j] * V_j)
```

遍历所有 KV Tile 后：

```text
O_i = acc / l
```

要求：

- QK、Softmax 统计和 PV 累积均使用 FP32。
- 不使用 FP16/BF16 中间存储或 Packing。
- 不改变 Scale，不对 Score 做额外 Clamp。
- 允许不同浮点累加顺序造成舍入差异，但必须通过固定严格容差。

### 2.2 首次 Tile 与无穷值处理

首次 `m=-infinity` 时，直接计算 `exp(m-m_new)` 可能形成 `-infinity - (-infinity)`。实现必须显式处理：

- 若此前没有有效 KV：令 `alpha=0`，不读取旧 `acc/l` 的有效值。
- 此后按正常公式更新。
- 当前正式 Case `Nk'>0` 且无 Mask，因此有效行最终必须有 `l>0` 且有限。
- 若有限输入下出现 `l==0`、NaN 或 Inf，标记失败，不静默改成其他数值。

### 2.3 极端数值

- 大正 Score：减去运行最大值，避免 `exp` 上溢。
- 大负 Score：允许 `exp` 正常下溢为 0，不人为抬高概率。
- 新 Tile 最大值变小：`alpha=exp(old_max-new_max)` 修正旧累积。
- 新 Tile 最大值变大：旧累积按 `alpha<1` 缩放，新 Tile 用新最大值。
- 非有限输入不作为正式性能输入；若用于诊断，必须单独标记，不能改变正式 Reference。

可另做 PC/设备小 Shape 诊断：Score 接近 0、大幅正负、指数下溢、Nk=1/31/32/33。随机或合成数据只验证边界，不计入真实 EfficientSAM2 性能集合。

---

## 3. Head Dimension=256 的 Tile／Workgroup 设计

### 3.1 初始候选 C0：保守资源版本

优先采用非 Cooperative Matrix、普通 Vulkan Compute Shader：

| 参数 | 初始值 | 原因 |
|---|---:|---|
| Query Tile `Bq` | 4 | 与现有 FA 的 M=4 对齐，控制 Score Tile 和输出累积规模 |
| KV Tile `Bkv` | 32 | 与现有 FA 的 N=32 对齐；用尾部谓词支持任意 Nk |
| Dot Tile `Bd` | 32 | 256 维分 8 次累加，避免一次性缓存完整 K Tile |
| Value 输出块 | 32 维 × 8 块 | 覆盖 256 维输出，限制 V Shared Memory |
| Workgroup | 优先 `4×subgroup_size` | 最终取值必须由设备 subgroup 与工作组限制决定 |
| Dispatch 网格 | `ceil(4096/Bq)=1024` 个 Query Workgroup，Head=1 | 每 Workgroup 内循环全部 KV Tile |

不使用 Cooperative Matrix，不依赖 FP16/BF16。工作组大小必须同时满足：

```text
workgroup_invocations <= maxComputeWorkGroupInvocations
workgroup_x <= maxComputeWorkGroupSize[0]
workgroup_count <= maxComputeWorkGroupCount
subgroup_count <= maxComputeWorkGroupSubgroups（若适用）
shared_bytes <= maxComputeSharedMemorySize
```

如果不满足，不能强行按桌面 GPU 假设编译；转入降级候选或停止。

### 3.2 FP32 Shared Memory 估算

FP32 会改变现有 FP16 Shader 的输入缓存开销。以下是**静态下界估算，不是设备实测**：

| 缓冲 | C0 大小 |
|---|---:|
| 完整 Q Tile（可选缓存）：4×256×4 B | 4096 B |
| Q 的 Dot Tile（不缓存完整 Q）：4×32×4 B | 512 B |
| K Dot Tile：32×32×4 B | 4096 B |
| V 输出块：32×32×4 B | 4096 B |
| Score Tile：4×32×4 B | 512 B |
| 行统计与 Reduction Scratch | 数百字节，随 Workgroup 改变 |

- 不缓存完整 Q、K/V 分开：约 9–10 KiB，再加对齐、bank-conflict padding 和编译器开销。
- 缓存完整 Q、K/V 分开：约 13–16 KiB。
- 若 K/V 共享同一块 Shared Memory，必须证明 barrier 与生命周期无竞争，可进一步降低占用；不能为省空间引入数据竞争。

不将完整 `32×256` K 或 V Tile同时常驻 Shared Memory，以避免单项就达到 32 KiB。

### 3.3 FP32 寄存器估算与不确定性

每个 Workgroup 的输出累积为：

```text
Bq × 256 = 4 × 256 = 1024 个 FP32 = 4 KiB
```

若分布在 128 个线程上，仅输出累积约为 8 个 FP32/线程；若为 256 个线程，约 4 个 FP32/线程。Score Tile 在 `Bq=4、Bkv=32` 时只有 128 个 FP32，也可分布在线程或 Shared Memory 中。

但要注意：

- 现有 FP16 FA 的输出累积本身也使用 FP32，因此并非所有累积寄存器都会因输入改 FP32 而翻倍。
- FP32 Q/K/V 会增加缓存、加载和临时值开销，实际向量化和寄存器分配可能改变。
- 上述只计算算法显式数组，不包含地址、索引、Dot 临时值、展开的 vec4、调度保留寄存器和编译器溢出。
- **核心 Vulkan 没有通用的“本 Shader 实际寄存器数／寄存器溢出量”查询接口。** 不能由静态数组大小保证可运行或无 Spill。

实际寄存器结论只能来自可用驱动/Profiler 的编译统计；若工具不提供，则记录 `N/A`，以编译是否成功、资源回退和独立性能实验判断，不编造寄存器数。

### 3.4 有限降级候选（仅诊断／调优）

只有 C0 因资源或编译问题失败时才考虑：

- C1：`Bq=2, Bkv=32`，降低输出累积和 Score Tile。
- C2：`Bq=4, Bkv=16`，降低 K/V/Score Shared Memory。
- 是否缓存完整 Q 作为独立调优项。

不得通过降低 Head Dimension、跳维、改 Scale、FP16 化或减少有效 Nk 来“解决资源问题”。候选配置调优完成后必须冻结一个配置，再重跑 24 个正式 Case；不同 Case 不得无记录地使用不同最快配置。

---

## 4. Maleoon 920 资源与能力查询方法

获批后第一步只新增独立能力查询工具，不运行 Attention 原型。

### 4.1 Vulkan 标准查询

使用 `vkEnumerateDeviceExtensionProperties`、`vkGetPhysicalDeviceProperties2` 和队列族查询，保存原始文本与 JSON：

- `VkPhysicalDeviceProperties`：API、驱动、vendor/device。
- `VkPhysicalDeviceLimits`：
  - `maxComputeSharedMemorySize`。
  - `maxComputeWorkGroupInvocations`。
  - `maxComputeWorkGroupSize[3]`、`maxComputeWorkGroupCount[3]`。
  - `maxPushConstantsSize`。
  - `maxStorageBufferRange`、`minStorageBufferOffsetAlignment`。
  - `maxPerStageDescriptorStorageBuffers`、`maxBoundDescriptorSets`。
- `VkPhysicalDeviceSubgroupProperties`／相应 Vulkan 1.1+ 属性：
  - `subgroupSize`。
  - `supportedStages`、`supportedOperations`。
  - quad／shuffle／arithmetic 支持。
- 若实现使用固定 subgroup：查询 `VK_EXT_subgroup_size_control` 及 required subgroup size 支持；初版优先避免强制 subgroup 扩展。
- `maxComputeWorkGroupSubgroups`（通过相应 Vulkan/ncnn 信息接口）。
- Compute Queue `timestampValidBits`、`timestampPeriod`，并重复空 Timestamp Pair 稳定性测试。
- 枚举 Cooperative Matrix、FP16/BF16 扩展仅作记录；FP32 初版不依赖它们。

ncnn 侧可复核 `vkdev->info.max_shared_memory_size()`、`subgroup_size()`、`support_subgroup_ops()`、`max_workgroup_invocations()`、`max_workgroup_size_x()` 和 `max_compute_workgroup_subgroups()`，避免主机查询与 ncnn 实际配置不一致。

### 4.2 寄存器与编译资源

- 保存 GLSL、生成 SPIR-V、编译选项、specialization constants 和哈希。
- 使用 SPIR-V 反射核对 Shared Memory、Descriptor、Push Constant 和本地工作组声明。
- 若华为 Graphics Profiler／驱动编译日志提供寄存器或 Spill 指标则保存；若不支持，明确记录限制。
- 用 C0/C1/C2 的编译结果和实际 Pipeline 创建结果判断资源可编译性，但不把“能编译”解释为“有性能收益”。

### 4.3 已有能力与待补能力

已有记录只确认 Vulkan 1.3.309、1 GiB `maxStorageBufferRange`、512 最大 Workgroup Invocations、256 B Push Constants 和稳定 Timestamp。**Shared Memory、subgroup 和实际 FP32 Shader 编译资源仍是 Phase 3 的前置未知项。**

---

## 5. Shader 与 ncnn 接口保持不变

### 5.1 外部接口

新的融合实现必须保持现有 SDPA 输入输出契约：

```text
Input 0: Q, FP32, w=256, h=4096, c=1
Input 1: K, FP32, w=256, h=Nk', c=1
Input 2: V, FP32, w=256, h=Nk', c=1
Output:  SDPA, FP32, w=256, h=4096, c=1
```

Push Constants 继续明确传递：

- Scale、src_seqlen、dst_seqlen。
- embed_dim=256、out_embed_dim=256、num_heads=1。
- Q/K/V/Output 的 `cstep`。
- 当前 Mask 配置；初版 Case 为无 Mask。

不能假设 `cstep` 永远等于紧密 `w*h`，索引必须使用接口传入的 stride/cstep。当前单 Head 不改变对象指针或 Token 顺序。

### 5.2 Replay 图保持不变

正式图仍为：

```text
Input Q/K/V → SDPA → Permute → Reshape → 同一个 Output Projection Gemm
```

只允许在独立实验副本中替换 SDPA 的 Vulkan Pipeline。Q/K/V 文件、Gemm 权重、输入输出 Blob 名称、最终 Shape 和外围命令提交方式保持一致。

PC Reference、历史 Baseline 和新 Flash 输出分开保存。不得为了调用新 Shader 而重新导出或修改原始 21 张 ONNX。

---

## 6. 直接对拍 SDPA 原始输出

### 6.1 三级 Reference

每个 Case 保存三类数据：

1. **PyTorch 原始 SDPA Reference：** 对同一输入 Q/K/V 调用 FP32 `F.scaled_dot_product_attention`，`dropout_p=0`、`is_causal=False`、Scale=0.0625，TF32=false。保存 `sdpa_ref_0.bin` 与哈希。
2. **ncnn Baseline SDPA 原始输出：** 在 Output Projection 之前读取 SDPA top blob，保存 `baseline_sdpa_out.bin`。
3. **Flash SDPA 原始输出：** 同一位置读取，保存 `flash_sdpa_out.bin`。

可选 FP64 CPU 诊断只用于定位误差来源，不替代原始 PyTorch FP32 正式 Reference。

### 6.2 读回位置与布局

复用现有精细 Profiling 的逐层执行／输出保存思路，在 `Permute` 前截取 SDPA top blob：

- 原始 SDPA 输出为 4096×256 FP32。
- 按明确的 `[Head=1, Query=4096, Dim=256]` 顺序与 PyTorch contiguous Reference 对拍。
- 不仅比较 Shape；逐元素比较数值与 Token 顺序。
- 记录首个超差位置 `(query,dim)`、MaxAbs、MaxRel、Relative L2、RMS、Violations、Nonfinite。

现有 `ref_0.bin` 是 Output Projection 后的原始 WB 最终输出，仍用于第二级整图检查，但不能替代直接 SDPA Reference。

### 6.3 两级验收

```text
A. Baseline SDPA raw vs PyTorch SDPA raw
B. Flash SDPA raw vs 同一个 PyTorch SDPA raw
C. Baseline/Flash Replay final vs 原始 WB final Reference
```

A 用来再次确认读回与 Baseline；B 是新 Kernel 的直接正确性门槛；C 检查外围接口未变。Flash vs Baseline 的差异可辅助诊断，但不能作为唯一正确性依据。

统一严格判据不变：

```text
abs(gpu-ref) <= 1e-4 + 1e-4 * abs(ref)
```

任何一级失败均标记对应 Case 严格 FAIL，不能只看最终 Gemm 输出“误差被平均”后放行。

---

## 7. 动态 Nk、非整 Tile、Padding 与顺序

### 7.1 Query 尾

当前 Nq=4096，对 Bq=4/2 均整除；实现仍需通用 `query_index<Nq` 谓词，防止未来 Shape 或调试 Shape 越界。

### 7.2 KV 尾

对 Tile 起点 `kv0`：

```text
valid_count = min(Bkv, Nk' - kv0)
```

- 越界 K/V 不读取、不写回。
- 越界 Score 不参与 max/sum。
- 不能简单把 K 填零后继续当有效 Token，因为零 K 仍可能产生有效 Softmax 概率。
- 对无效 lane 强制 `P=0`，对 `acc/l` 的贡献严格为 0。
- 最后一个 Tile 仍保持原 Key 顺序。

MTP F7 L1 的 14767 是强制 Smoke；另以 Nk=31/32/33 小例诊断尾 Tile，但这些合成例不进入正式性能表。

### 7.3 Padding 与对象指针

- cstep/对齐 Padding 不是有效 Token，Softmax 长度只认 `dst_seqlen=Nk'`。
- 对象指针已经是输入序列的一部分，SDPA 不识别、不删除、不旋转，也不重新排序。
- 不为对齐复制或重排输入；若未来确需布局转换，必须单独计时并获批，本轮初版禁止。

### 7.4 并发安全

- 每个 Query 行只能有一个明确的累积所有者，或采用确定性归约。
- Q/K/V/Score/Output 的 Shared Memory 复用必须有清晰 barrier。
- 读回前执行必要同步；输出无未初始化 Padding、越界或竞争。
- 多次 Warm Run 输出应稳定；若出现随迭代变化的非预期差异，停止并排查竞争。

---

## 8. 验证完整 Score 物化确实减少

不能只根据 Shader 名称声称融合。需要源码、Pipeline 与分配器三类证据：

### 8.1 静态证据

- Baseline 保留 `qk_cross(dst_seqlen, src_seqlen, ...)`，逻辑大小为 `Nq×Nk'×4 B`。
- Flash Shader 只允许 Q/K/V、输出、Tile 级 Shared Memory 和小型行统计；不存在 `[Nq,Nk']` Storage Buffer。
- 保存实际执行的 GLSL/SPIR-V 与 ncnn Pipeline 选择日志，证明不是意外回退到非融合路径。

### 8.2 运行证据

- 逐层记录 Buffer requested/live/peak bytes 和分配／复用次数。
- 确认 Flash 路径没有由其他隐藏 Workspace 重新分配完整 Score。
- 理论 Score 大小可单独列出，但只有分配器证据支持时才能称为“未分配的完整 Score Buffer”。
- 不把 Buffer 请求减少直接等同于 DRAM 流量或功耗下降。

### 8.3 调度证据

- 记录实际 Dispatch、GPU Barrier、Command Buffer、Queue Submit、Pipeline Bind 和 Descriptor Update。
- Baseline 历史值为每 SDPA 6 Dispatch、16 GPU Barrier；Flash 的预期融合结构不能代替新计数。
- 若 Flash 仍创建完整 Score 或回退到 Baseline，停止“融合收益”结论。

---

## 9. 完全一致的 A/B 执行与计时

### 9.1 输入和外围配置

- 同一 Case 的 Baseline/Flash 使用同一份输入二进制及 SHA-256。
- 同一 ncnn 构建配置、Allocator、Replay 图、Output Projection 权重和外围层。
- 全程 FP32；FP16/BF16/Cooperative Matrix 不开启。
- 相同 Q/K/V 上传、输入 reset/clone、内存复用策略。
- 相同设备、驱动、性能模式与热状态记录。

### 9.2 两种执行模式分开报告

**诊断模式：** 逐层 Submit-and-Wait，用于直接 SDPA 读回、正确性和逐层定位。其 Host 开销不冒充正式流水线性能。

**正式模式：** Baseline/Flash 使用相同批量编码与提交策略、相同 Command Buffer 范围和相同 Fence/Wait 规则。两边只能改变 SDPA Pipeline。

### 9.3 GPU Timestamp 边界

主指标为 SDPA 层：

```text
query0：SDPA forward 前
query1：SDPA forward/unpack 完成后
```

包含 Kernel 内必要 GPU Barrier，不包含 CPU Submit/Wait、最终 Readback 和 Output Projection Gemm。辅助指标可报告整个 Replay，但必须另列。

每例冻结配置后执行：

- 1 次 cold。
- 3 次 warmup。
- 10 次 measured。
- 保存每次原始 Timestamp、P50、P90。
- Build/Pipeline 创建与稳定执行分开。

CPU Encode、Submit API、CPU Wait、GPU Queue/Kernel 时间分列，不相加成虚构总时间。若两边 Timestamp 区间、提交方式或输入范围不同，停止正式 A/B。

---

## 10. 停止条件

出现任一情况，停止相应实现或正式性能实验并报告：

1. Maleoon 920 的 Shared Memory、Workgroup、Descriptor 或 Push Constant 限制无法容纳 C0 及有限降级候选。
2. GLSL/SPIR-V/Pipeline 编译失败，且在不改变数学语义的前提下无法解决。
3. 实际资源要求只能通过 FP16/BF16、降低 256 维、改 Head/Scale/Mask/RoPE 或删 Token 才能满足。
4. 无法建立可靠的 SDPA raw Reference 或无法在 Output Projection 前读回输出。
5. Baseline raw 对拍无法复核，或 Flash raw 在 Smoke 中严格 FAIL；不得先跑完整性能再处理正确性。
6. 非整 Tile、对象指针位置或 Token 顺序错误，出现越界、竞争、NaN/Inf、`l<=0`。
7. 新 Kernel 仍物化完整 Score，或实际回退到 Baseline，无法证明融合路径生效。
8. Timestamp 不稳定、区间不同、输入不同或提交策略不同。
9. 需要事后放宽 `1e-4 + 1e-4*abs(ref)` 才能通过。
10. 需要无限枚举 Tile/Workgroup 才能找到可用配置；限制在预先声明的 C0/C1/C2 与完整 Q 缓存选项内。

K07/steady 的历史严格 FAIL 永久保留；任何后续 Kernel 优化本身都不会自动改变其状态。

---

## 11. 实施后的输出指标

### 11.1 正确性

每个 Case、每次诊断读回保存：

- Nq、原始 Nk、Nk'、Shape、Stride/cstep、FP32、Scale、Mask、RoPE 状态。
- 输入、Reference、SDPA raw、最终输出的 SHA-256。
- MaxAbs、MaxRel、Relative L2、RMS。
- Violations、Violation Ratio、Nonfinite。
- 首个超差 `(query,dim)`／最终输出位置。
- 直接 SDPA 与最终 Replay 的独立 PASS/FAIL。
- Cold/Warm/Measured 记录分开。

### 11.2 GPU 时间与 Host 时间

- 每次 Timestamp0/1、Period、Valid Bits、GPU ms。
- P50/P90、Cold、Build、Warmup、Measured。
- Host Encode、Submit API、CPU Wait、Readback。
- 不把 Host Submit/Wait 当 GPU Kernel。

### 11.3 Dispatch／Barrier／Buffer

- Dispatch Count、Command Buffer 数、Queue Submit 数。
- GPU Barrier、Fence/Wait、Pipeline Bind、Descriptor Update 数。
- Buffer requested/live/peak、分配和复用次数。
- 理论完整 Score Bytes、实际是否分配、Flash Tile Shared Bytes。
- Shader/SPIR-V/Pipeline 配置与哈希。
- Shared Memory、Workgroup、Subgroup、可用寄存器/Spill 信息；不可获得则 N/A。

---

## 12. 正式 A/B、诊断与调优的隔离

| 类别 | 内容 | 能否进入正式 Speedup |
|---|---|---|
| 前置诊断 | Vulkan 能力查询、Shader 编译、资源检查 | 否 |
| 正确性 Smoke | Top-K F7 L0、MTP F7 L1；SDPA raw 与最终输出 | 否，冻结后需重跑 |
| 边界诊断 | Nk=1/31/32/33、极端 Softmax、非整 Tile、合成输入 | 否 |
| 参数调优 | C0/C1/C2、Bq/Bkv、完整 Q 缓存、Workgroup 选择 | 否 |
| 正式正确性 | 冻结配置后的 24 个真实 Replay，raw+final 严格判据 | 是，作为性能准入 |
| 正式 A/B | 同输入、同 FP32、同 Gemm、同提交与同 Timestamp 的 24 例 Baseline/Flash | 是，仅限正确性通过例 |
| 额外诊断 | G0 K07/steady、FP16/BF16、完整 Self/四层模型（若未来另批） | 否，不纳入本轮正式集合 |

不得只报告调优中最好的 Case，也不得把不同 Tile 配置拼成一张“最佳 Flash”正式曲线。若某些正式 Case 数值失败，保留其失败数据，不生成其正式 Speedup。

---

## 13. 获批后的最小执行顺序

1. **能力查询：** 补齐 Shared Memory、Subgroup、Workgroup、Timestamp 和可用编译资源信息。
2. **PC 参考工具：** 从 24 组输入生成直接 SDPA FP32 Reference，固定布局与哈希。
3. **C0 最小实现：** 独立 ncnn 实验副本，仅实现 Cross SDPA，不动外围 Replay。
4. **直接对拍：** 先 Baseline raw，再 Flash raw；两个 Smoke 同时检查最终输出。
5. **有限资源／参数诊断：** 仅在必要时测试 C1/C2 与 Q 缓存，保存所有负面结果。
6. **冻结配置：** 固定 Shader、Tile、Workgroup、提交与计时规则。
7. **24 例正式正确性：** 任何失败均保留并排除其正式性能结论。
8. **24 例正式 A/B：** 再执行冻结后的 GPU Timestamp 与系统指标。
9. 提交报告后暂停，不自动扩展到 Self Attention 或完整视频闭环。

---

## 14. 方案结论

该方案把最大的不确定性前置：**FP32、256 维的 Shared Memory、实际编译寄存器分配与直接 SDPA 数值正确性**。现有 FP16 FA 只能提供 Online Softmax 和 Tile 结构参考，不能证明这些 FP32 条件已满足。

建议批准的最小范围仅为：能力查询、直接 SDPA Reference 工具、C0 原型和两个 Smoke 的正确性验证。只有这些通过，才继续有限调优和冻结后的 24 例正式 A/B。

**当前仅提交方案，暂停等待审核。**
