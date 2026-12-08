# KVR-00：条件帧 K/V 跨帧投影复用审计

## 0. 状态与边界

- 任务：Issue #13，ESMA / CAT Research Plan v1.0 的 KVR-00 人工研究交接。
- 冻结算法：U50-S64-P1 + B2；不改变 4×4 Block、Top-128、S64、SMR、Attention、BF16 Memory Bank 或因果协议。
- 源码基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`。
- 在线证据基线：`857f330d357904c57cf3583038458d156295e51d`。
- 本轮只做源码／导出图审计、既有真实资产的小规模离线检查、理论成本与后续协议设计。
- 未执行新视频、新模型推理、真机实验、ABBA、Profiling 或 KVR-01/02 实施；未产生延迟收益结论。

## 1. 结论摘要

**在当前“每对象一个固定 F0 条件帧、条件 Feature 与位置不再改变”的冻结协议下，四层条件帧 K/V 的跨帧复用在数学和已有真实资产层面可行。**

最重要的约束是：

1. 可跨帧保存的是每层 **完整 4096 Token 的 Post-RoPE K**，以及每层 **Post-Projection V**。K 已含 RoPE，消费时不得再次施加 RoPE；V 不做 RoPE。
2. 四层使用不同的 Q/K/V 权重，缓存必须按层隔离，不能跨层共用投影结果。
3. 在线 Selector 在全量 Softmax 分母和条件 Block Mass 上依赖完整 K，因此 **不能只缓存 Top-128 对应的 K**。每帧 Block IDs 改变只触发紧凑读取重建，不使完整条件 Bank 失效。
4. 非条件 FIFO、recent frame、Object Pointer、当前 Query 及其位置具有不同生命周期，不在本缓存中复用。
5. K-only 的投影节省最直接；V-only 的全量预投影会为未被选中的 Token 付费；按需 V 可避免该初始化浪费，但引入动态索引、扩容和校验成本。
6. 本轮没有证明真实硬件净收益。理论 FLOPs 不代替缓存读取、Gather、运行时调度、内存占用和端到端延迟测量。

建议后续优先做 **K-only 与 K + 按需 V** 的固定输入数值 Replay；只有数值门和因果门通过后，才授权真实性能实验。完整 K+V 预投影保留为简单、确定性的对照，不预设其优于按需方案。

## 2. 真实数据流与生命周期

详细机器可读表见 `SOURCE_GRAPH_DEPENDENCIES.csv`。

### 2.1 条件帧输入

原生 `BuildVideoMemory` 对条件区域执行：

```text
Bank[0].Feature + (spatial_position + maskmem_tpos_enc[6])
```

冻结配置中条件帧 `t_pos=0`，所以使用 `num_maskmem - t_pos - 1 = 6` 的时间位置槽。空间位置和该时间位置在四层间相同，但每层后续使用不同投影权重。

条件 Feature、条件 Position、FIFO 历史、recent frame 和 Pointer 是不同数据域。FIFO 滑窗及 recent／Pointer 变化不能被视为条件 Feature 变化。

### 2.2 每层 Cross-Attention

对第 `l` 层：

```text
M       = condition_feature                  [4096, 64], FP32
P       = condition_position                 [4096, 64], FP32
K_in    = M + P
V_in    = M
K_proj  = Linear_l,k(K_in)                   [4096, 256]
K_cache = RoPE(K_proj, original_token_ids)   [4096, 256]
V_cache = Linear_l,v(V_in)                   [4096, 256]
```

`norm2` 只作用于当前 Query 侧 `tgt`，不作用于 Memory。K 使用原始 Token ID 选择 RoPE 行；紧凑 Block 顺序不是新的空间坐标。V 仅做投影，不做 RoPE。

完整 Self-Attention → Cross-Attention → FFN 四层串行关系不变。当前层输出继续驱动下一层，不能注入冻结的后续 Query 或中间特征。

### 2.3 P1 与跨帧复用的区别

既有 P1 是在**同一在线帧**复用评分阶段已经得到的完整 Post-RoPE K，再 Gather 紧凑 K，避免评分与正式 Attention 之间重复 K Projection。

KVR 研究的是把该完整条件 K（以及可选 V）进一步保留到后续在线帧。二者可以组合，但 P1 的既有证据不等于跨帧缓存已经实现或提速。B2 只直接复用已有 SMR IDs，也不改变上述 K/V 数值依赖。

## 3. 源码与导出图审计

只读解析的真实导出图身份：

- 模型 SHA-256：`81254a1d4d752b830c150030af8230a7d2fa59ba87c3c9ab7a0c099aab60015b`
- Initializers：106；Nodes：1563。
- 四层 Q/K/V weight/bias：共 24 个 projection initializers。
- 四层 Q、K、V 权重哈希分别在四层间均不同。
- 所有 K/V weight shape 都是 `256×64`，即实际 dense projection 为 **64→256**，不是 256→256。

RoPE 全表 shape 为 `[28672,128]`：

- cos：`a3603dd19d6bce14542187534ea45a836ab5bbd8889766028c47131559316c34`
- sin：`e571508b18b8b36cb72327654d4ed042ed0a536b3e1d6bb393f3446137fec1df`

两张表各有四个 Gather consumer。图中 4096 行 Query／条件区域常量按内容只有两种唯一哈希：

- cos：`585fe40dad7e7f461d07b6505d037057d3b84cc20c98df31c1b78d9f4b597f9d`
- sin：`43fc9b6dbfd1f835732c90d4d8796fd89ba71609ca5111ffd293c0e84b9ff18a`

原始 CSV 与 JSON 只保存名称、shape、consumer 和哈希，不发布权重或 RoPE 数值。

## 4. 既有真实资产离线检查

脚本：`src/check_real_assets.py`；汇总：`results/offline_check_summary.json`。

### 4.1 Mate 80 同源因果资产

输入来自 Run ID `MVP03A1_20261207T0900Z` 的同一次 F0–F7 因果运行，只使用其 F1–F7 四层 BuildMemory／Position 和 F0 Bank／位置常量。本轮没有重跑手机。

| 检查 | 数量 | 结果 |
|---|---:|---|
| F1–F7 × 四层，条件 Feature 前 4096 Token 跨区域逐字节比较 | 28 | 全部一致 |
| F1–F7 × 四层，条件 Position 前 4096 Token 跨区域逐字节比较 | 28 | 全部一致 |
| F0 NCHW Bank 转 Token-major 后等于条件 Feature | 1 | 逐字节一致 |
| `spatial + tpos[6]` 等于条件 Position | 1 | 逐字节一致 |
| **合计** | **58** | **58/58 PASS** |

每个比较区域为 1,048,576 字节。条件 Feature 唯一 SHA-256 为 `464b53ceaccacfc81202da02be185f75349868d391fab85e7fa6aff9ae9896ec`；条件 Position 唯一 SHA-256 为 `401e06db639b797062f024dd514217fab87ca12eac2ccf3ca7f53e49ff4aef2e`。

这些结果证明该 Run 内投影前条件输入保持稳定，**不等于已经验证跨帧 Post-Projection Bank，也不等于跨后端逐位一致**。MVP-03-A1 原有的 58 项历史参考诊断失败保持原状；它们与本轮 58 项条件区域结构检查不是同一指标。

### 4.2 PC 真实 Trace 投影与 Gather

输入为 `development_dogagility_f07_o0` Train development smoke Trace 及其真实 ONNX 权重。该 Trace 不是 P1 Val30 质量证据。

使用 NumPy 按真实权重计算完整条件 K Projection + 原始 ID RoPE 和 V Projection，与真实 E0 中间 Tensor 比较；再直接比较真实 E0 Gather 与真实 U50 compact K/V。沿用既有 `atol=rtol=1e-4`，同时独立记录 byte equality。

| 检查 | 数量 | 数值结果 | 逐字节结果 |
|---|---:|---|---|
| NumPy 完整条件 Post-RoPE K 对真实 E0 | 4 | 0 violations；最大绝对误差 `9.5367431640625e-7` | 非逐位一致 |
| NumPy 完整条件 Projected V 对真实 E0 | 4 | 0 violations；最大绝对误差 `3.5762786865234375e-7` | 非逐位一致 |
| 真实 E0 按 ID Gather K 对真实 U50 K | 4 | 误差 0 | 4/4 一致 |
| 真实 E0 按 ID Gather V 对真实 U50 V | 4 | 误差 0 | 4/4 一致 |
| **合计** | **16** | **16/16 在既有容差内** | **8/16 逐位一致** |

8 项 NumPy 重算差异是 FP32 求值顺序级别的微小误差，不能因容差通过而改写成逐位一致。所有候选 Tensor 均无非有限值。

## 5. 理论成本

完整表见 `THEORETICAL_COSTS.csv`。统一假设：每 Token 每个 K 或 V dense projection 为 `2×64×256 = 32,768 FLOPs`；忽略 bias、RoPE、Gather、Softmax、数据搬运和运行时成本。每对象每层 U50 选择 2048 个条件 Token。

当前每个在线帧、四层条件部分：

- 完整 K：`4×4096×32,768 = 536,870,912 FLOPs`。
- 选中 V：`4×2048×32,768 = 268,435,456 FLOPs`。
- 合计：`805,306,368 FLOPs`。

每对象逻辑 FP32 缓存载荷：

| 表示 | 四层合计 |
|---|---:|
| 投影前 Feature + Position | 8 MiB |
| 完整 Post-RoPE K | 16 MiB |
| 完整 Projected V | 16 MiB |
| 完整 K + V | 32 MiB |

这些是逻辑 Payload，不含索引、对齐、Workspace、运行时对象或进程 RSS。

令 `N` 为启用在线路径后的帧数，例如 F7–F17 对应 `N=11`：

| 方案 | 初始化代价 | 相对无跨帧缓存的累计投影节省 |
|---|---:|---:|
| K-only | `536,870,912` | `(N−1)×536,870,912` |
| V-only eager | `536,870,912` | `(N−2)×268,435,456` |
| K+V eager | `1,073,741,824` | 上两式相加 |
| K + 按需 V | 首帧完整 K；仅首次出现的选中 V | `(N−1)×536,870,912 + Σ_l(N×2048−U_l)×32,768` |

`U_l` 是第 `l` 层在 N 帧内被选择 Token 的并集大小。按需 V 的总 V 投影为 `Σ_l U_l×32,768`，缓存为 `16 MiB + Σ_l U_l×1 KiB`，另需动态索引和容量管理。

关键边界：

- K-only 在 `N=1` 无节省，`N>1` 才有理论投影收益。
- V-only eager 在 `N=1` 多算 `268,435,456 FLOPs`，`N=2` 才在投影 FLOPs 上持平，之后才有正收益。
- K+V eager 在 `N=1` 的净变化为 `−268,435,456 FLOPs`，`N=2` 为 `+536,870,912 FLOPs`。
- `N=11` 时，K-only、V-only eager、K+V eager 的理论累计节省分别为 `5,368,709,120`、`2,415,919,104`、`7,784,628,224 FLOPs`。
- 上述 break-even 只针对 dense projection FLOPs，不是延迟 break-even。

## 6. 缓存失效与 CAT-03 接口

详细失效矩阵见 `CACHE_INVALIDATION.csv`。

建议每对象、每层独立 Bank，共享版本键至少包含：

```text
model identity / layer / object / F0 Feature generation /
spatial Position / tpos[6] / RoPE table and original-ID contract /
K or V weight-bias identity / dtype-layout / cache generation
```

推荐逻辑接口：

```text
ConditionBank[object][layer]
  K_post_rope: token-major [4096,256], FP32, row_stride=1024 B
  V_projected: token-major [4096,256], FP32, row_stride=1024 B
  generation, shape, dtype, source hashes, valid flag
```

Bank 在在线帧间只读；Block IDs 和当前 Q 不改变 Bank。每次在线帧仍按当帧 IDs 重建紧凑 K/V，并保持原始 Token ID、全局 Softmax 和因果 SMR 语义。

一个 4×4 Block 含 16 Token，逻辑 Payload 为 16 KiB；在 token-major 中它不是单个 16 KiB 物理连续区，而是四个 4 KiB 行段，相邻行段 stride 为 64 KiB。Block-major 可改善局部性，但需要 packing、额外写入及新的布局契约，KVR-00 不实施也不宣称其净收益。

最小失效原则与安全的整包失效可以不同：例如 RoPE 变化在数学上只直接影响 K，但实现若使用 K/V 共享 generation，应同时失效整包。不得为了保留缓存而忽略 F0 BF16 舍入后值、角色或坐标版本变化。

## 7. Mate 80 Replay 与后续门

现有 A3 Replay 已接收 `curr/curr_pos`、四层 `memory/memory_pos` 和四层动态 Block IDs；真实 PC Trace 含 Q/K/V、投影后／RoPE 后中间 Tensor、History Mask、SMR 和参考输出，适合扩展小规模固定输入 Replay。

原生 A1 资产只有同源投影前 Memory／Position，没有跨帧 Post-Projection Bank。后续必须新增一次诊断采集，或用已验证权重离线生成并明确来源，不能声称这些 Post-Projection 资产已经存在。

建议 KVR-01 新增每层完整条件 Post-RoPE K／Projected V 输入，非条件 K/V 仍逐帧计算。固定输入 Replay 可冻结 Block IDs 做算子对拍；真实因果实验禁止冻结 IDs 或参考状态注入。详细协议见 `KVR01_KVR02_PROTOCOL.md` 与 `MATE80_REPLAY_FEASIBILITY.md`。

CAT-00 的共同样本池和输入契约尚未在本轮合并。3–6 Case 校准、共同 Case 选择和正式性能矩阵必须等待该接口确认与单独授权。既有 native 构建曾使用 `-O0`，后续不得把不同优化等级的结果直接混合比较。

## 8. 研究决策与保留事项

### 可进入后续验证的方案

1. **K-only**：依赖最简单、初始化无额外全量 V 浪费，作为第一候选。
2. **K + 按需 V**：理论上限更高，但必须把动态管理成本纳入实测。
3. **K+V eager**：作为确定性对照，重点观察短视频初始化惩罚和 32 MiB 逻辑载荷。

### 尚未解决

- 跨后端数值鲁棒性、动态 Top-K 排名敏感性和真实任务质量仍需 KVR-01/02。
- 缓存读取、Gather、动态分配、内存高水位及完整四层／帧级净收益均未知。
- 多对象总容量、对象生命周期和长视频内存压力尚未测量。
- V 的按需并集增长、回收策略及碎片化尚未实现或测量。
- Block-major、异步 Prefetch、新 Kernel、NPU/GPU 不在本轮范围。

历史 Phase A FAIL、Phase C 严格验收 FAIL、Phase C.1 FAIL 及既有参考诊断失败全部保留。本轮离线 PASS 不推翻任何历史结论。

**KVR-00 结论：允许提出 KVR-01 固定输入数值 Replay 和 KVR-02 因果验证；不授权据此宣称真实性能收益，不进入实施。**
