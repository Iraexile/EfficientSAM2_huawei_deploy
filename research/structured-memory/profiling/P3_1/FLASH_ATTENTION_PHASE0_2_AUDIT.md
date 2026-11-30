# EfficientSAM2 FlashAttention 前置审计报告（Phase 0–2）

## 0. 状态与结论

**本轮仅完成 Phase 0–2，现已暂停。** 未编写设备端 FlashAttention Shader，未修改 ncnn、原始模型、ONNX/PNNX、Checkpoint 或历史基线，未运行新的手机实验，未执行 Phase 3–5 的 A/B 性能测试。

核心结论：

1. **语义审计：** 已审计路径中，未发现有意的 Head 数、Head Dimension、Scale、RoPE、Mask、Token 顺序或权重语义改变；代表路径存在数值对拍证据。但不能写成“原始 PyTorch→ONNX→ncnn 全链均已直接数值证明”——**G0 原始 PyTorch→原始 ONNX 的直接整图数值对拍证据仍不完整**。
2. **基线复核：** 27 个保存输出全部独立重算，25 个严格 PASS；G0 K01 和 24 个动态 Replay 可作为相应计算范围内的可靠基线。K07、steady 仍为严格 FAIL，只能作为诊断样本。
3. **FlashAttention 可行性：** 本地 ncnn 20261020 **已有** FlashAttention/Online Softmax，但现成实现要求 FP16/BF16 存储或 packing；当前全 FP32 实验没有使用它。现成实现不能直接用于本任务首轮“FP32 非融合 vs FP32 融合”的正式对照。自定义 FP32 Online Softmax 在数学和接口上条件可行，Maleoon 920 上的编译、资源占用、数值及性能均未验证。
4. **性能问题：** Flash 的 Speedup、中间 Buffer 节省、Dispatch/Barrier 变化和收益归因均未执行，不能给出数字，也不能预先宣称融合会加速。

---

## 1. 审计范围、方法与证据完整性

### 1.1 本轮实际操作

- 只读审查原始 PyTorch、WB 动态路径、G0 导出脚本、PNNX/ncnn 模型与 ncnn Vulkan SDPA/FA 源码。
- 只读加载历史 `fine_correctness.csv`、`validation.json`、Reference 和保存的 `gpu_out0.bin`。
- 独立计算 SHA-256，并用统一严格容差重新计算输出误差。
- 新文件仅写入 `pc/structured_memory/flash_attention/`。

未重新导出模型，未执行神经网络推理，未访问设备，未覆盖任何历史结果。

### 1.2 输入与权重固定

P0 的 Full、Top-K、MTP 三组元数据在以下控制项上完全一致：

- 18 帧 bedroom 视频：`pc/golden/video18/`。
- Box Prompt：`[210, 350, 400, 550]`；对象 ID 1。
- PyTorch `2.11.0+cu128`；CUDA 12.8；RTX 5070 Ti Laptop GPU。
- `TF32=false`，推理模式。
- Checkpoint：`pc/checkpoints/sam2.1_hiera_tiny.pt`。
- Checkpoint SHA-256：

```text
7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69
```

Top-K 与 MTP 的原始策略分别为：

- Top-K：`topk_mask=true`、`set_drop_ratio=0.95`。
- MTP：`MTP_theta=0.5`、`topk_mask=false`。
- 二者均不启用随机/均匀 Mask，不整帧剪枝，时间 stride=1。

### 1.3 哈希复核

`evidence_hashes.csv` 共记录 **447 项**，覆盖：

- Checkpoint、18 帧输入、P0 三组元数据。
- 原始模型、导出与 Replay 准备脚本。
- G0 三种 Shape 的原始/适配 ONNX、PNNX、ncnn 模型、输入和 Reference。
- 24 个动态 Replay 的 ONNX、PNNX、ncnn 模型、Q/K/V 输入、Reference、来源 P1 NPZ。
- 27 个保存的设备输出。
- ncnn SDPA、非融合 Shader、FA Shader 与设备能力记录。

哈希证据必须分开表述：本轮共为 **447 项**资产计算 SHA-256；其中 **148 项**存在历史 SHA-256 可供比较，且 **148/148 匹配**；另外 **299 项**没有历史哈希，只形成了本轮新计算的审计指纹，不能称为“与历史匹配”。缺失文件为 0，已有记录哈希不匹配为 0。

`evidence_hashes.csv` 的 `hash_evidence_status` 字段分别标记 `VERIFIED_AGAINST_RECORDED_SHA256` 和 `COMPUTED_THIS_AUDIT_NO_PRIOR_HASH`。这些哈希用于固定本轮读取的资产身份，不等于额外补做了缺失的 PyTorch→ONNX 数值实验。

---

## 2. Phase 0：原始模型语义审计

### 2.1 权威配置

权威来源：

- `pc/vendor/Efficient-SAM2/sam2/configs/sam2.1/sam2.1_hiera_t.yaml`
- `pc/vendor/Efficient-SAM2/sam2/modeling/memory_attention.py`
- `pc/vendor/Efficient-SAM2/sam2/modeling/sam/transformer.py`
- `pc/vendor/Efficient-SAM2/build_model/window_bypass.py`

关键参数：

| 项目 | 原始语义 |
|---|---|
| Memory Attention | 4 层；每层 Self + Cross + FFN |
| d_model / Head / Head Dimension | 256 / 1 / 256 |
| Self Q/K/V 投影 | 256→256 |
| Cross Q 投影 | 256→256 |
| Cross K/V 输入与投影 | 原始 64 维；投影 64→256 |
| Output Projection | 256→256 |
| Scale | `1/sqrt(256)=0.0625` |
| Softmax | 最后一个 Key 维 |
| Dropout | 配置 0.1，推理实际为 0 |
| FFN | 2048，ReLU |
| 输入位置 | `curr + 0.1*curr_pos` |
| Self 位置 | `pos_enc_at_attn=false`，但 RoPEAttention 内部仍旋转 Q/K |
| Cross 位置 | Query 不额外加位置；Key=`memory+memory_pos`；Value=原始 `memory` |
| RoPE | `theta=10000`，64×64，Cross `rope_k_repeat=True` |
| 对象指针 | Key 末尾 suffix；不参与 RoPE |
| 层内顺序 | Norm→Attention→Residual；随后 Norm→FFN→Residual |
| 最终归一化 | 四层后最终 LayerNorm |

**64 维与 256 维不能混淆：** 动态 WB 的选择发生在 K/V 投影前，此时 Memory K/V 是 64 维；送入 SDPA 的 Q/K/V 则是投影后的 256 维。E0-Replay 的输入已经是后者。

### 2.2 Self、Cross 与动态 WB

原始 Full `RoPEAttention` 在投影和 RoPE 后调用 `F.scaled_dot_product_attention`。动态 WB 的 Cross 路径显式计算：

```text
QK^T × 0.0625 → softmax(dim=-1) → PV
```

因此二者是**数学等价但实现不同**，不是“原模型本来必须调用某个名为 FlashAttention 的函数”。浮点累加顺序可以不同，最终仍需以数值对拍验收。

动态 WB 在选择后按原顺序拼接首帧前缀、选中的历史 Token、最近帧和对象指针后缀。Bool Mask 是 Memory Token 选择机制，不是 SDPA 内部的 Padding/Additive Mask。当前 Replay 已在图外消费选择结果，图内 `attn_mask=0`。

### 2.3 完整语义表

逐项 PyTorch／ONNX／ncnn／Flash 对照见 `model_semantics.csv`。其中明确区分：

- 数值语义一致。
- 数学等价但实现不同。
- 数学等价但存在浮点舍入差异。
- 无法确认的证据边界。
- Flash 尚未实现的项目。

本轮未发现为适配 ncnn 而暗中修改 Scale、Head、RoPE、Mask 或权重的证据。

---

## 3. G0／E0／Replay／P3 版本关系

| 版本 | 实际计算范围 | Reference／导出方式 | 能与谁直接比较 |
|---|---|---|---|
| G0 Full | 固定 Shape 的完整 4 层 Memory Attention；8 个 SDPA | 原始 Full MemoryAttention 导出 ONNX，再做适配与 PNNX/ncnn 转换 | 同一 G0 图内替换 SDPA 后才构成严格 Kernel A/B |
| E0 原始动态 SMR | PC 原始 WB 完整视频循环；Top-K/MTP 动态选择 | 原始 Checkpoint 与视频 Trace | 不是当前设备端完整动态图 |
| E0-Replay | 单层 Cross SDPA + Output Projection + 必要 Permute/Reshape | P1 保存的原始 WB Q/K/V 与最终输出 | 同一 Replay 输入、同一投影和同一计区间内的 Baseline vs Flash |
| P3-Baseline | 当前 ncnn FP32 非融合 QK→Softmax→PV | 上述 G0 或 Replay 的 ncnn 模型 | 只能与同输入、同范围、同精度的 Flash 比 |
| P3-Flash | **未实现** | 拟只替换 SDPA | 尚无正确性或性能结果 |

G0 的 K01/K07/steady 的 Nk 分别为 4100/28700/28736。`curr/curr_pos` 来自 `memattn_004`，但 `memory/memory_pos` 是固定 Shape 的全零输入。因此 G0 是固定形状整图基线，不代表所有真实视频 Memory 内容。

动态 Replay 的 Reference 是 P1 NPZ 中原始 WB 最终输出；通用日志里的 `ONNX_REFERENCE` 字样不能按字面误读。Replay 不包含 Selection、QKV Projection、RoPE 或 FFN，更不能称为完整动态 Memory Attention。

**G0、E0、E0-Replay 的耗时不能互相当作严格 Kernel A/B。**

---

## 4. 导出与转换等价性

### 4.1 已有证据

**G0：**

- 实数 RoPE 重写是复数旋转的数学展开，属于实现形式变化，但可能有浮点舍入差异。
- ScatterND 固定前缀、Mask/Where 等适配后，原始 ONNX 与适配 `source.onnx` 的 ORT 对拍有记录。
- K01 `source_rewrite_checks`：MaxAbs=0，violations=0。
- K01 PC ncnn CPU vs ONNX：MaxAbs=`2.9325485229492188e-05`，violations=0。
- K01 Maleoon ncnn Vulkan vs ONNX Reference：MaxAbs=`3.7670135498e-05`，violations=0。
- G0 ncnn 图包含 8 个 SDPA、40 个 Gemm、13 个 LayerNorm，输入布局未改变。

**动态 Replay：**

- 每个 Case 都以原始 WB Trace 为来源，PC 重建与原始 WB 最终输出 MaxAbs=0。
- 24 个 Case 的设备最终输出均与对应原始 WB Reference 对拍通过。
- 因而“原始 WB 输出→Replay Reference→设备最终输出”这一代表路径有直接数值证据。

### 4.2 尚缺证据与结论边界

现有材料没有给出 **G0 原始 PyTorch 整图输出 vs 原始导出 `basic.onnx` 整图输出**的直接数值对拍记录。数学审查和后续转换对拍不能自动替代这一环。

因此：

- 可以认定已审计路径未显示有意的数学参数改变。
- 可以对 K01 和 24 个 Replay 的设备数值基线作有限范围结论。
- **不能宣称 G0 从 PyTorch 到 ONNX 的完整数值等价链已经闭合。**
- 若后续要以 G0 作为 Flash 正式整图 A/B 的唯一语义权威，应先补齐这一环；本轮未获授权重新导出或运行该实验。

---

## 5. Phase 1：可靠 SDPA 数值基线复核

### 5.1 统一判据与复算方法

固定严格容差：

```text
abs(gpu-ref) <= 1e-4 + 1e-4 * abs(ref)
```

每例**历史设备执行**均为 1 次 cold、3 次 warmup、10 次 measured。27 例合计 270 条 measured 设备记录；逐例历史 CSV 记录 MaxAbs、MaxRel、Relative L2、RMS、Nonfinite、Violations 和 Violation Ratio。本轮只是读取并引用这些历史记录，**没有重新执行这 270 次 measured 设备推理**。

本轮的独立工作是对每例历史运行最后一次迭代（iteration 13）保存的 `gpu_out0.bin` 与本地 `ref_0.bin` 做一次离线复算：重算 MaxAbs、Relative L2、RMS、Nonfinite、Violations，并补算第一个超差元素。共复算 **27 份保存输出**，不是 27×14 次设备重跑。27 例的 violations 全部与原 CSV 一致，MaxAbs 复算与 CSV 的最大绝对差仅 `4.843673205578991e-16`（浮点汇总误差量级）。

完整 27 行及输入 Shape、Layout、RoPE、Mask、Scale、Reference 哈希见 `baseline_correctness.csv`。表中 `historical_*`、`saved_outputs_independently_recomputed` 和 `new_device_inferences_this_audit` 字段明确区分历史设备执行、本轮保存输出复算和本轮新设备执行次数。

### 5.2 总体结果

| 范围 | Case 数 | 严格 PASS | 严格 FAIL | 最大 MaxAbs | 最大 Relative L2 |
|---|---:|---:|---:|---:|---:|
| G0 K01 | 1 | 1 | 0 | `3.7670135498e-05` | `1.58126081212e-06` |
| G0 K07 + steady | 2 | 0 | 2 | `4.09603118896e-04` | `4.53316871918e-05` |
| Top-K Replay，F7/F12/F17 × L0–L3 | 12 | 12 | 0 | `3.57627868652e-05` | `9.97439739268e-06` |
| MTP Replay，F7/F12/F17 × L0–L3 | 12 | 12 | 0 | `4.44054603577e-05` | `1.23834337367e-05` |
| **合计** | **27** | **25** | **2** | — | — |

所有 25 个 PASS Case 都是 Nonfinite=0、Violations=0。动态 24 例在每例 10 次 measured 中均通过，`validation_errors=[]`。

### 5.3 代表样本

| Case | Nq | 原始 Nk | 执行 Nk | MaxAbs | Relative L2 | RMS | Violations | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| G0 K01 | 4096 | 4100 | 4100 | `3.7670135498e-05` | `1.58126081212e-06` | `1.21643350366e-06` | 0 | PASS |
| Top-K F7 L0 | 4096 | 28700 | 9240 | `2.77161598206e-05` | `9.91326558342e-06` | `1.61809926703e-06` | 0 | PASS |
| MTP F7 L1 | 4096 | 28700 | 14767 | `4.41670417786e-05` | `1.23834337367e-05` | `2.42682963015e-06` | 0 | PASS |
| G0 K07 | 4096 | 28700 | 28700 | `4.09603118896e-04` | `4.05093758287e-05` | `3.06779814021e-05` | 2543 / 1048576 | **FAIL／诊断** |
| G0 steady | 4096 | 28736 | 28736 | `4.07099723816e-04` | `4.53316871918e-05` | `3.40348772408e-05` | 5221 / 1048576 | **FAIL／诊断** |

MaxRel 在 Reference 接近零时可能很大，例如 K01 为 21.57；它不是本任务的独立验收判据，不能以该值否定已满足逐元素混合容差的结果。

### 5.4 K07／steady 首个超差位置

输出按 `[N,C,H,W]=[1,256,64,64]` 解释：

| Case | Flat Index | 坐标 `(N,C,H,W)` | Reference | GPU | Abs Error | 该点容差 |
|---|---:|---|---:|---:|---:|---:|
| K07 | 5397 | `(0,1,20,21)` | `-0.019720718264579773` | `-0.019618548452854156` | `0.00010216981172561646` | `0.00010197207182645798` |
| steady | 6685 | `(0,1,40,29)` | `-0.33227318525314331` | `-0.33213365077972412` | `0.00013953447341918945` | `0.00013322731852531434` |

这两个 Case 执行成功且没有 NaN/Inf，但未达到原严格标准。**它们不能进入正式正确性通过集合，也不能以“诊断性能”名义变成正式 PASS 性能结果。** 后续更换或优化 Kernel 不会自动改变其 FAIL／诊断状态；只有同一权威 Reference 下重新执行并重新满足固定严格判据，才可另行更新对应新结果，历史 FAIL 记录仍须保留。

### 5.5 基线可靠性结论

- **可靠：** G0 K01 的固定形状整图基线；24 个真实动态 Trace 的有限 Cross Replay 基线。
- **尚不可靠：** G0 K07、steady 的严格整图数值验收。
- **尚未覆盖：** 完整四层动态 SMR 在设备端的端到端重放，以及更多视频、Prompt、对象和 Nk 分布。

---

## 6. Phase 2：FlashAttention 实现与 Maleoon 920 可行性

### 6.1 修正：ncnn 不是没有 FlashAttention

本地源码：

- `ncnn_source_20261020/src/src/layer/vulkan/shader/sdpa_fa.comp`
- `ncnn_source_20261020/src/src/layer/vulkan/shader/sdpa_fa_cm.comp`
- `ncnn_source_20261020/src/src/layer/vulkan/sdpa_vulkan.cpp`

两个 FA Shader 均逐 KV Tile 更新 row max、row sum、correction 和输出累积，最后除以 row sum，不完整物化整个 Score 矩阵。这是实际 Online Softmax／FlashAttention 类实现。

因此应把旧表述“ncnn 没有 FlashAttention”修正为：

> **ncnn 有 FP16/BF16 FlashAttention 路径；当前实验的 FP32 配置未启用该路径。**

### 6.2 为什么当前 FP32 没走 FA

`sdpa_vulkan.cpp:143` 的选择条件为：

```cpp
use_flash_attention =
    opt.use_fp16_storage || opt.use_fp16_packed ||
    opt.use_bf16_storage || opt.use_bf16_packed;
```

历史 `repro_manifest.json` 明确 FP16 packed/storage/arithmetic/uniform 全关，也没有启用 BF16。因此当前路径为：

```text
FP32_NONFUSED_QK_SOFTMAX_QKV
```

历史 Profiling 对应每个 SDPA 6 dispatch、16 GPU barrier。该数字属于当前非融合基线，不是 Flash 结果。

现成非 Cooperative FA Shader 的 Q/K/V 和输出通过 `unpackHalf2x16`／`unpackBFloat2x16` 读取，并最终 pack 回 FP16/BF16；Cooperative Matrix 版本也不是当前 FP32 存储路径。**直接打开这些选项会同时改变精度和融合方式，违反首轮单变量要求。**

### 6.3 接口与 Shape 可行性

| 项目 | 源码判断 | 证据边界 |
|---|---|---|
| Head Dimension=256 | 非 Coop 路径 `N=32`，`out_embed_dim<=N*8`，256 恰好达到上限 | 静态条件满足；未在 Maleoon 编译验证 |
| 动态 Nk | `dst_seqlen` 为 push constant，按 Tile 循环并有边界保护 | 源码设计支持；未做设备 FA Case |
| RoPE 后 Q/K | SDPA 接口可直接接收 | 不应在 FA 内重复 RoPE |
| 当前 Mask | 当前 Replay 无 Mask，接入较直接 | Shader 的浮点 Additive Mask 不等于 Bool SMR 选择 |
| Cooperative Matrix | 需要扩展、FP16/BF16 条件及 subgroup 能力 | 不适合作为当前 FP32 首轮方案 |
| 自定义 FP32 Online Softmax | 可保持相同 QK×Scale→Softmax(Key)→PV 数学定义 | 条件可行，不是已验证可行 |

完整表见 `flash_feasibility.csv`。

### 6.4 Maleoon 920 已确认与未确认能力

已确认（`pc/device_results/p2a_report.txt`）：

- Maleoon 920，vendor=`0x19e5`。
- Vulkan API 1.3.309，driver=`3104880233`。
- `minStorageBufferOffsetAlignment=256`。
- `maxStorageBufferRange=1073741824`。
- maxComputeWorkGroupSize=`512/512/512`，maxComputeWorkGroupInvocations=512。
- maxPushConstantsSize=256。
- `timestampValidBits=64`，`timestampPeriod=156.25 ns`。
- Timestamp 稳定性测试 200/200。

未确认：

- 完整 subgroup size／operations。
- Shared Memory 上限及目标 Kernel 实际占用。
- FP16/BF16 与 Cooperative Matrix 支持。
- 自定义 FP32 FA 的编译、寄存器压力、占用率、数值和性能。

因此 Q3 的答案只能是**条件可行、尚未设备验证**，不能写成“Maleoon 920 已可运行语义等价的 FP32 FlashAttention”。

---

## 7. 后续严格 A/B 的变量控制预检

完整预检表见 `controlled_comparison_precheck.csv`。若以后获批进入 Phase 3/4，至少必须满足：

1. 相同 Checkpoint、Q/K/V 二进制输入、Nk、Token 顺序和 Reference。
2. 相同计算范围：Replay 对 Replay，或完整 G0 对完整 G0；只替换 SDPA。
3. 相同 1 Head、256 维、Scale=0.0625、RoPE 后输入和无 Mask 状态。
4. 相同 Output Projection；不得把 Replay 的 Gemm 在一条路径计入、另一条剔除。
5. 首轮均为 FP32 存储和输出，不得同时切换 FP16/BF16。
6. 相同命令编码、提交策略、GPU Timestamp 起止点和 Warm Run 规则。
7. 固定严格容差；K07/steady 继续只作诊断，除非以后独立解决其整图误差。
8. CPU Submit/Wait、GPU Queue 和 GPU Kernel 分开报告，不相加冒充单一耗时。

当前这些项目是**设计门槛已明确**，不是 Flash 已满足；Flash 一侧仍无实现和验证结果。

---

## 8. 未执行项目：不得形成性能结论

以下任务属于 Phase 3–5，本轮未执行：

- FlashAttention Shader 编写、编译与设备运行。
- Baseline vs Flash GPU Timestamp、P50/P90、Speedup 和重复性。
- 中间 Buffer、Dispatch、Barrier、总 GPU 时间的 A/B。
- Host Encode、Submit/Wait 与 GPU Kernel 的 Flash 对照。
- 性能收益归因与消融。
- 优化后 Memory Attention 占比重估。
- Query 保留比例的新实测收益上限。

所以没有生成空性能图表，也没有把理论 Score Buffer 减少换算成实测内存或速度收益。

---

## 9. 最终验收问题 Q1–Q9

| 问题 | 本轮明确回答 |
|---|---|
| **Q1：原始 Attention 数学语义是否保持？** | 已审计代表路径未发现有意的 Scale、Head、维度、RoPE、Mask、权重或 Token 顺序改变；G0 的 ONNX→适配 ONNX→ncnn 以及动态 WB→Replay→设备有数值证据。差异主要是实现与浮点累加顺序。**G0 原始 PyTorch→原始 ONNX 的直接整图数值对拍缺失，不能宣称全链完全闭合。** |
| **Q2：非融合 SDPA 是否有可靠数值基线？** | 有，但限范围：G0 K01 和 24 个动态 Replay 共 25 例严格通过。K07、steady 分别 2543、5221 个超差元素，仍严格 FAIL，仅作诊断。 |
| **Q3：Maleoon 920 能否运行等价 Flash？实际配置？** | 自定义 FP32 Online Softmax 在数学、Shape 和接口上条件可行，尚未设备验证。当前 Baseline 是 FP32 非融合，6 dispatch/SDPA、16 GPU barrier/SDPA；现成 ncnn FA 是 FP16/BF16，不能作为当前正式配置。 |
| **Q4：Flash 快多少、是否可重复？** | **未执行，无法回答。** 没有 Flash 设备结果，不能提供 Speedup 或重复性数字。 |
| **Q5：性能变化来自哪些机制？** | **未执行 Flash 归因。** 当前只有 Baseline 的非融合结构、Score 物化和调度证据；Flash 的访存、调度或占用率影响均无实测。 |
| **Q6：对 Memory、Dispatch、总 GPU 时间影响？** | **未执行。** 理论上融合可避免完整 Score 物化，但不能把理论量写成实测节省。 |
| **Q7：优化后 Memory Attention 主要开销是否仍显著？** | **未执行优化，无法更新判断。** 旧 SDPA 占比只描述当前 Baseline，不能外推到优化后的系统。 |
| **Q8：是否仍有依据研究 Query 侧稀疏化？** | 本轮没有新增实测依据支持或否定。P0/P1 的质量与 Trace 资产可复用，但应先有可信的同精度 Kernel A/B，再评估 Query Selector/Gather/Scatter 可容忍开销；也不能把 Query Pruning 本身当作未经提出的新创新。 |
| **Q9：旧结论是否需修正？** | 是。应修正“ncnn 没有 FA”为“ncnn 有 FP16/BF16 FA，但当前 FP32 未使用”；补充 G0 PyTorch→ONNX 证据缺口；继续限制 K07/steady 的正式结论；不得把 Replay 当完整动态模型。 |

---

## 10. 建议与暂停点

1. **不建议**直接启用现成 FP16/BF16 FA，并把相对 FP32 非融合的变化归因于 FlashAttention。
2. **条件建议**在审核批准后，仅进入最小自定义 FP32 Cross Attention 原型：先补设备能力查询，再验证编译、动态 Nk、RoPE 后输入、严格数值与相同计时区间；通过后才讨论性能 A/B。
3. 若设备资源或精度无法支持有意义的 FP32 对照，应停止该路线，或另行申请 FP32/FP16 分离实验，不能混合变量。
4. G0 若承担后续整图正式对照，应另行补齐原始 PyTorch→原始 ONNX 的直接数值对拍；本轮未擅自执行。
5. **当前在 Phase 0–2 结束处暂停，等待审核。**

---

## 11. 交付物与复现

目录：`pc/structured_memory/flash_attention/`

- `FLASH_ATTENTION_PHASE0_2_AUDIT.md`：本报告。
- `model_semantics.csv`：完整模型语义及参数等价表。
- `baseline_correctness.csv`：27 例基线、Reference/输出哈希和复算结果。
- `evidence_hashes.csv`：447 项本轮计算哈希；其中 148 项完成历史哈希匹配，299 项仅为本轮指纹。
- `flash_feasibility.csv`：ncnn FA 与 Maleoon 920 可行性表。
- `controlled_comparison_precheck.csv`：后续严格 A/B 变量控制门槛。
- `audit_summary.json`：机器可读汇总与失败样本首个超差位置。
- `audit_phase0_2.py`：只读哈希和保存输出数值复核脚本。
- `repair_csv_quoting.py`：用标准 `csv.writer` 修复两个历史手工表的字段引号。
- `validate_audit_delivery.py`：使用标准 `csv.reader`／`DictReader` 自动校验全部审计 CSV 和结论边界。
- `csv_validation.json`：自动校验结果。
- `audit_run.log`：复核脚本运行输出。

复现命令（项目根目录）：

```bash
"pc/.venv/Scripts/python.exe" "pc/structured_memory/flash_attention/audit_phase0_2.py"
"pc/.venv/Scripts/python.exe" "pc/structured_memory/flash_attention/validate_audit_delivery.py"
```

`repair_csv_quoting.py` 仅用于迁移旧的手工 CSV；当前表已修复，重复执行为幂等操作。审计与校验脚本不导出模型、不运行推理、不访问设备。
