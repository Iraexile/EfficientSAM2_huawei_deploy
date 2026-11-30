# EfficientSAM2 Phase 3：FP32 FlashAttention 最小原型 Smoke 报告

日期：2026-11-27  
设备：华为 Mate 80（VYG-AL00），Maleoon 920  
实验目录：`pc/structured_memory/flash_attention/phase3/`

## 0. 范围与结论

本轮只执行任务书批准的两个真实动态 Cross Replay 正确性 Smoke：

- `dynamic_topk_f007_l0`：Top-K，Frame 7 Layer 0，`Nq=4096`，`Nk'=9240`。
- `dynamic_mtp_f007_l1`：MTP，Frame 7 Layer 1，`Nq=4096`，`Nk'=14767`，最后一个 KV Tile 含 15 个有效 Token。

共同条件为单 Head、`D=256`、FP32、Scale=`0.0625`、Q/K 已完成 RoPE、无额外 SDPA Mask，K/V 保持 Trace Token 顺序。实验范围仅为：

```text
已选择并完成 RoPE 的 Q/K/V → Cross SDPA → 原始 Output Projection
```

**结果：两个 Smoke 均严格 PASS。** C0 FP32 Online Softmax 在 Maleoon 920 上真实执行；Baseline 与 Flash 的 Output Projection 前 `[4096,256]` SDPA raw 输出、最终 Replay 输出均通过冻结 Reference 对拍。离线独立复算共 12 项比较，`Violations=0`、`Nonfinite=0`。

Flash 路径未观察到完整 `[Nq,Nk']` Score Buffer 分配；Baseline 则观察到了与理论大小完全一致的分配。本轮没有执行 24 Case 正式性能 A/B，没有 `measured` 样本，**不形成 Speedup 或稳定性能排序结论**。

统一验收公式：

```text
abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref)
```

---

## A. 设备能力与真实构建证据

### A.1 设备实测能力

以下数值来自本轮 Runner 在真机启动时打印的原始日志，不根据型号推断：

| 项目 | 实测值 |
|---|---|
| GPU | Maleoon 920 |
| Vulkan driver 原始值 | `3104880233` |
| Vulkan API 原始值 | `4206901` |
| Vendor / Device 原始值 | `6629` / `536875008` |
| `maxComputeSharedMemorySize` | 32768 bytes |
| `maxComputeWorkGroupInvocations` | 512 |
| `maxComputeWorkGroupSize` | `512,512,512` |
| `maxComputeWorkGroupCount` | `65535,65535,65535` |
| `maxComputeWorkGroupSubgroups` | 16 |
| Subgroup size | 64（支持范围 32–64） |
| `supportedSubgroupOperations` | `0x1ff`；basic/vote/arithmetic/ballot/shuffle 等可用 |
| `maxPushConstantsSize` | 256 bytes |
| `maxStorageBufferRange` | 1073741824 bytes |
| `minStorageBufferOffsetAlignment` | 256 bytes |
| `maxPerStageDescriptorStorageBuffers` | 500000 |
| `maxBoundDescriptorSets` | 8 |
| Timestamp | Compute Queue 支持，`timestampValidBits=64` |
| `timestampPeriod` | 156.25 ns |
| Compute Queue | family 0，count 2 |

FP32 配置实测为 `fp16_packed=0`、`fp16_storage=0`、`fp16_arithmetic=0`，输入、计算、输出均为 `float32`，C0 禁用 Cooperative Matrix。寄存器数量和 Spill 数量为 **N/A**：核心 Vulkan 没有通用的已编译 Kernel 寄存器/Spill 查询接口，本轮没有编造估计值。

原始查询与执行日志：

- `device_results/phase3_smoke_20261127/*/fa-probe.txt`
- `device_hilog_after_smoke.txt`

### A.2 源码、构建与二进制追溯

工作区 Git HEAD：

```text
1307c725674171579ef45dee0ff87b2fe2d2c18a
```

原始诊断资产保持未改：

| 资产 | SHA-256 |
|---|---|
| 原 `libncnn.a` | `8d21cce876babf92b27b21a485f27f8c2898e46fd290c41a32ee33ffae7fd14c` |
| 原 `sdpa_vulkan.cpp` | `4ccd1e935aa90717a80885497d6e4b57e7c2774f1f89400c5f65b705e5edfe88` |
| 原 `sdpa_fa.comp` | `89d31199eb9d35a28c86067105d7cace2a2fda6bb8d24702a48411c19fe22fa0` |

隔离 ncnn 副本：`phase3/ncnn_src/`。仅修改 `src/layer/sdpa.h`、`src/layer/sdpa.cpp`、`src/layer/vulkan/sdpa_vulkan.cpp`，新增 `src/layer/vulkan/shader/sdpa_fa_fp32.comp`。实验参数 `19=0` 选择 Baseline，`19=1` 选择 C0；两者使用相同输入、权重及外围图。

实际构建与安装资产：

| 资产 | SHA-256 |
|---|---|
| 隔离 `libncnn.a` | `84ca1b65e053bde33a1febbbe043f371ba76a56ed2315a51d157854236ea8d83` |
| 新 Shader `sdpa_fa_fp32.comp` | `96342ddd52919727633e138276f54286a6a41615693be0d3043a4d5a10b38bb5` |
| 内嵌 Shader 源 `sdpa_fa_fp32.comp.hex.h` | `98b3699935de6ebc5ae852b5523a9c6db8ea71702b98d18a78e4ae5f42990842` |
| 未 strip 的 `libgpu_fa_probe.so` | `93b8ba4fa4156d725ec4ed291dffe0a6949c133fe90e21f7507ac63ce328a322` |
| stripped `libgpu_fa_probe.so` | `d4797e700aa51c2310bfcf4d3667a9a089aca17bc556ca00a3386bc305a6f380` |
| 最终安装 HAP | `55ace60270075d004e48b000f4f2a0e8830525533c7593f41617887a2548107f` |

生成枚举包含 `sdpa_fa_fp32 = 305`，注册表包含 `sdpa_fa_fp32_comp_data`。当前构建产物将 GLSL 源以字节形式内嵌；`.hex.h` 解码后是 `#version 450` 源文本，**没有生成或保存独立 SPIR-V 文件，因此 SPIR-V SHA-256 为 N/A**。不能把 GLSL 源文件哈希称作 SPIR-V 哈希。

设备运行证据不是仅凭源码推断：`FINE_RUNTIME_SDPA` 明确打印实际路径和 `fa_local=256,1,1`，C0 Pipeline 创建检查通过，随后观察到 1 次 SDPA Dispatch 和严格正确的 raw 输出。不合格输入会在 `sdpa_vulkan.cpp` 返回错误，不会静默回退非融合路径。

### A.3 启动问题及最小修复

首次启动时，`pages/GpuFa` 未加入 `main_pages.json`，真机报 `SetUIContentInner ... errorCode: 13`，因此当时没有执行任何 Smoke。仅补充 `pages/GpuFa` 页面登记后重新构建、安装；未为修复该问题修改 Shader。失败日志保存在 `device_hilog_snapshot.txt`，最终日志保存在 `device_hilog_after_smoke.txt`。

---

## B. C0 Kernel 设计与实际资源

### B.1 固定配置

```text
Bq=4
Bkv=32
Bd=32
Head Dimension=256
FP32 input / compute / output
Cooperative Matrix=OFF
local_size=256（subgroup 64 × 4）
Query Workgroup 数=4096/4=1024
Push Constants=13×4=52 bytes
Storage Buffer Bindings=5（含接口保留的 Mask binding）
```

每个 Workgroup 拥有 4 个完整 Query 行。Q/K 使用 Tile Shared Memory；V 按原 Token 顺序直接读取；Score 只保存在 `4×32` Tile 的 Shared Memory 中。输出累积分摊到 256 个线程，8 个 32 维 Value Block 共享同一组概率和分母。

### B.2 Online Softmax 语义

对每个 Query 行、每个 KV Tile：

```text
m_new = max(m_old, max(S_tile))
c     = exp(m_old - m_new)       # 首 Tile 显式取 0，丢弃旧累积
l_new = c*l_old + sum(exp(S_tile-m_new))
O_new = c*O_old + exp(S_tile-m_new) @ V_tile
out   = O_last / l_last
```

首 Tile 的特殊处理避免无穷减无穷。Running max、running sum 和 correction 每个 KV Tile 只更新一次，不会因 8 个 Value Block 而重复更新。非整 KV Tile 不参与 max、sum 或 PV；输出按 Query 边界写入。Q/K/V/Output 使用接口传入的 `cstep`，保持原布局和 Token 顺序。

### B.3 Shared Memory 校正

源码声明的 Shared Memory 为：

```text
Q:       4×33 floats
K:       32×33 floats
Score:   4×33 floats
Scratch: 256 floats
Row m/l/correction: 3×4 floats
合计:    1588 floats = 6352 bytes = 6.203125 KiB
```

已执行 Runner 的 `c0_static_shared_bytes=6316` 是仪表公式错误：它把 3 组行状态写成 `+3`，正确应为 `+3*Bq`，少计 `(12-3)×4=36` 字节。本报告离线更正为 **6352 bytes**；未为了让旧日志“匹配”而改动已执行二进制或重跑实验。无论 6316 还是 6352 都低于设备 32768 bytes 上限，实际 Pipeline 创建和执行成功。

寄存器压力与 Spill 仍未知，不能仅凭 Shared Memory 富余判断 Kernel 高效。C0 数值与资源均可用，因此未启用 C1/C2，也未搜索其他 Tile 配置。

---

## C. 直接 SDPA 数值对拍

### C.1 两种冻结 PyTorch Reference

环境：PyTorch `2.11.0+cu128`，RTX 5070 Ti Laptop，FP32，TF32 关闭，`float32_matmul_precision=highest`。

- Reference A：严格按原始 WB 路径执行 `QKᵀ × 0.0625 → Softmax → PV`。
- Reference B：同一输入调用 `F.scaled_dot_product_attention`，Profiler 观察到 `aten::_scaled_dot_product_efficient_attention`。

| Case | A/B MaxAbs | Relative L2 | RMSE | Violations | Nonfinite |
|---|---:|---:|---:|---:|---:|
| Top-K F7 L0 | 2.2649765e-6 | 8.9472127e-7 | 1.2050826e-7 | 0 | 0 |
| MTP F7 L1 | 4.0531158e-6 | 1.1625280e-6 | 1.6819314e-7 | 0 | 0 |

两种 Reference 均保留，未只选择对 Flash 更有利者。

### C.2 真机 raw 与最终 Replay 结果

下表的 raw 输出均在 Output Projection **之前**读回，Shape 为 `[4096,256]`。每个单元格为 `MaxAbs / Relative L2`；所有项均为严格 PASS。

| Case / 路径 | raw vs Reference A | raw vs Reference B | 最终 Replay vs 冻结输出 |
|---|---|---|---|
| Top-K Baseline | 2.8252602e-5 / 1.1554146e-5 | 2.8461218e-5 / 1.1860503e-5 | 2.7716160e-5 / 9.9132656e-6 |
| Top-K Flash | 2.4318695e-5 / 7.2373932e-6 | 2.2947788e-5 / 7.1035269e-6 | 1.6689301e-5 / 5.7282550e-6 |
| MTP Baseline | 4.3570995e-5 / 1.4226603e-5 | 4.4822693e-5 / 1.4346179e-5 | 4.4167042e-5 / 1.2383434e-5 |
| MTP Flash | 3.3259392e-5 / 1.1708222e-5 | 3.4809113e-5 / 1.2308956e-5 | 3.0159950e-5 / 1.0438872e-5 |

12 项离线比较均为：

```text
elements=1048576
violations=0
nonfinite=0
first_violation=N/A
```

完整 MaxAbs、MaxRel、Relative L2、RMSE、MaxAbs 索引、首个超差位置字段、输入输出 SHA-256 见 `offline_correctness.csv`。由于没有超差点，首个超差位置字段为空，而不是伪造索引 0。

设备保存的原始 `gpu_3.bin`、`gpu_out0.bin` 均保留，并增加描述性别名：

- `baseline_sdpa_out.bin` / `baseline_replay_out.bin`
- `flash_sdpa_out.bin` / `flash_replay_out.bin`

`validate_smoke.py` 使用标准 CSV 解析器校验字段，独立复算全部误差与哈希，并验证同一 Case 的 Baseline/Flash 输入、权重、Reference 字节一致。

---

## D. 两个 Smoke 的执行路径、Score 存储与诊断记录

### D.1 实际路径与 Buffer 证据

| Case / 路径 | SDPA Dispatch | Barrier | 完整 Score 分配 | 迭代 Buffer Peak | Cold / Warmup SDPA GPU ms（仅诊断） |
|---|---:|---:|---:|---:|---:|
| Top-K Baseline | 6 | 16 | 151388160 B（144.375 MiB） | 192.46875 MiB | 1883.351296 / 1909.478016 |
| Top-K C0 Flash | 1 | 5 | 未观察到 | 48.09375 MiB | 2911.649280 / 2927.153152 |
| MTP Baseline | 6 | 16 | 241942528 B（230.734375 MiB） | 300.41796875 MiB | 3126.116352 / 3119.264256 |
| MTP C0 Flash | 1 | 5 | 未观察到 | 69.68359375 MiB | 4628.021760 / 4797.935104 |

Baseline 分配大小分别精确等于 `4096×9240×4` 和 `4096×14767×4`。Flash 日志没有对应大小的 `FA_ALLOC malloc`，且 Shader 只有 Q/K/V/Output/保留 Mask binding 和 Tile Shared Memory，没有 `[Nq,Nk']` Storage Score Buffer。两种路径的 Buffer Peak 差值也分别精确等于上述完整 Score 大小。

这证明的是**当前两条实现路径的完整 Score Buffer 分配差异**，不是整个应用 RSS 的同量减少。四个 Job 在同一应用进程中顺序运行，`VmHWM` 是累积高水位，不适合作为独立 A/B 内存结论。

### D.2 调度与计时边界

每次 SDPA 诊断均为 `command_buffer_count=1`、`queue_submit_count=1`、`fence_wait_count=1`。Baseline 的 6 次 Dispatch 与 Flash 的 1 次 Dispatch 都在一次提交内，不能把 Baseline 描述为 6 次 Queue Submit。

GPU Timestamp、Host Encode、Host Submit/Wait 分开保存，不能相加为“GPU Kernel 时间”。本轮固定 `cold=1`、`warmup=1`、`measured=0`，只用于正确性和路径诊断。当前 C0 的这些诊断 GPU 时间高于 Baseline，该负面观察完整保留；但样本数与实验授权均不足以形成 Speedup、 slowdown 统计值或稳定性能排序。后续若获批准，需冻结配置后开展独立正式 A/B。

### D.3 停止条件核查

- 两组 Baseline raw 均可靠对拍。
- 两组 Flash raw 与最终 Replay 均严格 PASS。
- 无 NaN/Inf，Cold/Warmup 的正确性指标一致。
- 未观察到回退非融合路径；Flash 路径为 `C0_FP32_ONLINE_SOFTMAX_Bq4_Bkv32_Bd32`。
- 未修改 Scale、Head、RoPE、FP32、Token 顺序或原始权重。
- 未出现资源越限或 Pipeline 创建失败。
- 独立 SPIR-V 未生成/保存，已明确记为 N/A，而非声称完成该证据项。

---

## E. 未来动态 SMR 接入兼容性

### E.1 当前 Replay 绕过了什么

当前 24 个 Cross Replay（本轮只取其中 2 个）从**已经完成 Token Selection 的 Q/K/V**开始，只覆盖 `SDPA + Output Projection`。它们绕过：

- 最近帧 pre-softmax Score 切片的提取。
- 最近帧 4096 维局部 Softmax。
- Query 维平均。
- Top-K/MTP Memory Mask 生成。
- 后续 Memory Token ID、FIFO 状态和视频闭环更新。

因此，本轮结果不能描述为完整动态 SMR、完整 Memory Attention 或视频端到端性能验证。

### E.2 原始 SMR 消费的 Score

原始 `WB_RoPEAttention_ca` 先计算：

```python
attn_weight = q @ k.transpose(-2, -1) * scale_factor
attn_weight_ = torch.softmax(attn_weight, dim=-1)
out = attn_weight_ @ v
```

但返回给后续 SMR 的不是全历史 Softmax 概率，而是：

```python
attn_weight[0, 0, :, num_k_rope-4096:num_k_rope]
```

即最近一帧 4096 个 Key 的 **pre-softmax Score 切片**。消费端再执行：

```python
ATM_norm = torch.softmax(ATM, dim=-1)
score = ATM_norm.mean(0)
```

Top-K 与 MTP 分别基于该平均值生成 Mask，并保存到带 FIFO 行为的每对象、每层状态。

最近帧局部 Softmax 的分母只含最近帧 4096 个 Score；Attention Output 的全历史 Softmax 分母含本轮 `Nk'` 个 Key。二者分母和语义均不同，**不能直接用全历史归一化概率替代 ATM_norm**。

### E.3 不物化完整 Score 的可行集成方式

可以在 KV 分块遍历中维护最近帧独立的 `recent_m[q]`、`recent_l[q]`，避免保存完整 `[Nq,Nk]` Score；但要得到 `mean_q(softmax_recent(S_qk))`，仅保存每行 max/sum 还不够，必须将每个 Query 的归一化贡献归约到 4096 个 Key。

可选实现：

1. 主融合 Kernel 计算 Attention Output，并保存最近帧每 Query 的局部 max/sum。
2. 第二个统计 Kernel 重算最近帧 QK Tile，按局部 max/sum 得到概率，再跨 Query/Workgroup 归约到 `[4096]` 统计 Buffer。
3. 或使用分 Query Block 的 partial reduction buffer，再由小型归约 Kernel 求平均，避免直接全局原子加的竞争与顺序不确定性。

该方案无需完整 `[Nq,Nk]` Score，但会增加最近帧 QK 重算或其他中间保存、指数运算、跨 Workgroup 同步、额外 Dispatch 和 Buffer 读写。若采用 FP32 原子归约，还需专门验证顺序误差和可重放性。上述成本可能抵消消除完整 Score 物化的部分收益，当前没有实测依据判断净效果。

### E.4 连续视频等价性验收

未来接入后应逐帧、逐对象、逐层比较：

- 最近帧局部 max/sum、`ATM_norm` 和 Query 平均统计。
- Top-K/MTP Mask 与选中 Token ID，包含并列分值处理。
- Token 顺序、对象指针、强制帧/最近帧及 RoPE 映射。
- FIFO 长度、弹出顺序与历史帧对应。
- Attention raw 输出、最终分割输出及跨帧误差累积。

只有这些状态和最终输出均通过，才能声称完整动态 SMR 接口保持等价。

---

## 交付文件与暂停点

- 本报告：`PHASE3_SMOKE_REPORT.md`
- 离线误差：`offline_correctness.csv`
- 结构化汇总：`smoke_summary.json`
- 自动校验：`validate_smoke.py`
- 本轮证据哈希：`evidence_hashes.csv`（均为本轮计算；不暗示存在历史哈希可比）
- Reference：`references/`
- 设备模型与冻结输入：`device_models/`
- 原始设备输出、CSV、日志：`device_results/phase3_smoke_20261127/`
- 真机日志：`device_hilog_snapshot.txt`、`device_hilog_after_smoke.txt`

**两个批准的 Smoke 已完成，本轮到此暂停。** 未执行 24 Case 正式 A/B，未实现 Query 稀疏化，未修改原始模型、权重、历史 ONNX/PNNX 或历史 GPU 结果，未推送远程仓库。后续是否冻结 C0、优化实现或进入完整动态 SMR 接口实验，等待下一次审核。
