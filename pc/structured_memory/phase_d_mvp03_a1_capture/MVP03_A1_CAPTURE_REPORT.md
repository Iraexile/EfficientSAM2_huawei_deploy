# Phase D MVP-03-A.1：完整同源因果验证资产采集报告

## 1. 结论

本轮在冻结科研基线 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59` 上，仅增加诊断输出，使用 Mate 80 CPU、MindSpore Lite FP32、4 线程和冻结 U50-S64-P1 完成了 **一次新的 dog-agility F0–F7 原生因果运行**。

- 新 Run ID：`MVP03A1_20261207T0900Z`。
- 原生结构契约、资产完整性和本地严格验收 PASS；`reference_injection=0`、`capture_a1=1`、`b2_enabled=0`、native exit 0。
- 采集 **122 份原始文件，合计 205,870,368 字节**。逐项来源、shape、dtype、字节数和 SHA-256 见 `results/asset_manifest.json`。
- F07 帧开始 `bank=7`、`fifo=5`；F1–F5 历史分别消费 F2–F6 的 SMR，20 组关系及 ID 契约全部通过。
- F00–F07 实际有效 Pointer 均与冻结选择逻辑逐位一致。所有 Object Score 为正，因此本运行 8 帧均使用原始 `obj_ptr`；`no_obj_ptr` 回退未被真实触发。
- 与旧 M2 的 44 项诊断复现性比较全部逐字节一致：8 份 Bank、8 份 Object Score、24 份 SMR IDs 和 4 份 F07 Block IDs。旧数据只用于比较，未作为本轮新资产。
- **保留 58 项诊断失败：49 项浮点、8 项 Bank 位比较、1 项 SMR ID 参考比较。结构 PASS 不是全数值 PASS，也不是跨后端逐位一致。**

本轮没有 ABBA、性能结论、B2、参考状态注入、MVP-03-B、正式 GACP Result／Approval／Claim 或任务状态推进。

## 2. 同源资产范围

| 资产 | 帧／层 | 数量 | 说明 |
|---|---|---:|---|
| 实际 Memory Bank | F00–F07 | 8 | 每份 `[1,64,64,64]` FP32，1,048,576 字节；Memory Encoder 后经冻结 BF16Round |
| 原始 `obj_ptr` | F00–F07 | 8 | 每份 `[1,256]` FP32；F00 来自 maskPrompt，后续来自 track |
| Object Score | F00–F07 | 8 | 每份 `[1]` FP32 |
| 实际 `BankEntry.ptr` | F00–F07 | 8 | 每份 `[1,256]` FP32；在 score 回退之后、Bank 写入之前保存 |
| SMR IDs | F02–F07，四层 | 24 | 每份 `[204]` int64，严格升序、唯一、范围 `[0,4095]` |
| 在线 Block IDs | F07，四层 | 4 | 每份 `[128]` int64，严格升序、唯一、范围 `[0,255]` |
| 完整 BuildVideoMemory | F01–F07，四层 | 28 | 实际 Feature 输出 |
| 完整 Memory Position | F01–F07，四层 | 28 | 实际 Position 输出 |
| 常量 | 同一运行加载 | 6 | 空间 Position 两种布局、时间 Position、Pointer 投影权重／偏置、no-object Pointer |

F00 是冻结首帧 Prompt 路径，**不调用 `BuildVideoMemory`**，所以四层拼接输出为 `NOT_APPLICABLE`，未伪造 F00 Tensor。F01–F07 的 56 份 Feature／Position 全部来自本轮真实调用，且在可能存在的参考注入检查之前写盘；本 bundle 实际没有注入文件。

完整拼接 Token 形状如下，每份 dtype 均为 FP32，字节数为 `tokens×1×64×4`：

| 帧 | shape | 每份字节数 |
|---|---|---:|
| F01 | `[4100,1,64]` | 1,049,600 |
| F02 | `[8200,1,64]` | 2,099,200 |
| F03 | `[12300,1,64]` | 3,148,800 |
| F04 | `[16400,1,64]` | 4,198,400 |
| F05 | `[20500,1,64]` | 5,248,000 |
| F06 | `[24600,1,64]` | 6,297,600 |
| F07 | `[9240,1,64]` | 2,365,440 |

原始 Pointer 与有效 Pointer 是不同资产：前者是模型原始输出，后者是冻结逻辑根据 Object Score 可能回退到 `no_obj_ptr` 后实际存入 Bank 的 Pointer。本轮逐帧直接进行位级检查，详细来源和 Object Score 值记录在 Manifest 的 `pointer_semantics_checks`。

## 3. 因果、FIFO 与 ID 验收

所有帧开始时的 Bank／FIFO 数量均符合冻结因果契约。F07 为 `bank=7`、`fifo=5`，消费关系为：

| 历史 Bank 帧 | SMR 生产帧 | 层数 | tpos | 每层 ID 数 |
|---:|---:|---:|---:|---:|
| F01 | F02 | 4 | 5 | 204 |
| F02 | F03 | 4 | 4 | 204 |
| F03 | F04 | 4 | 3 | 204 |
| F04 | F05 | 4 | 2 | 204 |
| F05 | F06 | 4 | 1 | 204 |

逐组 SHA-256 和契约结果见 `results/f7_producer_consumer.csv`。空间 Position 的 Token-major 副本也与原 NCHW 常量转置逐位一致。全部浮点资产通过有限性检查。

## 4. 数值诊断与历史复现

本轮没有删除不利诊断。`results/diagnostic_checks.txt` 保存脱敏后的原始 CHECK／DIFF 文本，`results/validation.json` 保存 Bank 每帧位差异和最大绝对误差。

- F01–F07 每层完整 Memory 相对旧 golden 的最大绝对误差均为 `0.015625`，既有严格检查均记为失败。
- 四层 Memory Position 的既有数值检查全部通过；F07 每层最大绝对误差为 `3.57627869e-07`。
- F07 Layer 1 的 SMR IDs 与参考存在 `78/204` 差异，原样保留；其语义仍属于历史 Phase C.1 已研究的 Top-K 敏感性，不在本轮修改。
- 8 帧 Bank 位比较均非零，最大绝对误差为 `0.0078125` 或 `0.015625`，逐帧数量见验证 JSON。
- F00 新原始 Pointer 与冻结诊断 golden 位差异为 0、最大绝对误差为 0。F01–F07 旧 M2 没有原始 Pointer，未用 R2 或其他运行补齐。
- 新旧 M2 可比的 44 份实际输出全部逐字节相同，详见 `results/historical_m2_comparison.json`。这不消除上述相对旧参考的数值失败。

这些结果支持后续 Codex 使用同一新运行资产开展完整 `BuildVideoMemory` 对拍，但不预先证明 B0／B2、完整模型质量、E2E 或性能结论。

## 5. 实现不变量与公开边界

冻结文件 `native/phase_c_video.cpp` 未修改，其 SHA-256 为 `71ba271a96f9697813cd06fbe3cca790f6d445cd2191dd41d57467e658b66ee7`。独立副本中的 `AppendFeature` 与 `BuildVideoMemory` 函数文本和基线完全相同；`results/diagnostic_source.diff` 仅显示采集契约、写盘和 Pointer 检查增量。模型计算、SMR、Block 选择、Bank 数值处理、BF16 RNE 和推理语义均未修改。

设备为 VYG-AL00、OpenHarmony 7.0.0.111、aarch64。签名 HAP 和 ARM64 采集库只在本地保存，脱敏身份见 `results/build_environment.json`。应用适配配置已恢复原字节并验证，采集应用和传输服务已停止。

远程只公开本报告、采集源码、Manifest、哈希及必要诊断文本。原始 Tensor、模型、数据集、凭证、完整设备日志、HAP、原生二进制和本机绝对路径均未上传。授权本地审核者可读取私有 `results/local/<suite>/`；公开 Manifest 仅用相对占位符描述该位置。

采集和传输耗时不属于正式性能结果。现停在普通成果审核点，不启动 MVP-03-B。
