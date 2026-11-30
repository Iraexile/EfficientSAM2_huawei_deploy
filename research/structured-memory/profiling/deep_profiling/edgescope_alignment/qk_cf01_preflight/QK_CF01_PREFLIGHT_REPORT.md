# QK-CF-01 Preflight & Hash Audit Report

## 1. Preflight 判定

**FAIL。不满足进入 Wave 1 的前置条件。**

Top-K F7 L0 与 MTP F7 L1 都在输入读回通过后返回 `unknown_exception`（退出码 21），未产生 QK 输出、正确性 CSV 或实际 Timestamp Query 结果。已强制停止应用和文件服务；没有重试，没有正式 Measured，没有启动 Wave 1／Wave 2。

本报告不将输入读回通过误写为 QK 正确性通过，也不将缺失输出的 violations／nonfinite 写成零。

## 2. QK_CURRENT 确切身份

- ncnn `LayerShaderType::sdpa_cross`，Shader Type Index 301，ncnn `1.0.20261127`。
- FP32，`transB=1`，`scale=0.0625`，local size 8×8×1。
- `use_shader_local_memory=false`、`use_packing_layout=false`，全部 FP16 选项关闭，`use_cooperative_matrix=false`。
- 计划 Dispatch 为 `((N+3)/4, (M+3)/4, 1)`，每个 Case 一个 QK Dispatch；本轮失败前未确认实际 QK Dispatch 完成。
- Original 与 SLM0 都指向同一条 `sdpa_cross + use_shader_local_memory=false` 路径，不是两个实现，已去重为 **QK_CURRENT**。证据固定在 `hash_precheck/input_reference_hashes.json` 与构建源码快照。

## 3. 设备与 GPU 能力

| 项目 | 本轮结果 |
|---|---|
| 设备 | HUAWEI Mate 80，VYG-AL00，序列号 6XE0225B05030865 |
| 系统 | OpenHarmony-7.0.0.111，HongMeng Kernel 1.13.0 |
| SoC | Kirin 9020 仅为历史交接信息，本轮接口未新鲜确认 |
| GPU | Maleoon 920 |
| Vulkan API | raw=4206901，解码为 1.3.309 |
| GPU Driver | raw=3104880233（0xb910b669）；厂商值未强行按标准版本解码 |
| Timestamp 属性 | validBits=64，period=156.25 ns |
| Timestamp 实际查询 | **NOT_VERIFIED**：没有成功结果或 Tick Delta |
| 温控接口 | 普通 shell 不可读：Permission denied |
| GPU 频率接口 | 普通 shell 不可读：Permission denied；未假定频率固定 |

完整原始值和限制见 `QK_CF01_DEVICE_CAPABILITIES.json`、`device_probe/device_probe_raw.json`。

## 4. 哈希冻结

### QK_CURRENT

| 类型 | SHA-256 | 对应文件／口径 |
|---|---|---|
| shader_sha256 | `2d1aefcded67274d7b7f1668c383b78ed48b882ab260d8f0f8371387f86b52f3` | 两 Case 相同的 `qk_current_loaded.spv` |
| shader_source_sha256 | `0964955d0c6324775ff7e47695f3d8430ddecfc21786a1219908b9a5a9336bda` | 设备回传的实际内嵌 `qk_current_shader_source.comp` |
| build_sha256 | `7d17f175d97672a93262d66e6e0249dc8807b9a58a81f8a46ef84d49bdd853e6` | 实际安装的签名 HAP |
| build composite | `8f856519412e9160ae3f9fa4676ff2100127bbec446cf870ce005cae42224ae6` | 规范化构建组合清单 JSON |
| Runner | `1b4bd5526ec841f0cf32a1ed0f8f1bb9ebcd38e7d54c109f8d5d92c8b2343303` | 从签名 HAP 提取的 `.so`，与 stripped 输出一致 |

Shader 字节由设备端 ncnn `compile_spirv_module` 生成，再采用与 Pipeline 创建相同的固定 local-size 注入逻辑保存。`shader_sha256` 对应该设备回传的 post-injection SPIR-V；这不是直接读取 Vulkan 私有 ShaderModule 内部字节，也不是源码哈希或 ncnn FNV 哈希。

### 输入与 Reference

| Case | input_sha256 | reference_sha256 |
|---|---|---|
| Top-K F7 L0 | `a112acf0b5808e6a4c08772d3f0cf8643f1744fed7382d3082cc605caa7acf05` | `c3eb4a57a15d6d91adcb0cfd519c57d3c22fc899132f3bd20ed78a8f6221ec38` |
| MTP F7 L1 | `3be8eecb7809a0711d0a32eb9b92fef82a22da2a76c18a7d1b97e769dbb87934` | `29116a08a764b51e89e28268617956206ecdf0da493b061e98e16faabab7be6b` |

Input／Reference 哈希是规范化 UTF-8 JSON 的 SHA-256，内容包括 kind、case，以及按顺序排列的成员 name、bytes、sha256；不是直接把多个二进制文件拼接后求哈希。两类的规范化复合哈希已独立复核匹配。逐文件成员、构建库和 Shader 哈希见 `QK_CF01_HASH_AUDIT.csv`。

## 5. 两个 Case 的正确性结果

两 Case 的输入 A/B 读回均为 `maxabs=0`、`maxrel=0`、`violations=0`、`nonfinite=0`。但是：

- 均返回 `unknown_exception`，退出码 21。
- 均无 `gpu_output_*.bin`、`qk_correctness.csv`、`qk_smoke_status.txt`。
- 输出 maxabs、maxrel、violations、nonfinite 均为 **N/A**，无法执行 PC 独立全元素复算。
- 输出 Shape、元素数量、顺序和 `m*N+n` 映射均 **未验证**。
- 结果均为 **FAIL**，详见 `QK_CF01_CORRECTNESS_SMOKE_REPORT.md`。

## 6. 尚未解决的问题

1. `unknown_exception` 的具体抛出位置与异常类型未知。只能界定在输入读回成功后、QK Timestamp／Output 标记前，不能擅自归因于 Shader、驱动或数值。
2. Timestamp 属性非零，但实际 Query 往返未验证。
3. 普通 shell 无温控和 GPU 频率读取权限，未来性能实验的温控与频率记录路径仍缺失。
4. SoC 名称沿用历史交接，不是本轮系统接口确认。

## 7. Wave 1 前置条件

| 前置项 | 状态 |
|---|---|
| QK_CURRENT 唯一身份 | PASS |
| 输入／Reference／Build／Shader Source／SPIR-V 哈希 | PASS |
| 设备与 Vulkan 属性记录 | PASS（含权限限制） |
| 实际 Timestamp Query 可用性 | FAIL／NOT_VERIFIED |
| Top-K F7 L0 独立正确性 Smoke | FAIL |
| MTP F7 L1 独立正确性 Smoke | FAIL |
| **全部前置条件** | **FAIL** |

正式样本数为 0；未引入 SLM1／GEMM，未开发或替换 Kernel，未修改模型、权重或历史基线，未推送远程。当前已暂停，必须重新审核失败处置后才能讨论 Wave 1。
