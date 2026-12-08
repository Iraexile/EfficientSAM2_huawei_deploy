# KVR-00 复现说明

## 1. 范围

本目录只包含源码／导出图审计脚本、离线检查脚本、机器可读结果、理论表和报告。原始模型、权重数值、数据集、私有 Tensor、真机资产、凭证和本机绝对路径未归档。

运行脚本需要 Python 3 与 NumPy；`onnx_lite.py` 是只读的最小 ONNX protobuf 解析器，不依赖 torch、onnx 或 onnxruntime，也不会修改模型。

## 2. 私有输入定位

在本地准备三项既有输入，并用环境变量或命令行参数指向它们：

- `ONNX_MODEL`：`development_dogagility_f07_o0/A3/model.onnx`。
- `PC_TRACE_DIR`：`development_dogagility_f07_o0` 真实 Trace 目录。
- `NATIVE_A1_DIR`：Run `MVP03A1_20261207T0900Z` 的本地原始诊断资产目录。

预期模型 SHA-256：

```text
81254a1d4d752b830c150030af8230a7d2fa59ba87c3c9ab7a0c099aab60015b
```

输入必须来自上述同源资产。不要混用其他 Run、R2/M2 或不同视频的 Tensor。

## 3. 导出图审计

从本目录执行：

```bash
python src/inspect_graph.py --onnx "$ONNX_MODEL"
```

输出：

- `results/graph_projection_initializers.csv`
- `results/graph_projection_summary.json`

脚本验证四层 Q/K/V weight/bias 共 24 项完整覆盖，并记录 shape、consumer 和原始字节 SHA-256，不导出数值权重。

## 4. 真实资产离线检查

```bash
python src/check_real_assets.py \
  --native-dir "$NATIVE_A1_DIR" \
  --trace-dir "$PC_TRACE_DIR" \
  --onnx "$ONNX_MODEL"
```

输出：

- `results/native_condition_invariance.csv`
- `results/pc_projection_reuse_checks.csv`
- `results/offline_check_summary.json`

预期：

- `native_checks = 58`，`native_all_byte_equal = true`。
- `pc_checks = 16`，`pc_all_within_existing_tolerance = true`。
- `pc_all_byte_equal = false`：8 项真实 Gather 逐字节一致，8 项 NumPy 重算存在 FP32 舍入差。
- `status = PASS`，`new_video_or_device_execution = false`。

容差固定为 `atol=rtol=1e-4`。失败时不得放宽；应检查输入 Run、shape、dtype、原始 ID 和脚本契约。

## 5. 交付校验与证据清单

不需要私有输入即可复核已归档结果、CSV 结构、理论数值和公开边界：

```bash
python src/validate_results.py
python src/build_manifest.py
```

预期 `results/deliverable_validation.json` 为 `status = PASS`，58 项原生检查、16 项 PC 检查与 8 项逐字节 Gather 计数保持一致。`EVIDENCE_MANIFEST.json` 记录所有公开交付文件的相对路径、字节数和 SHA-256；清单不包含自身。

## 6. 理论成本复核

参数固定为：

```text
layers = 4
condition_tokens = 4096
selected_condition_tokens_per_layer = 2048
input_channels = 64
projected_channels = 256
bytes_per_fp32 = 4
projection_FLOPs_per_token = 2 * 64 * 256 = 32768
N = online frame count
```

`THEORETICAL_COSTS.csv` 中 K-only、V-only eager 和 K+V eager 的 N=11 示例分别对应 F7–F17。公式只覆盖 dense projection FLOPs，不包含 bias、RoPE、Gather、Softmax、复制、分配、调度或任何实测延迟。

## 7. 结果解释限制

- 原生 58 项 PASS 是投影前条件输入的同源逐字节结构检查。
- PC 16 项 PASS 是既有容差下的离线投影／Gather 检查，不全是逐位一致。
- 本轮没有生成跨帧 Post-Projection 原生 Bank，没有运行手机，没有执行 KVR-01/02，也没有性能结论。
- 历史 Phase A、Phase C、Phase C.1 与 MVP-03-A1 参考诊断失败保持原状。

## 8. 公开归档边界

允许归档：脚本、CSV/JSON 摘要、哈希、理论表、协议和报告。

禁止归档：模型／权重数值、原始 Tensor、DAVIS 数据、完整真机资产、设备标识、凭证、Token 和本机绝对路径。复现命令统一使用变量占位。
