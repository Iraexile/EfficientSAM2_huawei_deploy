# QK-CF-01 Android 测试执行交接书

状态：执行清单已按审核意见修订；**当前禁止启动手机实验，等待最终执行指令**。本交接书只适用于 QK-CF-01，不得简称 B2。

## 1. 执行范围

| Wave | Case | 实现 | 每配置 Warmup | 每配置 Measured | 每配置总计时 Run |
|---|---|---|---:|---:|---:|
| 1 | Top-K F7 L0 QK | QK_CURRENT | 9 = 3批×3 | 60 = 3批×20 | 69 |
| 1 | MTP F7 L1 QK | QK_CURRENT | 9 = 3批×3 | 60 = 3批×20 | 69 |
| 2 | M4096/N256/K8192/T0 | QK_CURRENT | 9 = 3批×3 | 60 = 3批×20 | 69 |
| 2 | M4096/N8192/K256/T1 | QK_CURRENT | 9 = 3批×3 | 60 = 3批×20 | 69 |

第一波只含真实工作负载；第二波只含两个既有等 FLOPs Shape，独立统计。总计 36 Warmup、240 Measured、276 计时 Run。SLM1/GEMM 不在本轮，Original/SLM0 同路径去重。不得启动 SM4 四方、端到端或其他实验。

准确字段见 `QK_CF01_SAMPLE_MATRIX.csv`；执行方必须逐行核对 `QK_CF01_EXECUTION_ORDER.csv`，不得自行改变 Warmup/Measured 数量。

## 2. Preflight：未通过不得采样

1. 核验设备、模型、输入、Runner 和现有 QK 路径；记录 M/N/K/transB、精度、local/workgroup/dispatch 配置。
2. 对每个 Q/K/V、Replay/常量、Shape/布局配置及必要权重逐文件计算 `input_sha256`。
3. 对**实际加载的编译 Shader 产物**计算 `shader_sha256`；源码哈希另列，不能替代。若无法确认实际产物，停止并上报。
4. 对实际 Runner/原生库或批准的确定性构建清单计算 `build_sha256`，同时保存 APK/Runner、ncnn 版本与构建配置哈希。
5. 确认 Original/SLM0 是否同一路径。同路径只执行 `QK_CURRENT`；若哈希/配置显示不是同一路径，停止并请求身份裁决，不得扩展成双变体实验。
6. 验证 Vulkan `timestampValidBits > 0`、`timestampPeriod > 0` 和查询可用性；做独立正确性 Smoke。Smoke 与 Preflight 不计入正式 69 Run/配置。
7. 将实际哈希写回 `run_manifest.json`、`input_hashes.csv` 和实际执行顺序表。所有正式 Run 必须引用相同哈希。

已知历史 checkpoint 字符串只能用于交叉核对，不能替代现场 SHA-256。任何哈希为空、变化或与批准清单不一致均停止。

## 3. 每批执行顺序

每个 Case 执行 `B1/B2/B3` 三批，每批严格：

```text
warmup[0] → warmup[1] → warmup[2]
→ measured[0] → measured[1] → … → measured[19]
→ 独立正确性检查（不计入性能 Run）
```

Warmup 不计入统计；每批 Measured 必须恰好 20 个。QK-CF-01 为单实现实验，不执行 ABBA。供未来双变体协议使用的更正规则是 `(A B B A) × 10` 才能产生每变体 20 个 Measured，`×5` 只有 10 个；该规则不改变本轮单实现顺序。

如果中断，保留 `SUITE_INCOMPLETE.txt` 和全部原始记录；不得从其他 Case/批次借样本，不得用新 Run 静默覆盖失败 Run。

## 4. 每 Run 必须记录

- 身份：`experiment_id=QK-CF-01`、Wave、Case、`QK_CURRENT`、batch、sequence、phase、phase_iteration、run_id/run_uuid。
- 哈希：input、Shader、Build 及输入配置哈希引用。
- Shape/环境：M/N/K/transB、精度、设备、OS、GPU Driver、Vulkan、thermal_state、温度、电量/充电状态（不可得则 N/A）。
- GPU Timestamp：目标 QK 起始 Timestamp 到完成 Barrier 后结束 Timestamp，保存原始 Tick、period 和 validBits。
- CPU Encode：命令录制/重置开始到 Queue Submit 前，不含 GPU 执行/等待。
- Submit/Wait：Queue Submit 前到 Fence/Wait 返回，包含排队/GPU/Host 等待；Submit API 与 Wait 可另嵌子区间。
- Pair Wall：输入 reset/准备前到输出可用，排除正确性读回和 CSV 落盘。
- Dispatch/CommandBuffer/Submit/Fence/Wait/Barrier/PipelineBind/DescriptorUpdate 次数及内存请求/占用。
- 正确性状态单独保存，不把读回并入性能时间。

**GPU Timestamp、CPU Encode、Submit/Wait、Pair Wall 重叠，禁止相加。** 不得把 Submit/Wait 当纯 CPU 时间或把 Pair Wall 当纯 GPU Kernel 时间。

## 5. 温控、正确性与错误停止条件

### 温控

每批记录前后状态，逐 Run 尽力记录。出现 `severe/critical/emergency/shutdown` 或厂商等价严重状态立即停止。温度/频率不可读记 N/A；不得据此推断频率稳定或热降频。降温后若获批准重开，必须新批次并重新 3 Warmup。

### 正确性

采用 `abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref)`；同时要求 violations=0、nonfinite=0、Shape/元素数/顺序/映射正确、无越界。任何 FAIL 均停止该 Case 验收，禁止放宽容差。正确性检查在性能计时外执行。

### Timestamp 与运行错误

Timestamp 无效、Tick 倒退、period/validBits 异常、时钟域变化、Device Lost、Vulkan 错误、崩溃、输出不可读、样本/顺序缺失、哈希变化或需要改模型/新 Kernel 时立即停止。无效样本不计入 60 Measured，失败证据完整保留。

## 6. 输出目录与文件

未来获批后的输出目录约定：`pc/edgescope_alignment/device_runs/QK-CF-01/<wave>/<case>/<batch>/`。当前不创建、不填充任何设备结果。

每批必须输出 EdgeScope 核心 10 文件：

1. `perf_manifest.json`
2. `build_info.json`
3. `engine_info.json`
4. `trace.json`
5. `summary.json`
6. `perf_log.json`
7. `runs.jsonl`
8. `runs.csv`
9. `stages_summary.csv`
10. `ops_summary.csv`

另存 `run_manifest.json`、`project_runs.jsonl`、`project_spans.jsonl`、`input_hashes.csv`、`output_hashes.csv`、`errors.log`、`correctness/` 和实际执行顺序回填表。微基准 `kind=micro.kernel`、`span=qk.current`，不冒充完整模型 Stage。

官方 CSV 25/11/14 列不改，扩展字段只放 sidecar；UTF-8 无 BOM、LF、RFC 4180、浮点四位小数。只有预期样本、文件、正确性和校验全部完成后才写 `SUITE_COMPLETE.txt`。

## 7. 回传验收

- 每 Case：3 批、9 Warmup、60 Measured、69 计时 Run；四 Case 总计 276 Run。
- 真实工作负载与等 FLOPs Shape 分 Case 独立统计，不混池。
- Shader/Build/Input 哈希完整且一致；无 SLM1/GEMM，无重复 Original/SLM0。
- 正确性、Timestamp、温控、错误和 Schema 检查全部通过。
- 统计为 Mean、总体 Std、Min、线性插值 P50/P90/P99、Max、P99/P50，附时间序列、漂移、温控与最慢 Run；单实现不报告虚构加速比。

回传完整原始目录，不只回传汇总值。完成后暂停，不自动进入第二波以外的任何研究；第二波也属于 QK-CF-01，且只能在第一波链路验收后执行。
