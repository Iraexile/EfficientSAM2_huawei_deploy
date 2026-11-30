# QK-CF-01：当前 QK 实现确认性 Profiling 协议 V2

状态：按审核意见修订完成，**尚未执行，暂停等待审核**。本文件当前仅管辖 QK-CF-01；名称不得缩写为“B2”，以免与 SM4-B 的 B2 Union Strict 混淆。

## 1. 批准范围与排除项

本轮只测量**当前实际使用的 QK 实现**，不开展替代实现对照：

- 第一波：Top-K F7 L0、MTP F7 L1 两个真实动态工作负载。
- 第二波：已有的 `M4096/N256/K8192/transB=0` 与 `M4096/N8192/K256/transB=1` 两个等 FLOPs Shape；独立统计，可延后执行。
- Original/SLM0 必须按实际加载 Shader、Build 和 dispatch 配置确认身份；同一实现路径只保留一个 `QK_CURRENT`，不得重复采样。
- SLM1、GEMM 不进入 QK-CF-01，保留给后续独立对照研究。
- 禁止 SM4 四方实验、完整视频端到端、其他批次、手机实验之外的扩展、新 Kernel、模型/历史数据修改和远程推送。

若 Preflight 发现 Original 与 SLM0 的 Shader/Build/配置并不相同，不能擅自把两者都纳入；应停止并提交身份歧义，等待审核。

## 2. 样本矩阵与执行波次

| Wave | Case | M | N | K | transB | 实现 | 批次数 | Warmup | Measured | 合计计时 Run |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| 1 | `dynamic_topk_f007_l0_qk` | 4096 | 9240 | 256 | 1 | QK_CURRENT | 3 | 3×3=9 | 3×20=60 | 69 |
| 1 | `dynamic_mtp_f007_l1_qk` | 4096 | 14767 | 256 | 1 | QK_CURRENT | 3 | 3×3=9 | 3×20=60 | 69 |
| 2 | `shape_m4096_n256_k8192_t0` | 4096 | 256 | 8192 | 0 | QK_CURRENT | 3 | 3×3=9 | 3×20=60 | 69 |
| 2 | `shape_m4096_n8192_k256_t1` | 4096 | 8192 | 256 | 1 | QK_CURRENT | 3 | 3×3=9 | 3×20=60 | 69 |

四个配置合计 **36 Warmup + 240 Measured = 276 个计时 Run**。真实工作负载和等 FLOPs Shape 不混池；任意两个 Case 也不合并统计。Preflight、独立正确性读回、引擎加载和可选链路 Smoke 均不计入上述 69 Run/配置。

机器可读样本矩阵为 `QK_CF01_SAMPLE_MATRIX.csv`，逐批顺序为 `QK_CF01_EXECUTION_ORDER.csv`。

## 3. Warmup、Measured 与顺序

每个 Case 独立执行 3 批，每批严格为：

1. `warmup[0]`、`warmup[1]`、`warmup[2]`；
2. `measured[0]` 至 `measured[19]`；
3. 性能测量结束后独立执行正确性检查，不把读回时间并入性能样本。

Warmup 永远不进入正式统计。单批不足 20 个有效 Measured 时标 `SUITE_INCOMPLETE`，不得从另一批借样本凑数；失败 Run 保留，不静默重跑替换。

**通用双变体规则更正**：若未来另有获批的双变体实验，每批每变体 20 个 Measured 必须执行 `(A B B A) × 10`；`ABBA × 5` 只能得到每变体 10 个 Measured。QK-CF-01 是单实现确认性测量，**不使用、也不伪造 ABBA 对照**，其 276 行顺序均已在 CSV 展开。

## 4. 输入、实现与哈希冻结

正式测量前生成 `run_manifest.json` 和 `input_hashes.csv`，至少包含：

- `input_sha256`：每个 Case 的 Q/K/V、Replay/常量、Shape/布局配置及必要权重输入逐文件 SHA-256。
- `shader_sha256`：实际加载的编译 Shader 产物（如 SPIR-V/设备 Shader 包）SHA-256；另存源码 SHA-256 时字段必须叫 `shader_source_sha256`，不得冒充编译产物。
- `build_sha256`：实际 Runner/原生库或经审核的确定性构建清单 SHA-256；同时保存 ncnn 源码版本、构建配置和 APK/Runner 哈希。
- `implementation_id=QK_CURRENT`、dispatch/local/workgroup 配置、精度、M/N/K/transB、设备/Vulkan 信息。

所有 69 Run/配置必须引用同一组输入、Shader 和 Build 哈希。任一必需哈希为空、无法确认实际加载产物、跨批变化或 Original/SLM0 身份不能唯一确定，均不得开始或继续正式采样。不得只引用历史报告中的哈希代替现场计算。

## 5. 计时边界

所有原始 Tick/ns 与换算后的 ms 同时保留，单位换算使用设备返回的 `timestampPeriod`。

| 指标 | 起点 | 终点 | 包含/排除 |
|---|---|---|---|
| GPU Timestamp | 目标 QK Command/Dispatch 的约定起始 Timestamp | 目标 QK 完成所需 Barrier 后的结束 Timestamp | 沿用现有 `gpu_dispatch_ms` 边界；准备段若有则另记，不改名、不重复 |
| CPU Encode | Command Buffer 录制/重置开始 | 调用 Queue Submit 前 | 仅 Host 命令编码、绑定、Descriptor 和 Barrier 录制，不含 GPU 执行或 Fence 等待 |
| Submit/Wait | Queue Submit 调用前 | Fence/Wait 返回后 | 包含 Submit API、排队、GPU 执行和 Host 阻塞；可另嵌 Submit API/Wait 子区间 |
| Pair Wall | 本轮输入 reset/准备开始前 | 本轮执行完成且输出可用后 | 包含必要的输入 reset、Encode、Submit/Wait 和同步；正确性读回与 CSV 落盘排除 |

上述区间互相重叠，**禁止相加**。Submit/Wait 不是纯 CPU 等待，Pair Wall 也不是 GPU Kernel 时间。若既有实现无法提供某一子区间，记 N/A 并说明，不用外层时间反推。

每个 Run 另记 Dispatch、Command Buffer、Queue Submit、Fence/Wait、Barrier、Pipeline Bind 和 Descriptor Update 次数；计数不等于时长。

## 6. 温控与运行环境

- 每批记录 `thermal_before/thermal_after`；每个 Run 尽可能记录 Android `thermal_state`、电池/可用 SoC 温度、电量和充电状态。
- Android 状态保留原值：`none/light/moderate/severe/critical/emergency/shutdown`；不可读记 N/A，不记 0。
- 记录频率能力探测结果；未获得 GPU 频率时不得假定频率固定，也不根据耗时漂移单独断言热降频。
- 达到 `severe/critical/emergency/shutdown` 或厂商等价严重状态，立即停止当前批次。降温后的新批次必须重新完成 3 Warmup，且不能覆盖失败批次。

## 7. 正确性与 Timestamp 门槛

### 7.1 正确性

- 使用与对应 P4/P4 Deep 相同的输入、Shape、布局、FP32 语义和参考输出。
- 数值条件：`abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref)`，即 `atol=rtol=1e-4`；NaN/Inf、元素数、Shape、顺序和输出映射分别检查。
- 任一 violation、non-finite、越界或映射错误均为 FAIL；不得放宽容差或仅检查输出 Shape。
- 正确性读回在性能样本之外执行。性能样本即使完整，正确性 FAIL 也使该配置验收失败。

### 7.2 Timestamp

Preflight 和每批检查：`timestampValidBits > 0`、`timestampPeriod > 0`、查询结果可用、原始 Tick 不倒退、起终顺序合法、GPU 时长非负且可换算。出现 Device Lost、Timestamp 无效/倒退、重置歧义或时钟域变化时立即停止；无效样本不得计入 60 个正式样本。

## 8. 错误停止条件

除哈希、正确性、Timestamp 和温控门槛外，以下任一情况立即停止当前批次并保存 `errors.log`：

- Vulkan 错误、崩溃、Device Lost、Buffer 越界、驱动异常或输出不可读。
- Shape、Layout、精度、输入/Prompt、Runner、Shader 或 Build 与批准清单不一致。
- 顺序表缺失、样本重复/遗漏、计时定义改变或需要修改模型/历史基线/新增 Kernel 才能继续。

不得通过删除 Outlier、改变精度、降低输入规模、改变提交边界或选择性重跑来制造通过结果。

## 9. 输出规范

每批保存 EdgeScope 核心 10 文件：`perf_manifest.json`、`build_info.json`、`engine_info.json`、`trace.json`、`summary.json`、`perf_log.json`、`runs.jsonl`、`runs.csv`、`stages_summary.csv`、`ops_summary.csv`。

项目 sidecar 至少包含：`run_manifest.json`、`project_runs.jsonl`、`project_spans.jsonl`、`input_hashes.csv`、`output_hashes.csv`、`errors.log`、`correctness/`、`QK_CF01_EXECUTION_ORDER.csv` 的实际执行回填版。官方 `runs.csv` 25 列、`stages_summary.csv` 11 列、`ops_summary.csv` 14 列保持不变；CSV 为 UTF-8 无 BOM、LF、RFC 4180、浮点四位小数。

微基准使用项目扩展 `kind=micro.kernel`、`span=qk.current`，不得伪装成官方完整模型 `memory_attention` Stage。全部批次完成后才写 `SUITE_COMPLETE.txt`，否则写 `SUITE_INCOMPLETE.txt` 和原因。

## 10. 验收标准与统计

每个 Case 必须同时满足：

1. 3 批均完成，每批恰好 3 Warmup + 20 Measured；合计 9 Warmup + 60 Measured + 69 计时 Run。
2. 输入/Shader/Build 哈希完整且跨批一致，当前实现身份唯一，无 SLM1/GEMM 混入。
3. 正确性、Timestamp、温控和错误门槛全部通过，输出文件与实际顺序完整。
4. 真实工作负载与两个等 FLOPs Shape 分 Case 独立统计，不混池。

统计采用 Mean、总体 Std（`ddof=0`）、Min、线性插值 P50/P90/P99、Max、P99/P50，并保留时间序列、前后 25% 漂移、温控变化和最慢 Run。单实现实验不计算虚构的变体间加速比或配对显著性。完成后暂停，不自动启动后续研究。
