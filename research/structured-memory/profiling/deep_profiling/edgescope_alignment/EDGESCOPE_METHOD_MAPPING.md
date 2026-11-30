# EdgeScope Profiling 方法映射

状态：方法学对齐完成；本文是字段与证据口径规范，不代表新协议已经执行。

## 1. 采用范围与兼容原则

本项目采用 `CONTRACT v1`、`PERF_LOG v1`、`ROOFLINE & PMU v1` 及 `edgescope.h` 的计时、导出和统计口径。原始规范保存在 `reference/`。完整模型沿用官方 Run Kind 与 Stage 名；独立 Kernel、Memory、Lifecycle Trace 重放使用**项目扩展**名称，不伪装为官方完整模型 Stage。

权威导出仍保持 EdgeScope 的 10 个核心文件及固定 CSV 列。本项目额外字段写入 `project_runs.jsonl`、`project_spans.jsonl`、`project_ops.jsonl`、`hardware_counters.jsonl` 与 `run_manifest.json`，通过 `run_id + span_id` 关联，不给官方 `runs.csv` 静默加列。

## 2. Run、Stage、Op 与开关

| EdgeScope 规定 | EfficientSAM2 映射 | 实施口径 |
|---|---|---|
| 引擎内 `run_id` 单调递增、唯一 | 所有正式模型、微基准和重放 Run | 不由汇总序号代替；跨进程另加全局 `batch_id/run_uuid` 扩展 |
| 官方 `kind`：`engine.load/reinit/warmup`、`image.set/predict`、`video.frame/prompt`、`benchmark` | 完整模型与正式 Benchmark | 原样使用 |
| 自定义微基准 | `micro.kernel`、`micro.memory`、`micro.lifecycle`、`micro.schedule` | **项目扩展 kind**；不得填入 `video.frame` 冒充整帧 |
| 固定 Stage：`preprocess`、`io.h2d/d2h`、`image_encoder`、`memory_attention`、`mask_decoder`、`memory_encoder`、`memory_bank`、`postprocess` | 在线视频闭环 | 顶层名称不改；私有子阶段嵌套在对应 Stage 下 |
| `app.decode/render/total` | App 解码、渲染与端到端 | 前端上报；`bench.decode` 不纳入 Stage 统计 |
| Kernel 子阶段 | `qk`、`softmax.reduce_max/exp/reduce_sum/normalize`、`pv` 等 | 仅微基准或 `memory_attention/...` 子 Span；标扩展 |
| `STAGES` | 所有正式 Stage 测量 | 开启 |
| `SYNC` | Stage 结束等待设备完成 | 开启 `STAGES` 时默认且保持开启；异步提交不能冒充 Stage 执行时间 |
| `OPS` | 真实可测的逐 Op/Shader 区间 | 不能实测时必须 `estimated:true`；汇总 `timing=estimated` |
| `SYSTRACE` | Android `ATrace_beginSection/endSection` | 名称与 Span 完全一致；缺失记 N/A，不伪造 |
| `MEMORY` | RSS、Pool/Buffer 请求与占用 | RSS 与 Vulkan 逻辑容量分字段，不能互换为 DRAM 流量 |
| `PMU` | CPU `perf_event_open` / simpleperf | 只代表 CPU；GPU 结论必须另取 GPU Counter |

每个 Span 保存 `name,start_ns,dur_ms,depth,timing_source,synced,estimated`。Chrome Trace 使用 `ph:"X"`，`ts/dur` 为微秒，`args.run_id` 必填；同名聚合只累加契约规定的顶层 Stage，避免父子 Span 重复计数。

## 3. 字段映射

### 3.1 Run 级

| 本项目字段 | EdgeScope 目的地 | 说明 |
|---|---|---|
| `run_id,kind,frame_index,start_ns,wall_ms` | `perf_log.json/runs.jsonl/runs.csv` | 官方字段；非视频 Run 的 `frame_index=-1`，CSV 留空 |
| `timestamp,thermal_state` | `runs.jsonl/runs.csv`、metadata | 前端逐 Run 采样；不可用留空并写原因 |
| `peak_rss_mb,placement` | 官方 Run 字段 | 无数据为 `null`/空对象，不写 0 |
| `case_id,variant,policy,warmup_measured` | `project_runs.jsonl` | 项目扩展；同时保留 `round/repeat/iteration/order_index` |
| `device_model,soc,gpu,os,gpu_driver,vulkan_version` | metadata + `run_manifest.json` | 实测查询值，不从报告名称推断 |
| `precision,model_hash,checkpoint_hash,build_hash` | metadata + `run_manifest.json` | 同时记录输入、Shader、Runner 和配置哈希 |
| `gpu_ms,encode_ms,submit_wait_ms,pair_wall_ms,lifecycle_wall_ms` | `project_spans.jsonl` / 私有 Span | 不同且有重叠的计时范围，禁止相加 |
| `dispatch_count,barrier_count,submit_count,fence_count` | Run args / 项目扩展 | 计数与时长分列；SM4 的 ALL_COMMANDS 区间保留原定义 |
| `bottleneck,pmu` | 官方扩展对象 | 只在满足对应数据条件时出现；失败原因进入 probe 日志 |

### 3.2 PERF_LOG 文件

| 文件 | 本项目用途 |
|---|---|
| `perf_manifest.json` | Schema、数量和文件清单，含 `dropped_runs` |
| `build_info.json` | API、Git/build、后端能力 |
| `engine_info.json` | 模型、后端、精度、分区、Vulkan/ roofline 状态 |
| `trace.json` | Perfetto 可读完整 Span |
| `summary.json` | Run/Stage/App/Op 聚合 |
| `perf_log.json` | 逐 Run 结构化和汇总单文件 |
| `runs.jsonl` | 逐 Run 原始记录，附时间与热状态 |
| `runs.csv` | 固定 25 列宽表 |
| `stages_summary.csv` | 固定 11 列；`scope=wall/stage/app` |
| `ops_summary.csv` | 固定 14 列；按 `total_ms` 降序 |

CSV 必须为 UTF-8 无 BOM、LF、RFC 4180，浮点四位小数，缺失留空。离线分析继续采用 `trace_diff.py diff/aggregate` 的输入优先级；`perf_report.py` 的 overview/kinds/timeseries/operators/errors 与项目补充分析分节呈现。

## 4. 统计与顺序规则

- `Mean/Min/Max` 常规计算；P50/P90/P99 用线性插值分位数；Std 为总体标准差（`ddof=0`）。
- 不静默删除 Outlier。排除失败运行必须在原始记录和排除清单中同时留痕。
- Benchmark 冷启动第一轮在 Warmup **之前**单独记录，不进入正式统计。默认每批 3 次 Warmup、20 次正式迭代；确认性配置用 3 批达到 60 个正式样本/变体。
- 保留顺序时分析首个保留正式样本、Warm P50、比值、前后各 `ceil(25%×N)` 漂移、Thermal transitions、Slowest runs 和 P99/P50。历史首个正式样本不能改称 App 冷启动。
- 配对差、Bootstrap 95% CI 和配对符号翻转/Wilcoxon 是**项目补充分析**，不是 EdgeScope 强制项。不得由 P50/P90 汇总值反推样本或 CI。
- N=10/12 只作诊断；其 P99 是样本内描述，不作为稳定尾延迟结论。

## 5. Roofline 与硬件证据

| 指标 | 允许口径 | 禁止推断 |
|---|---|---|
| FLOPs | ONNX/Shape 精确推导或声明的估算 | 估算 FLOPs 不等于硬件利用率 |
| Weight/Activation/Total Bytes | 权重与逻辑激活读写，按精度换算 | 逻辑字节不等于 DRAM 流量 |
| Arithmetic Intensity | `FLOPs / Total Bytes` | 不直接证明 Cache/DRAM 根因 |
| Ridge Point | CPU 可用实测 FMA/LPDDR 比；加速器默认值 FP32=24、FP16=48、INT8/W8A16=96 FLOPs/B | 加速器默认值是启发式，不是 Maleoon 实测拐点 |
| Effective GFLOPS/Bandwidth | 逻辑工作量除以对应实测时间 | 不能称硬件峰值或物理带宽 |
| Transfer Overhead | 指定传输 Stage 占 Wall 的比例 | 不与重叠 GPU/Host 区间相加 |
| Bottleneck Regime | `transfer/launch_or_sync/memory/compute/mixed` 及 confidence | 阈值分类不能包装成 Counter 证据 |
| CPU PMU | cycles、instructions、IPC、stall、cache | 不能代替 GPU Counter |
| GPU Counter | Perfetto/厂商工具实际返回并带单位、来源、时间范围 | 不支持/无权限记 N/A 和失败证据，不记 0 |

Maleoon 不预设 KGSL 节点一定存在。先运行 `perfetto --query`、devfreq/厂商接口探测并原样保存 stdout/stderr/权限状态。LPDDR、CPU FMA 与 GPU 吞吐参考基准分开报告；CPU FMA 绝不能作为 Maleoon GPU 峰值。

## 6. 证据等级

- **L1 直接正式证据**：原始逐样本、明确计时边界、正确性通过、正式样本量与平衡顺序。
- **L2 诊断证据**：10/12 样本、单分支消融、微基准或保存输出复核；支持定位，不支持稳定尾部或普适结论。
- **L3 派生/逻辑证据**：FLOPs、逻辑字节、理论搬运量、启发式 Roofline。
- **L4 缺口**：未取得 Counter、未采样或无法对齐；必须显示 N/A 与补采计划。

正确性 PASS 与性能 PASS 分开验收。历史原始资产不重写，统一重算结果放在 `analysis/`。
