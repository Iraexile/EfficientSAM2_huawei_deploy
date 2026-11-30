# EdgeScope 性能日志导出与离线分析规范（`PERF_LOG` v1）

本文档定义 EdgeScope 性能日志导出功能的端到端架构、C ABI 增量接口、JSON / JSONL / CSV 文件格式，以及离线分析工具（`tools/trace/`）的输入输出契约。

---

## 1. 总体架构

性能日志链路分为三层，严格遵守 [CONTRACT.md](CONTRACT.md) 的前后端边界：

1. **后端运行时导出层（`core/src/`）**：
   - 维护引擎级环形缓冲区（最多 `10,000` 个 run、`262,144` 个 span event，以及全窗口 `placement` 与 `frame_index`）。
   - 通过 `edgescope_trace_export` 提供单文件结构化 JSON（`EDGESCOPE_TRACE_PERF_LOG_JSON = 2`）与完整分析目录（`EDGESCOPE_TRACE_PERF_LOG_DIR = 3`）两种新增导出模式，并在无界面/UI Benchmark（`edgescope_benchmark_run`）中支持可选 `perf_log_dir`。
2. **双端前端打包与交互层（`ios/`、`android/`）**：
   - 在图片分割、视频跟踪、Benchmark、设置四个入口提供一键导出、分享、另存为及历史日志管理。
   - 引擎已加载时调用 `EDGESCOPE_TRACE_PERF_LOG_DIR` 生成权威核心日志，再补充前端上下文（逐次运行挂钟时间 `timestamp`、实时温控状态 `thermal_state`、用户备注 `note`、Benchmark 报告 `benchmark_report.json`、异常记录 `errors.log`），打包为单个标准 `.zip` 归档（`edgescope-perf-<timestamp>-<tag>.zip`）。
   - 引擎未加载或初始化失败时，前端 `PerfLogExporter` 自动退化为离线诊断打包模式，仍可导出设备信息、构建能力、历史运行记录与 `errors.log`。
3. **离线分析工具层（`tools/trace/`）**：
   - `trace_diff.py`：直接读取 `.zip` 日志包、日志目录、`perf_log.json` 或 `summary.json`，执行单机前后版本回归对比（`diff`）与多设备横向聚合（`aggregate`）。
   - `perf_report.py`：面向单个或多个性能日志包生成诊断报告（Markdown / JSON），涵盖设备与算子分区概览、阶段占比与瓶颈识别、冷启动与长序列温控漂移、内存峰值趋势、GPU/CPU 放置稳定性及热点算子排行。

---

## 2. C ABI 与后端接口规范（API v1 增量扩展）

头文件 [`core/include/edgescope/edgescope.h`](../core/include/edgescope/edgescope.h) 保持 `EDGESCOPE_API_VERSION = 1u`，新增两个 `edgescope_trace_format` 枚举值：

```c
typedef enum edgescope_trace_format {
  EDGESCOPE_TRACE_CHROME_JSON = 0,   /* Chrome Trace Event / Perfetto loadable */
  EDGESCOPE_TRACE_SUMMARY_JSON = 1,  /* per-stage, per-app & per-op statistics */
  EDGESCOPE_TRACE_PERF_LOG_JSON = 2, /* structured run-by-run + summary JSON   */
  EDGESCOPE_TRACE_PERF_LOG_DIR = 3   /* directory bundle (JSON + JSONL + CSV)  */
} edgescope_trace_format;
```

### 2.1 错误与边界语义
- `engine == NULL`、`path == NULL`、`path[0] == '\0'`，或 `format` 不在 `{0, 1, 2, 3}` 内：返回 `EDGESCOPE_E_INVALID_ARG` 并设置 `edgescope_last_error()`。
- `format` 为 `0..2` 时，`path` 为输出文件路径；若父目录或文件无法写入，返回 `EDGESCOPE_E_IO`。
- `format == EDGESCOPE_TRACE_PERF_LOG_DIR (3)` 时，`path` 为输出目录路径：
  - 若 `path` 已存在且是普通文件（非目录），返回 `EDGESCOPE_E_IO`；
  - 否则自动创建 `path`（含父目录）并写入 §3.2 规定的全部核心文件；任一文件写入失败返回 `EDGESCOPE_E_IO`。
- 缓冲区为空（如刚调用 `edgescope_trace_clear`）时，导出依然成功（`EDGESCOPE_OK`）：`runs` 为空数组，`runs.jsonl` 为空文件，`runs.csv` / `stages_summary.csv` / `ops_summary.csv` 仅输出表头行。

### 2.2 核心 Trace 记录增强
1. **`frame_index`**：
   - `rt::Record` 记录 `int64_t frame = -1`。
   - `video.frame` 记录当前推入帧序号（`0, 1, 2, ...`）；`video.prompt` 记录当前帧序号（`s->index`）；其余 run kind（`engine.load`、`engine.reinit`、`engine.warmup`、`image.set`、`image.predict`、`benchmark`）统一为 `-1`。
   - `edgescope_trace_last_run_json` 返回 JSON 包含 `"frame_index"`（整数）。
2. **`placement` 完整保留**：
   - `rt::Trace::placement` 容量与 `runs` 环形缓冲区对齐（上限 `10,000` 个 run，不再截断为 `64`），并在 `edgescope_trace_clear` 时清空。
3. **`SUMMARY_JSON` 中的 `app` 统计**：
   - `Trace::summary(from, to)` 在 `by_kind.<kind>` 下保留原有 `n`、`wall`、`stages` 字段不变；
   - 对归属该 run kind 的 `Cat::App` 事件（排除 `bench.decode`，以遵守 CONTRACT §6.1），当存在样本时在 `by_kind.<kind>.app.<span_name>` 下输出与 `stages` 相同 schema 的统计对象（`n, mean_ms, std_ms, min_ms, p50_ms, p90_ms, p99_ms, max_ms`）。
4. **Benchmark `perf_log_dir` 支持**：
   - `edgescope_benchmark_run` 的 `config_json` 支持可选字符串字段 `"perf_log_dir"`。
   - 若指定 `"perf_log_dir"`，在测量完成后将该次 benchmark 的正式测量区间 `[from, measured_to)`（不含 warmup，也不含外层 `"benchmark"` 包装 run）按 `EDGESCOPE_TRACE_PERF_LOG_DIR` 相同的目录结构写出到 `perf_log_dir`（其中 `summary.json` 为带 benchmark 扩展字段的报告 `report`，`trace.json` 为 `chrome(from)`）。

---

## 3. 导出格式与文件 Schema

### 3.1 `EDGESCOPE_TRACE_PERF_LOG_JSON`（`perf_log.json`）

顶层 JSON 对象（对应 `core/tests/schema.json` 中的 `#/definitions/perf_log`）：

```json
{
  "schema_version": 1,
  "metadata": { "...": "与 SUMMARY_JSON 相同的 metadata（含 dropped_runs）" },
  "engine": { "...": "同 edgescope_engine_info_json 的实时快照（含 partition 及可选 gpu）" },
  "summary": { "...": "同 SUMMARY_JSON（metadata, by_kind, ops）" },
  "runs": [
    {
      "seq": 1,
      "run_id": 2,
      "kind": "video.frame",
      "frame_index": 0,
      "start_ns": 123456789,
      "wall_ms": 34.52,
      "peak_rss_mb": 412.5,
      "placement": { "image_encoder": "gpu", "mask_decoder": "gpu" },
      "stages_ms": { "preprocess": 2.1, "io.h2d": 0.4, "image_encoder": 21.3, "mask_decoder": 6.8, "io.d2h": 0.3, "postprocess": 1.2 },
      "app_ms": { "app.decode": 3.4, "app.render": 1.8, "app.total": 39.72 },
      "spans": [
        { "name": "preprocess", "depth": 0, "start_ns": 123456800, "dur_ms": 2.1, "args": {} }
      ],
      "app_spans": [
        { "name": "app.decode", "depth": 0, "start_ns": 120000000, "dur_ms": 3.4 }
      ],
      "ops_top": [
        { "op_type": "MatMul", "op_name": "node_1", "graph": "mask_decoder", "unit": "GPU", "dur_ms": 1.2 }
      ]
    }
  ]
}
```

字段约定：
- `runs` 按 `run_id` 升序排列，仅包含当前仍在缓冲区 `[first, next)`（或 benchmark `[from, to)`）内的有效 run。
- `seq`：从 `1` 开始的连续序号。
- `peak_rss_mb`：开启 `EDGESCOPE_PROFILE_MEMORY` 且采集成功时为非负浮点数，否则为 `null`。
- `placement`：若该 run 记录了子图执行位置则为 `{graph: "gpu"|"cpu"}`，否则为空对象 `{}`。
- `stages_ms`：对该 run 内所有顶层阶段（`depth == 0` 的 `Cat::Stage` span）以及契约子阶段 `load.cache_write` 按名称累加耗时（毫秒）；如同一 run 中多次调用 `io.h2d`、`io.d2h` 或 `memory_bank`，取其总和；不包含 `*/execute` 等后端私有子 span，避免重复计入。
- `app_ms`：对该 run 关联的 `Cat::App` span（不含 `bench.decode`）按名称累加耗时（毫秒）。
- `ops_top`：该 run 内按 `dur_ms` 降序排列的前 20 个 `Cat::Op` 事件（同 `edgescope_trace_last_run_json`）。

### 3.2 `EDGESCOPE_TRACE_PERF_LOG_DIR` 目录文件清单

调用 `edgescope_trace_export(engine, EDGESCOPE_TRACE_PERF_LOG_DIR, dir_path)` 会在 `dir_path` 下写出以下 10 个文件：

| 文件名 | 格式 | 说明 |
|---|---|---|
| `perf_manifest.json` | JSON | 日志包清单（刻意不命名为 `manifest.json`，避免模型导入器误识别为模型包） |
| `build_info.json` | JSON | `edgescope_build_info_json` 快照（`api_version`, `git`, `backends`） |
| `engine_info.json` | JSON | `edgescope_engine_info_json` 实时快照（模型、后端、分区、GPU 状态与事件） |
| `trace.json` | JSON | Chrome Trace Event 格式，可直接拖入 `https://ui.perfetto.dev` |
| `summary.json` | JSON | 阶段、`app.*` 与算子聚合统计（CONTRACT §5.3 + `by_kind.<kind>.app`） |
| `perf_log.json` | JSON | §3.1 定义的单文件完整结构化日志 |
| `runs.jsonl` | JSONL | 每行一个 run JSON 对象（字段与 `perf_log.json` 的 `runs[i]` 一致，另含可选字符串 `timestamp` 与 `thermal_state`） |
| `runs.csv` | CSV | 逐次运行宽表，可直接用 Excel / pandas 打开 |
| `stages_summary.csv` | CSV | 各 `(kind, scope, name)` 统计表（`wall`、`stage`、`app`） |
| `ops_summary.csv` | CSV | 算子统计表（按 `total_ms` 降序排列） |

前端在打包 `.zip` 归档时，还会按需追加：
- `benchmark_report.json`（从 Benchmark 页面导出时附带完整 benchmark 报告）
- `errors.log`（运行期捕获的引擎或 GPU 错误上下文日志）

#### `perf_manifest.json` 结构（`#/definitions/perf_manifest`）
```json
{
  "schema_version": 1,
  "metadata": { "...": "trace metadata" },
  "counts": {
    "recorded_runs": 42,
    "inference_runs": 40,
    "trace_events": 310,
    "ops": 12,
    "dropped_runs": 0
  },
  "files": [
    "perf_manifest.json",
    "build_info.json",
    "engine_info.json",
    "trace.json",
    "summary.json",
    "perf_log.json",
    "runs.jsonl",
    "runs.csv",
    "stages_summary.csv",
    "ops_summary.csv"
  ]
}
```
（前端打包 `.zip` 时保留上述必填字段，并可附加 `bundle_name`、`exported_at`、`source`、`note`、`device`、`session` 等元信息字段。）

### 3.3 CSV 格式规范

所有 CSV 文件统一采用 UTF-8（无 BOM）、`\n` 换行、RFC 4180 转义规则（字段含 `,`、`"`、`\n`、`\r` 时整体以双引号包裹，内部 `"` 转义为 `""`）。浮点数统一使用英文小数点保留 4 位小数（`%.4f`），缺失数值留空字符串 `""`。

1. **`runs.csv` 列顺序（固定 25 列）**：
   ```
   seq,timestamp,run_id,kind,frame_index,start_ns,wall_ms,preprocess_ms,io_h2d_ms,image_encoder_ms,memory_attention_ms,mask_decoder_ms,memory_encoder_ms,memory_bank_ms,io_d2h_ms,postprocess_ms,load_read_ms,load_compile_ms,load_cache_write_ms,app_decode_ms,app_render_ms,app_total_ms,peak_rss_mb,thermal_state,placement
   ```
   - `frame_index`：`>= 0` 时输出整数，`< 0` 时留空 `""`。
   - `placement`：按子图名字典序拼接 `graph=executor`，以 `;` 分隔（如 `image_encoder=gpu;mask_decoder=gpu`）；为空时输出 `""`。
   - `timestamp` / `thermal_state`：core 直接导出时默认为空 `""`（若 `metadata` 含 `thermal_state` 可留空或由前端按逐次采样回填）。

2. **`stages_summary.csv` 列顺序（固定 11 列）**：
   ```
   kind,scope,name,n,mean_ms,std_ms,min_ms,p50_ms,p90_ms,p99_ms,max_ms
   ```
   - 按 `kind` 字典序输出：每个 `kind` 先输出一行 `scope=wall, name=wall`，再按名称字典序输出 `scope=stage` 各阶段，最后按名称字典序输出 `scope=app` 各前端阶段。

3. **`ops_summary.csv` 列顺序（固定 14 列）**：
   ```
   graph,op_name,op_type,unit,timing,n,mean_ms,std_ms,min_ms,p50_ms,p90_ms,p99_ms,max_ms,total_ms
   ```
   - `timing`：`op.estimated == true` 时为 `"estimated"`，否则为 `"measured"`。
   - 行顺序按 `total_ms` 降序排列（若相等按 `graph`、`op_name` 升序）。

---

## 4. 离线分析工具规范（`tools/trace/`）

### 4.1 `tools/trace/trace_diff.py` 扩展
`read(path)` 支持以下任意输入路径：
1. 单文件 JSON：`summary.json`、`report.json`、`benchmark_report.json`，或 `perf_log.json`（自动提取其中的 `"summary"` 对象并合并顶层 `"metadata"`）。
2. 目录路径：`EDGESCOPE_TRACE_PERF_LOG_DIR` 输出目录或 `reports/<timestamp>/` 目录（按优先级查找：`benchmark_report.json` → `report.json` → `summary.json` → `perf_log.json`）。
3. `.zip` 归档路径：前端导出的 `edgescope-perf-*.zip`（自动在归档内按上述优先级定位 JSON，无需手动解压）。

原有 CLI 子命令 `diff` 与 `aggregate`、参数 `--metric` / `--format` / `--out` 完全兼容。

### 4.2 `tools/trace/perf_report.py`（新增诊断分析 CLI）
用法：
```sh
python3 tools/trace/perf_report.py <input> [<input2> ...] [--format markdown|json] [--top-ops 15] [--out <path>]
```
支持与 `trace_diff.py` 相同的输入类型（`.zip`、目录、`perf_log.json`、`summary.json`、`report.json`）。

分析输出（`--format json` 返回单个报告对象，或多输入时返回 `{"reports": [...]}`；`--format markdown` 输出可读 Markdown 报告）必须包含：
1. **`overview`**：设备型号、SoC、OS、温控状态、模型、后端、精度、预处理模式、`load_ms`、`from_cache`、算子加速分区汇总（`accelerated_ops` / `total_ops` / `fallback_ops` / `fallback_op_types`）、GPU 状态与异常事件数。
2. **`kinds`**：按 run kind 汇总 `runs`、`wall_ms`（`mean_ms`, `p50_ms`, `p90_ms`, `p99_ms`, `std_ms`, `fps_p50`, `fps_mean`, `tail_ratio_p99_p50`）、各阶段耗时及占 `wall.mean_ms` 的百分比 `share_pct`、首要瓶颈阶段 `bottleneck_stage`（占比最高的 stage），以及 `app` 端到端开销统计。
3. **`timeseries`**（当输入包含 `runs` / `runs.jsonl` 时）：
   - 按各推理 `kind` 统计冷启动首轮耗时 `first_wall_ms` 与稳态中位数 `warm_p50_ms`（排除首轮后的中位数）及冷热比 `cold_over_warm`；
   - 长序列稳定性（样本数 `>= 4` 时比较前 1/4 与后 1/4 均值变化百分比 `drift_pct`）；
   - 温控状态序列变化 `thermal_transitions`；
   - 内存峰值范围 `peak_rss_mb`（`min`, `max`, `last`）；
   - GPU 放置统计 `placement_counts`（如 `"gpu"`、`"gpu+cpu"`、`"cpu"` 的运行次数）；
   - 最慢的前 5 次异常运行 `slowest_runs`（`run_id`, `kind`, `frame_index`, `wall_ms`, `dominant_stage`, `thermal_state`）。
4. **`operators`**：按计算单元（`HTP` / `GPU` / `ANE` / `CPU`）聚合总耗时占比 `by_unit`，按 `total_ms` 排序的前 `N`（默认 `15`）个热点算子 `top_ops`，以及回退到 `CPU` 的算子列表 `cpu_fallback_ops`（当后端不是 `cpu_ref` / `qnn_cpu` 时）。
5. **`errors`**：若日志包内存在 `errors.log`，提取错误条数与摘要行。
