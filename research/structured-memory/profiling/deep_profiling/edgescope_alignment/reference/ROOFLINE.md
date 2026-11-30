# EdgeScope 计算瓶颈 vs 访存瓶颈诊断规范（`ROOFLINE` & `PMU` v1）

本文档定义 EdgeScope 用于定量区分 **计算受限（Compute-bound）** 与 **访存受限（Memory-bound）** 的双路线架构、C ABI / JSON 增量契约、离线 ONNX Roofline 工具与真机硬件性能计数器（PMU / GPU Counters）脚本规范。

---

## 1. 总体设计：两条互补路线

1. **路线 1：Roofline 模型与实时流量/算力剖析（全平台、全后端通用，零特殊权限）**
   - **设备屋顶基线（Device Ceilings）**：`core` 在进程首次加载引擎时执行一次轻量微基准（约 10–20 ms，进程内缓存；可通过 `backend_options_json.calibrate_roofline = false` 关闭），实测当前设备的 **LPDDR 连续流式内存带宽 `dram_bandwidth_gbps`** 与 **CPU FMA 峰值算力 `cpu_fp32_gflops`**。
   - **子图与算子工作负载（Workload FLOPs & Bytes）**：
     - 离线精确模式：`tools/trace/roofline.py` 通过 `onnx.shape_inference` 解析 `.onnx` 子图中每个算子的精确 `FLOPs`、权重字节数、激活读写字节数与算术强度 $\text{AI} = \text{FLOPs}/\text{Byte}$，并可通过 `--write-manifest <model_dir>` 写入 `manifest.json["workload"]`。
     - 运行期自动估算模式：当 `manifest.json` 未预写 `workload` 时，`core` 自动按优先级从 ① ONNX protobuf（`GraphProto` 的输入输出、initializer 权重维度与算子结构）或 ② 模型族（`sam2` / `efficientsam` / `efficienttam`、`image_size`）+ 精度字节宽度（`fp32=4`、`fp16=2`、`int8=1`、`w8a16=权重1/激活2`）推导各子图 `flops` 与 `total_bytes`。
   - **每次推理自动判定（`bottleneck`）**：结合该次 run 实测的子图耗时与搬运耗时，计算实测有效算力 `effective_gflops`、实测有效带宽 `effective_bandwidth_gbps`、带宽利用率 `bandwidth_utilization_pct` 及跨设备搬运占比 `transfer_overhead_pct`，自动归类瓶颈类型。

2. **路线 2：硬件性能计数器（PMU / GPU Counters，硬件微架构实证）**
   - **应用内 C++ L4 采样（`EDGESCOPE_PROFILE_PMU = 1u << 5`）**：
     - Android / Linux：基于 `<linux/perf_event_open>` 系统调用（每个计数器独立 `fd`，`group_fd = -1`，`attr.inherit = 1` 以便自动覆盖 `make_backend` 创建的 ORT / QNN 工作线程池；`exclude_kernel = 1`，`exclude_hv = 1`），无需 root（在 `perf_event_paranoid <= 2` 的零售机上直接生效），按每次 `Run` 采集：
       - `cpu_cycles`、`instructions` → 实测 **`ipc`**（Instructions Per Cycle）
       - `stalled_cycles_backend`、`stalled_cycles_frontend` → 实测 **后端停顿占比 `backend_stall_pct`**（ARM PMU 中高后端停顿 + 低 IPC 是访存等待的直接证据）与前端停顿占比 `frontend_stall_pct`
       - `cache_references`、`cache_misses` → 缓存未命中率 `cache_miss_pct`
       - 可选 `PERF_TYPE_HW_CACHE` 的 `LLC-loads`、`LLC-load-misses` → 末级缓存（直通 DRAM）未命中率 `llc_miss_pct`
     - Apple（macOS / iOS）：通过 `proc_pid_rusage` / `rusage_info_v4` 尽力读取进程级 `ri_cycles` 与 `ri_instructions` 差值计算 `ipc`；若沙盒或内核不支持则标 `pmu_available: false`，绝不报错中断推理。
   - **外部真机系统级采集脚本（`scripts/`）**：
     - `scripts/pmu_profile_android.sh`：通过 `adb` 调用系统 `simpleperf stat` + `kgsl` / `devfreq` 采样，输出硬件 PMU + GPU 忙闲频率 + DDR 频点的完整瓶颈诊断报告（Markdown / JSON）。
     - `scripts/gpu_trace_android.sh`：自动探测设备 `perfetto --query`，按需启用 `gpu.counters` / `gpu.renderstages`、`android.gpu.memory`、`linux.perf`、`devfreq/*` 与 `kgsl/*`。
     - `scripts/gpu_trace_ios.sh`：新增 `--counters` 选项，支持切换 Instruments 的 `Metal GPU Counters` 模板采集 Apple GPU ALU 利用率与显存带宽。

---

## 2. C ABI 与 JSON Schema 契约

### 2.1 Profiling Flag
[`core/include/edgescope/edgescope.h`](../core/include/edgescope/edgescope.h)：
```c
EDGESCOPE_PROFILE_PMU = 1u << 5 /* 32: L4 CPU PMU counters */
```
- 在 `edgescope_engine_create` 初始化阶段（调用 `make_backend` 创建推理线程之前）预先按需准备 PMU 采样器（未开 `EDGESCOPE_PROFILE_PMU` 时保持禁用零开销），使运行期通过 `edgescope_engine_set_profile_flags` 动态开关 `EDGESCOPE_PROFILE_PMU` 无需重建引擎即可覆盖子线程。

### 2.2 `backend_options_json` 可选键
- `"calibrate_roofline"`：`bool`（默认 `true`）。设为 `false` 时跳过微基准，使用保守默认基线（`dram_bandwidth_gbps = 25.0`, `cpu_fp32_gflops = 50.0`）。
- `"roofline_ridge"`：`number`（可选，单位 `FLOPs/Byte`）。显式覆盖当前后端的算术强度拐点。
- `"mock_pmu"`：对象（仅测试/模拟使用，当存在时覆盖单次运行的 PMU 读数，用于宿主机确定性测试，如 `{"cpu_cycles":1000,"instructions":500,"stalled_cycles_backend":600,"cache_references":200,"cache_misses":50}`）。
- `"mock_workload"`：对象（仅 `mock` 后端或测试使用，形如 `{"image_encoder":{"flops":1e11,"weight_bytes":5e7,"activation_bytes":8e7}}`，覆盖子图工作负载）。

### 2.3 `manifest.json` 可选 `workload` 字段
```json
{
  "workload": {
    "image_encoder": {
      "flops": 142500000000.0,
      "fp32_weight_bytes": 108400000.0,
      "fp32_activation_bytes": 268435456.0
    }
  }
}
```
`core` 根据引擎当前生效 `precision` 换算实际访存字节数：
- `fp32`：`weight_scale = 1.0`, `act_scale = 1.0`
- `fp16`：`weight_scale = 0.5`, `act_scale = 0.5`
- `int8`：`weight_scale = 0.25`, `act_scale = 0.25`
- `w8a16`：`weight_scale = 0.25`, `act_scale = 0.5`
（注：`mask_decoder` 在 Core ML 混合精度下若为 `fp32` 可按生效精度计，`total_bytes = weight_bytes + activation_bytes`。）

### 2.4 `edgescope_engine_info_json` 新增 `roofline` 字段
对应 `core/tests/schema.json` 中的 `#/definitions/roofline_info`：
```json
{
  "roofline": {
    "dram_bandwidth_gbps": 34.8,
    "cpu_fp32_gflops": 92.4,
    "ridge_flops_per_byte": 48.0,
    "calibrated": true,
    "pmu_available": true,
    "pmu_counters": ["cpu_cycles", "instructions", "stalled_cycles_backend", "cache_references", "cache_misses"],
    "graphs": {
      "image_encoder": {
        "flops": 142500000000.0,
        "weight_bytes": 54200000.0,
        "activation_bytes": 134217728.0,
        "total_bytes": 188417728.0,
        "arithmetic_intensity": 756.3,
        "source": "onnx"
      }
    }
  }
}
```
- `source` 枚举值：`"manifest"` | `"onnx"` | `"model_profile"` | `"mock"`。
- 默认 `ridge_flops_per_byte`（未设置 `roofline_ridge` 时）：
  - `cpu_ref` / `qnn_cpu`：`max(1.0, cpu_fp32_gflops / max(dram_bandwidth_gbps, 1.0))`
  - 其他加速器后端（`gpu`、`coreml`、`qnn_gpu`、`qnn_htp`）与 `mock`：`fp32` 为 `24.0`，`fp16` 为 `48.0`，`int8` / `w8a16` 为 `96.0`。

### 2.5 单次运行 `pmu` 与 `bottleneck` 字段（`last_run`、`perf_log.runs[*]`、`runs.jsonl`）

1. **`pmu` 对象**（仅在开启 `EDGESCOPE_PROFILE_PMU` 且成功采到至少 `cpu_cycles` > 0 或配置了 `mock_pmu` 时出现）：
   ```json
   {
     "cpu_cycles": 45000000,
     "instructions": 31000000,
     "ipc": 0.6889,
     "stalled_cycles_backend": 28000000,
     "stalled_cycles_frontend": 2100000,
     "backend_stall_pct": 62.22,
     "frontend_stall_pct": 4.67,
     "cache_references": 8500000,
     "cache_misses": 1900000,
     "cache_miss_pct": 22.35,
     "llc_loads": 2100000,
     "llc_load_misses": 950000,
     "llc_miss_pct": 45.24
   }
   ```
   （必填字段：`cpu_cycles`、`instructions`、`ipc`；其余硬件不支持的计数器字段省略。）

2. **`bottleneck` 对象**（在开启 `EDGESCOPE_PROFILE_STAGES` 的推理类 run，即 `image.set`、`image.predict`、`video.frame`、`video.prompt` 中出现）：
   ```json
   {
     "regime": "memory_bound",
     "confidence": "high",
     "reason": "AI 8.4 FLOPs/B < ridge 48.0; BW 26.4 GB/s (75.9% of DRAM ceiling)",
     "arithmetic_intensity": 8.4,
     "ridge_flops_per_byte": 48.0,
     "effective_gflops": 221.8,
     "effective_bandwidth_gbps": 26.4,
     "bandwidth_utilization_pct": 75.9,
     "transfer_overhead_pct": 9.2,
     "dominant_graph": "mask_decoder"
   }
   ```
   - `regime` 枚举值（5 类）：
     - `"transfer_bound"`：`transfer_overhead_pct >= 35.0`（`preprocess + io.h2d + io.d2h + memory_bank + postprocess` 占 `wall_ms` 达 35% 以上）。
     - `"launch_or_sync_bound"`：非 `transfer_bound`，且子图总耗时 > 0，同时 `bandwidth_utilization_pct < 15.0` 且（若在 CPU 上 `effective_gflops < 0.15 * cpu_fp32_gflops`，若在加速器上 `effective_gflops < 0.15 * ridge_flops_per_byte * dram_bandwidth_gbps`），且若存在 `pmu.backend_stall_pct` 则 `< 35.0`。
     - `"memory_bound"`：
       - 若本次运行在 CPU 执行（`backend` 为 `cpu_ref`/`qnn_cpu`/纯 CPU `placement`）且有 `pmu`：`(backend_stall_pct >= 35.0 && ipc < 1.2) || cache_miss_pct >= 15.0 || arithmetic_intensity < ridge_flops_per_byte * 0.85`；
       - 否则：`arithmetic_intensity < ridge_flops_per_byte * 0.85 || bandwidth_utilization_pct >= 45.0`。
     - `"compute_bound"`：
       - 若在 CPU 执行且有 `pmu`：`ipc >= 1.2 && backend_stall_pct < 35.0 && arithmetic_intensity >= ridge_flops_per_byte * 0.85`；
       - 否则：`arithmetic_intensity >= ridge_flops_per_byte * 1.15 && bandwidth_utilization_pct < 45.0`。
     - `"mixed"`：其余介于计算与访存拐点附近的情形。
   - `confidence` 枚举值：`"high"` | `"medium"` | `"low"`（有 `manifest`/`onnx` 工作负载或 `pmu` 实测支撑时为 `"high"`/`"medium"`，纯启发式为 `"low"`）。

### 2.6 `SUMMARY_JSON` 新增 `by_kind.<kind>.bottleneck`
在 `summary.json`（及 `benchmark` 报告）中，当某 `kind` 包含带 `bottleneck` 的运行样本时，在 `by_kind.<kind>.bottleneck` 输出聚合摘要：
```json
{
  "dominant_regime": "memory_bound",
  "regime_counts": { "memory_bound": 18, "mixed": 2 },
  "mean_arithmetic_intensity": 12.4,
  "mean_effective_gflops": 245.1,
  "mean_effective_bandwidth_gbps": 19.8,
  "mean_transfer_overhead_pct": 8.5,
  "mean_ipc": 0.72,
  "mean_backend_stall_pct": 54.1
}
```
（`mean_ipc` 与 `mean_backend_stall_pct` 仅在有 `pmu` 样本时输出。）

---

## 3. 离线 Roofline 分析工具（`tools/trace/roofline.py`）

### 3.1 CLI 接口
```sh
# 1) 结合导出的性能日志（.zip / 目录 / perf_log.json / summary.json）与可选 ONNX 模型目录生成 Roofline 报告
python3 tools/trace/roofline.py <perf_log_input> \
    [--model <model_dir_with_onnx>] \
    [--precision fp32|fp16|int8|w8a16] \
    [--peak-gflops <float>] \
    [--peak-bw-gbps <float>] \
    [--format markdown|json|html] \
    [--out <output_path>]

# 2) 仅静态分析模型目录中的 ONNX 子图，并可选把精确 workload 写回 manifest.json
python3 tools/trace/roofline.py --model <model_dir_with_onnx> [--write-manifest] [--format markdown|json] [--out <path>]
```
- Python 解释器：若当前环境安装了 `onnx`（如 `tools/.venv/bin/python`），使用 `onnx.shape_inference.infer_shapes` 进行精确张量形状推导；同时支持不加载外部大权重数据（`load_external_data=False`）。
- 支持的算子 FLOPs 精确建模：
  - `Conv` / `ConvTranspose`：$2 \times N \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}} \times (C_{\text{in}}/\text{group}) \times K_h \times K_w$
  - `MatMul` / `Gemm`：$\text{batch} \times 2 \times M \times N \times K$
  - `Attention` / 逐元素算子（`Add`, `Sub`, `Mul`, `Div`, `Pow`, `Relu`, `Gelu`, `Sigmoid`, `Tanh`, `Where`）：按输出元素数计 `1`–`8` FLOPs/elem
  - 归约与归一化（`Softmax`, `LayerNormalization`, `InstanceNormalization`, `ReduceMean`, `ReduceSum`）：按输入元素数计 `3`–`5` FLOPs/elem
  - 纯访存重排算子（`Transpose`, `Reshape`, `Concat`, `Split`, `Slice`, `Gather`, `Expand`, `Pad`, `Cast`, `Identity`）：`0`（或极小）FLOPs，纯读写激活字节数（因此 $\text{AI} \approx 0$，清晰暴露访存重排开销！）。
- `--format html`：生成**单文件自包含 HTML 报告**（内嵌响应式 `<svg>` 双对数坐标 Roofline 图：横轴 $\log_{10}(\text{AI})$，纵轴 $\log_{10}(\text{GFLOPS})$，绘制斜率带宽斜坡线 + 水平峰值算力屋顶线 + 拐点虚线 + 各子图与热点算子散点，按 `compute_bound` / `memory_bound` / `launch_or_sync_bound` 着色，附带完整数据表）。

---

## 4. 真机硬件计数器脚本（`scripts/`）

1. **`scripts/pmu_profile_android.sh`**：
   ```sh
   scripts/pmu_profile_android.sh [DEVICE_SERIAL] [DURATION_SEC=10] [OUT_DIR=./traces]
   ```
   - 自动检测 `adb` 设备（若多台设备且未指定 serial 则提示或选取物理机）、检查 `ai.edgescope.app` 进程 PID。
   - 采样前快照、采样中轮询、采样后快照 `/sys/class/kgsl/kgsl-3d0/{gpu_busy_percentage,gpuclk,temp}` 与 `/sys/class/devfreq/*`（提取 GPU 与 DDR 频率）。
   - 调用 `adb shell simpleperf stat -p <pid> --duration <sec> -e cpu-cycles,instructions,stalled-cycles-backend,stalled-cycles-frontend,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses,bus-cycles`（对设备不支持的事件自动过滤降级）。
   - 解析输出并在 `<OUT_DIR>/pmu-<timestamp>.{md,json}` 生成可读的**硬件级计算 vs 访存诊断结论**（IPC、后端停顿率、L1/LLC 未命中率、GPU 平均占用率与频率）。

2. **`scripts/gpu_trace_android.sh` 升级**：
   - 支持可选 `-s <serial>` 参数（兼容多设备连接场景）。
   - 运行前查询 `adb shell perfetto --query`，若设备支持 `gpu.counters` / `gpu.renderstages` 则自动写入 Perfetto 配置采集硬件 GPU 计数器；同时加入 `android.gpu.memory`、`devfreq/*` ftrace 事件，兼容无 `gpu.counters` 的零售机型。

3. **`scripts/gpu_trace_ios.sh` 升级**：
   - 支持 `--counters` 参数（例如 `scripts/gpu_trace_ios.sh --counters <device> 15s`），切换使用 `Metal GPU Counters` Instruments 模板录制 Apple GPU ALU 利用率与带宽指标。
