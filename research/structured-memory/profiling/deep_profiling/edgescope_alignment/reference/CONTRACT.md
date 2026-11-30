# edgescope 接口契约 v1

本文件与 [`core/include/edgescope/edgescope.h`](../core/include/edgescope/edgescope.h) 一起构成前后端之间**唯一**的契约。
头文件定义 ABI，本文件定义语义、命名、JSON schema 和构建集成方式。

## 0. 所有权与变更流程

| 区域 | 所有者 | 说明 |
|---|---|---|
| `core/include/edgescope/edgescope.h`、`docs/CONTRACT.md` | 契约（双方共同） | **冻结**。任一方需要修改，写到 `docs/contract-change-requests.md`，评审通过后再改，同时 bump `EDGESCOPE_API_VERSION`（破坏性变更）|
| `core/**`（除 include）、`tools/**` | 后端 | C++ 运行时、各推理后端、模型导出、测试、构建脚本 |
| `ios/**`、`android/**`（含 JNI 胶水 `android/app/src/main/cpp/`） | 前端 | 只能通过 `edgescope.h` 调用 core |

## 1. 仓库布局

```
core/
  include/edgescope/edgescope.h      公共 C ABI（契约）
  src/                         私有实现（后端）
  tests/                       单元/契约/数值测试（后端）
  CMakeLists.txt               导出 CMake target `edgescope`
tools/
  export/                      PyTorch SAM2 → Core ML / QNN 导出脚本
  trace/                       trace diff / 报告聚合脚本
scripts/
  build_ios_xcframework.sh     产出 core/build/ios/EdgeScopeCore.xcframework
ios/                           SwiftUI 原生 App（XcodeGen: ios/project.yml）
android/                       Kotlin + Compose 原生 App（Gradle，CMake 引入 core）
```

## 2. 构建集成

### 2.1 CMake（后端提供）
- 根 `core/CMakeLists.txt` 定义库 target **`edgescope`**，`target_include_directories(edgescope PUBLIC include)`。
- Android 由 `android/app/src/main/cpp/CMakeLists.txt` 通过 `add_subdirectory(../../../../../core edgescope_build)` 引入，并把 `edgescope` 链接进 `libedgescope_jni.so`。
- 选项：
  - `EDGESCOPE_WITH_COREML`（Apple 平台默认 ON）
  - `EDGESCOPE_WITH_QNN`（Android 默认 ON，需要环境变量或 CMake 变量 `QNN_SDK_ROOT`；找不到 SDK 时自动 OFF，并通过 `edgescope_backends_json` 报告 `unavailable_reason`）
  - `EDGESCOPE_BUILD_TESTS`（宿主机默认 ON）
- 宿主机（macOS）必须能直接 `cmake -B build -S core && cmake --build build && ctest --test-dir build` 跑通，可用的后端为 `mock` 和 `cpu_ref`（macOS 上还有 `coreml`）。

### 2.2 iOS
- `scripts/build_ios_xcframework.sh` 产出 `core/build/ios/EdgeScopeCore.xcframework`（静态库 + headers + `module.modulemap`，module 名 **`EdgeScopeCore`**），包含 arm64 真机和 arm64 模拟器两个 slice。
- Swift 侧用 `import EdgeScopeCore`。Core ML 后端用 Objective-C++ 实现，依赖的系统 framework：`CoreML`、`Accelerate`、`Foundation`。

### 2.3 Android
- QNN 运行时的 `.so`（`libQnnHtp.so`、`libQnnHtpV**Skel.so`、`libQnnSystem.so` 等）由后端的 CMake 安装到 `android/app/src/main/jniLibs/arm64-v8a/`，或者给出复制脚本 `scripts/stage_qnn_libs.sh`。
- `ADSP_LIBRARY_PATH` 等环境变量由 core 在 `qnn_htp` 初始化时自行设置（目录 = `nativeLibraryDir`，通过 `backend_options_json.native_lib_dir` 传入）。
- ABI 只支持 `arm64-v8a`。

## 3. 模型包格式

`model_dir/manifest.json`：

```json
{
  "name": "sam2.1_hiera_tiny",
  "format_version": 1,
  "image_size": 1024,
  "pixel_mean": [123.675, 116.28, 103.53],
  "pixel_std": [58.395, 57.12, 57.375],
  "mask_threshold": 0.0,
  "preprocess": { "mode": "resize", "interpolation": "bilinear" },
  "video": { "num_memory_frames": 7, "max_obj_pointers": 16 },
  "graphs": {
    "image_encoder":    { "coreml": "image_encoder.mlpackage",    "qnn": "image_encoder.{precision}.bin",    "cpu_ref": "image_encoder.onnx" },
    "mask_decoder":     { "coreml": "mask_decoder.mlpackage",     "qnn": "mask_decoder.{precision}.bin",     "cpu_ref": "mask_decoder.onnx" },
    "memory_attention": { "coreml": "memory_attention.mlpackage", "qnn": "memory_attention.{precision}.bin", "cpu_ref": "memory_attention.onnx" },
    "memory_encoder":   { "coreml": "memory_encoder.mlpackage",   "qnn": "memory_encoder.{precision}.bin",   "cpu_ref": "memory_encoder.onnx" }
  }
}
```

- 支持视频的模型包包含 4 个子图：`image_encoder`、`mask_decoder`（含 prompt encoder）、`memory_attention`、`memory_encoder`。SAM2 使用 Hiera + FPN；EfficientTAM（`"family": "efficienttam"`，由 `tools/export/export_efficienttam.py` 导出）使用单层 ViTDet，`high0` / `high1` 输出为占位张量，`image_size` 为 1024 或 512。ONNX 后端按子图声明的输入名称绑定，未使用的输入可由导出器省略。
- **只支持图片的模型族**（目前是 EfficientSAM，`tools/export/export_efficientsam.py` 导出）：manifest 里没有 `video` 段，也没有声明 `memory_*` 子图，只需要 `image_encoder` 和 `mask_decoder`，两个子图的输入输出名和形状与 SAM2 相同（多余的输出是占位）。core 只加载这两个子图；`edgescope_model_inspect_json` 返回 `supports_video: false`，缺少 memory 子图不算 problem；`edgescope_video_session_create` 返回 `EDGESCOPE_E_UNSUPPORTED`。只要 manifest 有 `video` 段或声明了任一 memory 子图，就按 SAM2 要求全部 4 个子图。可选字段 `family`（如 `"efficientsam"`，缺省 `"sam2"`）原样出现在 model / engine info 里，只用于显示。
- 前端只把目录路径传给 core。例外：前端可以读 manifest 判断是否只支持图片（规则同上），用来提前隐藏视频功能。
- **预处理方式 `preprocess`**（可选字段；缺省时等同于下面的默认值，因此旧的 v1 模型包无需修改）：
  - `mode`：
    - `"resize"`（**默认**，与 Meta 官方 `SAM2Transforms` 一致）：不保持宽高比，直接把整张图缩放成 `image_size × image_size`。点和框的坐标按 x、y 两个方向分别缩放；mask 的 logits 直接从 `image_size²` 缩放回原图的 W×H。
    - `"letterbox"`：保持宽高比，长边缩放到 `image_size`，图像贴左上角对齐，空白区域补 0（在 normalize 之后的数值空间里补 0）。坐标按同一个比例统一缩放；mask 先裁掉补边部分，再缩放回原图。
  - `interpolation`：`"bilinear"`（默认）。在 `resize` 模式下，必须与官方 `SAM2Transforms` 使用的 torchvision `Resize` 行为一致，包括 half-pixel 采样，以及缩小时是否 antialias 的默认行为；一致与否以官方 predictor 生成的 golden 为准。目前只定义了这一个取值。
  - 前端可以用 `backend_options_json` 里的 `"preprocess_mode"` 在运行时覆盖这个设置，方便做 A/B 对比。覆盖后的生效值写入 engine info 的 `preprocess` 字段和 trace metadata 的 `preprocess_mode` 键。
- **`mock` 后端例外**：`model_dir` 可以是空字符串，也可以是一个没有 manifest 的目录。此时 core 使用内置的合成配置（image_size 由实现决定，支持视频）。前端在没有模型的情况下靠这个跑通 UI 和计时链路。
- 模型放置位置：iOS 为 `Documents/models/<name>/`（开启 Files 共享，可从 Finder 拷入）以及 App bundle 内的 `Models/`；Android 为 `getExternalFilesDir("models")/<name>/`（可用 `adb push`）。

## 4. JSON：模型信息 / 引擎信息

`edgescope_model_inspect_json`：
```json
{ "name": "sam2.1_hiera_tiny", "family": "sam2", "image_size": 1024,
  "graphs": { "image_encoder": { "available_backends": ["coreml","cpu_ref"] }, "...": {} },
  "supports_video": true, "valid": true, "problems": [] }
```

`edgescope_engine_info_json`：上面所有字段，另加
```json
{ "backend": "qnn_htp", "precision": "int8", "profile_flags": 3,
  "load_ms": 812.4, "from_cache": true,
  "partition": {
    "image_encoder": { "total_ops": 812, "accelerated_ops": 790, "fallback_ops": 22,
                        "fallback_op_types": {"GridSample": 4, "Erf": 18} }
  } }
```
`partition` 的统计依据：Core ML 用 `MLComputePlan`；QNN 用 graph finalize 时各 op 落在哪个 backend / 是否被拆分出去。

后端 `gpu` 在 engine info 中额外包含 `gpu` 字段，在 last run 中额外包含 `placement` 字段，详见 [GPU.md](GPU.md) §4。

## 5. Profiling

### 5.1 Run 与 span

- 每次调用顶层 API 就产生一个 **run**，`run_id` 单调递增（引擎内唯一）。run kind 的取值：
  `engine.load`、`engine.reinit`、`engine.warmup`、`image.set`、`image.predict`、`video.frame`、`video.prompt`、`benchmark`。
- 每个 run 包含若干嵌套的 **span**。`STAGES` 级别的 span 名称**固定**如下（前端 UI 和工具脚本都按这些名字聚合）：

| span | 含义 | 出现在哪些 run |
|---|---|---|
| `preprocess` | 色彩转换、按 §3 `preprocess.mode` 缩放（resize / letterbox）、normalize、改布局 | image.set, video.frame |
| `io.h2d` / `io.d2h` | 拷贝到设备 / 从设备拷回（包括 QNN 的 ION/rpcmem、Core ML 的 MLMultiArray 封装） | 所有推理 |
| `image_encoder` | 图像编码器推理 | image.set, video.frame |
| `memory_attention` | 记忆注意力 | video.frame |
| `mask_decoder` | prompt encoder + mask decoder | image.predict, video.frame, video.prompt |
| `memory_encoder` | 记忆编码器 | video.frame, video.prompt |
| `memory_bank` | 记忆库的选择、拼接、淘汰（CPU 侧） | video.frame, video.prompt |
| `postprocess` | 把 logits 上采样到原图尺寸，再做阈值化 | 所有输出 mask 的 run |
| `load.read` / `load.compile` / `load.cache_write` | 读取模型 / 编译（mlmodelc、QNN context）/ 写缓存 | engine.load |
| `app.decode` / `app.render` / `app.total` | **前端**上报：图片/视频帧解码、mask 叠加渲染、端到端耗时 | 由前端通过 add_span 写入 |

- 后端可以在以上 span 下面再嵌套自己的子 span（比如 `image_encoder/execute`、`image_encoder/sync`），但顶层名称不能改。
- 打开 `SYNC`（只要开了 `STAGES` 就默认打开）后，每个 stage 结束前都必须等设备真正执行完。stage 时间必须是真实执行时间，不能只是提交时间。
- `OPS` 级别：op span 的 category 为 `op`，放在对应的 stage span 下面，`args` 包含 `{"op_type","op_name","unit":"HTP|GPU|CPU|ANE","graph"}`。如果某个后端拿不到真实的 per-op 耗时（例如 Core ML 只有估计值），要标 `"estimated": true`。
- `SYSTRACE`：每个 span 同时发出 `os_signpost`（subsystem `ai.edgescope`，category `pipeline` / `ops`）或者 `ATrace_beginSection/endSection`，名称与 span 名一致。

### 5.2 `edgescope_trace_last_run_json`

```json
{
  "run_id": 42,
  "kind": "image.predict",
  "start_ns": 123456789,
  "wall_ms": 18.7,
  "spans": [
    { "name": "mask_decoder", "depth": 0, "start_ns": 123456800, "dur_ms": 12.1, "args": {} },
    { "name": "mask_decoder/execute", "depth": 1, "start_ns": 123456900, "dur_ms": 11.0, "args": {} },
    { "name": "postprocess", "depth": 0, "start_ns": 123469000, "dur_ms": 4.3, "args": {} }
  ],
  "ops_top": [ { "op_type": "MatMul", "op_name": "...", "graph": "mask_decoder", "unit": "HTP", "dur_ms": 1.2 } ],
  "memory": { "peak_rss_mb": 512.0 }
}
```
- `spans` 只包含 category 为 `stage` 的 span，按开始时间排序。
- `ops_top` 只给耗时最高的 20 个 op；没开 `OPS` 时为空数组。
- `memory` 只在开了 `MEMORY` 时出现。

### 5.3 导出格式

- `EDGESCOPE_TRACE_CHROME_JSON`：Chrome Trace Event 格式（`{"traceEvents":[...],"metadata":{...}}`），用 `ph:"X"` 完整事件表示 span，`ts`/`dur` 的单位是微秒（浮点数），`pid` 固定为 1，`tid` 为真实线程 id，`cat` 为 `stage` / `op` / `app`，`args.run_id` 必填。可以直接拖进 ui.perfetto.dev 查看。
- `EDGESCOPE_TRACE_SUMMARY_JSON`：
```json
{ "metadata": {},
  "by_kind": { "image.predict": { "n": 20,
     "stages": { "mask_decoder": { "n":20,"mean_ms":0,"p50_ms":0,"p90_ms":0,"p99_ms":0,"min_ms":0,"max_ms":0,"std_ms":0 } },
     "wall": { "...": "同样的统计字段" } } },
  "ops": [ { "graph":"image_encoder","op_type":"Softmax","op_name":"...","unit":"HTP","n":20,"mean_ms":0,"p50_ms":0,"total_ms":0 } ] }
```
- 统计口径：p50/p90/p99 用线性插值分位数；`std` 是总体标准差。
- trace 缓冲区默认最多保留 10,000 个 run，超出后丢弃最旧的，并在 metadata 中记录 `"dropped_runs"`。

### 5.4 metadata 约定键（前端负责填）

`device_model`、`soc`、`os`、`os_version`、`app_version`、`thermal_state`（iOS：`nominal|fair|serious|critical`；Android：`none|light|moderate|severe|critical|emergency|shutdown`）、`low_power_mode`、`battery_level`。
core 会自动补上：`api_version`、`git`、`backend`、`precision`、`model_name`、`profile_flags`、`preprocess_mode`。

## 6. 无界面 Benchmark

### 6.1 配置（`edgescope_benchmark_run` 的 config_json）

```jsonc
// 注释仅用于说明，实际配置是标准 JSON
{
  "scenario": "image",                 // "image" | "video"
  "image_path": "/abs/path/img.jpg",   // scenario=image
  "frames_dir": "/abs/dir",            // scenario=video：按文件名排序的 jpg/png 序列
  "max_frames": 120,
  "prompts": [ { "frame": 0, "obj_id": 1, "points": [[512, 380, 1]], "box": null, "multimask": false } ],
  "warmup": 3,
  "iterations": 20,                    // image：每轮 = set + 所有 prompt 的 predict；video：每轮 = 整段序列
  "cooldown_ms": 0,                    // 两轮之间休眠，用于控制温度
  "trace_path": "/abs/out/trace.json", // 可选
  "summary_path": "/abs/out/summary.json"  // 可选
}
```
- core 自己负责解码图片（使用 stb_image 一类的库，并处理 EXIF 方向）。解码耗时记为 span `bench.decode`，不计入 stage 统计。

### 6.2 前端如何触发

- iOS：启动参数 `-edgescopeBenchmark /path/config.json`，可以加 `-edgescopeModel <dir>`、`-edgescopeBackend coreml`。运行后把报告写到 `Documents/reports/<timestamp>/` 并退出。
  调用方式：`xcrun devicectl device process launch --device <id> <bundle> -- -edgescopeBenchmark ...`
- Android：`adb shell am start -n ai.edgescope.app/.MainActivity --es benchmark_config /sdcard/Android/data/ai.edgescope.app/files/bench.json --es model <dir> --es backend qnn_htp`。运行后把报告写到 `files/reports/<timestamp>/` 并 `finish()`。
- 报告 = `edgescope_benchmark_run` 返回的 JSON，前端会额外加上 `"thermal_before"` 和 `"thermal_after"`。

### 6.3 报告 schema

报告是 §5.3 SUMMARY schema 的**超集**（`metadata`、`by_kind`、`ops` 三个字段保持不变，前端直接复用 SUMMARY 的渲染逻辑），另外增加：
```json
{ "config": { "...": "原样回显输入配置" },
  "load_ms": 812.4,
  "first_iteration": { "image.set": { "image_encoder": 95.1, "wall": 120.3 } },
  "iterations_completed": 20 }
```
- `first_iteration` 记录 warmup 之前第一轮的各 stage 耗时（冷启动），**不计入** `by_kind` 的统计。
- `by_kind` 只统计 warmup 之后的正式迭代。

## 7. 错误语义要点

- 在 `edgescope_image_set` 之前调用 `edgescope_image_predict` 返回 `EDGESCOPE_E_BAD_STATE`。
- prompt 既没有点也没有框，返回 `EDGESCOPE_E_INVALID_ARG`；坐标超出图像范围时 **clamp**，不报错。
- 视频会话中途改变帧尺寸，返回 `EDGESCOPE_E_INVALID_ARG`。
- `obj_id` 不存在时 remove 返回 `EDGESCOPE_E_NOT_FOUND`；对象数超过 `max_objects` 时返回 `EDGESCOPE_E_UNSUPPORTED`。
- 请求的后端不可用时返回 `EDGESCOPE_E_UNSUPPORTED`，`last_error` 写明原因（比如 "QNN SDK not linked" 或 "HTP arch v73 required"）。
- 任何后端异常都必须在 C ABI 边界捕获，转成 `EDGESCOPE_E_BACKEND`，并写入 `last_error`。

## 8. 测试要求（后端）

1. **契约测试**（`mock` 后端，宿主机上跑，CI 必须通过）：覆盖每个 API 的正常路径和第 7 节列出的每种错误；`struct_size` 前后向兼容；字符串和 mask 的所有权（在 ASan/UBSan 下跑）；JSON 输出按第 4、5、6 节的 schema 校验；run_id 单调；span 名称在固定集合内；span 时间严格嵌套。
2. **计时正确性测试**：用一个会 sleep 已知时长的假 stage，校验 stage 时长误差 < 0.5ms，并且父 span 不短于子 span 之和；Chrome trace 能被 JSON 解析，`ts` 单调。
3. **数值测试**（`cpu_ref` / `coreml`；没有模型权重时自动 skip）：和 PyTorch 参考输出比对。参考输出由 `tools/export/make_golden.py` 生成，存成 `.npz`。判定标准：mask IoU ≥ 0.98，embedding 余弦相似度 ≥ 0.999（fp16 时放宽到 0.995）。视频场景要连续跑 ≥ 30 帧，逐帧 IoU ≥ 0.95。
4. **设备测试**（qnn_htp / coreml）：提供脚本 `scripts/run_device_tests.sh`，可以在接上的真机上跑 gtest 二进制，或者跑 benchmark。
