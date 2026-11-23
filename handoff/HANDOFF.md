# Efficient-SAM2 端侧部署项目交接文档

交接日期：2026-11-23
设备：HUAWEI Mate 80（VYG-AL00，麒麟 9020，HarmonyOS 7.0.0.111 / API 26）
PC：Windows 11 + RTX 5070 Ti Laptop（驱动 621.24）+ WSL2

> 本文档面向接手后续 GPU/NPU 部署与性能优化工作的协作者（人或 AI）。
> 所有路径均为绝对路径；未特别说明的均在 `C:\Users\hp\EfficientSAM2`（下称 `<ROOT>`）内。
> 原始工程未被移动或修改；签名密钥等敏感文件**不包含**在任何交接副本中（见 §8）。

---

## 1. DevEco Studio 工程位置

工程根目录就是仓库根目录（两者合一）：

- **工程根**：`C:\Users\hp\EfficientSAM2`
- 应用模块：`C:\Users\hp\EfficientSAM2\entry\`
- C++ 原生代码：`C:\Users\hp\EfficientSAM2\entry\src\main\cpp\`
  - `mslite_runner.h` / `mslite_runner.cpp` — MindSpore Lite 推理封装（CPU/GPU/NNRT/KirinNPU 四设备后端、71 例对拍、NPU 探针）
  - `pipeline.cpp`（同目录，经 `pipeline.h`）— 21 图整机流水线 + 记忆库胶水逻辑
  - `napi_init.cpp` — NAPI 桥（`runAllCases` / `runPipeline` / `runNnrtProbe`，第 5 参数为 device：cpu/nnrt/nnrt16/knpu/gpu）
  - `CMakeLists.txt` — 原生构建脚本（链接系统 `libmindspore_lite_ndk.so`）
- UI：`C:\Users\hp\EfficientSAM2\entry\src\main\ets\pages\Index.ets`（含数据同步、CPU/NPU/GPU 对拍与 18 帧流水线按钮）
- 类型声明：`C:\Users\hp\EfficientSAM2\entry\src\main\cpp\types\` 及 ets 侧 `Index.d.ts`
- 构建配置：`C:\Users\hp\EfficientSAM2\build-profile.json5`、`oh-package.json5`、`hvigorfile.ts`、`AppScope\app.json5`

## 2. 代码 / 模型 / 数据 / 日志全清单

### 在 DevEco 工程内（`<ROOT>` 下）

| 内容 | 路径 | 规模 |
|---|---|---|
| SAM2.1 Tiny 官方权重（156 MB） | `<ROOT>\pc\checkpoints\sam2.1_hiera_tiny.pt` | 149 MB |
| 21 个 `.ms` 计算图 + 常量 bin/npy | `<ROOT>\pc\outputs\ms\`（25 个 .ms：image_encoder、memattn_k01~k15 + steady、samheads_cond/track、memenc_binarize/sigmoid、enc_cut_*、tinyconv） | 3.6 GB |
| 全部 ONNX（21 正式 + fix/折叠/探针变体） | `<ROOT>\pc\outputs\onnx\`（35 个） | 2.4 GB |
| PC Golden 标准答案（fp32，18 帧 72 npz） | `<ROOT>\pc\golden\` | 3.2 GB |
| 设备测试用例（71 例 case.txt + bin，含 manifest） | `<ROOT>\pc\device_vectors\` | 3.2 GB |
| 手机回传结果（CPU/NPU/GPU 对拍报告） | `<ROOT>\pc\device_results\`（report.txt、report_npu.txt、report_gpu.txt、pipeline_report*.txt、probe_npu.txt 等） | 2.5 MB |
| 全部实验脚本 | `<ROOT>\pc\scripts\`（见 §6 常用脚本） | — |
| 过程日志（全部排障与决策记录，必读） | `<ROOT>\pc\WORKLOG.md` | — |
| 算子支持度报告 | `<ROOT>\pc\docs\mslite_support_report.md` | — |
| PC GPU 计时数据 | `<ROOT>\pc\outputs\gpu_bench.json` | — |
| 报告图表与数据 | `<ROOT>\pc\report_assets\`（6 图 + cases.json/frames.json） | — |
| 实验报告（Word/Markdown） | `<ROOT>\实验报告-EfficientSAM2端侧部署-v2.docx`、`...\实验报告-EfficientSAM2端侧部署.md` | — |
| 项目简报 | `<ROOT>\项目简报-EfficientSAM2端侧部署.md` | — |
| MindSpore Lite 2.11.0 Windows 工具包 | `<ROOT>\pc\tools\mindspore-lite-2.11.0-win-x64\` | 327 MB |
| 交接目录（本次整理） | `<ROOT>\handoff\` | 见 §9 |

### 在 DevEco 工程外的文件

| 内容 | 位置 | 说明 |
|---|---|---|
| DevEco Studio 本体 | `D:\DevEco Studio\` | 含 SDK、node、hvigor |
| HarmonyOS SDK | `D:\DevEco Studio\sdk\default\`（`hms` + `openharmony`） | API 26；NDK 头文件在 `openharmony\native\sysroot\usr\include\mindspore\` |
| **签名材料（敏感，勿外发）** | `C:\Users\hp\.ohos\config\default_EfficientSAM2_*.p12/.cer/.p7b` | DevEco 自动生成的调试签名；新机器上重新生成即可 |
| WSL 内 MSLite Linux 转换器 | WSL2 用户目录 `~/mslite/mindspore-lite-2.11.0-linux-x64` | 21 图转 .ms 用它，不在 Windows 盘 |
| 显卡驱动安装包 | `<ROOT>\driver-621.24-notebook-win11.exe`（1 GB，可删） | 与本项目算法无关 |

## 3. 版本与环境

- DevEco Studio：Windows 版，安装于 `D:\DevEco Studio`（自带 node v24.14.1、hvigor、BiSheng clang 15.0.4、cmake 3.28.2）
- HarmonyOS SDK：`modelVersion 26.0.0`，`targetSdkVersion 26.0.0`，`compatibleSdkVersion 6.1.1(24)`；手机系统 HarmonyOS 7.0.0.111
- MindSpore Lite：2.11.0（转换器 Linux 版在 WSL，benchmark 工具 Win 版在 `pc\tools`）；**手机端运行时用系统 NDK `libmindspore_lite_ndk.so`，不随包携带**
- PyTorch 2.11.0+cu128（`pc\.venv`）；onnxruntime-gpu 1.22.0（CUDA 12 配套；1.32 要 CUDA 13，不能用）
- CANN/HiAI：未直接使用（NPU 走系统 NNRT 接口）；ncnn/MNN：未使用
- 构建所需环境变量：
  ```bash
  export DEVECO_SDK_HOME="D:\DevEco Studio\sdk"
  export PATH="/d/DevEco Studio/jbr/bin:/d/DevEco Studio/tools/node:/d/DevEco Studio/tools/hvigor/bin:$PATH"
  export PATH="$PATH:/d/DevEco Studio/sdk/default/openharmony/toolchains"   # hdc
  export MSYS2_ARG_CONV_EXCL='*'   # git-bash 下跑 hdc 必须
  ```
- PC GPU 计时需：`PATH` 前置 `pc\.venv\Lib\site-packages\torch\lib`（提供 cublasLt64_12.dll / cudnn64_9.dll）
- 已知系统坑：Windows Smart App Control 会拦截 BiSheng clang++ 和未签名 python（当前已关闭）；本机 NVML 损坏（nvidia-smi 不可用，但 CUDA 正常，GPU 利用率看任务管理器）

## 4. 三条硬件路线现状

### CPU（✅ 完成，基线已封盘）
- 21 图全部跑通，71 例对拍全部数值正确（13 例超 1e-4 门限为平台固有浮点差，余弦相似度 1.0）
- 18 帧整机流水线端侧复现成功；基线：首帧 ~4.2 s，跟踪帧 ~10.6–11.2 s（fp32/4 线程）
- 瓶颈：memattn 占 63%，0.25 s/千条记忆，窗口封顶 7 帧（num_maskmem=7 是配置默认值非硬上限）

### NPU / NNRT（❌ 实测排除）
- 设备枚举成功（`NPU_ohos.boot.hardware.kirin9020_v2_0`、`HIAI_F`），但 image_encoder / 全部 memattn / samheads / enc_cut_blk0 全部 BUILD-FAIL(status=-1)
- 算子级探测：MatMul、Conv、Reshape 支持；**Transpose、Softmax、LayerNorm、Split 不支持**
- 静态折叠实验（167→30 算子、输出逐位一致）证明失败根源是算子白名单而非图复杂度
- MindSpore Lite 不做 CPU 回落，整图失败；仅 4 个纯卷积小图可跑（tinyconv 实测 2.6~6.2 ms）
- 数据：`pc\device_results\probe_npu.txt`、`report_npu.txt`、`pc\outputs\onnx_opprobe\`、`ms_opprobe\`、`pc\scripts\fold_static.py`、`gen_opprobe.py`

### GPU（❌ 手机端排除；✅ PC 端已测）
- 手机：`OH_AI_DEVICETYPE_GPU` 枚举存在，但 71 例（含纯卷积）全部构建失败 status=-2 —— 系统 MSLite 未编译 GPU 后端。数据：`pc\device_results\report_gpu.txt`
- PC（RTX 5070 Ti / onnxruntime-gpu 1.22.0）：71 例全过；enc 46.7 ms、memattn 稳态 50.2 ms、memenc 2.7 ms、samheads 5.1 ms，整机约 105 ms/帧（≈9.5 fps）。数据：`pc\outputs\gpu_bench.json`、`pc\scripts\gpu_bench.py`

**结论：麒麟 9020 上唯一可用路线是 CPU；加速杠杆在算法侧（结构化记忆），NPU/GPU 均指望不上。**
后续若重试 NPU，唯一理论出口是绕过 MSLite 直接调 NNRT 原生 C API 并为缺失算子自研实现（工程量大）。

## 5. 复现步骤

### 5.1 构建 HAP
```bash
cd /c/Users/hp/EfficientSAM2
export DEVECO_SDK_HOME="D:\DevEco Studio\sdk"
export PATH="/d/DevEco Studio/jbr/bin:/d/DevEco Studio/tools/node:/d/DevEco Studio/tools/hvigor/bin:$PATH"
hvigorw assembleHap --mode module -p product=default --no-daemon
# 产物：entry\build\default\outputs\default\entry-default-signed.hap
```

### 5.2 装机
```bash
export PATH="$PATH:/d/DevEco Studio/sdk/default/openharmony/toolchains"
export MSYS2_ARG_CONV_EXCL='*'
hdc list targets
hdc install -r "C:\Users\hp\EfficientSAM2\entry\build\default\outputs\default\entry-default-signed.hap"
```

### 5.3 真机测试（数据同步 → 跑 → 自动回传）
```bash
# PC 端先起同步服务器（app 会自动从 192.168.3.6:8710 拉模型与用例）
cd /c/Users/hp/EfficientSAM2/pc && ./.venv/Scripts/python.exe scripts/sync_server.py 8710
# 手机与 PC 需在同一局域网；若 IP 变了，改 Index.ets 顶部 PC_BASE_UI
```
然后在手机 app「Efficient-SAM2 端侧对拍」上点按钮：
- `同步数据 + 冒烟测试` → smoke.txt
- `全部 43 例对拍` / `全部对拍（NPU）` / `全部对拍（GPU）` → report*.txt
- `全流水线 18 帧` / `（NPU）` → pipeline_report*.txt
- `NPU 探针（tinyconv 遍历配置）` → probe_npu.txt

结果自动回传到 `pc\device_results\`（app 内 uploadResult 通过 HTTP PUT）。

### 5.4 PC 侧常用脚本（`pc\scripts\`，均在 `pc\.venv` 或 managed Python 下运行）
| 脚本 | 作用 |
|---|---|
| `export_onnx.py` → `prepare_mslite.py` | PyTorch → 21 个 ONNX → MSLite 适配 |
| `convert_all_wsl.sh`（WSL 内跑） | ONNX → .ms（转换器 `~/mslite/mindspore-lite-2.11.0-linux-x64`） |
| `parity_check.py` / `parity_check_mslite.py` | PyTorch↔ONNX、ONNX↔MS 对拍 |
| `capture_golden18.py` / `export_device_vectors.py` | 生成 golden 与 71 例设备用例 |
| `glue_dryrun.py` | 流水线胶水逻辑 PC 空转验证（17/17 逐位） |
| `gpu_bench.py` | PC GPU 逐图计时（需 PATH 前置 torch\lib，见 §3） |
| `make_report_charts.py` / `make_report_docx.js` | 报告图表 / Word 报告再生成 |
| `sync_server.py 8710` | 真机数据同步服务器 |

### 5.5 报告再生成
```bash
# 图表
python pc/scripts/make_report_charts.py   # 需 matplotlib（managed Python）
# Word
python .../kimi-word/scripts/docx.py build pc/scripts/make_report_docx.js 实验报告-EfficientSAM2端侧部署-v2.docx
```

## 6. 给接手者的优先阅读顺序

1. 本文档 → 2. `pc\WORKLOG.md`（全部排障史）→ 3. `实验报告-...-v2.docx`（结论与数据）
→ 4. `entry\src\main\cpp\mslite_runner.cpp` + `pipeline.cpp` → 5. 按 §4 决定下一步

## 7. 敏感信息说明

- `build-profile.json5` 内含调试签名的 keyPassword/storePassword 密文，签名材料在 `C:\Users\hp\.ohos\`（未复制进交接目录）。新环境直接在 DevEco 里重新自动生成调试签名即可，无需迁移。
- 交接目录不含任何密钥、证书、密码。

## 8. 交接目录内容（`<ROOT>\handoff\`）

为便于打包外发，`handoff\` 收录了全部小型关键文件的**副本**（原件未动）：
- `HANDOFF.md`（本文）、`WORKLOG.md`、实验报告（md + docx）、项目简报
- `scripts\`（全部实验脚本）、`docs\`（算子支持度报告）
- `device_results\`（全部真机回传报告）、`report_assets\`（图表）
- `outputs\gpu_bench.json`
- 大型文件（.ms 3.6 GB / ONNX 2.4 GB / golden 3.2 GB / device_vectors 3.2 GB / 权重 149 MB / 工具包 327 MB）**未复制**，仍在 §2 原始路径；如需打包请直接从原路径取，避免重复占用磁盘。
