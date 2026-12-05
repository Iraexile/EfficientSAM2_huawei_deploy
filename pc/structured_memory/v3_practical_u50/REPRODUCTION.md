# V3-MVP05 Practical U50 复现说明

基准 Commit：`c4ba1812ed05a2696928d85aa23aea9ad567f49e`。本轮只包含 Phase A/B；所有新增代码与证据位于 `pc/structured_memory/v3_practical_u50/`。大型 Trace、ONNX/MS 模型、输入 Tensor、预测 PNG 和原始设备日志只保存在本地，Git 中发布其完整 SHA-256、Shape、统计和可提交的原始计时 CSV。

## 1. 环境与固定协议

- 模型与导出：`pc/.venv/Scripts/python.exe`，真实 EfficientSAM2 权重；FP32，禁用 TF32。
- ONNX 数值复核：ONNX Runtime `CPUExecutionProvider`，`atol=rtol=1e-4`。
- MindSpore Lite：WSL Ubuntu 中 2.11.0 Linux x64 converter；真机使用签名应用内的 MindSpore Lite CPU NDK、FP32、4 线程。
- 真机：HUAWEI Mate 80，唯一 USB HDC 目标。温度与 CPU 频率节点 Permission denied，均报告 NOT AVAILABLE，不声称锁频。
- 冻结协议：`configs/protocol.json`；SHA-256 为 `fa8ecdb3042bad9e4961430ca3b79e0a842fb3351d1df28bffaaab7a179739ff`。

## 2. Block/Token/RoPE 契约

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/block_contract.py
```

新实现直接导入 `v3_layer_sensitivity/src/block_selection.py::indices_from_blocks()`。256 个空间 4×4 Block 恰好覆盖 4,096 个 Token；原始 RoPE 坐标、history/recent/pointer 尾部语义及反查均须 PASS。历史 Track B 的替代映射及合法结论范围见 `TRACK_B_ERRATA.md`，历史结果不被静默覆盖。

## 3. 真实因果 Trace

DAVIS 根目录需包含 `JPEGImages/480p` 与 `Annotations/480p`。每个 Case 均从首帧 GT 初始化运行完整 U50-O1 视频，后续 GT 不可读；目标帧的真实候选状态、逐层 Tensor 和参考输出在采集后立即回读校验。

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/capture_trace.py --davis-root <DAVIS_ROOT> --case development_dogagility_f07_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/capture_trace.py --davis-root <DAVIS_ROOT> --case bike_f07_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/capture_trace.py --davis-root <DAVIS_ROOT> --case blackswan_f25_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/capture_trace.py --davis-root <DAVIS_ROOT> --case dogsjump_f33_o2
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/capture_trace.py --davis-root <DAVIS_ROOT> --case cows_f52_o0
```

每个 Case 发布 105 个真实 Tensor 文件的 Manifest。`development_dogagility_f07_o0` 仅用于 Train 开发 smoke；四个正式硬件 Case 独立统计。

## 4. 原始 Runtime→图→ONNX Runtime→MS 转换

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_replay.py --case development_dogagility_f07_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_replay.py --case bike_f07_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_replay.py --case blackswan_f25_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_replay.py --case dogsjump_f33_o2
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_replay.py --case cows_f52_o0

pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_onnx_replay.py --cases development_dogagility_f07_o0,bike_f07_o0,blackswan_f25_o0,dogsjump_f33_o2,cows_f52_o0

wsl.exe -d Ubuntu -- bash -lc "bash /mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50/src/convert_replay_wsl.sh"
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/manifest_models.py
```

A0/A2/A3 使用同一真实 post-SMR E0 输入；A1 使用对应紧凑条件 Token 和完全相同尾部。所有 U50 四层输出实际串行传递。A3 的四个源图 int64 `[128]` IDs 是运行时输入；MindSpore Lite converter 将其暴露为 int32 `[128]`、512 字节。探针完整读取 1024 字节源 int64，先检查 128 个唯一 ID 及 `[0,255]` 范围，再逐元素显式窄化到运行时 int32，并记录 source/runtime dtype；不得把 512 字节设备缓冲区直接当作源 int64 文件的前半段读取。备用 IDs 来自下一层真实 O1 集合并循环移位。A2 保留常量 Token 排序；A3 同步按动态 Block 顺序 Gather K/V 和原始 RoPE IDs，中间对拍时仅将比较视图规范化排序，正式图不增加 TopK。转换成功不代替真机数值验收。

## 5. Mate 80 smoke 与 ABBA

### 5.1 签名应用

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/app_adapter.py
powershell.exe -NoProfile -Command "& 'C:\Users\hp\EfficientSAM2\experiments\build_diag_hap.bat'"
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" install -r entry/build/default/outputs/default/entry-default-signed.hap
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" rport tcp:8719 tcp:8719
python pc/structured_memory/v3_practical_u50/src/cpu_device_server.py
```

服务保持运行，在另一终端执行下列任务。手机须已解锁且屏幕亮起。MVP05 使用独立 `Mvp05CpuAbility`、端口 8719 和设备缓存 `v3-mvp05-u50-cpu-a3-blockmajor-v3`，不复用旧 Track B 模型缓存。

### 5.2 数值 smoke

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_cpu_queue.py --smoke --tag final --cases bike_f07_o0/A0,bike_f07_o0/A1,bike_f07_o0/A2,bike_f07_o0/A3,blackswan_f25_o0/A0,blackswan_f25_o0/A1,blackswan_f25_o0/A2,blackswan_f25_o0/A3,dogsjump_f33_o2/A0,dogsjump_f33_o2/A1,dogsjump_f33_o2/A2,dogsjump_f33_o2/A3,cows_f52_o0/A0,cows_f52_o0/A1,cows_f52_o0/A2,cows_f52_o0/A3
```

所有输出须满足 `atol=rtol=1e-4`、无非有限值。A3 在同一个已 Build 模型上执行未计时 primary→alternate→primary：两种 IDs 均须匹配各自原始 Runtime 参考、输出必须不同，恢复主 IDs 后再次通过。正式样本只使用 primary IDs，Build、输入加载和动态预检均不计入 `ModelPredict` 样本。

### 5.3 四组配对、三轮 ABBA

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_all_pairs.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/analyze_phase_a.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/audit_device.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/write_phase_a_report.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_phase_a.py
```

每个 Case 分别执行 A0/A1、A0/A2、A0/A3、A2/A3；每轮 A/B/B/A，每作业 2 warmup + 10 formal，共 3 轮。统计脚本要求 192 个正式作业全部存在且通过，发布 `results/abba/raw_samples.csv` 中全部 warmup/formal 样本，以及 Mean/P50/P90/P99/SD、Build、冷 Predict、逐轮预算和设备证据哈希。

`T_available=T_E0-T_A3`，`T_budget_10=0.9*T_E0-T_A3`。主统计使用每轮两个作业合并后的 formal Mean；另列 Median 敏感性，不事后替换主统计。A2/A3 差值只表示本导出图的运行时索引管理开销，不包含尚未实现的在线 Selector。

### 5.4 恢复入口

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/app_adapter.py --restore
```

恢复脚本逐文件核对备份 SHA-256；其他既有脏文件不得清理、恢复或暂存。

## 6. 证据范围

Phase A 只证明固定 Shape 的真实四层结构化重放及其 CPU 延迟，不等同完整在线系统收益。共同 history SMR 成本不在 A0–A3 差异内；A2/A3 也不含真实在线评分、选择、主机到设备传输或异步机制。内部 Padding、每个内部算子的实际精度和放置无法由当前 NDK 探针完全观察，不作超出接口证据的声明。早期采集/导出失败保留在 `results/failures/`，只有最终重新通过的证据才作为有效结果。


## 7. Phase B：纯 O1 与 Sampled O1

Phase B 仅使用 O1/S256/S64、U50 `[128,128,128,128]` 和原始 4×4 Block/RoPE/Top-K SMR 语义。评分没有 O2、Value Ablation、PV 或完整 Attention 输出；诊断额外计算不进入正式成本。DAVIS 根目录为 `pc/outputs/davis2017/DAVIS`。

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_sampled_o1.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_legacy_o1_smoke.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_closed_loop.py --davis-root pc/outputs/davis2017/DAVIS --subset train
python pc/structured_memory/v3_practical_u50/src/evaluate_phase_b.py --davis-root pc/outputs/davis2017/DAVIS --subset train
python pc/structured_memory/v3_practical_u50/src/analyze_phase_b.py --subset train
```

24 个冻结 Case 的 O1 Score 和 Top-128 IDs 全部与历史实现逐位一致。dog-agility F0–F7 新旧 O1 的 Mask/Logits/Memory/FIFO 与 recent 契约全部通过。Train 冻结候选：`U50-S64`。

仅冻结候选可进入 Val；执行器会拒绝其他采样配置：

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_closed_loop.py --davis-root pc/outputs/davis2017/DAVIS --subset val --configs E0,U50-O1,U50-S64
python pc/structured_memory/v3_practical_u50/src/evaluate_phase_b.py --davis-root pc/outputs/davis2017/DAVIS --subset val --configs E0,U50-O1,U50-S64
python pc/structured_memory/v3_practical_u50/src/analyze_phase_b.py --subset val
```

Val 使用同适配器重跑 E0/O1/U50-S64 全 30 视频、61 对象，筛选结果为 `PASS`。Bootstrap 为视频级 10,000 次、seed=20261205。

```bash
python pc/structured_memory/v3_practical_u50/src/write_phase_b_report.py
python pc/structured_memory/v3_practical_u50/src/validate_phase_b.py
```

Train 官方评价通过独立的六视频 `train.txt` 限制范围，官方 evaluator 源码不变；Windows 仅沿用帧 ID 路径兼容适配。预测 PNG、闭环大 Tensor 和评价工作区只保留在本地；提交包含脚本、协议、报告及可提交的 CSV/JSON 证据。所有质量数值来自同一 MVP05 适配器，不与旧适配器结果无条件混报。


## 8. Phase B.1：在线 Selector 成本与性能波动诊断

冻结协议为 `configs/b1_protocol.json`，基准 Commit `0da23b3c886de4014e0b6e1ada7734b9c429d5b4`。四个正式 Case、四层、S64、Top-128、FP32、CPU 4 线程及 `atol=rtol=1e-4` 均不得中途修改。Phase A FAIL 保持不变，本阶段不进入完整 Phase C。

### 8.1 导出、ORT 对拍与 MS 转换

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_b1.py
wsl.exe -d Ubuntu -- bash -lc "bash /mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50/src/convert_b1_wsl.sh"
```

每个 Case／层包含 14 个图，共 224 个。`results/b1/export_manifest.json` 记录输入 Shape、ONNX SHA-256、ORT 检查、S64 IDs 哈希及动态输入 alternate 检查。大型模型和 Tensor 不提交，只保留 Manifest 与可提交原始计时证据。

### 8.2 签名应用、队列与正式测量

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/app_adapter.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/b1_app_adapter.py
powershell.exe -NoProfile -Command "& 'C:\Users\hp\EfficientSAM2\experiments\build_diag_hap.bat'"
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" install -r entry/build/default/outputs/default/entry-default-signed.hap
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" rport tcp:8720 tcp:8720
python pc/structured_memory/v3_practical_u50/src/prepare_b1_memory.py
python pc/structured_memory/v3_practical_u50/src/prepare_b1_queue.py --resume --no-memory
python pc/structured_memory/v3_practical_u50/src/b1_device_server.py
```

服务保持运行，手机解锁且 B.1 Ability 位于前台，在另一终端执行：

```bash
python pc/structured_memory/v3_practical_u50/src/run_b1_device.py 7200
```

断点恢复先确认 `hdc fport ls` 中 8720 反向映射存在，再执行 `prepare_b1_queue.py --resume --no-memory`。只有设备端已不再执行时才重启 Ability；若仅是主机等待进程退出而手机仍运行，使用 `run_b1_device.py 7200 --attach`，不得重复启动测量。已完成探针不覆盖，未完成套件重跑，失败界面与原始错误保存在 `results/failures/`。

轻量算子每作业 2 warmup＋20 formal；P0/P1 与 A0/A3 为 3 轮 ABBA、每作业 2 warmup＋10 formal。所有 warmup/formal 均保留。组合 Selector 与 P0/P1 是完整图实测，不以独立算子耗时相加替代。

### 8.3 独立新进程 P0/P1 内存对照

含 PID 证据的 HAP 构建并安装后，执行：

```bash
python pc/structured_memory/v3_practical_u50/src/run_b1_memory_pairs.py
```

32 个单变体套件分别 force-stop／start；每份探针必须恰好一个 PID，同层 P0/P1 PID 必须不同。延迟使用同进程 ABBA 的 `p01_*`，VmHWM 只使用这些独立新进程，避免高水位相互污染。

### 8.4 分析、报告与严格验收

```bash
python pc/structured_memory/v3_practical_u50/src/analyze_b1_variability.py
python pc/structured_memory/v3_practical_u50/src/analyze_b1.py
python pc/structured_memory/v3_practical_u50/src/analyze_b1_environment.py
python pc/structured_memory/v3_practical_u50/src/validate_b1.py
python pc/structured_memory/v3_practical_u50/src/write_b1_reports.py
```

严格验收要求 74 个套件：4 smoke、16 kernels、16 P0/P1 ABBA、32 独立进程内存、4 同进程 A0/A3、旧模块与 Memory Management。输出三份核心报告：

- `MVP05_B1_CPU_INFERENCE_COST_BREAKDOWN.md`
- `MVP05_B1_S64_INDIVIDUAL_KERNEL_LATENCY_BREAKDOWN.md`
- `MVP05_B1_PERFORMANCE_VARIABILITY_SELECTOR_BUDGET.md`

P0/P1 逻辑字节仅是增量图张量读写边界，不是 DRAM 流量。四层在线开销算术合计只作预算诊断，不是串行在线闭环或 E2E 实测。温度、loadavg 与 `/proc/stat` 不可读时如实标记；应用可见的瞬时 CPU 频率不构成锁频证据。

### 8.5 恢复应用入口

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/b1_app_adapter.py --restore
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/app_adapter.py --restore
```


### 8.6 本轮执行异常与最终验收

- 正式队列曾在 20/38 时因应用退到后台且 8720 USB 反向映射丢失而停止。保留全部完成结果后，仅续跑剩余 18 个套件；不含个人信息的诊断见 `results/failures/b1_stall_diagnostic.json`。
- `modules_legacy` 首次因旧资产 `in_*.bin` 未被打包而在 Predict 前退出，未接受任何计时。失败探针保存在 `results/failures/modules_legacy_attempt1/`；打包规则修正后单套重测通过。
- Memory Management 首版探针缺少非有限值计数。补充 `nonfinite` 检查后单套重测，帧 1/4/7/17 的 Memory／Position 均零违规、零非有限值；旧证据保存在 `results/failures/memory_management_incomplete_nonfinite_attempt1/`。
- 最终严格验收为 PASS：74 个套件、148 份原始证据 SHA 记录、7,604 条 warmup/formal 样本。汇总样本见 `results/b1/device_raw_samples.csv`，验收状态见 `results/b1/strict_validation.json`。没有过滤不利样本，Phase A FAIL 不变，未进入完整 Phase C。
