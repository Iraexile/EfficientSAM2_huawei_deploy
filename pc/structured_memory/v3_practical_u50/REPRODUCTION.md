# V3-MVP05 Practical U50 复现说明

初始基准 Commit：`c4ba1812ed05a2696928d85aa23aea9ad567f49e`。本目录依次包含 Phase A/B、Phase B.1 与 Phase C；各阶段基准以对应冻结协议为准。所有新增代码与证据位于 `pc/structured_memory/v3_practical_u50/`。大型 Trace、ONNX/MS 模型、输入 Tensor、预测 PNG 和原始设备日志只保存在本地，Git 中发布其完整 SHA-256、Shape、统计和可提交的原始计时 CSV。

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


## 9. Phase C：完整在线 U50-S64-P1

冻结协议为 `configs/phase_c_protocol.json`，基准 Commit `0dae1f9e59146cc0d69189a4b235762081fbc1d1`。C0/C1/C2 分别表示 E0、在线 P0 和在线 P1；四层真实串行，当前层输出直接送入下一层，在线 IDs 为图内输出。历史 Phase A FAIL 不变，主判据为 C2 相对 C0 的可重复正向净收益，10% 只作为独立次级目标。

### 9.1 串行图导出、ORT 对拍与 MS 转换

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c.py --case development_dogagility_f07_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c.py --case bike_f07_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c.py --case blackswan_f25_o0
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c.py --case dogsjump_f33_o2
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c.py --case cows_f52_o0
wsl.exe -d Ubuntu -- bash -lc "bash /mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50/src/convert_phase_c_wsl.sh"
```

开发 Case 额外输出 S64 Score、RoPE IDs、紧凑 K/V、逐层 Attention 与中间输出；正式性能图只保留最终输出和四层在线 IDs。所有浮点检查保持 `atol=rtol=1e-4`，整数 IDs 必须精确一致。P0/P1 还在 PyTorch 中直接验证等价。开发图不转换为 MS，四个正式 Case 共生成 12 个正式模型。

### 9.2 Mate 80 Smoke、ABBA 与独立新进程内存

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/app_adapter.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/b1_app_adapter.py
powershell.exe -NoProfile -Command "& 'C:\Users\hp\EfficientSAM2\experiments\build_diag_hap.bat'"
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" install -r entry/build/default/outputs/default/entry-default-signed.hap
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" rport tcp:8720 tcp:8720
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/prepare_phase_c_queue.py --group main
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/phase_c_device_server.py
```

服务保持运行，在另一终端执行：

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_phase_c_device.py 7200
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_phase_c_device.py 7200 --memory
python pc/structured_memory/v3_practical_u50/src/analyze_phase_c.py
```

每 Case 三轮 `C0,C1,C2,C2,C1,C0`，每作业 2 warmup＋10 formal；每 Mode 合并 60 个正式样本。一个样本是一次完整四层 `OH_AI_ModelPredict`，包含图内层调度、Tensor 传递、动态选择与数据准备，不使用独立算子耗时求和。Build、输入加载和冷 Predict 单列。VmHWM 来自每 Case／Mode 独立 force-stop/start 的新进程，不能与三模型常驻的 ABBA 高水位混用。全部 864 条 warmup/formal 与 720 条 formal 保留，不利区间不得删除。

### 9.3 原生八帧因果闭环 Smoke

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/capture_phase_c_video.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/recover_phase_c_video_input.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c_video.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c_mask_prompt.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/recover_phase_c_memory_reference.py
wsl.exe -d Ubuntu -- bash -lc "bash /mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50/src/convert_phase_c_video_wsl.sh"
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/phase_c_video_app_adapter.py
powershell.exe -NoProfile -Command "& 'C:\Users\hp\EfficientSAM2\experiments\build_diag_hap.bat'"
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" install -r entry/build/default/outputs/default/entry-default-signed.hap
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/prepare_phase_c_video.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_phase_c_video_device.py 7200
```

预登记 Train `dog-agility` F0–F7，只读取首帧 GT。F1 不写 SMR FIFO，F2–F7 写入；F7 使用 F2–F6 五项 FIFO 对 F1–F5 历史帧执行 SMR。F1–F6 使用 C0 建立该预登记参考的因果状态，只有 F7 运行在线 C2，不能宣称八帧全部为 C2。条件帧 Memory 保持不修改。

采集 Hook 的 `image.npy` 目录标签整体偏一帧：`reference/F00`–`F06/image.npy` 实际对应 JPEG 1–7。原采集文件不修改；恢复脚本从 JPEG 按原批量预处理重建 F0–F7 到 `recovered_inputs/`，并要求 F1–F7 与七个错位采集文件逐元素完全一致。Mask-prompt 导出同样使用恢复后的 F0。首次转换保留了 7 个推理态恒等 Dropout 节点，converter 虽打印成功但设备 Build 失败；失败日志保留于 `results/failures/phase_c_mask_prompt_dropout_attempt1/`。修复只移除未被使用的 mask 输出之推理态 Dropout 恒等节点，随后必须重新通过 Runtime/ORT 数值对拍，算法语义不变。

第二次完整执行保留为失败证据，未用于性能结论。首帧 `add_new_mask` 的原路径输入是 resize 后的软 Mask，必须按 `mask_input=(high_res_masks+10)/20` 恢复，不能再次阈值化；原生文件名 `mask_binary.bin` 只为既有 ABI 保留，内容同样是软 Mask。SMR 的 `torch.sort` 会导出为 `TopK(largest=0)`，存在后端顺序歧义，现改为与正式 Block IDs 一致的显式升序秩映射，Top-204 集合与 FIFO 语义不变。修复后的全部图仍须通过独立参考与 ORT 对拍。

第三轮显示 SMR 排序修复生效，但首帧误差逐项不变，定位为下载器按文件大小跳过同尺寸旧资产。现由 `prepare_phase_c_video.py` 将 bundle `manifest.json` 的 SHA-256 写为 `cache_tag`，应用按该标签使用独立缓存目录；同一内容寻址目录内才可按大小跳过已完整写入的文件。每轮失败目录均保留，最终有效结果不得来自旧缓存。

第四轮确认软 Mask 修复生效，但暴露了参考阶段不一致：原 `F*_memory_encoder_o0.npy` 已做 Memory Bank BF16 舍入，而设备检查点是舍入前 FP32 Memory Encoder 输出。`recover_phase_c_memory_reference.py` 只使用冻结的 Encoder／Mask／Score Tensor 运行原始 PyTorch Memory Encoder，不重跑完整视频；八帧 FP32 参考均通过 ONNX 对拍，且 BF16 舍入后与原因果 Bank 逐元素完全一致。原生探针另外对拍 F1–F7 的 Encoder 当前特征与位置，不能把不同处理阶段的结果混作参考或通过放宽容差消除差异。

后续逐张量诊断确认 F03 的历史／最近帧槽位曾交换。原生 Memory Bank 现按显式帧索引组装并断言帧序号，历史 F1–F5 与 F2–F6 的五项 FIFO 一一对应。最终八帧完整执行中，F03–F06 的 Memory Position 和 SMR 均通过，F07 四层在线 Block IDs 全部精确一致；但 BF16 Memory Bank 存在一个存储 ULP 的差异，F01–F7 的部分 MA／Mask／Memory Encoder 检查超过 `atol=rtol=1e-4`，F07 layer1 SMR 有 78／204 个 ID 不同。最终记录为 `PHASE_C_VIDEO_SMOKE_FAIL frames=8 violations=50`，这里的 50 是失败检查项数而非逐元素错误数。该负面结果保留，不宣称移动端严格语义门通过。

视频 wall time 从 bundle-ready 后开始，包含共享／逐帧模型 Build、图调度、Tensor 转换、原生 glue 和文件输入，排除上传及 JPEG 解码。逐模块时间只作诊断，不相加冒充整段 E2E。四层 ModelPredict 不是视频 E2E，八帧 Smoke 也不是完整 DAVIS 序列或新的全量质量实验。若本轮失败，原始目录由 `--retry` 移入 `results/raw/phase_c/cpu/video_attempts/`，不得直接覆盖。

### 9.4 报告、严格验收与入口恢复

```bash
python pc/structured_memory/v3_practical_u50/src/write_phase_c_reports.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_phase_c.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/phase_c_video_app_adapter.py --restore
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/b1_app_adapter.py --restore
```

生成 `MVP05_PHASE_C_ONLINE_ARCHITECTURE.md`、`MVP05_PHASE_C_CORRECTNESS_REPORT.md`、`MVP05_PHASE_C_ONLINE_PERFORMANCE_REPORT.md` 和 `MVP05_PHASE_C_RESEARCH_DECISION.md`。严格验收输出 `results/phase_c/strict_validation.json` 与 `evidence_manifest.json`；四层在线性能主判据与移动端语义门独立记录。本轮八帧执行与证据链完整，但 `native_causal_video_correctness=false`，所以严格验收为 FAIL 且脚本返回非零，属于已记录的算法验收结果而非证据生成异常。恢复入口时必须先恢复 video adapter，再恢复 B.1 adapter，并逐文件核对备份 SHA-256。大型模型、Tensor、bundle 与设备日志不提交，发布其清单、哈希和可提交的 CSV/JSON 统计证据。


## 10. Phase C.1：Native Causal Correctness

冻结协议为 `configs/phase_c1_protocol.json`，基准 Commit `22eb7fa54adaf92f9362c268407f255615e5b3ad`。U50-S64-P1、S64、预算和 `atol=rtol=1e-4` 不变；只诊断 `native_causal_video_correctness`。Phase C 四层在线性能主判据 PASS、合并延迟降低 11.594%、Phase C 严格 FAIL 和历史 Phase A FAIL 均保留。

### 10.1 E0 参考、跨后端诊断与离线回归

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/capture_phase_c1_e0.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/recover_phase_c1_e0_memory.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/audit_phase_c1_reference.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/export_phase_c1_f07.py
wsl.exe -d Ubuntu -- bash -lc "bash /mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50/src/convert_phase_c1_wsl.sh"
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/diagnose_phase_c1_ulp.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/regression_phase_c1.py
```

E0 参考为 dog-agility F0–F7 全程 C0，只使用首帧 GT。F00 的 fpn2／obj_ptr 复用已验证相同的共同 E0 首帧特征。`diagnose_phase_c1_ulp.py` 是单 ULP 的 ORT 干预诊断，不具备最终验收资格；不得以参考写回、midpoint clamp 或容差放宽替代根因定位。C0／C2 的 F7 新诊断图先通过 ORT，再转换为 MS。

### 10.2 签名应用与三个独立设备套件

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/app_adapter.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/b1_app_adapter.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/phase_c_video_app_adapter.py
powershell.exe -NoProfile -Command "& 'C:\Users\hp\EfficientSAM2\experiments\build_diag_hap.bat'"
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" install -r entry/build/default/outputs/default/entry-default-signed.hap
"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" rport tcp:8720 tcp:8720
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/phase_c_device_server.py
```

`phase_c_video_app_adapter.py` 在 apply 时把 `native/Mvp05PhaseC.ets` 复制到应用页面；仅修改源 ETS 后必须重新同步并构建，不能只重建 C++。HAP 身份记录在 `results/phase_c1/hap_manifest.json`：原始 C0 HAP SHA-256 为 `7e5ebe500944e3f02285268c9c7e96d0db61fc8658b71fa77234ded6ca990334`，冻结诊断和最终 C2 HAP SHA-256 为 `538de6e037443a1ef13581383958958f0771898a2e1fdfe60d3cfc547e848df9`。

服务保持运行，在另一终端依次执行；每个套件完整回传后再准备下一个，避免覆盖单一工作队列：

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/prepare_phase_c1.py --mode C0 --injection none
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_phase_c1_device.py --suite video_c1_c0_none
python pc/structured_memory/v3_practical_u50/src/analyze_phase_c1.py --suite video_c1_c0_none

pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/prepare_phase_c1.py --mode C0 --injection frozen-memory-inputs
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_phase_c1_device.py --suite video_c1_c0_frozen_memory_inputs
python pc/structured_memory/v3_practical_u50/src/analyze_phase_c1_frozen_memory.py

pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/prepare_phase_c1.py --mode C2 --injection none
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_phase_c1_device.py --suite video_c1_c2_none
python pc/structured_memory/v3_practical_u50/src/analyze_phase_c1.py --suite video_c1_c2_none
```

全程 C0 使用新建的 E0 参考。最终 C2 仍沿用 Phase C Smoke：F1–F6 以 C0 建立因果状态，只有 F7 执行在线 C2。冻结同输入套件只增加只读 Predict 诊断，不修改因果 Bank，`final_acceptance_eligible=false`。最终 C2 必须回传四层实际 native SMR IDs；缺失时分析器只能标记 `stable_argsort_derivation_only`，严格验收拒绝把推导 IDs 冒充原生回传。

完整科学 FAIL 的 runner 退出码为 1，区别于基础设施异常。不要删除失败轮次或把科学 FAIL 当断连重跑；主机等待中断但手机仍运行时只能使用 `--attach`。`native_mode.txt` 以显式 LF 写入，原生读取兼容 CR/LF/空格。USB 反向映射和 CRLF 两次执行前事故记录在 `results/phase_c1/infrastructure_incidents.json`，原始 CRLF 证据已归档，不计为数值实验。

### 10.3 验收、报告与恢复

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_phase_c1.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/write_phase_c1_report.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/phase_c_video_app_adapter.py --restore
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/b1_app_adapter.py --restore
```

`results/phase_c1/strict_validation.json` 分开记录原生数值门和证据完整性，`evidence_manifest.json` 覆盖 C0、冻结同输入及最终 C2 的报告、探针、样本与诊断二进制 SHA-256。根因报告为 `MVP05_PHASE_C1_NATIVE_CAUSAL_ROOT_CAUSE.md`。BF16 CSV 和 SMR JSON 保存逐帧差异、实际 ID 集合、Recall／Jaccard、Top204／205 间隔、同分数、排序相关性和替换 Mass。F7 SMR 在当帧 MA 后写 FIFO；片段没有 F8，不得虚构后续帧影响。正式性能图未改，不重复无关 ABBA；大型参考、模型、bundle、原始设备 Tensor 和预测图片不提交。
