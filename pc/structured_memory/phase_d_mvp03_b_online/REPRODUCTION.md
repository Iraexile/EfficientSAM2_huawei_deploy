# MVP-03-B / MVP-04 复现说明

本目录只包含脱敏源码、协议、逐帧计时、统计和正确性证据。模型、DAVIS 数据、完整 M2 输入 bundle、原始 Tensor、签名 HAP/SO、设备日志和本机绝对路径不属于公开成果。

## 1. 固定身份

```text
frozen_baseline = f90cda717d4eafdda9bf111e836a4f9cdbd51a59
offline_acceptance = c19fafc46291ee8488424f834c1ae8489809a918
candidate_supplement = ca614fdaa2c9021226a4035b523be492f36e93e3
sequence = dog-agility
frames = F0-F17
online_frames = F7-F17
backend = MindSpore Lite CPU FP32
threads = 4
```

输入必须来自同一冻结 M2 18 帧因果 bundle：`manifest.json` 的状态为 `PASS`、`run_id=M2`、`reference_injection=false`，且 `models/native_mode.txt=C2`。B0/B2 共用这一 bundle，不能混入其他 Run 或 PC 输出。

## 2. 源码检查

```bash
python -m py_compile pc/structured_memory/phase_d_mvp03_b_online/src/*.py
git diff --check -- pc/structured_memory/phase_d_mvp03_b_online
```

`native/phase_c_video_memory.hpp` 是候选固定实现的自包含副本。`phase_c_video_b2.cpp` 只增加运行时开关、统一计时、实际输出写盘和结构检查；参考注入文件一旦存在即报错。

## 3. 构建与安装

在已具备模型部署依赖和合法签名配置的 HarmonyOS 应用工作区中，将本目录的 `native/`、`src/`、`PROTOCOL.md` 和 `.gitignore` 临时放到相同仓库相对路径，然后：

```bash
python pc/structured_memory/phase_d_mvp03_b_online/src/app_adapter.py
hvigorw assembleHap --mode module -p product=default --no-daemon
hdc install -r entry/build/default/outputs/default/entry-default-signed.hap
python pc/structured_memory/phase_d_mvp03_b_online/src/app_adapter.py --restore
```

适配器会备份并恢复它修改的应用文件。构建后应记录实际 HAP 和 ARM64 SO 的 SHA-256，并核对 `build.ninja`；本轮身份见 `BUILD_ENVIRONMENT.md`。

## 4. B0/B2 完整视频预检

```bash
python pc/structured_memory/phase_d_mvp03_b_online/src/prepare_runs.py \
  --source-bundle "<LOCAL_M2_BUNDLE>" --mode precheck
python pc/structured_memory/phase_d_mvp03_b_online/src/device_server.py
hdc rport tcp:8720 tcp:8720
python pc/structured_memory/phase_d_mvp03_b_online/src/run_device.py \
  --mode precheck --seconds 14400
python pc/structured_memory/phase_d_mvp03_b_online/src/compare_precheck.py \
  --source-bundle "<LOCAL_M2_BUNDLE>"
```

`device_server.py` 与 `run_device.py` 应在两个终端运行。每次 native 调用独立执行 F0–F17、重建模型并清空 Bank/FIFO。只有 `results/precheck/PERFORMANCE_GATE_PASS.json` 存在时才允许性能实验；若生成 FAIL，保留结果并停止。

预检固定比较 460 项实际输出，其中 F8–F17 滑窗关键子集 180 项。逐项记录字节数、不一致字节数、首个不一致位置和双方 SHA-256。Pointer 语义、升序整数 ID、Bank/FIFO 和结构／有限性检查均必须通过。历史参考诊断失败计数原样保留，但不作为 B0/B2 同输入等价性差异。

本轮 B2 在原生 18 帧成功结束后，HTTP 回传于 222 个本地文件处发生一次 peer receive 中断。未重新运行因果推理：原始部分上传目录完整保留在私有 `results/local/`，再以 HDC 从同一设备缓存只读回收 463 个预期文件（460 个比较 Tensor 及 3 个日志／CSV），验证大小和完成标记后才执行严格比较。公开摘要见 `results/precheck/transport_recovery.json`；该事件不计入推理性能，也不被隐藏为数值失败。

## 5. 三轮 ABBA

预检通过后：

```bash
python pc/structured_memory/phase_d_mvp03_b_online/src/prepare_runs.py \
  --source-bundle "<LOCAL_M2_BUNDLE>" --mode profile
python pc/structured_memory/phase_d_mvp03_b_online/src/run_device.py \
  --mode profile --seconds 14400
python pc/structured_memory/phase_d_mvp03_b_online/src/analyze_results.py
```

每轮顺序固定为 `B0(a1) → B2(b1) → B2(b2) → B0(a2)`，共 12 次完整 18 帧运行。共享只读输入缓存，每个字母重新进入 native、重建模型并重置因果状态。正式模式双方均关闭大 Tensor 写盘／传输和历史参考对拍，保留相同轻量计时及结构检查。

不得覆盖已有结果目录、删除不利样本或因结果追加轮次。断线重连只能在原监控进程尚未完成时使用 `run_device.py --attach`，不能重新启动已完成作业。

## 6. 输出与统计

- `results/profile/raw/*.csv`：12 份未经筛选的逐帧计时。
- `results/profile/all_frame_timings.csv`：216 行合并逐帧数据，含 Run、轮次、变体及 ABBA 字母。
- `results/profile/round_paired_metrics.csv`：每轮两个 B0、两个 B2 分别平均后的配对差、相对降低和 Speedup。
- `results/profile/summary.json`：F7–F17 每变体 66 个帧样本的 Mean/P50/P90，以及运行级指标的三轮均值、样本 SD 和 n=3 配对 t 95% CI。
- `results/profile/environment_summary.csv`：脱敏的温度、频率、负载和进程内存摘要。
- `results/precheck/paired_byte_comparison.csv`、`validation_summary.json`：严格正确性证据。

配对差定义为 `B0−B2`。稳定正向净收益要求三轮差均为正且 CI 下界大于零；均值为正但 CI 跨零只记为不可辨识。BuildMemory、MA 完整模块、纯 ModelPredict、稳态帧 E2E、全帧累计、完整片段及初始化分别判定，不将独立局部耗时相加冒充 E2E。
