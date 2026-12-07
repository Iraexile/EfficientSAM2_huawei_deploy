# Phase D MVP-02-C.1 复现说明

## 1. 固定身份与公开边界

Issue #9 Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`；Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。原始实验为 `f67d650cbd83ff48d3208addb0b8e7aeaacb131d`，Codex 复核为 `09cb7732a00633123aad8fae1af8c62be5105871`。

C.1 以 Codex 复核 Commit 为父提交，在独立 worktree 中新增 `pc/structured_memory/phase_d_mvp02_c1_method_fix/`。原 `phase_d_mvp02_c_serial/`、`phase_d_mvp02_c_review/` 和固定 A 实现均不修改。

公开内容只有小型源码、协议、报告、CSV、JSON、源码 diff 和复现说明。`.assets/`、Tensor、模型、数据集、签名配置、依赖、HAP、原生二进制、完整编译命令中的本机路径及原始设备日志不公开。

## 2. 固定私有 fixture

使用既有 R2 参考，不运行模型或视频：

```bash
python pc/structured_memory/phase_d_mvp02_c1_method_fix/prepare_assets.py \
  --a-reference <R2_REFERENCE_DIR>
```

脚本固定校验三份源文件 SHA-256，生成 `a/source.bin`、`a/stored.bin` 和 `a/blocks.bin`。三份 fixture 与原实验逐字节一致：

```text
source.bin  02759f82fd2f9416439abdde4576ab97778e96c4d9fb4d4e379759e5540f1933
stored.bin  f10679a751071c540d91a1762967f90afb1c654b3fdf7df337d6065734ed8142
blocks.bin  8cdfd675951bb37327ee26fa39d1daf0ff7a64c736f7334724ed57a280ca946b
```

不准备 B 资产。

## 3. PC 正确性

需要 WSL g++、Python 和 NumPy：

```bash
python pc/structured_memory/phase_d_mvp02_c1_method_fix/run_pc_check.py
```

预期：

```text
MVP02C1_CORRECTNESS_PASS A_layers=4 single_write=1 observability=4 B=NOT_RUN
```

PC 只编译两个 C++ 单元并执行 `check`，不运行 A/B 性能实验。

## 4. Mate 80 签名探针

准备项目已有的本地签名、ncnn 依赖和 `entry/libs`。使用固定 DevEco 工具链：

```bash
python pc/structured_memory/phase_d_mvp02_c1_method_fix/app_adapter.py
powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File pc/structured_memory/phase_d_mvp02_c1_method_fix/build_device.ps1
hdc install -r entry/build/default/outputs/default/entry-default-signed.hap
hdc rport tcp:8723 tcp:8723
python pc/structured_memory/phase_d_mvp02_c1_method_fix/device_server.py 8723
```

另一终端：

```bash
hdc shell aa force-stop com.example.efficientsam2
hdc shell "aa start -a Mvp02CSerialAbility -b com.example.efficientsam2"
```

手机保持解锁、屏幕亮起。应用只传输三份 A fixture，先执行同一数值预检，再串行执行 A0/A1→A0/A2；B 不在编译目标中。每对独立 pilot，随后三轮 ABBA，每段 5 warmup＋10 正式样本。

完成后：

```bash
hdc shell aa force-stop com.example.efficientsam2
# 停止 device_server.py
python pc/structured_memory/phase_d_mvp02_c1_method_fix/app_adapter.py --restore
```

适配器恢复主页面、CMake、module 和 pages。实际 ARM64 `compile_commands.json` 私有保存于 `results/local/arm64_compile_commands.json`；公开 `build_evidence.json` 只保留实际目标参数，不含本机路径。

## 5. 统计与证据

```bash
python pc/structured_memory/phase_d_mvp02_c1_method_fix/analyze_results.py
python pc/structured_memory/phase_d_mvp02_c1_method_fix/write_report.py
python pc/structured_memory/phase_d_mvp02_c1_method_fix/finalize_evidence.py
```

`analyze_results.py` 验证 pilot 首个合格 batch、ABBA、原始行唯一性、每阶段样本数及四层／组合校验和，再计算冻结统计。A0/A1 的正式行／warmup 行分别为 540／270，A0/A2 为 480／240；完整路径每变体 60 个正式样本，两对合计 240。

本轮固定结果：

| Pair | Batch | 合并结果 | 主筛选 |
|---|---:|---|---|
| A0/A1 | 1 | 候选延迟增加 48.207099%，三轮均负 | FAIL |
| A0/A2 | 2 | 候选延迟增加 5.202318%，两轮为负 | FAIL |

两组完整读取均无净节省，单次 Write break-even 均为“无”。精确纳秒、P50/P90/SD、逐轮差和 CI 以 `results/device/statistics.json` 与原始 CSV 为准，不用报告四舍五入值替代独立复算。

## 6. 普通成果与停点

从 Codex 复核固定 Commit 创建 `research/phase-d-mvp02-c1-method-fix`，独立提交并推送。逐 Blob／Tree／Commit 回读并核对全部公开文件 SHA-256，再以 `ordinary-artifact/v1` 关联 Issue #9，报告路径为：

```text
pc/structured_memory/phase_d_mvp02_c1_method_fix/MVP02_C1_METHOD_FIX_REPORT.md
```

再次 GACP recover 验证成果完整性和任务关联，保留 trust-anchor `unverified`。不创建正式 Result、Approval 或 Claim，不推进任务状态，不合并 main，不启动 MVP-03。完成后等待 ChatGPT 与 Codex 独立复核。
