# Phase D MVP-02-C.2 复现说明

## 1. 固定范围

C.2 以 C.1 固定 Commit `1f789ada975d6c6f1f8dc36535f374df3b7c0459` 为基线，只新增 `pc/structured_memory/phase_d_mvp02_c2_byte_correctness/`。Codex 最终复核为 `bd884da5c4302541848142ccc078c3f1ec9c9acb`。C/C.1 目录、固定 A 算法、性能数据和历史判定不修改。

公开内容仅包括小型源码、协议、报告、JSON、脱敏构建证据、原生结果日志和复现说明。`.assets/`、原始 Tensor、签名配置、依赖、HAP、SO、完整本机编译命令及原始设备日志不公开。

## 2. 固定私有 fixture

```bash
python pc/structured_memory/phase_d_mvp02_c2_byte_correctness/prepare_assets.py \
  --a-reference <R2_REFERENCE_DIR>
```

脚本校验原始 R2 文件和生成 fixture 的固定 SHA-256。只生成 `a/source.bin`、`a/stored.bin`、`a/blocks.bin`，不准备 B 资产。

## 3. PC 正确性

需要 WSL g++、Python 和 NumPy：

```bash
python pc/structured_memory/phase_d_mvp02_c2_byte_correctness/run_pc_check.py
```

预期：

```text
MVP02C2_CORRECTNESS_PASS A_layers=4 primary_feature_bytes=4194304 primary_original_id_bytes=65536 primary_mismatches=0 B=NOT_RUN PERFORMANCE=NOT_RUN
```

该脚本另外检查四层每项 `memcmp_equal=true`、`mismatch_count=0`、`first_mismatch_byte=null`、固定字节数及性能未执行标记。

## 4. Mate 80 正确性

准备项目已有的本地签名、依赖和 `entry/libs`，使用固定 DevEco 工具链：

```bash
python pc/structured_memory/phase_d_mvp02_c2_byte_correctness/app_adapter.py
powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File pc/structured_memory/phase_d_mvp02_c2_byte_correctness/build_device.ps1
hdc install -r entry/build/default/outputs/default/entry-default-signed.hap
hdc rport tcp:8723 tcp:8723
python pc/structured_memory/phase_d_mvp02_c2_byte_correctness/device_server.py 8723
```

另一终端：

```bash
hdc shell aa force-stop com.example.efficientsam2
hdc shell "aa start -a Mvp02C2CorrectnessAbility -b com.example.efficientsam2"
```

应用只传输三份 A fixture，并调用 `probe.run(root, output, 'check')`。完成后停止应用和传输服务：

```bash
hdc shell aa force-stop com.example.efficientsam2
python pc/structured_memory/phase_d_mvp02_c2_byte_correctness/app_adapter.py --restore
```

真机结果回收到 `results/local/device/`，公开副本为 `results/device/correctness.json` 和 `results/device/native.log`。不存在 pilot、ABBA 或性能 CSV。

## 5. 证据定稿

```bash
python pc/structured_memory/phase_d_mvp02_c2_byte_correctness/finalize_evidence.py
```

该脚本验证固定 A 七份文件、C/C.1 报告身份、PC／设备 JSON 原始字节一致、所有逐层 `memcmp` 字段、实际 ARM64 编译参数和适配器恢复状态，再生成 `results/source_manifest.json`、`results/build_evidence.json`、`results/device_environment.json` 与 `results/evidence_index.json`。

从固定 C.1 基线创建独立分支和 Commit，逐文件回读远程 Blob 后，以 ordinary-artifact/v1 关联 Issue #9。报告路径：

```text
pc/structured_memory/phase_d_mvp02_c2_byte_correctness/MVP02_C2_BYTE_CORRECTNESS_REPORT.md
```

不合并 main，不创建正式 Result／Approval／Claim，不推进任务状态，不启动 MVP-03。
