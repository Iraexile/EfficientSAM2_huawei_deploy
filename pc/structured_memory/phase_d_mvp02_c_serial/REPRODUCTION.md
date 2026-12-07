# Phase D MVP-02-C 复现说明

## 1. 固定输入与公开边界

Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`；Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。科研基线为 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`，A/B 固定成果分别为 `a3f741cf1b903a383fb35b832ddfdb3e5c8abd80` 和 `e153320130240282d46ab741c92f9b5805c1d35b`。

在独立 worktree 中操作。A 的七份固定文件位于 `pc/structured_memory/v3_practical_u50/mvp02_a_cpp/`，B 的固定实现位于 `pc/structured_memory/phase_d_mvp02_b_smr_runner/` 和 `phase_d_mvp01_b_selection_table/`；集成不修改这些文件字节。新增实现全部位于 `pc/structured_memory/phase_d_mvp02_c_serial/`。

公开内容只有小型源码、协议、报告、CSV、JSON 和复现说明。`.assets/`、模型、Tensor、数据集、签名配置、依赖、HAP、原生二进制和原始设备日志均不公开。

## 2. 私有 fixture 准备

以下路径均为参数占位符，要求使用已存在的同源资产，不重新运行视频或模型：

```bash
python pc/structured_memory/phase_d_mvp02_c_serial/prepare_assets.py \
  --a-reference <R2_REFERENCE_DIR> \
  --b-raw <M2_RAW_DIR> \
  --b-models <M2_MODELS_DIR>
```

脚本固定校验 A 的三份 SHA-256 和 B 既有 `input_manifest.json` 中 29 份文件的 SHA-256／字节数，生成私有 `.assets/` 和只含哈希的 `results/input_manifest.json`。A/B 异源，不得合并计算整体加速比。

## 3. PC 集成正确性

需要 WSL g++、Python 和 NumPy：

```bash
python pc/structured_memory/phase_d_mvp02_c_serial/run_pc_check.py
```

PC 只执行 `check`，不作性能排名。预期输出：

```text
MVP02C_CORRECTNESS_PASS A_layers=4 B_cases=22
```

## 4. Mate 80 签名探针

准备项目已有的本地签名 `build-profile.json5`、ncnn 依赖和 `entry/libs`，这些文件由根 `.gitignore` 排除。使用 DevEco Studio 固定工具链：

```bash
python pc/structured_memory/phase_d_mvp02_c_serial/app_adapter.py
powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File pc/structured_memory/phase_d_mvp02_c_serial/build_device.ps1
hdc install -r entry/build/default/outputs/default/entry-default-signed.hap
hdc rport tcp:8723 tcp:8723
python pc/structured_memory/phase_d_mvp02_c_serial/device_server.py 8723
```

另一终端启动唯一实验 Ability：

```bash
hdc shell aa force-stop com.example.efficientsam2
hdc shell "aa start -a Mvp02CSerialAbility -b com.example.efficientsam2"
```

手机保持解锁、屏幕亮起。应用只下载 `.build/suite.json` 登记的 fixture，执行 `auto`：先做全量预检，再按 A0/A1→A0/A2→B0/B1→B0/B2 串行执行独立 pilot 和三轮 ABBA。服务只回收 CSV/JSON 和本地诊断日志，不运行其他实验。

完成后：

```bash
hdc shell aa force-stop com.example.efficientsam2
# 停止 device_server.py
python pc/structured_memory/phase_d_mvp02_c_serial/app_adapter.py --restore
```

适配器备份并恢复主页面、CMake、module 和 pages；原生编译及 ArkTS 警告不视为数值或性能通过。独立 `/data/local/tmp` 可写但不可执行，因此采用签名应用路线。温度和频率节点不可读，不声称锁频。

## 5. 预登记统计与报告

```bash
python pc/structured_memory/phase_d_mvp02_c_serial/analyze_results.py
python pc/structured_memory/phase_d_mvp02_c_serial/write_report.py
python pc/structured_memory/phase_d_mvp02_c_serial/finalize_evidence.py
```

`analyze_results.py` 先验证每轮 ABBA 顺序、batch、行数、每 Variant／Phase 的 60 个正式样本及完整路径 Checksum 稳定性，再计算统计。正式行包含所有阶段：A0/A1 为 540 行、其余三对各 480 行；warmup 分别为 270 和 240 行。完整路径每 Variant／Pair 均为 60 个正式样本。

当前固定实测主结果：

| Pair | 合并完整路径结果 | 主筛选 |
|---|---|---|
| A0/A1 | 延迟增加 23.823%，三轮均负 | FAIL |
| A0/A2 | 合并延迟降低 11.294%，第三轮反转 | FAIL |
| B0/B1 | 延迟降低 91.896%，三轮均正 | PASS |
| B0/B2 | 延迟降低 92.259%，三轮均正 | PASS |

精确纳秒、逐轮差、P50/P90/SD、CI 和分项见 `results/device/statistics.json`。不能用报告中的四舍五入值替代原始 CSV 独立复核。

## 6. 远程普通成果

仅从固定 B 远程 Commit 创建独立研究分支，上传 A 的七份固定文件和新增 C 目录。逐 Blob／Tree／Commit 回读并核对全部 SHA-256，随后以 `ordinary-artifact/v1` 关联 Issue #9。再次 GACP recover 应验证普通成果完整性和任务关联，同时保留既有 trust-anchor `unverified` 边界。

不创建正式 Result、Approval 或 Claim，不推进任务状态，不合并 main，不启动 MVP-03。完成后等待 ChatGPT 科研审核与 Codex 独立统计复核。
