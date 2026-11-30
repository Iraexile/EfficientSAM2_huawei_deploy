# P4 第二检查点复现说明

## 1. 范围与目录

项目根目录：`C:\Users\hp\EfficientSAM2`

本轮独立目录：`pc/p4/checkpoint2/`。原始模型、权重、ONNX、CPU/K01 基线和历史结果不作为本轮写入目标。不要重新运行 `setup_target.py`；它是初次建立独立诊断入口的一次性脚本，重复执行会重复修改项目入口配置。

## 2. 原始运行

| 运行目录 | 内容 | 完成标志 |
|---|---|---|
| `device_results/c2-20261129-223442-raw/` | FMA、Memory、Reduce、Repeat 微基准 | 原始 CSV 与能力日志 |
| `device_results/c2-20261129-224319-all/` | 动态 QK/PV、GEMM、Shape | 每组 12 样本及严格检查 |
| `device_results/c2-20261129-225817-slm/` | SLM0/SLM1/GEMM | `SUITE_COMPLETE.txt` |
| `device_results/c2-20261129-230224-fill/` | 六个缺失 Shape | `SUITE_COMPLETE.txt` |
| `device_results/c2-20261129-231626-schedule/` | 三提交模式、两动态图 | `SUITE_COMPLETE.txt` |

失败运行 `c2-20261129-230801-schedule` 仅作失败证据，不能用于性能统计。

## 3. 本地重建分析与图表

在项目根目录使用已有内部 Python 环境：

```bash
python pc/p4/checkpoint2/build_analysis.py
python pc/p4/checkpoint2/derive_audit.py
python pc/p4/checkpoint2/validate_delivery.py
```

`pc/.venv` 没有 Matplotlib，不要用该 venv 执行绘图脚本。无需为本轮分析安装新包。

`build_analysis.py` 只读取保存的原始 CSV，生成矩阵、调度、gap 汇总和八张图；`derive_audit.py` 生成等 FLOPs 扫描、动态归因、硬件 N/A 状态、瓶颈矩阵、源码差异和源码哈希；`validate_delivery.py` 独立使用标准 CSV 解析器复核结构、样本数、统计值和交付完整性，并生成哈希清单。

## 4. 设备端调度复现顺序

仅在确实需要重跑设备实验时使用。构建环境：

```bash
export PATH="/d/DevEco Studio/jbr/bin:/d/DevEco Studio/tools/node:$PATH"
export JAVA_HOME='D:\DevEco Studio\jbr'
export NODE_HOME='D:\DevEco Studio\tools\node'
export DEVECO_SDK_HOME='D:\DevEco Studio\sdk'
```

若打包出现 `spawn java ENOENT`，先停止旧 daemon，再以相同完整环境构建：

```bash
"/d/DevEco Studio/tools/hvigor/bin/hvigorw.bat" --stop-daemon
"/d/DevEco Studio/tools/hvigor/bin/hvigorw.bat" --mode module -p product=default assembleHap --no-daemon
```

安装与启动：

```bash
"/d/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" install -r "entry/build/default/outputs/default/entry-default-signed.hap"
"pc/.venv/Scripts/python.exe" "pc/p4/checkpoint2/set_schedule_jobs.py"
"/d/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" shell aa force-stop com.example.efficientsam2
"/d/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe" shell aa start -a P4CalibrationAbility -b com.example.efficientsam2 -m entry
```

每次运行必须生成新 run 名，不能复用旧设备目录。本地任务服务为 `127.0.0.1:8719`，完成标志为新 run 下的 `SUITE_COMPLETE.txt`，并核对 `C2_SCHEDULE_COMPLETE`、`APP_FINE_PROBE_EXIT=0`、每模式 12 个正式样本和全部严格输出检查。

## 5. 统计定义

- P50：样本中位数。
- P90：nearest-rank，排序后第 `ceil(0.9*n)` 项。
- 调度正式样本：`round>=0`；`round<0` 是预热。
- Pair wall 含 reset；最后一轮一次验证含 readback。
- GPU gap 仅为同一 Command Buffer 内相邻 Dispatch 的 GPU Tick 差。
- Submit/Wait 含 GPU 执行；Host 与 GPU 时间不相加。
- mode2 是两个独立 Worker 并发，不是同图异步优化。

## 6. 源码差异

- `source_changes.patch`：诊断 Ability/CMake/main_pages 相对快照的差异。
- `source_manifest.json`：诊断执行器、分析脚本及 Hook 的 SHA-256。
- `native/scheduling.cpp`：三种提交策略实现。
- `native/calibration.cpp`：真实 QK/PV、SLM 与 GEMM 标定。
- `native/raw_micro.cpp`：原始微基准。
- `analysis/policy_source_hashes.json`：ncnn 策略与 Shader 来源哈希。

Timeline 原始 CSV 中最后的 `UNMAPPED` 保留不变；图 1 的 packing conversion 名称是依据执行器源码做的显示映射。

## 7. 证据完整性

`evidence_hashes.csv` 记录本轮目录中文件的相对路径、大小和 SHA-256；清单自身除外。`validation_summary.json` 记录独立校验结果。任何失败日志和负面结果均保留，不用后续成功运行覆盖。
