# MA-PROF-01 复现说明

## 固定范围

- 隔离分支基线：`857f330d357904c57cf3583038458d156295e51d`。
- 真实 R0 / U50-S64-P1；dog、bike-packing、drift-straight；F7–F17；四层；3 轮。
- PC PyTorch CPU FP32，4 intra-op / 1 inter-op 线程；不使用 GPU 计时。
- 私有输入为 KVR-01/KVR-01.1 已验证的连续 P1 Replay 资产。公开仓库不含 Tensor、模型、DAVIS、预测或本机路径。

## 文件

- `PROTOCOL.md`：运行前冻结的样本、顺序、边界和停止规则。
- `src/run_replay.py`：从已验证 KVR-01 原样复制的五策略 Replay；本任务只运行 R0。
- `src/profile_r0.py`：同操作插桩、数值预检、同进程交错正式计时和 recent 独立诊断。
- `src/analyze.py`：不筛样本的统计、配对插桩开销、覆盖率、Amdahl 上限和图。
- `results/`：原始 CSV、环境、正确性和汇总 JSON。
- `figures/`：由公开原始统计生成的图。

## 本地依赖

准备冻结科研源码、模型配置与权重，以及三视频私有资产。以下占位符必须替换为本地路径；占位符不是公开资产地址：

- `<SOURCE_WORKSPACE>`：包含 `pc/vendor/Efficient-SAM2` 和 `pc/structured_memory/v3_practical_u50` 的科研源码工作区。
- `<DOG_ARTIFACTS>`：包含 `dog/F07…F17` 的资产父目录。
- `<KVR01_ARTIFACTS>`：包含 `bike-packing/F07…F17` 与 `drift-straight/F07…F17` 的资产父目录。
- `<PYTHON>`：已安装兼容 PyTorch、NumPy、pandas、matplotlib 的项目 Python。

## 数值预检

```bash
<PYTHON> pc/structured_memory/ma_prof01/src/profile_r0.py \
  --source-workspace <SOURCE_WORKSPACE> \
  --asset-root dog=<DOG_ARTIFACTS> \
  --asset-root bike-packing=<KVR01_ARTIFACTS> \
  --asset-root drift-straight=<KVR01_ARTIFACTS> \
  --mode correctness
```

必须得到 `results/correctness_summary.json` 的 `status=PASS` 和 `all_ids_exact=true`。失败时禁止正式性能运行。

## 正式测量

```bash
<PYTHON> pc/structured_memory/ma_prof01/src/profile_r0.py \
  --source-workspace <SOURCE_WORKSPACE> \
  --asset-root dog=<DOG_ARTIFACTS> \
  --asset-root bike-packing=<KVR01_ARTIFACTS> \
  --asset-root drift-straight=<KVR01_ARTIFACTS> \
  --mode performance --rounds 3
```

每视频每轮按 P/I、I/P、P/I 交错；P 是保留的未插桩 R0，I 是插桩 R0。每个模式每次覆盖 F7–F17。原始文件在运行中逐段覆盖写入累计内容，不删除慢轮次。recent 诊断在帧主计时结束后执行。

## 统计

```bash
<PYTHON> pc/structured_memory/ma_prof01/src/analyze.py
```

期望原始行数：帧 198、逐层分项 396、recent 396。分析脚本会断言行数和有限性。`component_statistics.csv` 的 Mean/P50/P90/SD 以每帧四层合计为样本；每层原始行仍完整保留。`uncovered_residual_ms` 不得隐藏或再分配给某个算子。

## 结果解释限制

- PC Replay 不是新因果闭环质量实验；历史 mask 是固定输入资产。
- 插桩占比不能无条件移植到 Mate 80 或 GPU； Mate 80 缺同协议逐算子 Trace，GPU 缺完整四层路径。
- Amdahl 文件是完全消除或固定比例削减的会计上限，不是实测加速。
- 进程 RSS/高水位不是单算子精确内存；cache、DRAM、occupancy 未测时为 UNKNOWN。
- 独立 recent 边际成本不加入 R0 主耗时，独立组件也不能相加冒充组合路径。
