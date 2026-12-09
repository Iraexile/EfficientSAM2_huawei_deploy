# CAT-TIR-01 复现说明

本目录只包含代码、计数和数值证据。模型、DAVIS、原始 Tensor、预测及私有采集 Manifest 均不入库。运行需要现有 KVR-01 / KVR-01.1 私有 F7–F17 资产、P1 源代码、模型 checkpoint 和 PyTorch CPU FP32 环境。传入本机路径；不要将路径写入公开成果。

## 输入

- `--old`：KVR-01 `artifacts/`，含 `bike-packing`、`drift-straight`。
- `--new`：KVR-01.1 `artifacts/`，含 `dog`、`kite-surf`、`goat`、`soapbox`。
- `--kvr-source`：KVR-01 `src/run_replay.py`（本轮调用的原始文件字节 SHA-256 见报告）。
- `--source-workspace`：已有模型代码及 checkpoint 的项目工作区。
- `--raw`：CAT-00 冻结 P0 `U50-S64` 原始选择目录。
- `--manifest` / `--private-cases`：CAT-01 固定 72 例 P1 manifest / 私有 NPZ，仅用于孤立快照补证。

## 顺序

在本目录执行，`python` 指向已有 PyTorch 环境：

```powershell
python offline.py --raw <P0_U50-S64> --output evidence
python validate.py --manifest <CAT01_capture_manifest.json> --private-cases <CAT01_cases> --output evidence
python continuous.py --source-workspace <workspace> --kvr-source <KVR_run_replay.py> --old <KVR01_artifacts> --new <KVR011_artifacts> --output evidence --mode preflight
python analyze.py --old <KVR01_artifacts> --new <KVR011_artifacts> --output evidence
python continuous.py --source-workspace <workspace> --kvr-source <KVR_run_replay.py> --old <KVR01_artifacts> --new <KVR011_artifacts> --output evidence --mode correctness
python continuous.py --source-workspace <workspace> --kvr-source <KVR_run_replay.py> --old <KVR01_artifacts> --new <KVR011_artifacts> --output evidence --mode performance --rounds 4
python analyze.py --old <KVR01_artifacts> --new <KVR011_artifacts> --output evidence --performance
```

计时必须在正确性通过后运行。性能协议为每视频四轮、每轮四方案，预热各方案一次；各轮使用四方案 Latin 平衡顺序。每方案每轮重新初始化同一 R3 投影 Bank 和本方案槽位状态，F7–F17 顺序执行；输入文件加载及 RSS 采样在逐帧计时之外。CPU 操作同步完成，`perf_counter` 计入 Python、索引、实际写入、四层 Replay 与初始化。保存每帧、每层原始数据及失败试运行记录。不要将 `evidence/failures/` 纳入正式配对统计。

`T0` 是 KVR R3 每帧完整 `index_select+cat`；`T1` 使用与 T2 相同槽位映射但每帧写入全部 128 条件 Block；`T2` 滚动差分；`T23` 仅 L2/L3 差分，L0/L1 走 T0。四者使用同一 R3 Bank、同一当前帧动态 S64 选择、同一 Attention 实现和 FP32 口径。T1/T2 的固定槽位改变了条件 K/V 的物理顺序；逐块身份、MA、recent 和 Top204 在数值门内验证。跨方案的浮点执行次序可能有微差，不要求逐位相同。

P0、72 个孤立 P1 快照和六视频连续 P1 的统计必须分开解释。当前 Replay 非在线闭环 B2、Val30 全量质量、GPU 或 Mate 80 结果。旧两视频缺少独立采集时的 recent SMR mass 资产，保持 MISSING；同后端 T0 对 T1/T2/T23 的 recent 原始分数和 Top204 仍会检查。
