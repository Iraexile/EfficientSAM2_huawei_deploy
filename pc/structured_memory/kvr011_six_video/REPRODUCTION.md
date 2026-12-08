# KVR-01.1 复现说明

## 1. 范围

本目录归档六视频统一分析所需的新四视频 P1 采集、R0–R4 Replay、recent SMR 诊断、公开原始记录、统计、图和报告。旧两视频结果从固定 KVR-01 成果复制，`fixed_input_copy_validation.json` 验证其原始字节未改变；旧实验不重跑。

Replay 只覆盖连续 F7–F17 的四层 Memory Attention 计算与缓存行为，不是在线因果质量、原生 SCMA、B2、Mate 80、CAT 或 E2E 证据。`artifacts/` 中的 Tensor、预测和采集 Manifest 只保留本地，不进入公开提交。

## 2. 输入与环境

在包含本目录及 `kvr01_pc_reuse` 的 worktree 根目录设置：

```bash
PYTHON=/path/to/project/python
SOURCE_WORKSPACE=/path/to/frozen/EfficientSAM2
DAVIS_ROOT=/path/to/DAVIS
KVR011=pc/structured_memory/kvr011_six_video
```

要求项目既有 PyTorch 环境、NumPy、Matplotlib、SAM2 代码、配置、checkpoint、DAVIS 2017 Val 及六视频 Phase-B P0 选择记录。不得为复现实验替换权重或数据。

- 采集：独立 GPU P1 因果推理，关闭 TF32，仅用于诊断资产，不计入性能。
- Replay：Windows PC CPU FP32，4 intra-op / 1 inter-op，`float32_matmul_precision=highest`，不使用 CUDA。
- 冻结算法与容差见 `KVR011_PROTOCOL.md`；固定输入身份和旧新批次限制也在其中登记。

## 3. 新四视频独立采集

仅当对应 `artifacts/<sequence>/` 不存在时执行；脚本拒绝覆盖已有采集。若失败，保留失败目录并使用新的独立 Run，不把部分资产混入正式采集。

```bash
for sequence in dog kite-surf goat soapbox; do
  "$PYTHON" "$KVR011/src/capture_val.py" \
    --source-workspace "$SOURCE_WORKSPACE" \
    --davis-root "$DAVIS_ROOT" --sequence "$sequence" || exit 1
done
```

每个视频要求 44 个 F7–F17 四层事件、对象 1、条件 Bank 不变、44/44 P0/P1 Block ID 一致及 44/44 流式 recent SMR 与真实 FIFO 最新 mask 集合一致。recent scores/V 只保存 SHA-256；SMR 仅保存 4096 质量值、204 个排名 ID 和 canonical IDs，不保存大型 recent 原始 Tensor。

## 4. 缓存失效、数值和 recent SMR

```bash
"$PYTHON" "$KVR011/src/run_replay.py" \
  --source-workspace "$SOURCE_WORKSPACE" --sequence new4 --mode validate

"$PYTHON" "$KVR011/src/run_replay.py" \
  --source-workspace "$SOURCE_WORKSPACE" --sequence new4 --mode numerical
```

`run_replay.py` 直接加载固定 KVR-01 的 Replay 实现，仅重定向新资产和结果位置，不改变算法、数值容差或计时循环。每个视频沿用：

- 1,916 项变体数值检查；
- 176 次 R1–R4 动态 Block ID 比较；
- 44 次 CPU R0 对采集 P1 Block ID 比较；
- 11 项缓存键失效／动态尾部检查。

新增 recent SMR 每视频 220 行：176 次同 CPU 后端 R1–R4 对 R0，以及 44 次 CPU R0 对采集 P1 的跨后端诊断。前者要求质量容差、Top-204 排名和集合全部通过；后者单独报告，不冒充同后端门。语义为 `softmax(recent_scores, -1).mean(4096 queries)` 后 `topk(204, largest=True, sorted=True)`，同时保存边界间隔、Recall、Jaccard 和 canonical IDs。

旧两视频没有本次流式 SMR 资产，标为 `MISSING`，不从哈希反推或伪造。

## 5. 正式性能实验

正式运行前确认无其他 Python 实验进程，并避开 Astra 的正式 PC 计时；脚本会记录 preflight，检测到冲突时停止。不得占用 Mate 80。

```bash
"$PYTHON" "$KVR011/src/run_replay.py" \
  --source-workspace "$SOURCE_WORKSPACE" --sequence new4 \
  --mode performance --rounds 3
```

每变体预热一次，三轮顺序为 `R0→R4`、`R4→R0`、`R0→R4`。每轮重新初始化 Bank，连续执行 11 帧。新四视频应产生 660 条逐帧记录，与旧 330 条合计 990 条。初始化计入累计成本，输入加载和内存采样不计入帧延迟。计时前后记录可得的 CPU 负载、频率和内存；温度及物理流量不可得时为 `UNKNOWN`。

## 6. 六视频统计与图

```bash
"$PYTHON" "$KVR011/src/verify_captures.py"
"$PYTHON" "$KVR011/src/analyze_results.py"

# 绘图只需 NumPy/Matplotlib，可使用已有的独立 Python；不得为此改变研究环境。
PLOT_PYTHON=/path/to/plot/python
"$PLOT_PYTHON" "$KVR011/src/plot_results.py"

"$PYTHON" "$KVR011/src/validate_results.py"
"$PYTHON" "$KVR011/src/build_manifest.py"
```

本次研究环境未安装 Matplotlib；统计分析已在原研究环境通过，绘图改用本机已有的独立托管 Python 完成，未安装新依赖。该环境差异只影响离线绘图，不影响模型计算或正式计时。

主要输出：

- `results/performance_paired_rounds.csv`：三轮配对、初始化、准备、Cross-Attention 与残差分解；
- `results/performance_cumulative_by_n.csv`：N=1…11 均值及逐轮累计值；
- `results/performance_incremental_r4_pairs.csv`：R4 相对 R1/R3；
- `results/video_level_paired_summary.csv`、`video_level_aggregate.json`：以视频为单位的六样本汇总；
- `results/mechanism_by_video.csv`、`mechanism_model.json`：P0 拓扑与真实 P1 缓存／延迟的机制对照；
- `results/kvr011_cumulative_absolute.png`；
- `results/kvr011_cumulative_paired_rounds.png`；
- `results/kvr011_video_level_summary.png`。

六视频先分别聚合三轮，再等权汇总。bootstrap 以视频为重采样单位，仅作探索性小样本区间；990 条逐帧记录不视为 990 个独立视频样本。理论 FLOPs、逻辑命中率和逻辑字节均不替代实测延迟。

## 7. 公开边界与固定输入

`validate_results.py` 检查 11,496 项数值检查、990 条性能记录、执行顺序、环境、新四视频 704 次同后端 SMR 比较、旧结果复制件逐字节一致及公开文件边界。

禁止提交：原始 Tensor、模型／权重、DAVIS、预测、凭证、本机绝对路径。`EVIDENCE_MANIFEST.json` 记录公开文件原始字节 SHA-256，不包含自身。历史失败见 `results/capture_failure_history.json`，不从正式结果中删除负面记录。
