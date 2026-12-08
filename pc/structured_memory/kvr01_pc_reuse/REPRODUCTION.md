# KVR-01 复现说明

## 1. 范围与边界

本目录归档五种条件 K/V 缓存策略的 PC Replay 源码、公开 CSV／JSON、两幅核心图、缓存接口和报告。`artifacts/` 中的模型输入、参考 Tensor、预测 Mask、选择事件及采集 Manifest 只在本地保留，不进入公开提交。

本轮只验证固定条件区域在连续 F7–F17 Replay 中的数值等价、缓存生命周期和 PC CPU 性能。Replay 使用采集的动态历史 Mask，不是重新运行的在线视频因果闭环，不提供 GT 分割质量、完整 MA 模块以外的端到端延迟、Mate 80 或 CAT 加速结论。

## 2. 私有输入与软件

准备以下本地路径变量，不要把其展开后的本机绝对路径写入公开文件：

```bash
PYTHON=/path/to/python
SOURCE_WORKSPACE=/path/to/EfficientSAM2
P0_VAL=/path/to/phase_b/raw/val/U50-S64
DAVIS_ROOT=/path/to/DAVIS
KVR01=pc/structured_memory/kvr01_pc_reuse
```

要求：

- Python 3、NumPy、PyTorch；绘图另需 Matplotlib。
- `$SOURCE_WORKSPACE` 含既有 `v3_practical_u50` 运行代码、SAM2 代码、配置与 checkpoint。
- `$P0_VAL` 含 CAT-00 固定的六个 Val 视频 P0 选择记录。
- `$DAVIS_ROOT` 为本地 DAVIS 2017 Val 数据。
- 正式 Replay 固定 CPU、FP32、四个 intra-op 线程、一个 inter-op 线程、`float32_matmul_precision=highest`，不使用 CUDA。

采集身份和已有 P0 来源见 `results/sample_selection.json`、`results/*_capture_validation.json`。P0 拓扑仅用于预登记选样，不冒充实际 SCMA 在线 IDs。两个新采集序列来自各自独立的 P1 因果采集；Replay 不混用其他 Run。

## 3. 既有 P0 并集分析与冻结选样

在包含本目录的 worktree 根目录执行：

```bash
"$PYTHON" "$KVR01/src/analyze_union.py" --source "$P0_VAL"
```

输出六视频逐层累计并集、首次出现 Block、命中率、拓扑及理论投影成本。性能前冻结规则为：对象 1、F7–F17、四层，按 N=11 平均累计并集比例选择最小和最大视频；平局依次比较首帧后命中率和视频名。冻结结果为 `bike-packing` 与 `drift-straight`。

## 4. 最小真实 P1 资产采集

仅当本地 `artifacts/<sequence>/` 不存在时执行；脚本会拒绝覆盖已有采集：

```bash
"$PYTHON" "$KVR01/src/capture_val.py" \
  --source-workspace "$SOURCE_WORKSPACE" --davis-root "$DAVIS_ROOT" \
  --sequence bike-packing
"$PYTHON" "$KVR01/src/capture_val.py" \
  --source-workspace "$SOURCE_WORKSPACE" --davis-root "$DAVIS_ROOT" \
  --sequence drift-straight
```

采集只用于诊断，不计入性能。每个视频要求 44 个 F7–F17 四层选择事件、完整 Replay 输入和参考输出。有效条件输入取 F7 中保持不变的 F0 派生区域；原始 F0 MA 输入未保存，这一限制在报告中明确保留。

## 5. 结构、数值与性能实验

缓存键失效及动态尾部检查：

```bash
"$PYTHON" "$KVR01/src/run_replay.py" \
  --source-workspace "$SOURCE_WORKSPACE" --sequence both --mode validate
```

完整数值实验：

```bash
"$PYTHON" "$KVR01/src/run_replay.py" \
  --source-workspace "$SOURCE_WORKSPACE" --sequence both --mode numerical
```

预期每个视频 1,916 项变体数值检查、176 次动态 ID 比较及 44 次 CPU R0 对采集 P1 ID 比较。容差固定 `atol=rtol=1e-4`，同时保留逐位一致、最大绝对误差、Relative L2、violations 和非有限值。

正式性能实验：

```bash
"$PYTHON" "$KVR01/src/run_replay.py" \
  --source-workspace "$SOURCE_WORKSPACE" --sequence both \
  --mode performance --rounds 3
```

每个变体先在正式计时前预热一次。三轮按 `R0→R4`、`R4→R0`、`R0→R4` 交替执行；每次运行重新初始化 Bank，并连续执行 F7–F17。输入文件加载在帧计时边界之外；初始化单独记录并计入累计成本。每个视频应得到 `3×5×11=165` 条原始逐帧记录，两个视频共 330 条。进程内存采样在计时边界之外。

首次性能尝试曾因 Windows `GetProcessMemoryInfo` ctypes 签名不完整而在首条正式记录追加前失败；没有可用样本。修正句柄及函数签名、独立 smoke 通过后，完整重跑协议。详情见 `results/performance_failure_history.json`。

## 6. 统计、绘图与公开交付校验

```bash
"$PYTHON" "$KVR01/src/analyze_results.py"
"$PYTHON" "$KVR01/src/plot_results.py"
"$PYTHON" "$KVR01/src/validate_results.py"
"$PYTHON" "$KVR01/src/build_manifest.py"
```

主要输出：

- `results/performance_aggregate.json`
- `results/performance_run_summary.csv`
- `results/performance_paired_rounds.csv`
- `results/performance_cumulative_by_n.csv`
- `results/theoretical_condition_projection_by_n.csv`
- `results/kvr01_amortization.png`
- `results/kvr01_theoretical_projection.png`
- `results/deliverable_validation.json`
- `EVIDENCE_MANIFEST.json`

实测累计成本包含初始化；实际交叉点要求同一 N 下三轮均快于 R0。理论表只覆盖条件 K/V dense Projection，不得解释为延迟 break-even。逻辑载荷、已分配缓存和进程 Working Set 高水位分别报告，不能互相替代。

## 7. 公开归档检查

允许提交：源码、报告、复现脚本、CSV／JSON 摘要、哈希和核心图片。

禁止提交：`artifacts/`、模型／权重、原始 Tensor、DAVIS 数据、预测 Mask、凭证及本机绝对路径。`src/validate_results.py` 会检查数值覆盖、330 条正式样本、交替顺序、关键环境和公开文件边界；`EVIDENCE_MANIFEST.json` 记录公开文件的原始字节 SHA-256，不包含自身。
