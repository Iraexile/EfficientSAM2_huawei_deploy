# V3-MVP04 Phase A 复现说明

## 1. 固定输入与环境

从仓库 `C:/Users/hp/EfficientSAM2` 的 `pc/structured_memory/v3_temporal_reuse` 目录执行以下命令。

- 基准 Commit：`92f444f3d2268b24d6b57ef19a65d71003445d00`。
- 模型脚本：`C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe`，沿用 MVP03 的 PyTorch/CUDA 环境。
- 描述统计和独立 CSV 验证：托管 `python`，使用 NumPy 与 pandas。
- 必须已有 `../v3_predictive_memory/results/raw/phase_d_trace/`、`phase_d_predictions/`、`candidate_states/`，以及 MVP03 的 Phase A/C 汇总 CSV。MVP04 不复制、修改或重新采集这些大型资产。
- 冻结范围为 O1/Q2 × F7–F17 × L1–L3；协议与刷新表固定在 `configs/temporal_reuse.json`。

## 2. 按固定顺序复现

```bash
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.temporal_reuse
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.audit_memory_preparation
python -m src.analyze_results
python -m src.validate_results
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m unittest discover -s tests -t . -v
```

### 第一步：复用评价与真实紧凑 Replay

`src.temporal_reuse` 为每个当前 Frame×Layer Case 构造 256-Block 完整 Attention 参考，并分别回放 O1/Q2 当前集合及四种调度集合。

预期输出：

- `results/summary/temporal_reuse_metrics.csv`：264 行，即 2×4×33。
- `results/summary/temporal_reuse_trace_audit.csv`：66 行。
- `results/summary/temporal_reuse_cost_model.csv`：24 行，即 2 Trace×3 Layer×4 Policy。
- `results/correctness/temporal_reuse_validation.json`：`status=PASS`。

该步骤使用现有冻结 Q/K/V，不运行新视频，不采集 Tensor，不执行计时。O1 每层完整 Probe 会重新计算并逐位核对已有 Trace；Q2 集合直接读取冻结 Trace。相同选择集合的重复数值回放可在评价器内部复用结果，但这不是真实缓存系统。

### 第二步：Memory Preparation 只读审计

`src.audit_memory_preparation` 定位当前 SAM2 与紧凑 Replay 的源码锚点，记录四份源码 SHA-256，并对 33 个冻结状态计算逻辑字节。

预期输出：

- `memory_preparation_source_audit.csv`：7 项能力与 4 项源码 provenance。
- `memory_preparation_logical_bytes.csv`：33 行。
- `memory_preparation_audit_validation.json`：`status=PASS`。

该步骤不修改 vendor 源码，不实现缓存或 Kernel；逻辑字节不是 DRAM 流量。

### 第三步：描述统计

`src.analyze_results` 输出总体、逐层、逐复用年龄、F14 和最差 Case 表：

- `temporal_reuse_summary.csv`：总体组 n=33。
- `temporal_reuse_by_layer.csv`：逐层组 n=11。
- `temporal_reuse_by_age.csv`、`temporal_reuse_f14.csv`、`temporal_reuse_worst_cases.csv`。
- `temporal_reuse_analysis_facts.json`。

只做 Mean、样本 SD、P50、Min、Max 等描述统计；不执行推断统计，不生成图件。

### 第四步：独立 CSV/Trace 验证

`src.validate_results` 不执行模型，独立核对：

1. 所有选择 ID 等于固定调度的最近刷新帧 Trace，且无未来信息。
2. 集合指标、复用年龄、调用次数和含冷启动摊销公式。
3. 54 行上一调度帧复用与 Phase D T0 集合逐位等价。
4. F12–F17 的 36 个 R1 Case 与 Phase C 的 Output/Mass/Query 尾部六项指标一致。
5. F14 有 2 Trace×4 Policy×3 Layer=24 行。

预期 `results/correctness/temporal_reuse_independent_validation.json` 为 `status=PASS`。当前结果为 Phase C 最大绝对误差 0；集合指标最大绝对误差 `1.1102230246251565e-16`，仅来自 Jaccard 有理数 CSV 往返的一个 binary64 ULP，验证容差为 `1e-15`，选择 ID 本身仍要求逐位相等。

### 第五步：契约测试

四项测试必须全部通过：

- 刷新表及 F7 冷启动固定。
- 刷新帧精确、来源无未来信息。
- 非刷新帧不使用未调度的上一帧 Oracle。
- Recall/Jaccard/新增/替换计数符合集合定义。

## 3. 结果边界

- O1 成本是 MVP03 Phase A 的 A2−A1 快速均值，属于 probe-inclusive 增量路径代理，不是纯 Selector 成本。
- Q2 成本使用 Phase C 正式 F7 Selector CUDA 均值，并为每层计入一次 Metadata 初始化。
- 完整序列摊销分母固定 11 帧，同时保留逐帧 prefix 摊销；两者均不是新 Profiling 或端到端延迟。
- 相对完整 Attention 与相对当前 O1/Q2 紧凑输出的 Relative L2 是不同参考，不能混用。
- 技术 Case 不是独立视频样本，不支持跨视频、跨模型或跨硬件泛化。
- D3 质量 FAIL、MVP03 Selector 成本 FAIL 和完整 Repack/Projection 仍存在等历史结论不被本轮改写。
