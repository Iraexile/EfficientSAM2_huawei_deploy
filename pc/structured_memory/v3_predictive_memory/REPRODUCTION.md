# V3-MVP03 复现说明

## 环境

- Windows 11，Python 3.12.16。
- 模型环境：`pc/.venv/Scripts/python.exe`。
- 图件与表格分析环境：Kimi 托管 `python`，使用 NumPy、pandas 和 Matplotlib。
- PyTorch 2.11.0+cu128，CUDA 12.8。
- NVIDIA GeForce RTX 5070 Ti Laptop GPU。
- 基准 Commit：`649f547f2fdefc78c7ea4fa730f8de99a0a8da96`。

具体版本与单点硬件信息见 `results/summary/phase0_environment.json`。当前环境无法使用 `nvidia-smi`，因此 Phase A 的温度和频率记录为 N/A，不以 Phase 0 环境记录冒充 Profiling 采样。

## Phase 0

从仓库根目录执行：

```bash
pc/.venv/Scripts/python.exe -m unittest discover \
  -s pc/structured_memory/v3_predictive_memory/tests \
  -t pc/structured_memory/v3_predictive_memory -v
```

```bash
cd pc/structured_memory/v3_predictive_memory
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.phase0_inventory
```

第二个命令会重新读取并哈希约 5.56 GB 的历史文件，但不会执行模型或修改历史结果。逐文件结果写入 `results/summary/phase0_asset_inventory.jsonl`。

## Phase A

以下命令均从 `pc/structured_memory/v3_predictive_memory` 执行。必须保持顺序；只有固定 ID 等价门通过后才允许计时。

### 1. D3 状态补采与固定 ID 等价验证

```bash
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.d3_replay --mode online
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.d3_replay --mode fixed
```

大型状态写入未跟踪的 `results/raw/`。门控结果为 `results/correctness/phase_a_replay_gate.json`。

### 2. 单层快速筛选与正式 ABBA

```bash
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.phase_a_timing
```

快速筛选固定 360 个样本；正式部分固定 360 个样本。A2 包含完整 probe、继承 O1/O2 评分和标量同步成本，不与 A1 混合。

### 3. 真实视频边界

```bash
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.phase_a_video
```

每个 Variant 运行 3 次，每次 18 帧；F0 不调用 Memory Attention，F1–F17 共 17 次。该脚本比较 E0、D3-Fixed-ID 和 D3-Online-O1，不执行 Phase E 新候选闭环。

### 4. 独立阶段诊断和 Profiler

```bash
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.phase_a_stages
```

显式阶段路径先与 `condition_forward` 做逐位核对。每阶段同步和 Profiler 插桩均独立于正式 ABBA 时间；Allocation 不可可靠单拆时记为 N/A。

### 5. 图件、QA 与跨结果一致性

```bash
python src/plot_phase_a.py
python -m src.phase_a_validate
```

图件输出到 `figures/phase_a_single_layer.*`。科研图件 QA 使用 Nature Figure 技能提供的校验器，对源码、Panel Alignment、PDF 字号和碰撞分别检查；保留 JSON/overlay 诊断文件。

### 6. 全部数学契约测试

```bash
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m unittest discover -s tests -t . -v
```

Phase A 总体验证为 `results/correctness/phase_a_validation.json`，报告为 `reports/V3_MVP03_A_PC_PROFILING.md`。

## Phase B

以下命令均从 `pc/structured_memory/v3_predictive_memory` 执行。模型诊断使用项目环境，汇总和图件使用托管 `python`。

```bash
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.phase_b_skewing
python src/analyze_phase_b.py
python src/plot_phase_b.py
```

第一个命令补采或读取 F7–F9 校准与 F12–F17 评价的 30 个 RoPE 后状态，固定 L1–L3、B0/B1/B2、r=32/64。大型 Tensor 和基写入未提交的 `results/raw/`；评价结果为 108 行，完整变换检查为 21 项。

图件输出到 `figures/phase_b_skewing.*`，严格分析包位于 `reports/phase_b/`，主报告为 `reports/V3_MVP03_B_SKEWING.md`。条件内部 Softmax 仅为诊断，不是完整 O1 Mass；本阶段没有真实紧凑 Replay 或耗时结论。

## 后续阶段的强制顺序

1. Phase C：先验证条件帧投影 Key/Metadata 的跨帧不变性，再执行 QUEST 与低维残差实验。
2. Phase D：分离 O1 与低成本 Selector Trace，仅做严格因果预测与缓存仿真。
3. 每阶段独立验证、提交、推送并回读远程 SHA；不执行 Phase E。
