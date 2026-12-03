# V3-MVP02 Reproduction

## 1. 范围与基线

- 工作区根目录：`C:\Users\hp\EfficientSAM2`
- 分支：`research/v3-layer-sensitivity-mvp02`
- MVP01 基线：`e6b330e5eb49ba955982d806d0b70f757f08a3d4`
- 授权范围：Phase A/B/C；Phase D 未授权、未执行。

不得修改 MVP01 归档文件。本流程没有 Profiling、训练、Selector 开发、Kernel 或移动端步骤。

## 2. 本地输入

以下输入保留在工作区，不由本目录重新生成：

1. `pc/checkpoints/sam2.1_hiera_tiny.pt`；
2. `pc/golden/video18/00000.jpg` 至 `00017.jpg`；
3. `pc/vendor/Efficient-SAM2/` 实际执行源码与 SAM2.1 Tiny 配置；
4. P0 Top-K 参考输出和冻结 FIFO／Mask；
5. `pc/structured_memory/gpu_fine_profile/dynamic_models/` 下 24 组 `dynamic_{topk,mtp}_f{007,012,017}_l{0..3}` Replay。

`evidence_hashes.csv` 记录 147 个只读输入的字节数和 SHA-256。权重、视频、NPY/BIN 和大型 NPZ 不上传。

## 3. 环境

模型运行使用 `pc/.venv/Scripts/python.exe`。已验证环境为 Python 3.12.16、PyTorch 2.11.0+cu128、CUDA 12.8、NVIDIA GeForce RTX 5070 Ti Laptop GPU；TF32 关闭。完整信息见 `environment.txt`。

绘图使用工作区托管 `python`，需要 Matplotlib、NumPy、Pandas、Pillow；PDF QA 需要 PyMuPDF 及其 PyMuPDFb 二进制依赖。`NATURE_FIGURE_SCRIPTS` 指向本机 `nature-figure/scripts`。

## 4. 单元测试

从仓库根目录运行：

```bash
pc/.venv/Scripts/python.exe -m unittest discover \
  -s pc/structured_memory/v3_layer_sensitivity/tests \
  -t pc/structured_memory/v3_layer_sensitivity -v
```

预期：3 tests，OK。覆盖预算校验、坐标契约和全部冻结历史 Mask 映射。

## 5. Phase A：结构、权重与正确性

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_layer_sensitivity/run_phase_a.py
```

输出：

- `results/summary/` 结构、参数独立性和权重谱；
- `results/correctness/phase_a_full_control.json`；
- `phase_a_frozen_budget_checks.json`；
- `phase_a_online_budget_check.json`。

关键预期：18 帧 E0 Mask、64 项生成 FIFO、44 项消费 FIFO 逐位一致；四个 F7 预算 Case 的实际 Nk 为 7192/8216/7704/9240；全量层直接重算逐位一致。

## 6. Phase B：复用 24 组冻结 Replay

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_layer_sensitivity/run_phase_b.py
```

该步骤不生成新视频 Trace。大型逐 Query 数组写入本地 `results/attribution/raw/`，被 `.gitignore` 排除。

在 Git Bash 中生成严格表格与图：

```bash
export NATURE_FIGURE_SCRIPTS="C:\Users\hp\AppData\Roaming\kimi-desktop\daimon-share\daimon\skills\nature-figure\scripts"
python pc/structured_memory/v3_layer_sensitivity/analyze_phase_b.py
python pc/structured_memory/v3_layer_sensitivity/qa_figures.py B
python "$NATURE_FIGURE_SCRIPTS/validate_figure.py" \
  pc/structured_memory/v3_layer_sensitivity/analyze_phase_b.py --strict
```

预期：24/24 完整输出逐位一致；来源 Mass 最大求和误差小于 `1e-6`；48 个 Case-budget 恒等式最大误差小于 `1e-5`；Projection 上界违规为 0。B01/B07/B08/B09 保留经目视审核的范围带边缘警告，不能有 FAIL。

## 7. Phase C：八个单层干预

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_layer_sensitivity/run_phase_c.py
```

该步骤执行普通 E0、详细 E0 和 8 个 Only-L0/L1/L2/L3 运行。大型张量写入本地 `results/sensitivity/raw/`，不上传。

```bash
export NATURE_FIGURE_SCRIPTS="C:\Users\hp\AppData\Roaming\kimi-desktop\daimon-share\daimon\skills\nature-figure\scripts"
python pc/structured_memory/v3_layer_sensitivity/analyze_phase_c.py
python pc/structured_memory/v3_layer_sensitivity/qa_figures.py C
python "$NATURE_FIGURE_SCRIPTS/validate_figure.py" \
  pc/structured_memory/v3_layer_sensitivity/analyze_phase_c.py --strict
```

预期：普通／详细 E0 控制逐位一致；8/8 候选的干预前特征逐位一致、条件 Memory 不变；每次恰有一个目标层 O1 probe；F7/F14 实际 Nk 为 7192/7220；无空 Mask 或新增完全目标丢失。

## 8. 最终汇总

Phase A 脚本会写 Phase A 根摘要，因此完整复现的最后一步必须重新聚合 A/B/C：

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_layer_sensitivity/validate_all.py
```

预期 JSON：A、B、C、figure_qa、unit_tests 全为 true，根 `validation_summary.json::status` 为 `PASS`。

图件目视检查说明位于 `figures/qa/B_VISUAL_QA.md` 和 `C_VISUAL_QA.md`。超过 3 MB 的 PNG 只能先生成临时小体积副本再目视读取，不能覆盖原图；辅助脚本为 `figures/qa/prepare_visual_previews.py`。

## 9. 停止条件

不要执行 Phase D B75、等预算 Layer-aware 闭环或 C4，除非审核后明确授权。当前所有质量数值是相对 E0 的一致性，不是 GT 准确率；wall time 仅用于运行记录，不是 Profiling。任何后续提交只暂存本任务文件，并在 push 后使用 `git ls-remote` 核对远程 SHA。
