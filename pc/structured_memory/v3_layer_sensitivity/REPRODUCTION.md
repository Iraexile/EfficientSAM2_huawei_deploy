# V3-MVP02 Reproduction

## 1. 范围与基线

- 工作区根目录：`C:\Users\hp\EfficientSAM2`
- 分支：`research/v3-layer-sensitivity-mvp02`
- MVP01 基线：`e6b330e5eb49ba955982d806d0b70f757f08a3d4`
- Phase D 起始远程基准：`6b43da8839da67808b8004f1971d8f80360e3d74`
- 授权范围：Phase A/B/C，以及 Phase D 的 D1 `[192,192,192,192]`、D2 `[160,160,160,160]`、D3 `[256,128,128,128]` 三条闭环；D0 复用 E0 基线。

不得修改 MVP01 归档文件或 A/B/C 原始报告及数据。本流程没有 C4、Profiling、训练、Selector 开发、Kernel 或移动端步骤。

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

## 8. Phase D：三条授权闭环

执行 D0 控制和 D1/D2/D3，不添加其他预算：

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_layer_sensitivity/run_phase_d.py
```

固定 Top-K SMR、O1、4×4 Block、bedroom18、18 帧。大型原始数组写入本地 `results/closed_loop/raw/`，由 `.gitignore` 排除，不上传。

在 Git Bash 中生成严格分析、D01–D08 并复检：

```bash
export NATURE_FIGURE_SCRIPTS="C:\Users\hp\AppData\Roaming\kimi-desktop\daimon-share\daimon\skills\nature-figure\scripts"
python pc/structured_memory/v3_layer_sensitivity/analyze_phase_d.py
python "$NATURE_FIGURE_SCRIPTS/validate_figure.py" \
  pc/structured_memory/v3_layer_sensitivity/analyze_phase_d.py --strict
python pc/structured_memory/v3_layer_sensitivity/qa_figures.py D
```

关键预期：

- 执行／正确性为 PASS，但 D1/D2/D3 的质量门槛均为 FAIL；两者不可混用。
- D0 与 P0 的最终 Mask、与 MVP01 E0 的 Mask/Logits 逐位一致；64 项生成 FIFO、44 项消费 FIFO 逐位一致，条件 Memory 不变。
- D0/D1/D2/D3 的 O1 probes 为 0/44/44/33；D2/D3 每帧条件 Token 都严格为 10240。
- 三条候选 Mean IoU 为 0.940519、0.880534、0.947803，Min IoU 为 0.692722、0.702824、0.694780，均未达到 Mean≥0.98、Min≥0.90。
- D3−D2 Mean IoU 差为 +0.0672692436，Min IoU 差为 -0.0080440089；平均改善不代表质量合格。
- 严格数据包含 72 个逐帧行、176 个层行、44 个计算行和 11 个配对帧；八张 D 图 QA 全部通过。

完整数值见 `results/closed_loop/validation.json`、`strict_d_validation.json` 和 `paired_comparison.json`。没有 Profiling 或加速结论。

## 9. 最终汇总

Phase A 脚本会写 Phase A 根摘要，因此完整复现的最后一步必须重新聚合 A/B/C/D：

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_layer_sensitivity/validate_all.py
```

预期 JSON：A、B、C、D、figure_qa、unit_tests 全为 true，根 `validation_summary.json::status` 为 `PASS`。该根 PASS 只表示执行、正确性、数据完整性和 QA 通过；`phase_d` 必须为 `EXECUTED / ALL CANDIDATES FAILED QUALITY GATE`，`c4` 为 `NOT RUN`，`profiling_or_speedup_conclusion` 为 `NONE`。

图件目视检查说明位于 `figures/qa/B_VISUAL_QA.md`、`C_VISUAL_QA.md` 和 `D_VISUAL_QA.md`。超过 3 MB 的 PNG 只能先生成临时小体积副本再目视读取，不能覆盖原图；辅助脚本为 `figures/qa/prepare_visual_previews.py`，临时 previews 不提交。

## 10. 停止条件

Phase D 三条授权候选已完成，全部质量失败。当前没有值得直接进入低成本 Selector 开发的质量合格 Oracle 参考。不要自动增加预算组合、执行 C4 或进入 Profiling／Selector／系统阶段；后续工作必须重新授权。

所有质量数值是相对 E0 的一致性，不是 GT 准确率；wall time 仅用于运行记录，不是 Profiling。任何后续提交只暂存本任务文件，并在 push 后使用 `git ls-remote` 核对远程 SHA。
