# V3 Feasibility-First 复现说明

## 1. 固定身份与范围

- 基准 Commit：`8e238e8c71d9b0264f537aaf2cf9383b8b6857a1`。
- 分支：`research/v3-feasibility-first`。
- 协议：`EXPERIMENT_PROTOCOL.md`；机器可读配置：`configs/protocol.json`。
- 质量：DAVIS 2017 Semi-supervised 480p Val 30 视频，G0/E0/U50/D2/D3/D1/D4。
- 硬件：Mate 80 / Kirin 9020 CPU/NPU；无真实连接时标记 BLOCKED，不使用 GPU 代替。
- 保留 MVP01–MVP04 历史结论，不在本轮全面复测 SVD、QUEST、Prefetch、缓存或 Temporal Reuse。

所有命令从仓库根目录 `C:/Users/hp/EfficientSAM2` 执行。模型运行使用 `pc/.venv/Scripts/python.exe`；数据与官方评价使用受管 `python`。大型数据、预测、依赖和 Tensor 不提交 Git。

## 2. 数据校验

用户提供 ZIP：`DAVIS-2017-trainval-480p.zip`。

- SHA-256：`e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492`。
- 解压根：`pc/outputs/davis2017/DAVIS`。
- 清单生成：

```bash
python pc/structured_memory/v3_feasibility_first/src/dataset_manifest.py \
  --davis-root pc/outputs/davis2017/DAVIS
```

已通过：90 视频、6,208 帧；Val 为 30 视频、1,999 帧、61 个首帧对象。图像/标注可解码，帧名、尺寸和对象 ID 一致。`manifests/dataset_manifest.json` SHA-256：

`2a12395fe00289f6ca536106eb054e421ad48e330ac80eb538b58206d1536d22`

Train Smoke 严格按清单字典序选择 `bear`（单目标）和 `bmx-bumps`（多目标），未使用模型输出选样。

## 3. 固定官方评价器

评价器 Commit：`ac7c43fca936f9722837b7fbd337d284ba37004b`；Tree：`6f20a51f2d1aaa74ac0eaa60fb7e36cf1f54dea5`。

仅通过 GitHub Contents API 恢复半监督评价所需 14 个源码文件。逐字计算 Git blob SHA-1 并校验；清单为 `manifests/evaluation_source.json`。已有源码可离线复核：

```bash
python pc/structured_memory/v3_feasibility_first/src/bootstrap_evaluation.py --verify-only
```

独立依赖安装目录不入 Git：

```bash
python -m pip install --target pc/vendor/davis2017-evaluation-deps \
  --no-deps --disable-pip-version-check --only-binary=:all: \
  opencv-python-headless scikit-image networkx imageio tifffile lazy_loader
```

运行 GT-as-prediction 对照、上游 void-mask 单元控制及两个 Train Smoke 的真实官方评价：

```bash
python pc/structured_memory/v3_feasibility_first/src/validate_evaluation.py \
  --davis-root pc/outputs/davis2017/DAVIS \
  --evaluator pc/vendor/davis2017-evaluation \
  --dependency-dir pc/vendor/davis2017-evaluation-deps
```

GT 对照要求官方全局与全部 30 视频的 J/F 均为 1。Train Smoke 的 PASS 只表示官方 API 成功、对象完整且数值有限，不设置精度门槛。官方 semi-supervised 全局范围排除首尾帧。

Windows 下上游 `_get_all_elements` 使用 `split('/')` 提取帧名，会把反斜杠路径误作帧 ID，进而可能将 GT 当作预测读取。`src/evaluation_compat.py` 仅适配返回的帧 ID 为 `Path(path).stem`，不修改固定的 14 个官方源码，也不改变 mask、评价顺序或 J/F 算法；进程内 API 与 `src/official_cli_windows.py` 启动的官方 CLI 均安装该适配。Train Smoke 额外要求帧名为纯 `00000` 形式、官方 `Results.read_masks` 读回与逐张预测 PNG 构造的对象 mask 逐位一致、预测与 GT 不完全相同，并以独立 NumPy IoU 逐对象对齐官方 J 均值，防止错误读文件再次产生伪 1 分。官方 CLI 在 Windows 文本句柄下生成的两份 CSV 会出现 `CRCRLF`；兼容入口仅在官方计算返回后将其规范化为 LF，不改变字段、数值、行序或算法，报告哈希均对应规范化后的交付字节。

## 4. 开发正确性门

```bash
pc/.venv/Scripts/python.exe \
  pc/structured_memory/v3_feasibility_first/src/run_development.py \
  regression --davis-root pc/outputs/davis2017/DAVIS

pc/.venv/Scripts/python.exe \
  pc/structured_memory/v3_feasibility_first/src/run_development.py \
  train-smoke --davis-root pc/outputs/davis2017/DAVIS
```

`bedroom18` E0 与历史 `D0_E0.npz` 的全部 18 帧 masks/logits 逐位一致：

- masks SHA-256：`3de9ce13b691abba0f098582b38ac60fe608e91377356e250ceb21a6c3e13a7a`。
- logits SHA-256：`fc7849f5becb64126380b5d3a3134cb7245f54480477210ee96355741fc0dacd`。

适配器对每个对象自己的五项 FIFO 栈逐层重建掩码，修复原生 bypass 只按循环末尾对象重建的问题；vendor 源码未修改。多目标 packed PNG 使用 `non_overlap_masks=True`。

模型会警告缺少 `sam2._C` 并跳过 hole filling；这与历史基线一致，未隐藏或另行补装后处理。

## 5. Track A 正式运行

```bash
pc/.venv/Scripts/python.exe \
  pc/structured_memory/v3_feasibility_first/src/run_track_a.py \
  --davis-root pc/outputs/davis2017/DAVIS
```

可用 `--sequences bike-packing --configs E0,D4` 做正式子集预检；其结果与全量任务身份一致，完成且哈希匹配后可跳过。

执行约束：

1. 每个视频先运行 E0，再独立运行其余配置；候选 O1 只读取自身当前状态。
2. 首帧 GT 初始化，后续 GT 不进入推理；F7 起条件帧裁剪，完整视频。
3. FP32，cuDNN/matmul TF32 均关闭。
4. E0 与候选的 logits、Memory Encoder 输出和 FIFO 参考仅在当前视频内保留，逐帧比较后释放；不把七套完整视频 Tensor 全落盘。
5. 任务身份包含 Phase/Config/Video/对象、配置哈希、源码哈希与输入清单哈希。
6. 预测先写 `.partial`，验证全部帧、对象、尺寸及哈希后原子发布。只有 `run_summary.json` 为 PASS 且任务身份和已发布预测哈希匹配才跳过。
7. 运行时 PASS 不是质量 PASS；低质量不会提前终止其他视频。

主要证据位于 `results/raw/track_a/<Config>/<Video>/`：任务、运行摘要、选择事件、全部 Attention 输入 Shape、启用区间实际 Nk/FLOPs、相对 E0 的逐帧指标及 FIFO 漂移。

详细选择事件的原始 JSON 保留在本地。为控制 Git 体积，提交使用经解压逐字验证的确定性 `.json.gz`：

```bash
python pc/structured_memory/v3_feasibility_first/src/compress_evidence.py
```

压缩清单为 `manifests/evidence_compression.json`；原始 JSON 不删除，但由本目录 `.gitignore` 排除。

## 6. 官方质量与统计

完整矩阵完成后：

```bash
python pc/structured_memory/v3_feasibility_first/src/evaluate_track_a.py \
  --davis-root pc/outputs/davis2017/DAVIS \
  --evaluator pc/vendor/davis2017-evaluation \
  --dependency-dir pc/vendor/davis2017-evaluation-deps

python pc/structured_memory/v3_feasibility_first/src/analyze_track_a.py
```

每个配置使用独立、全新的 `results/evaluation_workspace/track_a/<Config>`，防止官方 CSV 缓存混用。另用固定官方 `db_eval_iou` / `db_eval_boundary` 计算：

- `official_semisupervised`：排除首尾帧；官方排行榜范围。
- `complete_video`：F0–末帧；包含首帧提示，仅作诊断。
- `f7_to_end`：F7–末帧；结构化选择启用区间，仅作诊断。

三个范围均使用官方 semi-supervised 的 `void_pixels=None` 语义。统计以视频为单位，10,000 次配对 Bootstrap，seed=20261204。官方全局对象宏平均与视频宏平均严格分开。理论 FLOPs 不替代设备时间。

## 7. Track B 连接与资产审计

```bash
python pc/structured_memory/v3_feasibility_first/src/audit_hardware.py
```

该命令实际调用 HDC `list targets`，保存退出码、目标数量、输出哈希和既有资产哈希，不公开设备序列号。空目标列表时 CPU/NPU 均为 BLOCKED，历史 CANN/MindSpore Lite/P1/P4 资产只作背景，不晋升为本轮紧凑 Shape 性能结果。

设备可用后，仍须先通过数值正确性，再按协议执行真实紧凑连续 K/V、零在线 Selector、固定 ID、单层与串行四层、预准备与完整数据准备分离、ABBA/3 轮/原则上每轮 10 样本，并保存原始计时、频率和温度。

## 8. 交付与提交

核心报告：

- `V3_FEASIBILITY_A_DAVIS_QUALITY.md`
- `V3_FEASIBILITY_B_HARDWARE.md`
- `V3_FEASIBILITY_C_JOINT_DECISION.md`

完成统计后生成 Track A/C 报告，并执行跨文件验收：

```bash
python pc/structured_memory/v3_feasibility_first/src/generate_core_reports.py
python pc/structured_memory/v3_feasibility_first/src/validate_delivery.py
```

最终只暂存 `pc/structured_memory/v3_feasibility_first/` 中允许交付的源码、协议、CSV/JSON 证据、报告和核心图件；不暂存数据、预测、依赖或仓库其他脏文件。

```bash
git -c core.whitespace=cr-at-eol diff --cached --check
```

独立 Commit 后推送 `archive-target` 的 `research/v3-feasibility-first`，分别用本地 `git rev-parse HEAD` 与远程 `git ls-remote archive-target refs/heads/research/v3-feasibility-first` 回读完整 SHA。
