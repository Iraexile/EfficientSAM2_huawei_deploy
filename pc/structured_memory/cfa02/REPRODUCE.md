# CFA-02 复现说明

## 固定身份

- 基线：`d1a5e210bd2e3e9a5385e52eed0dac78c510745e`
- 项目 Python：PyTorch 2.11.0+cu128，但仅使用 CPU；FP32 highest；intra=4、interop=1。
- 输入：KVR-01.1 原始 P1 captures 中的 dog、kite-surf、goat、soapbox，F07/F08/F17，对象 1。
- 缺失：bike-packing、drift-straight 原 P1 captures。不得把 KVR-02 原生捕获作为等价替代。
- 模型和私有 NPZ 不上传。`run_ab/evidence/input_inventory.json` 记录逐文件 SHA-256，`EVIDENCE_MANIFEST.json` 记录本轮私有输出 SHA-256。

设 `$WORK` 为包含固定源码、checkpoint 和 vendor/Efficient-SAM2 的原研究环境，`$ASSETS` 为原 P1 artifacts 目录，`$OUT` 为本目录，`python` 为项目环境解释器。所有路径由运行者本地提供，公开材料不含本机绝对路径。

## 1. 合成结构测试

```bash
python "$OUT/src/test_primitives.py"
```

覆盖 τ=1、Top-K、支持质量、原子映射、空组/断连拒绝、递归 DP 小网格穷举、迁移增量一致性和 Scatter 原坐标。

## 2. A/B 正式运行

```bash
python "$OUT/src/run_ab.py" \
  --workspace "$WORK" --assets "$ASSETS" \
  --out "$OUT/run_ab" --private "$OUT/private/run_ab"
```

默认仅处理实际存在且通过清单契约的四视频。不得删除缺失登记来生成“六视频”结果。每个 Query chunk=64；跨状态不保留完整注意力矩阵。公开 CSV 是聚合证据，私有支持/Q/K/V/计划 NPZ 留本地。

## 3. CFA-01 原样本复核

```bash
python "$OUT/src/validate_cfa01.py" \
  --cfa01 "$WORK/pc/structured_memory/cfa01/evidence" \
  --cfa00 "$WORK/pc/structured_memory/cfa00/evidence" \
  --private "$OUT/private/run_ab" \
  --out "$OUT/run_ab/evidence/cfa01_reproduction.json"
```

## 4. C 数值门

```bash
python "$OUT/src/run_c.py" \
  --workspace "$WORK" --assets "$ASSETS" \
  --ab "$OUT/run_ab/evidence" --private "$OUT/private/run_ab" \
  --out "$OUT/run_c"
```

当前证据下会在 dog F07 固定候选 L2 的 τ=100% 串行 MA 数值门停止。不要把 pilot 目录中的探索计时当作正式性能结果。

## 5. 聚合与绘图

聚合脚本另需 NumPy 和 Matplotlib：

```bash
python "$OUT/src/analyze.py" \
  --ab "$OUT/run_ab/evidence" --c "$OUT/run_c" \
  --private "$OUT/private/run_ab" --out "$OUT/evidence"
```

## 6. 公开检查与 Manifest

```bash
python "$OUT/src/validate_artifact.py" --root "$OUT"
```

公开检查拒绝 Tensor/模型/预测扩展、凭证模式和本机绝对路径。Manifest 同时记录公开文件与本地私有 NPZ 的哈希；私有文件仅用于本地核验，不进入 Git。
