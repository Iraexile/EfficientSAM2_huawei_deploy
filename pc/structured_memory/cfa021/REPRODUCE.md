# CFA-02.1 复现说明

## 固定身份与边界

- 父成果：`56a9669d14858ee905df83f054c7dcf9e5eb782b`；原 `cfa02` 目录保持不变。
- 本目录仅包含修订源码、公开聚合结果和私有文件哈希，不包含 Tensor、模型、数据集、预测或本机路径。
- 仅使用 dog、kite-surf、goat、soapbox 的原 KVR-01 P1 固定资产；bike-packing、drift-straight 仍缺失。不得用 KVR-02 的不同 schema 捕获替代。
- 项目 Python：PyTorch CPU，FP32 highest，intra=4、interop=1。无 Mate 80、无新 Kernel、无完整视频质量伪结论。

设 `$WORK` 为原研究环境，`$ASSETS` 为原 P1 artifacts，`$BASE` 为父成果 `cfa02` 目录，`$OUT` 为本目录，`python` 为项目环境解释器。

## 1. P0 最小回归

```bash
python "$OUT/src/p0_regression.py" \
  --workspace "$WORK" --assets "$ASSETS" \
  --private-ab "$BASE/private/run_ab" --old-run-c "$BASE/src/run_c.py" \
  --out "$OUT/p0" --private "$OUT/private/p0"
```

非恒等 Projection 和非零 bias 的合成用例要求 grouped 与 dense 合计仅调用两次 Projection；真实 dog F07 L2 回归要求修复路径各层一次 Projection，τ=1 串行 MA 与 B0 bitwise 一致，并核验 S64 和真实 recent/SMR。私有 NPZ 仅留本地。

## 2. 全量 τ=1 数值门

```bash
python "$OUT/src/run_c.py" \
  --workspace "$WORK" --assets "$ASSETS" \
  --ab "$BASE/run_ab/evidence" --private "$BASE/private/run_ab" \
  --out "$OUT/gate" --gate-only
```

必须覆盖四视频、12 固定状态、两候选、三种 MA 层配置，共 72 项串行检查。只有 `numerical_gate=PASS` 才能运行正式计时。

## 3. P1 修正与敏感性

```bash
python "$OUT/src/p1_correct.py" \
  --ab "$BASE/run_ab/evidence" --private "$BASE/private/run_ab" --out "$OUT/p1"
python "$OUT/src/summarize_p1.py" --p1 "$OUT/p1" --out "$OUT/p1/p1_aggregates.json"
```

修正 `logical_tokens=C×key_side²`，补充每组一次 KV 逻辑加载和初始 DP+迁移总规划时间，并保留全部原分组和成本断言。

## 4. 正式 ABBA

```bash
python "$OUT/src/run_c.py" \
  --workspace "$WORK" --assets "$ASSETS" \
  --ab "$BASE/run_ab/evidence" --private "$BASE/private/run_ab" \
  --out "$OUT/run_c_formal" --gate-report "$OUT/gate/decision.json"
python "$OUT/src/analyze.py" \
  --c "$OUT/run_c_formal" --ab "$BASE/run_ab/evidence" \
  --p1 "$OUT/p1" --out "$OUT/analysis"
```

每个 Self/四层 MA 组合预热后执行三轮 ABBA。`timing.csv` 保留逐次样本，`paired.csv` 保留逐轮配对差；Oracle/归约/规划成本另列，不能与模块时间拼接成 E2E。正式运行应独占 CPU，存在争用的探索运行不得纳入证据。

## 5. 公开检查与 Manifest

```bash
python "$OUT/src/validate_artifact.py" --root "$OUT"
git diff --cached --check
```

Manifest 由 UTF-8/LF 字节生成；私有 NPZ 只记录 SHA-256，不上传。提交时仅添加 `pc/structured_memory/cfa021`。
