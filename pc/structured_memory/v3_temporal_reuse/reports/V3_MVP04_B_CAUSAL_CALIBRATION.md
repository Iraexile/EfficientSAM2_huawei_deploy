# V3-MVP04 Phase B：Causal Calibration 报告

## 结论

**B0 因果性与实现校验 PASS，授权 B1；冻结回放仅作离线诊断，不作为闭环质量证据。**

## 1. 旧链边界与修正

旧 `v3_predictive_memory/src/phase_b_skewing.py` 固定以 F7/F8/F9 的 Q 做 SVD，并用这些帧的 Q/K 联合显著性选择坐标。对 F7 首次选择而言，F8/F9 是未来信息。旧 Phase C Metadata 和 Phase D Q2-RF 继续消费该基，因此 Phase A 的相关结果只保留为同视频离线诊断；历史报告和数值不被改写。

本轮唯一合法替代为 bedroom18 F1–F6 的真实 Post-RoPE Q/K。F0 没有 Memory Attention 调用，不构造虚假 F0 特征。每层使用 6×4096=24576 个 Query；SVD、联合显著性、Top-64 和坐标 ID 升序规则保持既定定义。F7 Metadata 只使用当前 F7 条件 K 和该因果基。

## 2. 实际控制结果

| 检查 | 结果 |
|---|---|
| F1–F6×L1–L3 校准 Case | 18/18 |
| 最大校准帧 | F6 |
| F0–F6 Masks / Logits 相对 E0 | 逐位一致 |
| F0 Memory 相对 E0（同 FP32 表示） | 逐位一致 |
| 条件 Memory 前后原始位哈希 | 不变 |
| 三层 Basis 正交性 | 通过，最大误差≤3.576279e-07 |
| F7 独立 Q/K Projection+RoPE 对真实路径 | 三层逐位一致，误差 0 |
| 校准或正式 RF 中隐藏 Full Oracle | 0 |
| 冻结诊断 Case / 每层唯一 Blocks | 33 / 128 |

B0 与真实 B1 独立重建的三层 Basis SHA-256 完全一致：

- L1：`c4fd08ea214abfff9daff1ef49f3c625c506498f0655bac6594164f23fbb9cb9`
- L2：`911499374d5c2853914dba7e63c99a3d1ef181c162ca5a8a755127ba0e2f9ab3`
- L3：`b52d05c9149c96860681eb3939f34e485847390be7e1e262bf18671e05fb630a`

## 3. 新基上的冻结 Q2-RF 诊断

| Layer | Recall vs 当前 Q2 Mean | Recall vs 当前 O1 Mean | Relative L2 vs Full Mean | Relative L2 vs 当前 Q2 Mean | Mass Retention Mean |
|---:|---:|---:|---:|---:|---:|
| L1 | 0.973011 | 0.663352 | 0.117257 | 0.035939 | 0.680218 |
| L2 | 0.993608 | 0.955966 | 0.025611 | 0.000519 | 0.957318 |
| L3 | 0.988636 | 0.895597 | 0.056938 | 0.001718 | 0.850642 |

最差相对当前 Q2 Recall 为 F12-L1 的 0.960938；最大相对完整 Attention 输出 Relative L2 为 F8-L1 的 0.126262。F14-L1 的对应值为 Recall=0.960938、Output-Full=0.109296。L1 是最明确的风险层。

这些数值来自历史 D3 冻结 Q/K/V。真实 RF 的 F7-L1/L2 IDs 与冻结诊断一致，F7-L3 仅 127/128 相同，因为真实 L3 接收 RF-L2 输出，而冻结 L3 接收 D3-L2 输出。该差异符合闭环依赖，不应被强制消除。

## 4. 计时边界

B0 保存了单次 SVD、Metadata 和 Selector 的 Wall Time 作为 provenance；它们包含冷启动且没有正式 ABBA 协议，不能作为性能结论。B3 因后续质量失败未执行。

机器可读证据：`results/correctness/phase_b_causal_validation.json`、`phase_b_calibration_provenance.json`、`results/summary/phase_b_frozen_replay_metrics.csv`。复现见 `REPRODUCTION.md`。
