# V3-MVP02：Layer-wise Sensitivity & Error Attribution

本目录归档 V3-MVP02 已授权的 Phase A/B/C/D：源码与权重审计、24 组冻结 Replay 数学归因、F7/F14 八个单层因果干预，以及三条 Layer-aware / Uniform 等预算闭环。当前处于 **A/B/C/D 完成、提交审核并停止扩展** 的状态。

## 核心结论

1. 四层 Memory Attention 结构相同、没有层专用结构分支，但参数独立，Query 顺序传播并共享原始 Memory；源码不支持预设的“身份识别层／修正层”功能分工。
2. L0 在全部 24 个冻结 Case 中条件帧 Attention Mass 最高。B50 下其较大局部误差主要伴随更大的 Mass Loss，而不是最大的 Value Difference 或 Output Projection 放大。
3. 真实 B50 单层干预中，L0 在 F7/F14 都造成最大的最终 Memory Attention、Logits 和 Mask 偏离；这支持把“保护 L0”作为闭环假设，而不是预设其必然有效。
4. Phase D 的 D1/D2/D3 全部未过质量门槛：Mean IoU 分别为 0.940519、0.880534、0.947803，Min IoU 分别为 0.692722、0.702824、0.694780；均低于 Mean≥0.98、Min≥0.90 的要求。
5. 等预算 D3 Protect-L0 相对 D2 Uniform-B62.5 的 Mean IoU 增加 0.067269，9/11 帧改善，Logits、Memory 和 FIFO 平均漂移下降；但 Min IoU 下降 0.008044，最差帧没有改善。
6. D3 L0 虽不裁剪且无额外 probe，但相对 E0 的整体 CA 在 F8–F17 仍有非零漂移，最大 0.0329787694（F15）。因此“预算 256”不等于“闭环输出与 E0 一致”。

这些结果支持“当前逐层分配产生平均改善并缓解反馈漂移，但没有获得质量合格候选”。**没有获得值得直接进入低成本 Selector 开发的质量合格 Oracle 参考。**

## 报告入口

- A/B/C 总结与协议十问：`reports/V3_MVP02_FINAL_REPORT.md`
- Phase A：`reports/V3_MVP02_A_SOURCE_AUDIT.md`
- Phase B：`reports/V3_MVP02_B_ERROR_ATTRIBUTION.md`
- Phase C：`reports/V3_MVP02_C_LAYER_INTERVENTION.md`
- Phase D 闭环：`reports/V3_MVP02_D_CLOSED_LOOP.md`
- Phase D 独立研究决策：`reports/V3_MVP02_D_RESEARCH_DECISION.md`
- 复现步骤：`REPRODUCTION.md`
- 总结机器门槛：`validation_summary.json`
- 输入溯源：`evidence_hashes.csv`、`run_meta.json`、`environment.txt`

## 数据与图件

- `results/summary/`：四层结构和 52 个模块权重统计。
- `results/correctness/`：全量控制、冻结预算和在线混合预算检查。
- `results/attribution/`：24 组冻结 Case 的 CSV、严格分析包和数值验证。
- `results/sensitivity/`：八个干预的传播表、Mask 汇总、控制与严格分析包。
- `results/closed_loop/`：D0 控制、三条候选的逐帧／逐层／FIFO／计算量表、D2/D3 配对和严格分析包。
- `figures/`：B01–B10、C01–C03、D01–D08 的 PNG/PDF/SVG；`figures/qa/` 保存对齐、PDF 审计与目视检查。

大型逐 Query／逐层 Tensor、闭环原始 NPZ/NPY、TIFF、权重和原始视频不上传；其本地路径和用途见复现文档。

## 明确未执行

- C4 等幅真实方向误差注入；
- 三条授权候选之外的预算组合；
- 正式 Profiling、SVD/QUEST Selector、训练、V2 Storage、Router、Cache、新 Kernel 和移动端实验。

**本轮没有加速结论，也没有 GT 质量提升或跨视频统计结论。下一步仅为提交、推送并暂停审核。**
