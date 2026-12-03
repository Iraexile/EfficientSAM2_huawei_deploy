# V3-MVP02：Layer-wise Sensitivity & Error Attribution

本目录归档 V3-MVP02 已授权的 Phase A/B/C：源码与权重审计、24 组冻结 Replay 数学归因、F7/F14 八个单层因果干预。当前处于 **A/B/C 完成、提交审核并停止扩展** 的状态。

## 核心结论

1. 四层 Memory Attention 结构相同、没有层专用结构分支，但参数独立，Query 顺序传播并共享原始 Memory；源码不支持预设的“身份识别层／修正层”功能分工。
2. L0 在全部 24 个冻结 Case 中条件帧 Attention Mass 最高。其全局 Block 需求最分散，但单 Query 熵不是最高；Query 异质性也不是 L0 单独最大。
3. B50 下 L0 的较大局部误差主要伴随更大的 Mass Loss，而不是最大的 Value Difference 或 Output Projection 放大。L0 的实际 Q/K/V Effective Rank 反而最高。
4. 真实 B50 单层干预中，L0 在 F7/F14 都造成最大的最终 Memory Attention、Logits 和 Mask 偏离；F14 L0 的 IoU 为 0.699593，F7 为 0.889379。
5. F14/F7 的 L0 局部 CA 误差几乎相同，但 Logits Relative L2 相差 9.59 倍，说明 Decoder／当前状态和误差方向不可忽略。

这些结果支持“保护 L0”作为下一阶段等预算闭环的待验证假设，**不证明它已经改善质量，也不回答等幅误差传播或加速收益**。

## 报告入口

- 总结与协议十问：`reports/V3_MVP02_FINAL_REPORT.md`
- Phase A：`reports/V3_MVP02_A_SOURCE_AUDIT.md`
- Phase B：`reports/V3_MVP02_B_ERROR_ATTRIBUTION.md`
- Phase C：`reports/V3_MVP02_C_LAYER_INTERVENTION.md`
- 复现步骤：`REPRODUCTION.md`
- 总结机器门槛：`validation_summary.json`
- 输入溯源：`evidence_hashes.csv`、`run_meta.json`、`environment.txt`

## 数据与图件

- `results/summary/`：四层结构和 52 个模块权重统计。
- `results/correctness/`：全量控制、冻结预算和在线混合预算检查。
- `results/attribution/`：24 组冻结 Case 的 CSV、严格分析包和数值验证。
- `results/sensitivity/`：八个干预的传播表、Mask 汇总、控制与严格分析包。
- `figures/`：B01–B10、C01–C03 的 PNG/PDF/SVG；`figures/qa/` 保存对齐、PDF 审计与目视检查。

大型逐 Query／逐层 Tensor、NPZ/NPY、TIFF、权重和原始视频不上传；其本地路径和用途见复现文档。

## 明确未执行

- Phase D Top-K O1 B75 与 640 Blocks Layer-aware 等预算闭环；
- C4 等幅真实方向误差注入；
- 正式 Profiling、SVD/QUEST Selector、训练、V2 Storage、Router、Cache、新 Kernel 和移动端实验。

**本轮没有加速结论，也没有 GT 质量提升或跨视频统计结论。**
