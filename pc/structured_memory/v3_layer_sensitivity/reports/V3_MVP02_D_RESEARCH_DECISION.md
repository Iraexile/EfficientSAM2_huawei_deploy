# V3-MVP02 Phase D 独立研究决策

日期：2026-12-04

分支：`research/v3-layer-sensitivity-mvp02`

决策状态：**质量 NO-GO；执行归档 PASS；暂停审核。**

## 1. 决策

不将 D1、D2 或 D3 认定为质量合格的 Layer-aware Oracle 参考，不直接进入 SVD/QUEST 或其他低成本 Selector 开发，不启动 Profiling 或系统实现。

本决策只针对本次三条授权闭环。它不否定 Layer-aware 预算的全部研究价值，也不授权继续搜索预算组合。

## 2. 决策依据

### 2.1 三条候选全部未过原门槛

| 候选 | Mean IoU | Min IoU | 持续新增目标丢失 | 决策 |
|---|---:|---:|---|---|
| D1 `[192,192,192,192]` | 0.940519 | 0.692722 | 无 | FAIL |
| D2 `[160,160,160,160]` | 0.880534 | 0.702824 | 无 | FAIL |
| D3 `[256,128,128,128]` | 0.947803 | 0.694780 | 无 | FAIL |

门槛为 Mean IoU≥0.98、Min IoU≥0.90、无持续至少 2 帧新增完全目标丢失。没有空 Mask 或新增完全目标丢失是安全性观察，不足以抵消 Mean/Min 失败。

### 2.2 等预算平均改善真实存在，但不是质量合格证据

D3 相对 D2 的 Mean IoU 增加 0.0672692436，9/11 帧更好，Logits、Memory Encoder、Memory Attention 和 FIFO 平均漂移均下降，F15 改善 0.2555554726。

同时，Min IoU 下降 0.0080440089，F14 由 0.702824 降为 0.694780；D3 在 F15–F17 恢复到 0.975590、0.961561、0.956936，仍全部低于 0.98。因此只能得出“平均改善并缓解反馈漂移”，不能得出“质量非劣”或“最差情况改善”。

### 2.3 保护一层不等于冻结闭环输出

D3 L0 当前层不裁剪、无额外 probe、局部压缩误差为零，但相对 E0 的整体 CA 漂移在 F8–F17 共 10 帧非零，最大 0.0329787694（F15）。跨层顺序传播和候选历史状态足以使未裁剪层偏离 E0。

D3 压缩层中 L1 平均局部 CA Relative L2 最大（0.066517），说明保护 L0 后其他层风险仍在；联合配置不能隔离其独立因果贡献。

## 3. 为什么不是 Selector / 加速 Go 决策

- 当前 O1 每次都读取候选自身完整 Attention，是质量研究 Oracle，不是低成本预测器。
- 三条候选均未提供合格目标输出，因而没有可用于低成本 Selector 开发的合格 Oracle 质量参考。
- D2/D3 主路径理论 QK+PV 相同；probe-inclusive 总量差异来自 D3 少 11 次 L0 probe，不是部署收益。
- 没有实测 Profiling、时延、吞吐、显存或能耗数据；wall time 运行记录不作性能证据。
- 单视频、无 GT、无独立视频不确定性估计，不能外推普遍质量或统计非劣性。

## 4. 本轮已完成与未执行

已完成：三条候选的 18 帧闭环、D0 双重参考逐位控制、条件 Memory 不变检查、逐帧／逐层／FIFO／计算量严格分析、D2/D3 配对、D01–D08 图件及 QA。

未执行：C4、其他预算组合、Profiling、SVD/QUEST Selector、训练、V2 Storage、Router、Cache、新 Kernel 和移动端实验。A/B/C 原始报告与结果、MVP01 归档均未修改。

## 5. 停止条件

**本阶段终点是独立提交、推送和审核。暂停，不自动增加预算组合，不进入下一阶段。**任何后续实验都需要新的明确授权，并重新定义可接受的质量与系统门槛。

详细数值与复现入口：

- `reports/V3_MVP02_D_CLOSED_LOOP.md`
- `results/closed_loop/validation.json`
- `results/closed_loop/strict_d_validation.json`
- `results/closed_loop/paired_comparison.json`
- `REPRODUCTION.md`
- `validation_summary.json`
