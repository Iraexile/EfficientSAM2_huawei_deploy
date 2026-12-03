---
type: results-report
date: 2026-12-03
experiment_line: structured-memory
round: 3
purpose: v3-mvp01-final-research-decision
status: complete
source_artifacts:
  - results/analysis/analysis-report.md
  - results/analysis/stats-appendix.md
  - results/analysis/figure-catalog.md
  - reports/V3A_BASELINE_REPORT.md
  - reports/V3B_SELECTOR_REPORT.md
  - reports/V3C_CLOSED_LOOP_REPORT.md
  - reports/V3D_PROFILING_REPORT.md
linked_experiments:
  - EXPERIMENT_PROTOCOL.md
linked_results:
  - results/raw/phase_b_cases.csv
  - results/quality/per_frame_quality.csv
  - results/quality/closed_loop_summary.csv
  - validation_summary.json
---

# V3-MVP01 Final Findings and Research Decision

## 1. Executive Summary

V3-MVP01 已按协议完成 Phase A、B、C，并依据预设质量门槛跳过 Phase D。全量控制、预算、真实紧凑 Attention、FIFO、RoPE／对象指针路径及条件 Memory 不变性均通过；这证明实验实现可判定，但不代表近似候选质量合格。

最高置信度的正面发现是：固定 Block Oracle 在冻结重放中能够利用条件帧冗余，O1/O2 在 B50 的两种策略均为 12/12 Case 优于随机。最高置信度的负面发现是：两条低成本 S1 和一条候选状态 O1 的 B50 在线闭环全部失败，F7–F17 Mean IoU 仅 0.878100–0.882636，Min IoU 仅 0.716564–0.761677。

因此，本轮没有质量合格候选，没有任何加速或净收益结论，不扩大 V2 Storage、Working Set、Router 或 Kernel 工作。建议的唯一下一步是单独授权的 Top-K O1 B75 闭环诊断；本轮未执行。

## 2. Experiment Identity and Decision Context

本实验属于 `structured-memory` 第 3 轮，目标是在不修改模型权重、vendor、历史数据和原始非条件帧算法的前提下，检验固定 4×4 Block 是否能减少真正进入 Dense Cross-Attention 的条件帧 Token，并保持视频闭环一致性。

研究承接 V1/V2/P4 的边界：结构化存储不自动等于净加速，真实 Gather 位于 Projection 前，Kernel 收益不能由 Token 数或理论 FLOPs 单独推断。本轮的决策对象不是“是否得到正面结果”，而是“是否有质量合格且值得 Profiling 的候选”。本仓库未绑定 Obsidian，因此未进行 Obsidian 写回。

## 3. Setup and Evaluation Protocol

- 模型／数据：SAM2.1 Hiera Tiny，bedroom18 共 18 帧，条件帧 0，原始 Prompt 和 PC FP32 路径。
- Phase A：24/24 全量冻结控制，加 Top-K/MTP 两条 18 帧全量闭环。
- Phase B：Top-K/MTP × F7/F12/F17 × L0–L3 共 24 Case；E0、R0、S1、O1、O2、T0；B25/B50/B75 共 504 次真实紧凑候选重放，另有 36 项 B3b 完整路径检查。
- Phase C：Top-K S1 B50、MTP S1 B50、Top-K O1 B50 三条在线闭环；F7–F17 启用 Selector，每条 44 个 Selector 事件。
- 主离线指标：Output Projection 后相对同 Case E0 的 Relative L2。
- 主闭环指标：相对同策略 E0 的 F7–F17 Mean/Min Mask IoU；G0 Full 仅作辅助参考。
- 门槛：Mean IoU≥0.98、Min IoU≥0.90、无新增持续目标丢失。没有 GT，IoU/Dice 不是真实分割准确率。
- Phase D：因没有候选通过质量门槛而 NOT EXECUTED / SKIPPED BY PRESPECIFIED QUALITY GATE。

## 4. Main Findings：协议十个问题的逐项回答

### 1. 条件帧是否存在可利用的计算冗余？

**离线存在可利用冗余，但尚未形成质量合格的 B50 闭环方案。** B50 下，Top-K 的 O1/O2 平均 Relative L2 为 0.105139/0.101184，低于 R0 的 0.169557；MTP 为 0.095842/0.094040，低于 R0 的 0.159585。两种策略均为 12/12 Case 优于随机。

然而 O1 的在线 B50 闭环 Mean/Min IoU 只有 0.878100/0.716564。因此结果支持“冗余值得诊断”，不支持“当前选择规则已可利用冗余”。O1/O2 都不是全局最优组合选择器，失败也不能证明条件帧绝对不存在冗余。

### 2. 在 4×4 固定 Block 约束下，能够达到怎样的质量—压缩关系？

**本轮没有达到预设质量门槛的压缩点。** 离线 B25/B50/B75 曲线完整保留，但在线只执行了协议允许的 B50 最小闭环，不能虚构其他预算的 Mask 曲线。

B50 将条件帧 Token 从 4096 降至 2048，三条候选的 F7–F17 Mean IoU 为 0.878867、0.878100、0.882636，Min IoU 为 0.747258、0.716564、0.761677。三者均未通过，最差帧均为 Frame 14，且 F7–F17 没有恢复到 0.98。

### 3. Attention Mass 是否能有效预测 Block Ablation 贡献？

**关系显著依赖层，不能统一视为可靠代理。** O1/O2 Spearman 层级均值为 L0 0.5872、L1 0.9128、L2 0.9589、L3 0.9750。L1–L3 关系较强，L0 只有中等相关；O2 相对 O1 的 B50 改善很小，不支持 Value-aware O2 明显优于 O1。

此外，O1 闭环失败说明即使局部 Attention Mass 评分有诊断价值，也不能单独保证最终 Mask 质量。

### 4. 前景及空间距离能否成为低成本 Selector 的可靠依据？

**当前 S1 不可靠。** B50 的 S1−R0 平均 Relative L2 差为 Top-K +0.041347、MTP +0.027773，两者均只有 6/12 Case 优于随机，平均误差反而更高。高重要性 Block 中包含大量非边界背景，说明前景覆盖率不是计算价值的充分替代。

Top-K/MTP S1 的在线闭环也全部失败。该结论削弱当前无训练静态排序，不外推为所有空间先验在任何数据上均无效。

### 5. 动态重要 Block 是否存在空间聚集性及相邻帧时间局部性？

**空间聚集有观察证据；真正相邻帧时间局部性未验证。** 重要性 Heatmap 与空间统计显示局部聚集，但前景／背景不能充分解释其形态。

F7/F12/F17 的 O1/O2 集合存在非相邻重合，然而帧间隔为 5 或 10，不能证明 H4。S1 静态集合 Jaccard=1 是定义结果，不是动态局部性证据。88 组相邻帧扩展、Working Set 和 Reuse Distance 均未执行。

### 6. 固定 Block 相对于逐 Token 选择造成了多少信息损失？

B50 的 T0−O1 Relative L2 差为 Top-K `-0.035374`、MTP `-0.031123`，且 12/12 Case 都是 T0 更低。这表示在相同条件 Token 数下，固定 4×4 Block 相对逐 Token Mass Top-K 存在一致的信息保持代价。

该差值是离线 Attention 输出误差差，不是 Mask IoU 损失百分比。T0 未执行闭环，也不是可部署结构化候选。

### 7. 实际进入 Dense Attention 的 Nk 与 Tensor Shape 发生了什么变化？

所有候选均真实 Gather 选中 Token，并以缩短后的紧凑 K/V 进入 Projection→RoPE→Attention，无全长 Mask 冒充压缩、无 Padding 回填。B50 每个事件选择 128 个 Block、2048 个条件 Token，预算精确。

但完整 Nk 还包含最近帧、中间历史和对象指针。B50 的完整 Nk 平均只减少 Top-K 22.12%、MTP 18.87%，不是 50%。在线 MTP 的非条件历史长度还会随闭环状态变化，因此必须读取逐事件实际 Shape/Nk，不能用固定公式替代。

### 8. Selector 与 Gather 开销能否被计算节省覆盖？

**未验证。** Phase D 未执行，没有正式 Selector/Gather/Attention 分层计时、CUDA Events、ABBA、联合耗时或净加速比。质量运行的 wall time 仅作运行追踪，明确不属于 Profiling，不能据此猜测开销是否可被覆盖。

### 9. 当前结果是否支持进一步研究 V2 Storage、Working Set、Router 或概率 Selector？

**不支持立即扩大这些系统实现。** 没有质量合格候选，也没有相邻帧 Working Set 证据或联合性能测量，直接集成 V2 Storage、Router、缓存或复杂概率 Selector 会扩大未验证变量。

当前只支持后续研究 Query/state-aware Selector 的必要性：S1 与 Oracle 的差距、O1 的闭环失败共同说明静态前景先验不足，局部 Mass 也不是充分条件。任何低成本近似都应先通过最小质量诊断，再讨论系统协同；本轮未开展训练或概率模型。

### 10. 下一阶段最小实验应该是什么？

**仅增加 Top-K O1 B75 一条在线闭环诊断。** 评分必须继续来自候选自身当前状态，评价仍使用 F7–F17 的 Mean IoU≥0.98、Min IoU≥0.90、无持续目标丢失，并保留 Frame 14 和反馈漂移检查。

目的仅是区分“B50 预算不足”与“当前固定 Block 路线本身不足”。若 B75 仍失败，停止当前固定 Block 路线；若通过，才研究低成本 Query/state-aware 近似，并在质量合格后重新考虑 Profiling。该实验只是建议，本轮未执行。

## 5. Statistical Validation

Phase B 的配对单元为每种策略 12 个 Case；R0 三个种子先在 Case 内平均。描述性 95% 区间采用固定种子、10,000 次 Case 百分位 Bootstrap，不代表跨视频总体推断。O1/O2 对 R0 的 12/12 配对优势是稳定筛选证据；S1 的区间跨零且 Case 方向分裂，不作显著性包装。

Phase C 每条候选只有一个确定性在线运行，帧和层不是独立重复实验，因此只使用描述性统计和预设门槛，不计算 p 值、非劣效或跨视频泛化区间。无 GT，J/F/J&F 均为 N/A。完整统计口径和空 Mask、边界、恢复定义见 `results/analysis/stats-appendix.md`。

## 6. Figure-by-Figure Interpretation

| 图 | 核心观察 | 对决策的作用 |
|---|---|---|
| B01 Block Importance | 高重要性存在空间聚集，层间形态不同 | 支持结构化诊断，不推出低成本规则 |
| B02 前景／背景 | 高价值 Block 含大量重要背景 | 解释 S1 的信息遗漏 |
| B03 O1/O2 秩关系 | L0 明显弱于 L1–L3 | 禁止用高相关层代表全部层 |
| B04 Budget–Mass | Oracle/T0 保留更多 Mass，S1 未转化为低输出误差 | Mass 不能替代真实重放 |
| B05 Budget–Relative L2 | 离线误差随预算降低而增加 | 保留完整离线趋势，不虚构闭环曲线 |
| B06 跨层重合 | O1/O2 跨层 Jaccard 中等，S1=1 是静态定义 | 不足以启动共享读取或缓存实现 |
| C01 Budget–Mask IoU | 实际 B50 候选全部低于 Mean/Min 门槛 | 直接触发 Phase D 停止 |
| C02 逐帧质量与累积 | 共同最差 F14，F7–F17 无恢复 | 防止全视频均值稀释失败 |
| C03 反馈与 FIFO 漂移 | Attention、Memory、SMR 集合持续偏离 | 证明在线反馈不可由冻结重放替代 |
| C04 最差帧与选择 | 三条候选均可回溯到 F14 的真实选择 | 支持失败定位，不提供 GT 准确率 |

C01 只画实际 B50/B100 点，不插值；协议图 8/9 未执行，10–14 因 Phase D 未执行而 N/A。详细逐图解释见 V3B/V3C 报告及 `results/analysis/figure-catalog.md`。

## 7. Failure Cases / Negative Results / Limitations

- 三条 B50 闭环全部失败是正式负面结果，不能因实现控制通过而包装为候选成功。
- 三条候选均无新增空 Mask 或持续目标丢失，但这项通过不能抵消 Mean/Min IoU 失败。
- O1/O2 是诊断参考，不是无成本在线 Selector；O1 的 44 次完整 Attention probe 成本不得忽略。
- 只有一个视频、一个条件帧、一个模型和 PC FP32 路径；没有跨视频、跨模型、真实 GT 或移动端泛化证据。
- 相邻帧时间局部性、Working Set、Reuse Distance 和实际 Latency 均未验证。
- 失败只适用于当前评分、预算和固定 Block 路线，不能证明所有条件帧压缩都不可能。

## 8. What Changed Our Belief

- **加强：** 条件帧离线冗余有诊断价值；真实在线闭环是必要筛选环节。
- **削弱：** 当前前景／距离静态先验；Attention Mass 跨层统一代表贡献；B50 固定 Block 可直接保持质量。
- **仍未解决：** 更高预算能否恢复质量；真正相邻帧局部性；Selector/Gather 净开销；其他粒度或 Query-aware 方法的上限。
- **研究边界更清晰：** 条件帧 50% 压缩与完整 Nk 约 19%–22% 减少必须分开，离线 Attention 误差与闭环 Mask 一致性也必须分开。

## 9. Next Actions

1. 停止当前 B50 固定 Block 候选，不执行 Phase D，不宣称加速。
2. 不扩展 S1 B25、88 组相邻帧、V2 Storage、Working Set、Router、概率训练或 Kernel。
3. 等待审核；若获单独授权，只运行 Top-K O1 B75 一条闭环诊断。
4. B75 失败则停止当前路线；通过后才研究低成本 Query/state-aware 近似和性能。
5. 当前结果适合作为内部负面研究和后续实验设计依据，不足以写成“质量非劣”或“实际加速”的正面产品结论。

## 10. Artifact and Reproducibility Index

- 阶段报告：`reports/V3A_BASELINE_REPORT.md`、`reports/V3B_SELECTOR_REPORT.md`、`reports/V3C_CLOSED_LOOP_REPORT.md`、`reports/V3D_PROFILING_REPORT.md`。
- 严格分析：`results/analysis/analysis-report.md`、`results/analysis/stats-appendix.md`、`results/analysis/figure-catalog.md`。
- 执行脚本：`run_phase_a.py`、`run_phase_b.py`、`run_phase_b3b.py`、`run_phase_c.py`；分析脚本为 `analyze_phase_b.py`、`analyze_phase_c.py`。
- 规范结果：Phase B 的 raw/summary/correctness/locality 表，Phase C 的 quality CSV/JSON 和 `validation_summary.json`。
- 图形：B01–B06、C01–C04 的 PNG/PDF/SVG；没有性能或相邻帧占位图。
- 复现与溯源：`README.md`、`REPRODUCTION.md`、`evidence_hashes.csv`、`run_meta.json`、`environment.txt`。
- 大型 NPZ、Tensor 和日志只保留本地，不进入公开归档。最终研究决策为：质量候选为零，Phase D 未执行，等待对单条 B75 诊断建议的审核。
