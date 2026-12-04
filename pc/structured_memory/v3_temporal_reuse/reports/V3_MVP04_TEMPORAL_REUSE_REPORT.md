---
type: final-results-report
date: 2026-12-04
experiment_line: EfficientSAM2-V3
round: 4
purpose: temporal-selection-reuse
phase: MVP04-A
status: complete-paused-for-review
base_commit: 92f444f3d2268b24d6b57ef19a65d71003445d00
linked_experiments:
  - ../EXPERIMENT_PROTOCOL.md
linked_results:
  - V3-MVP02 frozen D3 quality FAIL
  - V3-MVP03 joint system performance not supported
---

# EfficientSAM2 V3 / Round 4 / Temporal Selection Reuse / 2026-12-04

## 1. Executive Summary

本轮仅利用 MVP03 已有 O1/Q2 连续 Trace 和冻结 Q/K/V，完成 R1/R2/R4/RF 跨帧 Block Selection 复用评价、真实紧凑 Attention Replay、理论冷启动摊销及 Memory Preparation 只读审计。

**结论：Q2 的降低刷新频率具有后续研究价值，但本轮没有获得真实系统加速或分割质量通过证据。** Q2-RF 的平均 Recall@128 为 0.984375，每层 Selector 调用由 11 次降为 1 次；其 L1/L2/L3 含冷启动理论摊销均低于 MVP03 Phase A 既有预算。Q2-R4 的平均 Recall 更高，为 0.992661，但 L3 摊销仍超过预算。

复用风险集中在 L1 和最差帧：O1-RF 在 F14-L1 的 Recall 降至 0.859375；Q2-RF 的最差 Recall 为 F15-L1 的 0.953125，最大相对当前 Trace 输出漂移为 F16-L1 的 0.056514。相对完整 Attention 的平均误差不随周期单调变化，因此不能将均值波动解释为质量改善。

当前 Memory Preparation 仍逐次 Gather、Pack 并执行 K/V Projection；没有固定物理复用区域或通用版本失效检测。选择 ID 不变不能消除完整紧凑 K/V 更新。

本轮止于 Trace 分析和源码审计，暂停审核。未执行新视频闭环、实际 Profiling、真实缓存、异步 Prefetch、V2 Storage、新 Kernel、移动端实验或训练。

## 2. Decision Context

MVP03 已观察到 O1/Q2 上一帧集合复用的热启动 Recall@128 分别为 0.983333/0.992448，Q2-T2 与 T0 集合完全相同；同时，当前 QUEST Selector 成本超过实测计算节省，缓存预取未减少净新增准备量，完整 Repack 仍存在。

因此本轮检验的假设不是“再降低单次 Selector 成本”，而是“减少 Selector 调用次数是否更有效”。评价严格保留以下历史边界：

- D3 `[256,128,128,128]` 的 MVP02 分割质量判定仍为 **FAIL**。
- MVP03 的联合系统性能未获支持；Phase C 成本 FAIL 与 Phase D 净准备量无收益不被本轮改写。
- 历史单层时间预算只用于理论比较，不代表完整 Memory Attention 或端到端收益。
- 本轮不开发真实缓存系统，也不因复用集合相同而假定完整 K/V Tensor 无须更新。

## 3. Protocol

### 3.1 固定变量与数据

- 基准 Commit：`92f444f3d2268b24d6b57ef19a65d71003445d00`。
- 4×4 Blocks，Top-K SMR；仅 L1/L2/L3，每层最终预算固定 128 Blocks。
- O1/Q2 独立统计；F7–F17 共 11 帧，合计 33 个 Frame×Layer Case。
- 2 Trace×4 Policy×33 Case 共 264 行；66 行 Trace 审计；24 行成本模型。
- 33 个冻结 Case 均有完整 Q/K/V，无 Tensor 缺失，不需为本阶段重新运行完整视频。

### 3.2 固定刷新调度

| Policy | 刷新帧 | 每层 Selector 调用次数 | 相对 R1 减少 |
|---|---|---:|---:|
| R1 | F7–F17 每帧 | 11 | 0.00% |
| R2 | F7/F9/F11/F13/F15/F17 | 6 | 45.45% |
| R4 | F7/F11/F15 | 3 | 72.73% |
| RF | 仅 F7 | 1 | 90.91% |

非刷新帧严格采用最近一次调度刷新的集合。比如 R4 的 F10 使用 F7 集合，RF 的 F17 仍使用 F7 集合；不能使用当前帧的上一帧真实 Oracle 链，也不能读取未来信息。

### 3.3 指标与参考

逐层逐帧记录 Recall@128、Jaccard、Block 新增/替换、复用年龄、条件 Mass 保留率、全局 Mass Loss、逐 Query Mass Loss P90/P99/Max、Selector 调用次数、prefix 与完整 11 帧冷启动摊销。

真实紧凑 Replay 同时给出：

- **Output-Full**：相对同 Case 全部 256 Blocks 的完整 Attention 输出 Relative L2。
- **Output-Current**：相对当前帧同 O1/Q2 Trace 的 128-Block 紧凑输出 Relative L2。

二者回答不同问题，不得混用。最差帧、F14、逐层和逐复用年龄均单列。

## 4. Findings

### 4.1 集合与 Mass：Q2 平均保持较高，O1-RF 漂移更明显

| Trace | Policy | Recall Mean | Jaccard Mean | Mass Retention Mean | Global Mass Loss Mean |
|---|---|---:|---:|---:|---:|
| O1 | R1 | 1.000000 | 1.000000 | 0.867382 | 0.047007 |
| O1 | R2 | 0.991004 | 0.982828 | 0.866927 | 0.047208 |
| O1 | R4 | 0.981534 | 0.965304 | 0.865916 | 0.047642 |
| O1 | RF | 0.957386 | 0.922162 | 0.862548 | 0.049024 |
| Q2 | R1 | 1.000000 | 1.000000 | 0.830102 | 0.062476 |
| Q2 | R2 | 0.996212 | 0.992562 | 0.829987 | 0.062506 |
| Q2 | R4 | 0.992661 | 0.985586 | 0.830035 | 0.062470 |
| Q2 | RF | 0.984375 | 0.969586 | 0.830679 | 0.062207 |

平均每帧缺失并替换的 Blocks 数可由 `128×(1−Recall)` 得到：O1 的 R2/R4/RF 为 1.151515/2.363636/5.454545，Q2 为 0.484848/0.939394/2.000000。逐帧 CSV 同时记录真实 Active Set 相对上一帧的变化，避免把视频自身变化误记为复用误差。

RF 的逐层 Recall 显示主要风险在 L1：O1 为 0.897727/0.987216/0.987216，Q2 为 0.968040/0.992188/0.992898。总体平均 Mass 变化很小，但不能抵消 L1 的集合尾部。

### 4.2 输出：复用漂移增加，但 Full Reference 误差非单调

| Trace | Policy | Output-Full Mean | Output-Current Mean | Output-Current Max |
|---|---|---:|---:|---:|
| O1 | R1 | 0.048189 | 0.000000 | 0.000000 |
| O1 | R2 | 0.048462 | 0.005745 | 0.043418 |
| O1 | R4 | 0.048922 | 0.010089 | 0.052350 |
| O1 | RF | 0.051380 | 0.016303 | 0.055091 |
| Q2 | R1 | 0.066461 | 0.000000 | 0.000000 |
| Q2 | R2 | 0.067000 | 0.004837 | 0.046833 |
| Q2 | R4 | 0.066412 | 0.008786 | 0.048850 |
| Q2 | RF | 0.065406 | 0.015183 | 0.056514 |

Q2-RF 的 Output-Full 均值略低于 R1，只能表述为本固定序列的平均 Full Reference 误差未增加，**不能宣称 RF 提高质量**。Output-Current 更直接刻画复用引入的变化，其均值与周期增长一致；Q2-RF 的 L1/L2/L3 Output-Current 均值为 0.042949/0.000642/0.001959。

### 4.3 最差帧与 F14：保留负面结果

| Trace | Policy | 最差 Recall | Case | 最大 Output-Current | Case |
|---|---|---:|---|---:|---|
| O1 | R2 | 0.929688 | F8-L1 | 0.043418 | F16-L1 |
| O1 | R4 | 0.898438 | F10-L1 | 0.052350 | F10-L1 |
| O1 | RF | 0.859375 | F14-L1 | 0.055091 | F12-L1 |
| Q2 | R2 | 0.968750 | F10-L1 | 0.046833 | F10-L1 |
| Q2 | R4 | 0.968750 | F10-L1 | 0.048850 | F9-L1 |
| Q2 | RF | 0.953125 | F15-L1 | 0.056514 | F16-L1 |

F14-L1 详表：

| Trace | Policy | Recall | Mass Retention | Output-Full | Output-Current |
|---|---|---:|---:|---:|---:|
| O1 | R1 | 1.000000 | 0.784959 | 0.059279 | 0.000000 |
| O1 | R2 | 0.960938 | 0.783614 | 0.058428 | 0.032143 |
| O1 | R4 | 0.929688 | 0.778076 | 0.062963 | 0.040172 |
| O1 | RF | 0.859375 | 0.764757 | 0.070308 | 0.049344 |
| Q2 | R1 | 1.000000 | 0.690762 | 0.101195 | 0.000000 |
| Q2 | R2 | 0.992188 | 0.687082 | 0.106803 | 0.024424 |
| Q2 | R4 | 0.976563 | 0.680750 | 0.112765 | 0.036372 |
| Q2 | RF | 0.960938 | 0.686137 | 0.105203 | 0.041720 |

Q2-RF 在 F14-L1/L2/L3 的 Recall 为 0.960938/0.992188/0.992188。Q2-RF 的 F14-L1 Output-Full 低于 R4，却仍有 0.041720 的 Output-Current，说明两种参考必须同时保留。

Query Mass Loss 尾部并非由复用单独造成：Q2-R1 的全 Case Max 已为 0.949943，Q2-RF 为 0.949953；O1-R1 为 0.911792。原始紧凑选择的尾部仍然存在。

### 4.4 理论摊销：Q2-RF 是唯一全层低于既有预算的配置

O1 使用 MVP03 Phase A 的 A2−A1 快速均值，是 probe-inclusive 增量路径代理，不是纯 Selector 成本。其 R1/R2/R4/RF 跨层均值为 44.486693/24.265469/12.132734/4.044245 ms/帧；不据此提出 O1 后续候选。

Q2 使用 Phase C 正式 F7 Selector CUDA 均值，每层计入一次 Metadata 初始化，完整序列分母固定 11 帧：

| Layer | 单次 Selector ms | Metadata 一次 ms | Phase A 预算 ms/帧 | R4 摊销 ms/帧 | RF 摊销 ms/帧 |
|---|---:|---:|---:|---:|---:|
| L1 | 0.547424 | 1.287693 | 0.284032 | 0.266360 | 0.166829 |
| L2 | 0.515395 | 1.158771 | 0.388357 | 0.245905 | 0.152197 |
| L3 | 0.552595 | 1.259248 | 0.198446 | **0.265185** | 0.164713 |

Q2-R4 的 Recall 较高，但 L3 超预算约 0.066739 ms/帧；Q2-RF 三层均低于预算。该关系只是历史测量上的理论摊销，不包含新的系统测量，不能替代完整 Repack、完整 MA 或端到端闭环。

## 5. Memory Preparation 源码与逻辑字节审计

只读审计覆盖当前 SAM2 准备路径和 MVP02/MVP03 紧凑 Replay，记录 7 项能力、4 份源码 SHA-256 和 33 个逻辑字节 Case。

| 审计项 | 结果 | 关键证据 |
|---|---|---|
| 预分配连续输入 Buffer | 不支持 | `sam2_base.py` L1010/L1011 与 runtime L71/L72 新建 Cat/Pack |
| 条件帧固定区域跨帧保留 | 仅语义保留 | 条件选择 L828、特征展开 L878、重新 Cat L1010 |
| 非条件帧独立物理更新 | 仅语义选择 | 非条件查找 L862，紧凑路径仍统一 Pack |
| 原坐标 RoPE Mask | 冻结紧凑 Replay 支持 | runtime L84/L85 构造 Mask 并应用原坐标 RoPE |
| 时间/对象指针位置 | 每次重新构造 | 时间位置 L885、位置 Cat L1011、原始 RoPE 路径 transformer L374 |
| 通用 Memory 版本失效检测 | 未找到 | 无特征/位置/Mask/指针/权重/RoPE 的统一版本门 |
| ID 不变时省略完整 K/V 更新 | 不支持 | runtime L67/L68 Gather、L71/L72 Pack、L78/L79 Projection 仍执行 |

逐 Case 逻辑字节为：

- 原始 Memory+Position Cat：`2×original_nk×64×4`。
- 条件 K/V Gather：固定 `1,048,576 bytes`。
- 紧凑预投影 K/V Pack：`2×actual_nk×64×4`。
- 每层投影后 K/V：`2×actual_nk×256×4`。

选择复用不改变这些计数。逻辑字节不等于 DRAM 流量、分配器统计或实测传输时间；本审计没有修改 vendor 源码。

## 6. Statistical Validation

- 分析单位为固定 Frame×Layer Case；总体组 n=33，逐层组 n=11，技术 Case 不是独立视频。
- 只报告描述统计，无推断统计、跨视频泛化或部署质量结论。
- 主验证 **PASS**：264 行、66 行 Trace 审计；O1 与当前完整 Probe 全部逐位一致；所有集合 128 唯一 Blocks；选择来源符合固定调度且无未来信息；所有输出有限。
- 独立验证 **PASS**：54 行与 Phase D T0 集合逐位等价；F12–F17 的 36 个 R1 Case 与 Phase C 的 Output/Mass/Query 六项指标最大绝对误差 0；F14 恰有 24 行。
- 独立集合重算最大绝对误差 `1.1102230246251565e-16`，仅为 Jaccard CSV 浮点往返的一个 binary64 ULP；选择 ID 本身逐位一致。
- Memory Preparation 审计 **PASS**；四项契约测试全部通过。
- 完整公式、SD、Min/Max、成本来源和 provenance 见 `phase_a/stats-appendix.md`。

## 7. Core Table Review

按任务要求不生成图件。核心表格审查如下：

1. **总体集合/Mass 表**支持“Q2 平均复用保持较高”，同时显示 O1-RF 的更大集合漂移。
2. **双参考输出表**否定“Output-Full 必须单调”以及“Q2-RF 均值较低即可宣称质量改善”的推断。
3. **最差帧与 F14 表**保留 L1 长尾，防止总体均值掩盖失败 Case。
4. **逐层成本表**显示 Q2-R4 的 L3 越界，以及 Q2-RF 的全层理论预算覆盖；该表不构成实测加速证据。
5. **源码审计与逻辑字节表**显示完整 K/V 准备仍存在，阻断“选择复用等于缓存完成”的推断。

所有表格均可追溯到逐 Case CSV；`phase_a/figure-catalog.md` 明确记录无图件及替代表格索引。

## 8. Negative Results and Limitations

1. **O1 长周期复用损失明显**：RF 总体 Recall 0.957386，L1 均值 0.897727，F14-L1 最差 0.859375。
2. **Q2-R4 未覆盖全层成本预算**：即使平均 Recall 0.992661，L3 理论摊销仍超预算。
3. **Q2-RF 仍有尾部风险**：最差 Recall 0.953125，最大 Output-Current 0.056514，L1 是主要来源。
4. **平均 Full Reference 误差不单调**：Q2-RF 均值的下降不是质量改善证据。
5. **原始 Query 尾部很高**：R1 已存在大 Mass Loss，不能全部归因于复用，也没有被复用解决。
6. **系统工作没有消失**：完整紧凑 Gather/Pack/Projection、位置构造和 RoPE 仍需处理；没有版本失效协议。
7. **证据范围窄**：同一固定视频序列、模型和 PC 历史成本，无独立视频或新实测；D3 质量 FAIL 未解决。

## 9. Belief Change

- **保留**：O1/Q2 重要 Blocks 具有时间局部性。
- **增强**：对 Q2 而言，减少刷新次数比继续压缩每次 Selector 计算更值得优先检验；调用从 11 次降为 1 次后，冷启动摊销才覆盖三层既有预算。
- **削弱**：不能由“上一帧 Recall 很高”推导“固定 F7 集合在整个序列安全”；最差帧和 L1 漂移随复用距离暴露。
- **未改变**：高 Recall、理论摊销或逻辑字节均不等于系统加速；MVP03 的 Repack/性能边界仍然成立。
- **未解决**：真实缓存布局、Memory 版本失效、完整 MA/视频质量与端到端时延。

## 10. Next Actions

最多保留一条后续建议：**若审核后重新开启闭环，只验证 Q2-RF 一个配置，在完整 Memory Attention 与独立视频质量边界内重新测量，并将 L1 最差帧、F14 类突变和实测端到端成本设为停止审查点；任一质量或净时延门不通过即停止。**

该建议本轮不执行。不推荐同时展开 Q2-R4、真实缓存、异步 Prefetch 或其他变体；当前交付在 Phase A 后暂停审核。

## 11. Artifact Index

- 协议：`../EXPERIMENT_PROTOCOL.md`、`../configs/temporal_reuse.json`。
- 复现：`../REPRODUCTION.md`；目录说明：`../README.md`。
- 严格分析：`phase_a/analysis-report.md`、`phase_a/stats-appendix.md`、`phase_a/figure-catalog.md`。
- 主实现与验证：`../src/temporal_reuse.py`、`../src/audit_memory_preparation.py`、`../src/analyze_results.py`、`../src/validate_results.py`；契约测试：`../tests/`。
- 逐帧与汇总：`../results/summary/temporal_reuse_metrics.csv` 及同目录的 Summary、Layer、Age、F14、Worst、Cost、Audit CSV。
- 验证门：`../results/correctness/temporal_reuse_validation.json`、`memory_preparation_audit_validation.json`、`temporal_reuse_independent_validation.json`。
- 大型 Trace/Tensor 继续由 MVP03 的未提交 `results/raw/` 提供，本目录不复制这些资产。
- 本轮未绑定 Obsidian，未做写回；无图件交付。
