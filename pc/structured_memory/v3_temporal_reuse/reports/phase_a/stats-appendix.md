# V3-MVP04 Phase A 统计附录

## 1. 样本、分组与统计边界

- 原始指标共 264 行：2 条需求 Trace × 4 种刷新策略 × 11 帧 × 3 层。
- 每个 Trace×Policy 总体组 n=33；每个 Trace×Policy×Layer 组 n=11。
- 逐复用年龄组的大小由固定调度决定，不把不同年龄组当作等样本随机试验。
- Mean、样本 SD（ddof=1）、P50、Min、Max 全是描述统计；没有 p 值、置信区间、独立随机种子或跨视频泛化检验。
- O1/Q2 分离；L1/L2/L3 分离；总体跨层均值只作概览，不能掩盖 L1 尾部。

## 2. 集合与复用定义

对当前 Trace 集合 \(C_t\) 和调度来源集合 \(S_t\)：

\[
Recall@128=\frac{|C_t\cap S_t|}{128},\qquad
Jaccard=\frac{|C_t\cap S_t|}{|C_t\cup S_t|}.
\]

- `new_blocks_vs_current = |C_t−S_t|`。
- `replaced_blocks_vs_current = |S_t−C_t|`。
- 两者在本任务等预算集合中相等，但仍分别保留，以便审计。
- `active_new_vs_previous_frame` 与 `active_replaced_vs_previous_frame` 比较当前真实 Active Set 与上一帧真实 Active Set，不代表调度复用误差。
- `frames_since_refresh = t−source_frame`；`source_frame` 是固定调度中不大于 t 的最近刷新帧。
- F7 在四种策略中都刷新并执行当前集合选择，冷启动成本计入，不使用空集合冒充复用。

## 3. Mass 与 Query 尾部

- `condition_attention_mass`：当前 Query 对全部条件 Token 的平均 Attention Mass。
- `selected_attention_mass`：选中 Blocks 对应 Token 的 Mass 总和。
- `retained_condition_mass = selected_attention_mass / condition_attention_mass`。
- `global_mass_loss = condition_attention_mass − selected_attention_mass`。
- 逐 Query Loss 为条件总 Mass 减去该 Query 的选中 Mass，再报告 P90/P99/Max。

完整 Mean/SD/P50/Min/Max 见 `temporal_reuse_summary.csv` 与 `temporal_reuse_by_layer.csv`。R1 的高尾部属于原始 128-Block 紧凑选择，不应被误记为复用新增损失。

## 4. 两类输出参考

每个 Case 使用同一冻结 Q/K/V：

1. **Full Reference**：全部 256 个条件 Blocks 进入真实紧凑 Attention。
2. **Current Trace Reference**：当前帧 O1 或 Q2 的 128 Blocks。
3. **Reuse Candidate**：当前调度来源的 128 Blocks。

`output_relative_l2`（报告中 Output-Full）比较 Candidate 与 Full Reference；`output_relative_l2_to_current_trace`（Output-Current）比较 Candidate 与 Current Trace Reference。Relative L2 为 \(||y-c||_2/(||ref||_2+10^{-12})\)。所有 264 行输出有限。

R1 的 Output-Current 为 0 是精确控制，不表示其相对完整 Attention 没有误差。Output-Full 在 Policy 间不必单调，尤其不能根据 Q2-RF 的较小均值宣称质量改善。

## 5. 总体描述统计

| Trace | Policy | Recall Mean ± SD | Recall Min | Output-Current Mean ± SD | Output-Current Max |
|---|---|---:|---:|---:|---:|
| O1 | R1 | 1.000000 ± 0.000000 | 1.000000 | 0.000000 ± 0.000000 | 0.000000 |
| O1 | R2 | 0.991004 ± 0.019049 | 0.929688 | 0.005745 ± 0.013610 | 0.043418 |
| O1 | R4 | 0.981534 ± 0.029802 | 0.898438 | 0.010089 ± 0.017876 | 0.052350 |
| O1 | RF | 0.957386 ± 0.048753 | 0.859375 | 0.016303 ± 0.022924 | 0.055091 |
| Q2 | R1 | 1.000000 ± 0.000000 | 1.000000 | 0.000000 ± 0.000000 | 0.000000 |
| Q2 | R2 | 0.996212 ± 0.007595 | 0.968750 | 0.004837 ± 0.011699 | 0.046833 |
| Q2 | R4 | 0.992661 ± 0.009148 | 0.968750 | 0.008786 ± 0.015630 | 0.048850 |
| Q2 | RF | 0.984375 ± 0.013948 | 0.953125 | 0.015183 ± 0.021852 | 0.056514 |

逐层 Recall 均值：

| Trace | Policy | L1 | L2 | L3 |
|---|---|---:|---:|---:|
| O1 | R2 | 0.976563 | 0.997159 | 0.999290 |
| O1 | R4 | 0.950994 | 0.996449 | 0.997159 |
| O1 | RF | 0.897727 | 0.987216 | 0.987216 |
| Q2 | R2 | 0.991477 | 0.998580 | 0.998580 |
| Q2 | R4 | 0.984375 | 0.996449 | 0.997159 |
| Q2 | RF | 0.968040 | 0.992188 | 0.992898 |

## 6. 历史成本摊销，不是新 Profiling

对每层 Trace×Policy：

\[
C_{seq}=N_{calls}C_{call}+C_{init},\qquad
C_{amortized}=C_{seq}/11.
\]

逐帧另记 `prefix_amortized_selector_cuda_ms_per_frame_including_cold_start`，使用截至该帧的调用次数与已经过的帧数；最终比较使用固定 11 帧分母，不用较短的 prefix 摊销替代。

O1 的 \(C_{call}\) 是 MVP03 Phase A 在 F7/F12/F17 的 A2−A1 快速均值，属于 probe-inclusive 增量路径代理，\(C_{init}=0\) 只表示该代理没有另计 Metadata 初始化，不表示真实在线 O1 没有初始化成本。

Q2 参数与预算关系：

| Layer | 单次 Selector ms | 一次 Metadata ms | Phase A 预算 ms/帧 | R4 摊销 ms/帧 | RF 摊销 ms/帧 |
|---|---:|---:|---:|---:|---:|
| L1 | 0.547424 | 1.287693 | 0.284032 | 0.266360 | 0.166829 |
| L2 | 0.515395 | 1.158771 | 0.388357 | 0.245905 | 0.152197 |
| L3 | 0.552595 | 1.259248 | 0.198446 | 0.265185 | 0.164713 |

R4-L3 超预算约 0.066739 ms/帧；RF 三层均低于既有预算。该比较不包括新的 Selector 实现、完整 Repack、完整 MA、端到端同步或视频闭环，不构成延迟预测。

## 7. F14 与最差 Case 审核

- F14 固定输出 24 行，覆盖 2 Trace×4 Policy×3 Layer。
- O1-RF 的最差 Recall 是 F14-L1 的 0.859375；其 Mass Retention=0.764757、Output-Full=0.070308、Output-Current=0.049344。
- Q2-RF 在 F14-L1/L2/L3 的 Recall 为 0.960938/0.992188/0.992188；L1 Output-Full=0.105203、Output-Current=0.041720。
- Q2-RF 的全局最差 Recall 为 F15-L1 的 0.953125，最大 Output-Current 为 F16-L1 的 0.056514。
- Q2-R1 的 Query Mass Loss 全 Case Max 已为 0.949943，Q2-RF 为 0.949953；尾部基线不可忽略。

## 8. 验证门与数值容差

- `temporal_reuse_validation.json`：PASS；264 行、66 行 Trace 审计，O1 完整 Probe 逐位一致，所有集合 128 唯一 Blocks，来源因果且符合固定调度，输出全部有限。
- `memory_preparation_audit_validation.json`：PASS；7 项能力、4 项 SHA-256 provenance、33 个逻辑字节 Case；未修改 vendor，未实现缓存或 Kernel。
- `temporal_reuse_independent_validation.json`：PASS；54 行 Phase D T0 等价，36 个 R1 Case 与 Phase C 的六项指标最大绝对误差 0。
- 独立集合重算最大绝对误差为 `1.1102230246251565e-16`，是 Jaccard CSV 往返的一个 binary64 ULP；采用 `1e-15` 绝对容差，选择 ID 仍逐位比较。
- 四项契约测试全部通过。

## 9. 逻辑字节与源码 provenance

逻辑字节只描述 Tensor 形状对应的元素量：

- 原始 Memory+Position Cat：`2×original_nk×64×4`。
- 条件 K/V Gather：`2×2048×64×4 = 1,048,576 bytes`。
- 紧凑预投影 K/V Pack：`2×actual_nk×64×4`。
- 每层投影后 K/V：`2×actual_nk×256×4`。

`actual_nk = 2048 + history_tokens + 4096 + object_pointer_tokens`。所有行均标记 `selection_reuse_changes_these_byte_counts=False` 和 `logical_bytes_not_dram_traffic=True`。

审计源码 SHA-256：

- `sam2_base.py`：`76746db7be106fadd004070337c456a988da2574fa62c92d443aa9220f1369b3`。
- `v3_layer_sensitivity/src/runtime.py`：`e243a943173ada6dffe2aa87b541d47538478c64520eec374a611062dbc8469d`。
- `memory_attention.py`：`0dee241ad93a5070f42d3985adfb83dabe5b57300c7905485c67e2c706b62901`。
- `transformer.py`：`a93d5f263c337a71c4f96d7c96083987030008bafb11839a4e2b6496da1012e3`。

## 10. 文件索引

- 逐 Case：`temporal_reuse_metrics.csv`、`temporal_reuse_trace_audit.csv`。
- 成本：`temporal_reuse_cost_model.csv`。
- 汇总：`temporal_reuse_summary.csv`、`temporal_reuse_by_layer.csv`、`temporal_reuse_by_age.csv`。
- 审核：`temporal_reuse_f14.csv`、`temporal_reuse_worst_cases.csv`。
- 源码与逻辑量：`memory_preparation_source_audit.csv`、`memory_preparation_logical_bytes.csv`。
- 机器事实：`temporal_reuse_analysis_facts.json`；本阶段无图件。
