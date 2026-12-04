# Phase D 统计附录

## 样本与统计边界

- 时间预测：每 Trace/Predictor 含冷启动范围 n=33，热启动范围 n=30；逐层含冷启动每层 n=11。
- 层间预测：每 Variant n=33，逐层 n=11。E2 是正确性控制，不能与有提前量的 E0/E1 混作性能候选。
- 缓存：每 Trace/Capacity/Policy/Prefetch 配置 n=33 Frame×Layer Case；每层状态独立，跨层汇总只作描述统计。
- 所有 Mean、样本 SD、P50、Min、Max 均为描述统计；没有 p 值、置信区间、独立随机种子或跨视频泛化检验。

## 时间预测定义

- T0：目标帧 t 直接使用同一 Trace 的 t−1 Active Set。
- T1：同一 Trace 的 Score EMA，`state_t = 0.8 state_(t−1) + 0.2 score_t`；预测 t 时使用截至 t−1 的状态。
- T2：使用 t−1 的 Q64 与当前可用 Metadata 计算 Q2 分数；对 O1/Q2 分别评价，不把两种需求合并为一个命中率。
- F7 统一空预测：128 Miss、0 False Prefetch、Recall/Precision/Jaccard=0；F8 起预测集合为 128 Blocks。
- 热启动 Recall 的 Mean ± SD：O1-T0/T1/T2 为 0.983333 ± 0.020592、0.970052 ± 0.032119、0.838281 ± 0.125389；Q2-T0/T1/T2 为 0.992448 ± 0.008073、0.989062 ± 0.009312、0.992448 ± 0.008073。
- 含冷启动的完整 Mean/SD/P50/Min/Max 见 `phase_d_prediction_summary.csv` 和 `phase_d_prediction_by_layer.csv`。

## 层间预测定义与控制

- E0：目标层 `q_proj(layer_input)` 后执行 RoPE，省略 Self-Attention 与 `norm2`。
- E1：目标层 `q_proj(norm2(layer_input))` 后执行 RoPE，只省略 Self-Attention；在目标 Self-Attention 前有结构提前量，但未测量时间。
- E2：精确执行 `_forward_sa` 和 `norm2`，再执行目标层 Q Projection+RoPE；投影前输入逐位匹配真实 Query 输入，提前量为零。
- Query Cosine 是逐 Token 后再对 Case 汇总；Q64 Score Error 只对 64 个均值代表的条件 Score 计算，不是全 4096 Query Score 误差。
- Q2 Recall 与 O1 Recall 是不同参考集合，分别保留；E2 的 Q2 Recall=1 只验证实现，不代表相对 O1 完美。

## 缓存策略与计数规则

- C0：每帧开始清空 Resident；没有跨帧驻留。Prefetch 只在当前帧内有效。
- C1：标准 LRU；只有 Demand Touch 更新 LRU 顺序，Prefetch 不伪造需求热度。容量满时淘汰最久未使用 Block。
- C2：每帧开始全部历史计数乘 0.8；只有 Demand 使计数加 1，上限 1,000,000。Prefetch 不增加计数。淘汰顺序按 `(heat, last_demand_frame, block_id)` 最小值确定。
- 插入顺序统一按 Block ID 升序；Active Set 始终为当前真实需求 128 Blocks，Resident/Prefetched 不参与 Attention 集合计算。
- Demand Hit 在 Prefetch 插入后、Demand 补准备前计算；Miss 是此时仍未驻留的 Active Block。
- `New Prepare Events = 新 Prefetch 准备次数 + Demand Miss 补准备次数`。同一 Block 若在预取后被淘汰且再次 Miss，按两次逻辑准备事件计数。
- `Prefetch Accuracy` 是预测集合与当前 Active 的交集除以预测数；`Prefetch Demand Coverage` 只计预取后仍驻留且属于 Active 的 Block。
- `Redundant Prefetch` 是“已经驻留或当前未需求”的预测集合并集，不等于 False Prefetch；两者分别保留。
- `Eviction Count Total` 是三层独立仿真在 F17 的累计值之和，不是逐帧累计值的平均。

## 逻辑字节与 Repack

- 原始 64 维 Memory：`16 Tokens × 64 × 4 bytes = 4,096 bytes/Block`。
- 投影后 K/V：每层 `2 × 16 Tokens × 256 × 4 bytes = 32,768 bytes/Block`，不默认跨层共享。
- 每帧完整紧凑 Repack 固定 128 Blocks：Memory 524,288 bytes，投影后 K/V 4,194,304 bytes。
- 这些是逻辑计数，不是 DRAM 流量、分配器统计或实测传输时间；预测和管理开销没有转化为延迟。

## 复用距离与 Working Set

复用距离为同一 Block 相邻两次需求之间的不同 Block 数；首次使用单独记为 Cold，不以 0 冒充。每帧 Working Set Size 固定 128，同时记录累计不同 Block 数和缓存峰值。

| Trace | 层 | Cold First Use | 有限复用距离 Mean ± SD | P50 | Max |
|---|---|---:|---:|---:|---:|
| O1 | L1 | 152 | 3.195064 ± 20.453177 | 0 | 147 |
| O1 | L2 | 131 | 0.300705 ± 6.199184 | 0 | 128 |
| O1 | L3 | 131 | 0.101018 ± 3.609892 | 0 | 129 |
| Q2 | L1 | 139 | 1.018125 ± 11.430029 | 0 | 134 |
| Q2 | L2 | 130 | 0.100939 ± 3.608480 | 0 | 129 |
| Q2 | L3 | 130 | 0.300469 ± 6.196762 | 0 | 128 |

## 文件索引

- 验证门：`phase_d_access_validation.json`、`phase_d_cache_validation.json`、`phase_d_layer_validation.json`、`phase_d_validation.json`，均为 PASS。
- 原始表：`phase_d_trace.csv`、`phase_d_prediction_metrics.csv`、`phase_d_layer_prediction.csv`、`phase_d_cache_metrics.csv`、`phase_d_reuse_distance.csv`。
- 汇总表：`phase_d_prediction_summary.csv`、`phase_d_prediction_by_layer.csv`、`phase_d_layer_prediction_summary.csv`、`phase_d_layer_prediction_by_layer.csv`、`phase_d_cache_summary.csv`、`phase_d_reuse_summary.csv`。
- 大型 Trace 与预测集合位于未提交的 `results/raw/phase_d_*`；按当前交付要求不新增 Phase D 图件。
