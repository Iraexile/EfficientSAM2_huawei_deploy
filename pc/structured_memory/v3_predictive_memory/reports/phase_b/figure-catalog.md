# Phase B 图件目录

## `figures/phase_b_skewing`

**核心问题**：SVD Skewing 是否比原始坐标选择更可靠地保持完整 Score，以及联合显著性重排带来何种额外收益。

**图级结论**：B1/B2 明显降低 Score 误差并提高局部与条件内部排序召回；B2 相对 B1 的配对收益主要体现在幅值误差，而不是平均 Top-K 召回。

### Panel a — Score 近似主证据

- 角色：主要定量比较。
- 数据：全部 18 个评价 Case，每 Method/Rank 的 Mean ± 样本 SD。
- 读法：B0 的误差远高于 B1/B2；r=64 优于 r=32。

### Panel b — 逐 Query 排序保持

- 角色：局部排序验证。
- 数据：每 Case 先计算 4096 Query 的平均 Top128 Token Recall，再汇总 18 个 Case，Mean ± SD。
- 读法：B1/B2 的平均召回约 0.91–0.97，但这不是每个 Query 的保证。

### Panel c — 条件内部聚合诊断

- 角色：正交的聚合排序检查。
- 数据：条件内部 Softmax 质量均值的全局 Top128 Block Recall，Mean ± SD，n=18。
- 读法：SVD 表示也保持聚合排序；该指标不是完整 O1 Mass，也不证明紧凑输出等价。

### Panel d — B2 的增量收益与边界

- 角色：同 Case 配对分解。
- 数据：B2−B1 Score Relative L2 的全部 36 个差值；散点为单 Case，黑色菱形为 Mean ± SD，每个 Rank n=18。
- 读法：所有差值均为负，但 r=64 的收益更小；其它排序指标没有同步提高。

## 图件 QA

- Archetype：quantitative grid；Python/Matplotlib 后端；183 mm × 145 mm。
- 源码预检：21 PASS、0 WARN、0 FAIL。
- 最终渲染 Panel Alignment：PASS，1.5 pt 容差。
- PDF 实际最小字号：6.0 pt；6 pt 检查通过。
- 碰撞检查 strict：0 FAIL、0 WARN。
- 最终 PNG 已逐 Panel 检查：图例、误差条、零线、散点和坐标标签均可读，无遮挡。
- 源数据：`phase_b_skewing_source.csv` 和 `phase_b_paired_source.csv`。
- 108 行评价结果和 36 个 B2−B1 配对差全部使用；只有 B0 的无定义 SVD 能量不参与能量统计，不影响图件。