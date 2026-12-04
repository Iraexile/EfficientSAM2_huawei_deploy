# Phase A 图件目录

## `figures/phase_a_single_layer`

**核心问题**：D3 的真实压缩是否形成可重复、足以容纳 Selector 的时间预算。

**图级结论**：F7 正式均值显示 4.02–7.47% 的 A1 耗时下降，但快速筛选多数 Case 非正；A2 的完整 probe 将耗时提高到 A1 的约 8–12 倍。

### Panel a — 实际输入规模

- 角色：机制与规模验证。
- 数据：9 个压缩快速 Case 的确定性实际 Nk；右轴按同一 Nk 换算主路径 QK+PV GFLOP。
- 读法：A1 确实缩短 K/V，而非全长 Tensor 加 Mask。

### Panel b — 正式主比较

- 角色：主要定量证据。
- 数据：F7 L1–L3，均值 ± 样本 SD；每层每 Variant n=60 技术重复。
- 读法：三层均值为正，但误差条和配对差显示明显波动。

### Panel c — Probe-inclusive 压力测试

- 角色：成本边界与负面结果。
- 数据：全部 9 个压缩 Case，A0/A1/A2 均值 ± SD；每点 n=10；对数纵轴只使用严格正时间值。
- 读法：A2 完整 probe 和继承评分成本远大于紧凑主路径。

### Panel d — 剩余预算及稳健性

- 角色：跨 Case 边界。
- 数据：快速与正式配对 A0−A1 的均值 ± 配对差 SD；快速每 Case 10 对，正式每层 60 对。
- 读法：正值不是普遍现象；不同边界不可相加。

## 图件 QA

- Archetype：quantitative grid；Python/Matplotlib 后端；183 mm × 155 mm。
- 源码预检：21 PASS、0 WARN、0 FAIL。
- 最终渲染 Panel Alignment：PASS，1.5 pt 容差。
- PDF 实际最小字号：6.0 pt；5 pt 下限通过。
- 碰撞检查：0 FAIL、0 WARN。
- 最终 PNG 已逐 Panel 视觉检查：标签、图例、误差条、零线和对数刻度均可读。
- 源数据：`phase_a_single_layer_source.csv`、`phase_a_budget_paired_source.csv`。
- 未排除任何已执行的压缩快速 Case；L0 控制保留在 CSV/统计附录，不画入压缩 Case 面板。
