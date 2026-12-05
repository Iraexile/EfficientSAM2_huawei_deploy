# Track B Block 索引 Errata（MVP05）

## 结论

历史 `v3_feasibility_first/src/export_track_b.py` 的 Track B 固定 ID 微基准使用了替代 Token 映射，不等价于 DAVIS 质量实验中的真实空间 4×4 Block。历史文件及结果保留，不静默修改或覆盖。

## 两种映射

DAVIS Track A 的权威定义为 64×64 row-major Token 网格上的 16×16 个空间 4×4 Block；每个 Block 含 16 个 Token。Track B 导出却把 Block `b` 映射为连续区间 `[16*b, 16*b+15]`。后者实际对应一行中的 16 个连续 Token，而不是 4×4 区域。

以历史 `bike-packing` F7、object 1 的四层真实 U50 Block IDs 做直接复核：

| Layer | 两种映射交集 | Legacy-only | 权威映射-only | 每层选中 Token |
|---|---:|---:|---:|---:|
| L0 | 1,120 | 928 | 928 | 2,048 |
| L1 | 1,236 | 812 | 812 | 2,048 |
| L2 | 1,252 | 796 | 796 | 2,048 |
| L3 | 1,124 | 924 | 924 | 2,048 |

四层映射均不相等。逐层哈希和逐 Token 差异见 `results/block_contract/`。

## 历史结论的合法范围

历史 Track B 数值只能解释为：**真实模型权重、合成 curr/memory 输入、替代索引映射下的固定 Shape CPU/NPU 微基准**。它仍可描述该替代图在给定 Shape、后端和计时协议上的延迟，但不能作为真实 U50 空间 Gather 局部性或真实在线视频收益的验证。

替代映射把连续 Token 区间作为 Gather，权威映射则聚集四个空间相邻行段；两者的内存访问局部性可能不同。因此历史加速比例不直接迁移到本轮。历史 Track A 的 DAVIS 质量运行始终通过 `indices_from_blocks()` 使用空间 4×4 Block，本索引错误不推翻其 GT 质量结果。历史 NPU 数值失败等负面结论也继续保留。

## MVP05 修正与验收

MVP05 不维护第二套映射，直接导入唯一的 `v3_layer_sensitivity/src/block_selection.py::indices_from_blocks()`。`src/block_contract.py` 已完成：

- 256/256 Block 均为真实空间 4×4 邻域，每块 16 Token；
- Block 间无重叠，合计恰好覆盖 4,096 Token，正反查一致；
- 重复及越界 Block IDs 被拒绝；
- 所有 Block 使用原始 row-major RoPE 坐标；
- 在非空 history mask 的受控数值测试中，E0 与四层 U50 的 post-RoPE K 均与原始全序列按原 Token IDs Gather 的参考逐位一致；
- E0/U50 的 history、recent 与 28 个 Object Pointer Token IDs 和值不变，Pointer 不施加 RoPE。

该测试使用明确标注的确定性合成单元测试 Tensor，只验证索引数学契约，不冒充正式真实视频输入。正式 Phase A 性能与数值链另用因果 DAVIS U50-O1 闭环采集的真实 Trace。
