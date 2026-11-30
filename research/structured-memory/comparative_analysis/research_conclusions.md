# 历史研究结论

1. **V1 算法可行不等于硬件获益。** Window Selection 能保持部分候选的分割质量，但 Mate 80 自然负载微基准显示额外读取抵消连续访问优势。当前 Window Pack 没有足够系统级收益证据，应保留该负面结论。
2. **V2 解决的是存储与生命周期系统问题。** CASM 的精确 Membership / Mapping、Allocator 和延迟回收具有可复用价值，但 SM3-C 的 Segment 数值失败与 SM4-B 生命周期性能结果表明不能宣称全线通过或端到端加速。
3. **当前 C0 FP32 FlashAttention 路线已停止。** 两个固定 Replay 中正确性通过且完整 Score Buffer 被消除，但正式样本分别约慢 54.115% 和 49.639%。这不能外推为所有 Attention 实现都无效。
4. **QK/PV 与 Shape 是后续计算优化的重要证据。** QK/PV 占比与 SLM1 结果仅属于指定 Replay / Kernel。SLM1 是复合改动，最高 4.9413× 来自等 FLOPs QK Shape，不是完整模型加速。
5. **调度收益没有被历史数据支持。** Top-K 与 MTP 的指定提交优化分别为 -0.0833% 和 +0.4761%，不能把诊断 Submit / Wait 当作 GPU Kernel 瓶颈。
6. **QK-CF-01 没有性能结论。** 两个 Case 均在输入读回后发生 `unknown_exception`，退出码 21，无输出、无正式性能样本；Preflight 为 FAIL。
7. **后续研究应转向计算感知结构化。** 若继续，应让精确 Token / Block 元数据参与 Attention Tile、线程映射和数据复用，并与 Original Dense 和 E-store 在相同 Token、Mask、精度和计时边界下比较。该方向尚未在本归档中实现或验证。

所有理论 FLOPs / 字节量都不是实测带宽或加速；所有固定 Replay 和单 Kernel 数据都不是完整视频端到端结果；PC 数据不能外推到 Mate 80，Mate 80 单 Kernel 数据也不能外推到其他设备。
