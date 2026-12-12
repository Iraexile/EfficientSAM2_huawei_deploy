# RCR-03 执行协议

A 复用已核验 RCR-02 的 dog、drift-straight、soapbox，只在同 CUDA FP32 P1 路径重建 bike-packing、kite-surf、goat 三个新序列的独立 P1/Q75 全长与 Q100 F0–F7 控制。六视频必须匹配已冻结模型和运行契约，每视频 J&F 下降不超过 1 pp，沿用两类稳定性门。A 通过才进入 B。

B 固定使用已验证的 P1 私有捕获：dog、drift-straight、soapbox 各 F7（对象 1）。CPU FP32，4 intra-op 和 1 inter-op，PyTorch 同版本，连续串行执行 CFA-00 Replay 的 L0→L3。控制 A 使用成熟 Self SDPA 全量 Q + 原共享 Cross logits；候选 B 仅在实际 Self SDPA 中取现有 Q75 代表并在单次 Output Projection 后恢复。保持输入投影、原 RoPE 和完整 K/V，跨层由本臂结果继续计算，S64、Cross 和 FFN 使用本臂上游结果。CPU 计时以同步算子返回为止。

先做主 MA 输出、各层 Self/Cross、真实 S64 选取顺序、recent 返回与 Top-204 排名的 Q100 对照，atol=rtol=1e-4，ID 严格等同。核查全量 Replay 与固定参考数组的数值和 S64；Q75 检查缩形、非有限值及诊断误差。控制任一失败，停止正式计时。每状态全量和 Q75 各预热一次。固定三轮 ABBA、BAAB、ABBA，时间按统一方式覆盖完整主 MA 以及原 recent softmax/mean/Top-204，后二者仅计算一次。独立报告主 MA、外部归约和两者包含关系。评分主指标为从完整 MA 输入到 SMR Top-204 输出的配对总成本。记录逐轮差，报告每状态 Mean/P50/范围及正向轮数。若任何状态均值非正，或任一状态有非正向配对轮，本次不判为稳定正向。FIFO 状态提交、Memory Encoder、掩码预测和 E2E 不在重放边界。
