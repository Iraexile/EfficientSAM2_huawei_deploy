# MA-PROF-01 补测协议（运行前冻结）

任务：Issue #21。仅重审 Memory Attention 瓶颈，不开发或筛选新算法。

## 固定对象

- 算法：R0，即无跨帧缓存的 U50-S64-P1；真实动态 S64 Selector、完整 4096 Query 正式 Cross-Attention、原始 RoPE、recent raw-score 输出与原始四层串行 FFN。
- 输入：既有真实 P1 Replay 资产，`dog`、`bike-packing`、`drift-straight`，F7–F17，四层。
- PC：PyTorch CPU FP32，4 个 intra-op 线程，1 个 inter-op 线程，最高 FP32 matmul 精度。
- 轮次：每视频 3 轮；每轮依次运行未插桩和插桩 R0，顺序为 P/I、I/P、P/I。每轮每模式覆盖 F7–F17。模型在同一进程预构建。
- 停止规则：若三视频主要非嵌套分项排序一致，停止扩展；否则只诊断不一致，不机械扩充视频。没有性能淘汰门槛。

## 非嵌套主边界

每层报告 `self.total`、`prepare.total`、`cross.formal_total`、`ffn.total` 及 `layer_total`。前三者之后的残差为 `layer_total - 四项之和`。输入位置变换和最终 Norm 单独报告，不塞入任一层。

细粒度计时嵌套在上述边界内，不跨边界求和。Self 包括 Norm、QKV Projection、RoPE、QK、Softmax、PV、Output Projection 和 Residual。Prepare 包括 Norm2、Q Projection/RoPE、动态切片、完整 K Projection/RoPE、S64 子项、Top-128、ID 转换、Gather/Pack 和 V Projection。Cross 包括正式 QK、Softmax、PV、Output Projection 与 recent raw slice。

recent SMR 的 Softmax、沿 4096 Query 求均值和 Top-204 作为**独立边际诊断**在帧计时结束后运行；它不代表完整下一帧因果反馈路径，也不加入本轮 R0 Replay 主耗时。

## 正确性与测量完整性

- 正式计时前，在 dog F7 对原始与插桩 R0 比较最终输出、各层 Block IDs、Block scores、紧凑 K/V、Cross 输出、recent scores；采用历史 `atol=rtol=1e-4`，Block IDs 必须完全相等。
- 同时与采集参考比较最终 MA 输出，但不把 Replay 称为新因果闭环或质量实验。
- 每次前向读取输出元素；全部帧、层、轮次保留，不删除慢样本。
- 插桩开销由同轮同帧插桩减未插桩的配对差报告。分项占比只使用插桩运行；未插桩 R0 是实际基线。
- 每行记录绝对 ms；统计 Mean/P50/P90/SD，并保留逐轮配对结果。区间只描述固定样本变异。

## 机制与跨后端边界

- 实际 Shape 用于计算描述性 FLOPs 和逻辑 Score 字节数；不将其当作实测 DRAM 流量或延迟。
- CPU cache/DRAM、GPU occupancy 等没有计数器时记为 UNKNOWN。可由 QK、Softmax、PV 的受控实测及中间 Tensor 规模讨论机制，但不声称已证明硬件瓶颈。
- Mate 80 使用 Phase C 与 MVP-03-B 固定结果；GPU 使用 CAT-02A-R 固定结果。不同边界不相加、不拼成统一构成图。本轮不连接手机、不开发 GPU Kernel。
- 最终至多提出 3 个可证伪问题，每项写明实测瓶颈、机制假设、完全消除的 Amdahl 上限、强基线、控制变量、正确性门和停止条件。

## 禁止事项

不启动 CAT-02B/03、KVR 联合、全量质量实验、新 Selector、缓存、连通性、FlashAttention 或其他算法优化；不上传私有 Tensor、模型、数据、预测或本机绝对路径；不创建正式 GACP Claim、Approval、Result。
