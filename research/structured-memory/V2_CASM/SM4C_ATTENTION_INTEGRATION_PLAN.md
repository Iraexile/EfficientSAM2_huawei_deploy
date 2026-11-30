# SM4-C Attention 集成计划（待审核，未执行）

范围：先将已验证的 B_union Strict Memory 子系统接到一张真实 Memory Attention 图；不自动开展完整模型、FlashAttention、Query Sparsity、NPU 或其他模块修复。SM4-B 的 Memory replay 与完整在线推理严格分开。

## 前置验收与候选

依据 `vulkan/SM4B_VULKAN_ACCEPTANCE_REPORT.md`、性能及容量报告决定是否批准。B1 Rolling Dense 必须继续作为系统对照；B2 Union 是语义候选，不预设读取更快或容量更小。B3 Gray Strict 只有正确性覆盖，未获得正式四方性能数据时不选其为性能胜出者。Segment 负面结果不进入生产路径。

BF16Bits 与 GPU 索引分别设开关。CPU/GPU 索引微实验仅覆盖索引 ready 边界，不代表已将 GPU Mask 更新接入完整生命周期；应先确认真实 Mask 所在设备，再按实际传输成本选择。

## C1：锁定 ABI 和所有权

1. 复核真实 Native Memory Attention 的输入 token-major FP32、ncnn `VkMat` 的 dims/elempack/cstep、存储格式、allocator 和 Buffer offset。
2. CASM 的 GPU arena 目前是直接 Vulkan `VkBuffer`，不是已经验证可互换的 ncnn `VkMat`。只有核实 ncnn device/queue、descriptor、buffer ownership、allocator 生命周期后才能桥接。禁止把独立 Context 的资源直接传给另一 device。
3. 首个版本明确由 CASM 拥有历史空间 feature；Predictor 只持所需句柄，不能额外保存完整空间历史。对象指针和其 FIFO 独立管理。移除重复持有必须经过所有权测试，不覆盖原基线。
4. 当前 Native `casm::Pool` 的 CPU vector backing 真实存在；后续可设计仅分配元数据的 GPU allocator，但须独立验证，不把它假定为本轮已经消除。

## C2：一张真实图，Strict 输入对拍

从 memattn_k01 开始，使用 CPU Golden 和原 GPU 输入，不调整模型、Token 集合、容差或 SDPA kernel。先对比 Gather 后 feature、原 Token ID、空间位置、随年龄变化的时间位置、指针顺序，再比较 K/V projection、RoPE、Attention 输出。FP32 与 BF16Bits 恢复后的输入均要求逐位等价；后续算术保持既有严格容差 `atol=rtol=1e-4`。

原始 SMR 最近 4096 个 Key 的 Score 切片、四层统计、归一化、Top-K/MTP 更新和 Mask FIFO 必须按真实源码复核；不能用已经压缩的历史帧替代“最近完整帧”统计，也不能由离线 Trace 回填 Mask。发现第一次分歧，保存输入、Score、Mask、原 ID 和逐层输出后停止扩大覆盖。

## C3：真实资源完成信号

保留 recording / submitted / completed 三阶段引用。迁移目标未完成前不发布，旧块在发布后退休，所有引用完成后才能复用。跨预测帧并行不能只复用 SM4-B 的同一预测内双提交证明：需另外验证多帧在途、队列依赖、元数据不可变快照、取消、关闭及 OOM 回滚。默认继续使用实测 Fence；timeline 仅有能力查询，启用需新测试。

## C4：在线闭环与公平性能

输入正确后，才扩展16张 Memory Attention 和18帧反馈闭环。每个候选独立生成 Memory/Mask，不回填历史 Mask。保留原 Predictor 对照并审计完整历史是否仍被 CPU/GPU 重复持有。

重新 Profiling 完整 Attention：CASM 写入、Mask 传输、索引、压缩、Gather、位置、projection/RoPE、未改动 SDPA、同步以及模型输出。比较 B1/B2 同格式、同输入、同 Token 集合、同提交边界；BF16Bits 单独归因。SM4-B 单 Gather 或 Memory 子系统时间不能外推为端到端收益。

## 进入条件与停止

可进入条件：最终 SM4-B 正确性、事务安全、实际容量证据和原始样本可复核，明确接受其负面结果及测量边界；由用户批准 C1。若未取得 DRAM/cache counter，仅讨论应用层字节、GPU 时间和实际分配请求，不宣称实测 LPDDR 带宽改善。

本文件是后续方案；本轮不实施以上步骤，不连接额外设备、不修改 SDPA、不推送远程。
