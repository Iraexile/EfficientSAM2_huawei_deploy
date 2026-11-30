# EfficientSAM2 Structured Memory V1 / V2 and GPU Profiling Archive

本目录归档 EfficientSAM2 动态 Memory Attention 的两代 Structured Memory 研究及后续 GPU Profiling 证据。目标是保存设计、实现、验证和失败结论之间的关系，而不是把历史局部结果包装为端到端加速。

## 研究脉络

- **V1：Window 结构化。** 将动态 SMR Bool Mask 转换为 Window Selection，研究 Window Expansion / Packing、Token 映射、Selection Table 与 Block Pool / Block Table 的设计。P0–P1 验证映射和算法质量；P2-A 的真实 Mate 80 微基准表明，在所测候选中，额外读取抵消了连续访问收益；P2-B 路径审查没有发现足够证据支持当前 Window Pack 实现的系统级性能收益。Block Pool 的完整生产级跨帧回收并未在该路线中完成。
- **V2 / CASM：逻辑选择与紧凑存储解耦。** 以 Logical Memory、Union、Compact Storage、Selection Signature、Membership / Mapping、Block / Page、Allocator、Generation、Pin / Reference Count、Fence 和延迟回收管理真实动态选择。SM3–SM4 覆盖 Python/NumPy、Native C++、Vulkan、生命周期和故障注入。SM3-C 并非全部数值通过；SM4-B 也没有证明稳定的完整生命周期净加速。
- **GPU Profiling。** P3.1 的 FP32 C0 FlashAttention 正确且消除了完整 Score Buffer，但两个固定 Replay 均稳定更慢，因此停止该分支。P4 将瓶颈定位到 QK/PV、调度与 Shape，记录 SLM、GEMM 和提交方式对照；QK-CF-01 Preflight 因设备 `unknown_exception` 严格失败，无正式性能样本。

## 关键 Profiling 发现

| 指标 | 历史观测 | 适用范围 |
|---|---:|---|
| QK 阶段耗时占比 | 75.63% | P4 指定固定 Replay / 单 Kernel 口径 |
| PV 阶段耗时占比 | 16.70% | 同上 |
| Top-K QK/PV 延迟比 | 4.5373× | 指定真实工作负载 |
| MTP QK/PV 延迟比 | 5.5523× | 指定真实工作负载 |
| SLM1 整分支最高观察加速 | 4.9413× | 等 FLOPs QK Shape，1306.785 → 264.4635 ms；不是 Top-K QK |
| Top-K 提交优化变化 | -0.0833% | 指定调度对照 |
| MTP 提交优化变化 | +0.4761% | 指定调度对照 |

SLM1 同时改变 Shared Memory、K 循环展开、线程协作 / Barrier 和边界处理，不能把收益全部归因于 Shared Memory。GPU Timestamp、CPU Submit / Wait 与 Pair Wall 是不同计时边界，不得相加。固定 Replay、单 Kernel 与完整视频端到端结果不得混用。未获取的 DRAM、Cache、Occupancy、Spill、Stall、GPU 频率等 Counter 一律是 **N/A**。

## 目录与证据

- `V1/`：V1 设计、P0/P1/P2、源码、结果和验收材料。
- `V2_CASM/`：SM3/SM4 设计、Python、Native、Vulkan、失败与复测记录。
- `profiling/P3_1/`：FlashAttention Phase 0–3.1 的审计、正确性和负面性能结果。
- `profiling/P4_A/`、`profiling/P4_B/`：P4 两个检查点。
- `profiling/deep_profiling/`：细粒度 Profiling、统一复核和 QK-CF-01 失败 Preflight。
- `comparative_analysis/`：V1/V2 对比与总研究结论。
- `manifests/FILE_INDEX.csv`：每个已归档原始文件的原路径、归档路径、分类、字节数和 SHA-256。
- `manifests/EXCLUDED_FILES.csv`：所有未上传扫描文件及原因；未上传不等于遗漏。
- `manifests/EXPERIMENT_INDEX.csv`：实验范围、样本、指标与验收状态。
- `manifests/SHA256SUMS.txt`：归档文件校验清单。
- `manifests/DIRECTORY_TREE.txt`：目录树。

## 复现边界

公开归档不包含 `.npz`、`.npy`、`.bin`、模型权重、ONNX、HAP、库、可执行文件、恢复 ZIP、完整第三方依赖树和完整设备系统日志。CSV / JSON / 文本报告保留汇总证据，但不能替代被排除的大体积原始张量。完整数值重放需要本地原始 Trace 和相应私有运行环境，详见 `REPRODUCIBILITY.md` 与 `manifests/DATA_PROVENANCE.md`。

## 与后续 E-comp 的关系

V1/V2 主要在 Attention 之前组织存储、选择和生命周期；经过 Gather、Projection、RoPE 后，通用 Attention 仍接收常规 Q/K/V。后续 E-comp 的研究问题是如何让精确 Selection / Block 元数据直接参与 Attention Kernel 的计算映射。该方向不是本归档已经验证的功能，也不意味着 V1 Window Expansion 可作为数学等价的 Attention 语义。本归档仅建立历史基线，不包含 E-comp 设计或新实验。
