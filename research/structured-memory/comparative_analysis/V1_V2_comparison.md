# V1 与 V2 / CASM 对照

| 维度 | V1 Window Structured Memory | V2 / CASM |
|---|---|---|
| 核心目标 | 把离散 Token 选择转为 Window 访问 | 解耦逻辑 Memory、四层选择与紧凑物理存储 |
| 选择语义 | Any-hit / Threshold / Top-K / Hybrid 会扩展 Key 集合 | 以 Signature、Membership 和 Mapping 保留各层精确选择 |
| 数据组织 | Window Pack、Selection Table；Block Pool / Table 为设计与部分原型 | Logical Memory、Union、Compact Storage、Block / Page、Block Table、Allocator |
| 生命周期 | 未形成已验证的完整生产级跨帧回收系统 | Generation、Pin / Reference Count、Fence、延迟回收，含容量与故障注入 |
| 实现 | PyTorch Trace / 闭环原型、Vulkan Gather / Pack 微基准 | Python/NumPy、Native C++、Vulkan 与 CPU/GPU 对拍 |
| 数学等价 | Window 扩展改变 Attention Key 集合，不要求与原 SMR 输出逐位一致 | Dense / Union Strict 等配置可保持精确语义；Segment 数值失败不能忽略 |
| 主要正面证据 | P0/P1 映射、RoPE、顺序和闭环质量可测；GPU 输出对拍一致 | 数据结构、Allocator、迁移和故障恢复形成系统性实现与验证资产 |
| 主要负面证据 | P2-A 自然负载 Window Pack 净损；额外 Token 增加 SDPA 工作量 | SM3-C 4 个 D/E Segment 配置数值失败，其中 2 个 MTP Mask 分歧；SM4-B 无稳定完整生命周期净加速 |
| 当前结论 | 停止当前 Window Pack 路线，不等于证明所有结构化访存无效 | 可复用为存储与索引基础设施，但不等于 Attention Kernel 已加速 |

## 设计、实现与验证边界

V1 的完整 Block Pool / Block Table 跨帧生命周期不能因 V2 已实现类似概念而回填为“V1 已验证”。V2 的 Native / Vulkan 生命周期验证也不能证明完整 EfficientSAM2 视频端到端加速。两者经过 Gather / Pack、Projection 和 RoPE 后，最终仍进入常规 Attention 路径；这正是后续计算结构化研究与存储结构化研究的边界。
