# SM4-B 正式性能报告

日期：2026-11-29。最终公平运行：`life-20261129-194534-final-fair`。所有时间单位ms；历史P2A/P2B/GPU数据均未参与比值。

## 正式基线

B0完整历史、B1滚动Dense、B2 Union Strict均复用一次构建的索引，并仅上传所选原始ID；共同Gather/Position shader、输出、输入Token与提交方式相同。B1/B2退休规则相同。独立CASM目标有效编译选项为-O2，保留-g；不改其他模型目标。

每配置预热3个生命周期，6种排列各10次，共每策略180次、每基线60次。单算子在t7/12/17、各4层分别相同排程，共4320条；其metadata准备在单算子计时外，完整生命周期包含metadata成本。B3只有正确性数据，无正式四方性能结论。

| policy | baseline | N | wall_P50 | wall_P90 | gather_P50 | position_P50 | migration_P50 | index_P50 | upload_P50 |
|---|---|---|---|---|---|---|---|---|---|
| mtp | B0 | 60 | 747.413 | 768.580 | 161.820 | 75.581 | 0.000 | 18.413 | 121.753 |
| mtp | B1 | 60 | 735.016 | 760.713 | 161.736 | 74.832 | 0.000 | 17.952 | 120.687 |
| mtp | B2 | 60 | 752.800 | 775.537 | 161.929 | 75.654 | 4.333 | 17.901 | 122.725 |
| topk | B0 | 60 | 697.667 | 730.450 | 144.385 | 69.227 | 0.000 | 14.163 | 115.289 |
| topk | B1 | 60 | 692.878 | 730.537 | 144.840 | 69.227 | 0.000 | 13.953 | 115.467 |
| topk | B2 | 60 | 707.389 | 724.550 | 143.861 | 68.857 | 1.870 | 11.266 | 116.768 |

## 摊销分析

以下为中位数的描述性差值，不是逐样本因果分解或显著性检验。GPU读取节省若不足以覆盖迁移，不声称GPU侧已摊销；wall比值独立解释，不能将CPU/上传变化称为GPU访存加速。

| policy | wall_B1_div_B2 | gather_saved_ms | migration_ms | gather_saving_minus_migration_ms |
|---|---|---|---|---|
| topk | 0.979 | 0.979 | 1.870 | -0.891 |
| mtp | 0.976 | -0.193 | 4.333 | -4.526 |

- topk: B1 wall P50=692.878ms，B2=707.389ms；Gather节省扣除迁移=-0.891ms。
- mtp: B1 wall P50=735.016ms，B2=752.800ms；Gather节省扣除迁移=-4.526ms。

本轮公平样本中两策略均未表现出生命周期净加速，GPU读取节省也未覆盖压缩迁移。该结论限定本实现、Trace和采样环境，不推断Union在其他负载上必然无效。
## GPU索引与存储格式补充实验

GPU索引为单工作组分块稳定scan，输出并集和四层Strict offsets。起点Mask已在GPU：CPU方案计入Mask D2H/同步、CPU构建、metadata上传及分配；GPU方案计入scan、计数D2H/同步和目标分配。全索引oracle读回在计时外；固定81940B索引workspace、1MiB通用结果Buffer及2MiB Host allocator另计。这是index-ready微实验，未将GPU索引接入完整反馈闭环，不能据此宣称完整生命周期更快。

| policy | path | N | wall_P50 | wall_P90 | GPU_index_P50 |
|---|---|---|---|---|---|
| mtp | CPU | 960 | 6.333 | 6.641 | 0.000 |
| mtp | GPU | 960 | 4.435 | 4.663 | 1.814 |
| topk | CPU | 960 | 6.049 | 6.430 | 0.000 |
| topk | GPU | 960 | 4.375 | 4.659 | 1.788 |

BF16Bits四路补充比较为每策略B1/B2×FP32/BF16Bits，每配置先逐位校验、预热2次，再4轮交替各3次，N=12/配置。它是补充采样，不冒充正式60次协议。FP32/BF16Bits使用同一支持双格式的shader、相同Token、输出FP32与提交边界。CPU打包成本包含wall；GPU编码/解码另外验证，未声称在生命周期上传路径中已经采用GPU编码。

| policy | baseline | bytes | N | wall_P50 | wall_P90 | gather_P50 |
|---|---|---|---|---|---|---|
| mtp | 1 | 2 | 12 | 726.375 | 749.948 | 166.069 |
| mtp | 1 | 4 | 12 | 751.422 | 781.350 | 168.420 |
| mtp | 2 | 2 | 12 | 736.135 | 746.418 | 166.188 |
| mtp | 2 | 4 | 12 | 757.472 | 780.311 | 167.580 |
| topk | 1 | 2 | 12 | 670.092 | 692.960 | 148.476 |
| topk | 1 | 4 | 12 | 720.673 | 741.609 | 151.123 |
| topk | 2 | 2 | 12 | 680.385 | 687.842 | 147.925 |
| topk | 2 | 4 | 12 | 721.334 | 735.272 | 150.109 |
## 测量边界与限制

- 本轮是直接 Vulkan Memory 子系统离线 Trace 重放，不是完整 EfficientSAM2 在线视频推理。没有 CPU feature Gather/Compaction 回退；CPU 负责 allocator、冻结索引与 oracle。
- 真实资产来自 SM3-C Top-K/MTP baseline：Prompt0、预测1..17、写入 Memory0..16。帧17新 Memory 未保存，未声称验证其写入/后续复用；mask16虽存在但本 Trace 内没有达到压缩边界。
- GPU Timestamp 为 ALL_COMMANDS 下 dispatch 与随后的 barrier 区间，不是单独 kernel 或单独 barrier 时间。period=156.25ns、validBits=64。Host wait 不是纯 queue stall；上传记录是 Host 包围 staging/copy/fence 的区间。未单独获得 GPU transfer/barrier 成本。
- wall 是一个17预测 Epoch 的累计时间，包含 Pool Host backing 初始化、新帧上传、索引/元数据、迁移、读取、位置、管理和关闭；不含持久 Context/Buffer/Pipeline 初始化、验证读回、CSV落盘和最后局部对象析构。正式样本关闭逐元素验证，先由相同版本正确性门槛验证。
- index_ms/allocator_ms/upload_ms 只覆盖各自明确埋点，并非完整互斥成本分解；其余成本保留在 wall。GPU 时间与 Host wait 重叠，不能相加为 wall。
- 固定容量32MiB feature pool，output64MiB、metadata4MiB、spatial1MiB、temporal1792B。性能 readback 只有4B占位；正确性/容量测试使用64MiB读回。不能把这两类总分配数字直接相减解释算法收益。
- 没有实测 LPDDR 流量、DRAM 带宽、cache miss 或物理连续性。本框架没有这些有效计数，不意味着芯片不支持。逻辑 Token/字节不是 DRAM 计数。
- 电池服务原始温度和USB供电记录见本地状态日志；频率未锁定、无 GPU 频率和 SoC 温度采样。轮转顺序用于降低偏差，不能消除 DVFS/后台干扰。
- 深度2是同一预测内两个真实提交/Fence，第二提交保留旧块并执行GPU copy；不是多个预测重叠流水线。timeline仅查询支持，未启用。
