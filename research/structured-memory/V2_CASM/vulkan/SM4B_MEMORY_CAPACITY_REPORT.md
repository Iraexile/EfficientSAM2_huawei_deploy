# SM4-B 实际容量报告

4096B页、统一feature arena、first-fit。先PC穷举1..8192页的完整分配轨迹，再在GPU验证每个候选最小容量通过、少一页OOM；Top-K/MTP、B0/B1/B2、FP32/BF16Bits及深度1/2，共24组边界、48次真机trial。此结论限定固定完成观察点/分配策略/Trace，不是所有allocator的全局最优。

`capacity_oracle.csv`记录穷举与单调性；`final_results/capacity_trials.csv`记录真实GPU结果，trial逐帧日志也已回传。深度1/2的边界相同；不代表任意多帧并行不增加容量。

| policy | baseline | storage_bytes | min_pages | VkBuffer_bytes | Vk_allocate_request | Host_backing | peak_payload | peak_occupied |
|---|---|---|---|---|---|---|---|---|
| mtp | B0 | 2 | 2176 | 8912896 | 8912896 | 8912896 | 8912896 | 8912896 |
| mtp | B0 | 4 | 4352 | 17825792 | 17825792 | 17825792 | 17825792 | 17825792 |
| mtp | B1 | 2 | 1024 | 4194304 | 4194304 | 4194304 | 4194304 | 4194304 |
| mtp | B1 | 4 | 2048 | 8388608 | 8388608 | 8388608 | 8388608 | 8388608 |
| mtp | B2 | 2 | 1151 | 4714496 | 4714496 | 4714496 | 4707072 | 4714496 |
| mtp | B2 | 4 | 2301 | 9424896 | 9424896 | 9424896 | 9414144 | 9424896 |
| topk | B0 | 2 | 2176 | 8912896 | 8912896 | 8912896 | 8912896 | 8912896 |
| topk | B0 | 4 | 4352 | 17825792 | 17825792 | 17825792 | 17825792 | 17825792 |
| topk | B1 | 2 | 1024 | 4194304 | 4194304 | 4194304 | 4194304 | 4194304 |
| topk | B1 | 4 | 2048 | 8388608 | 8388608 | 8388608 | 8388608 | 8388608 |
| topk | B2 | 2 | 976 | 3997696 | 3997696 | 3997696 | 3988352 | 3997696 |
| topk | B2 | 4 | 1949 | 7983104 | 7983104 | 7983104 | 7976704 | 7983104 |

Top-K FP32：B1 8388608B → B2 7983104B，feature capacity降低4.834%；MTP：B1 8388608B → B2 9424896B，反而增加12.354%。原因是初始化Dense和五个目标迁移的双份存活。历史淘汰与Union收益必须分开；B0→B1主要来自淘汰。

## 总内存与重复持有

表中Host backing是真实Native vector预分配，与GPU feature arena同容量，不能忽略。每次读取的CPU metadata、Selection向量、frames/map、约18.25MiB完整Trace/位置/Mask输入、ArkTS/HTTP及驱动内部内存另计。离线fixture仍持有完整CPU输入历史，不能据此声称完整Predictor已经消除重复缓存。

实际Vulkan请求：feature为表内数值；metadata4194304B、output67108864B、spatial1048576B、temporal1792B；性能readback4B，正确性/容量readback67108864B。一次最多一份staging，最大1048576B（BF16新feature512KiB，但空间位置初始化仍需1MiB）。Buffer请求由设备实际日志记录，非GPU物理占用计数；额外驱动分配未知。

`peak_payload`是有效feature字节，`peak_occupied`含页内损耗及迁移双份；预分配arena容量与活跃占页不同。Selection metadata峰值见逐样本CSV，4MiB metadata Buffer未按payload动态缩容。进程RSS/累计HWM见`process_memory_observations.csv`；HWM跨任务累计，RSS取样在生命周期结束，不能当成每配置独立峰值。

BF16Bits feature容量约减半，但页取整、metadata和通用workspace不会减半。它保存同样BF16舍入后的feature，GPU用uint32打包/解包，不启用BF16/FP16算术。未以格式收益冒充Union收益。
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
