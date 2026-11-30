# SM4-B 正式基线重测协议

此文补充并约束本轮Vulkan框架。SM4-B0指连接前准备阶段，与性能配置B0_original不同。历史P2A/P2B、旧GPU profiling、SM3-B/C PC时间均不得充当本轮分母或分子；历史Trace仅供输入/正确性参考。

| 配置 | 存储/读取 | 所回答的问题 |
|---|---|---|
| B0_original | 保留完整epoch空间历史；按原Token ID Gather | 新测的完整历史控制 |
| B1_rolling | 同格式Dense；只淘汰空间退休历史；相同Gather kernel | B0→B1：历史淘汰贡献 |
| B2_union | 同退休策略；Union压缩；预计算Strict索引；相同Gather线程映射 | B1→B2：Union与额外构建迁移的净贡献 |
| B3_gray | 同退休策略；Gray布局但Strict消费 | B2→B3：布局消融；次优先级 |

先完成B0/B1/B2的正确性与新采样，B3后续按同口径增加。当前case runner的A_dense/B_union是**单案例正确性路径**，没有历史持有策略，不能将它直接重命名为四个完整生命周期基线，也没有任何已测加速比。

## 固定容量与公平性

第一轮统一32MiB feature VkBuffer预算，避免完整18帧FP32历史被不公平OOM；若实测不足，四方案一同提高预算并重测。metadata、输出、canonical位置和staging按用途分别统计。不能给A增加额外Token、dispatch、布局转换或验证拷贝。各方案每次Gather读取相同key集合、同顺序、同输出布局、同64-thread工作组、同一scalar线程映射；B2多出的Compaction/metadata是真实额外成本，计入生命周期。

各方案使用同一批原始SMR mask，不把CASM数值输出反馈成另一组选择来制造不同工作量。本轮是Memory子系统Trace重放，不是模型闭环，完整Attention留到SM4-C。

## 两类Profiling必须分开

单算子：分别量index构建、metadata上传、Compaction、Gather、位置恢复；GPU timestamp包围实际dispatch/transfer范围，记录有效bit数和period。CPU记录encode、submit、wait及allocator。多dispatch管线可有GPU barrier，不能把Host等待相减命名为纯queue stall。

完整生命周期：新帧上传、完整读、mask可用、index构建、压缩迁移、Strict读、退休、真实完成后回收均计入；只比较同一采样边界。验证读回/文件写入放在计时外，必要校验仍对所有方案一致。单Gather更快不等于整生命周期更快。

初始CPU索引路径计入构建与metadata上传；若mask来自GPU，还需记录真实mask D2H和同步。GPU prefix/稳定压缩只有CPU路径正确后才比较，必须计入计数/目标分配容量确定的同步、scan workspace、dispatch和barrier，不能只报告scan shader内部时间。

## 重复、顺序与环境

预热每配置3次完整生命周期；正式6轮、每轮每配置10次，按B0/B1/B2全部六种排列轮转，180个生命周期样本，每配置60次。单算子单独同样排程。`measurement_schedule.csv`仅是待执行计划。每轮记录温度/供电/电量/可用频率/后台状态；不可获取的状态明确缺失。不以单轮最小值选方案。B3加入后使用四种轮转顺序及其逆序，重新形成四基线共同样本，不能将不同日期/温控数据拼成同一对照。

## 最小容量是独立实验

性能先在统一充足容量完成；随后各基线按4096-byte页粒度搜索给定first-fit策略下能完整通过同Trace的最小容量。每候选从新epoch开始，验证正确性、回收与输出；记录成功/失败容量、OOM阶段、最大连续空闲区、页碎片、初始化Dense、迁移双份与在途深度1/2。固定回收观察点避免GPU运行快慢改变分配轨迹。若未证明可行性对容量单调，不直接用二分结果声称全局最小，应报告实际搜索区间和策略限制。

分别报告payload、占页、VkBuffer logical size、vkGetBufferMemoryRequirements和vkAllocateMemory request、metadata/workspace、迁移/在途峰值以及可获取的进程RSS/PSS；VkBuffer不等于物理GPU总内存。没有DRAM/cache counter时保持N/A，不以逻辑字节替代。

BF16Bits在FP32正确后独立比较：四基线内各自FP32↔BF16Bits得到格式贡献，同一格式B1↔B2得到Union贡献。不得把两者叠加后只归因CASM。

当前状态：协议/输入准备完成；设备新性能样本0。生命周期调度、GPU timestamp采样、容量搜索和GPU prefix路径仍须在连接后的分阶段实现/验证，不能使用历史采样填补。
