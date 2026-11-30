# SM4-B Vulkan 生命周期验收报告

日期：2026-11-29。范围仅隔离Memory子系统，完成后暂停，SM4-C未执行。

## 正确性、安全与证据

- 最终正确性运行 `life-20261129-194408-correct-fair`：Top-K/MTP×B0/B1/B2/B3×深度1/2，共16组、6272次读取。Native检查Token数/原ID/顺序、FP32 feature位模式、空间及动态时间位置全部一致；独立脚本核验写入0..16、mask冻结、退休和压缩发布顺序及算子覆盖。
- 真实GPU arena跨预测帧保留；新帧上传、完整读取、freeze、一次索引构建、迁移、重复稀疏读取、退休、Fence回收及复用形成连续Trace。
- Recording retain、submitted Fence和Host frames table所有权分别处理。目标构建完成前不发布；旧块保留到主Fence成功及正确性oracle完成。目标失败由回滚guard回收；旧状态保持有效。深度2另一个提交持有旧块，延迟释放到第二Fence确认。
- 故障CSV8项通过：错误Epoch、迁移提交后回滚、目标过期、旧GPU内容保留、OOM不发布、取消录制lease、过期generation、Epoch双提交排空。容量不足trial按预期OOM，不等于GPU执行错误。
- 两策略各17帧feature与64个边界值的GPU BF16 RNE/打包/解包通过；32组真实mask的GPU Union/Strict与CPU一致。输入/输出验证不依赖GPU历史结果当reference。

## 当前部署选择

首个SM4-C单图集成继续保留FP32 + CPU预计算索引作为正确性控制，并并行保留B1；不是宣布它速度最优。BF16Bits已经通过语义验证且容量更省，可作为独立存储开关，按补充采样评估延迟代价。GPU scan只在索引ready边界验证，尚不能替代完整生命周期CPU索引。B2本轮没有净加速，不应因既定主候选身份排除B1的负面性能对照。

## 七个验收问题

补充样本显示：BF16Bits的B1/B2生命周期P50均低于其FP32对照，但每配置仅12次，尚非60次确认性性能结论。GPU索引ready微实验P50约4.37/4.44ms（Top-K/MTP），CPU方案约6.05/6.33ms；需要在完整生命周期计入实际GPU Mask来源和调度后，才能决定是否替换已验证的CPU索引路径。

1. 跨帧GPU常驻Memory：是，限本轮离线Trace子系统；不是完整模型在线推理。
2. 生命周期与异步回收：覆盖的深度1/2、事务故障及Epoch排空通过；跨预测重叠调度尚未验证。
3. Union降低实际读取耗时：以性能报告新样本为准，不预设正收益，不用Host wall替代GPU读取时间。
4. 迁移摊销：分别给出Gather差额、迁移GPU成本与完整wall；不能将单次Gather比值外推生命周期或完整模型。
5. 分配容量：Top-K小幅降低，MTP增加；保留负面结果。Host backing及通用workspace均未隐藏。
6. 存储/索引：BF16Bits语义通过且feature容量约减半；是否采用按补充采样决定。CPU索引是完整生命周期已验证路径，GPU索引目前仅index-ready补充实验，不作为闭环已完成。
7. SM4-C条件：具备提交审核、进入单图Strict输入集成的工程基础；尚无完整Attention/在线闭环或设备性能收益保证。由用户批准后才实施。

## 失败、修正及版本纪律

原始missing SPIR-V、stale HAP、应用拒绝硬链接以及编译失败日志均保留。硬链接问题改为只读引用资产目录，未修改原始输入。O0诊断版本、旧提前退休版本、Dense重复扫描/完整身份表版本均保留但不作最终加速比分母。最终公平版两组均一次预计算索引，并上传相同数量的所选原ID。

性能360样本、单算子4320样本、GPU/CPU索引3840样本、格式对照96样本、容量48个trial均在`final_results/`。源码/Shader/SPIR-V、job配置、日志、原始CSV和输入资产哈希本地保存；历史CPU/K01基线不改、不push。

数值oracle在GPU读回时逐元素运行并以异常终止失败组；生命周期大向量并未逐次另存完整二进制。保留其检查CSV/事件/原始时间记录和可重建输入；先前76例完整GPU二进制仍在原目录。此边界不伪装为新增所有生命周期原始向量存档。

复现：按`SM4B_REPRODUCTION.md`，先correct门槛再followup；`lifecycle_run_registry.json`指向最终原始目录。SHA-256清单核验后再审核。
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
