# SM4 Native/Vulkan 集成计划（待审核，未实施）

依据SM3-C：优先B_union Strict，A_dense作控制，E_gray Strict作消融。Gray/Binary Segment在MTP在线改变Mask，未证明语义等价，不能通过放宽阈值进入部署。

1. 将SM3-B Handle/Block/Selection/EpochContract变为固定宽度C++ POD，明确byte offset与token offset；沿用uint32 ID/offset，不假定16-bit ABI。单writer事务发布，读端取得generation快照并retain。
2. GPU常驻Dense/Compact页池，MemoryEncoder输出直接落入Dense；避免本PC原型每层D2H/H2D。alignment、memory type、device limits必须由实际Vulkan查询，4096-byte页是原型选择，不是设备已确认的要求。
3. B_union用GPU计数/前缀索引和预计算Strict offsets，GPU gather输出与原SMR相同原ID顺序，再接现有K/V Projection/RoPE/Attention；空间/时间位置和指针单独重建。初期不替换Attention kernel，不混入其他研究变量。
4. 压缩先分配目标、GPU迁移/校验完成、发布新表，再按真实Fence/timeline完成值回收旧块。模拟Fence单元测试只作参考；必须验证异步队列引用、错误回滚、OOM、碎片、重复释放与epoch关闭。
5. 明确唯一Memory所有者：已接管帧不能继续留完整Predictor副本；保留必要的Prompt、最近帧和独立对象指针。重新Prompt/逆向等请求明确拒绝或先结束epoch并从可恢复数据重建，不能静默切回Dense。
6. 先无手机的C++内存测试/ASan（环境支持时），再经审核连接Mate80：单算子 → 单真实frame → 同18帧闭环。每步比较feature、ID、动态位置、输出、Mask和分割。输入/权重不变、atol=rtol=1e-4。发现首个Mask分歧保存而不回填。
7. 性能按同一消费模式比较：构建、迁移、Strict gather、位置、传输、提交/等待及可靠GPU timestamp，另量分配容量、占页、临时峰值和进程RSS。硬件cache/DRAM counter若不可得则明确缺失；不以逻辑字节代替LPDDR。

门槛：B Strict全闭环正确+真实GPU路径+无重复历史所有权+生命周期安全后，才讨论Native收益。E Strict只有在相同约束下净成本优于B才升级候选；Segment须先解决已观测闭环误差。本计划不预设手机性能收益。
