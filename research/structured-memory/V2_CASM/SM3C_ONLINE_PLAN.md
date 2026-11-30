# SM3-C 完整在线闭环实施计划（未执行）

SM3-B 已将内存池、索引、迁移和位置重建落为可运行PC数据结构。SM3-C首先保持PC前向受限epoch，以正常视频推理生成新Memory，替代当前Trace的延后观测数据源。不得直接把本轮离线重放称为在线闭环完成。

1. 冻结相同视频、权重、Prompt、FP32和Top-K/MTP参数；同内核原始SMR作为control。接入点为Base构造空间Memory列表之前，以及track_step产生四层mask之后。vendor使用隔离wrapper/adapter，不改原文件。
2. 原始MemoryEncoder生成f的64维feature和对象指针后立即入Dense/PointerStore；Attention对最近帧的重要性score产生mask，绑定真实Object/Frame/Epoch/Generation。CPU单writer串行发布；执行顺序不再由文件名推导。
3. 预测t前执行空间退休和安全压缩资格检查；`max(7,f+2)`前不可压缩，任何重新Prompt、逆向、stride变化和过滤请求明确拒绝并开启新epoch；若需交互，先设计完整备份或可复算策略，不能丢失Dense后切回。
4. 先B_union Strict Order闭环，再E_gray Strict Order；逐帧核对输入、四层输出、mask集合、最终分割和空间/时间位置编码，保持atol=rtol=1e-4。Permuted模式只有在无mask变化的完整闭环中才可标为候选语义等价；数值失败保存并停止该配置的等价性结论。
5. 对照A_dense、B_union、D_binary、E_gray、F_independent同容量和同提交方式；明确比较一次构建、迁移、索引metadata、读复制、位置恢复、allocator与峰值双份成本，不只比较Attention。第一轮至少现有18帧；随后扩展多对象/长视频需要单独修改epoch契约和证据。
6. 只有PC闭环完成后再审核HarmonyOS Native移植：固定宽度POD表、VkBuffer页池、uint32 offsets/IDs、单writer事务、真实Fence/timeline completion后回收。PC模拟Fence结果不能替代Vulkan同步验证。本计划不授权本轮连接Mate 80或实施Native。

停止/验收：完整闭环首次mask分歧必须保留，不能换用Trace mask继续宣称在线相同；强制操作拒绝、容量耗尽、epoch销毁、待完成引用均需在线测试。端侧性能与DRAM/cache证据仍属后续独立实验；目前只具备进入**受限PC在线闭环原型**的条件。
