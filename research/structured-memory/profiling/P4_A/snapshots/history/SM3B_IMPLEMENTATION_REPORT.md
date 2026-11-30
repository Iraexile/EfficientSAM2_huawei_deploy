# CASM SM3-B 核心数据结构与生命周期实现报告

日期：2026-11-28。范围：独立PC实现、既有P0/P1 Trace生命周期重放、PC CUDA Attention验证。结论：具备进入受限PC在线闭环原型的条件；尚无Mate 80性能或真实Vulkan同步结论。

## 七项验收答案

1. **真正的变长存储与复用：已实现。** Dense/Compact各8MiB真实预分配NumPy byte buffer，4096-byte连续页first-fit；Compact按实际token数占页。旧引用ticket未完成不会复用；新分配Generation变化；空间退休后可以复用页。这里的“真实存储”指实际CPU内存读写，不承诺物理地址连续或GPU内存分配。
2. **真实Trace生命周期：通过全部已记录读取。** Top-K/MTP×A/B/D/E/F共10配置，17个预测时刻，共6120次feature/ID/位置恢复检查，全部逐位一致。四层mask在g生成描述g−1；t_safe=max(7,f+2)，t_retire=f+7。末帧17新写入的Memory未保存在既有Trace，明确标为NOT_OBSERVED，没有伪造补写；frame16是没有观察到稀疏复用的边界。单对象单视频，不推广到交互/逆向。
3. **Strict Index一次构建：已实现。** 每配置15个达到资格的历史帧，各一次发布/构建，重复压缩请求不重建。Strict读取只使用预生成uint32物理offset；全部读取的`index_full_scans=0`。
4. **Gray减少实际读取操作：在本PC segment实现中成立。** 每个区间确实执行一次feature `np.copyto`，不是只计逻辑区间。Top-K B/D/E为11223/796/440次；MTP为21535/602/396次。F各220次。Strict使用单次NumPy高级索引复制，仍须读取散布源行，不能把“1次API调用”当成1次DRAM事务。以上调用数不对应GPU dispatch数。
5. **动态位置编码：已重建并通过。** 共享空间表由原模型PositionEmbeddingSine重新生成，7个时间向量来自原权重；每次按原Token ID和帧龄重新相加，没有用完整保存memory_pos作为候选输入。全部6120次位置检查bitwise一致，包括同一帧跨多个预测时刻。对象指针位置用原sine+projection独立重建，保留Prompt+最近15指针顺序。
6. **迁移与索引成本：有实际诊断数据，尚无端侧摊销结论。** E_gray平均每次事务约1.18ms（Top-K）/1.30ms（MTP）；Strict索引平均3264/9645字节每压缩帧，E_gray总metadata平均5735/17646字节。PC计入构建迁移后，Gray未优于B_union；详见下面表格及原CSV。
7. **进入SM3-C条件：可进入受限PC在线闭环。** 本阶段仍使用冻结Trace，不是在线新mask反馈闭环；手机Native、真实Fence、多对象、重新Prompt与逆向均未验证。下一阶段按`SM3C_ONLINE_PLAN.md`先接入真实MemoryEncoder输出，不直接进入手机性能实验。

## 实现及事务

`core.py`提供PagePool/Block/Handle、不可变Selection、FrameView、EpochContract/EpochManager、PointerStore、PositionRebuilder。公共句柄包含Epoch/Pool/Block/Generation；Block Table可导出字段和单位，见`sm3b_results/block_table_trace.csv`。Reference Count为尚未完成ticket数量，pin单独计数。所有core读取返回copy，禁止访问退休或已回收块。

压缩事务先做mask容量sizing，再分配Compact目标，随后构建签名与索引、复制并验证feature，一次发布Block+Selection view；旧Dense退休后等待引用完成再回收。allocated/indexed/copied/pre-publish四个失败注入均保持旧view有效并回收目标。容量不足抛CapacityError，保留原Dense；不会用部分结果覆盖。模型参数冻结在EpochContract内；Epoch销毁未排空时禁止重建，已Compact块拒绝完整读取，重新Prompt/逆向/历史回溯明确拒绝。Pin、Retain、Release、Generation和Selection身份分别校验。

当前是Python单writer一致性模型；不会将Python赋值称为C++线程原子提交。Fence为显式submit/signal的PC模拟。Native移植要实现真实资源引用、锁或发布协议、Vulkan完成判据。

## 真实重放与计算路径

`sm3b_trace.py`依次处理新帧写入、完整读取、mask冻结、安全压缩、稀疏读取、空间退休与回收。数据源为已有P0 ma_io、mask及事件；新Memory f的feature在ma_f(f+1)首次可观察，因此离线重放按真实写入时刻注入该值，不重新运行模型。P1读取仅用于后续Attention对拍。

所有空间读取验证集合、无重复、Strict原序和feature bitwise；位置使用新系统生成值与保存值对照。PointerStore与空间池独立，空间退休不会删除仍需使用的指针。最终Epoch销毁后两池与指针均排空。独立事件检查器重建分配/引用状态，验证290次回收时无悬空引用，最终剩余分配0。

`sm3b_attention.py`针对Top-K/MTP×第7/12/17帧×四层×五布局×两模式，从CASM实际原始64维feature读取，加动态重建位置，执行64→256 K/V Projection，再按原空间ID施加RoPE，最后同数学Attention。四种检查（K projection、V projection、Attention、最近帧score）合计960项全部通过原atol=rtol=1e−4，无NaN/Inf、无新mask变化。Attention最大绝对误差为 **1.1920928955078125e−6**。Permuted路径在本样本范围可保持原选择；未来在线闭环仍需验证。

保存了48个E_gray Strict/Segment原始output/reference/ID/mask文件，独立检查器重新读取验证；其余布局有逐样本原始数值统计。没有隐去数值失败；本轮未产生数值失败样本。输入依赖读权限问题已在SM3-A有记录，本轮使用现有本机依赖，未安装新依赖。

## 实际索引和成本

所有ID与offset使用uint32；未假设16-bit GPU ABI。签名uint8为当前PC表示，若Native扩为uint32需要增加3n字节。索引metadata包括token ID、signature、四层Strict offsets、四层segment descriptors；不可变mask副本和Python容器内存单列，不能混在有效payload里。

| 策略/布局 | 平均总metadata B/帧 | 平均Strict offsets B/帧 | 平均事务 ms/帧 | Segment累计复制调用 | Segment累计读取 ms | Strict累计读取 ms |
|---|---:|---:|---:|---:|---:|---:|
| Top-K B_union | 7313 | 3264 | 0.515 | 11223 | 16.477 | 4.026 |
| Top-K D_binary | 5787 | 3264 | 1.167 | 796 | 5.116 | 3.813 |
| Top-K E_gray | 5735 | 3264 | 1.180 | 440 | 4.610 | 3.801 |
| Top-K F_independent | 7376 | 3264 | 0.415 | 220 | 3.902 | 3.080 |
| MTP B_union | 20795 | 9645 | 0.672 | 21535 | 27.855 | 6.535 |
| MTP D_binary | 17677 | 9645 | 1.313 | 602 | 5.516 | 6.427 |
| MTP E_gray | 17646 | 9645 | 1.298 | 396 | 5.207 | 6.329 |
| MTP F_independent | 21734 | 9645 | 0.565 | 220 | 4.982 | 5.312 |

每策略迁移15帧；B/D/E迁移feature共1,848,576字节（Top-K）/6,100,224字节（MTP）；F分别3,133,440/9,259,520字节。事务包括sizing、allocation、签名、索引、迁移、copy校验及发布回收。`migration_cost.csv`分别记录各段ns，`allocator_trace.csv`记录分配管理ns，`numeric_validation.csv`记录位置恢复ns，`layout_read_cost.csv`记录每次真实读/写字节与时间。

总生命周期墙钟包含反复读取NPZ、哈希和验证，首配置还包含资产哈希预热，不是公平的计算性能排名。实际操作成本可看分段指标；Strict/Segment两种读都执行是验证开销，生产只能按使用模式分别核算，不能将两者相加作为单次运行。当前Python循环构建签名的开销较大，不能按PC时间预测手机。

## 内存与碎片

每布局同样预分配Dense8MiB+Compact8MiB，实际backing容量固定16MiB。有效payload、占页、页内碎片、最大连续空闲页、外部碎片、RSS及进程Peak RSS分别记录。每个新Compact还有一次显式临时payload copy。迁移前旧Dense+新Compact同时存活，临时双份也保留在日志中。

| 模式 | 峰值占页含迁移重叠（字节） | 备注 |
|---|---:|---|
| A_dense（两策略） | 8388608 | 主池固定16MiB，Compact未使用 |
| B/D/E Top-K | 7475200 | 包括迁移时旧块仍存活 |
| B/D/E MTP | 7757824 | 同上 |
| F Top-K / MTP | 7548928 / 7991296 | 有跨层重复feature |

若计显式迁移临时feature，MTP F的payload高点可达8,636,416字节，超过A_dense的feature payload高点；这说明逻辑压缩不能直接视为峰值内存下降。RSS含Trace、NumPy、临时数组和验证，不是池容量；CUDA Replay是另一个进程，不能用本表声称GPU峰值下降。

![生命周期占页曲线](sm3b_results/lifecycle_storage.png)
![实际segment复制调用](sm3b_results/segment_copy_calls.png)

## 测试、复现与剩余限制

15项单元/异常测试通过，包含满池/碎片、Prompt/Recent、初始化禁压缩、重复压缩/释放、Generation/Selection过期、未完成full read、旧块延迟回收、四阶段回滚、Epoch销毁/重建、禁用操作、空mask/全mask、零/一次复用、指针独立epoch。NumPy边界检查与独立检查器未发现core逻辑泄漏/越界/悬空引用；没有原生ASan或真实Vulkan验证，不能声称已证明C++/GPU无内存错误。

```powershell
./experiments/run_python_args.ps1 pc/structured_memory_v2/test_sm3b.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/prepare_sm3b_positions.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/sm3b_trace.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/sm3b_attention.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/verify_sm3b.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/summarize_sm3b.py
```

原始输出、CSV、日志和资产哈希均在`sm3b_results/`，源码在本目录。`CASM_V2_SPEC.md`仅追加SM3-B修订并保留旧副本。CPU/GPU/NPU基线、原ONNX、vendor和历史Trace未改动；未连接手机、未启用FlashAttention/Query Sparsity、未推送远程。SM3-B完成后暂停等待审核。
