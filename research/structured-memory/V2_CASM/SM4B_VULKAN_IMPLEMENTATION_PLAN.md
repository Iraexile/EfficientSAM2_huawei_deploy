# SM4-B GPU常驻实施计划（待审核，未实施）

主候选B_union Strict，A_dense为rolling Dense系统对照，E_gray Strict仅作布局消融。D/E Segment的负面闭环结果完整保留，不进入生产路径；本轮不替换SDPA。

## 资源和接口

将Native Handle/BlockPOD/ViewPOD映射为固定宽度host表及GPU buffer offset，不传CPU物理地址。Dense/Compact逻辑分区可共用VkBuffer页池，也可独立allocator；先查询memoryRequirements.alignment、minStorageBufferOffsetAlignment、映射/flush粒度与大小限制。PC的4096-byte页不是Mate80已确认要求。优先FP32 storage复现；BF16Bits作为后续独立uint32打包/解包shader实验，不预设16-bit storage或BF16算术支持。

MemoryEncoder输出→Dense写入。必须明确该输出是否有elempack/cstep padding，用GPU布局转换或受检的pack1 view接入token-major行；不能将任意offset强行包装为ncnn VkMat。ncnn Net的weights、blob、workspace仍独立拥有；CASM pool pages拥有Memory，VkMat view与命令提交retain页租约。

## 两种索引路径

路径一：CPU构建Union/Strict索引并上传。输入为每帧四层4096-bit/bool mask，输出n个原ID与sum(k_l)个uint32 offsets，实际metadata字节按Native测量上传。若mask原本在GPU，必须计入D2H、同步与H2D，不能只算CPU几百微秒。

路径二：GPU签名、union flags、分层scan/prefix和scatter，生成升序Union与四层Strict offsets。B_union仅需稳定升序压缩；E_gray增加签名分组计数及组前缀。需记录dispatch/barrier、临时workspace和小数据调度成本。并行prefix不能改变Token顺序或重复/漏选。

先用同输入、相同最终metadata和同提交边界各跑最小探针，比较selector到可消费index的总成本，而非预设全部GPU化更快。本轮CPU对拍仅证明数据结构正确，没有手机时延选择依据。

## Compaction与Strict Gather

目标页分配→GPU复制选中64维原始feature→可选校验→完成信号→一次发布Block/Selection版本→旧块pending retire→最后引用完成后reuse。事务失败保留旧Dense映射。Gather按预计算offset读出原ID序列；用原ID恢复空间位置、按当前帧龄叠加时间向量，pointer tail独立。先与原始SMR紧凑输入逐位比较，再对Attention应用原atol=rtol=1e-4。

分配/发布是单writer host任务；多线程读端需明确Acquire/Release发布协议或锁。资源屏障处理transfer/compute写后读，真实Fence或timeline完成值用于跨提交页回收。Vulkan barrier不能代替host等待生命周期完成，模拟lease测试不能代替真机验证。

## SMR score与FIFO语义

原`window_bypass.py:WB_RoPEAttention_ca`返回的是**原始scaled QK logits**中最近空间帧4096个key的子矩阵 `[Nq=4096,4096]`，不含对象指针。`sam2_base.py:track_step`对这个子矩阵沿最近4096 key重新softmax，然后沿query取mean，得到4096个重要性分数；这不是全历史attention概率简单切片，也不是最终分割mask。

Top-K原代码保留int((1-.95)*4096)=204；MTP对每帧分数降序累计，以cumsum<=theta*frame_sum产生bool mask。四层独立；g生成的mask属于Memory g−1，五项FIFO满后才消费。若只暴露ncnn融合SDPA输出而没有最近4096 logits，则无法直接复现此统计，需单独导出或同数学计算，必须对softmax归约、tie和BF16缓存反馈做在线验证。不能从已有SDPA output声称selector已完成。

## 所有权和分阶段门槛

受限epoch内禁止重新Prompt、逆向、跳帧与过滤变体；t_safe=max(7,f+2)，t_retire=f+7，所有旧完整读取完成后才压缩。Predictor不得再长期保留同一完整Memory；Pointer Store单独保留Prompt和最近指针，空间退休不提前释放指针。迁移峰值、metadata、固定buffer capacity和进程峰值分别记录。

顺序：PC Native单测/对拍 → 独立Vulkan页池/复制/索引探针 → B_union Strict单真实Memory读 → 动态位置/QKV/RoPE → 最近帧score+Mask/FIFO → 有限在线四层 → 其他完整模型模块通过后再18帧视频。每步同输入和原容差；首个Mask分歧保留，不回填历史选择。Image/SAM Heads等阻塞不能被该计划自动视为解决。

计划不授权本轮连接设备，也不实施FlashAttention或Query Sparsity。
