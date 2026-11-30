# SM3-C Memory 所有权审计

日期：2026-11-29；范围：真实18帧正向、单对象、单初始Prompt、stride1、固定原始Top-K/MTP、无过滤。源码与结果在本目录，vendor未改。

## 原始持有路径与接管

`sam2_base.py:_encode_memory_in_output` 把新Memory写入current_out；普通Bypass Predictor的`_run_single_frame_inference`再转为BF16，存入全局和per-object cond/non-cond输出字典。空间Attention只读取最近六个非Prompt帧，不会自动删除已退出读取窗口的历史feature。真实在线baseline逐帧递增，18帧结束保留18×4096×64×2=9,437,184 bytes（9MiB）feature storage。ownership扫描按实际torch storage地址去重，不把字典别名重复相加。

CASM实例adapter接管`_prepare_memory_conditioned_features`：首次预测1从真实Prompt结果写入Dense；随后不再调用原始完整历史Memory拼接。MemoryAttention继续运行原四层、残差/FFN等，cross attention从CASM按层读取。`track_step`结束时取本候选新生成的Memory，沿原路径做BF16舍入，再以FP32页存储；把返回对象的`maskmem_features`设为None，避免Predictor再次保留完整历史。Prompt的已有字典别名在接管时递归清除，随后逐帧验证所有state字典内Memory feature引用为0。

`sm3c_online.py:ownership`统计的是state内名为maskmem_features的Tensor唯一storage，不能等同于整个进程无任何临时副本。候选feature编码输出在转交时短暂存在，验证读取、临时GPU输入、CUDA allocator缓存也会占用内存；这些不属于长期Predictor历史缓存。

## 其余所有权

- CASM Dense/Compact为CPU实际预分配16MiB总容量，mask和Selection metadata另计。签名压缩降低有效payload和占页，预分配容量不会随之缩小。
- 新MemoryEncoder原始输出是FP32，原Predictor本来即在缓存处舍入为BF16。CASM复用该舍入后的值，再存为FP32；没有改变权重/算术精度，但CPU池不享有BF16存储的每token二字节优势。
- 空间位置表共享；候选由原模型PositionEmbeddingSine生成空间表，叠加原训练时间向量，未读取历史Trace位置表。对象指针的位置按当前帧差、sine和训练projection独立重建。
- 对象指针继续由Predictor拥有，不在CASM另存一份；原始单对象字典保留18帧指针，读取时使用Prompt+最近15个，未伪称已经实现指针历史物理清理。
- Predictor仍保留预测mask、对象分数、图像特征缓存和共享位置常量。清掉Memory feature不等于清掉全部历史状态，更不等于整体进程内存下降9MiB。

## 实际内存口径

每主配置的`ownership.csv`记录18帧，候选t>=1的Predictor feature bytes全部为0。A_dense池payload采样峰值8MiB，B/D/E为7MiB（包含初始化未压缩阶段）；Compact迁移期间的旧/新双副本另见allocator与migration日志。池backing始终16MiB。原始baseline的9MiB是GPU BF16 feature缓存，与候选CPU FP32页不是同一内存类别，不能直接相减称作系统节省。

主baseline CUDA peak allocated为2,855,715,328 bytes；候选为2,839,982,080 bytes。这是PyTorch进程内allocated高点，受验证和临时输入影响，不是整体GPU物理内存或DRAM。RSS另列，包含读取NPZ参考及CPU临时数组。候选每层CPU→GPU回传带来额外成本，这个PC存储模型并非预期Native GPU常驻方案。

结论：**CASM未成为一套额外的长期完整历史Memory副本**，因为原Predictor的feature所有权已清除；但是16MiB预分配、FP32页、metadata、迁移临时和验证输入仍可能增加CPU/系统内存。后续Native必须复核GPU池常驻、pointer生命周期和真实峰值，不能只引用payload曲线。
