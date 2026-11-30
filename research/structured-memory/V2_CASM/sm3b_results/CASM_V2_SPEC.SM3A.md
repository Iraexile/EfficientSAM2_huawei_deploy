# CASM v2 — SM3-A 规格与 SM3-B 候选设计

状态：CPU/NumPy 数学原型与有限 PC CUDA Replay完成；未实现手机系统。所有新增内容位于本目录；历史结果、vendor、权重和模型保持原样。

## 核心约束

对固定四层集合 S_l，每token的签名 `sigma=sum(2**l * [i in S_l])`。仅保留非零签名的并集 U，token只存一次，Token ID 与原始位置始终可恢复。`casm.py` 使用线性扫描、计数和前缀和构建布局；没有比较排序。空间4/8/16布局只排列 U，不扩张选择集合。F逐层数组允许跨层重复，作为连续读取上限参考。

Block Pool 分为 Dense 和 Compact 两区。Block Table 包含 Frame/Object/Pool ID、Base Offset、Capacity、Valid Tokens、Generation、Reference Count、State。Selection Table 按层存 signature membership、区间 offset/count、Token ID、位置映射；四层不能合并为一个 mask。Compact中 feature=64维FP32；position的空间部分及时间编码策略独立明确。对象指针尾部与最近帧都保持原顺序。

生命周期状态：`DENSE_PINNED / DENSE_RECENT / MASK_READY_BUT_DENSE → COMPACT_ELIGIBLE → COMPACT → RETIRED_PENDING_FENCE → FREE`。Allocate/Pin/Compact/Retire/Recycle均需Generation Validation；只有Fence完成后释放旧块。mask ready不意味着compact eligible，边界证明见 `SM3A_LIFECYCLE_PROOF.md`。

## 布局与读取

A完整token-major；B原ID升序并集；C空间窗口中的并集；D二进制签名分组；E过滤空组后的循环Gray顺序；F逐层独立紧凑数组。Strict Order 用原ID→物理槽逆表恢复原顺序；Permuted Order 顺连续区间消费，在空间RoPE按原ID施加后对K/V做相同置换。数学上softmax(QK^T)V对同步key/value排列不变；FP32不承诺逐位相同。原最近帧score必须映射回4096个原始ID；当前Replay将其保留在尾部，避免错误切片。

原型固定数据布局元信息：32-bit Token ID，8-bit signature，8-byte区间描述符；可选4096×4-byte逆表。GPU实际对齐必须实测，本轮CSV的16字节是成本模型假设；256字节feature行和512字节feature+position行在该假设下行起点对齐，不表示设备要求就是16字节。

## Pool方案取舍（未实现）

固定容量块：简单稳定，但每槽仍容纳4096 token时只减少有效载荷，buffer容量不变。连续页式子分配：Compact帧按页占用，减少pool有效占用，存在页内碎片与跨页区间；建议作为首个系统原型。变长连续块：较好贴合n，但存在外部碎片、迁移、峰值双份buffer和额外同步。Block Table基于GPU buffer offset，不使用CPU物理地址。

SM3-B建议同时实现B_union与E_gray，采用受限前向epoch、相同token集合和同样提交方式。B保证严格顺序较易，E减少物理区间但可能增加恢复顺序成本；F作复制量/连续访问参考。不将本轮的离线最优DP部署到设备。若Strict Order恢复抵消区间收益，应报告负结果，不转回窗口扩张。
