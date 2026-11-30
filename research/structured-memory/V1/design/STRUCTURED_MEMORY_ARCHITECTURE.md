# Structured Memory v1 架构设计（待实现）

## 设计边界

本方案针对 `STRUCTURED_MEMORY_DATAFLOW_AUDIT.md` 中的动态 SMR 路径。现有 16 张静态 ONNX 图是全量 Attention 基线，尚无 GPU 端窗口选择器。第一版先保留 FP32、原模型权重、原位置编码和对象指针顺序，把空间 Memory 的存储及选择单位改为固定窗口。选择改变 key 集合，会改变输出；正确性需与原始 SMR 及全量路径分别评估。

## 数据结构与布局

- **Block Pool**：初始化时为最多 7 个空间帧预留容量，每帧 4096×64×4 = 1,048,576 字节的 feature；位置编码若常驻另计同等大小。对象指针单独存储，最多 16×4×64×4 = 16,384 字节。容量按源代码导出图 m/p 上限计算，不是设备实测峰值。可采用一段大 `VkBuffer` + offset 或 ncnn `VkBlobAllocator` 的可复用子分配；优先避免每帧频繁新建 buffer。Block 内以 `window_id, token_in_window, channel` 顺序连续布局。64×64 网格下 4×4/8×8/16×16 分别对应 256/64/16 个窗口，每窗口 16/64/256 token，均整除；其他尺寸用 valid mask，padding 绝不能进入 Attention softmax。
- **Block Table**：`logical_frame_id, buffer_handle, byte_offset, valid, pin, generation, ref_count`。Shader 读取的是可绑定的 buffer 与偏移或描述符索引，不是 CPU 物理地址。Prompt block pin；复用时 generation 递增，避免过期 Selection Table 引用旧内容。
- **Selection Table**：至少按 `(object_id, frame_id, attention_layer)` 存储选中 window ID、count、generation、策略与 score 来源。四层原始 SMR 分别生成 mask（`sam2_base.py:1264-1293`），不能未经验证合成单表。GPU buffer 中先用紧凑定长头与 window ID 列表；排序与 tie-break 规则固定，空选择时保留原始强制帧/指针并记录。按 `frame_id` 的 FIFO 更新与原始 5 帧 queue 语义对齐。
- **Allocator**：CPU 管元数据与空闲链表，GPU 只消费已稳定的表。被正在执行的 command buffer 引用的 block/table 延后回收，直至对应 fence 或提交完成；复用时同时检查 generation、pin 和 ref_count。当前 `gpu_graph.cpp` 每层 `submit_and_wait()`，未来改异步提交时生命周期要求更严。不能以 host 侧 `release()` 为设备完成证明。

## K/V、RoPE 和访问映射

原始空间顺序为 row-major 64×64，`token_id=y*64+x`。窗口 `win_y=y/w, win_x=x/w`，窗口内 `local=(y%w)*w+x%w`；block 内 byte offset 为 `((win_y*(64/w)+win_x)*w*w+local)*64*4`。实际 GPU 存储还要以 ncnn `VkMat` 的 `elempack`、`cstep`、FP32 和对齐实测为准。K/V 并非输入原始缓存：`window_bypass.py:1305+` 先从 Memory 选择，再做 `k_proj`、`v_proj`、RoPE 和 attention。可比较“原始 feature window 布局 → 选择 → 投影”与“预投影 K/V cache”两种实现，但后者会增加缓存与位置编码复杂度；v1 优先前者。对象指针尾部不能按空间窗口处理；其 `num_k_exclude_rope` 由 `export_onnx.py:275-289` 参数化。

## Vulkan 可行性与限制

现有 `gpu_graph.cpp` 已使用 ncnn Vulkan、`VkMat`、blob/workspace/staging allocator，并有 buffer 复用基础。ncnn 官方 [Vulkan notes](https://github.com/Tencent/ncnn/blob/master/docs/how-to-use-and-FAQ/vulkan-notes.md) 与 [低层 API 指南](https://github.com/Tencent/ncnn/blob/master/docs/developer-guide/low-level-operation-api.md)支持 allocator 管理模式。因此 v1 可先用普通 GPU storage buffer、offset table 与一次窗口 gather/pack compute pass，随后复用现有 GPU Attention。具体 shader 接入点、内存别名和连续传输收益均待实现验证。

设备的 `minStorageBufferOffsetAlignment` 应通过 `vkGetPhysicalDeviceProperties` 实测，再将 block offset 向上取整；Vulkan [设备限制定义](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceLimits.html)只给出查询规则，不提供 Mate 80 的具体字节数。CPU 虚拟连续、`VkBuffer` 逻辑连续、物理连续是不同属性。当前没有设备证据证明应用可获得物理连续内存。DMA-BUF 与 Vulkan 的互操作需要相应扩展、句柄权限和兼容内存类型；[Vulkan 扩展规范](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_dma_buf.html)只说明通用机制，不证明本机支持。首版不依赖 DMA-BUF、ION 或物理连续分配；共享内存/零拷贝作为后续独立探针。

## 最小落地顺序

1. PC 端只读重放动态 SMR，保存四层 bool mask、对应空间 ID、RoPE 后 K 与输出，确定原始语义和更新时机。
2. GPU 上以 K03 或 K07 单图运行固定 8×8、Any-hit、固定 table 的 window pack，先验证地址映射、完整读回和原权重下的数值影响；不改原 ONNX。
3. 加入 pool/table/allocator 与异步安全检查，再扩至 16 图。先量测 pack、复制和 Attention，最后才评估共享内存路径。
