# Structured Memory 独立技术审查报告（Kimi，2026-11-26）

审查方式：只读。通读 Codex 五份审计/计划文件后，对所有关键结论到源码、ncnn 包和设备记录逐一独立复核；与 Codex 不一致或需要修正的地方明确标注。未修改代码、未运行实验（仅做了 torch.cuda.is_available() 只读探测）。

---

## 1. Structured Memory 功能支持矩阵

| 能力 | 状态 | 证据 |
|---|---|---|
| 原始动态 SMR（Top-K/累计阈值 mask + token 级 K/V 选择） | **源码确认存在**，但只在运行时类替换路径中 | `sam2/modeling/sam2_base.py:1264-1293`、`build_model/window_bypass.py:1305-1384` |
| 现有 16 张 GPU 图是 Full Attention 基线 | **确认**（表述需修正，见 §2） | `pc/scripts/capture_golden18.py:25-27`、`sam2/build_sam.py:100-116` |
| ncnn Vulkan SDPA 动态 K/V 长度 | **已支持**（Codex 文件未给出此结论） | `dependencies/sdpa_vulkan.cpp:512-534,601-641` |
| SDPA attn_mask（padding 不进 softmax） | **已支持** | `sdpa_vulkan.cpp:210-370`（Maleoon 非 0x5143，不受 Adreno workaround 影响） |
| 固定容量 Buffer + Valid Length | **已支持**（SDPA 内置 kv_cache 即此语义；VkMat 本身是 capacity 视图） | `sdpa_vulkan.cpp:458-509`（`create_or_grow_kvcache`） |
| GPU Gather / TopK / Scatter / Prefix-Sum 内置层 | **本构建没有**（层枚举无 Gather/TopK；shader 清单无 cumsum） | `layer_type_enum.h`（115 行全量）、`layer_shader_type_enum.h`（317 行全量） |
| 自定义 Compute Shader 注入 | **已支持且有工程内先例**（运行时 GLSL→SPIR-V） | `experiments/native/suite_rope_layout.h:11-32`（`ncnn::compile_spirv_module` + `record_pipeline`） |
| 动态 Tensor 组装（不重导 ONNX） | **可绕过**——现有 gpu_graph.cpp 本就是手写逐层执行器 | `experiments/native/gpu_graph.cpp:159-243` |
| Block Pool（预分配 VkBuffer + offset） | **需要适配**（常规 Vulkan 用法，无 API 障碍） | `gpu_graph.cpp:17-39` 已有自定义 Allocator 先例 |
| Vulkan timestamp / 设备 limits / memory heap 信息 | **Mate 80 未采集**（首个真机探针必做） | `experiments/native/vulkan_probe.cpp` 全文无查询；`GPU_DEVICE_RESULT.md:11` 只有 name/driver/api |
| 物理连续内存 / DMA-BUF / DMA 控制 | **受权限限制，首版不需要**（应用层拿不到，也不需要拿） | 同意 Codex 判断；Vulkan 1.3.309 设备 API 已确认 |
| PC CUDA（E0 与原型） | **当前可用** | torch 2.11.0+cu128 → `cuda_available True`，RTX 5070 Ti Laptop（驱动 621.24；nvidia-smi 报 NVML 初始化失败但 CUDA 计算正常，属工具链小异常） |

## 2. 原始 SMR：存在性、位置、以及"导出关闭了什么"的修正

**存在性（确认 Codex，补充精确机制）。** SMR 由三层组成：

1. **Mask 生成**（`sam2/modeling/sam2_base.py:1264-1293`）：对四层 `cross_attn_image` 注册 hook 取 attention score，四种策略——`random_mask` / `uniform_mask` / `topk_mask`（`get_topk_mask`，:251）/ 默认的**累计阈值**（`create_cumulative_mask_optimized_PF`，:283-307）。每对象 `mem_masks_stack` FIFO 长度 5。
2. **启用条件**（`sam2/sam2_video_predictor_with_bypass.py:1530-1531`）：`frame_idx > start_frame_idx+1 and self.prune_memory`；FIFO 攒满 5 项才首次拼出可用 mask（:1759-1765）。
3. **K/V 选择执行**（`build_model/window_bypass.py:1305-1384`，`WB_RoPEAttention_ca`）：对**中间历史帧**（排除首帧与最近帧、指针尾巴）做 bool 索引 `k[:,st:ed,:][:,mem_mask,:]` 再拼接，`apply_rotary_enc_prune` 同步处理 RoPE 位置。

**对 Codex 结论的修正（重要）。** Codex 说"导出时关闭了 SMR"。准确说法是：**导出和 golden 采集用的标准 predictor 从一开始就不含 SMR 代码路径**。`build_sam2_video_predictor`（`sam2/build_sam.py:100-116`）实例化的是 `sam2_video_predictor.SAM2VideoPredictor`；SMR 需要 `build_WB_model`（`window_bypass.py:1710`）在运行时把 `sam_predictor.__class__` 替换成 `SAM2VideoPredictor_bypass`（:1751）并把 memory_attention 内部模块替换成 WB_* 类（:1828-1840）。`export_onnx.py` / `capture_golden18.py` 从未调用 `build_WB_model`；`enable_MeP_info=False` + `Mem_Frame_Prune=False` 只是第二重保险。**差别的影响是好消息：恢复动态 SMR 不需要改任何权重或模型结构，PyTorch 侧加一次 `build_WB_model` 调用即可（A5 答案）。**

**策略默认值（Codex 未指明，E0 必须固定）。** `tools/vos_inference_main.py:920-960`：`--topk_mask/--random_mask/--uniform_mask` 默认全 False，`--set_drop_ratio` 默认 0.95，`--MTP_theta` 默认 0.5。即只开 `--prune_memory` 时实际跑的是**累计阈值（MTP）策略**；Top-K 需要显式指定。E0 复现必须把策略、drop_ratio、视频、prompt 全部钉死。

**SMR 是否在计算图内（A4）。** 不在。它横跨：Python 层状态（`mem_info` dict、每对象 FIFO、hook）、运行时 K/V bool 索引拼接、predictor 帧循环。静态 ONNX 无法直接导出；只能走"固定容量 + mask/有效长度"的等价实现。

## 3. GPU 动态 K/V 的实际可行性（B）

通读 `dependencies/sdpa_vulkan.cpp`（ncnn 20261020 的实际实现）：

- **动态 K/V 长度：已支持。** seqlen 全部来自运行时 VkMat 维度（`forward` :528-534），以 push constant/调度尺寸传入（:601-641），管线特化只固化 attn_mask 有无、dtype、coopmat 特性（`create_pipeline` :59-120）——**同一管线服务任意 K/V 长度，不会因长度变化重编译**。
- **固定容量 + valid length：已支持。** 内置 kv_cache 路径（:458-509）就是"容量 buffer + `h=new_seqlen` 有效视图"语义，还带容量增长策略；不用 kv_cache 时 VkMat 本身也是底层分配上的逻辑视图。
- **Padding 不进 softmax：已支持。** attn_mask 作为第 4 输入（:526），Maleoon 不触发 Adreno 的 coopmat+mask bug（vendor 0x5143 限定）。
- **Gather/Index/Pack/Prefix-Sum：本构建无内置 Vulkan 层**，但**有先例的自定义 shader 路线完全打通**（`suite_rope_layout.h` 运行时编译 GLSL）。窗口 pack 的 shader 是简单的定址拷贝，工作量小。
- **是否需重导 ONNX：不需要。** `gpu_graph.cpp` 是手写逐层执行器（Split/Reshape 仅作元数据别名、自定义算子就地注入），K/V 组装在选择逻辑插入点由 C++ 完成即可。现有 `shapes.txt` 静态形状是执行器自身的约束，不是框架约束。

结论：**动态 K/V 在现有 Mate 80 GPU 栈上没有框架级障碍；唯一要写的是选择/pack 的自定义 shader 与执行器插入逻辑。**

## 4. Block Pool / Block Table / Selection Table 的技术限制（C）

- **预分配 Storage Buffer + offset 管理：可行**，是标准 Vulkan 用法；`gpu_graph.cpp` 的 `SuiteAlloc` 已示范自定义分配器。唯一要先测的是 `minStorageBufferOffsetAlignment`（offset 对齐基数）——**设备未采集过**。
- **Block/Selection Table 作为 GPU Buffer 被 shader 读：可行**（普通 SSBO 绑定；定长头 + ID 列表布局即可，同 Codex 设计）。
- **4KB 对齐：无规范依据**，真实约束是 `minStorageBufferOffsetAlignment`（通常 16~256B）；以实测为准，不要预设 4KB。
- **物理连续内存 / DMA-BUF / DMA、SRAM 控制：应用层无权限，且 v1 不需要。** LPDDR 统一内存架构下，host 可见的 device-local heap 类型也要等 heap 枚举实测。明确：这些属"受硬件/API/权限限制"，但都可绕开（普通 VkBuffer 足够 v1）。
- **需要实测的设备属性清单**（首个真机探针）：`minStorageBufferOffsetAlignment`、`maxStorageBufferRange`、compute queue `timestampValidBits`/`timestampPeriod`、memory heap/type 枚举、cooperative matrix 支持（影响未来 SDPA 调优）。当前一条都没有。

## 5. Profiling（E）

同意 Codex 的分级，补充两点独立核对结果：

- 现有 `submit_wait_ms` 是**逐层 host 阻塞墙钟**（`gpu_graph.cpp:231-234` 每层一次 `submit_and_wait`），且 SDPA 占比是把 475 层的串行提交时间求和——**它会系统性高估流水线下真实 kernel 时间**，做瓶颈论证前必须上 Vulkan timestamp query（`VK_QUERY_TYPE_TIMESTAMP`），前提是设备 `timestampValidBits>0`（未验证）。
- "Logical Copy Bytes / pack 字节数"这类指标可在自定义 pack shader 和执行器里精确埋点（分配、拷贝次数、字节均可数）；DRAM 字节、cache miss 只能等 Graphics Profiler 真机验证后再决定是否可用——**当前一律按"理论值"标注**。

## 6. PC 先行实验可行性（D）

| 实验 | 平台 | 判断 |
|---|---|---|
| E0 原始 SMR 参考运行 + trace | PC 可完全完成 | 路径已闭合：`build_sam2_video_predictor` → `build_WB_model`（`--prune_memory` + 显式策略）→ `propagate_in_video`；18 帧 bedroom 素材与权重都在本地；CUDA 已验证可用 |
| PyTorch Structured Memory 原型（window 量化选择） | PC 可完全完成 | mask→window 的 any-hit/threshold/topk 量化是纯张量操作 |
| Window Selection 正确性（输出与分割质量对比） | PC 可完全完成 | 与 E0 同输入对拍，指标 maxabs/超限数 + IoU |
| 初步参数搜索 | PC 可完全完成 | window 4/8/16 × 策略，预算可控 |
| CUDA/Vulkan 数据搬运微基准 | PC 可做，**结论不可外推** | 离散 GPU（独立显存、PCIe 拷贝）与 Mate 80 统一 LPDDR 架构的搬运成本结构完全不同；只能验证"量级与方法"，不能外推数值 |
| 动态 K/V、pack、timestamp 真机验证 | **必须 Mate 80** | 框架能力我已从源码证明，但设备数值、对齐、计时只能真机采 |

**路线建议：先 PyTorch 验证算法，再 Vulkan 验证 kernel**——确认。理由：E0→window 量化的语义差异（选哪些 token）是算法问题，与后端无关，PC 迭代成本比真机低一个数量级；等 window 策略冻结后，GPU 侧只剩"把同样的选择高效搬运"这一个工程问题。

## 7. 真实阻塞项 vs 可绕开项

**真实阻塞（只能实测或等外部）：**
1. Mate 80 设备 limits/heap/timestamp 未采集——半天探针可解，不阻塞 PC 工作。
2. Graphics Profiler 对 Maleoon 920 compute dispatch 的 counter 粒度未知——影响的是证据等级，不影响实现。
3. 物理连续/DMA 类能力——权限不可达，但 v1 架构不依赖。

**可绕开（不应当作阻塞）：**
1. ncnn 无内置 Gather/TopK——自定义 shader（有先例）。
2. 动态 K/V——SDPA 原生支持，无需重导 ONNX。
3. 原 SMR 不可静态导出——固定容量 + mask 等价实现。
4. PC↔手机绝对数值不可比——按 G0/E0/Proposed 分平台报告即可（Codex 计划已正确要求）。

## 8. 推荐最小可运行原型

**P0（PC，1~2 天）：E0 trace。** 用 `tools/vos_inference_main.py` 同款参数在 18 帧 bedroom 上跑 `--prune_memory` + 显式 `--topk_mask --set_drop_ratio`（和一组 MTP 对照），落盘每层 bool mask、选中 token 数、K/V 长度序列与每帧输出。产物直接回答"原始 SMR 实际保留多少 token、四层 mask 差异多大"。

**P1（PC，2~3 天）：window 量化原型。** 纯 PyTorch：把 E0 的 token mask 按 4×4/8×8/16×16 窗口做 any-hit 量化，重放 attention（只改 K/V 集合，不动权重/RoPE 排除语义），与 E0 及 full-attention 分别对拍输出 maxabs + 分割 IoU。产出第一组 Pareto 点（窗口×保留率×质量）。

**P2（Mate 80，1 天）：设备能力探针。** 扩展现有 vulkan_probe：limits/heap/timestamp 采集 + 一个随机 gather vs 连续 pack 的微基准（自定义 shader），验证搬运收益方向。

**P3（Mate 80，2~3 天）：K07 8×8 any-hit 端到端。** 在 gpu_graph 执行器里插入固定选择表的 window pack，跑通 K07（7 帧平台点）并埋点 pack/SDPA/readback 分段计时。

P0→P1 无外部依赖，建议立即启动；P2/P3 等 P1 的窗口参数冻结后再上真机。

---

审查完成，已暂停，等你决定是否启动 PC 原型（P0/P1）。
