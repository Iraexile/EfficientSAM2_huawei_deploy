# SM4-A Native/Vulkan 后端现状审计

2026-11-29。只读本机HarmonyOS工程、ncnn源码与历史结果；本轮未连接手机，也未构建/运行历史FlashAttention目标。

| 模块 | 已有证据 | 当前边界 |
|---|---|---|
| Image Encoder | 21图报告中有原ONNX及转换尝试 | rank-six window reshape转换阻塞；不能称为已有GPU图或完整pipeline |
| Memory Encoder | 两图135/134层完成、完整输出 | maskmem_features严重误差，位置输出相同；当前gpu_graph.cpp仍是memenc packing=true+DepthWise pack4绕路，不能按PR提案直接视为修复 |
| Mask Decoder/SAM Heads | cond/track原图及部署尝试 | cond PNNX访问异常、track ArgMax/Gather等未完整加载；未完成GPU执行 |
| Full Memory Attention | 16长度变体完整设备输出；K01/K02严格通过 | 其余14数值超限；是关闭动态SMR的固定图，不能外推动态视频能力 |
| 动态Cross Attention | GPU_FINE_PROFILING_VALIDATION_REPORT有限24个Replay通过，已有timestamp | 只含Cross SDPA/输出投影/必要layout，非selector、QKV/RoPE/FFN完整动态四层或闭环 |
| 原始动态SMR与CASM | SM3-C真实18帧PC CUDA闭环；B_union Strict通过 | HarmonyOS Native动态mask/FIFO和完整在线memory管理尚未集成 |
| CASM C++ | 本轮独立PC页池/索引/生命周期 | 尚未接ncnn/HAP/Vulkan；模拟lease不能当作真实Fence |

依据：`experiments/GPU_21_GRAPH_REPORT.md`、两个gpu_suite CSV、`GPU_FINE_PROFILING_VALIDATION_REPORT.md`、`SM3C_ACCEPTANCE_REPORT.md`。当前主工程`entry/src/main/cpp/CMakeLists.txt`包含多个隔离probe及不同实验ncnn构建，不能把一个probe的能力视为全部HAP生产推理能力。CPU原工程仍保留。

## 实际数据接口

ONNX memory为[N,1,64] FP32，curr=[4096,1,256]，输出=[1,256,64,64]；这不是VkMat的自动一一对应关系。`experiments/native/gpu_graph.cpp:84-90`禁用fp16 storage/packed/arithmetic/uniform；Memory Attention packing=false，memenc特例为true。输入上传后主动转为pack1，CPU读回也检查4-byte float和pack1。Static Reshape别名路径检查cstep、plane及元素总数，满足条件才改metadata，不能随意对任意pool offset重解释。

PC CASM原始Memory feature是64通道token-major连续行；Attention投影后为256维、1 head。Strict输出必须恢复原Token ID升序；Frame维度Prompt优先，随后按时间顺序，最后是独立指针尾部。BF16只是历史缓存格式，计算与权重仍FP32。Native本轮FP32/BF16Bits两种池不启用半精度算术。

## Buffer所有权与布局

本轮检查的ncnn源码为`pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/`。`allocator.h`中VkBufferMemory具有VkBuffer、allocator offset/capacity、VkDeviceMemory、mapped_ptr、memory_type_index和refcount，并记录access/stage状态；mapped_ptr可为空，不能据移动SoC共享内存直接假定可映射或零拷贝。`mat.h`中VkMat具有buffer_offset/elempack/cstep等；cstep存在对齐padding，Host Mat和VkMat的具体shape必须随实际路径记录，不用ONNX NCHW直接推断。

已有runner将blob/workspace allocator设为SuiteAlloc，staging独立；每层VkCompute submit_and_wait后回收使用计数到零的blob。其峰值是请求live bytes，不含全部driver、weights、allocator backing或物理GPU峰值。ncnn引用计数、命令记录中的资源状态和实际提交完成是不同层次，CASM不能仅减少C++refcount就复用正在被GPU引用的页。

## 适当接入点

MemoryEncoder输出舍入缓存后进入Dense GPU页；原SMR每层最近帧score生成mask后冻结四层选择；安全边界后compact并发布Block+Selection；Strict Gather生成与原图一致的紧凑64维Memory及位置，再接QKV/RoPE/Attention。需要新的动态接口承载Frame/Object/Epoch/Generation/valid lengths和指针边界，现有固定长度Net不是可直接接上全视频的接口。

结论：已有算子/有限Replay可复用，但Image Encoder、Memory Encoder精度、SAM Heads、动态SMR与生产式资源调度仍是独立障碍。SM4-A没有证明完整GPU在线模型已具备运行能力。
