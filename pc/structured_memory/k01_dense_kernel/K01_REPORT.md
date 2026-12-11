# K-01：Dense Self-Attention Kernel 基础执行效率研究

## 结论摘要

本轮只完成 Issue #25 的 K-01，不进入 K-02/K-03，不连接 Mate 80，不修改冻结 SCMA/P1/B2。

- CPU 真实分派确认是 `aten::_scaled_dot_product_flash_attention_for_cpu`，不是显式 Dense/Math。
- 五组真实 P1 post-RoPE 输入上的所有 CPU 自定义组织均通过 `atol=rtol=1e-4` 数值门；但 Host Query-major、KV-major、Hierarchical 和显式 Dense 没有任何一轮快于成熟 CPU Flash SDPA。
- 正式 CPU 对照中，扫描最优的 Query-major `Bq=256,Bk=512` 平均为 64.289 ms，对照为 40.997 ms，即退化 57.170%；固定 `Bq=64,Bk=512` 的 Query/KV/Hierarchical 分别退化 134.983%/128.400%/145.390%。这些是 Host 编排代理的机制结果，不是原生 C++ Kernel 内部 Tile 扫描，也不是 E2E。
- GPU 默认实际使用 Memory-Efficient Attention，FLASH 强制分派失败，MATH 单独识别。初次大 Tile 启动发生共享内存越界，保留失败并缩减实测矩阵。五样本正式复测中，扫描最优 Triton Query-major `Bq=32,Bk=32` 为 6.009 ms，成熟对照为 2.345 ms，退化 156.339%，15/15 配对均未获益。GPU 不与 CPU 混合计算加速比。
- 因此，本轮没有证据支持“仅换循环顺序即可超过成熟 Dense”。K-02 若继续，应把 Dense Kernel 作为严格对照，并优先解决可执行支持/Tile 共享的真实 Kernel 表达，不应把 Host 调度退化计入稀疏算法收益。

## 1. 固定对象与证据边界

真实输入是 CFA-02 已采集的 P1 Replay：单头 `[1,1,4096,256]`、FP32、post-RoPE Q/K/V、`scale=1/16`，完整 4096×4096 有效交互。样本在计时前固定为 dog F07 L0/L2/L3 与 kite-surf F07 L2/L3；机制扫描使用 dog F07 L0，后端分派在 dog F07 L2 核验。输入 SHA-256 见 `results/*/input_manifest.json`，Tensor 本身未公开。

边界只含 Q/K/V→Attention 输出，不含 Output Projection；完整模型语义仍要求 Projection 仅一次。当前资产不是原生 P1+B2 集成证据，本轮没有完整 Self/MA Replay、视频质量、Mate 80 或 E2E 结论。

固定历史证据：P1 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`，B2 `857f330d357904c57cf3583038458d156295e51d`，CFA-00 `17fcb4191d091e67672b4cbf6384884b51f49824`，MA-PROF01 `45e582d4deda400733c8911b0212757e0fdd3b3f`，CFA-02.1 `4af867abb440cb72a2cfca6596fe6b83d20edc10`，CAT-02A-R `b2665580e7fbaf2daa53004fd75cf44d54e7be26`。CFA-00 的 45.39→38.00 ms 单层 L0 和 681.45→653.91 ms 四层 MA 是历史结果，不混入本轮统计。

## 2. 源码与实际执行机制

### 2.1 PyTorch 2.11.0 CPU

读取对应版本 `aten/src/ATen/native/cpu/FlashAttentionKernel.cpp`。对当前 FP32、`q_seq_len=4096` 构型，模板选择 `q_split_size=256`、`kv_split_size=512`：

- 外层 `at::parallel_for(batch×head×qSlice)`，按 Query Tile 分工；每 Query Tile 内遍历全部 KV Tile。
- 每个 KV Tile 计算 QK，逐行更新 Online Softmax 的 `m/l`；以 `exp(old_m-new_m)` rescale 未归一化 PV 累加器，最后执行 `acc/l`。
- 每线程临时空间按 `Bq×Bk + Bq + Bq + Bq×headSize` 个 accum 元素分配，分别对应 QK、状态与输出累加。
- FP32 不走 Half/BFloat16 的 reduced-type K/V Packing。公开 API 没有暴露运行时 Bq/Bk 参数，故不能借 SDPA API 扫描原生 Tile。

实际 profiler 记录见 `results/cpu_formal/dispatch.json`：`aten::scaled_dot_product_attention` 下确有 `aten::_scaled_dot_product_flash_attention_for_cpu`。

### 2.2 本轮最小实现

`src/host_kernels.py` 是可执行 Host 代理：Query-major 保持 `m/l/z` 跨 KV 循环；KV-major 产生独立 partial 后全局归并；Hierarchical 在 r 个 Query Tile 的超级块内交换 KV/Query 循环。本机没有可用 C++ 编译器，未重编译 PyTorch，因此它们只说明 Host 多次 GEMM/状态组织的实际成本，不能冒充 Kernel 内部实现或生产候选。

`src/gpu_kernels.py` 继承 CAT-02A-R Online Softmax 结构，改成连续 Self Attention，使用 IEEE `tl.dot`。Query-major 在一个 Triton Kernel 内维护 `m/l/acc`；KV-major 写出独立 `m/l/z`，再由 merge Kernel 归并。GPU 大 Tile 的共享内存失败及缩减过程完整保留。

## 3. 数值正确性

CPU 扫描 20 个候选与正式五样本×五候选全部通过：violations=0、nonfinite=0。正式自定义候选最大绝对误差不超过 `2.623e-6`，relative L2 不超过 `2.919e-7`；与显式 Dense 非逐位一致是循环归约次序差异，门槛没有放宽。原始逐样本结果见 `results/cpu_*/numerical.csv`。

GPU 数值与失败见 `results/gpu_*/numerical.csv`、`failures.csv`。Hierarchical GPU 没有形成最小可靠实现，标记 NOT_RUN；没有把 Query-major 改名冒充。

## 4. CPU 真实性能

环境：PyTorch 2.11.0+cu128，FP32，4 intra-op threads、1 inter-op thread。每组合预热，三轮 ABBA，每个字母一次完整 Attention。保留全部原始槽位；没有删除不利样本。

| 候选（五样本合并） | 配对数 | 成熟 SDPA 均值 (ms) | 候选均值 (ms) | 候选 P50 (ms) | 平均净差 (ms) | 延迟变化 | 正向配对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 显式 Dense | 15 | 40.049 | 46.192 | 45.882 | +6.143 | +15.402% | 0/15 |
| Query Bq64/Bk512 | 15 | 39.814 | 93.543 | 91.504 | +53.729 | +134.983% | 0/15 |
| KV Bq64/Bk512 | 15 | 39.913 | 91.165 | 89.667 | +51.253 | +128.400% | 0/15 |
| Hierarchical Bq64/Bk512/r4 | 15 | 40.032 | 98.113 | 97.337 | +58.081 | +145.390% | 0/15 |
| Query Bq256/Bk512（扫描最优） | 15 | 40.997 | 64.289 | 63.752 | +23.292 | +57.170% | 0/15 |

机制扫描还显示：固定 Bq64 时，Bk 从 512 降至 16，均值由 101.789 ms 增至 1017.450 ms；小 KV Tile 增加 Host 调用、Q 重读与 partial 状态流量。Query Bq 从 16 增至 256（Bk512）时由 193.795 ms 降至 70.073 ms，说明较大 Query Tile 减少 KV 逻辑重读和调度，但仍未抵消 Host 实现相对原生 Kernel 的差距。Hierarchical r=1/2/4/8/16 为 103.425–114.171 ms，未产生正收益。逐轮差及 SD 见 `paired_stats.json`。

## 5. GPU 后端、数值与真实性能

设备是 RTX 5070 Ti Laptop（capability 12.0），FP32、TF32 关闭。实际 DEFAULT profiler 分派为 `aten::_scaled_dot_product_efficient_attention` 和 `fmha_cutlassF_f32_aligned_32x128_gmem_sm80`，即 Memory-Efficient Attention；强制 FLASH 返回 `No available kernel`，强制 MATH 则显示 `_scaled_dot_product_attention_math`、BMM 与 Softmax。成熟配对基线使用 DEFAULT 的真实 Efficient 后端，没有把 Math 称 Flash。

原始大 Tile 在编译期失败：默认流水线对 Bq16/Bk256、Bq32/Bk256 请求 1,081,344/1,114,112 B SMEM；改为 `num_stages=1,num_warps=8` 后仍请求 294,912/327,680 B，均超过 101,376 B。随后只扫描硬件可承载的小 Tile。最终九种扫描与三种五样本正式候选全部通过数值门，violations=0、nonfinite=0；最大绝对误差 `3.040e-5`、最大 relative L2 `1.623e-6`。GPU Hierarchical 为 NOT_RUN，未以其他组织冒充。

| 候选（五样本合并，同步 Wall） | 配对数 | 成熟 Efficient 均值 (ms) | Triton 均值 (ms) | Triton P50 (ms) | 平均净差 (ms) | 延迟变化 | 正向配对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Query Bq16/Bk32 | 15 | 2.407 | 6.943 | 6.824 | +4.536 | +188.582% | 0/15 |
| KV Bq16/Bk32+merge | 15 | 2.680 | 8.342 | 8.030 | +5.662 | +211.605% | 0/15 |
| Query Bq32/Bk32（扫描最优） | 15 | 2.345 | 6.009 | 5.935 | +3.664 | +156.339% | 0/15 |

扫描中 Query Bq32/Bk32 为 6.107 ms，是自定义最小值；KV Bq16/Bk64 为 7.278 ms，优于同组更小 Bk，但仍显著慢于成熟后端。小 Bk 增加循环、状态和部分结果开销，KV-major 还需 partial 写读与全局归并。CUDA Event 和同步 Wall 全量保存在 `timing.csv`，正文用包含同步与新增分配的 Wall；没有把 H2D 计入稳态，也没有把编译计入稳态。

## 6. FLOPs、逻辑字节与物理计数

所有完整 Dense 候选的 QK+PV 逻辑 FLOPs 均为：

`4 × 4096² × 256 = 17,179,869,184`。

CPU 扫描矩阵没有 padding interaction。逻辑 Q/K/V 重读、QK、partial `m/l/z` 字节逐候选列于 `results/cpu_scan/accounting.csv`。例如 Query Bq64/Bk512 的 KV 逻辑读取为 536,870,912 B，而 Bq256/Bk512 为 134,217,728 B；这与大 Query Tile 较少的退化幅度一致，但不构成物理 DRAM 证明。Host/框架临时分配和 KV-major 归并均包含在计时中。

物理 cache/DRAM 流量、occupancy、功耗和温度为 UNKNOWN；NVML 初始化失败，不伪造设备计数。本轮没有开展 Roofline 项目。

## 7. 负结果、限制与 K-02 建议

1. **CPU Host 循环组织不值得作为生产路径继续。** 数值可靠不代表执行高效；大量小 GEMM、框架调度与临时状态使其全面落后。若未来研究原生 Tile，需要在真实 C++ Kernel 内做受控修改。
2. **Dense 基线必须保持成熟后端。** 显式 Dense 也退化 15.402%，不能通过选择弱基线制造稀疏或缓存收益。
3. **GPU 资源约束是实际机制，不是可忽略的构建问题。** 大 d=256 live tile 的 SMEM 限制必须先体现在 K-02 支持表达和 Tile 设计中；编译失败候选不能进入性能结论。
4. **K-02 仅在能构造真实 Kernel 内支持/共享并集时有信息增益。** 应比较 K1/K2/K3/K4 的有效计算、padding、索引与归并成本；不能以 Host 多次 SDPA 或成熟 Math 冒充 Flash，也不能预设稀疏有效。
5. 本轮不评估分割质量、完整 MA/E2E、原生 B2、Mate 80，不授权 K-02/K-03。完成 K-01 即停止，等待科研审核。
