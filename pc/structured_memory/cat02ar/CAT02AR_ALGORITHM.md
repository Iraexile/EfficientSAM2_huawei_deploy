# CAT-02A-R v3.0：形式模型、候选与可证伪边界

状态：**PARTIAL；未建立新的有效拓扑算法，不宣称解决核心问题**。实测、迭代与六问题矩阵见 [研究报告](CAT02AR_RESEARCH_REPORT.md)。本文件给出可审查论证，而不是推理过程记录。

## 1. 输入、语义及真正的执行单位

输入为 16×16 网格上 128 个已选 Block、其原始位置对应的 post-RoPE K / projected V、4096 个正式 Q，以及所有其他 Memory。一个 Block 展开为 16 个 Token。实际捕获为 d=256、2048 条件＋1020 历史＋4096 recent＋64 pointer，共 N=7228 个有效 KV。原始 bank 长度 9276。条件原 ID 排序后占紧凑序列前 2048 项；recent 在原 bank 的 [5116,9212)，在紧凑序列的 [3068,7164)。

算法输出不相交的原始 Token ID 列表 P_s、边界、Query tile 大小 b_q 和工作组 warp 数 w。工作组坐标是 (Query tile, KV partition)，每个组遍历自己的 KV tile，在寄存器保存在线归约状态；编译器把矩阵运算映射到 warp / Tensor Core。分区不是一个物理线程，也不固定属于某个 SM。大区域可以被多个组并行处理，小组件可以共享一个组的 KV 列表。组间 partial 经另一个 GPU kernel 归并，没有 Host 外部多 GEMM。

## 2. 语义证明与有限精度

对每一 Q 行和不相交分区 P_s，令 z_j=q·k_j/√d：
m_s=max z_j，l_s=Σ exp(z_j−m_s)，a_s=Σ exp(z_j−m_s)v_j。
核返回 o_s=a_s/l_s，L_s=m_s+log l_s。令 L=max_s L_s，则

    o = Σ_s exp(L_s−L) o_s / Σ_s exp(L_s−L).

把定义代回后分子、分母同乘 exp(L)，分别是全体有效 KV 的 Σ exp(z_j)v_j 和 Σ exp(z_j)。这证明任意不相交完备分区的实数等价性，与连通性、顺序和分区大小无关。每个 Q 对所有其他 Memory 同样参与分母；不能把局部归一化结果直接相加。输出投影只执行一次。原始 recent z_j 按原 ID scatter，独立于局部/全局归一化，供真实 softmax(recent).mean(Q).topk(204) 诊断。

上述归并是已有在线 softmax / Split-KV 技术，不是创新。FP32 存储不等于归约逐位相同：自定义核使用 tf32x3 的多次 Tensor Core 乘积近似 FP32，Dense 使用关闭 TF32 的 cuBLAS FP32；全部比较保持 FP32 输入/输出且明示算术实现差异。没有改成 FP16、BF16 或单次 TF32。有限精度正确性必须依赖实测，不能由实数证明替代。没有空分区；N 与 tile 不整除时 mask padding 的 logits 为 −∞，padding 的 V 为零。

## 3. 从空间图到机器成本

一个 Token 的 256 个 FP32 通道占 1024 B。在实际 token-major bank 中，Block 是四条各含四 Token 的行段。水平邻接可能接续行段，垂直邻接跨 64 Token 的行跨度；它们不是等权硬件边。空间相邻也不意味着两个不同 Token 的 K/V 元素相同。

**条件性不变量。** 若每个 Token 行按 cache sector 对齐，访问完整 d 通道，且唯一地址的首次读取按 sector 计费，则给定有效集合 S 的 compulsory sector 数是 |S|·1024/sector_size。调整图切分、连通性或次序不能降低该值。证明：各 Token 的地址区间互不重叠，且每行占整数个独立 sector；集合的并集大小是各行之和。对于 32 B sector，单份条件 K 的 2048 行需要 65536 个不同 sector。这个命题不涉及重复读取、预取、TLB、cache eviction、片上共享或实际 DRAM transaction 数，不能推导所有拓扑收益为零。

本核沿通道合并访存，改变 Token 空间分布不会自动让每个通道向量变得更合并。真正可优化的是跨 Query 的重复搬运、可驻留的 tile 大小、同一 wave 的服务时间尾部，以及部分输出/同步成本。64 KiB region 仅是按逻辑地址分桶的代理量，不是已测物理页或 TLB miss。

有意义的图应以实际共享的加载/传输对象为超边：如果节点只共享“空间相邻”而不共享数据，cut 不直接等于 bytes。若另一个后端以更大 DMA 单元搬运、存在可共享的 staging 或不同 bank layout，超边才可能有非零复用权重。这是未来算法的候选机制，当前没有在 Mate80 上验证。

## 4. 联合目标、下界及错误模型的保留

设配置 r=(b_q,b_n,w,stages)，分区计划 π={P_s}。实际目标：

    T(π,r) = T_plan + T_metadata/pack
             + T_schedule({t(P_s,r) repeated ceil(Q/b_q) times}, hardware)
             + T_merge/output + launch/synchronization.

Kernel 更换收益必须与 π 的收益分别识别。GPU 内 t 包含 QK、softmax、PV、recent 写入及 spills，不等于 Block 数。资源约束是共享内存、寄存器、CTA/SM 数和 warp 数同时成立。初版曾因需要 139520 B 共享内存超过 101376 B 限制而无法启动。默认流水改为 1 后可运行；通道分阶段版本降低 staging 压力，但仍有 255 registers/thread 与编译器报告的 4 spills（最终 b_q=16,w=4）。这些是静态编译资源，不是实测 occupancy。

对已知每任务服务成本且理想 M 个无争用执行槽，任何调度有

    T_schedule ≥ max(Σ task_cost/M, max task_cost).

固定分区的 LPT 列表调度提供一个可构造的上界；经典同构机器 LPT 界只在任务成本独立、槽同构等假设下适用，不能直接套到 GPU。我们的 46-slot 推断只是近似 oracle，未声称 46 个 SM 等于 46 个真实独立服务器。

进一步，无缓存重用信息时只有很弱的 byte/FLOP 下界：有效 QK+PV 为 30,316,429,312 FLOPs；recent 原始分数必须物化 67,108,864 B。每个 split 的 partial O+LSE 为 4,210,688 B，且需要写入再被归并读取。在线 softmax 无需物化全部 scores，但 recent 要求使其不再是通常纯输出的 FlashAttention 边界。库 Dense 和候选都承担相同 recent 语义。不能拿普通 SDPA 仅输出 O 的时间作为公平基线。

实际执行工作还包括 padding：本核 b_n=32。每分区增加 32·ceil(n_s/32)−n_s 个 mask 槽位，矩阵乘法仍执行；全 Q 有效、无 Q padding。普通 32-Block 分区在本形状共 4 个 padding Token 槽；校准选中的 8-way frontier 有七个 912 和一个 844 Token 分区，共 132 个槽（约 1.83% 的有效 KV 数）。没有新增有效 Token 或把冗余计算当优化策略。当前服务模型使用有效 n 而不是 rounded n，是已识别的模型缺陷，不能掩盖。

## 5. 三种数学结构的候选

### A. 显式几何切分与合并

对四邻域组件，沿较大空间跨度坐标中位数递归二分至容量 C；随后从所有容量可容纳的对中选 bounding-box 面积增量最小者合并。这样直接拆大组件、并小组件，允许最终分区不连通。它优化几何代理，不是硬件代价。固定 C=32 Block 后用于同核比较，其他 Memory 也按 512 Token 分区。

CC 为 O(B)，排序式递归分割 O(B log²B)。初始全对合并反复构造候选联合集合，保守最坏 O(B⁴)，并不适合在线。缓存 bounding box 后仍枚举全对，最坏 O(B³)，空间 O(B)。改进版与旧版在 72 个真实集合和两个人工拓扑上，ID、边界和长度全部相同，因此是隔离规划成本的对照。它不是第二个独立算法，也不是创新。

### B. 地址窗口的加性区间动态规划

不提取 CC。对选中 Block 按行主序排列，在容量内选择区间；边权是固定分区开销＋64 KiB 地址窗口代理＋欠填惩罚。D[j]=min_i D[i]+c(i,j)，枚举 j−C≤i<j。大连通区可跨多个区间，小组件在同区间自然合并。此版本固定代理权重 8、1、0.05，**不是实测校准时间**，只用来检验“低代价直接构造”的候选结构，不能解释为最优毫秒。

简单实现 O(BC²)（每边重新计窗口），前缀窗口计数可降 O(BC)；内存 O(B)。在所枚举的区间集合内，Bellman 递推精确最小化加性代理，但不会最小化 GPU makespan。它与 A 的几何连通分解不同，也没有通用图划分最优性的宣称。

### C. 校准服务时间的瓶颈前沿（frontier）

把完整有效 KV 的原 ID 按地址序排列，分成至多 452 个 16-Token 原子；允许跨条件/其他 Memory 边界，recent 仍按原 ID scatter。使用服务代理

    c(i,j;r) = h_r + α_r · n(i,j) + β_r · regions(i,j),  h,α,β ≥ 0.

以 46 个同形 CTA 的短实验校准三种资源配置 (16,4)、(16,8)、(32,8)，长度 128/512/2048、连续/离散地址，两种布局，七次事件重复。其后对 S∈{1,2,4,8,16} 求解区间最大成本，预测完整 wave 和 merge；保留预测及实测，不用真实 held-out 数据调参。

伪代码：

    for 每个已校准资源配置 r 和候选分区数 S:
        对最大允许服务时间 τ 二分
        从第一个未分配原子出发，贪心取成本≤τ的最长前缀
        若分区数≤S则可行，否则不可行
        构造边界；估计 wave、partial、merge 和规划成本
    返回估计总成本最小的配置与边界
    执行 (Q tile, KV partition) 网格并稳定归并

**限定模型内的正确性。** 非负系数使成本随区间扩张单调、删除前缀不增。任何 τ 可行方案的首段不可能超过贪心首段。把被贪心覆盖的更短段删掉，下一段至多被截去前缀，仍可行；归纳知贪心用段数不多于任意方案。因此阈值可行性精确，二分在误差范围内得到最小瓶颈。代码固定 32 次二分。前缀窗口表使每次扫描 O(A)，总 O(A·32)；K 个资源配置、S_count 个候选为 O(K·S_count·A·32)，另有构造和调度估计。原来的重算窗口版本多出区间扫描成本，保留了其测量。

独立全区间 DP oracle 在 3 个真实集合、2 组非负系数、3 种分区数共 18 个实例与原生贪心结果一致（evidence/audit.json）。这证明实现对限定代理模型的求解，不证明模型反映硬件或全局任意二维分区最优。

**模型失败决定实现收敛。** 两个资源配置拟合 β=0；第三个拟合较差。完整网格预测/实测比为 0.624–1.775，不能可信在线选择 r。最终仅将中心训练例实测选择的 (b_q=16,w=4,S=8) 冻结用于其余五例，不宣称已经实现可靠的在线联合优化器。β=0 时 C 严格退化为普通长度分区；frontier/uniform 输出相同计划，是负对照。原创性没有因算法名字或 SCMA 应用场景而成立。

## 6. 各执行模型与失效条件

Split-Q 不产生跨 CTA 的 KV partial，但 b_q 过大会使 Q tile 数不足，过小则重复 KV 加载和归约开销增加。核内 Split-KV 增加可调度任务，也增加 partial、归并、padding 和 Q 读；Hybrid 可以在这两者之间选取配置。4096/b_q 虽大于 46，并不能证明资源已饱和：占用、依赖、寄存器、内存争用和 wave 尾部仍可能限制。因此本研究实际执行多种 KV 分区，未以 Q 自然均衡结束。

“稠密区域拆给多个单元、碎片合给一个单元”成立的一个充分场景是组件被当成不可分任务、组件大小长尾且服务成本单调。取消组件硬边界即可解除该人为限制；空间信息还需要通过真实传输/复用成本产生额外价值。在充分合并通道访存且成本基本只随有效 Token 变化的当前原型中，空间几何代理没有稳定额外优势。它不排除受 DMA 对齐、较小片上存储、异构执行或 bank 布局约束的其他模型。

Mate80 的已知基线是 ARM64 MindSpore Lite CPU；没有证据表明能承载本 Triton、Tensor Core、寄存器分配和零拷贝输入接口。本文不推断端侧速度，不连接手机，不与 KVR 进行收益叠加。

## 7. 相关工作与创新边界

| 来源 | 实际机制与边界 | 对本研究的约束 |
|---|---|---|
| [TileWeave v1 §3–4](https://arxiv.org/html/2611.00408v1) | LLM 稀疏 prefill；按多个 Q-block 共享程度分出粗 NPU pool 与细 GPU exceptions；pool 可给部分 Q 增加有效键；共享内存发布及 stable partial 合并 | SCMA 同层 Q 集合相同，复用计数退化为全共享，不能搬用低复用例外来解释空间组件。其 Hexagon/Adreno 证据不是 Mate80 能力证据。 |
| [CompactAttention v2 §3、附录 B](https://arxiv.org/html/2605.16839v2) | Q-block 与 GQA group union 形成共享页表；KV-head-major 布局用 FlashInfer 原位分页访问；相对原掩码可能增加 Q-K 对 | SCMA 已有共享集合，无需 union 改有效集合。元数据原位访问是已知技术；二维 Block 在 token-major 中不是其连续页，不能把无拷贝页表命名成新算法。 |
| [FlashAttention-2](https://arxiv.org/abs/2307.08691) | Query 网格与 warp 内工作分配以减少通信和提高利用率 | tile/fusion/warp 调整均属于已知机制；本核改进不能记作 H3。 |
| [Flash-Decoding](https://princeton-nlp.github.io/flash-decoding/) | 跨 KV 分段、局部 logsumexp、最终稳定归并 | C 的归并与增加 KV 并行轴均有先例；本任务的科学增量必须来自已证实的空间/资源联合代价及策略。 |

A 的几何二分与装箱、B 的最短路、C 的单调瓶颈划分也是经典数学工具。本轮没有发现足以支撑独立原创性的实证机制。可能的研究空间是“实测的传输对象复用超图＋tile资源约束＋低成本鲁棒选择”，但当前 β 的不可辨识和 wave 模型误差使这一空间仍是假说，不能列为成果创新。
