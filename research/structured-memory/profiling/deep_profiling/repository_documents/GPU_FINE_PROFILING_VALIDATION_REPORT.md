# EfficientSAM2 · Mate 80 GPU Profiling 可信性复核与精细性能归因报告

日期：2026-11-27  
设备：HUAWEI Mate 80 / Kirin 9020 / Maleoon 920  
后端：ncnn 20261020 + Vulkan，FP32  
性质：历史数据审计、源码审查、设备 GPU Timestamp 与真实动态 Trace 的有限 Replay

> **阅读边界**：本报告不生成完整视频 FPS 或系统加速倍率。G0 是固定形状 Full Memory Attention；E0 是真实动态 SMR 的 **Cross SDPA＋Cross Output Projection＋必要 Permute/Reshape** Replay，不是完整动态 Memory Attention 或视频流水线。K07/steady 仅为“执行成功、数值精度未达原标准的诊断样本”。

## 任务书 8 个问题的直接回答

**Q1：旧 90.7% / 6.2% 是否正确？**  
算术上可以复现：18 张产生完整 GPU 输出的固定形状图，单次 Host Submit/Wait 汇总为 SDPA **90.661229%**、GEMM **6.205086%**，分母是这些图的 Host 总时间 **413,267.058435 ms**。范围含 16 张 Full Memory Attention 和 2 张 Memory Encoder 图；不是 GPU Kernel、动态 SMR 或完整视频时间。18 图中只有 2 图数值 PASS，旧比例只能作为该诊断集合的 Host 构成描述。**[B]**

**Q2：16 图和动态 SMR 分别是多少？**  
仅 16 张 Memory Attention 图的旧 Host 比例为 SDPA **90.958579%**、GEMM **6.110677%**。真实动态 Trace 的有限 Replay 中，SDPA 占所测路径 **99.12%～99.52%**；该分母只含 Cross SDPA、Cross Output Projection 和必要张量操作，不能套用到完整动态层。**[A/B]**

**Q3：GPU Timestamp 下 SDPA 仍是主要耗时项吗？**  
是。在 G0 三张代表图中，SDPA 占完整固定形状 Memory Attention 所测 GPU 时间的 **80.86%、93.13%、93.07%**；动态有限 Replay 占 **99.12%～99.52%**。K01 数值 PASS；K07/steady 只支持诊断性性能观察。**[A]**

**Q4：理论 MACs 比与实测时间比为什么不同？**  
G0 K01/K07/steady 的理论 SDPA/GEMM 比分别为 **2.846、10.046、10.056**，实测时间比为 **5.299、18.141、18.018**。差异可复现，说明两类算子的有效吞吐、 tiling、物化、同步和实现路径不同；但“比例不同”本身不足以证明 Kernel 有缺陷。动态 Replay 的 GEMM 只含输出投影，更不能与 G0 的全部 GEMM 横比。**[A/B/C]**

**Q5：实际 SDPA 是什么实现？**  
当前是 **FP32、非单 Kernel 融合、非 FlashAttention、非 Cooperative Matrix** 路径：QKᵀ 与 Attention×V 使用 `sdpa_cross`，中间经过独立 Softmax，完整物化 Score；每层 SDPA 共 6 dispatch。它同时使用 8×8 local size、4×4 输出 tile、K 维 unroll=8 和 Shared Memory，因此也不能称为“完全无优化”。源码证明它不是 FlashAttention；尚无替代 Kernel 消融或硬件 Counter 证明其“严重低效”。**[A/B/C]**

**Q6：外部工具实际测到了什么？**  
HiTrace 成功采集 29,817 行，含 CPU 调度、Idle、RSS 与时钟事件；设备 shell 中 Perfetto 命令不可访问；DevEco Graphics Profiler 本轮界面操作未完成，未获得 Compute Timeline、Cache、DRAM、Bandwidth 或 Stall Counter。官方文档称新版本 GPU 模板支持图形与计算负载，但这不等于本机采集成功。上述未测项均为 **[D]**，HiTrace 事件为 **[B]**。

**Q7：P0–P2-B 哪些保留、哪些修正？**  
P0 编码器隔离、Mask FIFO、RoPE/对象指针检查，P1 原始 Mask 同内核重放，P2-A 72/72 正确性及主要原始统计，P2-B 理论 +17.2% 均可复现。E1–E9 修正了完整 Nk、P2-A 输入维度、等字节变量控制、Selection 开销、调度口径、16 图语义、IoU 定义、Host/GPU 口径和理论 FLOPs 解释。Structured Memory 的最终表述仍是：**目前没有足够证据支持当前 Window Pack 实现的系统级收益**，不能扩大为所有结构化方案都无收益。**[B/C]**

**Q8：Query 稀疏化是否值得继续？**  
有足够动机进入**小规模 Oracle/PC 原型**，因为 Nq 始终为 4096，Cross SDPA 理论量随紧凑 Query 数线性变化；但还缺选择器＋Gather＋稀疏 SDPA＋Scatter 的同设备总成本、Kernel 实际工作量以及多视频 Ground Truth 闭环质量证据。必须对标 RS³-Prune（arXiv:2608.22526），创新点应转向质量约束、逐层自适应、时序误差控制或移动 Vulkan 协同设计。**[A/C；端侧收益未测为 D]**

## 1. Executive Summary

1. 旧报告的核心百分比**数值没算错，名称和外延容易被误读**。它描述的是一组固定形状诊断图的 Host Submit/Wait，不是纯 GPU Kernel，也不是动态视频。**[B]**
2. 新增的 Vulkan Timestamp 与旧 Host 数据在两个口径下都显示 SDPA 是所测路径的主要耗时项，但不能因此省略正确性限定或推导整帧 FPS。**[A]**
3. 动态 Replay 24/24 全部数值 PASS，每次 10 个 measured 样本，无 violations、无 NaN/Inf；这是本轮最可靠的动态 GPU 数据，但覆盖范围仅是有限 Cross 路径。**[A/B]**
4. 实际 SDPA 是非融合 FP32 多 Kernel 路径，具备分块和 Shared Memory 优化。理论算量与实测时间比不同是可复现现象，根因拆分仍需要受控 Kernel 对照和硬件计数器。**[A/B/C/D]**
5. 历史负面结果必须完整保留。当前证据不支持继续全面实现 Window Pack，但也不支持否定所有 Structured Memory 或 Query 稀疏方向。**[B/C]**

## 2. 实验环境与计时口径

| 项目 | 已核实信息 |
|---|---|
| 设备 | HUAWEI Mate 80，VYG-AL00；Kirin 9020；Maleoon 920 |
| 系统 | 7.0.0.111(SP12C00E111R3P4)，API 26 |
| DevEco Studio | 26.0.0.865，build 261.23567.138.36.2600865 |
| ncnn | release 20261020 full-source；仅在隔离诊断副本启用 timestamp/计数器 |
| Vulkan | Maleoon 920；driver raw=3104880233；api raw=4206901 |
| Timestamp | period=156.25 ns；valid bits=64 |
| 精度 | FP32；fp16 packed/storage/arithmetic/uniform 全部关闭 |
| 重复 | 每图 cold=1、warmup=3、measured=10；统计只用 measured |
| G0 电量/供电 | 96%，USB 连接；来自最终有效 G0 快照 |
| G0 温度 | Battery 35.000 ℃、ambient 23.803 ℃、shell_back 36.729 ℃、system_h 36.833 ℃ |
| 正确性阈值 | `abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref)`，未放宽 |

Timestamp 的 query0 位于 layer forward 前，query1 位于 forward/unpack 后；它包含内部 GPU barrier，不包含 CPU submit/wait 和最终 readback。Host Submit/Wait 与 GPU 工作重叠，**两者不能相加**。模型加载、Pipeline/Shader 构建不计入逐层 Kernel 区间；本轮没有单独形成 Build 耗时的完整统计。

空 Query 开销：G0 n=30，P50/P90=**0.00421875/0.00640625 ms**；动态 n=240，P50/P90=**0.00421875/0.0053125 ms**。它是空 Query 对的测量参考，不是 Dispatch Kernel 时间。

## 3. 表 A：历史比例来源复核

| 范围                        |   图数 | 计时类型                  |   SDPA ms |   GEMM ms |      总 ms |   SDPA % |   GEMM % |
|:--------------------------|-----:|:----------------------|----------:|----------:|----------:|---------:|---------:|
| 18 张完整 GPU 输出图            |   18 | Host Submit/Wait，单次诊断 | 374673    |  25643.6  | 413267    |   90.661 |    6.205 |
| 仅 16 张 Memory Attention 图 |   16 | Host Submit/Wait，单次诊断 | 374673    |  25170.9  | 411916    |   90.959 |    6.111 |
| K01                       |    1 | Host Submit/Wait，单次诊断 |   6937.85 |   1323.94 |   8771.83 |   79.092 |   15.093 |
| K07                       |    1 | Host Submit/Wait，单次诊断 |  27911.2  |   1629.63 |  30327.4  |   92.033 |    5.373 |
| steady                    |    1 | Host Submit/Wait，单次诊断 |  27831.2  |   1638.54 |  30262    |   91.967 |    5.415 |

18 图与 16 图的 SDPA 绝对时间相同，是因为另外两张 Memory Encoder 图没有 SDPA；GEMM 和总分母不同。逐图子阶段和图总 Host 时间的求和差仅为浮点舍入量级。失败图没有被静默删除，因此旧集合不能解释为“全部数值正确图”的性能集合。

![旧 Host 与新 GPU 口径对比](pc/structured_memory/gpu_fine_profile/figures/fig1_host_vs_gpu_shares.png)

## 4. 表 B：理论算量与 Shape 统一口径

统一参数：`Nq=4096`、`D=256`、`heads=1`、`head_dim=256`；Memory 输入 64 维，K/V Projection 为 `64→256`；FFN 隐层 2048；1 MAC=2 FLOPs。

- 单个 Cross SDPA：`4 × Nq × Nk × D` FLOPs；Self SDPA 同理取 `Nk=Nq`。
- Linear：`2 × N × Cin × Cout` FLOPs。
- G0 每图 40 个 GEMM，参数公式与 Shape 公式逐项差值为 0；包括 QKV/输出投影和 FFN，不是简单若干 `256×256`。
- 动态表 B 给出**完整层理论量**；动态实测图使用 `case_metrics.csv` 的同口径 Cross-only 理论字段，二者不能直接混比。
- 读写字节和 Score 物化均为逻辑理论量，不是 DRAM 计数器。**[C]**

| Case            |   Nq |    Nk | Dtype   |   SDPA GFLOPs |   GEMM GFLOPs |   SDPA/GEMM 理论比 |
|:----------------|-----:|------:|:--------|--------------:|--------------:|----------------:|
| G0 k01          | 4096 |  4100 | float32 |       137.506 |        48.319 |           2.846 |
| G0 k07          | 4096 | 28700 | float32 |       550.226 |        54.768 |          10.046 |
| G0 steady       | 4096 | 28736 | float32 |       550.83  |        54.778 |          10.056 |
| E0 Top-K_F7_l0  | 4096 |  9240 | float32 |        55.935 |        12.417 |           4.505 |
| E0 Top-K_F7_l1  | 4096 |  9240 | float32 |        55.935 |        12.417 |           4.505 |
| E0 Top-K_F7_l2  | 4096 |  9240 | float32 |        55.935 |        12.417 |           4.505 |
| E0 Top-K_F7_l3  | 4096 |  9240 | float32 |        55.935 |        12.417 |           4.505 |
| E0 Top-K_F12_l0 | 4096 |  9260 | float32 |        56.019 |        12.418 |           4.511 |
| E0 Top-K_F12_l1 | 4096 |  9260 | float32 |        56.019 |        12.418 |           4.511 |
| E0 Top-K_F12_l2 | 4096 |  9260 | float32 |        56.019 |        12.418 |           4.511 |
| E0 Top-K_F12_l3 | 4096 |  9260 | float32 |        56.019 |        12.418 |           4.511 |
| E0 Top-K_F17_l0 | 4096 |  9276 | float32 |        56.086 |        12.419 |           4.516 |
| E0 Top-K_F17_l1 | 4096 |  9276 | float32 |        56.086 |        12.419 |           4.516 |
| E0 Top-K_F17_l2 | 4096 |  9276 | float32 |        56.086 |        12.419 |           4.516 |
| E0 Top-K_F17_l3 | 4096 |  9276 | float32 |        56.086 |        12.419 |           4.516 |
| E0 MTP_F7_l0    | 4096 | 11088 | float32 |        63.686 |        12.538 |           5.08  |
| E0 MTP_F7_l1    | 4096 | 14767 | float32 |        79.117 |        12.779 |           6.191 |
| E0 MTP_F7_l2    | 4096 |  8736 | float32 |        53.821 |        12.384 |           4.346 |
| E0 MTP_F7_l3    | 4096 | 10590 | float32 |        61.598 |        12.505 |           4.926 |
| E0 MTP_F12_l0   | 4096 | 10988 | float32 |        63.267 |        12.531 |           5.049 |
| E0 MTP_F12_l1   | 4096 | 14725 | float32 |        78.941 |        12.776 |           6.179 |
| E0 MTP_F12_l2   | 4096 |  8642 | float32 |        53.427 |        12.378 |           4.316 |
| E0 MTP_F12_l3   | 4096 | 10457 | float32 |        61.04  |        12.496 |           4.885 |
| E0 MTP_F17_l0   | 4096 | 11276 | float32 |        64.475 |        12.55  |           5.137 |
| E0 MTP_F17_l1   | 4096 | 14713 | float32 |        78.891 |        12.775 |           6.175 |
| E0 MTP_F17_l2   | 4096 |  8639 | float32 |        53.414 |        12.377 |           4.316 |
| E0 MTP_F17_l3   | 4096 | 10413 | float32 |        60.855 |        12.494 |           4.871 |

![理论 FLOPs 与实测 GPU 时间](pc/structured_memory/gpu_fine_profile/figures/fig4_theory_vs_measured.png)

### 4.1 理论比与时间比为何不同

G0 的 SDPA 有效理论吞吐约 19.56～19.95 GFLOP/s，GEMM 约 35.33～37.15 GFLOP/s；动态 Cross SDPA 约 19.83～20.68 GFLOP/s，Cross Output Projection 约 36.70～40.99 GFLOP/s。这些“有效吞吐”是用理论 FLOPs 除以实测时间得到的诊断指标，不是硬件峰值利用率。

可复现差异说明矩阵形状、Score 物化、Softmax、tile/barrier、布局和 Kernel 路径共同影响时间。当前没有 Cache/DRAM/Stall 数据，也没有同 Shape 替代 Kernel 消融，故不能把差额唯一归因于访存或断言实现有缺陷。

## 5. 表 E：实际 Vulkan SDPA 实现证据

| 机制                              | 是否支持/采用              | 代码位置                                    | 运行时证据                        | 性能影响证据                                      |
|:--------------------------------|:---------------------|:----------------------------------------|:-----------------------------|:--------------------------------------------|
| 单 Kernel 融合                     | 否                    | sdpa_vulkan.cpp:355–391；sdpa_cross.comp | 每层 SDPA 6 dispatch           | QK、Softmax、QKV 分开；未做单 Kernel 消融，不能单独量化收益    |
| FlashAttention / Online Softmax | 否                    | sdpa_vulkan.cpp:143–155；383–391         | use_flash_attention=0        | 独立 Softmax；不是在线 Softmax 路径                  |
| Score 矩阵物化                      | 是                    | sdpa_cross.comp；独立 Softmax pipeline     | FP32_NONFUSED_QK_SOFTMAX_QKV | 理论 Score 字节见表 B；不是 DRAM 实测流量                |
| 分块与 Shared Memory               | 是                    | sdpa_cross.comp:6,42–46,72–145          | QK/QKV local size=8×8×1      | K 维 unroll=8、4×4 输出 tile、PAD=1；有优化，不是完全朴素实现 |
| Cooperative Matrix              | 否                    | sdpa_vulkan.cpp:61–139                  | use_cooperative_matrix=0     | 当前 FP32 配置未进入该分支                            |
| 实际 Shader / Pipeline            | sdpa_cross + Softmax | sdpa_vulkan.cpp:355–379,383–391         | fine_runtime.csv             | 实际路径可追溯；未与替代 Kernel 做对照                     |
| 执行精度                            | FP32                 | 构建配置与 sdpa 分支条件                         | FP32_NONFUSED_QK_SOFTMAX_QKV | fp16 packed/storage/arithmetic/uniform 均关闭  |
| SDPA 内部 Barrier                 | 存在                   | sdpa_cross.comp:130,144 等               | 每层 SDPA 16 barrier           | Timestamp 包含内部 GPU barrier；不等于 CPU Fence 次数 |
| 边界与 Padding                     | 有边界保护；额外量未测          | sdpa_cross.comp:55–57 及尾部处理             | 8×8 local size、4×4 tile      | 不能仅由 tile 推断真实冗余比例，需要替代实现或硬件计数器             |

源码哈希：

- `sdpa_vulkan.cpp`：`4ccd1e935aa90717a80885497d6e4b57e7c2774f1f89400c5f65b705e5edfe88`
- `sdpa_cross.comp`：`57a100d3efaf7e7fd1fc076883dddd8dbec04b562507e5adb6b06ac9094097dd`

**结论**：不是 FlashAttention，不等于完全未优化；Score 物化和独立 Softmax 是值得做受控对照的机制，但当前没有量化它们各自贡献的证据。

## 6. GPU Kernel 级真实时间分解

### 6.1 G0 代表图

| 图      |    Nk |   总 GPU P50 ms |   SDPA P50 ms |   SDPA % |   GEMM P50 ms |   SDPA/GEMM 时间比 | 正确性                 |
|:-------|------:|---------------:|--------------:|---------:|--------------:|----------------:|:--------------------|
| k01    |  4100 |        8524.65 |       6893.04 |   80.86  |       1300.83 |           5.299 | PASS                |
| k07    | 28700 |       30202    |      28125.7  |   93.125 |       1550.39 |          18.141 | 执行成功、数值精度未达原标准的诊断样本 |
| steady | 28736 |       29813.7  |      27747.9  |   93.071 |       1539.97 |          18.018 | 执行成功、数值精度未达原标准的诊断样本 |

K01 的 mean/std=8509.739406/74.594141 ms，maxabs=3.7670135498e-05，PASS。K07 mean/std=30145.764463/167.078155 ms，每次 2543/1048576 violations，maxabs=0.000409603119。steady mean/std=29543.326748/704.627261 ms，min/max=27636.612279/30049.296604 ms，每次 5221/1048576 violations，maxabs=0.000407099724。漂移样本未删除。

峰值请求内存：K01 120,605,696 B、K07 664,372,224 B、steady 665,174,016 B。它是实验分配器请求峰值，不是硬件 DRAM Counter。

![G0 算子 GPU 时间分布](pc/structured_memory/gpu_fine_profile/figures/fig2_g0_operator_gpu_time.png)

### 6.2 表 C：真实 GPU Kernel Profiling（代表行）

下表保留逐层原始 Stage 口径；G0 每图取首个 SDPA 层作展示，动态展示三个代表 Case 的全部 4 个 Stage。完整 1,517 行见 `final_tables/table_c_full.csv` 和各图 `fine_*.csv`。Host 列为同层 Submit/Wait 参考，不是纯 CPU 开销。

| Case        | Stage     | 类型      |   Dispatch |   GPU P50 ms |   GPU P90 ms |   Host Submit/Wait ms |   n | 图级正确性      |
|:------------|:----------|:--------|-----------:|-------------:|-------------:|----------------------:|----:|:-----------|
| k01         | sdpa_227  | SDPA    |          6 |      859.442 |      872.347 |               860.583 |  10 | PASS       |
| k07         | sdpa_227  | SDPA    |          6 |      857.224 |      860.896 |               858.585 |  10 | 诊断：精度未达原标准 |
| steady      | sdpa_227  | SDPA    |          6 |      849.547 |      854.997 |               850.976 |  10 | 诊断：精度未达原标准 |
| Top-K_F7_l0 | sdpa_3    | SDPA    |          6 |     1874.09  |     1899.44  |              1876.75  |  10 | PASS       |
| Top-K_F7_l0 | permute_1 | Permute |          2 |        1.112 |        1.118 |                 4.081 |  10 | PASS       |
| Top-K_F7_l0 | reshape_2 | Reshape |          0 |        0     |        0     |                 0     |  10 | PASS       |
| Top-K_F7_l0 | gemm_0    | Gemm    |          3 |       13.747 |       14.607 |                17.087 |  10 | PASS       |
| MTP_F7_l1   | sdpa_3    | SDPA    |          6 |     3122.93  |     3158.98  |              3126.03  |  10 | PASS       |
| MTP_F7_l1   | permute_1 | Permute |          2 |        1.124 |        1.58  |                 4.455 |  10 | PASS       |
| MTP_F7_l1   | reshape_2 | Reshape |          0 |        0     |        0     |                 0     |  10 | PASS       |
| MTP_F7_l1   | gemm_0    | Gemm    |          3 |       14.614 |       15.21  |                18.369 |  10 | PASS       |
| MTP_F17_l2  | sdpa_3    | SDPA    |          6 |     1787.97  |     1802.89  |              1791.7   |  10 | PASS       |
| MTP_F17_l2  | permute_1 | Permute |          2 |        1.117 |        1.248 |                 4.202 |  10 | PASS       |
| MTP_F17_l2  | reshape_2 | Reshape |          0 |        0     |        0     |                 0     |  10 | PASS       |
| MTP_F17_l2  | gemm_0    | Gemm    |          3 |       14.611 |       15.289 |                18.462 |  10 | PASS       |

### 6.3 动态真实 Trace Replay

输入来自 P0/P1 保存的真实 Top-K/MTP Trace，设备端参考为原始 WB 最终输出。24/24 Case、每 Case 10 次 measured 全部 PASS；`validation.json` 的 `validation_errors=[]`，violations=0，nonfinite=0。

真实 Nk：

- Top-K：F7 四层均 9240；F12 均 9260；F17 均 9276。
- MTP F7：`[11088,14767,8736,10590]`。
- MTP F12：`[10988,14725,8642,10457]`。
- MTP F17：`[11276,14713,8639,10413]`。

代表结果：Top-K F7 L0 总 GPU P50=1888.943238 ms，SDPA=1874.085504 ms，输出投影=13.747187 ms；MTP F7 L1 总=3137.840916 ms，SDPA=3122.931072 ms；MTP F17 L2 总=1803.545327 ms，SDPA=1787.971264 ms。

![动态 Cross SDPA 随 Nk 变化](pc/structured_memory/gpu_fine_profile/figures/fig3_dynamic_sdpa_vs_nk.png)

## 7. 表 D：Full 与动态 SMR 对照

“Other”在 G0 中含 FFN、LayerNorm/Activation、RoPE 和其他 Tensor 操作；动态 Other 仅为 Replay 中剩余必要操作。动态未测字段保持 N/A，不用理论值补齐。

| Case         | G0/E0   |    Nk |   SDPA GPU P50 ms |   Projection GPU P50 ms |   Other GPU P50 ms |   Total GPU P50 ms | Correctness   | Scope / N.A.                               |
|:-------------|:--------|------:|------------------:|------------------------:|-------------------:|-------------------:|:--------------|:-------------------------------------------|
| k01          | G0      |  4100 |           6893.04 |                 460.287 |           1171.33  |            8524.65 | PASS          | Full：Projection 含全部 QKV/输出投影；FFN 另列 Other  |
| k07          | G0      | 28700 |          28125.7  |                 707.712 |           1368.56  |           30202    | 诊断：精度未达原标准    | Full：Projection 含全部 QKV/输出投影；FFN 另列 Other  |
| steady       | G0      | 28736 |          27747.9  |                 708.936 |           1356.83  |           29813.7  | 诊断：精度未达原标准    | Full：Projection 含全部 QKV/输出投影；FFN 另列 Other  |
| MTP_F7_l0    | E0      | 11088 |           2319.42 |                  14.466 |              0.456 |            2334.34 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F7_l1    | E0      | 14767 |           3122.93 |                  14.614 |              0.296 |            3137.84 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F7_l2    | E0      |  8736 |           1821.24 |                  14.596 |              0.221 |            1836.05 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F7_l3    | E0      | 10590 |           2199.33 |                  14.609 |              1.115 |            2215.06 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F12_l0   | E0      | 10988 |           2246.48 |                  14.36  |              1.209 |            2262.05 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F12_l1   | E0      | 14725 |           3065.29 |                  14.604 |              0.659 |            3080.56 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F12_l2   | E0      |  8642 |           1810.74 |                  14.585 |              1.434 |            1826.76 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F12_l3   | E0      | 10457 |           2157.86 |                  13.859 |              1.008 |            2172.73 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F17_l0   | E0      | 11276 |           2348.7  |                  14.356 |              1.161 |            2364.22 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F17_l1   | E0      | 14713 |           3047.14 |                  14.611 |              1.744 |            3063.5  | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F17_l2   | E0      |  8639 |           1787.97 |                  14.611 |              0.963 |            1803.55 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| MTP_F17_l3   | E0      | 10413 |           2144.52 |                  14.629 |              1.692 |            2160.84 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F7_l0  | E0      |  9240 |           1874.09 |                  13.747 |              1.111 |            1888.94 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F7_l1  | E0      |  9240 |           1895.1  |                  14.482 |              0.821 |            1910.4  | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F7_l2  | E0      |  9240 |           1874.57 |                  14.35  |              0.923 |            1889.84 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F7_l3  | E0      |  9240 |           1882.66 |                  14.586 |              0.221 |            1897.47 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F12_l0 | E0      |  9260 |           1928.52 |                  14.47  |              1.644 |            1944.63 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F12_l1 | E0      |  9260 |           1925.22 |                  14.578 |              0.355 |            1940.15 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F12_l2 | E0      |  9260 |           1917.37 |                  13.989 |              1.535 |            1932.89 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F12_l3 | E0      |  9260 |           1919.48 |                  13.869 |              0.318 |            1933.67 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F17_l0 | E0      |  9276 |           1913.68 |                  13.097 |              1.623 |            1928.4  | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F17_l1 | E0      |  9276 |           1922.08 |                  13.992 |              0.961 |            1937.04 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F17_l2 | E0      |  9276 |           1923.66 |                  14.621 |              2.104 |            1940.39 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |
| Top-K_F17_l3 | E0      |  9276 |           1920.39 |                  14.363 |              0.702 |            1935.46 | PASS          | 有限 Cross Replay；Selection/QKV/RoPE/FFN=N/A |

## 8. 调度、提交与同步开销

动态每层 SDPA 为 6 dispatch、16 个记录的 GPU barrier；Cross Output Projection 为 3 dispatch；Permute 为 2 dispatch；Reshape 是 metadata alias，0 dispatch。这里的 barrier 不是 CPU Fence 次数，也不能把离散 Token 数误当成 Kernel 启动数。

G0 Host Encoding P50：K01/K07/steady 分别约 46.041/52.453/52.280 ms；动态有限 Replay 约 0.516～0.714 ms。它们与数秒级 SDPA 不处于同一数量级，但本轮没有把 Host Encoding 再拆成 Pipeline Bind、Descriptor Update 等细分项。

Host Submit/Wait 包含与 GPU 执行重叠的等待，不能用 `Host−GPU` 直接命名 Queue Stall 或纯 CPU 开销。本轮没有生产式批量流水线的完整动态对照，因此调度优化仍是待验证假设，不是已经获得的系统收益。

![Host 与 GPU 区间重叠示意](pc/structured_memory/gpu_fine_profile/figures/fig5_host_gpu_overlap.png)

## 9. Graphics Profiler / Perfetto / HiTrace 工具调查

| 工具 | 官方能力说明 | 本机实际观察 | 仍未测/不可声称 |
|---|---|---|---|
| Vulkan Timestamp | 查询 GPU 时间区间 | 成功；64 bit、156.25 ns；原始 Query 已保存 | 不是 Cache/DRAM Counter；区间含内部 GPU barrier |
| HiTrace | 系统事件 Trace | 成功；29,817 行，含 sched_switch、cpu_idle、rss_stat、clock_set_rate | 未证明 Vulkan Kernel、GPU Stall、Cache 或 DRAM 能力 |
| Perfetto | Android/Linux 常见系统 Trace | 设备 shell 返回 `perfetto: inaccessible or not found` | 未获得 Perfetto Timeline，不外推 Android 能力 |
| DevEco Graphics Profiler | 官方称 DevEco Studio 6.0.0 Beta3 起 GPU 模板支持图形与计算负载 | 本机 DevEco 26.0.0.865；有限 GUI 尝试未完成 Compute 采集 | Compute Timeline、GPU Busy/Idle、Shader、Cache、DRAM、Bandwidth、Stall 全部未测 |

官方说明：<https://developer.huawei.com/consumer/en/doc/doccenter-deveco-studio/ide-profiler-gpu/>。官方能力与本地采集成功是两件事；本轮没有截图或导出数据，故状态写“未完成/未测”，不写“设备不支持”。

`tool_audit/device_battery_after_dynamic.txt` 为无效命令输出，`device_thermal_after_dynamic.txt` 无温度数据，均未用于结论。实验后内存快照中的 App PSS 和系统 GPU/GL 类别也不是 Kernel 峰值。

## 10. 表 F：P0–P2-B 历史结论复核

| 历史结论                           | 原报告证据              | 复核方法                      | 复核结果                                      | 是否修正   |
|:-------------------------------|:-------------------|:--------------------------|:------------------------------------------|:-------|
| E1 完整 Nk 恒为 28700              | P0 报告概括            | 逐 Trace 重算对象指针与 N_k/N_k_p | F7=28700、F12=28720、F17=28736；动态长度也变化      | 需要     |
| E2 P2-A 代表真实 WB 访存             | 合成 Gather/Pack 微基准 | 对照真实 WB Shape 与 P2-A 输入   | P2-A 是合成 20480×256；真实选择发生在 64 维 Memory    | 限缩     |
| E3 等字节只有访问粒度一个变量               | P2-A 对照描述          | 审查两个 Shader 的线程、循环和写入映射   | 还改变 Dispatch、索引、循环和地址映射                   | 需要     |
| E4 P1 Selection 约 0.02–0.05 ms | P2-A 引用            | 读取 P1 原始 44 次调用记录         | 实际约 20 ms/次；为 Python 原型，不是算法下界            | 需要     |
| E5 0.55 ms 为生产调度收益             | P2-A per/batch     | 核对计时边界                    | 只是特定诊断提交的 CPU 差值                          | 限缩     |
| E6 16 图×4 层推整帧                 | 旧换算                | 核对图语义                     | 16 图是 16 种 Memory 长度，不是一帧 16 层            | 需要     |
| E7 P1 IoU 是 Ground Truth       | P1 闭环报告            | 读取 summary 与指标定义          | IoU 相对 Full；F14 Top-K+Any-hit=0.699441 保留 | 需要     |
| E8 90.7%/6.2% 是 GPU Kernel     | 旧 18 图汇总           | 从原始 Host CSV 独立复算         | 算术正确，但为 Host Submit/Wait；18 图中 16 图数值失败   | 需要     |
| E9 P2-B +17.2% 是 Kernel 增幅     | P2-B 理论表           | 独立 FLOPs 脚本复算             | +17.2% 为理论 FLOPs，不是实测时间                   | 需要     |

完整更正见 `HISTORICAL_RESULTS_ERRATA.md`。可保留的结果与需要修正的表述同时存在，不能因为 Errata 而丢弃原始实验，也不能把旧报告中的过强表述继续沿用。

## 11. 证据不足、无法测量与未解决问题

1. K07/steady 的严格数值误差来源未定位；它们不能用于算法有效性或优化验收。**[A/B]**
2. 动态设备端 Token Selection、QKV Projection、RoPE、FFN、完整四层串联和视频闭环未测。**[D]**
3. Cache hit/miss、DRAM read/write、实际带宽、GPU Stall/Idle、Shader 占用率均未获得。**[D]**
4. 理论读写字节、Score 物化字节和有效 GFLOP/s 不能代替硬件流量。**[C]**
5. 只有每图一轮 cold/warmup/measured，没有三轮独立完整重复；steady 的波动已保留，热降频因果未证明。**[A/B]**
6. Build、模型加载、内存分配、CPU 编码子项和 Queue Stall 没有完整独立分解。**[D]**
7. 未实现替代 SDPA、Query 稀疏 Kernel 或完整生产提交流水线，因此不报告端到端加速。**[D]**

## 12. Query 侧稀疏化研究判断

当前动机成立但证据尚不充分：减少真正参与紧凑计算的 Query，Cross SDPA 的 QKᵀ 和 Attention×V 理论量都随 Nq 线性下降，Score 中间矩阵也随之缩小。可是 Self Attention、K/V Projection、FFN、Memory Encoder 等不会自动减少，8×8 local size 和 4×4 tile 也意味着实际工作量未必严格线性。

建议的最小研究顺序：

1. PC Oracle/人工区域上界：验证可跳过比例、边界/遮挡风险和闭环质量上限。
2. 数学正确性：保留原 Token ID 与 RoPE 位置，未选中位置使用明确基线，Attention 增量 Scatter 后再按原顺序执行残差/LayerNorm。
3. Mate 80 小原型：同设备测 Selector＋Gather＋稀疏 SDPA＋Scatter＋同步总成本，并与同 Query 数的致密小 SDPA 对照。
4. 多视频 Ground Truth：覆盖多对象、长视频、快速运动和失败案例后，才讨论完整视频收益。

RS³-Prune 已在 memory-bank VOS 的 Memory Attention readout 做 Query 子集选择，因此不能再把“Query 剪枝”本身作为新颖点。完整理论与文献边界见 `QUERY_SPARSITY_FEASIBILITY.md` 和 `query_sparsity_theory.csv`。

## 13. 推荐下一阶段

优先做**同输入、同 Shape、同精度、同提交方式的 SDPA Kernel 受控对照**，把 Score 物化、独立 Softmax、tile/barrier 和调度分开验证；同时先定位 K07/steady 的数值差异。Query 方向只做小规模 Oracle/原型，达到质量与系统总成本门槛后再进入端侧集成。Graphics Profiler 可在后续限定时间再尝试，但不阻塞已有 Timestamp 结论。

当前 Window Pack 路线不应被描述为已获得访存收益；准确结论是“目前没有足够证据支持当前 Window Pack 实现的系统级收益”。

## 14. 可复现步骤与产物索引

### 14.1 从原始采样重建聚合结果

```bash
python pc/structured_memory/gpu_fine_profile/theory_flops.py
python pc/structured_memory/gpu_fine_profile/summarize_fine.py pc/device_results/gpu_fine_profile/run1
python pc/structured_memory/gpu_fine_profile/summarize_fine.py pc/device_results/gpu_fine_profile/dynamic_run1
python pc/structured_memory/gpu_fine_profile/analyze_fine_stages.py pc/device_results/gpu_fine_profile/run1
python pc/structured_memory/gpu_fine_profile/analyze_fine_stages.py pc/device_results/gpu_fine_profile/dynamic_run1
python pc/structured_memory/gpu_fine_profile/query_sparsity_theory.py
python pc/structured_memory/gpu_fine_profile/generate_final_figures.py
python pc/structured_memory/gpu_fine_profile/generate_final_report.py
python pc/structured_memory/gpu_fine_profile/prepare_repro.py
python pc/structured_memory/gpu_fine_profile/validate_final_delivery.py
```

### 14.2 设备复现入口（本轮未再执行）

- G0：使用已安装诊断 HAP 的 GpuFine 页面；PC 服务为  
  `python pc/structured_memory/gpu_fine_profile/fine_gpu_server.py --root experiments/artifacts/gpu-suite --config pc/structured_memory/gpu_fine_profile/device_run.json`。
- E0：同一页面与服务，参数改为  
  `--root pc/structured_memory/gpu_fine_profile/dynamic_models --config pc/structured_memory/gpu_fine_profile/device_dynamic_run.json`。
- 服务通过 USB reverse 提供模型并接收 CSV；原始文件写入 `pc/device_results/gpu_fine_profile/<run>/`，不会覆盖历史 P0–P2-B。
- 签名 HAP 的构建与安装沿用现有 DevEco 工程；复现不需要重建或修改原始 ONNX/权重。

### 14.3 产物索引

| 内容 | 路径 |
|---|---|
| 主报告 | `GPU_FINE_PROFILING_VALIDATION_REPORT.md` |
| 历史 Errata | `HISTORICAL_RESULTS_ERRATA.md` |
| Query 可行性 | `QUERY_SPARSITY_FEASIBILITY.md` |
| A–F 表 | `pc/structured_memory/gpu_fine_profile/final_tables/` |
| 5 张图及 QA | `pc/structured_memory/gpu_fine_profile/figures/` |
| G0 原始采样 | `pc/device_results/gpu_fine_profile/run1/<graph>/fine_*.csv` |
| E0 原始采样 | `pc/device_results/gpu_fine_profile/dynamic_run1/<case>/fine_*.csv` |
| 动态模型与输入 | `pc/structured_memory/gpu_fine_profile/dynamic_models/` |
| 动态输入来源/哈希 | `dynamic_models/preparation.json` 与各 Case `status.json` |
| 工具日志 | `pc/structured_memory/gpu_fine_profile/tool_audit/` |
| 源码与构建 provenance | `repro_manifest.json` |

## 附录：旧 18 图逐图 Host 复核

| 图               |   SDPA+GEMM+Other ms |   SDPA ms |   GEMM ms |   Other ms |   图总 Host ms |   求和差 ms | 数值状态                  |
|:----------------|---------------------:|----------:|----------:|-----------:|-------------:|---------:|:----------------------|
| memattn_k01     |             8771.83  |   6937.85 |  1323.94  |    510.04  |     8771.83  |        0 | PASS                  |
| memattn_k02     |            12860     |  10835    |  1397.24  |    627.761 |    12860     |        0 | PASS                  |
| memattn_k03     |            15772.5   |  13616.2  |  1454.42  |    701.929 |    15772.5   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k04     |            19689.5   |  17495.4  |  1484.7   |    709.358 |    19689.5   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k05     |            22900.6   |  20602.7  |  1541.99  |    755.847 |    22900.6   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k06     |            26681     |  24318.5  |  1594.68  |    767.836 |    26681     |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k07     |            30327.4   |  27911.2  |  1629.64  |    786.566 |    30327.4   |       -0 | EXECUTED_NUMERIC_FAIL |
| memattn_k08     |            30731.1   |  28258.1  |  1652.35  |    820.715 |    30731.1   |       -0 | EXECUTED_NUMERIC_FAIL |
| memattn_k09     |            30488.1   |  28040.3  |  1640.31  |    807.444 |    30488.1   |       -0 | EXECUTED_NUMERIC_FAIL |
| memattn_k10     |            30506.5   |  28090.5  |  1635.43  |    780.481 |    30506.5   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k11     |            30527.2   |  28095.6  |  1628.87  |    802.721 |    30527.2   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k12     |            30815.9   |  28384.8  |  1628.16  |    802.933 |    30815.9   |       -0 | EXECUTED_NUMERIC_FAIL |
| memattn_k13     |            30459.5   |  27980.9  |  1660.87  |    817.703 |    30459.5   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k14     |            30530.7   |  28128.2  |  1625.77  |    776.756 |    30530.7   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_k15     |            30592.2   |  28146.5  |  1633.93  |    811.817 |    30592.2   |        0 | EXECUTED_NUMERIC_FAIL |
| memattn_steady  |            30262     |  27831.2  |  1638.54  |    792.297 |    30262     |        0 | EXECUTED_NUMERIC_FAIL |
| memenc_binarize |              715.118 |      0    |   235.972 |    479.147 |      715.118 |        0 | EXECUTED_NUMERIC_FAIL |
| memenc_sigmoid  |              635.878 |      0    |   236.741 |    399.137 |      635.878 |        0 | EXECUTED_NUMERIC_FAIL |

---

证据等级：**A**=设备 GPU 实测；**B**=直接观测/代码埋点/原始日志；**C**=理论计算；**D**=未获取或未测。  
本报告完成后暂停，等待审核；未启动新 NPU、Window Pack 或 Query 算法实验。
