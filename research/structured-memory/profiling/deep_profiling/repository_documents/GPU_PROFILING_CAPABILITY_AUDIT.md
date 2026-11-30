# GPU Profiling 能力审计（2026-11-26）

## 已有数据的真正口径

`experiments/native/gpu_graph.cpp:247-312` 给每层单独 `cmd.submit_and_wait()`，`submit_wait_ms` 是 CPU 端阻塞墙钟，包含提交、队列等待、GPU 执行和同步；`encode_ms` 是 host 记录 Vulkan 命令时间。`GRAPH_READBACK` 独立计读回，`GRAPH_UPLOAD` 包含文件读取。`peak_requested_bytes` 是自定义 `SuiteAlloc` 统计的 live 请求字节峰值，不是物理 GPU/LPDDR 峰值；`VmHWM` 是进程 RSS 高水位。现有 CSV 没有 GPU timestamp、LPDDR 字节数、cache hit/miss 或实际 gather/pack bytes。

从 `experiments/logs/gpu_suite_op_profile.csv` 重算：**16 张 Memory Attention 图**的 submit/wait 总量里 SDPA 为约 90.96%、Gemm 6.11%。此前 `GPU_21_GRAPH_REPORT.md` 的 90.7%/6.2% 是**18 张成功图**汇总，两者统计范围不同。两项均不能推断 SDPA GPU kernel 时间占比，更不能推断 DRAM 带宽瓶颈。原始动态 SMR 没纳入这套 GPU 计时，因此现有 Profiling 只能说明全量 Attention 的诊断执行成本，尚不足以证明 SMR 的不规则访存问题是设备瓶颈。

## 指标分级

| 指标 | 当前 | 推荐采集与证据级别 |
|---|---|---|
| Host encode、submit/wait、上传/读回、运行墙钟 | B：已埋点 | 保留原口径；新增 batch submit 对照，记录每次调用边界 |
| Gather/Scatter 的实际选择数、window 数、pack 输入/输出字节、复制次数、分配次数 | B：可在拟议路径埋点，当前缺失 | 原始 PC SMR 与 GPU Proposed 各计数；同时记录 selector/pack 的 host 和 GPU 时间 |
| GPU kernel 时间 | A：条件可测，当前缺失 | 查询 compute queue `timestampValidBits`、`timestampPeriod`，用 Vulkan query 对 dispatch 前后打点；区分 command buffer 粒度与单 dispatch 粒度。规范见 [Vulkan timestamp queries](https://docs.vulkan.org/spec/latest/chapters/queries.html) |
| GPU counters、cache miss、带宽/DDR 瓶颈 | A：工具宣称可采集，**Mate 80 指标粒度未核实** | 华为 [Graphics Profiler](https://developer.huawei.com/consumer/es/doc/Tools-Guides/overview-0000001050741459) 说明 Maleoon counters、Vulkan 命令/驱动事件；[Performance Counter Viewer](https://developer.huawei.com/consumer/jp/doc/Tools-Guides/performance-counter-0000001807370140) 提及 cache miss 等。需真机抓取 counter 名称、单位、权限与可导出格式后才能将它们列为本设备实测 |
| 理论 K/V 字节、窗口冗余读取、Attention FLOPs、理论访问跨度 | C：Shape 推导 | 以 FP32、实际 token/window 数计算，并标记“理论”；不称为实际 LPDDR 流量 |
| 物理连续性、真实 LPDDR read/write、逐层 DRAM traffic | D：当前无数据 | 若 Graphics Profiler 有对应可用 counter，再升级为 A；不能由 `VkBuffer` 大小或 kernel 时间倒算为实测 |

## 推荐采集方案

先建立两个基线：**G0** 为现有 16 张全量 ONNX GPU 图，保持历史结果只读；**E0** 为启用真实 SMR 的动态路径，必须采集原始 bool mask、每层选中 token、K/V 索引与拼接字节。后者目前只有 PC 代码证据，无 Mate 80 执行证据。为 Proposed 路径按阶段打点：`mask/reduce → selection table 更新 → window pack → upload/transfer → K/V projection/RoPE → SDPA → readback`。每阶段记录逻辑字节、实际 buffer copy 字节、alloc/free、host 提交/等待和可用的 GPU timestamp。对同一设备同一输入做多次预热/重复，控制温度、电量、频率、后台负载并保留原始 trace。

设备侧优先跑三个能力探针：Vulkan timestamp 支持与稳定性；Graphics Profiler 对 compute dispatch 的 counter 列表和导出；对比同等 token 数的连续 window pack 与随机 index gather 微基准，观察 kernel 时间、counter、数据复制量是否方向一致。若 LPDDR counters 不可用，结论降级为“观察到连续访问的 kernel/端到端收益与更少逻辑搬运”，不宣称真实 DRAM 字节下降。

## 判定问题

只有同时测得 baseline 与 proposed 的 selection/pack/Attention 分解耗时、实际 copy 字节和至少一个可重复 GPU 端指标，才能回答“数据搬运是否是瓶颈”。若 SDPA 改善而 pack 增加或总体无收益，应报告净损益。Cache/DDR counter 若不可用，局部性改善仅作为由地址轨迹和计时支持的间接推断。所有图维持严格数值统计，同时单列分割质量，不能用通过设备执行代替语义正确。
