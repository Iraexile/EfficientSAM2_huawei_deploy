# Mate 80 硬件性能计数器审计

## 1. 已实际查询的设备能力

来源：`device_results/c2-20261129-223442-raw/raw_caps/fine_device_capabilities.txt` 和各诊断运行的 `fine-probe.txt*`。

| 项目 | 实测/枚举结果 |
|---|---|
| GPU | Maleoon 920 |
| Vulkan deviceType | 1 |
| vendor ID | 6629 |
| Compute Queue | 2 |
| maxComputeSharedMemorySize | 32,768 B |
| maxComputeWorkGroupInvocations | 512 |
| Subgroup size | 64 |
| FP16 arithmetic/storage | 支持 |
| TimestampPeriod | 156.25 ns |
| `VK_HUAWEI_performance_query` | 枚举存在，version=1 |
| `VK_KHR_performance_query` | 未出现在本机扩展列表 |

扩展名存在只说明驱动枚举了接口，**不等于已经取得任何性能计数器**。

## 2. 接口审计

### Vulkan Performance Query

本机枚举到 `VK_HUAWEI_performance_query`，没有枚举 `VK_KHR_performance_query`。保存的公开 `reference_headers/vulkan_core.h` 含 KHR Performance Query 声明，但本机可用头文件没有对应的 HUAWEI API 声明。

因此不能安全假定 KHR 与 HUAWEI 的结构体、函数签名和计数器语义可互换。本轮没有伪造绑定或调用未知 ABI，也没有得到真实 GPU Counter。

### hiperf

`analysis/hiperf_events.txt` 列出 CPU hardware/software/tracepoint 事件，例如 CPU cycles、instructions、CPU cache 和 sched 事件。这些不是 Maleoon GPU 的 ALU、DRAM、Cache 或 Occupancy 计数器，不能替代 GPU Profiling。

### hitrace

`analysis/hitrace_attempt.txt` 显示一次 4 秒采集成功；`analysis/hitrace_probe.txt` 保留 55,142 行 CPU/系统调度轨迹。该轨迹没有可与本次 Vulkan Dispatch 对齐的 GPU Cache、DRAM、Stall、Occupancy 或 GPU Busy 指标。CPU Frequency 事件也不能写成 GPU Frequency。

### debugfs / devfreq

- `analysis/debugfs.txt`：`/sys/kernel/debug` Permission denied。
- `analysis/devfreq.txt`：`/sys/class/devfreq` Permission denied。

这说明当前权限下无法读取这些入口，不证明设备硬件没有相应能力。

### DevEco Graphics Profiler / Performance Counter Viewer

本轮证据集中没有成功保存的、与具体 Dispatch 对齐的 Graphics Profiler 或 Performance Counter Viewer GPU 计数结果。故相关指标全部按“未取得”处理，而不是声称工具或硬件不支持。后续若使用这些 GUI 工具，需要单独保存原始 capture、计数器定义、时间范围和设备信息。

## 3. 指标状态

| 指标 | 本轮值 | Dispatch 对齐 | 结论边界 |
|---|---|---|---|
| GPU Busy/Idle | N/A | 否 | 只有 Vulkan 区间和命令内 gap，不是硬件 Busy 计数 |
| GPU Frequency | N/A | 否 | CPU Frequency 不可代替 |
| ALU Utilization | N/A | 否 | GFLOP/s 是有效吞吐，不是 ALU 占用率 |
| Memory Bandwidth（硬件） | N/A | 否 | 微基准只有逻辑带宽 |
| Cache Hit/Miss | N/A | 否 | 源码复用和 SLM 消融不能代替命中率 |
| DRAM Read/Write | N/A | 否 | 逻辑字节不是 DRAM 流量 |
| Memory/Execution Stall | N/A | 否 | Submit/Wait 不是 GPU Stall |
| Occupancy | N/A | 否 | WG/线程数不是实际驻留 Occupancy |
| Register Spill | N/A | 否 | 未获得编译后寄存器或 Spill 指标 |

机器可读表见 `analysis/hardware_counter_status.csv`。

## 4. 可以使用的替代证据

- Vulkan Timestamp：真实 GPU Dispatch/Command 区间。
- 等 FLOPs Shape、同 Shape GEMM、SLM 整分支和提交方式消融。
- 受控工作集/stride 微基准：逻辑带宽与访问敏感性。
- 源码级 WG、线程、循环、地址和 Score 读写模型。

这些证据能定位实现差距和访问敏感性，但不能冒充硬件计数器。

## 5. 审计结论

当前没有足够证据声称 Maleoon 920 的 DRAM、ALU、Cache、Occupancy 或寄存器达到极限。硬件指标缺失是本轮明确的证据边界；主报告的瓶颈归因只使用真实时间、严格数值检查和受控消融，不填补未知数据。
