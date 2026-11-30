# 实测参考 Roofline-style 分析

## 1. 为什么不是硬件 Roofline 上限

标准 Roofline 需要可靠的硬件峰值计算能力与相应内存层级的实际带宽。本轮没有取得 Maleoon 920 的 DRAM 计数器、理论峰值证明或可靠达到峰值的微基准，因此只建立 **measured-reference Roofline-style map**：

- 横轴：`2MNK / [4(MK+NK+MN)]`，基于数学最小逻辑字节的算术强度。
- 纵轴：真实 Kernel 的有效 FP32 GFLOP/s。
- 黑色虚线：最高顺序逻辑读取带宽 37.2091 GB/s 的参考线。
- 蓝色点线：本轮最高独立 GEMM 吞吐 44.1400 GFLOP/s。
- 橙色点线：本轮最高矩阵 Kernel 吞吐 117.0761 GFLOP/s（SLM1，M4096/N256/K8192/T0）。

这些线都是本轮实测参考，**不是硬件上限、不是 DRAM Roof、不是可保证收益**。

FMA 微基准最高 12.9696 GFLOP/s，低于真实 GEMM 和 SLM1，因此不把它当成计算峰值。

## 2. 最小逻辑字节的限制

最小字节只计 A、B、输出各一次，不含实际重复读取、Cache 复用、写分配、布局转换和中间 Score 的额外物化。对高复用矩阵 Kernel，实际 on-chip 复用可让点高于“最小字节×逻辑带宽”参考线；这不违反物理 Roofline，因为该线并非真实内存层级上界。

同理，不能由“点低于某条参考线”唯一判定 compute-bound 或 memory-bound。原 QK 同时具有低有效吞吐和低最小逻辑字节带宽，首先说明现有实现没有充分利用已观测到的其他 Kernel 能力。

## 3. 真实动态案例的位置

| 案例 | 算术强度 | SLM0 有效吞吐 | SLM0 最小逻辑字节/时间 |
|---|---:|---:|---:|
| Top-K QK | 117.4090 FLOP/B | 13.2170 GFLOP/s | 0.1126 GB/s |
| Top-K PV | 117.4090 FLOP/B | 59.9692 GFLOP/s | 0.5108 GB/s |
| MTP QK | 118.5365 FLOP/B | 13.2674 GFLOP/s | 0.1119 GB/s |
| MTP PV | 118.5365 FLOP/B | 73.6646 GFLOP/s | 0.6215 GB/s |

QK/PV 每对的横轴相同，但纵轴相差数倍；这直接说明只凭理论 FLOPs 和最小字节无法解释实际瓶颈。地址映射、数据复用、循环和 Kernel 实现必须进入模型。

## 4. 受控访存参考

256 MiB 工作集：

| 访问方式 | P50 逻辑读取带宽 | 相对顺序 |
|---|---:|---:|
| 顺序 | 37.2091 GB/s | 1× |
| stride17 | 3.9818 GB/s | 约 1/9.345 |
| stride257 | 1.7406 GB/s | 约 1/21.377 |

工作集曲线和不同 stride 见 `figures/06_working_set_logical_bandwidth.png`。小工作集可能受 Cache 复用影响，大工作集也不能在没有计数器时直接称为 DRAM 带宽。stride 实验是访问局部性诊断，不是 QK 的精确重放。

## 5. 图与数据

- 主图：`figures/07_reference_roofline.png`
- Kernel 点：`analysis/matrix_summary.csv`
- 访存参考：`analysis/microbenchmark_summary.csv`
- 动态 Shape：`analysis/dynamic_qkpv_attribution.csv`

## 6. 结论

当前参考图适合比较实现之间的相对效率，不适合声明硬件 bound。它支持“原 QK 离本轮其他实测实现存在明显效率差距”，但不能回答实际 DRAM 流量、Cache 命中率或 ALU 利用率。若后续获得真实计数器，应重建按实际内存层级和实测流量定义的 Roofline，而不是沿用最小逻辑字节作硬件结论。
