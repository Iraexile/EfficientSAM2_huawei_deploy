# P4 算子调度、同步与 GPU 时间线专题报告

## 1. 实验设计

使用 `dynamic_topk_f007_l0` 与 `dynamic_mtp_f007_l1` 两个真实动态 Replay。两种模式使用相同图、输入、FP32 数据、原始非 Flash SDPA Shader 和输出参考；修复仅涉及诊断执行器对非 `elempack=1` 输出调用与原 P4 路径一致的 `convert_packing(...,1,1,...)`。

- **mode0**：逐层编码并 `submit_and_wait()`。
- **mode1**：整图批量编码，单次提交并等待。
- **mode2**：两个独立批量 Worker 并发，仅作并发诊断。

每模式先进行两轮预热，再执行六种模式排列 × 每模式两轮，得到每模式 12 个正式 pair 样本。mode0/1 的两个 Worker 顺序执行；mode2 同时执行两个独立图。`submissions` 只图内提交，不含每次 reset 和验证 readback。

正确性在预热和最后一轮验证。两案例、两 Worker、三模式共 12 条检查记录，均为 `violations=0`、`nonfinite=0`、`pass=1`。性能分析只使用 `round>=0` 的 36 条正式样本/案例。

## 2. 结果

### Top-K

| 模式 | Pair wall P50 | P90 | GPU 区间和 P50 | Encode 和 P50 | Submit/Wait 和 P50 | 提交/pair |
|---|---:|---:|---:|---:|---:|---:|
| 逐层 | 3879.405 ms | 3933.180 ms | 3819.850 ms | 3.2559 ms | 3839.155 ms | 6 |
| 批量 | 3882.635 ms | 3929.520 ms | 3829.125 ms | 3.4545 ms | 3838.925 ms | 2 |
| 两独立 Worker | 3845.880 ms | 3879.450 ms | 3816.585 ms | 2.8343 ms | 5713.465 ms | 2 |

批量相对逐层的 Pair wall P50 变化为 **−0.0833%**，即没有加速、仅测量上略慢。每 Worker 的 requested peak 为 201,818,112 B。

### MTP

| 模式 | Pair wall P50 | P90 | GPU 区间和 P50 | Encode 和 P50 | Submit/Wait 和 P50 | 提交/pair |
|---|---:|---:|---:|---:|---:|---:|
| 逐层 | 6428.395 ms | 6469.170 ms | 6362.335 ms | 3.5891 ms | 6380.450 ms | 6 |
| 批量 | 6397.790 ms | 6456.520 ms | 6339.850 ms | 3.4282 ms | 6349.070 ms | 2 |
| 两独立 Worker | 6397.640 ms | 6516.240 ms | 6369.515 ms | 2.8433 ms | 9588.560 ms | 2 |

批量相对逐层的 Pair wall P50 改善 **0.4761%**。每 Worker 的 requested peak 为 315,011,072 B。

mode2 的 Submit/Wait 和大于 Pair wall，是两个并发 Worker 的区间求和所致，不是额外“损失”或可与 GPU 时间相加的成本。mode2 的墙钟差异也不能称为同图异步收益。

## 3. GPU Dispatch 间隙

只计算同一 Command Buffer 内相邻 Dispatch 的 Timestamp 差：

| 案例 | 模式 | gap P50 | gap P90 | 样本间隙数 |
|---|---|---:|---:|---:|
| Top-K | 逐层 | 0.007734 ms | 0.009531 ms | 192 |
| Top-K | 批量 | 0.007500 ms | 0.009375 ms | 240 |
| Top-K | 两独立 Worker | 0.007656 ms | 0.010000 ms | 240 |
| MTP | 逐层 | 0.007500 ms | 0.009844 ms | 192 |
| MTP | 批量 | 0.008125 ms | 0.009375 ms | 240 |
| MTP | 两独立 Worker | 0.007813 ms | 0.009531 ms | 240 |

该间隙包含命令内依赖和 Pipeline Barrier 后的可观测间隔，但不是独立 Barrier API 成本。Host/GPU 使用不同时钟范围，不做跨时钟对齐；跨提交的 GPU 空闲也不由该表推断。

代表性批量时间线见 `figures/01_gpu_dispatch_timeline.png`。原始 Hook 将最后一个输出 packing conversion 记为 `UNMAPPED`；图中依据诊断执行器源码标为 `post-Gemm packing conversion (source-mapped)`，原始 CSV 未改写。

## 4. 结论

1. 每图由 3 次图内提交降为 1 次后，两个重图的 Pair wall P50 仅变化 −0.0833% 和 +0.4761%。
2. 秒级耗时主要落在 GPU 执行区间，减少 Fence/Submit 不会消除 QK 内部成本。
3. 当前证据不支持把诊断执行器的逐层等待当成这两个案例的主要瓶颈。
4. 这不是全部模型或小 Kernel 的通用优化上限；不同负载必须重新测量。
5. SLM1 的 Shader 内 barrier 与复用、展开同时变化，本实验没有隔离其独立成本。

## 5. 失败与复现

早先 `c2-20261129-230801-schedule` 因 `schedule packing mismatch` 失败，无正式性能样本，保留但不混入结果。构建时旧 hvigor daemon 未继承 Java 环境，停止 daemon 后以完整 Java/Node/SDK 环境打包成功；详见 `build_schedule_packing_fix.log` 与 `build_schedule_packing_fix_retry.log`。

原始样本、检查和逐 Dispatch 时间线位于 `device_results/c2-20261129-231626-schedule/`；汇总见 `analysis/schedule_summary.csv`、`analysis/gpu_gap_summary.csv` 和 `analysis/schedule_validation.csv`。
