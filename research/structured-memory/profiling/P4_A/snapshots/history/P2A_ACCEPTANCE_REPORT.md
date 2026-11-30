# P2-A 验收报告：Mate 80 Vulkan 设备能力与访存/调度微基准

日期：2026-11-26　设备：HUAWEI Mate 80（麒麟 9020 / Maleoon 920 GPU）　状态：完成，待审核

---

## 0. 一句话结论

**在 Maleoon 920 上，Structured Window 的"连续访存收益"不存在：等字节对照下连续窗口读取与离散 1KB token gather 的 GPU kernel 时间基本持平；而窗口冗余使实际搬运字节放大 2.4～3.9 倍，因此三个候选方案在自然负载下的数据搬运 kernel 全部是净损。真正的系统级开销在调度侧——逐次 submit+wait 的诊断执行方式每次迭代浪费约 0.4～0.6 ms CPU 墙钟，与 kernel 时间同量级，批量提交可将其消除。**

这是一个负面结果，按任务要求全部数据如实保留。

---

## 1. 实验设置

| 项 | 值 |
|---|---|
| 设备 | HUAWEI Mate 80，Maleoon 920 GPU（vendor 0x19e5） |
| 执行方式 | HAP 内嵌 raw Vulkan benchmark（`p2a_probe` NAPI 模块），不依赖 ncnn |
| 输入 | P1 保存的真实 SMR 选择结果：3 候选 × 帧 7/12/17 × 4 层 = 36 case |
| 候选 | w4-threshold-0.1 / Top-K Mask、w4-threshold-0.1 / MTP Mask、w8-anyhit / MTP Mask |
| 内存张量 | 20480 tokens × 256 维 fp32 = 20 MB，确定性公式生成，PC/设备一致 |
| 统计 | 每 case 预热 5 次 + 50 次计时，报 P50/P90 |
| 对照 A（自然负载） | gather 按真实 token ID、pack 按真实窗口 ID，各读各的 |
| 对照 B（规模匹配） | 合成随机索引，两者读**相同逻辑字节**，隔离访问局部性单变量 |
| 调度对照 | `sched=per`：每次迭代单独 submit+fence wait；`sched=batch`：50 次迭代编进 1 个 command buffer、1 次 submit |

代码与数据位置：

- benchmark 源码：`experiments/native/p2a_bench.cpp`（子命令 caps/bench/matched）
- HAP 桥接：`entry/src/main/cpp/p2a_bridge.cpp`、`entry/src/main/ets/pages/Index.ets`
- shader：`pc/structured_memory/p2a/{gather,pack}.spv`（源 `.comp` 同目录）
- 输入数据：`pc/structured_memory/p2a/data/`（336 MB，含 PC 参考输出）
- 设备原始输出：`pc/device_results/p2a/out/*.bin`（72 个）
- 设备全量日志：`pc/device_results/p2a_report.txt`（168 个 RESULT 块）
- 解析脚本：`pc/structured_memory/p2a_parse.py`、`p2a_figs.py`、`p2a_compare.py`
- 解析表：`pc/structured_memory/p2a/parsed_tables.txt`；图：`pc/structured_memory/p2a/figs/`

---

## 2. 问题 1：设备能力

| 能力 | 实测值 | 结论 |
|---|---|---|
| GPU | Maleoon 920，type=discrete 上报（SoC 统一内存） | — |
| Vulkan API / 驱动 | 1.3.309 / 3104880233 | 满足 |
| `minStorageBufferOffsetAlignment` | 256 B | 满足（我们的偏移按 256 对齐） |
| `maxStorageBufferRange` | 1024 MB | 满足（最大单 buffer 20 MB） |
| memory heaps | heap0 15273 MB（系统统一内存）、heap1 640 MB（lazily-allocated） | 无独立显存，与 CPU 共享 LPDDR |
| compute queue `timestampValidBits` | **64** | 支持 |
| `timestampPeriod` | 156.25 ns | 精度足够 |
| timestamp 稳定性 | 200/200 次空 dispatch 成功，空对均值 15.6 µs，最大 19.5 µs | **GPU kernel 时间可直接测量（A 级证据）** |
| Compute shader / workgroup | max 512×512×512，本次用 256 线程/组 | 满足 |

华为 Graphics Profiler 的 compute counter（cache/DRAM）**未接入**：本次时间预算内未验证其对 Vulkan compute dispatch 的 counter 粒度与导出格式，按既定口径记为"工具宣称可采集、本设备未核实"，本报告不包含任何 DRAM/cache 实测计数。

## 3. 问题 2：两条路径的 GPU kernel 耗时（自然负载）

每 case 50 次迭代的 P50，12 case 取中位数（sched=per；单位 ms）：

| 候选 | gather P50 | pack P50 | gather 读 MB/层 | pack 读 MB/层 | 字节放大 | pack/gather 时间比 |
|---|---|---|---|---|---|---|
| w4-thr0.1 / Top-K | 0.361 | 0.449 | 1.0 | 2.5 | 2.5× | **1.24×（净损）** |
| w4-thr0.1 / MTP | 0.471 | 0.564 | 2.9 | 7.1 | 2.4× | **1.20×（净损）** |
| w8-anyhit / MTP | 0.454 | 0.802 | 2.9 | 11.3 | 3.9× | **1.77×（净损）** |

![自然负载](p2a/figs/fig1_natural_gpu.png)

**有效带宽**（逻辑读 MB / GPU kernel ms，B 级派生指标，sched=per 各候选中位数范围）：gather 约 2.8～5.8 MB/ms，pack 约 4.8～13.1 MB/ms。pack 的**每字节**效率确实更高（窗口行段更长），但**总时间**由字节总量主导，pack 多读的字节把每字节收益全部吃掉还倒亏。

![字节-时间关系](p2a/figs/fig2_bytes_vs_time.png)

## 4. 问题 3：额外读取量是否抵消连续访问收益——规模匹配对照

这是回答"连续 vs 离散"单变量的关键实验：合成随机索引，两者读**相同逻辑字节**，唯一差异是访问粒度（1KB 离散 vs 16KB/64KB 连续段）。

| 逻辑字节 (MB) | gather P50 (ms) | pack P50 (ms) | pack/gather |
|---|---|---|---|
| 1.31 | 0.295 | 0.310 | 1.05 |
| 1.94 | 0.434 | 0.327 | 0.75 |
| 2.03 | 0.427 | 0.429 | 1.00 |
| 2.33 | 0.347 | 0.271 | 0.78 |
| 2.69 (w8) | 0.557 | 0.569 | 1.02 |
| 3.89 | 0.422 | 0.418 | 0.99 |
| 4.27 | 0.467 | 0.611 | 1.31 |
| 5.38 | 0.811 | 0.699 | 0.86 |
| 9.81 (w8) | 0.660 | 0.644 | 0.98 |
| 12.12 (w8) | 1.120 | 1.140 | 1.02 |
| 17.88 | 1.042 | 1.314 | 1.26 |
| 20.00 (w8) | 1.231 | 1.279 | 1.04 |

![等字节对照](p2a/figs/fig3_matched.png)

**结论：等字节下两种访问模式基本持平（比值 0.75～1.31，无一致方向，均值≈1.0）。** Maleoon 920 的内存系统对 1KB 粒度的离散读已经处理得足够好（1KB = 8 条 128B cache line，本身即连续突发）。**连续化收益 ≈ 0，而窗口冗余放大字节 2.4～3.9 倍，净效应为负。** w8 比 w4 冗余更大（3.9×），净损更重。

## 5. 问题 4：能否获得真实缓存和 DRAM 指标

- **GPU kernel 时间**：能，Vulkan timestamp，64-bit 有效、156.25 ns 周期、200/200 稳定 —— A 级。
- **逻辑搬运字节**：能，由真实 mask/窗口 ID 精确计算 —— B 级。
- **cache hit/miss、真实 DRAM 字节**：本轮**未获取**。Graphics Profiler 对 compute dispatch 的 counter 支持未核实，按口径记为"宣称可用、未实测"，不用 kernel 时间倒算 DRAM 流量。
- 本报告所有"有效带宽"均为逻辑字节/GPU 时间的派生量，不代表 DRAM 实测带宽。

## 6. 问题 5：window-major 布局转换成本

本微基准保持了原始 memory 布局（token 主序），pack kernel 的输出本身就是 window-major 紧凑布局——即**布局转换成本已包含在 pack kernel 时间里**，没有让 structured 方案免费获得预处理。pack kernel 每 case P50 为 0.31～1.73 ms（随字节数增长），这部分在真实系统里是每帧每层都要付的。额外的 host 侧 selection/pack 表构建成本本轮未在设备上测（PC P1 数据：每层约 0.02～0.05 ms 量级，见 P1 报告），若未来做 window-major 的**持久重排**（每帧改写 memory 库本身），还需要单独计每帧 20 MB 级别的重写成本，本轮未测、不估算。

## 7. 问题 6：哪些候选值得进入 Memory Attention 集成

**基于本轮数据：三个候选都不值得以"减少数据搬运"为目标进入集成。** 自然负载下 pack kernel 全面净损（1.20×～1.77×），等字节对照证明连续化本身无收益可挖。

需要说明的边界：本微基准只测了**数据搬运 kernel**。Structured Window 可能存在的另一类收益——让后续 SDPA 的 K/V 在内存中连续、加快 attention matmul 本身——不在本轮范围内，需 P2-B 的端到端集成实验才能回答。若 P2-B 要做，建议只带 **w4-thr0.1/Top-K**（字节放大最小、净损最小）一个候选即可。

**独立于 structured memory 的确定收益在调度侧**（见第 8 节）：把诊断式的逐次 submit+wait 改成批量编码一次提交，每层可省约 0.4～0.6 ms CPU 墙钟，4 层 × 每帧累计是可观的，且这对原始 SMR 和任何方案都适用。

## 8. 问题 7：是否暴露需要调整 Structured Memory 架构的实测问题

是，三条实测结论直接影响架构前提：

1. **"离散 token gather 是访存瓶颈"这个前提在 Maleoon 920 上不成立。** 1KB 粒度离散读与连续读等字节同速，瓶颈在字节总量而非访问模式。Structured Memory 的核心动机（用连续窗口换取访存效率）在这颗芯片上没有回报。
2. **窗口冗余是纯粹的代价。** 2.4～3.9× 的字节放大直接转成 1.2～1.8× 的 kernel 净损；w8 比 w4 更糟，方向是 window 越小冗余越少，但 w4 仍然亏。
3. **若继续这条线，收益点必须从"搬运连续化"转移到别处**：要么把冗余压到接近 1（更严格的窗口级 threshold、窗口内二次剪枝），要么把目标改成 attention kernel 的连续布局收益（P2-B 验证），要么承认在该硬件上原始 SMR 的 gather 已经不是瓶颈，把优化重心转到调度流水线（第 8 节）和算子本身。

---

## 9. Scheduling and Dispatch Overhead（独立章节）

### 9.1 计数器核实：离散 token ≠ 大量 kernel 启动

| sched | dispatches/50rep | cmd_buffers | submits | fences | pipeline_binds | descriptor_updates |
|---|---|---|---|---|---|---|
| per | 50（每 rep 恰好 1 次） | 50 | 50 | 50 | 50 | 1 |
| batch | 50（每 rep 恰好 1 次） | **1** | **1** | **1** | **1** | 1 |

gather 与 pack 的 dispatch 数完全相同——**原始 SMR 的离散 token 选择只是一次 dispatch 内的索引读，不产生额外 kernel 启动**。descriptor set 全程只更新 1 次。

### 9.2 per vs batch 提交方式对比（P50，36 case 中位数，ms/次迭代）

| 路径 | encode | submit | wait (fence) | GPU kernel |
|---|---|---|---|---|
| gather / per | 0.014 | 0.123 | 0.814 | 0.390 |
| gather / batch | 0.007 | 0.013 | 0.352 | 0.339 |
| pack / per | 0.014 | 0.128 | 1.025 | 0.564 |
| pack / batch | 0.007 | 0.013 | 0.602 | 0.561 |

![调度开销](p2a/figs/fig4_sched.png)

读法与纪律（按任务要求严格区分）：

- **GPU kernel 时间**（timestamp，A 级）：per 与 batch 基本一致（gather 0.390 vs 0.339，pack 0.564 vs 0.561）——提交方式不改变 GPU 侧真实工作量，符合预期。
- **CPU 提交开销**：per 模式每次迭代 submit API 墙钟约 0.12～0.13 ms，是 batch 的 10 倍（0.013 ms）。
- **CPU 阻塞等待**：per 模式每次迭代 fence wait 0.81～1.03 ms，batch 降到 0.35～0.60 ms。wait 包含 GPU 执行时间，**不能与 kernel 时间相加**；per−batch 的 wait 差值（gather 0.46 ms、pack 0.42 ms）才是逐次同步引入的纯开销。
- **encode**：0.014 vs 0.007 ms，量级可忽略。
- 合计：诊断式逐次提交每层每次迭代多花约 **0.55 ms CPU 墙钟**（submit 差约 0.11 + wait 差约 0.44），与 gather kernel 时间（0.39 ms）同量级。若按 16 张 Memory Attention 图 × 4 层换算，诊断执行方式在每帧上引入的同步开销是毫秒级——**这正是此前 `gpu_suite` 报出的 submit/wait 占大头的原因之一，它是执行方式的人为开销，不是模型或硬件瓶颈**。
- GPU queue stall/idle 计数器本设备未获取，GPU 排队时间只能由 wait−kernel 下界估计，不做精确归因。

### 9.3 收益归因

- Structured Window 若存在性能收益，来自**访存改善**的证据：**无**（等字节对照持平，自然负载净损）。
- 来自**调度减少**的证据：**无**（两路径 dispatch/submit 计数完全相同）。
- 当前可区分且可量化的真实开销：① 字节总量（pack 放大 2.4～3.9×）；② 逐次 submit+wait 的执行方式开销（约 0.5 ms/层，两路径同样存在，与 structured memory 无关）。

---

## 10. 正确性验证

72/72 设备输出文件与 PC 参考**逐字节一致**（`p2a_compare.py`：ok=72 diff=0 missing=0），比对内容为 float32 数值+顺序（pack 为 window-major 序），非仅 shape。期间出现过一次传输截断（重复点击按钮导致第二轮中断，`w4thr01_mtp_f07_l2_pack.bin` 曾为 0 字节），重跑后补全并通过对拍；该过程记录在此，无数据掩盖。

## 11. 指标分级汇总（沿用 GPU_PROFILING_CAPABILITY_AUDIT 口径）

| 指标 | 本轮级别 | 说明 |
|---|---|---|
| GPU kernel 时间（timestamp） | **A（已实测）** | 64-bit、156.25 ns、200/200 稳定 |
| 逻辑读字节、窗口/选择数 | **B（已实测）** | 由真实 P1 mask 精确计算 |
| host encode/submit/wait | **B（已埋点）** | CPU 墙钟，per/batch 两口径 |
| dispatch/submit/fence/bind 计数 | **B（已埋点）** | 代码内计数器 |
| 有效带宽（MB/gpu_ms） | **B（派生）** | 逻辑字节/GPU 时间，非 DRAM 实测 |
| cache/DRAM counters | **D（未获取）** | Graphics Profiler compute counter 未核实 |
| window-major 持久重排成本 | **D（未测）** | 仅注明范围，不估算 |

## 12. 约束遵守声明

- 未修改历史 CPU/GPU 基线、原始 21 张 ONNX、模型权重；未合并 PR #2；未做任何 NPU 实验；未推远程。
- 新代码限于 `experiments/native/p2a_bench.cpp`、`entry/` 内桥接与 UI 按钮、`pc/structured_memory/p2a*`；实验输出在 `pc/device_results/p2a*/`，与历史数据隔离。
- 负面结果（structured window 全面净损）如实保留并作为核心结论。
- 未把 PC CUDA 结论外推到 Mate 80；未把 submit/wait 墙钟冒充 GPU kernel 时间。

## 13. 下一步建议（供审核决策）

1. **P2-B 的必要性需要重新评估**：数据搬运层面 structured window 已无收益空间，仅剩"attention kernel 连续布局"一个未验证假设。若做，只带 w4-thr0.1/Top-K 一个候选。
2. **无论 P2-B 是否继续，调度侧优化（批量编码提交、消除逐层 fence）都值得进正式推理流水线**——这是本轮唯一确认的无条件收益。
3. 若导师需要 DRAM/cache 级证据，下一轮可评估 Graphics Profiler 对 compute dispatch 的 counter 支持（本轮未消耗时间排障）。
