# P4 第二检查点：Mate 80 深度 Profiling 与性能瓶颈独立审计

## 0. 结论与边界

本轮已完成规定的七类审计、真实设备消融、八类可视化和证据矩阵。所有新增实验代码、原始结果、报告和分析均位于 `pc/p4/checkpoint2/`；未修改原始权重、ONNX、正式模型执行路径、CPU/K01 基线或历史结果，未推送远程。

**核心回答：当前慢的首要可证实原因不是提交次数，也没有证据表明 Maleoon 920 已达到硬件算力或 DRAM 上限；最明确的问题是动态 Cross-Attention 的 QK 分支在现有 ncnn `slm=0` Kernel 中实现效率很低。其性能同时受 B 矩阵访问映射、数据复用、循环结构、Score 读写和线程/输出映射影响。**

其中：

- **已证实**：QK 占用主要 GPU 时间；相同 FLOPs 的不同实现存在数倍差距；本轮两个重图的逐层提交同步不是主瓶颈。
- **间接支持**：QK 的访问局部性、数据复用和线程映射共同限制性能；SLM 整分支消融给出强证据，但不能把全部收益单独归因于 Shared Memory。
- **尚未确定**：真实 DRAM 流量、Cache 命中率、ALU 利用率、Occupancy、寄存器压力/Spill、GPU Stall 和 GPU Frequency。没有取得这些硬件计数器，不作硬件极限结论。

K07 和 steady 历史案例仍为严格 FAIL，只能用于诊断；本轮未因其耗时或后续 Kernel 数据改变其状态。

## 1. 实测资产与可信度

| 运行 | 内容 | 完整性及正确性 |
|---|---|---|
| `c2-20261129-223442-raw` | 访存、FMA、归约、重复读取微基准 | 每配置 12 个正式样本；原始 CSV 保留 |
| `c2-20261129-224319-all` | 真实 QK/PV、独立 GEMM、首轮 Shape 扫描 | 每组 12 个正式样本；输入与输出严格检查通过 |
| `c2-20261129-225817-slm` | SLM0/SLM1/GEMM 四案例 | 有 `SUITE_COMPLETE.txt`；每变体 12 个正式样本；全部严格通过 |
| `c2-20261129-230224-fill` | 只补旧运行不完整的六个 Shape | 有 `SUITE_COMPLETE.txt`；未覆盖旧结果 |
| `c2-20261129-231626-schedule` | 两个动态图、三种提交模式 | 有 `SUITE_COMPLETE.txt`；每模式 12 个正式 pair；所有输出严格通过 |

早先 `c2-20261129-230801-schedule` 因 packing 处理失败，没有性能样本。失败文件完整保留，且由分析脚本明确排除，不进入统计或图表。

P50 为样本中位数；P90 为 nearest-rank，即排序后第 `ceil(0.9×n)` 项。矩阵、SLM 和调度样本均多轮交替执行并预热。正式调度样本不包含 `round<0` 的预热轮。

## 2. 计时口径

- **GPU Dispatch/Command 时间**：Vulkan Timestamp，设备 `timestampPeriod=156.25 ns`。
- **Pair wall**：一次诊断 pair 的墙钟，包含每次执行前的输入 reset；最后一轮的一次正确性验证还包含 readback。
- **CPU Encode**：命令编码主机时间。
- **Submit/Wait**：从提交到 Fence 返回，包含 GPU 执行，不是纯 CPU 阻塞成本。
- **GPU Dispatch gap**：同一 Command Buffer 内相邻 Dispatch 的 GPU Tick 差；不与 Host 时钟强行对齐。

Host、GPU、Submit/Wait 是不同且有重叠的范围，**不相加**。mode2 的两个独立 Worker 存在并发，其 GPU 区间和与等待区间和不能当作单图串行时间，也不能称为同图异步优化收益。

## 3. 主要实测发现

### 3.1 QK/PV 等算量但不同效

| 动态案例 | 每个操作的理论 FLOPs | QK SLM0 P50 | PV SLM0 P50 | QK/PV 延迟比 | QK 吞吐 | PV 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| Top-K F7 L0 | 19,377,684,480 | 1466.115 ms | 323.1275 ms | 4.5373× | 13.2170 GFLOP/s | 59.9692 GFLOP/s |
| MTP F7 L1 | 30,968,643,584 | 2334.1900 ms | 420.4005 ms | 5.5523× | 13.2674 GFLOP/s | 73.6646 GFLOP/s |

两者交换 N/K，理论 FLOPs 和数学最小总字节相同，但 Kernel 地址流、Workgroup 数、归约长度和 Score 读写方向不同。因此，“计算量大”只解释工作量，不解释实现差距。

等 FLOPs 扫描进一步显示：固定 `M=4096`、`2MNK=17,179,869,184` 时，六种 `transB=1` 的原始 SLM0 形状全部只有约 12.04–13.22 GFLOP/s；对应 `transB=0` 为 31.24–65.32 GFLOP/s。该结果否定了只由某一个输出尺寸或归约长度决定 QK/PV 差距的解释。

### 3.2 Kernel 实现差距大于提交差距

Top-K QK 在同一 SLM 运行中：

- SLM0：1466.115 ms，13.2170 GFLOP/s。
- 同数学 Shape 的独立 ncnn GEMM：444.4765 ms，43.5966 GFLOP/s。
- SLM1 整分支：299.777 ms，64.6403 GFLOP/s。

GEMM 不是普遍更优：Top-K PV 的 GEMM P50 为 629.1475 ms，慢于 SLM0 的 323.1275 ms 和 SLM1 的 178.1535 ms。因此正确结论是 **Kernel 与 Shape/布局的映射效率不同**，而不是“换成 GEMM 即可”或“硬件算力不足”。

FMA 微基准最高只有 12.9696 GFLOP/s，低于多个真实矩阵 Kernel，说明该微基准本身未形成可靠计算上限，不能据此宣称设备峰值。

### 3.3 SLM 是整分支效果

| 案例 | SLM0 P50 | SLM1 P50 | 整分支加速 |
|---|---:|---:|---:|
| Top-K QK | 1466.115 ms | 299.777 ms | 4.8907× |
| Top-K PV | 323.1275 ms | 178.1535 ms | 1.8138× |
| M4096/N8192/K256/T1 | 1306.785 ms | 264.4635 ms | 4.9413× |
| M4096/N256/K8192/T0 | 500.144 ms | 146.741 ms | 3.4083× |

SLM1 同时引入 2304 B 显式 Shared Memory、K 循环展开、Workgroup 内 barrier 和边界处理变化。上述数据证明整分支有效且数值正确，**不能证明全部收益来自 Shared Memory，也不能给出 barrier 的独立成本**。

源码策略审计显示，`prefer_slm=0` 来自 ncnn 通用默认：非 CPU 情况下仅 discrete GPU 或 Apple vendor 被设为 true；Maleoon 该路径没有型号或华为缺陷特判。设备 Shared Memory 上限为 32768 B、最大 Workgroup Invocations 为 512，当前 8×8=64 和 2304 B 均在申报限制内。

### 3.4 算子调度与同步不是本轮重图主瓶颈

| 案例 | 逐层 Pair wall P50/P90 | 批量 Pair wall P50/P90 | P50 变化 | 每对图内提交数 |
|---|---|---|---:|---:|
| Top-K | 3879.405 / 3933.180 ms | 3882.635 / 3929.520 ms | −0.0833%（略慢） | 6 → 2 |
| MTP | 6428.395 / 6469.170 ms | 6397.790 / 6456.520 ms | +0.4761% | 6 → 2 |

每对 CPU Encode P50 约 2.84–3.59 ms，远小于秒级 GPU 区间。同一 Command Buffer 内 Dispatch gap 的 P50 为约 0.0075–0.0081 ms，各组 P90 最大 0.010000 ms。

这只证明本轮两个重图的提交/Fence 路径不是主成本，不是对全部小算子、完整模型或其他执行器的普适优化上限。mode2 仅用于观察两个独立 Worker 并发，不参与“同图加速”结论。

### 3.5 访存敏感性存在，但 DRAM 饱和未证实

256 MiB 输入工作集的顺序、stride17、stride257 微基准逻辑读取带宽分别为：

- 顺序：37.2091 GB/s。
- stride17：3.9818 GB/s，约为顺序的 1/9.345。
- stride257：1.7406 GB/s，约为顺序的 1/21.377。

这些是基于逻辑读取字节和 GPU 时间的微基准，不是 DRAM 计数器；其 stride 也不等同于 QK 的真实地址流。它们支持“访问局部性很重要”，但不能直接换算 QK 的可恢复收益。

## 4. 最终瓶颈证据矩阵

完整支持证据、反对证据、量化范围和限制见 `analysis/bottleneck_evidence_matrix.csv`。

| 瓶颈因素 | 审计状态 | 可量化影响 | 优化潜力判断 |
|---|---|---|---|
| 计算量 | 已证实工作量集中，但不是充分根因 | QK 占动态 SDPA 外层 GPU 区间 73.92%–76.48%；等 FLOPs QK/PV 相差 4.5373×/5.5523× | 减算有理论空间；本轮不实施 |
| 计算单元利用率 | 间接支持当前 Kernel 效率不足 | Top-K QK SLM0 13.2170，GEMM 43.5966，SLM1 64.6403 GFLOP/s | 高优先级；实际 ALU 利用率未知 |
| 内存带宽 | 间接支持访问敏感，DRAM 饱和尚未确定 | 大工作集 stride17/257 逻辑带宽仅为顺序的 1/9.345、1/21.377 | 中到高；不能宣称达到 DRAM 上限 |
| Cache 与数据复用 | 间接支持；SLM 整分支证据强 | 最大整分支加速 4.9413×，Top-K QK 4.8907× | 高优先级；需拆分复用、展开和 barrier |
| 算子调度 | 已证实本轮两重图不是主瓶颈 | 批量 P50 变化 −0.0833%/+0.4761% | 当前重图低，不能外推到小算子 |
| GPU 线程调度 | 间接支持映射影响；Occupancy 未确定 | 等 FLOPs QK/PV 数倍差距，但由多因素共同形成 | 中到高；Occupancy/Stall/Spill 需专用工具 |
| 同步等待 | 已证实本轮提交同步不是主成本 | 命令内 gap P90 最大 0.010 ms；批量化近乎无收益 | 当前重图低；SLM1 内部同步未隔离 |

不同测量范围的百分比不能相加，也不是可叠加或保证可恢复的收益。

## 5. 建议的研究优先级

1. **优先审计 QK 的 `transB=1` Kernel 映射和复用路径。** 以现有 SLM0、SLM1、GEMM 和等 FLOPs Shape 为对照，拆分 B 地址映射、K 展开、Shared 复用和 barrier，不直接启动全面优化。
2. **保留批量提交作为通用执行器卫生项，但不把它作为当前主要加速路线。** 若未来研究小 Kernel 或完整图，应重新测量，不能沿用本轮“接近零”的数值。
3. **若继续使用 Roofline，先取得实际流量或更可信的计算参考。** 当前图仅是 measured-reference map，不能用于宣称硬件 bound。
4. **硬件计数器仍是证据缺口。** 只有在获得真实、可对齐 Dispatch 的指标后，才可确认 Occupancy、DRAM、Cache、Stall 或寄存器根因。

本轮不启动 SM4-C、Structured Memory v3、NPU 或全面优化实现。

## 6. 交付导航

- 算子调度：`P4_OPERATOR_SCHEDULING_REPORT.md`
- QK/PV 归因：`P4_QK_PV_BOTTLENECK_ANALYSIS.md`
- 硬件计数器：`P4_HARDWARE_COUNTER_AUDIT.md`
- 参考 Roofline：`P4_REFERENCE_ROOFLINE.md`
- SLM 策略：`P4_NCNN_SLM_POLICY_AUDIT.md`
- 源码成本模型：`P4_QK_PV_EXECUTION_ANALYSIS.md`
- 原始数据：`device_results/`
- 分析表：`analysis/`
- 八类图：`figures/01_*.png` 至 `08_*.png`
- 复现与校验：`REPRODUCTION.md`、`validation_summary.json`、`evidence_hashes.csv`

本轮在此暂停，等待审核。
