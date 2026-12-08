# CAT-01A/B：真实 P1 Replay 与并行 Attention 机制复核

任务：[Issue #14](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/14)。固定 CAT-00 输入身份 Commit `ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a`；冻结 P1 算法基线 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`。本成果为用户直接授权的 PC 离线研究，不是正式 GACP Result/Approval/Claim。未修改冻结推理代码或合并 B2，未连接手机，未启动 CAT-02–05/KVR。

## 结论与停止判断

**CAT-01A PASS；CAT-01B 的数值语义 PASS，12 Case PC 性能改善 FAIL。** 六个 DAVIS 视频各自从 F0 GT mask prompt 开始独立因果运行，仅到第三个目标帧；72 个固定视频/帧/对象/层身份均采到真实 U50-S64-P1 张量，并逐文件验证 SHA-256、字节数、Shape 与身份，缺失 0。72 例实际 P1 的 128 Block IDs 与 CAT-00 P0 记录恰好相同；此结论只覆盖这 72 例，不代表 Val30 全事件一致。私有 NPZ 总量约 7.47 GiB，仅保存本机，公开 `evidence/capture_manifest.json` 含脱敏 URI、哈希和来源。

3 Case smoke 与正式 12 Case 初筛中，Q、KV、H 对同后端 Dense 的完整预投影 Attention 输出和 recent scores 均通过冻结的 `1e-4` 绝对/归一化相对门槛；12 例的 SMR Top-204 集合和排序均一致。稳定分段归并、空 KV 段、非整齐尾部和极端 logits 的离线检查也通过。**性能上 12/12 Case 的三个候选总耗时均劣于 Dense。** Q、KV、H 的 Case 平均相对速度分别为 **0.78×、0.53×、0.54×**。冻结协议允许在普遍严重开销时停止扩展，因此不进行 72 Case 性能矩阵；72 Case 输入资产仍完整保存，负面结果不删除、不解释为永久跨设备淘汰。

## 真实 Replay 输入和执行路径

采集钩子位于生产共用 P1 `sampled_condition_forward` 的调用边界，未替换选择结果。每个目标帧四层保存 `q_pre`、SMR 后完整 `k_full_pre/v_full_pre`、投影与 RoPE 后完整 `k_full_post`、完整投影后 V、实际选中 `k_selected_post/v_selected_post`、最终 `output_ref`、recent score/value、输出投影权重以及真实 Block IDs。选择的 2048 个条件帧 Token 顺序由实际 Block IDs 经权威 `indices_from_blocks` 导出；其后顺序为历史帧 1020、recent 4096、Pointer 64。Pointer 尾部不经过 RoPE。完整/选中长度分别固定为 9276/7228；每 Case 的原始参数与来源见 manifest。RoPE 与时间/位置影响包含在真实投影前后张量中；未单独导出位置频率表或时间编码张量，不能从 Replay 独立改变这些状态。

| 数据 | 实际 Shape | 采集 dtype | 语义 |
| --- | --- | --- | --- |
| `q_pre` | `[1,4096,256]` | FP32 | 正式 Q Projection 输入 |
| `k_full_pre/v_full_pre` | `[1,9276,64]` | FP32 | SMR 后完整条件帧及其他 Memory，投影前 |
| `k_full_post/v_full_post` | `[1,1,9276,256]` | FP32 | K Projection/RoPE 后和 V Projection 后完整 Memory |
| `q_post` | `[1,1,4096,256]` | FP32 | 正式 Q Projection/RoPE 后 |
| `k_selected_post/v_selected_post` | `[1,1,7228,256]` | FP32 | 2048 条件帧 + 1020 历史 + 4096 recent + 64 Pointer |
| `recent_scores` | `[1,1,4096,4096]` | FP32 | 供后续 SMR 的原始 score，不是已归一化概率 |
| `output_ref` | `[1,4096,256]` | FP32 | 真实 P1 Attention 输出投影后参考 |

QK scale 为 `256^-0.5 = 1/16`。本次回放以实际后投影 Q/K/V 为共同输入，保持其他 Memory 和 Pointer 的贡献及全局 softmax 分母；不改 Selector、Block 集合、RoPE、时间编码或历史状态。CPU Dense 与采集时 P1 参考的 12 例最大输出绝对差为 `2.81e-6`，recent score 最大差为 0，属于**跨后端诊断**；主数值门是同一 CPU 后端的 D 对候选。

## 四线程后端和公平性

PC 为 Windows 11、Python 3.12.16、PyTorch 2.11.0 Release、Intel oneAPI MKL 2025.3、OpenMP、AVX2；构建参数原文见 `evidence/backend_build.txt`。正式进程实际固定在逻辑 CPU `0,1,2,3`，不声称四个物理核心。D 为一组完整 QK/PV、MKL intraop 4；Q 为四组各 1024 行 Query、全量 K/V、每任务 MKL1；KV 为四组各 512 个 Block 对齐条件 Token 和独立划分的其他 Memory、全量 Query；H 为 2×2 的 Q/KV 组合。Q/KV/H 均为四个外部单线程任务，工作线程同步起点，正式 432 个候选调用全部观测到 **4 个不同线程**，无嵌套 MKL 线程。Q 不需要跨 Query 归并，使用与 D 相同的 `torch.softmax`；KV/H 用局部 `m,l,z` 与全局稳定归并。其他 Memory 的每个有效 Q–K 对只计算一次。

四路径每例有效和实际 QK+PV 均为 `4×4096×7228×256 = 30.316` GFLOPs；没有 Padding 或重复 Q–K 对。输出投影另外相同，未纳入此 GFLOPs 数字。D 执行 2 个 Attention GEMM，分组策略 8 个；KV/H 的 K/V `index_select` Packing、四任务分派、全局归并及 recent score 重组都计入总时间。预热 2 次；每 Case/策略 6 轮 D/C/C/D 配对；12 Case ×3 策略 ×6 轮 ×4 槽 = 864 条正式原始样本。不同 Case 是覆盖单位，**不是** 864 次独立实验重复。配对逐轮差、Mean/P50/P90、Case 宏平均和以 Case 重采样的 95% 区间均见 `evidence/screen_stats.json` 和 CSV；区间只描述此预选样本集的变异，非随机 Val30 推断。

## 正式完整 Memory 边界：12 Case 结果

时间单位 ms。表中 D 是每个候选对应 ABBA 槽位的配对参照，不能把不同候选行的 D 差别解释为算法变化。速度为先逐 Case 求 D/C，再取 12 Case 均值；正的配对差表示候选更快。

| 对照 | D Mean / P50 / P90 | 候选 Mean / P50 / P90 | Case 平均 D/C | 平均配对差 D−C；Case bootstrap 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Q | 137.94 / 135.74 / 150.67 | 176.89 / 176.72 / 201.24 | **0.781×** | −38.96；[−43.39, −34.49] |
| KV | 145.92 / 137.10 / 147.85 | 274.64 / 269.04 / 293.73 | **0.531×** | −128.72；[−143.65, −109.81] |
| H | 138.12 / 137.62 / 149.80 | 253.63 / 251.63 / 273.20 | **0.545×** | −115.51；[−118.01, −112.98] |

完整边界内最长工作任务的 Mean（D→候选）分别是 Q `129.6→158.4`、KV `137.0→179.7`、H `129.7→157.6` ms；候选额外的调度/归并/recent 重组 Mean 分别约 `18.5/92.6/93.9` ms。逻辑 QK/PV FLOPs 除以**完整边界总时间**得到的描述性有效吞吐，D/Q/KV/H 分别约 `220/174/112/120` GFLOP/s；分子不含 exp、归并和输出投影 FLOPs，不能当芯片峰值或实测 DRAM 带宽。

## 条件帧单独边界与机制

另对相同 12 Case 隔离 2048 条件帧 Token 做计算诊断，不包含 5180 个其他 Memory Token、recent 重组或输出投影，也**不等于**正式全局 Attention 输出。此边界 Q/KV/H 的总时间 Case 平均速度为 `0.865×/0.824×/0.866×`；最长任务核计算为 `0.95×/0.97×/1.02×`。H 的局部核计算有约 2% 的微小优势，但总时间仍慢约 13%，完整路径慢约 45%。这直接显示局部并行收益会被四任务启动、分段统计归并及 recent 重组抵消；2% 不足以支持在线加速主张。

简化输入覆盖模型 `D(pq,pk)=pk·D_Q+pq·D_KV` 只表示逻辑读入次数：D 对 Q 和 KV 各一次；Q 对完整 K/V 约四次；KV 对 Q 约四次；H 对 Q 与 K/V 各约两次。KV/H 还产生约 `7228×256×2×4 ≈14.1 MiB` 的 K/V Packing 复制，并需要重建 4096×4096 recent score。该模型不等于实际 DRAM 流量，缓存命中、内存控制器、线程核型与 GEMM 微内核原因均 **UNKNOWN**。不能把分组 GEMM 的局部时间改善推导成完整路径改善。

3 Case 独立进程 1 ms 采样的峰值私有提交量 D/Q/KV/H 均值约 `2094/2931/2478/2895 MiB`，见 `workspace_probes.jsonl` 与图。这是预热后的进程级诊断，受加载资产、分配器保留和采样间隔影响，**不是算子工作区精确峰值**；工作区归因、DRAM/cache 计数仍 UNKNOWN。结果图：`evidence/latency_throughput_workspace.svg`，并保留 `screen_speedup.svg` 的逐 Case 速度分布。

## 数值、SMR 和边界

正式 12 Case 的 Q/KV/H 最大输出绝对差分别 `1.55e-6/2.57e-6/2.75e-6`，recent score 最大绝对差分别 `1.15e-5/1.15e-5/1.82e-5`；全部低于事前 `1e-4` 门槛。使用原 SMR 规则 `softmax(recent_score, dim=-1).mean(0)` 再取 Top-204，三候选在 12 例的保留集合与有序排名差异均 0；该诊断用 128 行分块 FP32 softmax 和 FP64 求和减少内存峰值，不是下一帧真实在线反馈重跑。最小 Dense 第 204/205 名概率间隔仅 `2.25e-8`，因此不能推断所有未测帧永不翻转。合成 7 Query/13 KV、含空 KV 段和非整齐尾部、常规及大 logits 的稳定归并检查均 PASS；真实固定 Q=4096 没有 Query 尾部。

本次可计时边界是**预投影完整 Memory Attention 到 Output**，不是 Selection 完成至 Output：Selector、完整条件帧 K Projection、V Projection、RoPE、部分 Packing、SMR 状态更新和后续在线质量没有纳入正式计时。GPU 只用于因果输入采集，未参与性能排名。P1 路径可执行；B2 未合并到此 PC 模型，故 **U50-S64-P1+B2 在线 SCMA 性能、Mate 80 排名、完整 Val30 质量与端到端收益均 UNKNOWN**。

## 失败、方法修正与后续判断

一次采集在 `goat` 压缩写入时因与 CPU 检查并行造成主机内存压力而 `MemoryError`；随后顺序重采 `goat/soapbox`，72/72 文件全部哈希回读 PASS。初始筛查还暴露 Split-Q softmax 对照不公、Windows 64 位亲和调用声明错误及线程池有时只启用 3 工作线程。原始负面/不完整证据分别保存在 `screen_pre_fix_*` 和 `screen_pre_barrier_*`，修正链见 `method_corrections.json`；**正文统计仅采用最终固定四线程的 `screen_part0..3`**。未将失败数据改写为 PASS。

CAT-01 的当前 PC 筛选结论是维持统一 Dense；Q、KV、H 在本后端均不具备进入 72 Case 性能扩展的门槛。H 的微小条件核优势及各策略可能的设备依赖仍作为后续研究线索保留，不能凭 PC 负收益永久否定其他后端。是否在未来 CAT-02 或少量真机校准中重访，需新任务授权与新的同后端对照；本轮没有启动。

## 成果索引

- `PROTOCOL.md`：性能前冻结身份、数值门槛、12 Case 选择、线程预算和扩展规则。
- `capture_replay.py`、`runtime_support/p0_smr_trace.py`、`evidence/capture_manifest.json`：72 Case 真实采集与 SHA 来源；原始张量只在私有目录。
- `bench.py`、`evidence/screen_timings.csv`、`screen_diagnostics.csv`、`screen_paired_rounds.csv`、`screen_stats.json`：正式完整 Memory 计算与统计；四个原始分片也保留。
- `validate_smr.py`、`condition_probe.py`、`edge_contract.py`、`workspace_probe.py`：独立数值、SMR、局部边界和进程内存诊断及原始证据。
- `evidence/backend_build.txt`、`screen_performance_summary.json`、`latency_throughput_workspace.svg`：后端构建、吞吐和工作区图。
- `REPRODUCE.md`：私有资产依赖、命令与限制。
