# MA-PROF-01：Memory Attention 细粒度瓶颈重审

任务：Issue #21。状态：**PC 缺口补测 COMPLETE；跨后端结论 PARTIAL，等待科研审核**。本成果没有启动新算法、CAT-02B/03、KVR 联合或全量质量实验。

## 1. 核心结论

1. **当前 PC R0 的主要瓶颈是完整 Query 的 Attention 核心，不是 S64 Selector 或 Gather/Pack。** 三视频四层 Cross formal 为 309.648–313.140 ms／帧，Self 为 209.307–211.668 ms，FFN 为 87.137–89.013 ms，Prepare 为 58.740–61.862 ms。
2. **QK＋PV 是最大细粒度项。** Self QK＋PV 约 154.1–155.8 ms，Cross QK＋PV 约 271.7–274.7 ms；两者合计约 429 ms，占未插桩 R0 帧耗时约 63.8%。Self／Cross 的描述性有效 GEMM 吞吐都约 440–446 GFLOP/s，说明两类大 GEMM 在当前后端呈现一致的高吞吐；这不是硬件峰值利用率或 compute-bound 证明。
3. **Softmax 和 recent 反馈不是零成本。** 四层 Self＋Cross Softmax 合计约 51.3–51.6 ms。独立 recent Softmax＋Query mean＋Top-204 为 37.5–38.0 ms，其中 Softmax 约 28.3–28.5 ms；该诊断不加入 R0 主耗时。
4. **继续把条件 Pack／S64 当作默认主优化方向，缺乏收益上限支持。** S64 子项合计约 6–7 ms／帧，K Pack＋V Pack 约 4.2–5.1 ms。Prepare 完整消除的会计上限也只有 8.7%–9.2%，实际候选不可能达到完全消除。
5. **Mate 80 是否由同样算子主导仍 UNKNOWN。** 历史手机 MA 完整模块约 5.1 s／帧，但包含 Token 化、图 Build、Predict、FIFO 和布局转换，不能与 PC 0.67 s 直接比较或套用 PC 百分比。在获得同边界原生 Trace 前，不应据此授权特定手机 Kernel 路线。

## 2. 固定实验与正确性

- 真实 R0 / U50-S64-P1，无跨帧缓存；dog、bike-packing、drift-straight，F7–F17，四层。
- 每视频 3 轮，同进程预构建模型，P/I、I/P、P/I 交错；P 为原始 R0，I 为插桩 R0。
- 全部 198 条帧记录、396 条逐层分项、396 条 recent 诊断保留。没有按延迟筛样。
- dog F7 预检 26 项全部 PASS；原始与插桩 R0 的四层 Block IDs、Block scores、紧凑 K/V、Cross 输出、recent scores、最终输出均逐字节一致。与采集参考最终输出最大绝对差 `7.6592e-6`，相对 L2 `9.8525e-7`，无容差违规。
- 实际 Q=4096、d=256，紧凑 KV 随 Pointer 尾部从 7192 增至 7228；全部 132 个输入事件的 Shape 审计通过。Replay 是固定真实输入诊断，不是新因果质量实验。

## 3. 未插桩 R0 基线与插桩开销

单位 ms／帧，n=33／行。

| 视频 | 模式 | Mean | P50 | P90 | SD | Min–Max |
|---|---|---:|---:|---:|---:|---:|
| bike-packing | 原始 R0 | 672.093 | 662.852 | 697.383 | 18.529 | 649.552–709.595 |
| bike-packing | 插桩 R0 | 688.220 | 676.696 | 717.341 | 26.113 | 655.871–767.038 |
| dog | 原始 R0 | 673.558 | 670.382 | 709.221 | 22.381 | 646.940–735.486 |
| dog | 插桩 R0 | 690.417 | 688.930 | 712.369 | 16.193 | 658.580–733.526 |
| drift-straight | 原始 R0 | 670.640 | 670.212 | 687.190 | 14.235 | 648.749–701.031 |
| drift-straight | 插桩 R0 | 683.714 | 678.581 | 708.699 | 17.737 | 655.289–728.434 |

9 个同轮配对插桩增量全部为正，范围 **+0.540% 至 +4.548%**。因此占比和分项使用插桩样本，实际基线使用原始 R0；不能把插桩绝对耗时冒充无插桩生产延迟。逐轮原始配对见 `results/instrumentation_paired_rounds.csv`。

## 4. 四层非嵌套主构成

每行是每帧四层合计，单位 ms；占比分母为该视频插桩四层 `layer_total` 均值，不是 E2E。

| 视频 | 外区间 | Mean | P50 | P90 | 四层占比 |
|---|---|---:|---:|---:|---:|
| dog | Self | 211.668 | 209.676 | 218.444 | 30.97% |
| dog | Prepare | 58.740 | 59.151 | 64.245 | 8.59% |
| dog | Cross formal | 313.140 | 311.456 | 323.145 | 45.82% |
| dog | FFN | 89.013 | 88.571 | 92.919 | 13.02% |
| bike-packing | Self | 211.109 | 209.485 | 221.508 | 30.94% |
| bike-packing | Prepare | 61.862 | 60.273 | 69.821 | 9.07% |
| bike-packing | Cross formal | 311.908 | 310.368 | 322.010 | 45.72% |
| bike-packing | FFN | 87.324 | 86.914 | 91.026 | 12.80% |
| drift-straight | Self | 209.307 | 209.019 | 213.774 | 30.87% |
| drift-straight | Prepare | 61.338 | 61.253 | 67.756 | 9.05% |
| drift-straight | Cross formal | 309.648 | 309.092 | 322.484 | 45.67% |
| drift-straight | FFN | 87.137 | 87.090 | 89.685 | 12.85% |

外层区间覆盖率分别为 dog 98.402%、bike-packing 98.519%、drift-straight 98.432%；未覆盖残差均值 2.728／2.519／2.654 ms／帧。残差保留，没有再分配给某个算子。输入位置变换和最终 Norm 另列于 CSV，不塞入四层分母。

![四层非嵌套构成](figures/four_layer_coarse_breakdown.png)

## 5. Attention 核心细粒度结果

单位 ms／帧，四层合计。

| 子项 | dog Mean | bike Mean | drift Mean | dog 四层占比 |
|---|---:|---:|---:|---:|
| Self QK | 80.901 | 81.030 | 80.224 | 11.84% |
| Self Softmax | 19.923 | 19.492 | 19.815 | 2.91% |
| Self PV | 74.930 | 74.216 | 73.860 | 10.96% |
| Cross QK | 143.036 | 142.296 | 141.965 | 20.93% |
| Cross Softmax | 32.082 | 32.053 | 31.477 | 4.69% |
| Cross PV | 131.660 | 130.805 | 129.720 | 19.26% |

![Attention 核心分项](figures/attention_core_breakdown.png)

Self 每层 Score 为 64 MiB；Cross 在平均 KV=7211.636 时 Score 约 112.682 MiB，recent raw-score 切片对应 64 MiB。逻辑 QK＋PV FLOPs 为 Self 四层 68.719 GFLOPs、Cross 四层约 120.991 GFLOPs；用各自实测 QK＋PV 时间计算，Self／Cross 有效吞吐均约 440–446 GFLOP/s。该一致性与 CAT-01 的 Dense 强基线共同说明：**在没有新硬件证据时，继续增加分组、调度和归并开销并不自然产生收益。** 但 cache／DRAM 计数未取得，不能进一步宣称已证明带宽或计算瓶颈。

## 6. Prepare、Selector、Pack 与 FFN

dog 的代表性四层均值（其他视频完整值见 CSV）：

| 子项 | Mean ms | 解释 |
|---|---:|---|
| 完整 K RoPE | 17.080 | Prepare 最大单项 |
| 动态 K/V Gather | 5.960 | 包含历史切片及尾部拼接 |
| S64 QK | 4.421 | Selector 最大单项 |
| S64 其余选择、归约、Top-128、ID 转换 | 约 2.2 | 总计仍是小项 |
| K Pack＋V Pack | 4.201 | 不含其他 Prepare 工作 |
| Q Projection＋Q RoPE | 10.073 | 完整 4096 Query |
| V Projection | 4.396 | 选中条件 V 与动态 V |
| FFN Linear1＋Linear2 | 78.300 | FFN 的主要成本 |

Prepare 外区间 58.740 ms，不能用独立子项中位数相加替代；上表只用于定位内部结构。结果不支持把 Pack 或 S64 作为当前最大瓶颈。K RoPE 比 Pack 更值得机制检查，但其完全消除收益仍受 Prepare 总上限约束。

## 7. recent SMR 独立边际诊断

单位 ms／帧，四层合计；**不计入上述 R0 主路径**。

| 视频 | Softmax Mean | Query mean | Top-204 | 实际外区间 Total |
|---|---:|---:|---:|---:|
| dog | 28.489 | 9.058 | 0.366 | 38.034 |
| bike-packing | 28.237 | 8.911 | 0.338 | 37.613 |
| drift-straight | 28.253 | 8.918 | 0.240 | 37.530 |

recent raw scores 已在正式 Cross QK 中生成，本 Replay 没有重复 recent QK。这里的语义是 recent-only Softmax、沿完整 4096 Query 求均值、Top-204；不是完整下一帧反馈。Top-204 本身很小，Softmax 是主要边际项。任何融合 Attention 候选若不能保留 recent raw scores，必须将重建成本计入完整对照。

## 8. 收益上限而非实测加速

以未插桩 R0 帧均值为分母：

| 外区间／诊断 | 完全消除的帧延迟降低上限 | 削减该区间 50% 的帧收益 |
|---|---:|---:|
| Cross formal | 46.17%–46.49% | 23.09%–23.25% |
| Self | 31.21%–31.43% | 15.61%–15.71% |
| FFN | 12.99%–13.22% | 6.50%–6.61% |
| Prepare | 8.72%–9.20% | 4.36%–4.60% |
| recent 独立边际路径 | 5.60%–5.65% | 2.80%–2.82% |

更现实的例子：Cross 仅降低 25%，对应整帧约 11.5%–11.6% 的会计收益，仍未扣除调度、recent 保持、内存和跨图成本。完整表 `results/amdahl_upper_bounds.csv` 不是优化结果，也不代表这些削减比例已经可行。

## 9. 跨后端判断

- **Mate 80：**历史 B0 的 BuildMemory／MA 模块／ModelPredict／帧 Wall 分别为 463.346／5118.663／7695.435／12317.494 ms。B2 的 Build 改善没有转化为可辨识 E2E 净收益。这与本轮“局部小项不能替代完整路径”一致，但手机缺 Self／Cross／FFN 同边界 Trace。
- **PC CAT-01：**12 Case 的 Q/KV/H 分组均慢于 Dense；本轮进一步显示主成本在 QK／PV，而非可用小 Pack 优化覆盖的部分。
- **GPU CAT-02A-R：**Dense post-projection 单层总 Wall 中位 3.892–4.761 ms，自定义 flat 5.554–7.223 ms；不含完整 MA。本轮没有新增 GPU 测量，也不据此推断手机方向。
- **质量：**本轮未重复 DAVIS 或短视频质量评价，既有 Phase C.2 结论不变。任何后续实现若改变正式数值路径，必须重新通过相应数值与质量门。

## 10. 最值得验证的三个问题

### Q1（手机研究前置）：Mate 80 的完整 MA 成本是否也由 Self／Cross QK、Softmax、PV 主导？

- **机制假设：**PC 的大 Attention 排名可能成立，但手机图 Build、布局转换和最近帧处理可能改变排名。
- **最小实验：**复用现有 B0 原生图和 dog-agility F7–F17，增加低开销、非嵌套的 Self／Prepare／Cross／FFN 外区间；先单视频 3 轮，排序稳定即停。保持模型、SMR、B2 开关和正式输入不变。
- **强基线／控制：**原始 B0 同进程交错；报告插桩开销、覆盖率、残差、温度和全部原始样本。
- **收益上限：**用手机实测分项计算，不移植 PC 百分比。
- **正确性门：**插桩前后输出和 ID 等价；任何失败停止性能解释。
- **停止条件：**无法取得可靠原生边界则保留 UNKNOWN；不为填表转向 PC 推断或大规模重测。

### Q2：Self Attention 能否在不改变数学语义的情况下减少 full-score QK／Softmax／PV 成本？

- **实测瓶颈：**Self 外区间约 211 ms，其中 QK＋Softmax＋PV 约 175 ms／帧。
- **机制假设：**Self 没有 recent raw-score 消费者，是比 Cross 更干净的融合／分块实现验证对象；但当前 Dense GEMM 已有高吞吐，融合不必然更快。
- **强基线：**原始完整 Self Dense，包括全部 Projection、RoPE、残差和 recent-free 输出；不只比较一个 Kernel。
- **控制与正确性：**相同真实四层输入、FP32、线程数、ABBA；严格数值门、后续 Block IDs、最终 MA 输出不变，集成后再做既有因果质量门。
- **收益上限：**Self 完全消除仅约 31.3%；以实际完整 Self 净收益报告，不用局部 Kernel 加速替代。
- **停止条件：**数值失败，或局部收益被 Score 物化／调度／拷贝抵消且无稳定四层净收益，即停止该实现路线。

### Q3：Cross 能否在保留 recent raw-score 契约的同时降低 QK／Softmax／PV 成本？

- **实测瓶颈：**Cross formal 约 310–313 ms，QK＋PV 约 272–275 ms，Softmax 约 32 ms。
- **机制假设：**减少完整 Score 的额外读写或提高大 GEMM 数据流效率可能有收益；但 recent raw scores 必须保留，使通用不输出 Score 的融合核不能直接满足语义。
- **强基线：**当前 Dense QK＋全 KV Softmax＋PV＋Output Projection＋recent raw slice，含所有必要 recent 工作和内存代价。
- **控制与正确性：**真实动态 IDs、全部 4096 Q、原始位置、recent scores、Top-204 集合及顺序、Cross 输出和后续 SMR 全部通过既有门；不得用近似 Softmax 替代。
- **收益上限：**Cross 完全消除约 46.4%；25% 真实削减才对应约 11.6% 帧会计收益。
- **停止条件：**recent 重建／暴露抵消局部收益，或没有可重复完整路径净收益，即停止，不扩展为多代 Kernel 搜索。

**研究顺序建议：先 Q1 明确手机真实瓶颈，再按手机结果选择 Q2 或 Q3。** FFN 是第二梯队大项；Prepare、Pack、S64 和连通性不再默认占据最高优先级。缓存仍可作为内存／跨帧复用问题研究，但不能在没有完整净收益时称为当前 SCMA 主瓶颈解法。

## 11. 限制与证据

- 仅三个固定视频、F7–F17、PC CPU FP32 四线程；不是 Val30 统计推断或 Mate 80 排名。
- PC 使用历史 mask 的 Replay，不声称新因果质量结果。
- 进程 RSS／高水位受模型、资产和分配器影响，不是算子精确内存；cache／DRAM／GPU occupancy 为 UNKNOWN。
- 原始证据：`results/frame_timings.csv`、`layer_component_timings.csv`、`recent_marginal_timings.csv`、`correctness.csv`、`shape_audit.json`。
- 统计与机制：`results/component_statistics.csv`、`instrumentation_paired_rounds.csv`、`amdahl_upper_bounds.csv`、`mechanism_accounting.json`。
- 历史边界：`HISTORICAL_EVIDENCE_INDEX.md`；执行图：`EXECUTION_GRAPH.md`；复现：`REPRODUCTION.md`。
