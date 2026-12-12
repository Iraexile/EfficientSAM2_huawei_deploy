# RCR-01 · Query 与 Recent Memory 的规则化计算减量

依据 [Issue #26](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/26)。实验使用已捕获的真实 P1 状态，在 PC CPU FP32 上执行。

## 结论

- **Self Query 减量的延迟收益可复现，更新误差未过筛查。** 50% 固定代表使单层完整测试边界从 37.18 降至 19.73 ms。四个状态均未满足预登记扰动条件。按特征选择代表能减少部分尾部误差，仍有单点扰动达残差输入范数的 47.63%。
- **Cross Query 的全 Recent 反馈可以保留，代表更新替换误差仍偏大。** 75% Query 加完整 SMR 时，较共享 logits 的 Dense 从 82.17 降至 76.03 ms。加权 SMR 进一步降至 68.33 ms，但 dog L1 替换了 35 个 Top-204 ID。两种反馈路径的当前输出相同，在四个状态的局部筛查均失败。
- **Recent 是随层和场景变化的有效信号。** 75% Recent 在 dog L0 通过局部筛查（P95 0.52%，最大 1.90%），在 dog L1 的 P95 达 12.33%、最大达 54.34%。完整反馈的独立 QK 与归约合计约 26 ms。75% 配置相对较强的共享 logits 基线只有 6/12 轮更快。50% 有局部速度收益，但四个状态的误差筛查均失败。
- **本轮停止单轴候选。** 保留真实样本的反例与正向延迟信号。联合配置和独立因果质量尚无进入依据，J&F 为 UNKNOWN。Mate 80 的稳态分项瓶颈为 UNKNOWN。

## 历史成果、运行身份与资产

GACP Bootstrap 核对仓库 ID `1470223827` 与固定协议源 `7cb657f255f51423e608fca3f0fa49d08f4b9202`。首次恢复为 `partial`、`stale:false`、`executable:false`，信任链 `not_independently_verified`。Issue #26 的任务与授权来自人工交接。

| 固定证据 | 与本轮决策相关的结论 |
|---|---|
| CAT-01 `7c21e3f4`、CAT-02A `983d0b77`、CAT-02A-R `b2665580` | 同输入下，分区、空间拓扑和手写多调用未形成强 Dense 对照上的稳定净收益。局部 PV 结果不能替代完整边界。 |
| KVR-01.1 `019639c7`、CAT-TIR-01 `50efd174` | PC R1 只复用条件 K 投影，六个视频平均方向均为正，报告全局均值收益 1.963%、15/18 轮正，范围有限。增量 Packing 净收益未证实。 |
| MA-PROF-01 `45e582d4` | PC 四层 QK+PV 约 429 ms，原始 MA 约 672 ms。S64 约 6–7 ms、K/V Pack 约 4–5 ms。独立 SMR 诊断在主路径之外。 |
| CFA-00 `17fcb419`、CFA-01 `d1a5e210`、CFA-02.1 `4af867ab` | 成熟 CPU Self SDPA 有正向信号。高行相似度不足以说明 Key 支持相同。CFA-02.1 修正重复 Output Projection 后，连预计算 Oracle 的 216 个配对都为负。 |
| K-01 `b1972e0c` | CPU Host 代理 41.0→64.3 ms、GPU Triton 2.345→6.009 ms。保留其测量结论，旧的 GPU 内存字节会计不进入本轮估算。 |

队友《EfficientSAM2_Query稀疏化完整实验报告.md》原始字节 SHA-256 为 `ba9ea5d4aa9234900f8d2325b02041869c80af44d1d5b3db21d984d9058f0d66`。核实旧方案使用官方提交 `8e1ad060...` 的四层 Cross、SWR 与 95% SMR 丢弃率，以 2×2 整块的特征能量选择计算 Query，旧报告提到恢复和空 Mask Guard。旧方案做过 SA-V 同状态/独立因果历史及 bike-packing 对象 1 的完整视频。SA-V 匹配预算固定 56.25% 的 J&F 96.71，高于 Guard100 的 95.79；bike-packing 的 Guard 未触发。报告中的适配器和兼容补丁指向原作者工作区，本机搜索未取得原代码、配置和私有逐帧原始结果，恢复算子细节与 SMR 实现独立复核为 MISSING。本轮新增整网格内单次矩形 Self 核，以及 P1 固定状态的 Cross/SMR 消融，未复跑 Guard。

PC 使用 P1 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59` 的真实权重与位置编码，原生 B2 `857f330d357904c57cf3583038458d156295e51d` 作为设备证据。KVR-01/01.1 捕获中选 dog F07 L0/L1、drift-straight F07 L2、soapbox F07 L3。逐一核验 39 个资产文件的大小和 SHA、Checkpoint 与三个源码哈希，并重建三帧完整四层状态。12/12 S64 Top-128 匹配捕获，各层 Cross 和最终 MA 都通过 `atol=rtol=1e-4`。原始 PC Python 启动器引用了迁移前的路径，本次使用现有同版本 3.12.16 和原站点依赖，Torch 2.11.0+cu128，CPU 4 intra-op / 1 inter-op。[输入身份](evidence/input_manifest.json)

## A · Mate 80 校准

Issue #17 为 OPEN，读取时无评论，远程分支列表无已发布 KVR-02 成果。发现本地未发布的 runner、suite、质量 CSV 和三组 bike-packing 硬件失败预检。R0/R1/R4 的原始样本各 7 行，均在 F6 结束，日志进入 F7 但没有该帧完成记录。目录标识 tail position IDs int64 预检失败。预检目录只有计划文件，质量 CSV 未能与完成的稳态计时绑定。禁止把失败项计入稳态排行。[预检样本哈希与最后一行](evidence/native_inventory.json) · [Issue #17](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/17)

已发布的 B2 设备运行使用 Mate 80、MindSpore Lite CPU FP32、四线程、原生 `-O0`。F7–F17 的 B0/B2 平均 MA 模块为 5118.66/4933.04 ms，BuildMemory 为 463.35/275.59 ms，帧 E2E 为 12317.49/12034.92 ms。BuildMemory 的局部改善稳定，帧 E2E 未过原预登记稳定净收益门。源码从 Token 变换到恢复 NCHW 统计 MA outer 区间，内部含四层 Memory 构建、图加载/Build、FeedInputs、Predict、输出提取与 FIFO 更新。各层 BuildMemory 项属于其合计，合计又属于 MA；ModelPredict 是各模型 Predict 的和，包含 MA 的 Predict，不能与 MA outer 相加。MA Predict 内的 Self/Cross/Prepare/FFN/SMR 没有互斥原始边界。沿用已有设备证据，未启动手机实验。[B2 真机固定报告](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/blob/857f330d357904c57cf3583038458d156295e51d/pc/structured_memory/phase_d_mvp03_b_online/MVP03_B_ONLINE_PERFORMANCE_REPORT.md)

## B · 先看数据，再选对照

Self 的水平相邻更新余弦中位数为 .994/.975/.998/.998，邻居替换的逐位置相对 L2 P95 分别 .397/.578/.217/.226。Cross 的同一尾部为 .918/.886/.433/.280。相邻 post-RoPE Query 比远距更相似，仍不能靠均值保证所有输出。固定代表足以检验规则减量，在 50% 再加一个低成本局部特征策略，选择 2×2 方格的两种对角线之一，最小化其余位置到代表的 Q 距离。每个保留位置索引回自身，其余位置复原更新后与各自原 residual 相加。

Current Cross 的 recent 有 4096 个 Token，位于 history 后、Pointer 前。FIFO 中被 SMR 筛过的是较老历史，当前 recent 未按其将来的 Top204 删减。条件帧按 S64 固定为 2048 个选中 Token，history 为 1020，Pointer 数由真实帧状态决定。本轮 Cross 形状为 7192，具体分解 2048+1020+4096+28。最近池的 K/V 投影与 RoPE 使用当前位置及时间状态，Pointer 保留尾部且不旋转。规则选取只取实际 recent 位置，保留原顺序，其他 KV 原样。固定输入已过 K/V Projection，减量收益只包含更新投影、矩形 QK/PV 等实计边界。

128 条固定参考 Query 的 recent 总质量中位数为 .033/.719/.221/.284。recent 内部按当前每 Query 特权排序，保留 50% Key 的质量中位数约 .993/1.000/.989/.983，这个上界需要原结果且每行可能选择不同集合，只说明信息可能集中。K 和 V 的相邻余弦较高（K .878–.970，V .824–.943），因此先测等距空间位置子集，并以真实 omitted mass 判断尾部，避免再做不规则分组。[邻近诊断](evidence/spatial.json) · [采样质量](evidence/query_recent_mass.csv)

## 数值对照与 SMR 契约

100% 保留的 Self 和 Cross 控制共 8/8 通过 `atol=rtol=1e-4`，最大输出绝对差 `2.63e-6`。S64 在压缩前从全部原始输入计算，候选消费完全相同的选中条件池。Self 固定状态对照的 S64 证据只覆盖原始输入检查，Self 候选进入完整模型后对后续 S64 与 SMR 的影响未测。本轮所有候选完整返回 4096 个残差位置，每个已计算位置只执行一次 Output Projection。

Cross 参考先计算全 KV softmax，SMR 另对 recent raw logits 的 4096 Key 轴做 softmax，再对全 4096 Query 求均值和 Top204。本轮以同输入从全部 recent K 重算 `Q_full @ K_recentᵀ`，因此 100%、Cross 75% Q 完整反馈及两档 Recent 缩减均保留原池原 ID，4/4 状态各有 204/204 集合及顺序一致，raw logits 本批次逐位一致。全模型因果状态变化仍需独立验证。

加权反馈用 `Σ_i w_i softmax(x_i) / 4096`，`w_i` 是被该 Query 代表的位置数。它等价于逐行复制代表 logits 后求均值，真实缺失行的 logits 仍存在误差。它保留合法的 4096 Key ID 候选池，输出 mass/Top204，接入需要直接传统计而非传原始全 Query logits。dog L0/L1、drift L2、soapbox L3 的集合交集数量为 201/169/203/203，顺序相同的槽位为 18/8/131/113。最坏状态的 mass 相对 L2 为 .172。原始有序 ID 在证据中，可复算。[控制及 S64 IDs](evidence/controls.json) · [SMR 结果及有序 IDs](evidence/smr.json)

下表以候选四状态中最大的 P95 和最大单点为调查依据。百分数是投影后更新误差的 L2 相对该位置原 pre-residual state L2。预登记筛查为各状态 P95≤1%、最大≤5%。它仅决定本次是否值得启动因果质量，不代替 J&F。

| 路径 | 最坏 P95 | 最大单点 | 过局部筛查 |
|---|---:|---:|---:|
| Self Q 75% | 9.34% | 38.19% | 0/4 |
| Self Q 50% 固定 | 12.13% | 81.55% | 0/4 |
| Self Q 50% 特征 | 9.35% | 47.63% | 0/4 |
| Cross Q 75%（两种反馈） | 27.06% | 71.62% | 0/4 |
| Cross Recent 75% | 12.33% | 54.34% | 1/4 |
| Cross Recent 50% | 17.33% | 51.98% | 0/4 |

误差最大 Self 点为 drift-straight L2/1457，固定减半扰动 81.55%，特征选择后仍为 47.63%。Cross Q 最坏为 dog L1/2151。Recent 75% 在 dog L1 丢失的完整 cross 概率质量中位 .143、P95 .458，最大 .931，而 dog L0 分别 .008/.022/.054。相邻 K/V 很相似时，少量高权重位置被删除仍可能重写加权和。若丢失质量为 β，保留/省略的条件均值为 μ_keep、μ_drop，则重归一化更新差是 `β W_o(μ_keep−μ_drop)`。这解释了保留比例与扰动之间没有线性保证。[全区域误差和极值索引](evidence/numerical.csv) · [逐 Query omitted mass](evidence/recent_retention.csv)

## 实测和计算会计

各状态、对照和候选均预热一次，三轮 ABBA/BAAB/ABBA。528 个原始槽位、132 轮同状态配对，四状态保持等权。Core 为成熟 FP32 SDPA 或共享 logits 的 QK/softmax/PV，完整测量从已投影输入起，含选择、Gather、Output Projection、复原、原 residual 加法、额外 Recent QK、SMR 与 Top204。原 Q/K/V Projection、上游 S64、FFN、Memory Encoder、实际 FIFO 写回与其他 E2E 步骤在边界之外。Shape 探针所有实际调用形状均分派到 PyTorch CPU Flash。此后端的块内复用见官方源。[PyTorch CPU Flash](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp) · [分派证据](evidence/dispatch.json)

| 路径 | 实际 Q×KV | 匹配 Dense 核心→候选 ms | 同后端完整边界 ms | 共享 logits 完整边界 ms | 对应胜轮 |
|---|---|---:|---:|---:|---|
| Self Q75 | 3072×4096 | 35.60→26.91 | 37.35→28.99 | — | 12/12 |
| Self Q50 固定 | 2048×4096 | 35.59→18.15 | 37.18→19.73 | — | 12/12 |
| Self Q50 特征 | 2048×4096 | 35.24→17.92 | 36.92→20.13 | — | 12/12 |
| Cross Q75 完整 SMR | 3072×7192 | 62.86→47.12 | 90.65→75.58 | 82.17→76.03 | 12/12，12/12 |
| Cross Q75 加权 SMR | 3072×7192 | 63.46→47.94 | 91.89→68.29 | 82.82→68.33 | 12/12，12/12 |
| Cross Recent 75% | 4096×6168 | 62.98→54.14 | 90.91→83.21 | 82.42→83.17 | 12/12，6/12 |
| Cross Recent 50% | 4096×5144 | 62.47→44.73 | 90.38→73.55 | 82.38→74.01 | 12/12，12/12 |

核心逻辑 FLOPs 为 `4*Nq*Nk*256`，Self 全量 17.180 GFLOPs、Q75 12.885、Q50 8.590。Cross 7192 时全量 30.165 GFLOPs、Q75 22.624、R75 25.870、R50 21.575。全 recent QK 额外 8.590 GFLOPs，Q75 加权版为 6.442。共享 logits 基线的额外 QK 为零，复用其 score 切片。R75 的含反馈计算为 34.460 GFLOPs，高于共享 logits 完整基线。实际 SDPA 的 IO 路径不同，说明 FLOPs 不能直接预测耗时。没有 padding。投影一次的核心算式是 `2*Nq'*256²`，Q50 到 0.268 GFLOPs，其他原投影省量未计。

完整反馈每候选的 Recent QK 平均约 18.8–19.1 ms，SMR 约 7.1–7.4 ms。加权估计约 14.3 ms 和 3.6–3.7 ms。R75 Gather 约 1.1–1.2 ms。50% 特征 Query 选择约 1.02 ms，固定选约 0.37 ms。独立 full recent scores 逻辑占 64 MiB FP32，75% 代表估计约 48 MiB。R75/R50 的双 KV 选择有效载荷约 12.05/10.05 MiB，从原 14.05 MiB 缓冲读取并复制，未测 DRAM 字节或算子峰值。保持原 recent 候选池的成本不能在上线估计中消失。[原始计时](evidence/timing.csv) · [完整逐配对和统计](evidence/summary.json)

## 审核停止点

固定规则路径证明了减少实际交互数可以在成熟核内取得速度，但当前样本的困难更新和 SMR 替换不支持进入因果验证。Recent 75% 在低 recent 质量个例有可追查的数值信号，完整反馈对最强基线的均值仍无净收益。若将来有新的前置低成本信号能识别这类状态，应先验证其在困难样本上的漏判和真实反馈成本，再决定是否进入 Issue 所要求的独立 F0→末帧 J&F 对照。现有快照不能给出其 1 pp 质量结论。PC 局部结果也无法诊断 Mate 80 实际分项。等待人工审核。[冻结协议](PROTOCOL.md) · [复现与测量边界](REPRODUCE.md) · [证据清单](EVIDENCE_MANIFEST.json)
