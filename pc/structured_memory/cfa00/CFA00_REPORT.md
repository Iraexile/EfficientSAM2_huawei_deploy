# CFA-00 · 当前帧 Attention 的计算冗余与精度敏感性

[Issue #22](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/22) ｜ PC CPU FP32 ｜ 对象 1 ｜ 人工科研成果

## 研究结论

**保留全部交互的 Self SDPA 值得复核。** PyTorch 在本机选择了 CPU Flash Attention 算子。三个真实状态的单算子均值从 45.39 降至 38.00 ms，四层串行 MA 从 681.45 降至 653.91 ms（1.042×）。4096 个输出位置、S64 Top-128、recent raw 接口和 SMR Top-204 均保留，四层终点在冻结容差内。浮点结果存在舍入差异。本轮未从首帧重跑因果质量，长期状态和 DAVIS J/F 仍为 MISSING。

**Cross 按 Query 分块降低 score 物化规模，延迟收益 FAIL。** 512 行一块，每行仍看完整 KV，保留 recent raw。四层均值 675.15 → 691.83 ms，9 轮只有 2 轮更快。它可以作为内存压力实验证据的备选，当前测量支持保留统一 Dense。实际峰值内存和 cache/DRAM 计数未测。

**小窗口 Self 近似 FAIL。** 9×9 Window 在保持 4096 输出位置时，仍在 72/72 层状态违反冻结的离线风险门槛。空间和时间确有统计冗余，但近邻相似、较小残差、背景及低样本谱秩都不足以保证更新误差低。未据此推进近似干预或因果质量验证。

## 来源与旧实验审计

GACP recover 核对到仓库 ID `1470223827`、协议源 `7cb657f255f51423e608fca3f0fa49d08f4b9202`、四规范文件检查通过。首次独立 bootstrap 遇到 `NETWORK_UNAVAILABLE`，后续 recover 的 bootstrap 为 verified。recover 为 partial，`executable:false`，信任链 `not_independently_verified`。Issue #22 为人工定义，从 GitHub 回读正文，未作为正式事件执行。

- P1 冻结源码 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`，SCMA 的 B2 冻结证据 `857f330d357904c57cf3583038458d156295e51d`。本次回放用 P1，B2 的原生 Bank 输入路径未纳入。
- KVR-01 原始 bike-packing / drift-straight，加 KVR-01.1 的 dog / kite-surf / goat / soapbox，均来自 Val 原视频独立因果执行；每视频 F07/F08/F17、对象 1、四层。18 个帧状态、234 份输入及捕获参考文件逐一核对字节数与 SHA-256，权重和三个适配器文件哈希匹配捕获清单。S64 选择来自重新计算，72/72 层的 128 IDs 匹配真实捕获。Dense Capture 的最终 MA 最大绝对差 `1.46e-5`，Cross 输出最大绝对差 `8.59e-6`，均通过 1e-4。F07→F08 才用于时间分析。CAT-01 的独立快照没有拼接成时间序列。
- 已读 teammate《EfficientSAM2_Query稀疏化完整实验报告.md》，原文报告 2×2 Query 块、50/56.25/75/100% 预算、空 Mask Guard 与预算匹配对照。原报告确认 32 个同状态、96 次分支，SA-V 同预算固定 56.25% 的 J&F 96.71，Guard100 95.79；bike-packing 对象 1 完整轨迹 Guard 两档均未触发。适配器与配置链接指向原作者本机，源码与原始预测未独立复核，标 MISSING。新实验没有使用 Query 删除、空 Mask Guard 或事后筛选。旧报告的质量数值保留为历史证据。
- MA-PROF-01 固定 `45e582d4deda400733c8911b0212757e0fdd3b3f` 的 R0 四层实测 Self QK/PV 约 154–156 ms，Cross 约 272–275 ms。理论四层 Self 68.72、Cross 约 121.27 GFLOPs。CAT #16（`b2665580e7fbaf2daa53004fd75cf44d54e7be26`）与 #20（`50efd174c3824ca6cb337c9212e39fa95842d2ae`）的分区、增量 Packing 结果独立保留。本轮未重测它们。

## 当前帧的因果路径

```text
当前帧图像特征 + grid position
    │
    ├─ 各层 Norm1 → Q/K/V Projection → Q/K RoPE → Self → OutProj + residual
    │           （同一 64×64 网格，三套不同权重）
    ├─ Norm2 → 当前层完整 Cross Q/RoPE
    │         ├─ 64 行 × 全 post-SMR K → S64 → 128 IDs
    │         └─ 4096 行 × 选中条件帧 + 历史、recent、pointer → Cross + residual
    │              └─ recent raw [4096,4096] → recent 轴 Softmax → Query mean → Top-204 → 历史队列
    └─ Norm3 → FFN + residual → 下一层 → 最终 Norm
                                      └─ Mask decoder / Memory Encoder / Pointer → 后续帧 Memory
```

源码定位包括 `sampled_runtime.py` 的 `_pack`、`_rotate`、`_attention_output` 和 `sampled_condition_forward`，以及 vendor `sam2_base.py` 的 `_prepare_memory_conditioned_features`、`_encode_new_memory`、`_track_step`。四层沿序执行；本次实际权重构型为单头、head dim 256，尺度 1/16。当前网格位置可静态缓存 RoPE 表，当前帧内容、经过残差后的 Q/K/V 及输出随内容、历史、层权重变化。相邻帧同坐标可能不是同一目标表面；相同帧的两个层也不是同一计算。Cross 的历史/Pointer 已含时间编码影响，Pointer 尾部跳过旋转。S64 的分母覆盖完整 post-SMR K，与正式紧凑 Cross 的全 KV 分母不同。官方 P1 已共享两者的 Q Projection/RoPE 及选中 K 的投影。

## 数学机制与成本

令 `s_j=q·k_j/√d`，`p=softmax(s)`，`u=W_o∑p_jv_j+b_o`。每个 Query 行独立；行分块仍做全部 QK/PV，保持输出顺序。按 KV 分块时，每段存 `m_i=max(s)`、`l_i=∑exp(s-m_i)`、`z_i=∑exp(s-m_i)v`，归并用公共最大值 `m` 加权，输出 `∑e^(m_i-m)z_i / ∑e^(m_i-m)l_i`。Self 可在块内融合，避免在接口处暴露完整 logits；Cross 必须同时保留 recent 原始分数或逐块更新等价的 SMR 统计。后者需另验原始接口、归约顺序和 Top-204 tie。若部署 SDPA 后重算 recent QK，额外计算约 8.59 GFLOPs/层，必须计入。已知标准 FlashAttention 的贡献是 I/O 调度，逻辑交互数不变。[Dao 等，NeurIPS 2022](https://arxiv.org/abs/2205.14135)

- 对相同 K/V，逐位相同的 post-RoPE Q 可以共享 score/output 行，再恢复每个位置的 residual，同时在 SMR 均值中计入正确重数。softmax 等价还可由 score 差为行常数成立，raw recent 接口则必须保留该常数。144 个层状态的每个 post-RoPE Q 矩阵均为 4096/4096 个不同数值行，实测未找到直接复用机会。通过全 Q×Q 或 QK 才取得等价分类的方案要计入代价。
- 可考虑复用 S64 已计算的 64 行中的同序选中 Cross raw logits。必须先用全 K 完成原评分，再对保留 Key 取对应 logits，用紧凑全 KV 重做正式归一化，且避免对这 64 行重复执行正式 QK。理论上只节省 64/4096 的正式 QK（约 0.237 GFLOPs/层、约 0.78% 的正式 QK+PV），GEMM 分段、Gather 与形状舍入成本尚未测。
- 令 `ε = min_c ||δs - c||∞`，有 `ε ≤ max_j ||k_j||₂ ||δq||₂ / √d`。沿 logits 的直线路径，softmax 导数的 L1 范数等于对 `δs` 的均值绝对偏差，最多为其最大值与最小值之差的一半，故 `||δp||₁ ≤ min(2, ε)`。利用概率差的零和，`||δu||₂ ≤ ||W_o||₂ · max_j||v_j-v_*||₂ · min(2,ε)`。余弦不控制 Query 尺度，谱集中也不控制稀有查询和离散 Top-k 边界。如果逐项 score/mass 扰动约束小于相应门槛间隔的一半，集合才有保证；排序还需检查内部间隔。单层界限不能抵消后续非线性、选择翻转或将 Mask 写回 Memory 的状态变化。
- 局部窗口保留原分布质量 `α` 时，Dense 期望等于 `α μ_in+(1-α)μ_out`，重归一化局部输出误差恰为 `(1-α)||μ_out-μ_in||`，再经过输出投影。窗口最多 81 个 Key，理论 QK/PV 可减至少 98.0%，但实测省掉的是有效交互。诊断先算了 Dense 概率，只用来量化遗漏质量。Self 若连 K/V 也合并，会同时改变所有 Query 的分母和 value 加权，不能从仅替换一行 Q 的误差推论其安全性。

## 分层测量与反例

每帧层和路径固定种子抽 128 Query。近邻为同一行相邻列，远距对照固定坐标偏移；报告先逐 Case 求中位数，再跨 18 Case 取中位数。Attention 行 Gram 从抽样行的全部 K 概率计算，Top16 为平方奇异值能量占比，非完整矩阵秩。时间对照用六个视频的 F07/F08，5×5 先前位置最高余弦是离线匹配，未执行显式光流或真实位移估计。

| 路径层 | Q 余弦 近 / 远 | Attention 余弦 近 / 远 | 近邻更新相对 L2 | Attention Top16 能量 | 时间 Q 同位 → 5×5 | 时间更新误差 同位 → 5×5 |
|---|---|---|---:|---:|---|---|
| Self 0 | .884 / .333 | .979 / .868 | .095 | .987 | .949 → .953 | .126 → .110 |
| Self 1 | .862 / .096 | .935 / .561 | .172 | .919 | .944 → .948 | .199 → .170 |
| Self 2 | .944 / −.001 | .938 / .000 | .070 | .557 | .982 → .982 | .107 → .099 |
| Self 3 | .959 / −.015 | .967 / .002 | .059 | .682 | .990 → .990 | .111 → .104 |
| Cross 0 | .857 / .233 | .713 / .129 | .375 | .708 | .935 → .945 | .238 → .197 |
| Cross 1 | .801 / .200 | .294 / .000 | .285 | .438 | .883 → .933 | .202 → .143 |
| Cross 2 | .977 / .494 | .988 / .596 | .102 | .982 | .989 → .991 | .097 → .078 |
| Cross 3 | .983 / .059 | .982 / .076 | .090 | .937 | .995 → .995 | .089 → .086 |

局部 Q 余弦与更新误差的分层中位 Pearson 约 −.79 至 −.56，有预测信息但尾部差异很大。bike-packing F08 Cross L0 的 758/759 相邻行，Q 余弦 .905，Attention 余弦 .514，替换更新相对误差 1.037。相同坐标在 F07、F17 仍有 .920、1.003。Self 在 bike-packing F17 L3 的 3350/3351，余弦 .909，更新误差 1.041。晚层高余弦和高谱能量提供潜力线索，不能用跨层统一 rank 或余弦阈值解释。

Self 局部窗口 L0–L3 的保留概率质量中位水平分别为 .012/.023/.437/.312；对应逐 Case P95 误差的中位数 2.628/2.140/.549/.540。离线用 DAVIS F07 标注最近邻映射到 64×64，膨胀/腐蚀定义一格边界带，排除 void。目标内部、边界、背景各 24 个层-视频分层的 P95 中位数分别为 .983/.858/1.463。drift-straight 的目标占 74 格，L0 边界存在保留质量 .041、相对误差 2.344 的位置；soapbox 目标 48 格，背景出现 4.136 的误差。该位置属于 Dense 投影后更新/残差比最低十分位（该组最大比值 .168）。两项指标位于不同投影边界，不能相乘解释成残差扰动。它证伪“小残差或背景足以保证局部 Self 近似误差很低”这一筛选假设，无法单凭该数值推断 Mask 必然退化。场景与逐行反例见 JSON。

## 小规模正确性与配对计时

三个冻结帧 dog/F07、drift-straight/F07、soapbox/F07，单算子 L0 与真实串行四层各做 3 轮 ABBA，双方预热。同一 Torch FP32，intra-op=4、interop=1、默认 OS 调度。单算子范围为 post-projection Q/K/V 到 PV，并保留 Cross recent raw。四层计时含 S64、Q/K/V Projection、RoPE、Self、Cross、FFN 和四层 recent raw 保留，排除磁盘、Mask/Memory Encoder 与离线 Top-204。原始两份 CSV 各 72 槽位，配对是同 Case 同轮，帧与轮次不可当独立视频重复。

| 范围 | D 均值 ms | 候选均值 ms | D/候选 | 配对差中位 ms | 更快轮数 |
|---|---:|---:|---:|---:|---:|
| Self L0 SDPA | 45.39 | 38.00 | 1.194× | +6.77 | 9/9 |
| Self SDPA 四层 MA | 681.45 | 653.91 | 1.042× | +27.87 | 8/9 |
| Cross L0 512 行 | 76.25 | 81.58 | 0.935× | −4.54 | 0/9 |
| Cross 512 行四层 MA | 675.15 | 691.83 | 0.976× | −16.96 | 2/9 |

精确候选各 12 层固定状态均通过 `atol=rtol=1e-4` 数值检查，非有限值 0，S64 Top-128 ID、SMR Top-204 集合与排序 12/12 保持。Self SDPA 与 Cross Tile 最大最终 MA 绝对差分别 `4.24e-6` / `2.15e-6`，recent 最大绝对差均 `1.15e-5`；最终 MA 均未逐位相同。SMR 使用 recent 轴 4096 Key Softmax、全 4096 Query 均值，未使用 Cross 全 KV 正规化的切片概率。完整数据含逐层 recent V 校验。

按 Nk≈7228 粗算，单层完整 Cross score 约 113 MiB，Dense 的 recent slice 是视图，保留整块 score 存储。512 行中间单块 score 约 14.1 MiB，独立 recent 64 MiB，另有概率、输出和历史暂存。显式最近分数拷贝、8 次 GEMM 对及 Python 调度会增加成本。这里是张量字节数会计，不能代替进程 RSS 或硬件计数。Self 路径的 profiler 观测到 `aten::_scaled_dot_product_flash_attention_for_cpu`。仅按公开 Evidence 可以复算延迟和数值门槛，端侧吞吐仍 UNKNOWN。

## 研究停止点与复现

优先复核 Self SDPA 的独立因果质量，再决定是否做更广评估。最小下一轮可预登记 dog、bike-packing、soapbox 三个真实 Val 视频，与 Dense 各自 F0 初始化、全序列独立历史。保留逐对象逐帧 J/F、空 Mask 和恢复、持续退化区间、S64/SMR ID 翻转及 Memory/Pointer 状态哈希。当前 PC 的 4.2% 仅对应 MA 回放均值比，无法换算成应用或设备收益。Cross Tile 延迟门未过，只在内存预算明确时考虑量化真实峰值。局部 Self 方案已由遗漏质量和反例否决；若将来研究低秩更新，应验证可因果估计的分层误差、真实计算预算和少量极端状态，避免用 Dense oracle 在线选择。

详见 [协议](PROTOCOL.md)、[复现说明](REPRODUCE.md) 和 [证据清单](EVIDENCE_MANIFEST.json)。本目录仅归档代码、脱敏统计、计时和身份哈希。私有张量与原始标注留在本机。
