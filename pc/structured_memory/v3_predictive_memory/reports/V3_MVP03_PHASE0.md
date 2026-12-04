# V3-MVP03 Phase 0：机制边界与资产预检查

## 1. 执行结论

Phase 0 执行状态为 **PASS**，含义仅是必要资产存在、溯源完成且基础数学契约测试通过，不代表 H1–H6 中任何研究假设成立。

- 基准 Commit：`649f547f2fdefc78c7ea4fa730f8de99a0a8da96`。
- 分支：`research/v3-predictive-structured-memory-mvp03`。
- 共登记 1047 个文件，总大小 5,559,285,195 字节；逐文件路径、大小和 SHA-256 位于 `results/summary/phase0_asset_inventory.jsonl`。
- 资产哈希采用 8 MiB 块流式读取；NPZ 检查只读取 ZIP 内 NPY 头，没有展开 Tensor。
- 未重跑 P0/P1/P4、MVP01 或 MVP02，未修改其历史文件。

## 2. 原论文机制与本轮采用范围

### 2.1 InfiniGen

原始来源：Wonbeom Lee 等，*InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management*，arXiv:2406.19707，方法页 <https://ar5iv.labs.arxiv.org/html/2406.19707>。

原方法用校准 Query 的 SVD 得到正交变换，并同时变换 Q/K，使完整点积在数学上保持不变。其动态 KV 管理面向 LLM CPU-offload KV Cache；最小 rehearsal 使用前一层的 Attention 输入、目标层部分 Query 投影参数和 Key Cache，在目标层完整 Query 形成前推测重要 KV，以争取预取提前量。

本轮只采用“RoPE 后完整正交基＋低维特征”的数学诊断，r 固定为 32/64，不修改原模型权重，不把正交基融入 RoPE 前 Projection。项目显著性固定为：

\[
s_j=\|Q_{:,j}\|_2\|K_{:,j}\|_2.
\]

这不同于 InfiniGen 原文对变换后 Q/K 绝对值相加再按列聚合的定义，因此只能称为 InfiniGen-inspired，不是原公式复现。

### 2.2 QUEST

原始来源：Jiaming Tang 等，*Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*，arXiv:2406.10774v2，<https://arxiv.org/html/2406.10774v2>。

原方法为每个 KV Page 保存 Key 的逐维最小值 \(m_{b,j}\) 和最大值 \(M_{b,j}\)，计算：

\[
U_b(q)=\sum_j\max(q_jm_{b,j},q_jM_{b,j}),
\]

以此作为 Page 内最大点积的上界，再对 Top-K Page 执行原始 Attention。本轮把 Page 对应为条件帧内固定的 4×4 Block，并增加严格的低维残差补偿诊断。

上界成立不等于 Top-K 排名正确；Q64 均值代表向量的上界也不覆盖组内每个 Query。QUEST 原文不是视频分割质量证据，也不以 O1 Attention Mass 为目标。

### 2.3 O1 与跨帧预测

MVP01/02 的 O1 是完整 Attention probe 后的平均条件帧 Attention Mass 聚合。它需要完整注意力信息，是研究对照，不是低成本 QUEST 上界。

跨帧 T0/T1/T2 是本项目待验证假设，不是 InfiniGen 原始跨层机制。预测帧 \(t+1\) 只能使用 \(t\) 及以前的信息；目标层预测必须使用目标层自身投影参数，并记录输入在真实执行图中最晚可用位置。若只能在目标 Query 已生成后计算，提前量为零。

## 3. 实际模型路径与最小插桩点

实际运行类为 `WB_MemoryAttention` 和 `WB_RoPEAttention_ca`：

1. `WB_MemoryAttention.forward` 顺序执行四层，并传递 `layer_idx`。
2. 每层先执行 Self-Attention，再以当前层输入构造 Cross-Attention Query。
3. `WB_RoPEAttention_ca.forward` 先对历史 SMR Token 做 Gather/Concat，再执行 Q/K/V Projection、原始坐标 RoPE、QK/Softmax/PV 和 OutProj。
4. 条件帧原始 Memory 保持完整；对象指针位于尾部并排除 RoPE。

MVP02 `v3_layer_sensitivity/src/runtime.py::condition_forward` 已提供真实条件 Token Gather、紧凑 K/V 和完整 Attention，可在不修改 vendor 源码的前提下复用。固定 ID 重放必须使用该入口，不得用全长 Tensor 加 Mask 冒充压缩，也不得把 E0 冻结 Case 与 D3 Block IDs 拼接成联合证据。

## 4. 资产盘点

| 资产 | 核查结果 |
|---|---|
| 模型和 vendor | Tiny checkpoint、YAML、实际 WB/MemoryAttention/RoPE 源码均存在并记录 SHA-256 |
| bedroom18 | 18 帧 JPG 均存在；`pc/golden` 下未发现其他视频目录 |
| P0 | full/topk/mtp 原始 Mask、FIFO、Memory Attention IO 和元数据，共 180 个登记文件 |
| P1 | topk/mtp 88 个冻结 Layer IO NPZ，以及闭环结果 |
| P4 | 历史性能报告、结果表和 24 个动态 Case 状态；移动端结果不冒充本轮 PC 时间 |
| MVP01 | 原始 Importance/Selection、质量结果和实现源码 |
| MVP02 | 24 个 Attribution NPZ、闭环原始 NPZ/Events、正确性和溯源文件 |
| D3 Events | F7–F17、L0–L3 共 44 条；每层 11 条，记录 Block 数仅 128/256 |

D3 质量原值保持：Mean IoU 0.9478029343，Median IoU 0.9818430301，Min IoU 0.6947801986，`quality_gate_pass=false`。这些数值是相对 E0 的一致性，不是数据集真值精度。

## 5. 已确认缺口与后续门槛

### 5.1 D3 候选状态缺 Tensor

`D3_Protect_L0.npz` 有 227 个数组，但没有 `q_post_rope`、`k_post_rope`、`v_post_rope` 或 Block min/max Metadata。P1 冻结 Case 有 E0 状态的 pre-projection Q/K/V 和历史 Mask，但不能冒充 D3 自身状态。

后续只补采一次 D3 在线运行所需的当前 Q、原始 Memory K/V、逐层历史 Mask、对象指针计数及必要层中间状态，供 A/B/C/D 复用。大型原始文件不提交。

### 5.2 校准与评价不能跨视频泛化

当前只有 bedroom18。Phase B 将预先固定早期帧构建每层正交基与通道排序，后续帧评价；评价帧不得拟合自身基或排序。结论仅限同视频探索性验证。

### 5.3 固定 ID 重放尚未验证

Phase A 计时前必须依次验证：

1. 新一轮 D3 在线 O1 的 Block IDs、SMR Mask、CA/层输出和最终 Mask 能否复现历史 D3。
2. 注入历史固定 Block IDs 后，在相同输入和数值条件下能否复现上述在线 D3 输出。

若任一步失败，保留负结果并定位原因；固定 ID 重放耗时不得称为 D3 性能潜力。

### 5.4 Metadata 与相邻帧可用性尚未验证

必须实测同一条件帧 Memory、位置编码、RoPE 后逐层 Key 是否随推理帧改变，才能决定 Metadata 复用或失效。真实相邻帧低维 Query 和层间提前量也必须在补采后按执行顺序判断，不能预设可复用。

## 6. 基础正确性测试

8 项单元测试全部通过：

- 含正负 Query 的完整 QUEST 上界。
- 低维＋残差的完整空间上界。
- 无残差版本不保证完整空间上界的反例。
- 完整 SVD 正交变换保持点积。
- 项目联合 Q/K 显著性定义。
- 4×4 Block 与原始 Token 坐标往返。
- EMA 固定冷启动和无未来信息泄漏。
- Resident/Prefetched 不改变 Active Set。

机器可读执行检查位于 `results/correctness/phase0_validation.json`；测试日志位于 `results/correctness/phase0_unit_tests.txt`。
