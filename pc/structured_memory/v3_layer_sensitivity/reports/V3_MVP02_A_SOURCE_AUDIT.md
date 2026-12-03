# V3-MVP02 Phase A：源码、参数与正确性审计

## 结论边界

本阶段只确认实际执行结构、参数独立性、权重统计和逐层预算实现正确性。权重范数与奇异值谱仅是机制线索，不构成层功能或最终 Mask 敏感性的因果证明。Phase D 未授权、未执行；本阶段没有 Profiling 或加速结论。

## A1. 真实执行路径

实际 Predictor 为 `SAM2VideoPredictor_bypass`，Checkpoint 为 SAM2.1 Hiera Tiny。源码哈希与行号见 `results/summary/source_files.json`，完整输入哈希见 `evidence_hashes.csv`。

1. **结构相同。** `MemoryAttention` 通过 `get_clones` 深拷贝形成四层；实际四层均为 `WB_MemoryAttentionLayer`，`d_model=256`、FFN 维度 2048、Cross/Self Attention 均为单头 256 维。四层 Cross q/k/v/out 权重形状分别为 256→256、64→256、64→256、256→256。
2. **无层专用结构分支。** `layer_idx` 传递顺序层号并选择 `mem_masks[layer_idx]`；源码中没有为 L0–L3 切换网络结构的分支。
3. **参数独立。** 四层参数存储地址均独立；对四层对应的 28 组参数逐一计算 SHA-256，每组均得到 4 个不同哈希。独立参数不等于已知功能分工。
4. **Query 顺序传播。** 当前视觉特征加 `0.1*curr_pos` 后进入 L0；每层依次执行 Self-Attention、Cross-Attention residual 和 FFN，下一层 Query 来自上一层输出。
5. **原始 Memory 共享。** 同一份 detached `memory` 和 `memory_pos` 被传入四层；共享输入不表示各层投影或 Attention 输出相同。
6. **投影与位置编码。** 各层拥有独立已训练 Q/K/V/Output Projection；RoPE 配置相同，空间与时间位置编码共享。对象指针位于尾部，不参与 RoPE。
7. **SMR/FIFO 按层对应。** 每层最近帧 Attention 生成该层 SMR Mask；每对象 FIFO 保留五项，每项含四层 Mask，后续由对应层读取。`layer_idx` 是 Mask 对应关系，而非功能分支。
8. **进入 Decoder 与反馈。** L3 输出经最终 LayerNorm 后形成 `pix_feat` 并进入 SAM Mask Decoder；当前 Mask 经 Memory Encoder 影响后续帧，FIFO 更新形成另一路反馈。

因此，“L0 负责身份、L1–L3 负责修正”没有源码证据，只能作为待验证假设。

## A2. 权重统计

`results/summary/weight_summary.csv` 含四层共 52 个模块；`weight_singular_values.csv` 保存完整奇异值及累计平方能量。Effective Rank 定义为奇异值归一化分布的熵指数，能量使用奇异值平方。

Cross-Attention 的重点结果如下：

| 层 | 模块 | Frobenius | Spectral | Effective Rank | r=16 能量 | r=32 能量 | 90% 能量秩 |
|---|---|---:|---:|---:|---:|---:|---:|
| L0 | q_proj | 10.9300 | 2.8353 | 101.60 | 0.6342 | 0.9238 | 29 |
| L1 | q_proj | 12.4742 | 2.8405 | 97.19 | 0.6167 | 0.9232 | 29 |
| L2 | q_proj | 8.3838 | 2.8594 | 114.24 | 0.7398 | 0.8984 | 33 |
| L3 | q_proj | 8.5422 | 2.9452 | 111.54 | 0.7689 | 0.9052 | 31 |
| L0 | k_proj | 5.7178 | 1.7392 | 47.31 | 0.6683 | 0.9608 | 25 |
| L1 | k_proj | 6.9128 | 1.5907 | 45.50 | 0.6677 | 0.9710 | 25 |
| L2 | k_proj | 4.2827 | 1.6375 | 47.15 | 0.7978 | 0.9530 | 24 |
| L3 | k_proj | 4.4109 | 1.7182 | 45.15 | 0.8509 | 0.9576 | 21 |
| L0 | v_proj | 3.5289 | 0.9541 | 52.06 | 0.6925 | 0.9072 | 32 |
| L1 | v_proj | 3.3450 | 1.1662 | 46.13 | 0.8308 | 0.9598 | 21 |
| L2 | v_proj | 3.9413 | 1.3214 | 46.76 | 0.7913 | 0.9602 | 24 |
| L3 | v_proj | 3.5989 | 1.2086 | 44.26 | 0.8693 | 0.9635 | 19 |
| L0 | out_proj | 6.8998 | 1.5133 | 109.27 | 0.5759 | 0.8778 | 35 |
| L1 | out_proj | 6.4595 | 1.7748 | 109.04 | 0.7142 | 0.9227 | 29 |
| L2 | out_proj | 7.2179 | 2.0151 | 100.81 | 0.7521 | 0.9467 | 25 |
| L3 | out_proj | 7.2805 | 2.4693 | 98.34 | 0.8602 | 0.9528 | 20 |

L0 的 q_proj 范数不是四层最大，k/v_proj 的谱指标也未形成单调层序；L0 out_proj 的 Spectral Norm 最小，但低秩能量保留也最低。仅凭这些权重指标不能解释 MVP01 的局部 Attention 误差，更不能推断 Mask 因果敏感性。Self-Attention、FFN、LayerNorm 的完整结果保留在 CSV 中。

## A3. 逐层预算与正确性

新接口为 `condition_block_budget=[B0,B1,B2,B3]`，实现位于 `src/runtime.py`。256 层直接调用原始 forward，不执行 Oracle probe；非全量层使用候选自身当前 q/k/v 做 O1/O2 全 Attention probe，然后在 Projection 前真实 Gather，并执行原始坐标 RoPE、紧凑 Attention 与最近帧 Score 提取。MVP01 的 128 硬编码不再存在。

### 全量控制

Top-K E0 `[256,256,256,256]` 18 帧控制通过：

- 最终 Mask 与 P0 逐位一致；
- 64 项生成 FIFO 逐位一致；
- 44 项消费 FIFO 逐位一致；
- 44 个事件全部走原始路径；
- 条件 Memory 前后 16-bit 原始值 SHA-256 均为 `966a7860fdce213fade63fb06ccefb5dfd82439d9db472b7e700fb6371ef8e94`。

### 四个冻结 F7 Case

使用 `[128,192,160,256]` 分别重放 Top-K F7 L0–L3。紧凑历史区通过 `consume_f007_o0_l{layer}.npy` 的 `5×4096` 映射验证，四层均为每历史帧 204 Token，总计 1020，与 `status.json::mask_kept` 一致。

| 层 | Budget | 实际 Nk | 预期 Nk | 减少 Token | 有限输出 | 全量参考逐位一致 |
|---|---:|---:|---:|---:|---|---|
| L0 | 128 | 7192 | 7192 | 2048 | 是 | 不适用 |
| L1 | 192 | 8216 | 8216 | 1024 | 是 | 不适用 |
| L2 | 160 | 7704 | 7704 | 1536 | 是 | 不适用 |
| L3 | 256 | 9240 | 9240 | 0 | 是 | 是 |

### 在线混合预算

Top-K O1 仅在 F7 使用 `[128,192,160,256]`。四层的实际 Nk 同样为 7192、8216、7704、9240，输出均有限；L0–L2 各执行一次候选状态全 Attention probe，L3 为零次。L3 原始 forward 在同一调用内即时重算逐位一致，输出记录也逐位一致。

结构化结果位于：

- `results/correctness/phase_a_full_control.json`
- `results/correctness/phase_a_frozen_budget_checks.json`
- `results/correctness/phase_a_online_budget_check.json`
- `validation_summary.json`

这些检查证明实现与冻结参考的一致性，不证明任何非全量配置的视频质量可接受。
