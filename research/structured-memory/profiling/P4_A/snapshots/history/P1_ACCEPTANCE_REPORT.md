# P1 验收报告：PC Structured Window 原型（EfficientSAM2 动态 SMR）

日期：2026-11-26　执行：Kimi　平台：PC / RTX 5070 Ti Laptop（纯 PyTorch，未触碰 Mate 80 与 NPU）

状态：**P1-A / P1-B / P1-C 全部完成，9 条验收要求逐条核对见第 5 节。暂停等待审核。**

---

## 0. 一句话结论

Structured Window Selection 在真实 EfficientSAM2 动态 SMR 上**能保持分割质量**（最佳候选 18 帧闭环 mean IoU 0.990、min 0.974 vs Full），推荐上 Mate 80 验证的候选是 **w4-threshold-0.1**（两种 mask 源都稳定）和 **w4/w8-anyhit + MTP**；代价是读取字节数为原始 SMR 的 2.3～3.8 倍，换来的是**连续块状访问**——这个交换是否划算必须在目标硬件上实测，PC GPU 上的耗时结论不外推。

## 1. 实验设置

- 数据：P0 保存的 18 帧 ×3 配置 Trace（Full / Top-K SMR / MTP SMR），本次新增产物全部在 `pc/structured_memory/p1/`，P0 数据未动。
- 结构化定义：每个记忆帧的 4096 个空间 token 按 64×64 光栅序分组成 w×w token 的窗口（w=4/8/16 → 256/64/16 个窗口/帧）；Window Selection 把 token 级 bool mask 映射成窗口级 bool mask，再展开回 token ID（升序 = 原始记忆顺序）；标注帧（前 4096）、最近帧、对象指针 token 不在剪枝区，天然保留。
- 对拍方式：从原始 SMR 运行中补采逐层 q/k/v/out（`p1/layer_io/`，1.9 GB），用**同一个 WB_RoPEAttention_ca 模块**离线重放——同权重、同代码路径、同 kernel，唯一变量是 key 集合。
- 闭环方式：monkey-patch 四层 `cross_attn_image.forward`，把被消费的 mask 原地替换为结构化扩展 mask，其余全部走原始代码（vendor 零改动）。
- 参数区分：原始 mask 生成策略（Top-K / MTP）与 Window 选择策略（Any-hit / Threshold / Top-K / Hybrid）是独立两个变量，所有实验按 2×N 交叉执行。

## 2. P1-A：8×8 Any-hit 最小原型

映射正确性 27/27 通过（`p1a_validate.py`）：

- token→window 映射逐点验证（光栅序、窗口大小均匀 64 token、窗口 ID 范围 0–63）；
- 展开的 token ID 严格升序（= 原始记忆顺序，RoPE 位置映射即恒等映射）；
- Any-hit recall 恒为 1.0（按构造，凡含选中 token 的窗口全选）；
- 读取量恒为整窗口倍数；逐层逐帧产物落盘（`p1/p1a_*.npz`）。

同内核重放（`replay_w8_anyhit.json`，88 个 frame×layer×src 样本）：

- **原 mask 重放与保存输出逐位一致（max diff = 0.00e+00）**——证明重放管线、RoPE、对象指针处理完全正确；
- Structured（8×8 Any-hit）vs 原始 SMR：relL2 mean 0.081 / max 0.189，cos ≈ 0.989。改变 key 集合确实改变了输出，量级可控。

## 3. P1-B：参数扫描（54 组合 × 2 mask 源，mask 级统计 + 代表重放）

mask 级统计全表：`p1/p1b_stats.csv`。核心现象：

| 观察 | 数据 |
|---|---|
| Top-K SMR 的选中 token 空间极分散 | 204 token/帧散落在 49/64 个 8×8 窗口 → Any-hit 冗余 7.2×（w8）/ 3.8×（w4） |
| MTP 的选中 token 更聚集 | Any-hit 冗余 3.8×（w8）/ 2.8×（w4） |
| 窗口越小冗余越低 | w4 < w8 < w16 对所有模式成立 |
| Threshold 0.1 是甜点区 | w4-t0.1：topk 源 recall 0.92 / 冗余 2.5×；mtp 源 recall 0.96 / 冗余 2.4× |
| w16 基本淘汰 | 冗余 5–11×，Top-K 窗口数 ≥16 时退化为整帧 |

代表配置同内核重放（88 样本/配置，全部 det=0）：

| 配置 | relL2 mean | relL2 max | 注意力耗时 原/结构化（PC，参考） |
|---|---|---|---|
| w4-anyhit | 0.053 | 0.098 | 5.49 / 7.62 ms |
| w4-threshold-0.1 | **0.041** | 0.071 | 5.40 / 7.09 ms |
| w8-anyhit | 0.081 | 0.189 | 6.35 / 9.22 ms |
| w8-topk32 | 0.079 | 0.177 | 5.53 / 8.05 ms |

注意：threshold-0.1 虽然 recall<1，注意力输出差异反而最小——它丢掉的主要是低注意力密度窗口里的零散 token，对输出影响小。

## 4. P1-C：18 帧闭环质量对照（3 候选 × 2 mask 源）

IoU vs Full（P0 参考：原 Top-K = 0.987/0.916，原 MTP = 0.990/0.953，mean/min）：

| 候选 | mask 源 | 读取 token/次 | 理论 KV 字节/次 | IoU mean | IoU min | 最差帧 |
|---|---|---|---|---|---|---|
| w4-threshold-0.1 | topk | 2333 | 4.78 MB | **0.9902** | **0.9736** | f7 (0.974) |
| w4-threshold-0.1 | mtp | 5594 | 11.46 MB | 0.9912 | 0.9649 | f7 (0.965) |
| w4-anyhit | mtp | 7204 | 14.75 MB | 0.9917 | 0.9620 | f7 (0.962) |
| w8-anyhit | mtp | 12625 | 25.86 MB | **0.9944** | 0.9691 | f7 (0.969) |
| w4-anyhit | topk | 2815 | 5.76 MB | 0.9743 | ⚠ 0.6994 | f14 (0.699) |
| w8-anyhit | topk | 4911 | 10.06 MB | 0.9757 | ⚠ 0.7004 | f14 (0.700) |

逐帧误差累积：除上述 f14 外所有候选在所有帧 IoU ≥ 0.96，无单调漂移，误差不累积（f14 后一帧即恢复到 0.985+）。

**稳定性红旗**：Any-hit 作用在 **Top-K mask 源**上时，frame 14 出现单帧分割失败（IoU 0.70，次帧自愈）。Threshold-0.1 同一 mask 源无此现象；MTP 源所有候选均无此现象。解释：Any-hit 把 Top-K 的稀疏选中点全部膨胀成整块，frame 14 附近引入的额外上下文恰好干扰了 mask 生成反馈回路；而 threshold 只保留高密度窗口，反而更干净。**结论：Any-hit 不适合搭配 Top-K mask 源；推荐组合是 MTP+Any-hit 或任意源+Threshold-0.1。**

Selection/Pack 开销：结构化选择（NumPy 实现，含 GPU↔CPU 搬运）44 次调用共 880–980 ms ≈ **20 ms/次**——这是未优化的 Python 原型开销，不是算法下限（可向量化/下沉到 kernel）；仅作量级记录。

Pareto 图：`p1/pareto.png`（A：54 组合 recall–冗余；B：闭环候选与 P0 参考）。

## 5. 验收要求逐条核对

| # | 要求 | 结果 |
|---|---|---|
| 1 | 四层 Window 选择及 Token 映射正确 | ✅ 27/27 检查；两种 mask 源 ×4 层 ×11 帧 |
| 2 | RoPE 与对象指针语义正确 | ✅ 原 mask 重放 max diff = 0.00e+00（88/88 样本，4 配置复测同为 0）；结构化走同一 `apply_rotary_enc_prune` 机制，指针区不参与剪枝 |
| 3 | Top-K 与 MTP 两种原始 mask 都测 | ✅ 统计 54×2、重放 4×2、闭环 3×2 |
| 4 | 与对应原始 SMR 同内核比较 | ✅ 同一 WB 模块离线重放，唯一变量是 key 集合 |
| 5 | Selection/Pack 开销 | ✅ 已记录：Python 原型 ~20 ms/次（44 次 880–980 ms） |
| 6 | 理论搬运量与真实硬件计数器区分 | ✅ 报告中全部为**理论字节**（token×2×256×4B）与 PC 墙钟参考值，未使用也未冒充硬件计数器 |
| 7 | 候选完成 18 帧闭环 | ✅ 6 组闭环，逐帧 IoU 落盘（`p1/closed/*/summary.json`） |
| 8 | Pareto 分析 | ✅ `p1/pareto.png` + `p1b_stats.csv`（54 组合）+ 闭环表 |
| 9 | PC 结论不外推 Mate 80 | ✅ 明确声明：PC 上结构化注意力比原始 SMR **更慢**（7–9 ms vs 5.4–6.4 ms），因为大 GPU 的随机 gather 很便宜；结构化的收益假设是"连续块访问对端侧带宽/缓存友好"，必须在 Mate 80 上实测才能下结论 |

## 6. 给 P2（Mate 80）的候选清单

按优先级：

1. **w4-threshold-0.1（Top-K mask 源）**：2.3× 字节、闭环质量超过原始 Top-K（min 0.974 vs 0.916），最便宜的稳定候选；
2. **w4-threshold-0.1（MTP mask 源）**：11.5 MB/次、质量接近 MTP 原版；
3. **w8-anyhit（MTP mask 源）**：质量最高（mean 0.9944）但字节最多（25.9 MB/次），作为"质量上限"参照。

不建议：Any-hit + Top-K mask 源（f14 单帧失败）。

## 7. 产物清单

```
pc/structured_memory/p1/
  layer_io/{topk,mtp}/     逐层 q/k/v/out + 消费 mask（88 文件，1.9 GB）
  closed/<tag>/            6 组闭环：video_res_masks.npz + summary.json
  p1a_*.npz                P1-A 结构化 mask 与 token ID 产物
  p1b_stats.csv            54 组合 mask 级统计
  replay_*.json            4 配置同内核重放明细（各 88 样本）
  pareto.png / pareto_summary.json
pc/structured_memory/
  p1_window_lib.py  p1a_validate.py  p1_capture_layer_io.py
  p1_replay_attn.py  p1b_stats.py  p1_closed_loop.py  p1_pareto.py
```

约束遵守：P0 Trace 与 golden/权重/ONNX/历史基线未动；vendor 零修改；未碰 Mate 80 工程与 PR #2；未推远程。

---

**P1 完成，暂停等待审核。**
