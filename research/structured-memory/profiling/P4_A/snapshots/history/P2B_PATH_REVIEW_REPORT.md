# P2-B 执行路径审查报告（v2，按审核意见修正计算口径）

日期：2026-11-26　范围：仅 w4-threshold-0.1 + Top-K Mask 一个候选　方式：真实 SMR 代码路径审查 + P0/P1/P2-A 已有实测数据

**本轮结论：目前没有足够证据支持当前 Window Pack 实现存在系统级性能收益。审查表明两条路径最终收敛到相同的连续紧凑 K/V 布局和相同的 Projection/RoPE/SDPA 计算；当前 Window Pack 实现既未减少内存操作，又使完整 K/V 长度增加约 10%～32%（逐层），从而增加 Attention 计算量。建议停止当前 Window Pack 方案的全面实现，保留全部负面数据。是否在未来以其他形式重启（如窗口内二次剪枝、与选择策略联合优化），属于开放问题，本报告不作"任何形式都不可能有收益"的断言。**

v2 修正记录（相对 v1）：
1. FLOPs 改按**完整每层 K/V 长度 N_k_p**（含强制首帧、最近帧、对象指针）计算，不再只用被剪枝历史区域的选中数。
2. Projection 维度更正为实测的 **kv_in_dim=64 → 256**（v1 误按 256 输入，多算 4 倍）。
3. 删除"SDPA 占 91%"作为动态 SMR GPU kernel 时间比例的用法：该数字是 16 张全量 ONNX 图的 **Host submit/wait 口径**，不能外推为动态 SMR 的 kernel 时间分布。目前动态 SMR 在设备端**没有** SDPA kernel 时间实测，本报告只保留理论 FLOPs 与 P2-A 已实测的 gather/pack kernel 时间。
4. 结论措辞调整为"目前没有足够证据支持"，不再使用"完全不可能有收益"。
5. 新增方向 A/B 研究可行性比较（第 4 节）。

---

## 1. 执行路径审查（5 个问题，代码证据）

审查对象：`pc/vendor/Efficient-SAM2/build_model/window_bypass.py` 的 `WB_RoPEAttention_ca.forward`（1305–1404 行），即 P0 已验证接入的真实动态 SMR 路径；Structured 路径为 P1 原型（`p1_replay_attn.py`，同一 Attention 实现对拍）。张量形状以 P0 真实 Trace（`p0/topk/ma_io/*.npz`）为准：curr 为 `[4096,1,256]`，**memory 为 `[N,1,64]`**，`k_proj/v_proj` 为 `Linear(64→256)`（`sam2/modeling/sam/transformer.py:283–285`，`kv_in_dim=64`）。

### Q1：原始 Gather 是否已经输出连续紧凑的 K/V Tensor？

**是，而且在 Projection 之前就已经是紧凑连续的。** window_bypass.py:1330–1336：

```python
k_sel = k[:,MTP_id_st:MTP_id_ed,:][:, mem_mask, :]   # bool mask 高级索引 → 新分配的连续紧凑张量
v_sel = v[:,MTP_id_st:MTP_id_ed,:][:, mem_mask, :]
k = torch.cat([k[:,:MTP_id_st,:], k_sel, k[:,MTP_id_ed:,:]], dim=1)  # 首帧 + 选中token + 最近帧/对象指针
v = torch.cat([v[:,:MTP_id_st,:], v_sel, v[:,MTP_id_ed:,:]], dim=1)
```

随后才做 `q_proj/k_proj/v_proj`（1350–1353 行）——Projection 直接作用在剪枝后的紧凑 K/V 上，不存在非紧凑 K/V 进入 Attention 的情况。

### Q2：Window Pack 是否也是输出同类连续 Tensor？

**是。** P1 原型与 P2-A 设备端 pack kernel 的输出均为连续紧凑张量/buffer，仅 token 数不同。两条路径的下游输入布局同构。

### Q3：两条路径是否使用相同的 Projection、RoPE、SDPA Kernel？

**相同。** P1 重放与原始 WB 路径共用同一 attention 数学与同权重；设备端集成也必然共用同一 GEMM/SDPA pipeline。因此"Structured 让 K/V 连续从而加速 Attention"这一假设在当前实现下没有作用对象——原始路径的 K/V 本来就是连续紧凑的。

### Q4：是否存在真正可由持久 Window-major Layout 或 Attention Kernel 消除的数据重排？

**当前实现下没有 Window Pack 独有的可消除项。**

| 内存操作 | 原始 Gather 路径 | Structured Pack 路径 | Structured 能否消除 |
|---|---|---|---|
| 选中内容读取 | 剪枝区 N_orig tokens（离散 1KB） | 剪枝区 N_struct tokens（连续段，数量更多） | 不能；P2-A 实测连续化无收益且字节更多 |
| 紧凑 K/V 输出写入 | 需要 | 需要 | 不能，且 Structured 写得更多 |
| 强制帧/对象指针拼接 | 需要 | 需要 | 不能，语义相同 |
| 每帧新记忆写入 | token 主序追加 | 持久 window-major 需额外每帧重排写入 | 反而新增成本 |

唯一理论上可省的是"紧凑复制"（索引/块表感知 Attention 直接读原始 memory），但该优化对两条路径**等价适用**，不构成 Structured 的相对收益。

### Q5：额外 Token 对完整 Memory Attention 的 SDPA FLOPs 与执行时间的影响（已按真实 N_k_p 重算）

以 **Frame 7（K07）** 为例。P0 实测：完整 N_k=28700（7 帧 ×4096 + 28 对象指针）；Top-K 每层 `N_k_p = 4096（首帧）+ 1020（剪枝区选中）+ 4096（最近帧）+ 28（对象指针）= 9240`。Structured（w4-thr0.1）只改变剪枝区选中数，固定部分 8220 不变。

每 K/V token 理论 FLOPs（Nq=4096，投影后维度 256，kv_in_dim=64）：

- k_proj+v_proj：2 × (2·64·256) = 0.066 MFLOP/token；
- SDPA（QK^T + 加权 V，跨 head 合计）：4·4096·256 = 4.19 MFLOP/token；
- **SDPA 占每 token 计算量的 98.5%**（理论口径）。

| 层 | E0 N_k_p | E0 SDPA GFLOP | E1 剪枝区 token | E1 N_k_p | E1 SDPA GFLOP | E1/E0 |
|---|---|---|---|---|---|---|
| L0 | 9240 | 38.76 | 2384 | 10604 | 44.48 | 1.148 |
| L1 | 9240 | 38.76 | 3984 | 12204 | 51.19 | 1.321 |
| L2 | 9240 | 38.76 | 2080 | 10300 | 43.20 | 1.115 |
| L3 | 9240 | 38.76 | 1984 | 10204 | 42.80 | 1.104 |
| **整帧 4 层** | — | **155.0** | — | — | **181.7** | **1.172（+17.2%）** |

k/v projection 整帧：E0 2.42 → E1 2.84 GFLOP（同为 +17% 量级）。

**执行时间影响**：SDPA 与 projection 均随 N_k_p 线性增长，因此当前 Window Pack 实现会使 Frame 7 的 Memory Attention 计算量约增加 17%（逐层 +10%～+32%），而不是 v1 误报的 2.5 倍。**绝对执行时间影响未知**：动态 SMR 的 SDPA GPU kernel 时间在 Mate 80 上尚未实测（既有 91% 统计是 Host submit/wait 口径，不代表 kernel 时间分布），本报告不作时间量化断言。方向判断不变：在两边 K/V 布局同构、共用 kernel 的前提下，E1 多做的这部分计算没有任何已实测的收益来抵消。

## 2. 最终回答：是否仍存在有证据支持的系统级性能收益路径？

**对当前 Window Pack 实现：没有足够证据支持。** 三条候选收益路径的现状：

1. **数据搬运连续化**：P2-A 等字节对照实测收益为零，自然负载下 pack kernel 净损 1.20～1.77×（该结论只针对搬运 kernel，证据充分）。
2. **Attention 连续布局加速**：审查证明原始路径 K/V 已是连续紧凑布局，两路径下游同构，当前实现下没有可加速对象。
3. **减少计算量**：方向相反——完整 N_k_p 增加约 17%（Frame 7），且增加部分 98.5% 落在 SDPA 上。

**建议停止当前 Window Pack 方案的全面实现。** 证据链完整（P0 机制 → P1 算法 → P2-A 硬件实测 → P2-B 路径审查），负面数据全部保留。同时明确边界：这不等于证明"结构化记忆在任何硬件、任何实现下都无收益"；P2-A 的访存结论也是 Maleoon 920 平台特性，不外推。

## 3. 口径与限制声明（v2 强化）

- 本报告 SDPA/projection 数字均为**理论 FLOPs（C 级）**，不是实测 kernel 时间。
- P2-A 的 gather/pack kernel 时间为 A 级实测，但只覆盖数据搬运，不覆盖 Attention。
- 动态 SMR 在 Mate 80 的逐阶段 kernel 时间分解（Selection/Projection/RoPE/SDPA）**尚不存在**；这是后续任何方向都应先补的测量。
- 旧统计"SDPA 约 91%"仅用于说明历史 Host 侧诊断执行的开销分布，不再用于推断 GPU kernel 瓶颈。

## 4. 研究方向可行性比较

### 方向 A：面向 Memory Attention 的质量约束稀疏 Token 选择

**核心问题**：在分割质量约束下，进一步压缩每层实际参与 Attention 的 K/V token 数 N_k_p（当前 Top-K 固定保留 5%，MTP 自适应但更多），收益直接作用于理论占比 98.5% 的 SDPA 项，且与硬件访问模式无关。

| 维度 | 评估 |
|---|---|
| 已有实验证据 | P0：Top-K（N_k_p=9240，IoU 0.987）、MTP（N_k_p=11088，IoU 0.990）、Full 参考齐备，证明"预算-质量"权衡已可测量；P1：逐帧 IoU、误差累积、Pareto 分析框架已跑通；P2-A/B：排除了"靠存储结构省成本"的干扰路线，使 N_k_p 成为唯一明确的优化目标 |
| 可复用资产 | P0 Trace/重放设施（四层 mask、attn score、K/V 索引、逐帧输出全落盘）；P1 闭环质量评估与 Pareto 脚本；PC Golden 数据；现成的显著性信号（各层 attention weight）可直接作为新选择策略的输入 |
| 核心技术难点 | ① 质量约束的形式化与在线检测（无标注时如何发现剪过头）；② 逐层预算分配与跨帧误差累积控制；③ 显著性估计本身的开销必须远小于省下的 SDPA；④ 跨视频/跨对象泛化，避免在单一 bedroom 视频上过拟合 |
| 潜在研究创新性 | **中—高**。与 SMR 原始 Top-K/MTP（固定比例/阈值）相比，"质量约束 + 逐层自适应预算 + 误差累积控制"有明确的问题增量；LLM 侧 KV 稀疏化（H2O/SnapKV/Quest 等）已较拥挤，但视频分割的时序记忆场景、端侧约束与分割质量闭环仍有差异化空间。需要认真做好 related work 定位 |
| 风险 | 收益上限取决于"当前 5% 预算里还有多少冗余"，可能有限；需要先做一个下界实验（oracle 选择）估计空间 |

### 方向 B：GPU 调度与 SDPA Kernel 优化

**核心问题**：直面已实测的执行器同步开销与（待实测的）SDPA kernel 本体效率。

| 维度 | 评估 |
|---|---|
| 已有实验证据 | P2-A：逐次 submit+wait 每层约 0.55 ms 纯开销（A/B 级实测），batch 提交可消除且 kernel 时间不变；timestamp 测量链已在 Mate 80 打通。SDPA kernel 本体的 fp16/tiling 收益**尚未实测**，只有理论预期 |
| 可复用资产 | raw Vulkan benchmark + timestamp 设施、HAP 桥接与回传链、P2-A shader 编写/编译流程、ncnn GPU 工程与 16 图历史基线（只读对照） |
| 核心技术难点 | ① 调度优化需改动现有 ncnn 执行器的逐层 submit_and_wait 结构，工程量大但风险低、收益确定；② SDPA kernel 优化（fp16 K/V、flash 式 tiling）需要自写或深度定制 Vulkan compute shader，Maleoon 920 缺乏公开 ISA/counter 文档，调优盲区大；③ fp16 需先过精度关；④ 收益上限受 Amdahl 定律约束，必须先补"动态 SMR 逐阶段 kernel 时间分解"才能定位真实大头 |
| 潜在研究创新性 | **低—中**。调度与 kernel 工程优化学术新意有限，更适合作为系统贡献或论文工程章节；若包装为"端侧 VOS 的 Profiling 驱动系统优化方法论"可提升完整性，但单独作为核心创新点偏弱 |
| 风险 | 技术风险集中在自写 SDPA kernel；调度部分几乎无风险 |

### 简要结论

- **研究主线建议 A**：创新空间与现有资产复用度都更好，且直接作用于已确认的成本项（N_k_p）。
- **B 的调度部分**可作为低风险的并行工程（收益已实测确认）；**B 的 SDPA kernel 部分**建议先做一个小型 fp16 SDPA 微基准再决定是否投入，避免在调优盲区里消耗过多时间。
- 无论选哪个，第一步都应补齐**动态 SMR 在 Mate 80 上的逐阶段 GPU kernel 时间分解**（P2-A 的 timestamp 设施可直接复用），把"91%"这类 Host 口径统计替换为真正的 kernel 证据。

## 5. 执行约束遵守

本轮仅修正分析文档与重算理论 FLOPs，未实施新实验，未修改原始模型、ONNX、CPU/GPU 基线，未合并 PR #2，未推送远程。新增脚本 `p2b_inspect.py`（读取 P0 形状）、`p2b_flops.py`（FLOPs 重算）位于 `pc/structured_memory/`，计算过程可复现。

完成后暂停，等待讨论。
