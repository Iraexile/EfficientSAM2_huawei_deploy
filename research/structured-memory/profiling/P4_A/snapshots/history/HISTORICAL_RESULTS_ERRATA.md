# EfficientSAM2 P0–P2-B 历史结果 Errata

日期：2026-11-27  
范围：只追加审计与更正，不覆盖原报告、原始 Trace、设备日志或历史基线。

本文件修正统计口径和过强表述。原报告中的实验数据仍保留；下列更正应与本轮 `GPU_FINE_PROFILING_VALIDATION_REPORT.md` 一起阅读。

## 1. 已独立复现、可以保留的结果

| 项目 | 本轮复核方法 | 结果 |
|---|---|---|
| P0 编码器隔离 | 重跑 `p0_verify.py`，比较未剪枝帧 Full 与 Top-K/MTP 输入 | 最大绝对差均为 0 |
| P0 Mask FIFO | 重跑消费 Mask 与此前五帧生成 Mask 的逐位比较 | Top-K/MTP 各 11 帧 × 4 层，失配均为 0 |
| P0 对象指针与 RoPE 排除长度 | 重跑 `num_k_exclude_rope` 与 `num_obj_ptr_tokens` 一致性检查 | 失配均为 0 |
| P1 同内核原始 Mask 重放 | 阅读原始重放产物与验收记录 | 原始 Mask 重放零误差结论有产物支持；Structured 改 Key 集合后的输出不要求逐位一致 |
| P1 异常样本 | 读取 `p1/closed/w4_anyhit_topk/summary.json` | Frame 14 相对 Full 的 IoU 为 0.699441，异常未被删除 |
| P2-A 正确性 | 重跑 `p2a_compare.py` | 72/72 文件存在，数值与顺序逐位一致 |
| P2-A 自然负载与调度数据 | 从 `p2a_report.txt` 的 168 个 RESULT 块重新解析 | 报告中的主要 P50、字节放大和调度计数可复现 |
| P2-B Frame 7 理论增幅 | 重跑 `p2b_flops.py` | 四层合计 +17.2%，逐层约 +10.4%～+32.1%，均为理论 FLOPs，不是实测时间 |

复核日志位于 `pc/structured_memory/gpu_fine_profile/{p0_verify_recheck,p2a_compare_recheck,p2a_parse_recheck,p2b_flops_recheck}.txt`。

## 2. 必须修正的数值或统计口径

### E1：P0 的完整 Memory 长度不是 Frame 7–17 恒定的 28700

原报告第 45 行把 Frame 7–17 的四层 `N_k` 都写成 28700。真实剪枝前空间 Memory 为 `7 × 4096 = 28672`，还要加随帧变化的对象指针：

- Frame 7：28 个对象指针，完整长度 28700。
- Frame 12：48 个对象指针，完整长度 28720。
- Frame 17：64 个对象指针，完整长度 28736。

动态 Top-K 剪枝后的完整 `N_k_p` 也不是始终 9240：Frame 7 四层为 9240，Frame 12 为 9260，Frame 17 为 9276。MTP 还随层变化。应以 `theory_table_b.csv` 和真实 Trace 为准。

### E2：P2-A 的输入布局不是原始 WB 的完整 Memory 数据类型/维度

P2-A 使用合成 `20480 × 256 fp32` Memory，每个 Token 连续读 1 KB。真实 WB 在 64 维 Memory 上完成 Token 选择，随后才用 `64→256` 的 K/V Projection 投影。因此：

- P2-A 可以说明这两个合成 256 维 Gather/Pack Shader 的相对行为。
- 它不能直接代表原始 WB 在 64 维 Memory 上的真实 Gather 字节数和执行时间。
- P1 的“理论 KV 字节”是投影后 K/V 逻辑量，也不能与 P2-A 的合成 Memory 读取量混作同一物理搬运口径。

### E3：P2-A 的“等字节只有访问粒度一个变量”不成立

Gather 与 Pack 是两个不同 Shader。即使逻辑读取字节相同，也改变了：

- Workgroup 数量与二维 Dispatch 形状。
- 每个 Workgroup 的循环次数和复制长度。
- 索引运算、输出地址计算和窗口映射。
- 读写合并方式及线程到数据的映射。

正确结论是“在两个具体 Shader 实现、若干等逻辑字节负载下，没有观察到一致方向的 Pack 优势”，不能扩大为“硬件连续访存收益恒为零”。“1 KB = 8 条 128 B cache line”也缺少 Maleoon 920 公开计数器或 ISA 证据，不应作为已证实微架构事实。

### E4：P2-A 误写了 P1 的 Selection 开销

P2-A 第 106 行写“PC P1 每层约 0.02–0.05 ms”，但 P1 原始记录是 44 次调用合计约 880–980 ms，即约 **20 ms/次**。两者相差约 400–1000 倍。该值是未优化的 NumPy/Python 原型开销，不是算法下界；也不能用错误的小数值论证系统集成成本可忽略。

### E5：0.55 ms 是诊断提交模式的 CPU 侧差值，不是已验证的生产收益

`per` 与 `batch` 的 Submit/Wait 差值来自特定微基准执行方式。Fence Wait 与 GPU 执行存在重叠，不能把所有 Wait−Kernel 差值都称为“纯开销”，也不能直接换算为完整视频流水线收益。“批量提交是无条件收益”应降为“值得在共同执行器配置下验证的调度优化假设”。

### E6：P2-A 中“16 张图 × 4 层 × 每帧”的换算没有语义依据

16 张 Memory Attention 图代表 16 种固定 Memory 长度配置，不是单帧 16 层。不得用其乘积推断逐帧同步开销或完整视频 FPS。

### E7：P1 的 IoU 不是 Ground Truth 精度

P1 的 IoU 是相对 Full Attention 输出的一致性，不是 DAVIS/YouTube-VOS 等标注上的分割精度。单一 18 帧 bedroom 视频只能证明该测试片段上的表现。“误差不累积”应限缩为“该片段未观察到持续单调下降”，不能推出长视频或多对象场景普遍稳定。Any-hit + Top-K 的 Frame 14 异常必须继续作为稳定性风险保留。

### E8：旧 90.7%/6.2% 是 Host Submit/Wait，不是 GPU Kernel 比例

旧比例来自 18 张产生完整 GPU 输出的固定形状图，含 16 张 Full Memory Attention 图和 2 张 Memory Encoder 图。它不是动态 SMR，不是完整视频流水线，也不是纯 GPU Kernel 时间。新 GPU Timestamp 结果应使用本轮独立产物，不得把旧 Host 百分比改名为 Kernel 百分比。

### E9：P2-B 的 +17.2% 不是实测 Kernel 增幅

+17.2% 是 Frame 7 四层 SDPA 理论 FLOPs 的变化。它不能替代动态 SMR 的 GPU 时间测量。P2-B v2 关于 `kv_in_dim=64→256`、完整 K/V 长度及“目前没有足够证据支持当前 Window Pack 实现”的修正可以保留。

## 3. 需要降低置信度而非简单判错的内容

1. P1 的 PC PyTorch 耗时受原型实现影响，不能据此推断“随机 Gather 在大 GPU 上便宜”的硬件根因。
2. P2-A 的 `per`/`batch` GPU 时间不是完全相同，尤其部分 Gather 组存在差异；应报告原始分布，而不是把中位数接近写成严格不变。
3. P2-B 对“没有可加速对象”的判断限于当时审查的同构紧凑 K/V 路径；若更换 Attention Kernel、布局或选择算法，需要重新审查。
4. 当前负面结论只针对已测试的 Window Pack 路线，不能外推为所有 Structured Memory、所有硬件或所有稀疏化方法都无收益。

## 4. 本轮新增证据如何接续历史结果

本轮 GPU Timestamp 已补测 Full Attention 代表图和真实动态 SMR 的有限 Cross SDPA＋输出投影 Replay。动态 Replay 没有覆盖设备端 Token Selection、QKV Projection、RoPE、FFN 或完整视频闭环，因此只能修正“动态 GPU Kernel 数据完全缺失”的状态，不能宣称完整逐阶段分解已经完成。
