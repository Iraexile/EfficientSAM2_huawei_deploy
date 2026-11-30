# P0 验收报告：原始动态 SMR Trace（EfficientSAM2 / PC / RTX 5070 Ti Laptop）

日期：2026-11-26　执行：Kimi　状态：**五项验收条件全部满足，申请进入 P1 审核**

---

## 1. 实验设置

| 项目 | 值 |
|---|---|
| 硬件 | RTX 5070 Ti Laptop（驱动 621.24），CUDA 可用 |
| 模型 | `pc/checkpoints/sam2.1_hiera_tiny.pt`（原始权重，未改动，sha256 见 run_meta.json） |
| 视频 | bedroom 前 18 帧（`pc/golden/video18`），与 golden 基线同一份 |
| Prompt | 第 0 帧框 `[210, 350, 400, 550]`，obj_id=1，与 golden 采集完全一致 |
| 数值 | 纯 fp32，TF32 关闭，`torch.inference_mode()` |
| SMR 接入 | `init_memory_info(enable_MeP_info=True)` + `build_WB_model(...)` + `propagate_in_video_wj`，与官方 `tools/vos_inference_main.py` 同一链路 |
| 关键配置 | `disable_WB=True`（图像编码器完全走原始前向）、`Mem_Frame_Prune=False`、`num_frame_to_prune=0`、`memory_temporal_stride_for_eval=1`、`selected_layers=[]` |

三组配置（同输入、同 Prompt、同权重、同预处理）：

- **Full**：纯净参考，`propagate_in_video`，不接 SMR，作为分割质量基准。
- **Top-K**：`prune_memory + topk_mask`，`set_drop_ratio=0.95` → 每层每帧恰好保留 `int(0.05×4096)=204` token。
- **MTP**：`prune_memory`（默认累计阈值策略），`MTP_theta=0.5`，保留数量自适应。

产物目录（与历史基线隔离）：`pc/structured_memory/p0/{full,topk,mtp}/`，各含 `events.jsonl`、`masks/`（生成与消费的 bool mask）、`ma_io/`（每次记忆注意力的完整输入输出 npz）、`video_res_masks.npz`、`run_meta.json`（含 ckpt 与全部帧文件 sha256）。Trace 脚本：`pc/structured_memory/p0_smr_trace.py`（monkey-patch 插桩，未改动任何 vendor 文件）。

## 2. 验收条件逐条核对

### ① build_WB_model 已正确接入 —— 通过

- `predictor.prune_memory=True` 生效；四类模块（MemoryAttention / 四层 cross_attn）被替换为 WB_* 类。
- 证据：`events.jsonl` 中 frame 7–17 的 `ca_forward` 事件 `prune_active=true`，且仅在使用 `propagate_in_video_wj` 时出现，接入链路与官方一致。

### ② Top-K 与 MTP 参数确实生效 —— 通过

- Top-K：16 次生成事件 `kept_per_layer=[204,204,204,204]`，与 `0.05×4096` 精确一致；消费侧每层恒定保留 1020（5 帧×204）。
- MTP：保留数随帧/层自适应（frame 7 四层分别为 2868 / 6547 / 516 / 2370），符合累计阈值 θ=0.5 的行为——第 2 层注意力最集中（只留 2.5%），第 1 层最分散（留 32%）。两种策略行为明显不同，说明参数走的是各自分支。

### ③ 四层 mask 生成与消费逻辑符合源码 —— 通过

时序与源码逐行对上：

- frame 2 起 `enable_mem_prune=True`（源码：`frame_idx > start_frame_idx+1`），frame 2–17 每帧生成四层 mask（stride=1）；
- FIFO 栈每对象最长 5 项，第 6 帧末攒满；
- frame 7–17 消费：四层 `N_k=28700` → 布尔索引后 `N_k_p=9240`（Top-K），**K/V 索引选择真实发生**（这是验收红线，有直接证据）；
- 硬验证 1：`consume_f{f}_l{i}` 与 `gen_f{f-5..f-1}` 五帧 mask 按层拼接**逐位相等**（2 配置 × 11 帧 × 4 层，0 处不符）——FIFO 的生成→消费链路正确；
- 硬验证 2：K 布局为 `[0:4096]`标注帧 + `[4096:24576]`五个中间帧（被剪枝区，MTP_id_st=4096 / ed=24576，与 `num_maskmem=7, num_frame_to_prune=0` 一致）+ 尾部最近帧；`num_k_exclude_rope == num_obj_ptr_tokens` 每帧成立（对象指针 token 不参与 RoPE/剪枝，逐帧 4 个递增，如 frame 7 = 28）；
- RoPE 对剪枝后 token 按原始位置施加（`apply_rotary_enc_prune` 走 prune_mask 分支），`N_k_p` 与 `drop_ratio_log` 数值自洽（如 4096+1020+4096+28=9240）。

### ④ 保存的数据足以复现后续 Window Selection —— 通过

- 每次记忆注意力的完整输入（`curr / curr_pos / memory / memory_pos / num_obj_ptr_tokens`）与输出已按帧落盘（fp32，三组共 ~1.2 GB）；
- 生成 mask 与消费 mask 全部落盘（bool，`gen_*` 64 个、`consume_*` 每组 44 个，形状校验 20480=5×4096 全过）；
- 权重、帧文件、参数均有 sha256/JSON 记录，可精确重放（复跑同一脚本即可）。

### ⑤ 有可靠的输出与分割质量参考 —— 通过

Full 参考与两组 SMR 的逐帧 IoU：

| 帧 | 0–6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Top-K | 1.000 | .916 | .985 | .981 | .984 | .979 | .974 | .978 | .993 | .992 | .991 | .993 |
| MTP | 1.000 | .953 | .991 | .981 | .983 | .981 | .982 | .983 | .993 | .990 | .995 | .996 |

Top-K：min 0.916 / mean 0.987；MTP：min 0.953 / mean 0.990。剪枝帧（7–17）质量损失小且随后回升稳定；未剪枝帧与 Full 逐位一致（IoU=1.000）。

## 3. 值得注意的附带发现

1. **编码器零污染**：frame 1–6 的 `curr`（编码器特征）Full vs Top-K / MTP **最大绝对误差 = 0.0**（bit 级一致），证明 `disable_WB=True` 下图像编码器与 Full 参考完全等价，SMR 只改记忆路径。
2. **内核差异导致的前剪枝微漂移**：WB 代码的未剪枝分支用手写 `q@k.T` 代替原 `F.scaled_dot_product_attention`，注意力输出有 ~1e-5 量级差异，帧 2 起记忆特征漂移 ~7.8e-3，但不足以改变任何掩码（IoU 恒为 1.000）。这是原始实现的固有属性，不是接入错误；P1 做输出差异对比时应以"同内核"为对照（即与 Top-K/MTP 自身比，而不是与 Full 的 kernel 路径比）。
3. **MTP 比 Top-K 留得更多却更准**（N_k_p 11088 vs 9240，mean IoU 0.990 vs 0.987）：阈值策略按注意力分布自适应分配各层预算，给 P1 的 Hybrid selection 提供了直接的动机。
4. 掩码生成实际从 frame 2 开始（不是此前预估的 frame 3），剪枝实际从 frame 7 开始，机制时序已用事件日志钉死。

## 4. 复现方法

```powershell
# 三组 18 帧正式 trace（各 ~10s + 落盘）
powershell -ExecutionPolicy Bypass -File experiments/run_python_args.ps1 pc/structured_memory/p0_smr_trace.py --config full --max_frames 17 --outdir pc/structured_memory/p0/full
powershell -ExecutionPolicy Bypass -File experiments/run_python_args.ps1 pc/structured_memory/p0_smr_trace.py --config topk --max_frames 17 --outdir pc/structured_memory/p0/topk
powershell -ExecutionPolicy Bypass -File experiments/run_python_args.ps1 pc/structured_memory/p0_smr_trace.py --config mtp  --max_frames 17 --outdir pc/structured_memory/p0/mtp
# 分析与硬验证
powershell -ExecutionPolicy Bypass -File experiments/run_python_args.ps1 pc/structured_memory/p0_analyze.py
powershell -ExecutionPolicy Bypass -File experiments/run_python_args.ps1 pc/structured_memory/p0_verify.py
```

约束遵守情况：未改 vendor/权重/任何历史基线与 golden；未动 Mate 80 工程；未合并 PR #2；产物全部在 `pc/structured_memory/` 下独立存放；未推远程。

---

**结论：P0 通过自检，暂停于此，等待审核后进入 P1（PC Structured Window 原型）。**
