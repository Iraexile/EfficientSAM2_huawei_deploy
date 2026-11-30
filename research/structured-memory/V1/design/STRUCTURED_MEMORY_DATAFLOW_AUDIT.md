# Structured Memory 数据流审计（2026-11-26）

## 仓库与 PR #2 状态（只读）

本地分支 `experiments/offline-hardware-probes` 位于 `1307c725674171579ef45dee0ff87b2fe2d2c18a`，工作区已有大量未提交/未跟踪实验文件；本审计没有清理或提交它们。本地根仓库无 remote 配置。`git show-ref --tags` 确认 CPU tag `cpu-baseline-20261124` → `5d3d33de0d157ca4587f99bfacf06735bb109afc`，K01 tag `k01-strict-gpu-verified-20261124` → `1307c725674171579ef45dee0ff87b2fe2d2c18a`，以及两个 offline tag 仍在。公开仓库 main 经 GitHub API 回读为 `84401f152c58a382fd38434f688c4caed80c8152`。本地未提交 GPU suite 文件与公开快照并非同一 Git 提交；不能宣称工作区与 GitHub 一致。公开发布快照的本地 clone 位于 `experiments/artifacts/publication-preservation-20261125/public-snapshot`，HEAD `86b303f...`，仅作只读参考。

[PR #2](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/pull/2) 经 GitHub API 查询仍为 **open、未合并**；base 为上述 main，head `359c1844717cdf0c29d1d635fd78b26c9cf074c7`。完整 diff 只改 `experiments/native/gpu_graph.cpp` 一处文件：把 `use_packing_layout=memenc` 改为 `false`，并移除仅针对 `memenc_*` 的 `ConvolutionDepthWise` 输入 pack4 转换。K01–steady 原先已是 `packing=false`，故这项 diff 不改变其 attention 路径。Memory Encoder 的大误差可能与旧 pack4 绕路有关，但 PR diff 本身无真机复测/逐输出数据，不能断言已修复。`packing=false` 可作为统一配置候选；需在独立副本上复测两张 memenc 和 K01/K07，核对完整输出、原容差和 GPU path 后才定版。此处未合并 PR，未触碰基线。

## 结论与证据边界

现有 Mate 80 GPU 16 图是**未启用 SMR token 剪枝的全量 Memory Attention 基线**：`pc/scripts/capture_golden18.py:26-27` 和 `pc/scripts/export_onnx.py:143-144` 调用 `init_memory_info(enable_MeP_info=False)` 并禁用 frame prune。`experiments/GPU_21_GRAPH_REPORT.md` 与两个 CSV 证明这些图有 GPU 执行和误差记录，却没有证明原始动态 SMR 已在设备运行。ONNX 内的 `Gather`、`ScatterND` 属于导出图结构/位置编码等，不能据算子名推断为 SMR token 选择。原始启用 SMR 的 PC 路径仍需独立采样作为 E0。

## 原始动态 SMR 路径

1. `sam2/sam2_video_predictor_with_bypass.py:1530-1531` 在越过开始帧之后、且 `prune_memory` 开启时置 `enable_mem_prune=True`。`sam2/modeling/sam2_base.py:1194-1293` 对四层 Memory cross attention 注册 hook，取当前 attention score 的最后 4096 个空间 key，先 softmax，再按 top-k、累计分数阈值、随机或均匀方法生成 **bool** token mask；不是连续评分 mask。top-k 保留数由 `set_drop_ratio` 决定；累计阈值函数位于同文件 `:280-307`。实际启用哪种策略须记录运行参数。
2. 每个对象有 `mem_masks_stack` FIFO，长度最多 5；每项为四层各一个 `[4096]` bool mask（`sam2_base.py:1290-1293`）。`sam2/sam2_video_predictor_with_bypass.py:1759-1765` 仅在队列达到 5 项时按层拼成四个约 `[20480]` mask。需要在真值运行中确认首个可用帧、队列更新与对象切换。
3. `build_model/window_bypass.py:1305-1384` 的 `WB_RoPEAttention_ca` 对中间历史帧的 K/V 做 bool 索引 `k[:,start:end,:][:,mem_mask,:]`、`v[...]`，然后与保留的前缀和后缀拼接。这里是 token 级不规则选择及新 tensor 构造；并非读取原始 K/V 的连续 window。索引在 PyTorch 路径所用 tensor 设备上执行；本工程初始化代码多处硬编码 `cuda`，不能直接当作 Mate 80 CPU/GPU 执行证据。若 frame prune 开启，还会先重排 mask。`apply_rotary_enc_prune` 同文件 `:173` 用 mask 调整 RoPE 对应位置，不能只缩短 K/V 而忽略位置编码。
4. `sam2_base.py:821-1018` 从 conditioning 与近期帧取 `maskmem_features` 和位置编码，`flatten(2).permute(2,0,1)` 后加入时间位置编码，再附加对象指针并 `torch.cat`。一帧空间 Memory 为 4096×64，指针每个 4×64。Frame prune（`Mem_Frame_Prune`）是另一项按帧余弦相似度丢弃机制，不能与 SMR token mask 混称。Memory encoder 的预测分割 mask 是另一个 mask（`:1049-1059`），不可当作 SMR token mask。

## 16 张导出图和设备状态

共同输入：`curr,curr_pos=[4096,1,256]`，`memory,memory_pos=[N,1,64]`，均 FP32；输出 `[1,256,64,64]` FP32。配置 `sam2/configs/sam2.1/sam2.1_hiera_t.yaml:29-59`：四层 Memory Attention，每层 self/cross attention 均 1 head。`pc/scripts/export_onnx.py:275-289` 定义 `N=4096*m+4*p`，其中 `m=1+min(k-1,6)`，`p=1+min(k-1,15)`；steady 取 k=16。以下 N 与状态由 `experiments/logs/npu_onnx_inventory.json`、`gpu_suite_summary.csv` 交叉核对。全部图 Build/加载成功、`cpu_forward_calls=0`、有完整 GPU 输出及算子级 host submit/wait 记录；严格容差为 `1e-4 + 1e-4*|reference|`。

`sam2/modeling/sam/transformer.py:202-225` 与配置的 `embedding_dim=256, kv_in_dim=64, downsample_rate=1, num_heads=1` 表明 cross attention 投影后 `Q=[1,1,4096,256]`、`K/V=[1,1,N,256]`（batch-first 形态）。空间 token 以 64×64 展平，帧内位置和时间位置先与 Memory feature 配对；尾部 4p 个对象指针 token 不参与相同的空间窗口分组，RoPE 排除数量也是 4p。这里的 shape 是从配置和源码推得的中间张量形态，未独立读取每层 GPU buffer dump。

| 图 | m 空间帧 | p 指针 | N key/value | Build | GPU Execution | Numerical Correctness | Profiling |
|---|---:|---:|---:|---|---|---|---|
| K01 | 1 | 1 | 4100 | 成功 | 完整 | 通过，0 超限 | 有 |
| K02 | 2 | 2 | 8200 | 成功 | 完整 | 通过，0 超限 | 有 |
| K03 | 3 | 3 | 12300 | 成功 | 完整 | 超限 8 | 有 |
| K04 | 4 | 4 | 16400 | 成功 | 完整 | 超限 13 | 有 |
| K05 | 5 | 5 | 20500 | 成功 | 完整 | 超限 75 | 有 |
| K06 | 6 | 6 | 24600 | 成功 | 完整 | 超限 602 | 有 |
| K07 | 7 | 7 | 28700 | 成功 | 完整 | 超限 2543 | 有 |
| K08 | 7 | 8 | 28704 | 成功 | 完整 | 超限 4152 | 有 |
| K09 | 7 | 9 | 28708 | 成功 | 完整 | 超限 3257 | 有 |
| K10 | 7 | 10 | 28712 | 成功 | 完整 | 超限 4584 | 有 |
| K11 | 7 | 11 | 28716 | 成功 | 完整 | 超限 5676 | 有 |
| K12 | 7 | 12 | 28720 | 成功 | 完整 | 超限 6986 | 有 |
| K13 | 7 | 13 | 28724 | 成功 | 完整 | 超限 6566 | 有 |
| K14 | 7 | 14 | 28728 | 成功 | 完整 | 超限 6375 | 有 |
| K15 | 7 | 15 | 28732 | 成功 | 完整 | 超限 5486 | 有 |
| steady | 7 | 16 | 28736 | 成功 | 完整 | 超限 5221 | 有 |

这里 `N` 是**全量导出图**长度，不是实际 SMR 保留 token 数。当前 ncnn `experiments/native/gpu_graph.cpp:84-122,180-244` 上传 FP32 数据到 `VkMat`，逐层 Vulkan forward；Split/Reshape 是 GPU buffer 元数据别名。输入已预先连续化，现有日志没有记录原始 SMR gather、mask 生成、K/V packing 或 frame 级拷贝成本。各图算子类型相同，但长序列的 tensor shape 与对象指针的 RoPE 排除边界不同，不能用一个固定长度 shader 常量覆盖。

## 第二帧初始化和接口判断

用户提出“第二帧完整 Attention → Reduce → 初始化 Selection Table”可作为**新方案**的冷启动流程，但不等价于原实现。原实现的 mask 取当前帧 cross-attention 对最近空间帧的 attention score，入 FIFO 后供后续帧使用；并且有启用帧条件和 5 帧队列门槛。建议先保留 prompt frame、上一帧和指针的原有保留语义；第二帧全量计算后的四层 score 分别生成候选 window 选择，按原队列时序提交，不在同一帧反向修改已经执行的 Attention。首个稀疏帧时机、四层是否共用 table、RoPE 对应关系需 PC 动态路径对拍确认。

统一接口可行：`(query, spatial_frame_blocks, positional_blocks, object_ptr_tail, per_layer_selection, valid_lengths, generation)`；按层选 K/V，空间块与指针分离，支持 m=1..7、p=1..16。它是设计映射，尚未实现或真机验证。
