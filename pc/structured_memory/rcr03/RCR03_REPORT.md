# RCR-03 · Q75 六视频质量与完整四层 Memory Attention

2026-12-12（JST）。[Issue #29](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/29) 的结果为 **A 质量 PASS，B 稳定净收益 FAIL，停止晋级**。Q75 六视频等权 J&F 下降 0.109 pp，最差 soapbox 下降 0.430 pp。CPU 四层 MA 加 SMR 反馈的等权平均从 850.25 ms 降至 827.95 ms（−2.62%），其中 dog 一轮反向，全部 9 轮仅 8 轮正收益。高于零的平均值不足以通过本轮冻结的稳定性门。

## A · 六视频因果质量

复用 RCR-02 固定提交 7ec040c59785d986908e8a875473b65256e7f497 的 dog、drift-straight、soapbox，核验 29 个关联文件的原始字节和清单。三个旧视频的 P1、Q75 正式质量未重跑。本轮新增 bike-packing（69 帧）、kite-surf（50 帧）、goat（90 帧）的 P1 和 Q75 独立全长运行及 Q100 F0–F7 控制。工作权重、P1 源码、评价实现、PyTorch/CUDA/cuDNN、GPU 与实际 SDPA dispatch 均匹配 RCR-02。RTX 5070 Ti Laptop CUDA FP32、禁用 TF32、沿用 BF16 Memory 存储与可选 CUDA _C 扩展回退。各臂真实对象 1 首帧提示，F0–F6 原路径，F7 起仅改变 Self。后续 GT 只在推理结束后评价。每视频只用对象 1。[旧三视频固定报告](../rcr02/RCR02_REPORT.md) · [输入身份](evidence/inputs.json) · [六视频来源索引](evidence/six-video.json)

新增三视频的 Q100 四层投影后 Self 输出、logits、存储 Memory 最大绝对差均为 0，严格 Mask、S64、SMR 排名与 FIFO Gather 顺序通过。实际 Q75 每层 3072 个 Query，K/V 仍各 4096 个，使用原 RoPE 位置，代表行完成一次 Output Projection，然后复制更新并在原位置加 residual。所有 4096 个位置都返回。Q75 与 P1 的 F0–F6 轨迹核验为同值。[新增控制](evidence/controls.json) · [形状与逐帧记录](evidence/)

主口径排除首尾帧。J、F 与 J&F 以百分尺度列出，差按绝对百分点。末列以 F7 至末帧为范围。

| 视频 | P1 J / F / J&F | Q75 J / F / J&F | 主 J&F 差 | F7–末帧差 |
|---|---|---|---:|---:|
| dog（复用） | 96.352 / 98.659 / 97.506 | 96.287 / 98.779 / 97.533 | +0.027 | +0.033 |
| drift-straight（复用） | 96.622 / 98.041 / 97.332 | 96.239 / 98.022 / 97.131 | −0.201 | −0.229 |
| soapbox（复用） | 91.586 / 95.200 / 93.393 | 91.042 / 94.884 / 92.963 | −0.430 | −0.463 |
| bike-packing | 78.693 / 84.355 / 81.524 | 78.298 / 84.687 / 81.492 | −0.032 | −0.065 |
| kite-surf | 40.419 / 48.759 / 44.589 | 39.625 / 49.656 / 44.640 | +0.052 | −0.042 |
| goat | 92.744 / 97.044 / 94.894 | 92.614 / 97.034 / 94.824 | −0.070 | −0.074 |
| 六视频等权 | 82.736 / 87.010 / 84.873 | 82.351 / 87.177 / 84.764 | −0.109 | −0.140 |

六视频逐一满足下降 ≤1 pp 和稳定性门。GT 非空时无空 Mask，也无新增连续目标丢失或连续五帧下降至少 10 pp。bike-packing 的最差帧 F49 下降 3.66 pp，kite-surf 的末帧 F49 下降 4.30 pp 且主口径不计这一帧，goat 最差 F45 下降 0.69 pp。kite-surf 的 P1 绝对质量较低。该视频 J 下降 0.794 pp，F 提升 0.897 pp，主口径 J&F 的小幅提升需与两项分量及完整范围一起解读。[原始评估与差异](evidence/new-quality.json)

新增三视频的首个 Mask、S64 集合和 SMR 排名差均在 F7 出现，实际消费 FIFO 顺序差从 F8 出现。bike-packing 在 248 层调用中 S64 集合变化 176 次、SMR 排名变化 248 次、FIFO 顺序变化 243 次。kite-surf 为 119/172、172/172、166/172，goat 为 243/332、332/332、326/332。在固定初始状态下可观察到帧内扰动及下一帧反馈的先后关系，各反馈分支的独立贡献仍未隔离。[逐帧有序 ID 及对照](evidence/)

## B · 实际四层 MA 净收益

使用 Intel Core Ultra 9 290HX Plus、PyTorch CPU FP32、4 intra-op / 1 inter-op。三个真实 P1 F7 输入（dog、drift-straight、soapbox）逐项核对 CFA-00 的捕获清单、原始数组和选择记录。两臂从同一当前帧与初始 Memory 输入出发，在现有 CFA-00 Replay 连续执行 L0–L3，各层 S64、Cross、FFN 读取本臂上游输出。两臂共用成熟 Self SDPA（dog 实测 aten::_scaled_dot_product_flash_attention_for_cpu）和共享一次 Cross logits 的正式路径。Q75 复用 RCR-01 的固定映射及 RCR-02 已验证的投影后恢复。无跨帧缓存或逐层参考状态注入。[性能输入身份](evidence/ma-inputs.json) · [配对实现](performance.py) · [MA-PROF-01 历史边界](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/blob/45e582d4deda400733c8911b0212757e0fdd3b3f/pc/structured_memory/ma_prof01/MA_PROF01_REPORT.md)

计时前，全量 Replay 的捕获输出最大绝对差 9.78e-6，捕获 S64 block 列表严格一致。CPU Q100 三状态最终 MA、各层 Self/Cross、recent logits/V 和有序 S64、SMR Top-204 都通过，Q100 最终 MA 逐值相同。Q75 有限性、实际形状与投影数均通过，最终 MA 相对 L2 为 dog 5.50%、drift-straight 4.75%、soapbox 3.95%。这些是固定状态的近似诊断，RCR-01 的局部筛查失败仍保留，因果质量按 A 的既定门判断。[性能控制与 ID](evidence/ma-controls.json)

MA 主区间从完整帧和 Memory 输入进入到四层 Norm 后输出与 recent 视图返回。它包含投影、RoPE、Query Gather、SDPA、恢复、残差、S64/Prepare、Cross 与 FFN。附加区间只做四层已有的 recent softmax、均值和 Top-204，复用 Cross logits 切片。主区间与反馈区间不重叠，统一报告总成本。当前帧输入已经捕获，FIFO 状态提交、图像编码、Memory Encoder 和端到端不在计时边界。单状态每臂各预热一次，三轮 ABBA、BAAB、ABBA，每臂 6 个正式样本。全部 36 个槽位保留。[冻结协议](PROTOCOL.md) · [原始计时](evidence/timing.csv)

| F7 状态 | 主 MA Mean 全量→Q75（ms） | 反馈 Mean 全量→Q75（ms） | 总 Mean 全量→Q75（ms） | 总降幅 |
|---|---:|---:|---:|---:|
| dog | 794.04→774.30 | 49.78→54.03 | 843.82→828.34 | 1.84% |
| drift-straight | 817.15→783.30 | 48.64→55.03 | 865.79→838.33 | 3.17% |
| soapbox | 792.16→769.62 | 48.96→47.56 | 841.12→817.18 | 2.85% |
| 状态等权 | 801.12→775.74 | 49.13→52.21 | 850.25→827.95 | 2.62% |

| F7 状态 | 总 P50 全量→Q75（ms） | 总范围全量 / Q75（ms） | 逐轮全量−Q75（ms） | 正向轮 |
|---|---:|---|---|---:|
| dog | 841.47→832.52 | 806.08–886.58 / 752.81–879.43 | −6.52，+38.05，+14.93 | 2/3 |
| drift-straight | 850.50→846.97 | 824.47–934.43 / 765.51–894.00 | +56.26，+2.00，+24.12 | 3/3 |
| soapbox | 833.31→804.19 | 790.80–923.92 / 751.16–909.52 | +50.80，+5.34，+15.67 | 3/3 |

主 MA 等权均值减少 25.38 ms，归约均值增加 3.08 ms，剩余 22.30 ms。归约张量大小及操作相同，区间变化原因未隔离。dog 第一轮主区间已反向 1.38 ms，含反馈反向 6.52 ms。测量只覆盖预登记的三状态，无法用这些样本分离系统负载、缓存和状态差异，也无需为得到正结论增测轮数。[逐轮统计](evidence/timing-summary.json)

理论四层 Self QK+PV 为 68.719→51.540 GFLOPs，按 4×Nq×Nk×256/层计算。Output Projection 为 2.147→1.611 GFLOPs，三项输入投影保持全量；K/V 和 Cross 尺寸不变。算术减量与本轮完整耗时是不同指标。RCR-01 的 37.35→28.99 ms 是 CPU 单层 post-projection 路径。本轮的 A 是 PC CUDA 因果质量，B 是 PC CPU 固定输入重放，两者不构成同平台端到端加速证明。也无原生 B2、Mate 80 或 Val30 全对象证据。[历史 RCR-01](../rcr01/RCR01_REPORT.md)

**停止决定。** 当前 Q75 保留为通过六视频筛选的质量候选。完整四层含反馈收益未达到稳定门，本轮不推荐晋级真机。保留正负配对、Q50 历史反例和近似诊断，等待科研审核。[证据清单](evidence/MANIFEST.json)
