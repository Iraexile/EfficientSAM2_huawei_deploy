# Phase B 严格分析：SVD Skewing 与联合 Q/K 显著性

## Primary comparison question

在只用 F7–F9 校准、F12–F17 评价且正式 Attention 始终为 256 维的条件下，B0 原始坐标联合显著性、B1 SVD 前 r 维和 B2 SVD 后联合显著性重排，能否以 r=32/64 近似完整条件 Score，并保持逐 Query 与条件内部的排序。

## Unit of analysis and evidence hierarchy

- 分析单位是 18 个冻结评价 Case：6 帧 × L1–L3；每个 Case 含 4096 个 Query 和 4096 个条件 Key。
- 基、奇异值和坐标显著性只由 F7–F9 的 12,288 个校准 Query/Key 构造；评价帧不参与拟合或选列。
- B0/B1/B2 × r=32/64 共 108 行指标。正式 Score Scale 全部为 `/sqrt(256)=16`，没有按 r 改缩放。
- 完整正交变换在 18 个评价 Case 和 3 个 F7 校准抽查上验证；容差为 `atol=rtol=1e-4`。
- 仅描述同视频探索性结果；没有独立视频、独立随机种子、显著性检验或真实耗时测量。

## Claim candidates

### Observed：完整 SVD 变换保持原始 Score

21 项检查全部有限且通过 `1e-4` 容差。评价集最大绝对误差为 0.0000419617，最大 Relative L2 为 0.000000646282；三层基正交性最大误差不超过 0.000000298023。这验证的是完整 256 维正交变换，不是截断近似无误差。

### Observed：SVD 坐标显著优于原始坐标选择

| 方法 | r | Score Relative L2，Mean ± SD | Query Spearman 均值 | Query Top128 Token Recall | Query Top8 Block Recall | 条件内部全局 Top128 Block Recall |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 32 | 0.520408 ± 0.139601 | 0.875033 | 0.632718 | 0.616143 | 0.806424 |
| B0 | 64 | 0.347661 ± 0.118904 | 0.939683 | 0.774676 | 0.757650 | 0.825521 |
| B1 | 32 | 0.110706 ± 0.031459 | 0.989320 | 0.913735 | 0.897812 | 0.956163 |
| B1 | 64 | 0.042806 ± 0.012972 | 0.998216 | 0.967271 | 0.959083 | 0.981337 |
| B2 | 32 | 0.096742 ± 0.021215 | 0.989402 | 0.913577 | 0.897256 | 0.957031 |
| B2 | 64 | 0.040186 ± 0.012969 | 0.998207 | 0.967012 | 0.958681 | 0.982639 |

B0 在 L1 是明确失败边界：r=32/64 的 Score Relative L2 分别为 0.702261/0.510293；其余两层整体更低。B1/B2 的三层均值均低于对应 B0。

### Observed：B2 改善幅值误差，但没有提高平均排序召回

B2−B1 的 Score Relative L2 在 r=32 和 r=64 的全部 18 个配对 Case 中都为负，均值分别为 −0.013963 和 −0.002620；最差 Query Relative L2 的平均变化分别为 −0.099575 和 −0.020070。

相对地，Query Top128 Token Recall 的平均变化为 −0.000158/−0.000260，Query Top8 Block Recall 为 −0.000556/−0.000402，条件内部全局 Top128 Block Recall 仅增加 0.000868/0.001302。因此不能宣称 B2 普遍优于 B1；其主要观测收益是幅值与尾部误差。

### Observed：低维理论成本下降不等于实测加速

低维 Score FLOPs 相对完整 Score 在 r=32/64 分别减少 87.5%/75%。B1/B2 加入投影变换后，理论变换加 Score FLOPs 分别减少 85.9375%/71.875%；Q/K 特征逻辑读取字节分别减少 87.5%/75%。B0 无需正交变换，但误差明显更大。上述均是理论计数，不是 DRAM 流量或 Kernel 时间。

## Failure and metric boundaries

- 最差整体 Case 是 F17-L1 的 B0-r32：Score Relative L2 0.706010，Query Top128 均值 0.434965，条件内部全局 Top128 Block Recall 0.585938。
- 即使 B1/B2 的均值较高，单 Query 最小 Top128 Recall 在全部 Case 中仍最低为 B1-r64 的 0.742188、B2-r64 的 0.750000；Top8 Block 最小值均为 0.5。不能把均值提升解释为所有 Query 均可靠。
- 条件内部 Softmax 的 Mass 与 Block 排名只是诊断，不是完整 O1 Mass，也没有证明真实紧凑 Replay 的输出等价或分割质量。
- B0 的 `svd_energy_retention` 记为空，因为原始坐标不是 SVD 前 r 子空间；B2 能量按实际重排选中的奇异向量求和。

## Analysis decision

Phase B 支持“SVD 低维坐标可作为 Phase C 的固定候选评分表示”，并优先保留 B1/B2 与 r=32/64 的既定比较。它不支持“原始坐标显著性足够”或“B2 的额外重排能提高排序召回”。不扩展 Rank 或其他显著性方案，直接进入 Phase C 的 QUEST 上界、残差和真实紧凑 Replay 验证。