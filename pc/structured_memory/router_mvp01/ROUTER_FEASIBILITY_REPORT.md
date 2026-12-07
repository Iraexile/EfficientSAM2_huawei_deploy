# Router MVP-01 可行性报告（Issue #11）

## 结论

**实验完成，预测假设未获支持。** 在 DAVIS 2017 Val 全部 30 视频、61 对象上，F1–F6 的因果 Mask 变化信号与 F7+ 的 E0−U50 J&F 损失的 Spearman ρ = **−0.0799**，10,000 次视频级 bootstrap 描述性 95% 区间 **[−0.4781, 0.3356]**，有效视频 N=30、有效 bootstrap=10,000。区间宽且跨 0，不足以支持基于该信号的 Router 分流。

U75-S64 相对 U50-S64 在 15/30 视频的 F7+ 视频均值上有所恢复，但对象宏平均质量略低于 U50；最突出的 U50 退化视频 `drift-chicane` 也未获恢复。因此本实验不支持当前同预算 Router 下一步实现。这个判断只针对本轮预注册信号和 P0 PC 路径，不排除其他信号或端侧情形。

## 冻结设计与覆盖

- 固定研究基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`。任务来源：Issue #11，人工直接授权；未创建 GACP Approval、Claim 或 Result。
- 路径：SAM2.1 Hiera Tiny、FP32、TF32 关闭，原 SMR、Recent、Pointer、RoPE、4096 正式 Query 与 Memory writeback。E0 每层 256 Block；U50-S64 每层 128 Block；U75-S64 每层 192 Block。S64 评分固定 64 Query，完整 post-SMR K 作为 Softmax 分母。三组均为 **P0** 路径，不声称 P1 全 Val 质量结果。
- 首帧 F0 仅使用 GT Prompt；F1–F6 走共同 E0；F7 起各候选独立因果闭环，不注入参考状态或未来 GT。主在线信号为 F1→F2 至 F5→F6 的 `1−IoU`，两空 Mask 记 0，仅一空记 1，先平均每对象五次变化，再做视频对象宏平均；不使用后续 GT。
- Val 30 视频、61 对象、1,999 帧；共 305 条对象转移记录。全部视频有 F7+，无短视频缺失。U75 共 14,228 个 F7+ 四层选择事件，均为 192 Block / 3,072 条件 Token、64 评分 Query、P0 K 重投影，且 F0–F6 Mask 与 E0 一致。
- 历史 Phase B E0/U50 两组只在来源、输入 manifest、每视频预测 SHA-256、完成状态、F0–F6 逐像素一致性核验通过后复用。当前代码在 `bike-packing` 前 9 帧的 E0/U50 同路径 smoke 与历史 Mask 逐像素相同。当前 3,998 份 Val JPEG/Annotation 文件的字节数与 SHA-256 均匹配冻结 manifest；checkpoint SHA-256 为 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`；本地 P0 helper SHA-256 为 `f51b70081055ce61f3dbfe9cf451a125974b7f2496d4d9fff58224960867d9e2`。
- 评价器为固定 DAVIS 2017 evaluator commit `ac7c43fca936f9722837b7fbd337d284ba37004b`，官方 semi-supervised 范围 F1 至倒数第二帧；诊断 F7+ 包括末帧。U75 官方 61 对象结果与逐帧直算在官方 CSV 舍入范围内一致。

## 质量结果

| 配置 | 官方 J&F，对象宏均值 | F7+ J&F，对象宏均值 | F7+ J&F，视频宏均值 |
| --- | ---: | ---: | ---: |
| E0 | 0.875463 | 0.871535 | 0.902347 |
| U50-S64 | 0.876198 | 0.872335 | 0.902839 |
| U75-S64 | 0.875889 | 0.871997 | 0.902461 |

主结果每视频先对帧求对象均值，再跨对象平均；视频是相关性与 bootstrap 的独立单位。`E0−U50` 为正表示稀疏化损失。30 视频中 14 个为正，但没有视频的 F7+ **均值**损失超过 1 个百分点。最差均值为 `drift-chicane` 的 0.8998 个百分点；该视频 F29 的最差单帧损失为 18.3411 个百分点，连续超过 1 个百分点退化最长 4 帧。17 个视频至少出现一帧超过 1 个百分点的退化，因此总体均值不能掩盖逐帧尾部。

U75 相对 U50 的 F7+ 对象宏均值为 **−0.0338 个百分点**，15/30 视频为正。`drift-chicane` 的 U75−U50 为 **−0.0240 个百分点**，并未保护此最突出风险。U75 官方整体 J&F 仍略高于 E0，但这不能证明它对 U50 风险有稳定补救作用。

## 成本边界

从实际选择事件计数推导、**不是延迟实测**：Val F7+ 全部 main QK 与 PV 各为 U50 的 215,578,971,209,728 FLOPs、U75 的 246,133,368,553,472 FLOPs；U75 比 U50 增加 14.17%，但比 E0 的 276,687,765,897,216 FLOPs 低 11.04%。U75 的正式 K/V Projection Token 数对应 FLOPs 也各比 U50 增加 14.17%。两者的 S64 评分 QK FLOPs 均为 4,323,246,342,144，评分 K Projection 均为 17,292,985,368,576；TopK 比较上界相同。未测算端侧算子或端到端延迟，不据此推断端侧加速。

## 证据、失败和局限

- 可公开的逐帧质量、逐对象/视频聚合、早期信号、统计 JSON 与图位于 `evidence/`；图为 `early_signal_scatter.png` 和 `budget_tail.png`。`reuse_audit.json`、`same_path_smoke.json`、`u75_run_manifest.json`、`u75_evaluation.json` 记录身份、覆盖与运行检查。私有 Mask、数据、权重及运行日志未归档。
- 历史 E0/U50 的原始 Phase B 代码快照为 `0da23b3c`；当前 f90cda7 的 P0 分支加入了可选 P1 代码但同路径 smoke 逐像素一致。U75 完整执行脚本 SHA-256 为 `46357be40edbe05beaa40f2ef5c11bc221b46fc29a18adde2871c8e7e13c095f`。公开脚本只将本机资产目录替换为 `ROUTER_ASSET_ROOT` 环境变量并统一文本换行，算法不变；公开脚本 SHA-256 为 `79c0fc65d20f7113cc0abe3199c2788f8e887b45f6ddea034f6a7607b175469d`；其文件 SHA 与执行版不同，此差异在复现时应显式记录。
- 环境：Windows、Python 3.12.16、PyTorch 2.11.0+cu128、NVIDIA RTX 5070 Ti Laptop GPU，驱动 621.24。SciPy 1.18.1、pandas 3.1.2、scikit-image 0.26.0、Matplotlib 3.11.2 用于评价与分析。此处的 PC 运行耗时仅供任务完成检查，不构成 Profiling。
- 保留执行中的非研究失败：首次 smoke 误选 Train `bear`，因 Val 历史资产不存在而无法比较，随后改用预注册 Val `bike-packing`；U75 官方评价首次因同名 `io_utils` 导入顺序冲突停止，纠正导入顺序后仅重跑评价；分析首次遗漏预测 Mask 中暂时消失的对象，随后按 F0 Prompt 对象清单修正；多对象逐帧统计首次使用非聚合 pivot 报重复键，随后改为视频帧内对象宏平均。未因此重跑完整模型或筛选阈值。
- 早期 Mask 变化仅是可在线观测的预测状态代理，不能等同物理运动或潜在 Memory 状态；本研究是相关性与预算敏感性试验，不识别运动导致损失的因果关系。ρ 区间跨正负，且 `drift-chicane` 尾部仍需保留；没有在 Val 上调阈值或增加 Router 变体。不同硬件、P1 和端侧质量均未知。

## 判定

- **PASS**：冻结矩阵、30/61 全量覆盖、历史资产哈希与同路径 smoke、U75 全闭环、官方与逐帧评价一致、统计可复算。
- **FAIL（研究假设）**：该 F1–F6 Mask 变化信号未呈现可辨的正向预测关系；U75 未稳定保护 U50 风险视频。
- **UNKNOWN**：潜在 Memory/Pointer 早期信号、P1 全 Val 质量、端侧延迟与任何真实 Router 策略收益。不得将本实验推出这些结论。

复现入口见 `REPRODUCE.md` 和 `reproduce.ps1`。
