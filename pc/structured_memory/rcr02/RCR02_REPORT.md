# RCR-02 · Self Query 减量的因果分割质量

2026-12-12（JST）。[Issue #28](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/28) 的 PC 三视频筛选中，**四层 Q50 未过门，四层 Q75 通过，阶段 C 未触发**。Q50 在 soapbox 下降 1.857 pp。Q75 三视频平均下降 0.201 pp，最差下降 0.430 pp。Q75 仍有局部帧退化与跨帧状态变化。通过范围限于三段视频的对象 1、P1 CUDA FP32、F7 起干预。逐层敏感性尚未独立验证。

## 执行与控制

沿用 P1 冻结源码 f90cda717d4eafdda9bf111e836a4f9cdbd51a59 的 davis_runtime.run_video、因果传播器和 S64/SMR。已核查使用的 P1 源码目录自冻结提交无变化。独立分支以 RCR-01 固定成果 77b9211fe5e56f8df7f90bdbaccc9cc08d3bae15 为父提交。本地权重的 SHA-256 7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69 与 CFA-00 固定捕获清单吻合。每臂新建 predictor，从真实首帧对象 1 Mask 初始化，F0–F6 跟随原 P1。soapbox 原有三个对象，此处仅以对象 1 初始化和计分。每项质量从首帧实际运行到末帧，dog 60 帧、drift-straight 50 帧、soapbox 99 帧。GT 的后续帧只在推理结束后用于打分。输入影像、标注和派生首帧提示的原字节身份已固定。[输入与环境](evidence/inputs.json) · [复现](REPRODUCE.md)

在 vendor 原 Self 分支中，保持输入投影及完整坐标 RoPE，直接复用 RCR-01 的固定 q_map。Q50 保留每 2×2 单元的左上和右下。Q75 保留左上、右上、左下，右下复制右上更新。真实调用形状为 Q×K 2048×4096 / 3072×4096，V 皆 4096 行。先对代表行做一次原 Output Projection，再复制投影后更新至全部 4096 个位置，原层随后加各位置原 residual。Cross、FFN、S64、SMR、Memory Encoder、FIFO 和 Pointer 在各候选自己的状态上继续执行。四层所有 F7 至末帧的调用均核实行数和投影次数。[Runner](run.py) · [固定 RCR-01 实现](../rcr01/experiment.py)

硬件为 RTX 5070 Ti Laptop GPU（12 GB，驱动 621.24），PyTorch 2.11.0+cu128，Tensor 运算 FP32，禁用 TF32。原 P1 已调用 PyTorch SDPA，三臂在真实 F7 捕获到同一 aten::_scaled_dot_product_efficient_attention dispatch。原 runner 将因果 Memory 存储为 BF16，三臂保留该行为。SAM2 可选 CUDA _C 扩展未安装，三臂一致跳过该扩展的孔洞填充。未测本轮延迟，也无原生 B2 真机证据。

独立 Q100 走 F0–F7，在 F7 通过恒等 Query 选取和投影后恢复检验真实包装。原 P1 全长对照复用。三个视频的 F7×四层 Self 输出、F0–F7 logits 和已存 Memory 在 atol=rtol=1e-4 内通过，所有比较的最大绝对差均为 0。Mask、条件 Memory 源哈希、S64 block 列表、SMR Top-204 原排名及实际 FIFO Gather 顺序严格一致。Q50 和 Q75 在 F0–F6 的 Mask、logits 和 Memory 哈希及可用 ID 记录也与原 P1 完全相同。[控制记录](evidence/controls.json)

首次 dog 基线探针误设 SMR 排名应从 F1 出现，F1 实际没有此调用。更正为 F2 起后完成 P1 证据。初版 Q50 把复制放在输出投影前，全部三视频的预检用于确认路由，但不纳入正式矩阵。随后按 RCR-01 顺序修正，复用完整 P1 基线，只重做受影响的 Q100 短控制及 Q50。公开保留两处方法偏差及初版分数。[预检存档](evidence/preflight.json)

## 渐进式质量结果

DAVIS J 为区域 IoU，F 为官方轮廓评价。主口径逐视频在 F1 至倒数第二帧计算，再等权汇总三个视频。对象 1 独立评估，J、F、J&F 以百分尺度显示。差值为相对 P1 的绝对百分点。每个视频下降 1 pp 为小样本可行门。

| 视频 | P1 J / F / J&F | Q50 J / F / J&F | Q50 差 / 门 | Q75 J / F / J&F | Q75 差 / 门 |
|---|---|---|---|---|---|
| dog | 96.352 / 98.659 / 97.506 | 95.949 / 98.755 / 97.352 | −0.154 / PASS | 96.287 / 98.779 / 97.533 | +0.027 / PASS |
| drift-straight | 96.622 / 98.041 / 97.332 | 95.942 / 97.701 / 96.821 | −0.510 / PASS | 96.239 / 98.022 / 97.131 | −0.201 / PASS |
| soapbox | 91.586 / 95.200 / 93.393 | 89.696 / 93.376 / 91.536 | −1.857 / FAIL | 91.042 / 94.884 / 92.963 | −0.430 / PASS |

A · Q50 三视频平均 −0.840 pp，最差 −1.857 pp，触发 B。B · Q75 平均 −0.201 pp，最差 −0.430 pp，停止。仅统计 F7–末帧时，Q50 相对 P1 分别 −0.173、−0.605、−1.976 pp，Q75 分别 +0.033、−0.229、−0.463 pp。所有正式运行中，GT 非空段无空 Mask，也无持续五帧至少 10 pp 的额外退化。两臂均无需要观察恢复的新增目标丢失。[阶段 A 结果](evidence/stage-A.json) · [阶段 B 结果](evidence/stage-B.json) · [逐帧记录](evidence/)

| 视频 | Q50 首次下降 >1 pp / 最差单帧 | Q75 首次下降 >1 pp / 最差单帧 |
|---|---|---|
| dog | 无 / F14 −0.89 pp | 无 / F14 −0.36 pp |
| drift-straight | F11 / F35 −1.96 pp | F31 / F47 −1.21 pp |
| soapbox | F7 / F39 −5.53 pp | F11 / F38 −2.61 pp |

## 误差容忍度与传播

六组候选的 Mask 都在 F7 首次偏离基线。因 F0–F6 的状态严格相等，F7 的变化来自当前帧 Self 干预及帧内传播。两臂的 SMR Top-204 排名首次在 F7 变化，实际消费的 FIFO 源索引首次在 F8 变化，符合本帧生成、后续帧使用的依赖。该时序没有隔离 Mask、Memory Encoder、Pointer 和 ID 变化各自的贡献。

| 视频 | Q50 S64 集合 / SMR 排名 / FIFO 顺序变化调用数 | Q75 S64 集合 / SMR 排名 / FIFO 顺序变化调用数 |
|---|---|---|
| dog（212 调用） | 117 / 212 / 207 | 127 / 212 / 206 |
| drift-straight（172 调用） | 118 / 172 / 166 | 135 / 172 / 166 |
| soapbox（368 调用） | 289 / 368 / 362 | 241 / 368 / 360 |

例如 Q75 soapbox 的 SMR 排名 368/368 变化，集合变化 363/368，整个视频的主 J&F 仍只下降 0.430 pp。ID 变化频率本身不能衡量质量损失，顺序变化和集合变化也有不同含义。逐帧实际有序 ID 和集合交集比已保留。未额外运行每帧 Dense Oracle。阶段 B 通过后没有单层对照，不能由四层合成结果判断具体层的容忍度。[原始逐帧与 ID](evidence/) · [集合与顺序差异](evidence/stage-B.json)

RCR-01 的局部筛查 P95≤1%、max≤5% 仍为历史 FAIL。RCR-02 的 Q75 表明该局部筛查会排除一个可通过本次三视频因果门的候选，Q50 soapbox 同时证明局部误差可能产生超过容忍门的真实退化。两条证据来自有限状态和预算，无法拟合通用误差阈值。历史 Q75 37.35→28.99 ms、Q50 37.18→19.73 ms 是 PC CPU 单层结果。本轮 GPU 只确认实际缩形和质量；端到端、B2、六视频及 Val30 质量和收益待验证。[历史 RCR-01 报告](../rcr01/RCR01_REPORT.md)

按冻结门停止在阶段 B。Q75 是后续固定六视频与端侧验证的候选，由审核决定是否晋级。未开发新的恢复算法，未开展层组合扫描、性能复跑或手机实验。[执行协议](PROTOCOL.md) · [证据清单](evidence/MANIFEST.json)
