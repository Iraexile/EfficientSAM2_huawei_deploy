# EfficientSAM2 本周科研汇报·第三版

> 版本：Issue #35 评论 `7693482039` 的 38 页逐页施工稿实施版。只读固定科研成果，不重新运行实验，不修改实验数据；第一版、第二版及其提交保持不变。

## 一、优化位置与研究路线（P01–P05）

报告先界定最终候选的实际操作位置：Self-Attention 减少 Query 行，Cross-Attention 减少 Key/Value 列，而不是修改全部注意力或改变正式 Cross 的 Query 数。条件 F0 保留 4096 Token；SCMA 从 256 个 4×4 Block 中选 Top-128，形成 2048 个条件 Key。S64 仅用于选择评分，P1 直接复用 Post-RoPE K。

四层 Memory Attention 中，Self K/V 来自当前层特征，Cross K/V 来自 Memory Bank；F7 示例包含条件 Bank、非条件历史、recent、pointer 与当前帧。研究路线依次为 CAT 连通性、KVR 跨帧复用、当前帧核心计算、规则 Query 减量和二维恢复，B2 作为历史索引复用支线保留。

## 二、CAT：从空间几何到真实执行（P06–P13）

P06–P07 用同一 Token/Block 网格展示 4/8 连通模板、BFS 分量着色、Row-run 与 Jaccard。4 连通示意得到 2 个分量，8 连通得到 1 个；这些图解释定义，不冒充实测。P08 使用 CAT00V 的真实紧凑与破碎案例及事件分布，并保留案例切换和图片放大。

CAT01 将 72 个正确性捕获与 12 个性能 Case 分开。P10 四张统一尺度矩阵明确 D＝完整 Dense、Q＝四行组、KV＝四列组、H＝2×2 行列联合。P11 通过局部 `m/l/z` 的全局归并解释 Softmax 数学等价；P12 的真实配对结果显示 12/12 Case 更慢，逻辑连通不能推出物理连续或净加速。

P13 将 A/B/C 规划、直接路径和 Pack 路径放在同一数据流中。规划成本虽由 18.42 ms 降至 1.30 ms，六个真实例仍无净优势。页面只展开施工稿明确给出的 kite-surf、dog-agility 例，不补造其余逐点。

## 三、跨帧复用、TIR 与 Direct IDs（P14–P18）

P14 用 F7/F8/F9 说明条件帧不变时 Projection 可复用，而当前 Query 和动态尾随帧仍变化。P15 以同构五行图区分五种缓存：R1 为 Post-RoPE K，R2 为 V，R3 为 K+V，R4 为完整 K 加 lazy V valid bits；缓存对象是 Projection 后的向量，不是原始 Token。

P16 报告 R1 平均改善 1.963%、R4 平均 1.593%，同时保留跨视频波动与命中率不等于性能的反例，最终 RCR08 未启用 KVR。P17 的 8 槽位图解释 CAT-TIR 如何保持交集、释放退出槽位并只写入变化 Block；逻辑写入从 1056 降至 164.28 MiB，但完整 Replay 区间跨零。P18 说明 Direct IDs 只复用 SMR 索引，Feature Gather、Position 与输出搬运仍存在，历史 E2E 稳定门未通过。

## 四、当前帧核心计算与 Kernel 探索（P19–P24）

Profiling 将单层计时绑定到真实模块边界，QK+PV 约 429 ms，是主要成本；S64 与 Pack 作为 Prepare 分项，不能重复加总。CFA00 的全局/局部 Key 网格说明局部候选的支持风险，72/72 ID 一致不等于视频质量通过。

CFA01 的真实支持反例图区分 Query 相似、Top-K Jaccard 与共同 Attention Mass，48 个组合均未过门。CFA02.1 展示分组、union、Gather、多 SDPA、Scatter 与 Output Projection，并明确修复重复投影：代表输出只投影一次。72/72 数值通过，但 216/216 正式配对更慢，质量阶段 NOT_RUN。

K01 页面以 Q/KV Tile 和 online softmax 的 `m/l/z` 更新解释 Dense Kernel 机制。CPU Host 与 GPU Triton 分别相对各自零基线更慢，未将该结果外推为 Mate 80 实测，也未推广为所有自写 Kernel 无效。

## 五、Q75、二维恢复与真实诊断（P25–P32）

P25 将 Self 减行、Cross 减列与 Recent 轴分别对照，避免拼接为不存在的系统曲线。P26 的 Q100/Q75/Q50 网格显示 2×2 代表选择：输入 QKV Projection 与 RoPE 仍全量，K/V 保留 4096，代表输出仅执行一次 Output Projection，再恢复投影后更新 U 并加原 residual。

P27 只绘制已核验的 soapbox 三点质量：原 Q50 损失 1.857011 pp，Q75 损失 0.430174 pp；Q75 六视频平均损失 0.109 pp，但 PC 严格稳定门 FAIL，Mate 80 E2E 区间跨零。P28 用 Q→Key→P→V→U 数据流区分 F/D/I 的固定锚点、依赖切分和行内插值。P29 保留三种方案的质量 FAIL 与性能 NOT_RUN。

P30 的 R0/R1 2×2 图显示 R1 保留主对角 A/D，B/C 均为 `(U_A+U_D)/2`，不是双线性插值；R2 的 5×5 图使用真实四邻域，边缘按实际邻居数归一，无环绕。P31 直接由 RCR06 `mechanism.json` 的 49,152 行固定统计绘制 Mean/P99 对数点图，保留 R1 有 28.32%–34.03% 点比 R0 更差及最大误差反例，不伪造空间热图。P32 报告 R1 六视频 J&F 84.826927，相对 P1 为 −0.045846 pp；R2 仅两视频且无一致性能优势，因此选择 R1。

## 六、最终 Mate 80 与视频证据（P33–P38）

P33 将 Self 减行与 Cross 减列连成同一张量数据流，保留 2048×4096、4096×7192 与动态 5144 的形状边界。P34 四臂 E/S/Q/R 分离 P1+B2、Q75 与 Q50-R1 的贡献；16 个作业、288 帧与 E 的 DEFERRED 状态均明确，E 不是 stock SAM2。

P35 的零基线图显示 E→R 完整 MA 降低 17.909509%，4/4 轮正向；E2E 降低 7.365959%。收益不串加，约 10 秒/帧、设备环境 UNKNOWN 与 `-O0 -g` 等限制不隐藏。P36 六视频 S/Q/R J&F 为 84.815878/84.682804/84.755722，R−S 为 −0.060156 pp；逐视频均过相对门，但 kite-surf 绝对质量 44.361152 与困难帧下降仍保留。

P37 完整保留六视频选择、418 帧逐帧对照、真实指标、F7/最差帧跳转、图片缩放、六个独立视频和合集。公开版不嵌入私有媒体，私有完整版可离线交互。P38 将 R 定义为当前最优研究候选，而非生产部署完成或全量质量验收；所有历史失败、停止规则、UNVERIFIED 与性能边界保持原状。
