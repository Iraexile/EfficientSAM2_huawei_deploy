# EfficientSAM2 本周科研汇报·第二版

> 版本：Issue #35 审核后机制重构版。只读固定成果，不重新运行科研实验。第一版及其提交保持不变。

## 一、系统边界与研究主线（P01–P04）

研究集中在四层 Memory Attention。条件 F0 保持 4096 Token，SCMA 选择 Top-128 个 4×4 Block，得到 2048 个条件 Key；S64 只用于选择评分，正式 Cross 始终使用 4096 Query。F7 的动态尾包含非条件历史、recent 与 pointer，不能与条件 Bank 或当前帧混同。

研究从空间连通性开始，经跨帧复用和 Profiling，转向主矩阵成本。CAT、CFA 与 K01 的完整负结果促使研究放弃“不规则切碎大矩阵”，改为在成熟 Dense 内规则减少 Self Q 行。

## 二、CAT：几何规律与执行性能（P05–P11）

CAT00 在 Val30、61 对象的 14,228 个事件上测量 4/8 连通、最大分量、Row-run 和时间/层间 Jaccard。4 连通平均 8.49 个分量，最大分量占比 0.794，时间 Jaccard 0.878，层间仅 0.612。真实分布图和 CAT00V 拓扑浏览同时展示紧凑与破碎案例。

CAT01 将 72 个正确性捕获与 12 个性能 Case 分开。D/Q/KV/H 均保持四线程总预算，数值和 SMR 顺序通过，但 12/12 性能 Case 更慢。全局 Softmax 可通过局部 m/l/z 稳定归并保持数学等价，却不能消除 Gather、Pack、多调用和归并开销。Token-major 中一个 4×4 Block 是四个短连续段，逻辑连通不等于物理连续。CAT02AR 将规划从 18.42 ms 降至 1.30 ms，六个真实例仍无净优势；旧 CAT02A 指定身份保持 UNVERIFIED。

## 三、KVR、TIR 与主成本重审（P12–P21）

KVR 缓存完整 Projection 后条件向量：R1 为 Post-RoPE K，R2 为 V，R3 为 K+V，R4 为完整 K 加 lazy V valid bits。六视频中 R1 平均改善 1.963%，R4 平均 1.593%，但 bike-packing 命中率最高却退化，drift-straight 命中率最低却收益最大，说明命中率不是性能。最终 RCR08 不启用 KVR。

CAT-TIR 以 bitset XOR 保持交集槽位并更新变化 Block，逻辑条件写入从 1056 降至 164.28 MiB；局部 Pack 约省 0.93 ms/帧，但完整 Replay 区间跨零。B2 仅复用 SMR ID 索引，Feature Gather、Position 和输出成本仍保留。

Profiling 显示 QK+PV 约 429 ms，是主要成本。CFA01 以 Query 对完整 Key 的 Softmax 支持检验依赖假设；Q 相似、Top-K 重合与共同 Attention Mass 是不同量，48 个组合均未过门。CFA02.1 修复重复 Output Projection 后，72/72 数值通过，但 216/216 正式配对更慢。K01 的 CPU Host 和 GPU Triton 研究代理也均慢于成熟 Dense，不能外推为 Mate 80 Kernel 结果。

## 四、规则 Query 减量（P22–P27）

Q50/Q75 在 2×2 网格中选择代表 Query，K/V 保持 4096，输入 QKV Projection 与 RoPE 全量，代表输出只做一次 Output Projection，再恢复投影后更新 U 并加原 residual。

原 Q50 在 soapbox 上 J&F 损失 1.857011 pp，Q75 损失 0.430174 pp。Q75 六视频平均损失 0.109 pp，但 PC 严格稳定门 FAIL，Mate 80 E2E 区间跨零。RCR05 的 F/D/I 分别采用固定锚点、依赖切分和行内插值；局部平均误差改善并未转化为视频质量，三方案均失败，性能阶段 NOT_RUN。

## 五、二维恢复（P28–P31）

Q50-R1 保留主对角 A/D，B/C 均恢复为 `(U_A+U_D)/2`；它不是双线性插值。R2 使用真实四邻域，边缘按实际邻居数归一。恢复对象是投影后更新，不是 Q/K/V、Attention 权重或 residual。

49,152 行真实诊断中 R1/R2 的 Mean/P99 均改善，但 R1 有 28.32%–34.03% 点比 R0 更差，最大误差反例保留。R1 六视频 J&F 84.826927，相对 P1 −0.045846 pp；R2 仅两视频且没有一致性能优势，因此按覆盖、简单性和净收益选择 R1。

## 六、最终 Mate 80 证据与边界（P32–P36）

四臂 E/S/Q/R 分离 P1+B2、Q75 与 Q50-R1 的贡献。R 的 Self Q 为 2048，Self K/V 和 Cross Q 保持 4096。E→R 完整 MA 降低 17.909509%，4/4 轮正向；E2E 降低 7.365959%。六视频 S/Q/R J&F 为 84.815878/84.682804/84.755722，R−S −0.060156 pp。

报告同时保留 kite-surf 绝对质量 44.361152、F49 和 F45 的显著单帧下降、R 高于 Q 的 HWM、n=4 探索性规模与约 10 秒/帧的非实时边界。P35 提供六视频任意帧六面板对照、逐帧指标、图片缩放、独立播放和合集；E 仅覆盖 dog、soapbox、kite-surf，其余明确 DEFERRED。

结论：R 是当前最优研究候选，不是生产部署完成或全量质量验收。所有历史失败、停止规则与 UNVERIFIED 项保持原状。
