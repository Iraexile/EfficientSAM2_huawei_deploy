# CFA-02 v1.0 冻结执行协议

任务：Issue #24。独立 PC 研究，基线 Commit `d1a5e210bd2e3e9a5385e52eed0dac78c510745e`。不修改 SCMA/P1/B2 冻结路径，不连接手机，不开发新 Kernel，不创建正式 GACP Claim/Approval/Result。

## 输入与正确性

- DAVIS2017 Val 六视频：bike-packing、drift-straight、dog、kite-surf、goat、soapbox；对象 1；F07/F08/F17；四层，共 72 层状态、294,912 Query。
- 复用 KVR-01/KVR-01.1 原始 P1 captures。逐文件核验 SHA-256、字节数、Shape、dtype、源文件和 Checkpoint；F07→F08 是唯一相邻对，F17 独立。
- 执行前实检：dog/kite-surf/goat/soapbox 的原始捕获存在；bike-packing/drift-straight 原目录已缺失，现存 KVR-02 原生捕获 schema 不同且不含原参考输出，不能混用。按 Issue 规则登记这两个视频 MISSING，不重采集；实际矩阵以可验证四视频为上限，A/B/C 不得冒称六视频完成。
- 串行全 MA 使用 CFA-00 CPU SDPA 强基线；对拍采集 MA、Cross 和 S64，`atol=rtol=1e-4`。recent 反馈由独立 capture 提供，不从当前诊断输出伪造。
- Query chunk=64，FP32 全 Key Softmax，跨状态不同时物化完整矩阵。块质量按原 64×64 坐标归约，平手按绝对 Block ID 升序；τ=1 强制全块。

## A：全量依赖与固定分组

- 全 72 层、全部 Query；Key 边长 2/4/8/16；τ=90/95/97/98/99/99.5/99.9/100%。
- 主空间诊断：4×4 Key，τ=95/99/99.5/99.9%；Top64 另测。方向水平、垂直、两对角；距离 1/2/4/8/16/32；边界不环绕。每方向/距离/状态从合法 pair 以 seed 20261209 和固定状态索引抽取至多 1024 对，记录实际 n。
- 固定分组：4×4 Key、全部 τ，Query 正方形边长 1/2/4/8/16/32/64；矩形 2×4、4×2、4×8、8×4、8×16、16×8 在 τ=99/99.5/99.9%；Key 2/8/16 仅在 τ=99/99.5/99.9%、Query 边长 4/8/16。
- 公开每状态支持数 P05/P50/P95/min/max、困难样本、固定组 union/intersection、C/C_dense、rho、逻辑 Token 加载、组数和形状。私有逐 Query mass/support 留本地并记录 SHA。
- 使用 CFA-01 的 128 个评估 Query 复核 90/95/99% 支持统计及 Top64 相邻配对；口径差异单独解释。

## B：空间组合优化

- L2/L3、六视频全部 18 帧状态；4×4 Key；τ=99/99.5/99.9%。
- 16×16 macro-region，不跨 macro；2×2 原子 Query cell；g=4/16，g=1 为固定诊断。
- B0 Dense SDPA；B1 单 Query Oracle 代理下界；B2 固定网格；B3 四叉树 DP；B4 轴对齐递归矩形 DP；B5 固定网格+边际迁移；B6 选同组数下代理成本较低的 DP 初始+迁移，离线同时保留两种 DP+迁移结果。
- DP 叶成本为原始 Query 数×union Block 数。只声称各自递归划分和代理下最优。保留 backpointer、确定性 tie-break，小网格独立穷举对拍。
- 迁移只移动有相邻其他组的边界原子 cell；双方非空、原组保持 4 邻连通、组数不变；只接受严格 ΔC<0。选择最大降幅，平手按 source/target/cell ID。每 macro 最多接受 10×64=640 次；截断不得称局部最优。增量引用计数与全重算对拍。
- 4×4 atom、8×8 Key 敏感性在主矩阵完成后才考虑；资源不足则 NOT_RUN，不牺牲主矩阵。

## C：最小执行与质量阶段门

- 代表阈值预先固定 τ=99.5%。候选至多两个：一个固定网格，一个自适应。固定候选在 g=4/16 中选六视频 L2/L3 等权 C 较低者；自适应在相同组数下选 B3/B4/B6 的 C 较低者，若与固定划分相同则选次低非相同方法。选择记录和被淘汰结果全部保留。
- 用现成 CPU SDPA、真实 Q/K/V Gather/Pack、组内独立 Attention 和输出 Scatter；不平均 Query、不共享组内权重。先验证 τ=100% 等价、覆盖、原坐标和 Scatter。
- 全部 18 固定状态，L2、L3、L2+L3；预热后 3 轮 ABBA，CPU FP32 intra=4/inter=1。报告 Self 和四层 MA；无同边界 E2E 则 MISSING。预计算执行与 Oracle 获取/规划分别计时，并报告包含二者的总时间。
- 若所有候选在全部三种层配置、三轮配对中均慢于 B0，或真实执行无法通过结构/数值门，则停止，不开展完整因果质量；H3 记为“理想分组执行未显示降时潜力”，完整质量 NOT_RUN。否则按 Issue 对至多两个候选执行六视频完整序列独立因果质量，主约束为六视频等权 J&F 相对同路径 B0 下降不超过 1.0pp。
- 不以理论 C 或排除 Oracle 的时间宣称在线加速，不挑选正收益帧，不设置最低加速门槛。

## 停止与公开边界

非有限值、支持包含失败、错位、重复/漏 Query、增量代价不一致先修复；无法修复则停止对应阶段。保留全部正负结果和失败。公开文件不含原始 Tensor、模型、数据、预测、凭证或本机绝对路径。完成后独立 commit/push、远程回读和 ordinary-artifact/v1 回执，然后等待审核。
