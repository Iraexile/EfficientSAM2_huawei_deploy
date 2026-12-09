# CAT-TIR-01：跨帧增量 Packing 与槽位计划复用

**状态：PC 研究已完成，净收益未证实，等待人工科研审核。** 本轮没有把逻辑写入减少或一个有利的总耗时均值当作加速结论。原 CAT-02A-R 保持 PARTIAL；未创建正式 GACP Claim／Approval／Result。

## 1. 任务、来源与测量范围

任务来自 [Issue #20](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/20)，Issue ID `6888513262`。P1/Phase-B 来源 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`；B2 来源 `857f330d357904c57cf3583038458d156295e51d`。P0 拓扑采用 CAT-00 `ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a` 与 CAT-00V `f1f5cd671b6a3a44475012f8526a0fc4a2d3bc3e`；72 个孤立 P1 快照来自 CAT-01 manifest。连续 P1 资产沿用 [KVR-01.1](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/blob/019639c7a761c401744405da93b1cbc85a312905/pc/structured_memory/kvr011_six_video/KVR011_REPORT.md) 的六视频对象 1、F7–F17，原始私有 Tensor 和采集 Manifest 未入库。六个采集 Manifest 的 SHA、状态和逐帧条件版本检查见 `evidence/continuous_source_audit.json`。本轮调用的 KVR `run_replay.py` 文件 SHA-256 为 `f9422fc011e17447bc02fb03b6115ed5a7d0fee4eafad56f657300d9f525a4d5`。

`gacp bootstrap/recover` 对仓库 API 报 `NETWORK_UNAVAILABLE`，本轮恢复为 partial、`executable:false`；依据用户对本 Issue 的人工执行和普通 GitHub 写入授权开展 PC 研究，不把人工 Issue 冒称为已验证的正式 GACP Task。历史 CAT-02A-R 档案曾记录仓库 ID `1470223827` 与协议源 `Iraexile/GACP@7cb657f255f51423e608fca3f0fa49d08f4b9202`，但本轮 CLI 未能独立复核，当前 verified 状态仍为 unverified。

**边界：** 四层串行 Self-Attention → 动态 S64 Selector → compact Cross-Attention → FFN → recent；CPU FP32、四个 intra-op/一个 inter-op 线程，保留真实当前 Q、动态历史、recent、pointer 及每帧实际 128 Block。共享的 R3 Bank 初始化单独计时并计入累计成本；帧计时包括索引/校验、真实 CPU 写入、全部四层 Replay 和同步。输入文件读取、模型初始化和资产采集不计时。不是在线 B2 闭环、完整模型 E2E、Val30 质量、GPU 或 Mate 80 性能。

## 2. 第一关：实际可省工作

KVR R3 在每帧复用同对象/层 F0 派生的 post-RoPE 完整 K 和已投影完整 V，但仍对已选 2,048 条件 Token 每帧执行 K/V `index_select`，随后与动态 Memory `cat` 并用于完整 QK/softmax/PV。投影 FLOPs 属 KVR Bank 收益，**不是本任务收益**。动态尾部长度从 5,144 增至 5,180 Token，每帧都要重新投影、搬入及计算；不能复用旧 logits、softmax、输出。Phase D Selection Table 是历史 SMR 的 204 Token 直接索引，不是条件帧 128 Block 的跨帧紧凑 K/V 缓冲；CAT-02A-R 的直接索引 Attention 则说明“不 Packing”本身是竞争性方向。

同一个 R3 Bank 下设置四组：

|组|条件准备|Buffer/执行|
|---|---|---|
|T0|KVR R3 原有每帧完整 `index_select+cat`|当前强基线；原升序 Token 顺序|
|T1|每帧对 128 Block 全量写入|与 T2 **同一固定槽位映射、同一 Attention 计算**，隔离 payload 增量|
|T2|4×uint64 bitset XOR；交集保持槽位，删除释放槽位，新增写入 K/V|128 槽滚动状态；变更超过事前阈值 32 Block 或版本失效则全量重建|
|T23|L0/L1 用 T0，L2/L3 用 T2|检验按层路由，非从其他批次拼接估时|

T0 是**同一 R3 完整投影 Bank 下**的既存强对照。KVR-01.1 的历史六视频结果中，R1 比 R3 更稳定，但使用不同的 V Projection/Bank 路径，且不是本次同批次计时；因此即使 T2 偶然超过 T0，也不能宣称超过所有 KVR 策略。
`nT1/T2/T23 预分配 K/V 最大容量，条件区固定 2,048 Token，动态区每帧使用真实长度。T1/T2 的槽位顺序可与原升序 Token 顺序不同；K/V 按同一置换，全局 Softmax 在实数下不变。recent 区保持原尾部次序。实际浮点差异通过数值检查，未宣称逐位等价。初始帧完整建槽；每次先验证 128 个唯一合法 ID、Bank 的对象/层/条件输入、权重、RoPE、dtype、layout、generation 键，再写载荷，成功后提交映射；写入异常使缓存失效，下次重建。对固定 128 选块，删除数等于新增数，释放槽与新增块一一配对，归纳维持覆盖、唯一性和双向逆映射。异常、全替换、同集、版本/对象/层切换的控制测试见 `p1_snapshot_summary.json`。

固定 anchor 若每帧从 anchor buffer 重建，至少复制 128 Block 后再替换 anchor 差异；若直接更新上一帧 buffer，则实际参考就是 rolling。现有执行计划只有简单索引/槽位表，没有已证明值得增量维护的 Geometry/Frontier 计划。因此不为固定 anchor 建独立计时组，也不把经典槽位缓存称作新颖并行计划算法。

## 3. 全量 P0 与连续 P1 差分

原始逐帧数据分别见 `evidence/p0_frames.csv`、`continuous_p1_deltas.csv`，两类来源不混用。P0 为 Val30/61 对象/14,228 事件；P1 为六视频/264 事件、每层 60 个相邻帧更新。

|层|P0 rolling 平均新增|P0 anchor 平均漂移|连续 P1 rolling 平均新增 / 最大|连续 P1 anchor 平均漂移|
|---|---:|---:|---:|---:|
|L0|11.74|33.68|11.80 / 28|20.12|
|L1|19.10|38.38|19.92 / 38|29.53|
|L2|2.17|6.26|2.70 / 9|3.73|
|L3|2.19|9.72|2.00 / 5|3.60|

六视频四层 264 次准备若每次全写：33,792 Block；rolling 共写 5,257 Block，逻辑条件 K/V 写入从 1,056 MiB 降至 164.28 MiB（**84.44% 逻辑减少**）。此数不包含每帧动态尾部、Bank 读取、Tensor API 的其他复制或物理 DRAM 事务，也不是速度。P1 的阈值 32 只在 L1 的 4 次更新触发（其余 24 次为六视频四层首次建槽）。所有突变及 P0 高变化尾部均保留在逐帧 CSV。

## 4. 正确性

六视频连续 P1 四方案共 **1,056 条层级数值记录**。Selector 的每帧 128 ID 与原 P1 捕获逐项一致；T1/T2 条件 K/V 按原 Token 身份恢复严格顺序后与完整 Bank 读取逐位一致。最大四层 MA 输出绝对误差 `1.7166e-5`，Cross-Attention 输出 `1.0014e-5`；同 CPU 后端 T1/T2/T23 对 T0 的 recent **原始分数**最大绝对误差 `4.5776e-5`、mass `7.45e-9`，Top204 集合与排序全部一致，非有限值 0。统一 `atol=rtol=1e-4`，未放宽。四个较新视频对采集时独立 SMR 的 Top204 集合全部一致，但内部排序有 3 个事件的跨后端差异（四方案共 12 条记录），最小边界间隔 `1.30385e-8`；这是既有 KVR 差异，不冒充同后端错误。旧两视频的独立 SMR mass 资产为 **MISSING**，未补造。72 个非连续 P1 快照另做补充：最大输出误差 `4.65e-6`，recent raw 分数一致，不能代替连续检验。

## 5. 四轮平衡计时与因果边界

每视频预热四方案一次；四轮顺序为 `T0,T1,T2,T23` / `T1,T23,T0,T2` / `T2,T0,T23,T1` / `T23,T2,T1,T0`。每轮每方案冷建相同 R3 Bank 和本方案槽位，再按 F7–F17 连续执行。总计 **1,056 条逐帧、4,224 条逐层计时、24 个视频轮次配对**。原始数据、顺序、累计曲线与完整分项在 `evidence/performance_raw.csv`、`performance_layer_raw.csv`、`paired_rounds.csv`、`cumulative_by_n.csv`。两次早期试运行因补全逐层计时和 T23 消融而中止，保留在 `evidence/failures/`，不进入正式汇总。计时前没有观察到其他 Python 进程；CIM 命令行枚举不可用，此限制见 `timing_preflight.json`。

以下均为同轮 11 帧**累计总耗时差**，正值表示右侧方案更快，含初始化。区间按六视频重采样 10,000 次，仅探索性；不宣称统计显著。

|对照|24轮均值 / 中位数|正向轮数|视频级 bootstrap 95% 区间|判断|
|---|---:|---:|---:|---|
|T1 − T2|−9.74 / +4.36 ms|12/24|[−141.54,+76.90] ms|逻辑少写未转成稳定全路径收益|
|T0 − T2|+110.42 / +57.33 ms|17/24|[−0.68,+279.38] ms|方向受漂移与异常值影响，不能宣称胜过强基线|
|T0 − T23|+83.30 / +16.40 ms|16/24|[−66.19,+304.22] ms|按层策略未建立稳健优势|
|T23 − T2|+27.12 / +33.93 ms|17/24|[−24.56,+67.01] ms|L0/L1 保留 T0 未显示稳定更好|

T0−T2 六视频四轮均值（ms）：bike-packing +506.21、dog +46.95、drift-straight −59.51、goat +65.06、kite-surf +63.76、soapbox +40.08。`bike-packing` 单一轮 T0−T2 为 +2,056.59 ms；去掉该视频后等权均值只剩 +31.27 ms。drift-straight 同轮组合有共同强漂移，T1−T2 从 −1,789.96 到 +987.51 ms。不能由有利均值推定算法净胜。T0−T2 只有 goat 在 N=5 起四轮均持续为正；其余视频至 N=11 没有持续四轮正向交叉，长期 break-even 未知。

同槽位 T1→T2 的平均 `pack_ms` 差在 L0/L1/L2/L3 为 +0.198/+0.194/+0.239/+0.299 ms，四层合计约 **0.93 ms/帧**；这是可观察的局部准备收益。整帧约 0.6–0.7 s，Selector、动态尾部和全量 Attention 仍在，当前成本差小于总路径波动。每帧物理 DRAM 流量、Cache 命中与硬件占用为 **UNKNOWN**，不能把逻辑字节当物理字节。四方案 R3 Bank 初始化均值分别为 T0/T1/T2/T23 的 8.59/8.85/8.61/8.14 ms，已计入累计；各方案首帧的槽位载荷写入计入 F7 帧耗时。原 R3 Bank 为 32 MiB；T1/T2 额外固定缓冲容量 56.47 MiB，T23 28.23 MiB。进程观测到的最大 RSS 约 1.65 GiB。进程 RSS 受模型、分配器和前序方案影响，原始采样保留，不能直接解释成方案独占峰值。细分 `metadata_ms` 是 bitset/映射的一部分，`payload_ms` 是条件 K/V 的 PyTorch `index_select+index_copy_`；`pack_ms` 还含动态区 `copy_` 和校验。API 层写入字节与硬件总线事务不等同。原始 CSV 中 `logical_dynamic_tail_write_bytes` 仅是诊断性近似，T0 填 0、其他方案按 compact 载荷估算，口径不对称，**不参与**方案比较或物理流量推断。

## 6. 研究判断

Bitset+固定槽位+滚动基准**在真实动态选择下正确可行**，且显著减少条件 payload 的逻辑重写。固定 anchor 重建在本数据和当前消费者上没有优势；若只保留 anchor 计划但更新当前缓冲，算法退化为 rolling。当前 Python/PyTorch CPU R3 路径有约 0.93 ms/帧的局部 pack 差，但没有跨六视频稳定的完整 Replay 净收益；按层只优化 L2/L3 也未建立优势。高 Jaccard 或低新增数不足以决定路由，额外 28–56 MiB 缓冲、动态尾部复制、共同 Attention 和测量漂移都必须计入。现阶段不建议将此原型推进生产或与 KVR 收益相加。

若后续要继续，先在实际可持续消费固定条件槽位的后端确认重复物理 Gather 是否为瓶颈，并测同核/同 Bank 的硬件传输与同步；再考虑把 mapping 更新移到原生代码或 GPU resident table。此为待证假说，不把本轮常规缓存技术宣称为原创 CAT 算法。保留全部正负结果及失败记录，等待科研审核，不自行启动 CAT-02B、正式 CAT-03 或真机联合实验。
