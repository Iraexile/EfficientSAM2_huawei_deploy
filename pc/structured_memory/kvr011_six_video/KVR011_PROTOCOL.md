# KVR-01.1 冻结实验协议

## 1. 目标与边界

本实验按 Issue #18 补齐六个预选 DAVIS 2017 Val 视频的 PC Replay，研究 R0–R4 条件 K/V 缓存的数值等价、实测延迟、跨帧摊销和跨视频差异。不要求正向收益，不设置最低加速门槛，不依据结果更换样本或删除轮次。

Replay 不是在线因果质量、原生 SCMA、B2、Mate 80、CAT 或 E2E 证据。正式实验不占用 Mate 80，不与 Astra 的正式 PC 计时并行。

## 2. 固定输入与样本

- KVR-01 远程固定 Commit：`300ff1a922b0216fd6fe70779713bac856a8e6c7`。
- 父提交：`30c52f836c8e7267fca55d06081ff9773716f0f2`。
- Tree：`7098c1e46fa862c2db4cceb96c9901291139eb8e`。
- 固定报告：`pc/structured_memory/kvr01_pc_reuse/KVR01_REPORT.md`。
- 报告原始字节 SHA-256：`597f1256b08741f9eb6905340a69dfebe99c450f86c6e2daff6ef9a3c501779a`。
- 本地等价提交 `123bd8b10d121303ab0394c3cf5d0c85f3b9eb97` 的父提交和 Tree 与上述远程 Commit 相同；SHA 差异仅保留为提交身份事实，不混称同一 Commit。
- CAT-00 固定 Commit：`ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a`。

六个视频及对象均为 CAT-00 预登记对象 1：`dog`、`bike-packing`、`drift-straight`、`kite-surf`、`goat`、`soapbox`。旧批次仅含 `bike-packing`、`drift-straight`；新批次仅补 `dog`、`kite-surf`、`goat`、`soapbox`。新采集均为各自独立 P1 因果 Run，首帧 GT 初始化，保存 F7–F17 的真实 Replay 输入，不与旧 Run 或 P0 资产混合。

## 3. 冻结算法与数值门

- R0：同帧 P1 复用，无跨帧缓存。
- R1：完整 Post-RoPE K。
- R2：eager V。
- R3：eager K/V。
- R4：完整 K + lazy V 固定容量及有效位。

保持动态 S64、128 个 4×4 Block、完整 4096 正式 Query、原始位置/RoPE、动态尾部和全局 Softmax 语义。不得加入 CAT、布局变化、额外 Token、剪枝、精度变化或 kernel 替换。

同后端数值门固定 `atol=rtol=1e-4`，保留逐位一致、最大绝对误差、Relative L2、violations 和非有限值。每个视频沿用 1,916 项变体检查、176 次动态 Block ID 比较、44 次 CPU R0 对采集 P1 Block ID 比较及 11 项缓存失效检查。

新增流式 recent SMR 诊断：对 4096 个 recent score 的最后一维执行 Softmax，沿 4096 Query 求均值，Top-204，并分别保存排名顺序与 canonical ascending IDs。采集时与真实 FIFO 最新 mask 做集合核验；CPU Replay 中比较 R1–R4 与 R0 的质量、排名和集合，记录 Top-K 边界间隔。采集 GPU 与 CPU 的 SMR 对照标为跨后端诊断，不用事后放宽容差掩盖差异。旧两视频若没有同等流式资产，明确标为 MISSING，不伪造补证。

## 4. 正式性能协议

- Windows PC、CPU、FP32、4 intra-op / 1 inter-op、`float32_matmul_precision=highest`。
- 每个变体在正式计时前预热一次。
- 每视频三轮，顺序为 `R0→R4`、`R4→R0`、`R0→R4`。
- 每轮每个变体重新初始化 Bank，连续执行 F7–F17，共 11 帧。
- 新四视频预计 `4×3×5×11=660` 条正式逐帧记录；六视频合计 990 条。
- 初始化单独记录并计入累计成本；输入加载和进程内存采样不计入帧延迟。
- 测量边界为四层串行 Self-Attention + S64 Selector + compact Cross-Attention + FFN + recent，不是完整模型 E2E。
- 保存全部原始记录、轮次和执行顺序。旧新批次分开标识，不将旧数据冒充同批测量。

计时前后检查其他实验进程；若发现 Astra 正式计时或环境明显冲突，暂停正式性能运行。记录可获得的系统负载、频率、温度和内存，缺失项标 UNKNOWN，不虚构物理流量。

## 5. 统计与机制分析

逐视频报告含初始化累计净收益、三轮配对差、Mean/SD、P50/P90、正向轮次、稳态帧、短暂及持续交叉点。P50/P90 的统计单位明确为逐帧样本或三轮累计值，不把帧当作独立视频样本。

六视频汇总以视频为统计单位：先对每视频三轮取均值，再报告等权均值、中位数、范围、视频间 SD、正收益视频数及探索性视频级 bootstrap 区间。另做 R4 相对 R1/R3 的增量对照，旧新批次敏感性分析单独给出。

结合 P0 拓扑与真实 P1 Replay 的累计并集、首次出现数、V miss、准备路径、缓存管理、分配、有效载荷和运行波动解释机制。共同 Attention 的残余变化只作为残差报告，不默认由缓存导致；命中率、理论 FLOPs 和逻辑字节均不替代延迟。

## 6. 交付与停止

交付独立 `KVR011_REPORT.md`、复现说明、源码、公开 CSV/JSON、逐视频累计与逐轮图、视频级汇总、机制表、失败记录及 Manifest。历史 KVR-01 报告和原始记录不修改；旧结果复制件需保持原始字节一致。

原始 Tensor、模型、数据集、预测、凭证和本机绝对路径不得公开。完成后固定 Commit、远程回读报告原始字节 SHA-256，并在 Issue #18 发布 `ordinary-artifact/v1` 普通成果回执。随后停止，等待科研审核，不继续 KVR-02、不启动 KVR-03 或 CAT 联合实验。
