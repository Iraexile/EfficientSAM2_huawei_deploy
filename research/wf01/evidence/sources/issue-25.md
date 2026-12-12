# K-01：Dense Self-Attention Kernel 基础执行效率研究

用户已确认本轮 grill-me 决策并委托 Kimi。沿用人工 GitHub Issue 交接；非正式 GACP Task/Approval/Claim/Result，不自动领取或推进协议状态，实际执行由用户在 Kimi 会话启动。仅授权 K-01，不启动 K-02/03，不连接 Mate 80。

## 1. 研究目的
此前 CFA-02.1 中分组稀疏 Attention 全部性能退化；CAT-02A-R 直接索引 GPU 原型亦未超过成熟 Dense 对照。先排除稀疏性与依赖预测，理解现有 Dense Kernel 的计算粒度、循环顺序和数据复用，建立可竞争的执行基础。科学问题是不同执行组织为什么快或慢，而不是从零造轮子或追求任意加速幅度。允许否定假设、负结果和有证据的有限迭代。

## 2. 固定证据与研究边界
- SCMA 工作基线 U50-S64-P1+B2：P1 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`；B2 `857f330d357904c57cf3583038458d156295e51d`。核查真实代码/图与 dispatch；不要假设完整合并、Val30 综合验证或 PC Replay 等于原生 B2。
- CFA-00 #22：`17fcb4191d091e67672b4cbf6384884b51f49824`，`pc/structured_memory/cfa00/CFA00_REPORT.md`；CPU Flash SDPA 已有 45.39→38.00 ms 单层 L0、681.45→653.91 ms 四层 MA 回放结果，非本轮新增结果。
- MA-PROF01 #21：`45e582d4deda400733c8911b0212757e0fdd3b3f`，`pc/structured_memory/ma_prof01/MA_PROF01_REPORT.md`。
- CFA-02.1 #24：`4af867abb440cb72a2cfca6596fe6b83d20edc10`，`pc/structured_memory/cfa021/CFA021_REPORT.md`；保留负结果及双重 Output Projection 修复。
- CAT-02A-R #16：`b2665580e7fbaf2daa53004fd75cf44d54e7be26`，`pc/structured_memory/cat02ar/CAT02AR_RESEARCH_REPORT.md`；继承已有 Triton/GPU 代码与资源限制、负面证据。它是 Cross Attention 原型，不能直接冒充 Self 基线。
- KVR-01.1 `019639c7a761c401744405da93b1cbc85a312905`、CAT-TIR-01 `50efd174c3824ca6cb337c9212e39fa95842d2ae`：已有 Bank、Packing 研究。本轮固定现有 token-major 物理布局，不做 Block-major、布局转换优化、Projection 融合或跨帧缓存改造。
- 原始 EfficientSAM2 保留历史参照；冻结 SCMA 为模型主基线；PC 当前 P1 replay 如缺 B2 必须标注。仅针对当前帧完整 Self Attention（真实构型单头 d=256、4096 Q/K、scale=1/16），固定 Q/K/V、RoPE、精度和全部有效交互；Output Projection 仅一次，其他 S64/Cross/FFN/SMR 不变。使用原始 FP32 口径，禁止靠降精度获得不公平收益。

## 3. 实施顺序（简洁、最小实证）
A. 源码审查：沿冻结路径追踪 Projection/RoPE→Self Attention→Output Projection，核实实际 PC CPU/GPU 与原生实现关系、shape/stride、后端 dispatch；读取对应版本 PyTorch CPU FlashAttentionKernel.cpp（历史 PyTorch v2.11.0），以及 CAT-02A-R 真实代码。说明 Tile、线程分工、QK/PV、Online Softmax (m,l,z)、临时空间、循环和重复读取。找到可继承的修改位置，不编写完整通用库；若构建成本高，明确最小可运行替代及边界。

B. 建立同输入基准：原 P1 Self Dense、成熟优化 Dense（CPU CFA-00 实际 Flash SDPA；GPU 核实真正可用的优化后端，不能把 Math SDPA 称 Flash）、继承/修改后的 Dense。PC CPU 主线，PC GPU 可并行探索（核实 RTX 5070 Ti 等实际环境）；两者独立比较，不强制相同 Tile 或同步推进。使用已有真实 CFA/P1 post-RoPE QKV，按计时前固定的规则挑选少量代表样本（建议至少两个视频、含 L2/L3，适当早层对照），不用重采集全部数据。缺资产如实记录。合成输入只用于机制验证。CPU 沿用 FP32 四线程 inter-op 1；GPU 记录真实数值模式、同步、后端限制。

C. 在 Dense 条件下做有信息量的 Tile 扫描和循环组织比较。考察 Query-major、KV-major、Hierarchical Tiling（三者均纳入机制研究，尽可能最小实测）；候选 Bq=16/32/64/128/256，Bk=16/32/64/128/256/512，批内 KV 复用规模 r=1/2/4/8/16，依据硬件限制分阶段挑选，不做全笛卡尔积，不把参考参数当最优。区分逻辑依赖 Block 和 Compute Tile；同一批 KV 共享的假设必须有真实实现支持。KV-major 需正确维护/归并 Online Softmax 状态，状态读写与同步计成本。若某种组织不能实现，记录具体阻碍、已尝试内容，不能用模拟冒充实测。避免 Host 多独立 SDPA/GEMM 冒充 Kernel 内部调度。优先继承已成熟实现与最小改动；不重造库，不追求大规模 profiling。

D. 数值先行、再计时：完整 Attention 同一输入，与显式 Dense 及实际成熟后端对拍，沿用 atol=rtol=1e-4，记录最大绝对误差、relative L2、violations、非有限值、bitwise 与否；特别验证不同循环次序/分块归并，不重复投影。必要时检查完整 Self 输出和下游固定状态，未覆盖标明。保持全局 softmax，禁止截断 Key 或 Query。预热、至少三轮合理配对交替、保留所有原始样本、P50/均值和波动；GPU 同步正确，区分编译/初始化与稳态。避免同机重载干扰。计时边界至少 post-RoPE QKV→Attention 输出，包含所有新增组织、分配、临时写入、同步/归并；可选小规模完整 Self/MA replay 复核，不冒称 E2E。对实际执行的 QK/PV 形状、padding/重复计算及 FLOPs 做会计，逻辑数据搬运量含状态读写、重复 KV 加载与新增复制；不将其冒充物理 DRAM/cache 流量。真正无法解释时再做针对性硬件 profiling；其他计数 UNKNOWN，不单独开展 Roofline 项目。

## 4. 停止与下一阶段（不在本次执行范围）
判断哪些执行机制值得进入 K-02、哪些没有依据继续。只优化 Dense，不能依赖稀疏率来掩盖自定义核低效；不设置任意最低加速比例，负面结果保留，遇到平台障碍可 PARTIAL/BLOCKED。完成最小实证和有依据的有限复验后停止等待科研审核。
后续 K-02（未授权）：人工匹配保留比例的连续/规则分块/随机/空间局部支持与真实 CFA Oracle；K1 逐 Query 独立支持、K2 Tile 共享并集（改变支持）、K3 共享并集+逐 Query Mask（与 K1 数学等价）、K4 Dense；区分有效/实际计算与额外索引开销，建立稀疏度—延迟曲线；在线 Selector 暂时隔离，最终必须计入。K-03（未授权）：候选接入 SCMA，六视频独立因果质量（J&F 绝对下降≤1个百分点）与实际延迟，之后再考虑 Mate 80。不得用 Oracle replay 或局部延迟替代部署结论。

## 5. 交付
建议独立分支 `kimi/k01-dense-kernel`，成果目录 `pc/structured_memory/k01_dense_kernel/`。交付一份 K01_REPORT.md（源码证据、执行机制、数值/真实延迟对照、计算/逻辑字节、负结果、适用边界与下一步建议），最小修改代码与复现脚本、固定样本身份及原始计时/数值 CSV/JSON。不堆文档，不改冻结基线、不合并，不上传私有张量/模型/数据集/凭证。按用户授权 commit/push 并远程回读固定 SHA、报告路径及原始字节 SHA256，在本 Issue 附 ordinary-artifact/v1 回执，说明覆盖、失败和缺失。完成 K-01 即停止，等待 ChatGPT 审核。
