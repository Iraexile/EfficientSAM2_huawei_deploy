# RCR-01：规则化 Attention 计算减量的最小可行性研究

用户于本轮研究回顾后明确同意交给 Codex 并发布任务。沿用普通 GitHub Issue 人工科研交接，不创建正式 GACP Task/Approval/Claim/Result，不自动领取执行；由用户在 Codex 会话启动。本轮只做证据恢复、最小可行性实验和研究决策，不做生产集成。

## 1. 研究问题与决策

从 CAT 到 K-01 的证据表明，空间连通性、跨帧缓存、增量 Packing 与不规则支持稀疏化并未稳定解决主体耗时；继续重新实现通用 Dense Kernel 性价比低。现在转向一个更直接的问题：**能否利用 EfficientSAM2 的数据结构减少真正参与 Attention 的 Query 和 recent Memory Token 数量，同时保持规则矩形 GEMM / 成熟 SDPA、全部输出空间位置及可靠的后续 SMR 反馈？**

停止当前 CAT 几何/DP 分区、CFA 不规则分组、通用 Dense Kernel 重实现；不启动 K-02、不做新布局/缓存优化、不引入新训练或复杂路由器。保留所有历史负结果；R1 与 CFA-00 成熟 Self SDPA 的有限正结果仍是候选证据，不自动并入冻结基线。

## 2. 先恢复已有证据，避免重复工作

工作模型基线 SCMA=U50-S64-P1+B2：P1 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`，B2 `857f330d357904c57cf3583038458d156295e51d`。核查实际可运行路径，不假定 P1 Replay 等于原生 B2 集成。

固定上游报告（仓库目录 pc/structured_memory/）：
- CAT-01 `7c21e3f48254ace07c2ecd93421335247fc52bbd` cat01/CAT01_REPORT.md；CAT-02A `983d0b77084267391f333430d119769f19ee452a` cat02a/CAT02A_RESEARCH_REPORT.md；CAT-02A-R `b2665580e7fbaf2daa53004fd75cf44d54e7be26` cat02ar/CAT02AR_RESEARCH_REPORT.md。
- KVR-01.1 `019639c7a761c401744405da93b1cbc85a312905` kvr011_six_video/KVR011_REPORT.md；CAT-TIR-01 `50efd174c3824ca6cb337c9212e39fa95842d2ae` cat_tir01/CAT_TIR01_REPORT.md。
- MA-PROF-01 `45e582d4deda400733c8911b0212757e0fdd3b3f` ma_prof01/MA_PROF01_REPORT.md：PC 四层 QK+PV 约429 ms，原始 MA 约672 ms；S64 约6–7 ms、K/V Pack 约4–5 ms。独立 recent SMR 诊断不在主路径，不能重复计入。手机历史 MA 约5.1 s 是粗模块边界，尚不能套用 PC 排名。
- CFA-00 `17fcb4191d091e67672b4cbf6384884b51f49824` cfa00/CFA00_REPORT.md（成熟 Self SDPA 正向信号；局部窗口失败、谱集中只为抽样证据、未找到完全相同的 post-RoPE Q 行）；CFA-01 `d1a5e210bd2e3e9a5385e52eed0dac78c510745e` cfa01/CFA01_REPORT.md；CFA-02.1 `4af867abb440cb72a2cfca6596fe6b83d20edc10` cfa021/CFA021_REPORT.md（重复 Output Projection 已修正；预计算 Oracle 仍全负收益）。
- K-01 `b1972e0c03d36185170b7b9ae236b9d523a0c791` k01_dense_kernel/K01_REPORT.md：CPU Host 代理 41.0→64.3 ms、GPU 真 Triton 2.345→6.009 ms，当前路线停止。此前审查指出 accounting 不能把 GPU 片上状态当全局读写；不要求返工 K-01，不把错误字节表当新证据。
- 优先找回队友《EfficientSAM2_Query稀疏化完整实验报告.md》及实际代码/配置/原始结果（CFA-00 已审阅其报告但未独立取得全部资产）。审查 Query 删除、2×2 块预算、恢复机制、Guard、SMR 和因果评价，明确已做/未做/可复用。不复制其实验；找不到的资料标 MISSING。
- #17 KVR-02 真机六视频任务：先寻找本地及远程真实完成记录、原始 trace 和固定版本；ChatGPT 本轮远程未找到最终报告，不将任务定义视作结果。不要重跑54次完整矩阵。

## 3. A：Mate 80 瓶颈校准（最小工作）

先复用已有 native SCMA/P1/B2、KVR-02 trace。核实图 Build / Predict / 布局 / 复制等计时是否嵌套，争取获得互不重复的 Self、Cross、Prepare、FFN、SMR 与其余 E2E 成本。不要求硬件计数器或复杂 profiling。已有证据足够即停止；如确实缺少且设备可用、用户已启动且无其他真机实验争用，允许单视频短稳态窗口（例如 dog-agility F7–17，沿用真实基线）最小低开销外区间测量，记录插桩前后正确性和开销，必要时配对重复至排序足够清楚。不得改变模型/正式语义，不重建框架；无法可靠取得边界、设备不可用或与 Kimi 冲突则标 BLOCKED/UNKNOWN，继续 PC 研究，不要求为完成表格重测全套。

## 4. B：规则化计算减量（核心 PC 工作）

保持真实权重、FP32、原始位置与残差语义，优先复用现有 CFA/P1 真实快照与成熟 CPU Flash SDPA/实际 GPU Dense 后端。CPU 先做，GPU 仅在现有环境和低成本可复用时独立验证。对照实际可用的同后端完整 Dense，不能靠弱基线制造收益。典型构型 Nq=4096、d=256，Self Nk=4096；Cross Nk≈7192–7228，代表性 7228=2048 条件+1020 历史+4096 recent+64 pointer。Self/Cross/FFN/SMR 的边界分别核实。

### B1. Query 压缩与完整空间输出
先审计已有 Query 稀疏化成果，再做最小增量实验。
- 观察真实相邻/代表 Query 的输出更新差异、层差异、边界与困难尾部。CFA-00 抽样谱集中不代表完整矩阵低秩；不必重做其已有数据分析。
- 对同一真实输入减少实际计算 Query，保留完整 K/V；用成熟 Dense SDPA 计算规则的 [Nq',Nk]，低成本恢复 4096 个 Attention 更新位置并按原位置加 residual；不能删掉输出空间位置或重复 Output Projection。先用简单固定空间代表+最近邻/插值恢复，以及一个有明确数据依据的低成本代表策略（可复用队友已有方案）。不要立即设计复杂选择器。
- Self 与 Cross 分开测；Self 先优先验证，不能由 Self 结果推断 Cross。Cross 必须明确 SMR 需要全 Query 的 recent-only softmax 均值；若用代表 Query 近似 SMR，单独比较按覆盖重数加权的估计与全 Query 参考；若保留完整 recent QK 则把该成本计入，不能只测截短 SDPA 并假定 SMR 免费。固定状态分析与真实因果反馈分开。

### B2. Recent Memory 压缩
- 先审计 recent 是否已经被其他历史方案压缩或选择，区分用于当前 Cross 的 recent 表示与用于下一步 SMR 的原始 token/ID 及反馈。查清真实 history/recent/pointer 生命周期和 RoPE/时间位置，保持条件帧、历史、pointer 不变。
- 对 recent 的空间/特征冗余先做最小真实数据诊断，再测试简单规则的 token 选取/代表或聚合（保留真实位置语义；聚合若改变 logits、位置或 softmax multiplicity 必须明确标近似并说明）。固定少量预算，与完整 recent 的成熟矩形 Dense 计算比较。保留原始 recent 候选池与 SMR 的合法索引映射；可以先离线冻结参考反馈来隔离当前 Cross 输出近似，但这不是可部署路径，必须另外报告在线可执行的反馈方案及其全部成本。不要偷用 GT、未来帧、完整 Dense Oracle 或原始基线反馈进行在线选择。
- 优先回答：recent 减量后保留质量、输出误差以及真实延迟是否存在值得追查的折中？若保持 SMR 的成本吞没收益，直接记录并停止。

### B3. 联合仅在单轴有依据时测试
建议预算先用 100% / 75% / 50%，必要时少量25%探查极限；先单轴，再最多一个有依据的联合配置，不做全笛卡尔积、不开展低秩训练或跨层跳过。选择计时前冻结的少量已有真实样本，覆盖早晚层及至少两个代表视频（优先复用固定六视频资产；如有缺失不混入契约不同的捕获）。先固定 Replay，若独立方向无可靠净收益或误差不可接受就停止该方向。可做离线 Oracle 上界帮助判定，但必须与可在线执行的简单策略分开，不计作实际加速。

## 5. 测量与判断（不要复杂化）

- 100% 保留的控制路径必须通过完整 Dense 数值对拍（atol=rtol=1e-4），严格保持 S64、SMR 契约与单次 Output Projection；近似路径报告 max/relative L2、P95/最大逐位置误差、残差相对扰动、S64/SMR IDs（集合与排序）、困难状态，不能把 Attention Mass 或局部容差当 J&F。
- 每个实际候选用同输入、同线程/精度、真实 dispatch，预热后至少三轮 ABBA 或等价配对，保留原始样本。测核心规则 Attention 以及包含选择、Gather、恢复、额外投影/反馈/SMR 的完整可执行边界（明确未计项）。记录实际 QK/PV 形状、FLOPs、padding、重复 QK 与真实 latency；逻辑字节仅作必要诊断。不做复杂硬件 profiling、不把 FLOPs 降幅等同延迟降幅。
- 如果有真实端到端潜力且数值/风险诊断足够合理，才做小规模独立 F0→末帧因果质量验证（各方案独立 Memory，不用参考状态注入；建议优先使用既有固定六视频中的少量代表，质量门为 J&F 绝对下降≤1个百分点；最终若要晋级生产，必须进一步完成固定六视频及 Mate 80 验证）。若本轮仅 Replay，标 J&F UNKNOWN；不声称满足质量门。负结果同样可接受；无需证明新算法原创性或强行选出胜者。

## 6. 交付与停止

建议独立分支 `codex/rcr01-regular-reduction`，目录 `pc/structured_memory/rcr01/`。一份 RCR01_REPORT.md：历史审计（尤其队友 Query 方案与 KVR-02 真机证据）、实际瓶颈、两轴真实数据观察、最小对照（误差/计算规模/净延迟）、SMR 代价、负结果、是否值得继续及理由。附必要复现代码、固定输入身份和原始计时/数值 CSV/JSON；不堆文档，不上传私有张量、权重、数据集、凭据。不改冻结基线、不合并，不自动开启下一阶段。按用户授权 commit/push 并回读固定 SHA、报告路径及报告原始字节 SHA256/manifest，在本 Issue 发布普通成果回执。

本轮的重点是寻找新的、有证据的计算减量空间，而非在旧方向上继续做参数搜索。**先数据、后算法；没有证据支撑的方向应当尽早停止。**
