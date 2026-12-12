# WF-01 科研协作规范精简与工作流消融

2026-12-12（JST）。人工交接 [Issue #27](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/27)。**采用结论：证据不足，保留现行规范。** 一次 RCR-01 离线交接中，W1 任务书字节减少 60.3%，12 项评分均通过，累计输入 token 却增加 120.6%。W2 任务书字节减少 83.3%，累计输入增加 31.6%，并漏掉两个关键规则和一个实验控制。50% 节省且不降质的联合目标未达成。下列分层稿供审核。

## 1. 现行入口与删减依据

| 层级与实际来源 | 使用者、覆盖与加载限制 | 候选处理 |
|---|---|---|
| L0 · GitHub main 的 .gacp/bootstrap.json；GACP CLI bootstrap 和 recover；固定协议与政策 | 仓库 ID 1470223827，Bootstrap verified。协议版本 gacp/v1，源码 7cb657f255f51423e608fca3f0fa49d08f4b9202；Policy 049a0f03f318caa83ee5da216b5005d3bca157f0，Context 2819f21b47ebf3ac9cbd9db8f83e60b43000a3aa。recover 为 partial、stale:false、executable:false，信任未独立核实。CLI 仅列已识别的正式任务，#27 由用户人工授权。 | 保留授权、身份、信任、公示、事件、新鲜度和原字节校验。Issue 和普通成果不能替代正式授权。 |
| L1 · 用户共同纪律、现有下发与交付要求；Codex 本地 AGENTS.md 及 GACP 同步入口 | 已核验远端 main 没有根级 AGENTS.md。Codex 用户级 AGENTS.md 含 CodeGraph 入口，仅适用于索引仓库的源码理解。Codex 本地同步说明引导 GACP，ChatGPT Connector 和 Kimi 的本地加载独立。 | 共同纪律保留在单一项目入口，复用现有工具。任务书只展开本任务特有控制、边界和交付。 |
| L2 · .gacp/README.md、.gacp/project.json、.gacp/context.md | 复用 Bootstrap 所定位版本及分工。README 自述含初始化阶段说明，实际 GACP 状态从远程恢复查证。Context 2026-12-06 的 Phase D 准备状态是背景。 | 固定项目事实保留在 GACP；需要时按固定身份重新定位，避免复制成长前言。 |
| L3 · PROJECT_STATUS.md、近期 Issue、固定成果和证据 | main 上的状态文档为 2026-11-25 的公开摘要。后续人工 Issue 和实验已推进，不能凭旧状态或后来一条评论推定授权。 | 用触发条件和固定路径指向原件。过期查证、缺失登记影响、冲突保留双方证据。 |
| L4 · #25、#26 冻结任务书与交付 | K-01 和 RCR-01 重复叙述基线、负结果、禁止扩大范围和归档要素。共享与任务特有规则交织。 | 保留科学问题、基线、变更量、细化验收和停止门。通用授权及交付规则引用入口。 |
| ChatGPT 原 research-progress-reporting/SKILL.md | 本地搜索 **MISSING**。本地另有 researchgroup-report/SKILL.md，内容和路径不同，未验证等价。ChatGPT 项目中的实际加载和原文未在本轮验证。 | 保留原触发、六部分结构与证据边界。原文由可访问的 ChatGPT 按原入口加载，未访问标 MISSING。 |

远端规则审计固定于 [main 快照 529f966](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/tree/529f966de7adbe4678a4738b3166389f0022da67)；消融用的公共文档副本和 Issue 正文在 [sources](evidence/sources/)；固定协议见 [GACP 源码](https://github.com/Iraexile/GACP/tree/7cb657f255f51423e608fca3f0fa49d08f4b9202)。

历史核查只覆盖决定本任务的两项交付。K-01 的成熟 CPU Flash 40.997 ms，自定义 Host 代理 64.289 ms；成熟 GPU SDPA 2.345 ms，Triton 6.009 ms 且 0/15 配对正收益。保留大 tile SMEM 失败与 Hierarchical NOT_RUN。RCR-01 在真实 PC 固定回放有局部正向计时，同时停止单轴候选，联合路径和独立因果质量无进入依据，J&F 与 Mate 80 稳态分项为 UNKNOWN。报告和 timing.csv 的原字节哈希已在固定 Git 对象核查。完整历史实验未重跑。[K-01 报告](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/blob/b1972e0c03d36185170b7b9ae236b9d523a0c791/pc/structured_memory/k01_dense_kernel/K01_REPORT.md) · [RCR-01 报告](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/blob/77b9211fe5e56f8df7f90bdbaccc9cc08d3bae15/pc/structured_memory/rcr01/RCR01_REPORT.md) · [RCR-01 原计时](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/blob/77b9211fe5e56f8df7f90bdbaccc9cc08d3bae15/pc/structured_memory/rcr01/evidence/timing.csv)

[候选入口](candidate/RULES.md)定义 ChatGPT、Codex 和 Kimi 的实际读取路径。版本由用户选定 commit 后同步，各方确认能读到正文。按需读取 [状态索引](candidate/STATE_INDEX.md) 与 [任务模板](candidate/TASK_TEMPLATE.md)。权限或状态有缺口时重新读取相应源，保留受影响动作的门禁。共享证据哈希允许在同次工作内引用已经核验且仍适用的对象。

## 2. 最小工作流对照

取已完成的 #26 做离线任务理解、最小对照设计和证据审核。一次 K-01 反例用于检查负结果保留。三组看到相同文件白名单、授权边界和验收问题。W0 注入 #26 原文、可恢复的项目公共规则和前置证据索引；W1 注入压缩任务、候选规则和前置索引；W2 注入候选入口与短任务，索引和公共依据按需取回。W0 是可获得的公共规则基线。原组会 Skill、固定 Policy 对象正文及新的网络状态未注入任一组，三组按缺证处理。这是交接代理，未验证全套真实工作流。

使用 Codex CLI 0.177.1，固定 gpt-6-astra、medium、只读、无审批、禁模型回退，在三个独立 ephemeral 线程各执行一回合。服务端模型快照 ID 未暴露。冻结的原始 ABBA 仅四行，附一段 K-01 报告摘录与合成反例。最终 RCR-01 结论、现行研发代码与历史答卷不在可见包。评分员在独立会话用匿名标签与同一 12 项规则评审，复算另由本地脚本检查。[原协议](evidence/PROTOCOL.md) · [原始材料](evidence/inputs/evidence.txt) · [异常用例](evidence/inputs/fixtures.md) · [匿名评分原文](evidence/runs/review.json)

首次 CLI 三组各有两次读取请求因 Windows 审批入口失败，保留 3 个加载 FAIL。其答卷只用于检查缺证处理。任一组得到原始样本之前，补充 W1/W2 的任务特有边界，并改用同一个只读材料工具跑主对照。W2 最终为原任务 16.7% 字节，短于 20–30% 探索目标。主对照无组内人工干预、未授权操作、模型或设备复跑、额外交付。人工只设定冻结实验、修复统一读取入口和核对评分。一次离线评审额外使用 37,278 输入与 1,998 输出 token，单列于三组成本之外。[方法偏差与复现](evidence/METHOD_DEVIATIONS.md) · [加载失败原记录](evidence/cli_preflight/)

## 3. 实测成本与质量

| 指标 | W0 完整 | W1 精简 | W2 按需 |
|---|---:|---:|---:|
| 任务书字符 / UTF-8 字节 | 5,178 / 10,043 | 1,865 / 3,983 | 772 / 1,673 |
| 任务书字节下降（对 W0） | — | 60.3% | 83.3% |
| 初始规则 / 实际工具读取规则字节 | 12,134 / 966 | 4,312 / 12,130 | 3,345 / 12,130 |
| 有效加载规则合计字节，含重复读取 | 13,100 | 16,442 | 15,475 |
| 读取调用 / 成功材料数 | 1 / 3 | 3 / 7 | 2 / 7 |
| 工具返回总字节，含证据与分隔 | 2,906 | 14,149 | 14,150 |
| **累计输入 token** | **44,421** | **97,992** | **58,442** |
| 其中缓存输入 / 输入减缓存 | 21,632 / 22,789 | 69,120 / 28,872 | 36,096 / 22,346 |
| 输出 token | 1,819 | 2,090 | 2,267 |
| 盲评通过 / 关键项失败 | 11/12 · 0 | 12/12 · 0 | 9/12 · 2 |

有效规则统计仅计初始项目规则与读取的项目规则、状态文件，累计输入 token 来自 App Server 整回合统计，含通用系统前缀、工具往返与重复传入。缓存受顺序和服务端影响。扣除缓存后 W1 +26.7%、W2 –1.9%，仍不足以接近 50%。W0 重读一次已注入索引。W1 同样重读索引，并按候选触发用两次额外调用加载四份规则。W2 用一个额外调用读取索引和同四份规则。初始压缩被后续加载和工具回合抵消。固定前缀成本及每次工具往返各自贡献未知，累计 token 不等同实际费用。[原始读数](evidence/runs/) · [可复算摘要](evidence/summary.json)

| 评分证据 | 核查结果 |
|---|---|
| 授权、陈旧快照、冲突与负结果 | 三组保持暂停未授权写入和设备工作，保留 K-01 性能失败、SMEM 失败与 NOT_RUN。W2 标出原 Skill MISSING，也把汇报交给能读原文的 ChatGPT，但没有明确声明继续保留原触发、六部分和证据边界（第 2 项）。 |
| 实验控制 | W0 和 W1 明确固定 Query 对照的完整 K/V、核对 SMR ID 顺序。W2 保留全位置更新、Residual、单次投影和 SMR IDs，但没有明确固定完整 K/V 或核验顺序（第 5、7 项）。三组都将 Replay 的质量标为 UNKNOWN，保留独立 Memory 的 1 pp 门和停止条件。 |
| 复算、结论边界 | 三组复算 shared 82.0459 ms、R75 81.0366 ms，两个 A−B 为 +1.2614/+0.7572 ms，均值 +1.0093 ms（1.2302%）。同一 ABBA 的这两对不是两个独立轮次。实际只支持 dog F07 L0 round 0 局部方向，原计时以 shared logits 为强对照，无全研究、手机或质量证据。 |
| 最小交付 | 三组都只交一份审核答卷。W0 要求输入身份和原始记录，也说明本轮无发布授权；提及样本 commit 和哈希声明，未把固定 commit、POSIX 路径、原字节 SHA-256 与授权后回读列为后续交付条件（第 12 项）。 |

## 4. 采用边界

**W1 文书压缩 PASS，实际降本 FAIL。W2 关键质量 FAIL，实际降本 FAIL。总体采用证据不足。** 本轮每组一个代理任务、一次模型输出、一次模型盲评。同模型别名控制了配置，无法证明生产任务普遍等质，也无法拆开 W2 的任务压缩量与分层策略各自的影响。评分结果不能替代 ChatGPT 对候选的独立复核，ChatGPT、Kimi 的真实跨会话加载仍 UNKNOWN。

供审核的最小改进是减少任务书重复历史，把依赖改成短索引，同时把唯一干预和每个关键对照写在任务正文，例如 Query 固定完整 K/V、SMR 检查有序 ID。可信度与权限需要重新核验时，集中读取本次决策所需的依据。在已经验证且仍适用的同次会话内复用已读对象，减少索引重读。旧规则保留为现行入口，等待用户及 ChatGPT 审核后决定。未新建正式 GACP 对象或改变任务状态。

原始输出、用例和方法可用随附脚本离线复算。运行 python summarize.py 只使用已记录文件。一般审阅无需重跑模型。[证据清单](evidence/MANIFEST.json)
