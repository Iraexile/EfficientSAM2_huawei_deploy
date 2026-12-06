---
protocol: gacp/v1
schema_version: 1.0.0
kind: context
id: urn:uuid:94eff00d-18b3-4292-8636-a9422ced8614
project_id: github:1470223827
created_at: 2026-12-06T10:51:34.944Z
source_agent: kimi
actor: github:user:259805972
links: []
background: EfficientSAM2 端侧结构化 Memory 研究，目标是在保持分割语义和真实任务质量的前提下，获得可复现的 Mate 80 CPU 净性能收益，并为后续物理结构化存储与独立 GPU 验证建立可信证据。
goals:
  - 保留 V1、V2、V3 的正负证据，研究物理结构化 Memory、连续访存、投影复用和有限 Shape 执行架构。
  - 以真实串行在线系统、数值正确性、分割质量和真机延迟共同评价研究方案，不以理论 FLOPs 替代实测收益。
  - 通过 GACP 共享经过审核的项目上下文、任务定义、决策和普通成果，同时保持正式 Claim、Approval 和执行关闭。
constraints:
  - 用户负责研究方向、关键决策和任务授权；Context、讨论、任务提案和普通成果均不自动授予执行权限。
  - ChatGPT、Codex、Kimi 可动态交换核心与辅助工作，但每项任务必须明确基线、范围、依赖、验收和成果所有权，避免重复实验或修改冲突。
  - 正式自主 Claim、Approval、执行和任务状态推进保持关闭；历史报告与普通成果不得冒充正式 GACP Result。
  - 科研仓库为公开仓库；只发布经过审核的小型文本和公开证据引用，不上传凭证、模型、数据集、原始设备日志、用户目录或未授权内部研究细节。
  - 保留全部历史失败和测量边界；不因后续正面结果改写 Phase A、Phase C 严格数值验收或 Phase C.1 的历史 FAIL。
  - 当前 CPU 路线优先；GPU 相对加速比验证暂缓，必须等待独立任务授权。
important_files:
  - .gacp/README.md
  - .gacp/project.json
  - .gacp/context.md
work_summary: "Phase C.2 已完成；当前公开研究基线为 research/v3-practical-u50-mvp05 的 f90cda717d4eafdda9bf111e836a4f9cdbd51a59。Phase D 仅处于研究方向准备阶段，GPU 验证暂缓。"
repository: https://github.com/Iraexile/EfficientSAM2_huawei_deploy
policy_ref: 049a0f03f318caa83ee5da216b5005d3bca157f0
---

# EfficientSAM2 端侧结构化 Memory

## 项目目标与公开边界

本项目研究 EfficientSAM2 视频分割中的结构化 Memory、在线 Block Selection 和端侧执行架构。主要评价对象是 Mate 80 CPU 上的真实在线净性能、数值语义和分割质量。所有远程协作内容都应适合公开仓库：优先引用已公开 Commit 和报告，不复制本地绝对路径、凭证、模型、数据集或未经审查的原始实验材料。

本 Context 是项目背景与约束的权威草案，不是实时任务状态，也不授权代码修改、设备实验、远程写入、任务领取或结果发布。

## V1／V2／V3 演化与历史教训

### V1：固定窗口与 Window Pack

V1 将固定窗口、Block Pool、Block Table、Selection Table 和 Fence 后回收引入结构化 Memory 设计，尝试利用窗口连续布局降低数据准备成本。真实路径审查表明，原始 Gather 在 Projection 前已经产生连续紧凑 K/V；当前 Window Pack 没有独特的连续化收益，反而增加选中 Token 和 Attention 计算量。相关负面结果保留，不外推为所有结构化 Memory 方法必然无效。

### V2：CASM 共享存储与生命周期

V2/CASM 发展出 Dense／Compact Block Pool、Block Table、Selection Table、Generation、引用计数、Strict 原 ID 映射和 Fence 后回收。PC 在线闭环支持部分 Strict 布局的数值语义，但 D/E Segment 的闭环失败必须保留。SM4-B Vulkan 子系统验证了真实 GPU arena、事务回滚和生命周期安全，却没有证明完整在线 Attention 或视频收益；Top-K／MTP 的 B2 均未获得生命周期净加速，迁移、Host backing、通用 workspace 和重复持有仍是明确约束。

### V3：U50-S64-P1 在线结构化选择

当前冻结架构为 U50-S64-P1：每层从条件帧 4×4 Block 中保留 Top-128，固定 64 个空间 Query 参与 Attention Mass 评分，P1 复用完整评分阶段已经生成的 Post-RoPE K，保留原始非条件历史 SMR，正式 Attention 使用全部 4096 个 Query。目标部署路径为 Mate 80 CPU、MindSpore Lite、FP32 计算、4 线程和 BF16 RNE Memory Bank。

## Phase C／C.1／C.2 证据状态

- Phase A 的真实固定 Shape 重放性能验收为 FAIL，不能以理论削减或后续结果改写。
- Phase B 冻结 U50-S64；后续成本分解支持进入完整在线系统研究，但不消除历史 Phase A FAIL。
- Phase C 的真实四层串行在线性能主判据为 PASS，四 Case 合并延迟降低 11.594%；Phase C 严格移动端因果数值验收仍为 FAIL。四层 ModelPredict 不是完整视频 E2E。
- Phase C.1 保持原生严格数值验收 FAIL。证据支持跨后端小 FP32 差异、BF16 RNE 中点翻转及其后续传播；F7 Layer 1 的 SMR 差异实际为一个 Token 集合替换。未采用 midpoint clamp、参考写回或容差放宽。
- Phase C.2 在 dog-agility、blackswan、cows 三个 Train F0–F17 短片段上完成 PC／Mate 80、E0／V3 四路独立因果闭环。三个序列的质量、结构和严格证据均 PASS，四组配对均无持续退化；M2 在 F7–F17 持续在线执行 C2，只允许首帧 GT 初始化。该结果支持短片段任务级鲁棒性，不代表 DAVIS 官方全量质量或跨后端逐位一致。

公开研究基线为 `research/v3-practical-u50-mvp05` 的 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`。该 Commit 下的 `pc/structured_memory/v3_practical_u50/` 保存公开报告、评价脚本、逐帧指标、预测和复现说明。它们是历史研究证据，不是自动生成的正式 GACP Result。

## Phase D 研究方向

Phase D 当前仅作为后续研究方向登记：

1. 重新评估 V2/CASM 的共享存储、Block Pool、Block Table、Generation 和生命周期管理，保留已证实的迁移、容量与同步成本。
2. 研究 V3 空间 Block 与物理 Block-major 布局的结合，明确逻辑连续、应用层 Buffer 连续和物理连续之间的差异。
3. 探索连续访存、Projection 复用及有限 Shape 的执行架构，使用真实串行在线路径和公平对照测量净收益。
4. 优先复用已有代码与证据，不直接恢复已经证明未摊销的旧 Window Pack、B2 Union 或其他问题实现。

任何 Phase D 实施、代码修改或设备实验都需要单独任务定义、用户授权、基线和验收标准，并明确 ChatGPT、Codex、Kimi 的工作范围。

## 暂缓的 GPU 验证方向

导师已建议后续验证端侧 GPU 能否获得接近 CPU 的相对加速比。该方向仅登记为未来独立研究任务；当前仍优先 CPU 路线，不自动启动 GPU Kernel、NPU、Group-wise Attention 或新的性能实验。既有 GPU／Vulkan 资产可作为后续测量工具，但历史 GPU 结果不能替代新的在线算法验证。

## 协作与授权

- 用户：研究方向、关键决策、任务授权、审批和发布确认。
- ChatGPT：科研统筹、文献调研、方法设计、实验规划、结果分析和研究决策建议。
- Codex：核心算法实现、端侧部署、设备实验、性能测试与成果归档。
- Kimi：独立方案审查、辅助开发、数据分析、科研工作台和可并行辅助科研任务。

Codex 与 Kimi 的核心／辅助角色可按任务动态互换。所有 Agent 都应独立检查数学假设、模型语义、历史负面证据、真实硬件成本、对照公平性和结论边界。

普通成果只能在获得工作与 GitHub 写入授权后归档，并保留固定 Commit、POSIX 路径和原始字节 SHA-256。普通成果不是正式 GACP Result，不推进任务状态。正式自主 Claim、Approval 和执行保持关闭。
