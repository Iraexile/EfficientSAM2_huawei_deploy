# EfficientSAM2 V3 — Track B：Mate 80 / Kirin 9020 性能边界

## 结论

**本轮 Track B 状态为 BLOCKED，不是 PASS/FAIL。**

2026-12-04 的实时核查实际执行 HDC `list targets`，进程退出码为 0，但返回 `[Empty]`，可见目标数为 0。当前没有真实设备连接，因此无法执行本轮要求的数值正确性、真实紧凑 Shape、ABBA 计时、频率/温度记录和完整串行四层验证。

| 路径 | 当前连接 | 本轮新数值验证 | 本轮新性能测量 | 状态 |
|---|---|---|---|---|
| Mate 80 CPU Dense Kernel | 无 HDC 目标 | NOT RUN | NOT RUN | BLOCKED |
| Mate 80 NPU Dense Kernel | 无 HDC 目标 | NOT RUN | NOT RUN | BLOCKED |

未使用 PC GPU 替代目标 CPU/NPU，也未把历史设备数据写成本轮新结果。机器可读证据：`results/validation/hardware/connection.json`。

## B0：既有资产核查

16 项选定资产均存在，并已逐项记录字节数和 SHA-256：`results/validation/hardware/asset_inventory.csv`。

| 资产类别 | 可复用内容 | 本轮使用边界 |
|---|---|---|
| MindSpore Lite / CPU | 原始 CPU runner、设备 Runbook、历史误差审计 | 需重新验证真实紧凑 Shape 与当前设备状态 |
| P1/P4 Replay 与 Shape 资产 | 冻结输入、动态 Top-K F7 资产、Shape 扫描、独立数值验证工具 | 历史 Shape 扫描不直接作为本轮严格加速证据 |
| CANN Kit NPU | OMG 转换记录、Kirin 9020 插件路径、HIAI_F 探针、禁用 CPU 回退、warm-run 记录 | 只有真实设备完成数值与计时后才进入本轮性能表 |

历史报告表明，16 张 Memory Attention 派生图完成过 CANN 转换；K01/K02 曾完成纯 NPU 执行但存在严格容差超限，另一项 n8204 诊断达到严格数值门槛。较大历史图的 Build 失败也只能解释为当前软件/图/资源组合下的失败，不能扩大为 Kirin 9020 普遍不支持。相关原文保留在 `experiments/NPU_21_GRAPH_CONVERSION_REPORT.md`、`experiments/NPU_21_GRAPH_REPORT.md` 和 `experiments/NPU_DIAG_STAGE_REPORT.md`。

这些记录证明了可复用工具链和已知失败位置，**不满足本轮 B1–B4 的紧凑预算性能验收**。

## B1–B4：本轮执行状态

| 项目 | 状态 | 原因 |
|---|---|---|
| 零在线 Selector、真实连续紧凑 K/V | NOT RUN | 无设备，未生成替代性能数据 |
| Nk=9240/8216/7704/7192 单层测量 | NOT RUN | 需先通过同 Shape 数值验证 |
| DAVIS 实际代表 Shape | 资产接口已准备 | Track A 记录真实 Shape；设备测量仍 BLOCKED |
| E0/D2/D3/D1/D4 串行四层 | NOT RUN | 不能以不同单层简单相加冒充 |
| 预准备连续输入与 Gather/Pack/Projection 全路径分离 | NOT RUN | 无目标设备 |
| ABBA、3 轮、原则上每轮 10 样本 | NOT RUN | 无目标设备 |
| 频率、温度、冷启动与稳态 | NOT RUN | 无目标设备 |
| `T_available = T_base − T_compact` | NOT RUN | 没有合法的同设备配对时间 |

本轮没有 CPU/NPU 延迟、加速比、峰值内存或有效吞吐的新结论。理论 FLOPs 仅在 Track A 作为计算量指标，不在此转换成时间。

## 解锁后的最小执行顺序

1. 连接并解锁 Mate 80，启用 USB 调试；重新运行 `src/audit_hardware.py`，核查设备身份和权限，不公开序列号。
2. 固定 Backend、线程、运行时、精度和数据布局；每个 Shape 先完成数值正确性。
3. 用固定 Block IDs 和真实紧凑连续 K/V 测量单层，再真实串行执行四层；在线 Selector 成本保持为零。
4. 分别测量预准备连续输入和包含 Gather/Pack/Projection 的路径，保留全部原始样本。
5. 只有在这些证据完成后，才计算 CPU/NPU 的 `T_base`、`T_compact` 与 `T_available` 并进入 Track C。

因此，Track B 对当前联合研究决策提供的是**明确缺失项和可复用资产清单**，不是硬件收益证据。
