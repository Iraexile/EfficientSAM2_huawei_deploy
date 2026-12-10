# CFA-02.1 失败、修复与限制

1. **原 v1.0 双重 Output Projection（已定位并修复）**：grouped hook 与 Replay 均执行 Projection，形成 `W_o(W_o z+b_o)+b_o`。dog F07 L2 的 L2 Projection 调用两次，最终 MA 最大绝对差 3.455815553665161，L2/L3 S64 与 SMR 改变。该失败不是浮点排名敏感性的充分证据。修订后每条路径只执行一次 Projection；原失败保留在父成果 `56a9669d14858ee905df83f054c7dcf9e5eb782b`，未覆盖。
2. **block-major 输出顺序（仅诊断）**：恢复原 token 顺序后 dog F07 L2 τ=1 串行 MA 与 B0 bitwise 一致；block-major 对照最大绝对差 1.6689300537109375e-06，虽通过原容差，但不作为正式路径。
3. **全量 τ=1 非 bitwise（保留事实）**：72/72 串行 MA、S64 和真实 recent/SMR 检查通过原 `atol=rtol=1e-4`；72 项均非 bitwise，最大 MA 绝对差 2.4437904357910156e-06。未把容差通过写成逐位一致。
4. **P1 统计口径（已修正）**：`logical_tokens` 改为 `C×key_side²`，1296 行发生修正；补充每组一次 KV 逻辑加载；DP+迁移规划时间改为初始 DP+迁移。C、C/C_dense、rho、支持和标签逐行断言不变。
5. **两个原固定视频缺失（未解决）**：bike-packing、drift-straight 的原 P1 捕获缺失；`MISSING_ASSETS.json` 登记 78 个预期文件。KVR-02 schema 不同，不混用、不静默重采样。六视频结论仍为 PARTIAL，完整六视频因果质量不可声称完成。
6. **正式运行的资源争用（已隔离）**：一次与 P1 计算争用 CPU 的探索性正式运行被主动停止，未纳入证据。最终 ABBA 在无该后台争用下重新执行；不删除不利轮次，不筛选延迟区间。
7. **在线 Oracle 边界（未解决）**：L2+L3 使用冻结当前状态和冻结计划；近似 L2 后的新 L3 在线 Oracle 未重新生成。Oracle/归约/规划单列并纳入候选总成本，但不将 Self/MA 模块时间拼接成 E2E。
