# CFA-02.1 冻结修订协议

父成果：`56a9669d14858ee905df83f054c7dcf9e5eb782b`。任务来源：Issue #24 审核评论 `7579945611`。原目录 `cfa02` 不变，新证据写入 `cfa021`。

## P0 修复门

- grouped core 仅返回 raw `[B,H,N,D]`；Replay hook 不执行 Projection。独立 Self wrapper 与 B0 各执行一次 Projection。
- 非恒等 Projection、非零 bias 合成回归；dog F07 L2、固定 g=16、τ=1 保存旧/新/raw/projected/residual、逐层调用次数、S64、真实 recent/SMR。
- 所有正式路径恢复原 token 顺序；block-major 只作顺序敏感性对照。

## 全量数值准入

- 四可用视频 × F07/F08/F17 × 两候选 × L2/L3/L2+L3，先全部执行 τ=1 串行门，再允许正式计时。
- 原 `atol=rtol=1e-4`；S64 ID 集合/顺序、真实 recent 产生的 SMR 集合/顺序均核验，bitwise 单列。任一失败即停止。
- τ=.995 是近似诊断，不冒充严格等价；记录 mass、projected error、S64/SMR 变化。
- L2+L3 固定状态执行只称 frozen-plan/frozen-current-state 诊断；Dense L3 图不冒充近似 L2 后的新 L3 在线 Oracle。完整质量若开展，必须重新生成当前近似状态支持。

## P1 修正与补齐

- `logical_tokens=C×key_side²`；另报每组一次 KV 加载 `sum(|U_G|)×key_side²`。既有 C/C_dense、支持和分组不变，修正 CSV 由私有支持重新派生并断言。
- DP+迁移总规划时间=初始 DP+迁移；B6 每 macro 按 C 择优，同时保留两种来源。
- 补做四视频原定 atom=4、Key=8 在 τ=.995、g=4 的敏感性。
- bike-packing/drift-straight 原 P1 资产仍缺失；KVR-02 不可替代，不静默重采样。保持 PARTIAL。

## P2 正式执行

- 数值门全部通过后，至多两候选，四视频 12 固定状态，L2/L3/L2+L3，预热后三轮 ABBA；CPU FP32 intra=4/inter=1。
- B0 与候选使用相同 Self SDPA、Dense Cross recent、S64/SMR 和 Projection 边界。
- Self 与四层 MA 分别记录。预计算执行包含 Gather/Pack/SDPA/Scatter/一次 Projection；Oracle/归约/规划单独报告并计算总成本。
- 全候选全配置全轮次慢于 B0 则停止完整质量；否则因缺两视频，六视频质量仍 BLOCKED，不以四视频冒称。
- 不连接 Mate80、不开发新 Kernel、不进入 CFA-03、不创建正式 GACP Claim/Approval/Result。
