# V3-MVP04 Phase A：Temporal Selection Reuse

基准 Commit：`92f444f3d2268b24d6b57ef19a65d71003445d00`。

本轮仅使用 MVP03 已有 O1/Q2 的 F7–F17 连续 Trace，研究降低 Selector 调用频率的潜力。D3 固定为 `[256,128,128,128]`，Block 为 4×4，L1/L2/L3 每层计算预算固定 128 Blocks。O1 与 Q2 独立统计。

- R1：F7–F17 每帧刷新。
- R2：F7/F9/F11/F13/F15/F17 刷新。
- R4：F7/F11/F15 刷新。
- RF：仅 F7 刷新。
- 非刷新帧只使用最近一次调度刷新时的选择集合，禁止逐帧 Oracle 链和未来信息。
- 逐帧记录集合、Mass、Query 尾部、调用次数和含冷启动的理论摊销成本。
- 冻结 Q/K/V 足够时执行真实紧凑 Attention Replay；分别报告相对当前 O1/Q2 输出与完整 Attention 输出的误差。
- Memory Preparation 只做源码与逻辑字节审计，不假定选择集合不变即可省略完整 K/V 更新。

禁止新视频闭环、实际 Profiling、真实缓存/异步 Prefetch、V2 Storage、新 Kernel、移动端实验和训练。保留 MVP01–MVP03 历史结论，尤其 D3 质量 FAIL 和 MVP03 联合系统性能未获支持。
