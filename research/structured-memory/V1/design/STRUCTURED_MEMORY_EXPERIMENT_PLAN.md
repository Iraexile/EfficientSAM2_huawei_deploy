# Structured Memory 对照实验计划（设计稿，未执行）

## 前置校验

冻结当前全量 GPU 16 图报告和原始 ONNX SHA（`experiments/logs/npu_onnx_inventory.json`）；不改 CPU/GPU 基线。另以原 Efficient-SAM2 动态推理启用 SMR，在 PC 重放相同视频和权重，采集每帧、每对象、每层 token mask、索引、输出与质量指标。若这一步无法与原论文/代码配置对齐，E0 标为待验证，不能拿现有未剪枝 GPU 图充当 E0。固定 21 图输入、FP32、严格容差 `atol=rtol=1e-4`，另评估端到端分割质量；窗口策略改变选择集合时，报告与原始 SMR 的差异，不声称数学等价。

## 实验阶段

| 阶段 | 变量 | 最小产物 | 前进条件 |
|---|---|---|---|
| G0 全量对照 | 当前 K01–steady | 现有 GPU CSV、原始日志和 SHA | 只读复核 |
| E0 原始 SMR | 原始 token mask / FIFO / K/V 选择 | PC 动态 trace；若可移植再补 GPU SMR 基线 | 明确原始选中 token、索引、copy/pack 与时间；PC 与设备口径分开 |
| E1 Window Size | 4×4、8×8、16×16，Any-hit | K03、K07、steady 的地址映射、输出、计时、复制字节 | 每个配置完整输出；超限照实记录 |
| E2 Selection | Any-hit；threshold 0.1/0.25/0.5/0.75；top-k 4/8/16/32；hybrid 仅筛选后候选 | 先单图筛选，再扩 16 图 | 不做全量笛卡尔积；相同策略/窗口有至少 3 次稳态运行 |
| E3 候选复测 | Pareto 候选 2–3 组 | 16 图 mean/P50/P90/min/max/std、质量、内存与 trace | 同设备同权重同输入，控制温度/频率 |
| E4 消融 | pool、block table、selection table、window selection 依次启用 | 每步净变化与额外开销 | 前一阶段语义和数据路径可追溯 |
| E5 系统 | 完整视频 18 帧 | 端到端延迟、质量与内存 | 仅在图级路径成立后进行 |

Top-k 在窗口数不足时取 `min(k,n)`；同分按 `frame_id, window_id` 升序；空选择保留原路径的强制帧/对象指针，并报告 0 个可剪枝窗口。不同窗口大小的 K 不代表相同 token 预算；同时报告所读 token 与字节，必要时再做相同 token 预算补充实验。Hybrid 仅从 E2 中 Pareto 候选的 threshold/top-k 组合产生。Prompt frame pin 与前后缀的原始强制保留语义优先。

## 每次运行的数据契约

记录 `graph, model_sha, input_sha, device/driver, FP32, window_size, strategy, threshold/top_k, frame/object/layer, original_selected_tokens, selected_windows, read_tokens, redundant_tokens_ratio, logical_read_bytes, actual_copy_bytes, pack_bytes, table_bytes, alloc_count, requested_peak, process_hwm, selector/pack/SDPA GPU timestamp (若支持), host encode/submit/wait/upload/readback, output_shape, maxabs, maxrel, violations, nonfinite, quality_metric, raw_trace_path`。理论字节与设备 counter 分开列，`submit_wait_ms` 不能列为 kernel 时间。运行状态分别为 `OUTPUT_COMPLETE`, `TOLERANCE_EXCEEDED`, `PARTIAL`, `BLOCKED`；结构化方案与原始 SMR 的语义差异另列。

## 选择标准和停机规则

第一优先比较实测数据搬运/带宽与可重复的局部性指标，第二比较 pool 与峰值，第三比较 Memory Attention 延迟；分割质量必须满足预设约束。质量约束在采样前固定，不能事后按结果调节。报告 Pareto 集合，不用单个最低延迟取代总体判断。若硬件 counter 不可用，就不声称 DRAM 优化已证实。若原始 SMR 无法在 Mate 80 直接复现，则先报告 PC E0 与手机 G0/Proposed 的平台边界，不能跨平台直接计算加速比。单配置无法执行时记录原因、保留输出/日志，转下一配置。

## 本轮审计后的最小实施建议

先做 **PC 动态 SMR trace + Mate 80 K03/K07 的 8×8 Any-hit 固定选择表窗口 pack 探针**。K03 是首个严格误差超限图，K07 是空间 Memory 长度达到 7 帧的平台点；同时保留 K01 作无历史选择的控制。探针只验证地址、输出、搬运与计时，不提前重写全部 16 图。原始 SMR 和 Structured SMR 都先记录选中数量，不强制相同 token 预算。
