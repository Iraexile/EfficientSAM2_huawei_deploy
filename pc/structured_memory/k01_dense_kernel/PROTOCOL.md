# K-01 冻结最小实验协议

任务：Issue #25。仅研究完整 Dense Self Attention，不连接 Mate 80，不启动 K-02/K-03，不修改 SCMA/P1/B2。

## 固定语义与样本

- post-RoPE Q/K/V，单头 `[1,1,4096,256]`，FP32，scale=1/16，全部 4096×4096 有效交互，无 Mask、无截断；Attention 边界不含 Output Projection，集成语义要求 Projection 仅一次。
- 计时前固定 dog F07 L0/L2/L3 与 kite-surf F07 L2/L3。dog/kite-surf 提供晚层对照，dog L0 提供早层对照；选择不依据延迟。
- 输入来自 CFA-02 已核验的真实 P1 私有捕获。P1 Replay 不含原生 B2，不能据此声称 B2 集成或因果质量。

## 后端与实现边界

- CPU：原显式 Dense、实际 PyTorch CPU Flash SDPA、Host 编排的 Query-major／KV-major／Hierarchical Online Softmax。无本机 C++ 编译器，Host 代理是实际执行与完整计时，但不称 Kernel 内部调度或生产候选。
- GPU：先核验 FLASH/EFFICIENT/MATH 的真实 dispatch，失败后端保留失败原因，不把 Math 称 Flash。继承 CAT-02A-R Triton Online Softmax，改为连续 Self、去除 recent/索引；Query-major 与 KV-major+归并是真实 GPU Kernel。Hierarchical 仅在有实际实现时报告。
- FP32 输入/输出/累积；GPU 自定义 `tl.dot` 使用 IEEE，成熟后端禁用 TF32。CPU intra=4、interop=1；GPU 同步计时，编译/初始化与稳态分开。

## 分阶段矩阵

1. dog F07 L0 机制扫描（实际执行使用早层代表；dog F07 L2 用于 dispatch 核验及正式复测）：Query-major Bq=16/32/64/128/256（Bk=512）；Bk=16/32/64/128/256/512（Bq=64）；Hierarchical Bq=64/Bk=512、r=1/2/4/8/16；KV-major Bq=64、Bk=64/128/512。非全笛卡尔积。
2. 全部五个样本：成熟基线及扫描中预先选定的代表组织。代表组织为固定 Bq64/Bk512 的 Query-major、KV-major，以及 Hierarchical r=4；另保留扫描中最低延迟者，不以正收益为前提。
3. 每组合预热，三轮 ABBA；保留全部原始槽位。CPU/GPU 独立比较，不把 Host 分项相加成 Kernel，不将模块结果换算 E2E。

## 数值与会计

- 每个实际候选先与显式 Dense 对拍：`atol=rtol=1e-4`，记录 max_abs、relative L2、violations、非有限值、bitwise。任何失败不进入对应正式性能解释。
- QK/PV 逻辑 FLOPs=`4×4096²×256`，padding/重复计算按实现另计。逻辑读取包括 Q/K/V、临时 QK、m/l/z、归并与输出；明确不是 DRAM/cache 流量。
- 无物理 cache/DRAM/occupancy 计数则 UNKNOWN。无完整 Self replay 时明确 NOT_RUN；不启动视频质量实验。

## 停止

完成上述最小矩阵和有限复验即停止。记录全部负面结果、构建/平台障碍和未覆盖项；公开代码、脱敏 CSV/JSON、样本 SHA-256，不上传私有张量、模型或数据。
