# V3-MVP05 Phase C：Online Architecture

## 1. 冻结范围

基准 Commit：`0dae1f9e59146cc0d69189a4b235762081fbc1d1`。协议为 `V3-MVP05-C-online-u50-s64-p1`，只实现 C0／C1／C2 三个真实串行四层方案；历史 Phase A FAIL 保持不变，本轮不修改原数据或历史验收标准。

| ID | 真实实现 |
|---|---|
| C0 | 原始 E0，完整 post-SMR K Axis 的 Dense Cross-Attention |
| C1 | 在线 U50-S64-P0，紧凑 K 再次 Projection＋RoPE |
| C2 | 在线 U50-S64-P1，直接 Gather 评分阶段完整 Post-RoPE K |

U50 每层从 256 个 4×4 条件帧 Block 中选择 128 个，即 2,048 个条件 Token。S64 使用固定 64 个空间 Query；正式 Attention 始终使用全部 4,096 个 Query。非条件历史、recent-frame score、V 与 SMR 更新保持原语义，不引入新的预算候选或 Selector。

## 2. 真实串行数据流

每层实际执行：Self-Attention → Q/K Projection → S64 Sampling → 完整 K Axis Softmax Mass Estimation → Top-128 → Dynamic Gather → Compact Cross-Attention → FFN → 下一层。当前层输出直接成为下一层输入，四层最终再经原 Memory Attention Norm。

C1／C2 的 `block_ids0`–`block_ids3` 是图内运行时输出，不是外部输入。图只接收当前特征、当前位置和四层真实 post-SMR Memory／Position；没有冻结 O1 IDs、注入下游 Query 或中间特征。开发图另外输出逐层 Score、原始 RoPE Position、紧凑 K/V、Attention 和中间层输出用于对拍，正式性能图仅保留最终输出及在线 IDs。

P0 与 P1 的唯一算法路径差异是紧凑 K 的来源：P0 对 Gather 后的 pre-projection K 再投影并做 RoPE；P1 从评分阶段的完整 `score_k` 按相同 Token IDs Gather。V 处理、Softmax 分母、Top-K tie-break、近期帧分数和 SMR 语义不变。

## 3. 真机执行与计时边界

Mate 80 上使用签名应用内 MindSpore Lite CPU NDK，FP32、4 线程。四个 Case 的 C0/C1/C2 模型同进程预 Build，真实输入一次加载，按 `C0,C1,C2,C2,C1,C0` 执行三轮；每作业 2 warmup＋10 formal。

一个正式样本是一次完整串行四层 `OH_AI_ModelPredict`，包含图内层调度、Tensor 传递、在线选择及数据准备；不使用独立算子延迟求和。Build、输入文件加载和冷 Predict 单独记录，不混入 formal。逻辑字节只表示选定图边界的张量逻辑读写，不是 DRAM 实测。

进程内存采用每 Case／Mode 独立 force-stop/start 的新进程 VmHWM，不与同进程 ABBA 高水位混用。温度、loadavg 与 `/proc/stat` 不可读时保持 NOT AVAILABLE；瞬时 CPU 频率不构成锁频证据。

## 4. 移动端短视频因果闭环

预登记 Train `dog-agility` F0–F7，只读取首帧 GT。每帧真实执行 Image Encoder；F0 执行 Mask-prompt＋Memory Encoder，F1–F7 执行四层 MA、Track Decoder＋Memory Encoder。原生 Memory Bank、BF16Round、ObjPtr 位置编码和五项 SMR FIFO 参与后续帧。

F1 不写 SMR FIFO，F2–F7 写入；F7 运行在线 C2，并使用 F2–F6 的五项 FIFO 对 F1–F5 历史帧剪枝。短视频图 F1–F6 为 C0，仅用于建立该预登记参考的因果状态，不能宣称八帧均为 C2。

整段 wall time 从 bundle-ready 后开始，包含共享／逐帧模型 Build、图调度、Tensor 转换、原生 glue 和文件输入；排除上传与 JPEG 解码。逐模块时间只作诊断，不相加冒充整段 E2E。该实验是八帧 Smoke，不是完整 DAVIS 序列或新的全量质量评价。

## 5. 明确未做事项

未开发 Group-wise Attention、U25、新 SVD／QUEST、Temporal Reuse、物理 Block-major Layout、新 GPU Kernel 或 NPU 优化；未重复 DAVIS 全量质量实验。四层延迟不是包含 Image Encoder、Decoder 和跨帧 Memory Management 的完整视频 E2E，只有原生短视频 wall time 属于其实际声明边界。
