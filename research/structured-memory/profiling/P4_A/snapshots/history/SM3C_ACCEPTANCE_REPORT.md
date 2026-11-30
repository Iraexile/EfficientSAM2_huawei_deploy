# CASM SM3-C 在线闭环验收报告

2026-11-29。PC CUDA，Torch 2.11.0+cu128 / CUDA12.8；同原权重、bedroom18帧、frame0同框Prompt。每配置独立构建模型和状态，真实运行Image/Memory Encoder、四层Attention、SAM Heads和SMR更新。没有读取P0/P1 Trace作为候选输入或回填任何Mask。

## 结果与边界

完成2种SMR策略×（原始baseline+四种布局Strict/Segment）的**18个主配置，每个18帧**。Strict A_dense/B_union/E_gray及D_binary全部满足原严格容差且四层在线Mask完全相同。A/B Segment也通过。Gray/Binary Segment的在线反馈不满足严格数值等价，MTP还在第17帧各改变2个Mask位，不进入已验证等价路径。

| 策略/布局/模式 | 完整18帧 | Cross超限元素累计 | 最终分割logit超限累计 | SMR Mask位变化 | 最终二值分割变化像素累计 |
|---|---|---:|---:|---:|---:|
| Top-K/MTP A/B/D/E Strict | 是，各自独立 | 0 | 0 | 0 | 0 |
| Top-K/MTP A/B Segment | 是，各自独立 | 0 | 0 | 0 | 0 |
| Top-K E_gray Segment | 是 | 1701 | 251 | 0 | 1 |
| Top-K D_binary Segment | 是 | 1594 | 120 | 0 | 0 |
| MTP E_gray Segment | 是 | 880 | 0 | 2 | 2 |
| MTP D_binary Segment | 是 | 858 | 0 | 2 | 3 |

阈值始终 `abs(candidate-reference)<=1e-4+1e-4*abs(reference)`，未放宽。二值阈值附近即使logit满足浮点容差也可能改变分割像素，因此单独统计。相对新鲜在线原SMR的最小IoU：Top-K Gray Segment 0.99995083；MTP Gray/Binary Segment 0.99994686。它们不是Ground Truth质量指标，不能用高IoU抹去Mask语义失败。

## 接入和独立反馈证明

只在实例上安装adapter，不修改vendor。MemoryEncoder由正常track_step调用；CASM接收本候选刚编码并按原BF16缓存规则舍入的64维feature。Dense Prompt/Recent、Compact历史块和预计算Selection来自本候选自己的EpochManager。每层按原Token ID重建空间/时间位置，读取当前对象指针，做K/V投影和原ID RoPE。原MemoryAttention的四层循环、self attention、FFN与SAM解码保持原路径。dummy memory只作为该模块接口占位，cross adapter不将其用于计算；这不是完整ONNX后端接入。

原track_step的activation hooks接收本候选实际最近4096 key score，按原Top-K/MTP代码生成Mask、更新原FIFO；adapter冻结这些新Mask用于后续Compact。参考baseline文件仅被读取来比较，不赋给候选Memory/Mask。所有候选独立重跑18帧，末帧Memory17亦真实写入，补足SM3-B末帧资产缺失边界。

Strict输入feature和动态位置、各层Attention输出、最终分割logit与每次生成的四层Mask均比较。核心句柄与Epoch契约沿用SM3-B，t_safe=max(7,f+2)、t_retire=f+7。此实验只调用单次初始Prompt/连续正向；不是通用交互Predictor支持声明。Native/在线交互请求需要独立显式拒绝或恢复协议。

## 首次分歧与证据

四个D/E Segment主配置首次记录的严格数值分歧均是第8帧的Memory feature，最大差0.0078125；第7帧置换Attention的小FP32差异经过后续编码与BF16缓存舍入，可能在量化边界放大。**此因果拆分仍为解释假设**，没有逐MemoryEncoder算子定位，不能称为已确定根因。

MTP D/E在第17帧首次生成2个不同Mask位。主运行保存`first_divergence.npz`和`first_mask_divergence.npz`。为完整证据另做2个独立在线复跑，分别保存frame17四层query、原64维feature、重建位置、原空间ID、对象指针、最近帧score、Attention输出，以及Pool buffer和Block Table；复跑仍各出现同样2位分歧。路径为`sm3c_results/evidence/mtp_{E_gray,D_binary}_segment/`。没有用参考Mask修复或继续冒充等价。

## 模式分开的成本与SM3-B复核

下表为单轮18帧实际PC阶段累计ms，不含CUDA kernel-only计时。CPU小计=压缩事务+读取+位置重建；不包含CPU/GPU传输。跨层读取、事务和迁移字节的原始记录均保留。

| 策略/布局/模式 | 事务ms | 读取ms | 位置ms | CPU小计ms | 同步H2D ms |
|---|---:|---:|---:|---:|---:|
| Top-K B Strict | 8.39 | 43.19 | 115.58 | 167.16 | 55.92 |
| Top-K E Strict | 20.10 | 43.87 | 113.01 | 176.98 | 55.86 |
| Top-K B Segment | 8.52 | 56.31 | 125.55 | 190.38 | 55.82 |
| Top-K E Segment | 20.81 | 44.21 | 122.38 | 187.41 | 56.54 |
| MTP B Strict | 10.69 | 47.91 | 122.39 | 180.99 | 62.65 |
| MTP E Strict | 20.73 | 47.32 | 120.83 | 188.88 | 63.82 |
| MTP B Segment | 10.48 | 66.73 | 116.91 | 194.12 | 61.78 |
| MTP E Segment | 19.92 | 44.03 | 115.79 | 179.74 | 64.91 |

Strict用预计算index一次高级索引，B/E总feature复制API调用均392；**Gray区间少不自动降低Strict读取操作**。Segment则B/E Top-K调用11395/612、MTP21707/568（含Prompt/Recent完整读取）。Gray确实降低Segment循环次数，但MTP负载已发生Mask分歧，因此其累计成本不能作为完全同轨语义等价加速证据。

SM3-B的单帧/冻结Trace结论只能保留为工程诊断。本轮Strict下B_union的CPU组件小计更低、构建更简单；Segment下Gray读取较便宜，但需要额外签名构建且出现闭环失败。不能混用Strict与Segment成本选赢家。每配置只有一次主性能采样；证据复跑不作独立性能重复统计，未报告显著性/手机加速比。

stage `host_to_gpu_sync`包含本层raw feature/position上传、GPU concat和同步；`new_memory_gpu_to_host_insert`包含新Memory BF16舍入、D2H/FP32提升与入池；`cross_adapter_with_validation`包含读参考/数值校验，不能称为Attention kernel时间。原始baseline阶段未同等埋点，其CSV为缺项而非零开销。A_dense索引构建没有迁移logger，亦标为未采集，未补造0成本。

## Memory所有权和实际内存

详见`SM3C_OWNERSHIP_AUDIT.md`。原Predictor末帧仍持有9MiB BF16 Memory feature；候选每帧t>=1已清掉其完整feature引用，长期所有权转到CASM。候选仍预分配16MiB CPU池，位置、Mask、索引和传输临时另计；不能把清掉9MiB历史直接称为进程节省9MiB。GPU峰值与RSS分别记录，未得到DRAM流量。

![Memory所有权曲线](sm3c_results/ownership_curve.png)

## 交付、复现与SM4选择

主脚本`sm3c_online.py`、顺序批处理`sm3c_batch.ps1`、独立`verify_sm3c.py`与成本聚合`summarize_sm3c.py`。运行目录采用exist_ok=False避免覆盖；新复跑应指定新root并独立创建baseline，证据复跑可明确reference-root只作比较。主结果`online_summary.csv`、`online_cost.csv`、`verification.json`，每run保存18帧logit、16份四层Mask、checks、ownership、分阶段时间、读取与迁移日志。baseline另保存原始Memory/位置和逐层Attention输出。早期Top-K A Strict未输出后加的allocator/容量字段，此缺项保留，不影响已有ownership/数值验证。

独立验证重新读全部分割输出与Mask，确认18配置完成；14个主配置（含2baseline）无严格超限；4个D/E Segment数值失败，其中2个MTP Mask分歧。失败照实保留，不把完成执行称为通过。

**推荐SM4先做B_union Strict**，A_dense为正确性控制，E_gray Strict为存储布局消融。D/E Segment在闭环等价问题解决前不作为生产等价候选。SM4计划见`SM4_NATIVE_VULKAN_PLAN.md`。本轮不实施SM4、不连接手机、不改vendor/权重/历史基线、不混入FlashAttention/Query、不推送远程；完成后暂停。
