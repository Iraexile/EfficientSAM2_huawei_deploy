# P4第一检查点验收摘要

完成P4-A/B，暂停等待审核，不进入C/D/E或后续优化。

动态QK占SDPA外层GPU区间 73.92%–76.48%；四段Softmax合计 7.13%–7.80%。

最重要的新发现是实际SLM关闭，历史Shared Memory描述混淆了条件源码和本设备执行分支。报告有新鲜runtime选项、Pipeline映射、逐Dispatch Timestamp、严格输出对拍和控制模式扰动；不能用它推断Maleoon芯片没有shared能力。

动态24例和K01共25个case、32个SDPA实例。每实例6段、每段10个正式样本；K01和动态范围分开。阈值atol=rtol=1e-4，NaN/Inf单列，未放宽。原始模型、CPU/K01历史和vendor保持不变，无commit/push。

优先建议下一检查点对真实QK/PV Shape做同设备GEMM标定，并检验实际scalar分支和访存/调度假设。不能因为QK占比高就提前选CASM、FlashAttention或Query Sparsity；这些方向仍待实测归因。

不能把SM4-B的Memory子系统时间与本次Cross Replay时间相加，推算CASM的完整Attention收益；统一链路重测仍是后续P4-G/H任务。本轮24例在USB通道中断后分段续跑，逐案例控制/插桩交替关系完整保留。

文件：P4_A_HISTORICAL_AUDIT.md、P4_SDPA_DISPATCH_PROFILING_REPORT.md、results/*.csv、figures/、device_results/、源码diff、资产哈希及本地恢复包。后续七份C–I报告和相关图表明确待执行，不生成空报告冒充完成。
