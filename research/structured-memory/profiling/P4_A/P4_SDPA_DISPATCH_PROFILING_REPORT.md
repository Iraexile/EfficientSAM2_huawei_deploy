# P4-B SDPA逐Dispatch性能报告（第一检查点）

## 结果与范围

24/24真实动态Cross Replay和K01固定Memory Attention通过原严格阈值。不是完整动态Memory Attention，也不是视频端到端；K07/steady未作为正确性通过基线。原始资产、权重和SMR选择未改。

动态QK占SDPA外层GPU区间 73.92%–76.48%；四段Softmax合计 7.13%–7.80%。

六次实际Dispatch映射：1 QK并写出完整Score，2 reduce_max，3 exp(score-max)原位更新，4 reduce_sum，5除sum归一化原位更新，6 PV。没有独立Score物化复制Kernel；QK写Score、PV读Score的成本无法从它们的计时中单独剥离。

| case | QK_ms | Softmax_four_median_sum_ms | PV_ms | QK_share | PV_share | QK_GFLOPs_s | PV_GFLOPs_s |
|---|---|---|---|---|---|---|---|
| p4_dynamic_mtp_f007_l0 | 1723.241 | 166.791 | 442.316 | 73.918 | 18.947 | 13.494 | 52.572 |
| p4_dynamic_mtp_f007_l1 | 2308.121 | 243.346 | 553.232 | 74.271 | 17.929 | 13.417 | 55.978 |
| p4_dynamic_mtp_f007_l2 | 1358.054 | 131.857 | 329.667 | 74.538 | 18.284 | 13.49 | 55.573 |
| p4_dynamic_mtp_f007_l3 | 1655.042 | 171.298 | 387.267 | 74.749 | 17.508 | 13.419 | 57.348 |
| p4_dynamic_mtp_f012_l0 | 1692.242 | 174.254 | 391.072 | 74.66 | 17.548 | 13.617 | 58.924 |
| p4_dynamic_mtp_f012_l1 | 2292.793 | 236.929 | 535.492 | 74.973 | 17.27 | 13.469 | 57.668 |
| p4_dynamic_mtp_f012_l2 | 1366.06 | 136.748 | 298.773 | 75.745 | 16.661 | 13.267 | 60.66 |
| p4_dynamic_mtp_f012_l3 | 1654.821 | 168.886 | 338.144 | 76.478 | 15.736 | 13.252 | 64.854 |
| p4_dynamic_mtp_f017_l0 | 1775.165 | 179.331 | 396.766 | 75.515 | 16.846 | 13.321 | 59.601 |
| p4_dynamic_mtp_f017_l1 | 2290.412 | 235.25 | 545.902 | 74.525 | 17.813 | 13.472 | 56.522 |
| p4_dynamic_mtp_f017_l2 | 1358.254 | 137.123 | 291.688 | 76.023 | 16.318 | 13.339 | 62.112 |
| p4_dynamic_mtp_f017_l3 | 1614.609 | 166.892 | 370.495 | 75.256 | 16.979 | 13.525 | 58.942 |
| p4_dynamic_topk_f007_l0 | 1436.902 | 143.682 | 311.767 | 75.872 | 16.536 | 13.486 | 62.154 |
| p4_dynamic_topk_f007_l1 | 1436.079 | 144.41 | 321.275 | 75.653 | 16.768 | 13.493 | 60.315 |
| p4_dynamic_topk_f007_l2 | 1434.835 | 143.615 | 315.105 | 75.795 | 16.599 | 13.505 | 61.496 |
| p4_dynamic_topk_f007_l3 | 1438.294 | 143.951 | 315.141 | 75.604 | 16.678 | 13.473 | 61.489 |
| p4_dynamic_topk_f012_l0 | 1459.321 | 148.322 | 322.06 | 75.667 | 16.656 | 13.307 | 60.298 |
| p4_dynamic_topk_f012_l1 | 1460.629 | 150.176 | 320.412 | 75.72 | 16.527 | 13.295 | 60.608 |
| p4_dynamic_topk_f012_l2 | 1458.702 | 148.138 | 321.336 | 75.599 | 16.715 | 13.313 | 60.434 |
| p4_dynamic_topk_f012_l3 | 1457.194 | 148.119 | 321.357 | 75.471 | 16.851 | 13.327 | 60.43 |
| p4_dynamic_topk_f017_l0 | 1458.297 | 147.227 | 314.79 | 76.051 | 16.309 | 13.34 | 61.797 |
| p4_dynamic_topk_f017_l1 | 1458.599 | 146.713 | 318.714 | 75.87 | 16.49 | 13.337 | 61.036 |
| p4_dynamic_topk_f017_l2 | 1464.172 | 147.01 | 318.472 | 75.718 | 16.656 | 13.286 | 61.083 |
| p4_dynamic_topk_f017_l3 | 1458.107 | 146.608 | 319.191 | 75.957 | 16.448 | 13.341 | 60.945 |

表中Softmax列为四个Dispatch中位数的和，仅描述分解，不称为独立组合路径实测；逐样本真实总区间见fine_samples与dispatch_samples，不以中位数相加构造模型延迟。

## 真实执行分支与历史更正

本机prefer-slm=0，Net::load_param会将use_shader_local_memory置false；本轮P4_OPTIONS明确记录slm=0。由gpu.cpp的编译define和sdpa_cross.comp条件分支可知，实际QK/PV保留4×4输出tile、local8×8，但走逐K循环，不启用shared数组/展开8分支。**实际shader shared=0、内部barrier=0**。源码条件分支中2×8×9×vec4=2304B数组和K展开8存在，却不是当前执行路径。不能沿用历史“本机SDPA已用Shared Memory”的表述。

Softmax也未使用shared/subgroup归约：真实dims3、axis=-1→2时，每个有效归约输出线程串行遍历w=Nk；exp/div是逐元素。实际local（可为4×4×4）、group、推送常量、elempack、cstep、binding offset/capacity完整列在runtime_dispatch_inventory.csv。设备报告名义subgroup64，未强制设置每条pipeline subgroup，不把名义值当作每条shader的硬件实测。

## 计时机制与提交边界

隔离command_p4.cpp替代原静态库同ABI命令记录对象，原源码/库/Shader只读；未改class布局、数学或Barrier。按实际Pipeline指针登记名称（QK/PV和四个Softmax成员），未知名称/非6次Dispatch直接失败。command_p4.diff与源码哈希用于核查。

每条Dispatch3个Compute-stage Timestamp：输入资源barrier之前、实际dispatch之前、dispatch之后。后两者是dispatch GPU区间；前一段包含资源barrier、binding/push及query开销，**不是纯barrier时间**。外层仍使用原layer前后query和原层submit_and_wait；没有逐Dispatch提交。控制模式仅关闭内部query，保留相同Host metadata采集；共同query pool容量128，reset在外层query0前。

Timestamp period156.25ns，有效64bit；来自本轮每job设备信息。小于64bit按mod回绕；64bit回绕显式拒绝，不静默出错，本轮未观察回绕。CPU submit/wait和GPU时间重叠，不可相加。正式采样没有中间读回，前两次独立正确性后，两次/模式预热，再5个BAAB块、每模式10次实测。每个Dispatch N=10，均值/标准差/P50/P90及五个块成对重采样的95%描述性区间保留；小样本和DVFS下区间不等于硬件因果证明。

复制的旧UI和stdout初始化header仍可能写14次旧协议；实际循环为26次，以fine_modes.csv、实际iteration0..25及独立计数为准，不照抄旧静态说明。空Query循环保留14次，按新phase映射其中8次为measured，N单独报告。源级显式shared=0不等同于ISA spill/寄存器或物理LDS统计。

空Query对N=200，P50=0.003750ms，P90=0.005641ms。各SDPA插桩相对控制P50变化范围 -0.695%–0.882%，逐层明细见profiling_perturbation.csv。空对只用于扰动参考，不从各段耗时强行减去，也不是Kernel时间。


## 工作量与证据边界

QK/PV FLOPs=2MNKB（1 MAC=2 FLOPs），不含scale/exp/比较/除法。Softmax FLOPs标N/A，不能把exp当作一次FMA。逻辑最小字节由实际Shape推导；原始shader可能多次发起逻辑读取，cache行为未知。表中GFLOPs/s是算法有效吞吐，逻辑字节不是DRAM计数，未构造实测DRAM Roofline。

当前仅证实QK是主要时间位置、同算量QK/PV时间不同。计算吞吐、数据复用、线程映射、score读写、调度或同步各自原因仍需P4-C/D/E；不基于本报告宣布compute-bound/memory-bound，不开展Kernel消融。

## 失败与恢复

完整轮次在14例完成后发生USB反向通道中断，页面显示服务器连接失败而PC服务仍返回200。已重建本轮端口并按jobs_resume.json只续跑剩余10例，未覆盖前14例。结果是同设备分段完成的24案例测量，不宣称没有采样间断；环境记录保留该时间段。没有跨案例计算策略加速比。

初始插桩对可选空Buffer取offset造成SIGSEGV，已保护空值；Query API要求vector覆盖first+count且在first偏移写入，已按22元素/offset4修正。MTP smoke因零字节stderr无Content-Length导致回传异常，Native本身正确成功，已修复服务并在24例完整轮次重测。所有失败日志保留，不算GPU不支持。首次Ability启动无请求，第二次启动正常；没有凭初次launch成功声称计算完成。
