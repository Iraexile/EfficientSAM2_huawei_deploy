# Phase D statistics appendix

- 观察单位：同一 bedroom18 视频的 F7–F17；D2/D3 采用逐帧配对描述。
- 汇总：Mean、Median、Min、线性分位数 P10；Boundary F1 容差 2 px。
- 持续目标丢失：新增空 Mask 连续至少 2 帧；恢复 episode 使用 IoU≥0.98 阈值。
- 不计算跨视频 p 值或置信区间，不把 11 帧当作独立视频样本。
- 局部误差：候选自身完整 Attention 为参考；整体漂移：E0 同帧同层输出为参考。
- 256 预算层：无额外 probe，局部裁剪误差和 Mass Loss 按定义为零，完整条件 Mass 不另测；相对 E0 漂移仍实测。
- FLOPs：NQ=4096、D=256，QK=2·NQ·Nk·D，PV=2·NQ·Nk·D；主路径和 probe 分开报告。
- 无 GT、无 Profiling、无加速结论。
