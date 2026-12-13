# RCR-07 固定增量执行协议

人工Issue #33，任务原文UTF-8 SHA-256 `db0b9ea3151971d1f29acc69b70503cc1c5d38731dc82864bb1cd9ec42971ca9`。父成果RCR-06 `8e9afb1f4b9d254329d4ded96454a404d7f94328`；所有算法直接import冻结reconstruction.py和RecoveryTrace，禁止复制后改算法。独立候选分支，不改Q75或冻结P1。

A只新增R1 dog60、bike-packing69、kite-surf50、goat90帧各一次独立F0→末帧。复用R1 soapbox/drift和P1/Q75六视频既有结果；旧Q50只有dog/drift/soapbox，其余标缺失。四个新增视频均完成，不因某个质量FAIL放弃其他已授权补证；若身份/技术失效停止。原Q100及几何通过控制按哈希复用，不再运行；各新增视频F0–F6一致，F7起真实缩形及因果反馈，GT只后置评分。新运行返回的logits/Memory另做直接finite扫描，不增加推理；历史Memory有限性证据边界不追溯补造。

B无论A的质量结果如何，新增R2 drift50帧一次，与既有soapbox组成独立两视频确认。A/B均沿用主J&F排除首尾，下降≤1pp且无新增连续空mask≥2或连续≥5帧下降≥10pp。单列J/F、F7至末帧、最差帧、空mask/严重连续退化、真实选择变化。六视频等权，保留kite-surf绝对低质量，不将相对门当绝对充分。

C仅R2两视频通过才触发，与R1六视频是否通过独立。冻结RCR-06 CPU FP324线程完整四层串行MA+真实SMR边界；A=R1、B=R2，soapbox和drift F7，必要预热每臂一次，ABBA/BAAB/ABBA各三轮共24正式槽位。复用Q100来源控制及完全不变的identity入口；新R2 CPU形状/次数/finite检查合并到预热，禁止重复Q75对照、另开恢复微基准或扩大profiling。

每臂实际自身串行状态，完整KV、2048代表相同坐标/顺序，单SDPA/单代表投影；包含Gather、恢复、均值、有效邻居mask、scatter/布局分配和Cross/FFN/S64/反馈。固定索引可预生成，不能预计算更新。总成本包括SMR，重复QK不引入。报告Mean/P50/范围、逐轮R1−R2与正向轮数；小差且符号/范围不稳定则INCONCLUSIVE，不补跑追正。不与旧绝对时间相减；理论QK/PV相同，不能把总差全归因于恢复算术。

D根据覆盖、质量、简单性与已配对净收益提出下一步候选建议，明确R2缺四视频；本轮不自动开展六视频R2或真机，不合并/替换Q75。归档脱敏必要源码、标量/有序ID证据、固定来源及普通成果回执后停止；正式GACP Claim/Approval/Result/执行与状态不变。
