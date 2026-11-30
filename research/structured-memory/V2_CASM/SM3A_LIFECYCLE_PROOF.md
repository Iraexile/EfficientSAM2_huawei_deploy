# SM3-A 生命周期安全性证明

日期：2026-11-28。证明适用域为 P0 保存的单对象、18 帧、正向连续、stride=1、无新 Prompt、无状态重置、无 Frame Prune/Memory Filter、固定原始 SMR 参数的执行 epoch。域外统一 **BLOCKED/保留 Dense Memory**，不作全路径安全声明。

## 实际类与数据路径

P0 `p0_smr_trace.py:build_predictor` 构建普通 `SAM2VideoPredictor`，`Mem_filter=False`。`build_model/window_bypass.py:1749-1754` 把 predictor 类替换为普通 `SAM2VideoPredictor_bypass`，仅 `Mem_filter=True` 才选 Mem Filter 变体。Base 仍为普通 `sam2/modeling/sam2_base.py`。本结论检查这条路径，不采用 `sam2_base_mem_filter.py` 的缓存过滤语义。

`sam2_base.py:837-889` 先保留条件帧，按时间选择最多六个非条件帧，取 feature 和空间位置，再加随 t_pos 变化的时间位置编码。`window_bypass.py:1312-1336` 仅对中间五帧 bool 索引，保留首帧、最近帧和尾部对象指针。`:1404,1460` 返回最近空间帧 4096 个 key 对应的 score；不是为当前新编码的 Memory 生成 score。

因此在 **g 帧完成 Attention 后生成的 mask 描述 Memory g−1**。P0 日志的 mask_gen.frame 是生成时刻，不是被选择 Memory Frame ID。`sam2_base.py:1264-1293` 每次创建新 bool tensor，队列最多 5 项；`sam2_video_predictor_with_bypass.py:1759-1765` 按层拼接。当前无 frame prune 的已审路径未修改旧 mask，FIFO 容器更新不等于重算旧帧 mask。未把“文件名 gen_f007”当成 Memory 7。

## 有限域内推导

以 0 为 Prompt。预测 t 的空间帧按 `[0] + [max(1,t−6),…,t−1]` 升序组织。t=2 起生成 mask；g=2..6 填满五项，t=7 首次消费。对 t>=7，中间帧 `[t−6,…,t−2]` 对应生成时刻 `[t−5,…,t−1]`。本轮逐个消费 mask 与对应生成 mask 比较全部一致，并在连续 ma_io 文件中核对同一 Memory Frame 的 feature，162 次逐位一致。

对非 Prompt 历史帧 f>=1：

- 其 mask 在预测 f+1 的 Attention 后生成；该次仍需要完整 f 做 Attention 和最近帧重要性统计。
- 最早允许压缩的消费边界为 **t_safe=max(7,f+2)**，且必须等待先前引用 Dense f 的 GPU 工作完成、四层 mask 已冻结、Frame/Object/Generation 映射核对成功。
- 后续稀疏读取预测帧为 `[max(7,f+2), f+6]`；当前视频末尾之后的次数只视为右删失，不能算已观察复用。
- f+7 起退出空间 Attention 的近期帧读集合。这是**逻辑退休**，不等于原 Predictor 从 output_dict 删除完整历史数据。原缓存可能为交互/重跑保留，CASM 若支持这些能力则不能不可逆删除它。

`lifecycle_trace.csv` 给每帧生成、最后完整读取、最早压缩边界、观察到的复用帧及右删失状态。每策略全部16个候选帧的观察均值3.4375次；完整观察到空间退休的 f1..10 为1,2,3,4,5,5,5,5,5,5次，平均4次。末尾帧含零次/部分复用，未外推为五次。

## 必须满足的安全判据

只有同时满足以下条件才允许从 Dense 转为 Compact：四层 mask 与真实 Frame/Object ID 对齐且不可变；未来读取集合均是固定 S_l 的子集；不再是最近完整帧/条件帧；没有尚在飞行的读写引用；位置编码按原 Token ID 保留且当前时间编码可重建；当前 epoch 禁止逆向/回溯/交互重跑；空间退休不影响对象指针生命周期。否则保留 Dense。

时间位置编码随帧龄变化，不能把某次 ma_io.memory_pos 的“空间+时间”值一次压缩后永久复用。v1 最安全做法是缓存选中 feature、原始空间 ID/空间位置，消费时按原运算顺序加入当前时间编码。当前 Strict Oracle 验证的是每次保存的实际位置张量恢复，尚未实现跨时刻缓存更新。

## 例外路径

| 路径 | 源码依据及风险 | 状态 |
|---|---|---|
| Prompt/额外条件帧 | Base 选择 conditioning frames；条件帧可持续完整参与 | PIN_DENSE |
| 最近帧 | 最近4096 token用于完整 Attention及下一份score | DENSE 到 f+1读完 |
| 跳帧/stride≠1 | Base 取样索引和生成条件 `(frame_idx−1)%stride` 不同 | UNSUPPORTED，重证帧映射 |
| 置信度过滤/Mem Filter | P0明确未用变体；普通 predictor 中 obj_theta 路径涉及窗口选择，不能推广为 Memory filter安全性 | BLOCKED |
| 目标消失/多对象 | Base 编码 no-object embedding，逐对象队列；P0只有单对象样本 | BLOCKED 泛化，保留完整数据 |
| 重新Prompt/纠正/清除历史 | predictor 的 cond/non-cond 迁移及 `_clear_non_cond_mem_around_input` 可重建历史 | BLOCKED，不可逆压缩前须结束该能力或保留可恢复副本 |
| 逆向/回溯 | Base `track_in_reverse` 改用未来帧；旧历史可能再成最近完整帧 | BLOCKED |
| reset/end-of-video | predictor 清空 mask FIFO；Generation需要失效，异步引用须完成 | 新epoch，禁止沿用旧Compact表 |
| 对象指针 | Base 单独收集可达16个历史指针，每指针拆4 token；排除空间RoPE | 独立保留，不随空间块提前回收 |

结论：四层并集压缩的**集合充分性成立**；当前 P0 有限 epoch 的生命周期可证明；通用交互 Predictor 的不可逆压缩安全性未证明。应以受限前向 epoch 为 SM3-B 的明确接口，而非修改通用 Predictor 的缓存承诺。
