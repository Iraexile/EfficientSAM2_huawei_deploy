# CAT-00V：Val30 全量逐帧 Block 选择分布可视化

## 1. 结论与证据边界

本轮完成 **30/30 视频、61/61 对象、14,228/14,228 条事件**的只读可视化与全量自动反校验，覆盖和像素验收均 **PASS**。浏览入口为 [index.html](index.html)，目录说明见 [INDEX.md](INDEX.md)。

输入仅为 CAT-00 固定档案中的 **Phase-B P0、FP32、U50-S64** 条件帧 Block IDs；不是 P1+B2 或完整 SCMA 的 Val30 闭环选择结果。未重新运行模型、未生成新选择、未测量性能、未连接 Mate 80。所有图均由 ID 派生，不含 DAVIS 原帧、模型或私有张量。

**主要定性结果：** 主导大分量普遍存在，但并非单一紧凑块可以概括全部事件；多岛、边缘条带、零散碎片和局部棋盘状间隙均有清晰反例。相邻帧集合通常稳定，但存在少数显著突变。四层具有稳定的全局拓扑差异，L2/L3 平均更聚集，L0/L1 更分散；具体视频仍须逐帧观察。上述结论仅描述选择集合的几何形态，不能推出缓存命中、物理地址连续、分割质量或加速收益。

## 2. 固定来源与独立复核

- CAT-00 档案 Commit：`ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a`。
- Phase-B 科研来源 Commit：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`。
- 原始输入：`results/phase_b/raw/val/U50-S64/<video>/selection_events.json`。
- 对照：`pc/structured_memory/cat00/evidence/topology_events.csv`、`case_manifest.json` 和 `provenance.json`。
- 数据集 Manifest SHA-256：`2a12395fe00289f6ca536106eb054e421ad48e330ac80eb538b58206d1536d22`。

逐视频复核 `task.json == run_summary.task`、运行状态与全部结构检查、U50-S64/S64、`[128,128,128,128]` 预算、理论帧/对象/层全集、统一代码来源哈希、P0 的重复正式 K Projection 标记。每条事件均满足 128 个升序唯一 ID、范围 `[0,255]`，并按 `<128q` 原始字节重算 SHA-256。14,228 个事件键与 CAT-00 拓扑表完全对齐，缺失 0、重复 0、非法 ID 0。30 个选择文件及 task 文件 SHA 均与 CAT-00 固定档案一致。完整结果见 [source_audit.json](evidence/source_audit.json)。

## 3. 生成方法与全量验证

Block ID `b` 固定映射为 `(row=b//16, col=b%16)`。分页图每页最多 4 个真实观测帧，列为帧、行为 Layer 0–3，标注 video/frame/object/layer、selected=128 和 ID SHA 前缀；没有补值或插值。

| 交付 | 数量 | 用途 |
| --- | ---: | --- |
| 分页 contact sheet | 910 页 | 全量逐事件浏览与四层并排比较 |
| 四层 GIF | 61 个，共 3,557 帧 | 每个 video/object 的真实帧序时间浏览 |
| 对象/层频率热力图 | 244 张 | 时间平均选择频率，不是注意力权重 |
| 视频代表帧总览 | 30 张 | 每视频全部对象的首/中/末观测帧 |
| 全局层频率图 | 4 张 | Val30 层间空间偏好对照 |
| 代表案例图 | 4 张 | 紧凑、碎片化、Row-run、时间突变 |

生成器重新打开每张分页图，对全部 `14,228 × 256 = 3,643,968` 个格子中心像素与原始 ID 矩阵逐一比较，全部一致。每条事件可通过 [event_index.csv](evidence/event_index.csv) 找回源 ID SHA、分页路径、页内行列、动画和热力图。动画按真实 frame ID 排序，显示帧率是浏览参数，不是模型延迟。

四邻域分量按未访问 Block ID 升序起点和深度优先搜索编号；最大分量并列时保留最早发现者。辅助图中黄色为最大分量，其他颜色只区分分量，不表示重要性或权重。

## 4. 代表案例的事前选取

以下规则只使用 CAT-00 已冻结统计，在查看图像前确定，未按视觉美观筛选：

| 类别 | 确定性规则 | 精确事件 | 图 |
| --- | --- | --- | --- |
| 紧凑聚集 | 最大 `largest4_share`，同值取更少分量 | soapbox / F92 / O1 / L0；1 分量，占比 1.000 | [compact.png](figures/summary/representative/compact.png) |
| 碎片化 | 最小 `largest4_share`，同值取更多分量 | soapbox / F23 / O2 / L0；16 分量，最大占比 0.203 | [fragmented.png](figures/summary/representative/fragmented.png) |
| Row-run | 最大 `mean_run`，同值取更少 Row-run | pigs / F77 / O3 / L2；14 段，平均段长 9.143 | [row_run.png](figures/summary/representative/row_run.png) |
| 时间变化 | 最小相邻帧 Jaccard | bmx-trees / F9 / O2 / L1；J=0.4545 | [temporal_change.png](figures/summary/representative/temporal_change.png) |

完整机器可读记录见 [representative_cases.json](evidence/representative_cases.json)。CAT-00 的 72 Case 分层池保持原样，未被本任务修改。

## 5. 七项定性问题

下文区分 **[直接观察]**、**[CAT-00 统计复述]** 和 **[研究者推断]**。描述统计的复算见 [qualitative_analysis.json](evidence/qualitative_analysis.json)。

### 5.1 是否存在明显主导的四邻域分量？反例是什么？

**[CAT-00 统计复述]** 94.18% 的事件最大分量占至少 64/128 Block，67.42% 占至少 96/128，说明主导分量普遍；但只有 2.47% 是单一分量。最大分量占比最低为 0.203。

**[直接观察]** soapbox/F92/O1/L0 的 128 Block 构成一个连通整体；soapbox/F23/O2/L0 则分裂成 16 个分量，多个岛状区域均不可忽略。mbike-trick/F43/O1/L0、gold-fish 等低占比样本也列入反例索引。对应图为 [compact](figures/summary/representative/compact.png)、[fragmented](figures/summary/representative/fragmented.png) 和 [soapbox 分页](figures/per_frame/soapbox/object_2/page_0005.png)。

### 5.2 小组件是附属碎片，还是多个规模相近区域？

**[CAT-00 统计复述]** 第二分量至少为最大分量一半的事件仅占 6.96%，因此多数事件可描述为“主导块加附属碎片”。但第二分量达到 16 Block 的事件占 27.18%，35.22% 的事件至少有 10 个四邻域分量，11.94% 至少有 8 个孤立块；多岛和碎片并非罕见边角情况。

**[直接观察]** motocross-jump/F14/O2/L0、L1 同时存在上部宽条带和中下部岛状区域，不能只保留最大块来描述形态；soapbox/F23/O2/L0 更呈多个中型区域与边缘小块并存。见 [motocross-jump 分页](figures/per_frame/motocross-jump/object_2/page_0002.png)。

### 5.3 是否有条带、边缘、棋盘或其他规律结构？

**[直接观察]** bike-packing/F7/O1 的 L0/L1 可见顶底行、左右列及离散小段的混合，L2 转向中央聚集；motocross-jump/F14/O2 多层存在横向顶带与侧边条带；pigs/F77/O3/L2 则呈长水平 Row-run 的大实心区域。bmx-trees/F75/O2 的 L0/L1 有中央竖带，L2/L3 更偏下方整块。局部可见交替空洞或棋盘状间隙，但未据此宣称严格全局周期棋盘。

**[直接观察]** 全局平均频率图也显示 L0 的外围行列频率较高，而 L2 中央区域更突出。见 [bike-packing 分页](figures/per_frame/bike-packing/object_1/page_0001.png)、[Row-run 案例](figures/summary/representative/row_run.png)、[L0 频率](figures/summary/global_layer_0_frequency.png)、[L2 频率](figures/summary/global_layer_2_frequency.png)。

### 5.4 同一对象随时间通常平滑还是突变？

**[CAT-00 统计复述]** 13,984 个相邻帧对的集合 Jaccard 平均 0.878、中位数 0.925；8.42% 低于 0.70，只有 11 对（0.079%）低于 0.50。因此“多数相邻帧集合重合较高”成立，但这不是物理运动平滑性的证明。视频均值最低的包括 motocross-jump 0.800、libby 0.806、drift-straight 0.808。

**[直接观察]** bmx-trees/O2/L1 从 F8 到 F9 出现明显重构，中央块、顶部和边缘集合同时改变，Jaccard 为全量最低 0.4545；同页 F7 与 F10 可用于前后对照。见 [bmx-trees 首页](figures/per_frame/bmx-trees/object_2/page_0001.png) 与 [时间突变案例](figures/summary/representative/temporal_change.png)。

### 5.5 四层是否相似？是否有稳定层间差异？

**[CAT-00 统计复述]** 同帧相邻层 Jaccard 平均 0.612，中位数 0.620，1.00% 低于 0.40。全量均值呈明确层次差异：

| Layer | 最大分量占比均值 | 四邻域分量均值 | Row-run 均值 |
| --- | ---: | ---: | ---: |
| L0 | 0.684 | 11.27 | 46.04 |
| L1 | 0.760 | 11.37 | 46.83 |
| L2 | 0.883 | 6.43 | 31.43 |
| L3 | 0.850 | 4.88 | 40.33 |

**[直接观察]** soapbox/F23/O2 从 L0 的多岛碎片转为 L2/L3 的大块聚集；bmx-trees/F75/O2 的 L0/L1 与 L2/L3 也有明显形态差别。全局频率图与事件图支持“层间差异稳定存在”，但不能据此认为每个视频的每层都遵循同一模板。见 [soapbox 分页](figures/per_frame/soapbox/object_2/page_0005.png)、[bmx-trees 末页](figures/per_frame/bmx-trees/object_2/page_0018.png)。

### 5.6 平均统计是否掩盖不同模式？

**是。[直接观察 + 统计复述]** 全局最大分量占比均值 0.794 同时覆盖 soapbox/F92/O1/L0 的单连通整体、soapbox/F23/O2/L0 的 16 分量多岛、pigs/F77/O3/L2 的长 Row-run，以及 bmx-trees/F9/O2/L1 的时间突变。视频均值也从 gold-fish 的 0.668 到 camel 的 0.945 不等。只报告全局均值会掩盖层间、视频间和同视频不同对象间的结构异质性。

### 5.7 哪些观察可形成可证伪假设，哪些不能推出性能结论？

以下是 **[研究者推断]**，不是本轮验证结果：

1. **分层数据组织假设：** L2/L3 的大分量占比更高，可能对 Block 级 Packing 更有利；L0/L1 的碎片化可能增加索引与小段搬运成本。可在同一批固定 ID 上按层分别测量逻辑字节、实际 Gather 和完整读取延迟来证伪，不能由图形直接宣称加速。
2. **时间复用假设：** 高平均相邻帧 Jaccard 提示稳定交集可能减少重复准备，但 8.42% 低于 0.70 的对及 bmx-trees 突变要求精确 ID 校验和回退。应测量真实复用率、校验成本与质量等价性。
3. **多模式编码假设：** 长 Row-run、单大连通块和多岛集合可能需要不同组织方式。可在 camel/pigs、soapbox、motocross-jump 的固定案例上比较通用分量编码与 Row-run 编码的实际成本；选择分布本身不决定最优方案。
4. **边界偏好假设：** L0 的全局频率图显示外围行列偏好，可进一步检验其在逐视频层面是否稳定，以及是否由坐标/采样机制造成。当前没有原图和注意力分数，不能赋予语义解释。

**不能推出的结论：** 四邻域相连不等于物理地址连续；Row-run 不等于连续 Token 内存；平均频率不等于注意力权重；稳定 ID 不等于缓存命中或质量保持；视觉整齐不等于 GEMM/GPU/CPU 更快。

## 6. 浏览、复现与限制

- 离线入口：[index.html](index.html) + `data.js`，支持 video → object → page，并链接动画、视频总览和 L0–L3 热力图；不依赖 CDN 或网络。
- 轻量索引：[event_index.csv](evidence/event_index.csv)、[navigation.json](evidence/navigation.json)。
- 生成与校验：[generate_cat00v.py](generate_cat00v.py)、[analyze_qualitative.py](analyze_qualitative.py)、[verify_artifacts.py](verify_artifacts.py)；方法见 [REPRODUCE.md](REPRODUCE.md)。
- 文件级哈希：[artifact_manifest.json](evidence/artifact_manifest.json)。

本批记录没有原图、Q/K/V、注意力质量、物理内存布局或性能计时，故不能进行对象语义叠加、Replay 正确性、P1+B2 等价性或延迟判断。GIF 与热力图只是已归档 ID 的重排显示，不补充任何缺失信息。历史 CAT-00 的完整 CPU Replay UNKNOWN 和其他历史 FAIL 均保持不变。
