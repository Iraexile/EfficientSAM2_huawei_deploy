# CAT-00：条件帧空间拓扑与代表性 Replay 样本

任务：[Issue #12](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/12)。人工授权研究交接，非正式 GACP Task/Approval/Claim/Result。冻结研究基线 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`；本轮未修改推理算法、连接手机或运行新模型。

## 结论

**CAT-00 数据审计与 72 Case 冻结 PASS；完整 CPU Replay 可执行性仍 UNKNOWN。** Phase B 的 30 个 Val 视频、61 对象、F7 起四层共 14,228 条真实 U50-S64 选择事件具有完整帧/对象/层键、128 个有序独立 Block IDs 和一致的来源身份，足以开展空间拓扑描述与共同样本选择。这批记录是 PC PyTorch **P0、FP32** 因果闭环，不是 P1+B2 的 Val30 完整输入。72 Case 均只有真实 Block IDs 与 SMR 计数/哈希等事件元数据，尚无每 Case 的完整 Q/K/V 和参考输出，不能宣称 Replay 已可运行。

在 16×16 空间 Block 网格上，单事件四邻域分量平均 **8.49** 个（中位数 8，范围 1–29），八邻域平均 **6.19** 个（中位数 6），Row-run 平均 **41.16** 段（中位数 42，范围 14–79）。最大四邻域分量占 128 Block 的平均 **0.794**（中位数 0.836）。这表明选择集合同时有大块聚集和多段碎片；无随机空白对照或性能实验，不能把这些描述直接解释为加速证据。按固定规则得到 6 视频、每视频 3 个稳态帧、1 对象、4 层，共 **72 Case**。

## 来源与覆盖

- `results/phase_b/raw/val/U50-S64/<video>/selection_events.json` 30 文件；每视频 `task.json` 与 `run_summary.json` 一致且 PASS，来源 SHA 统一，预算 `[128,128,128,128]`，S64 固定 64 Query，重复正式 K Projection 指示 P0。每条 Block ID SHA-256 复算一致，全部 14,228 条 `(video,frame,object,layer)` 键唯一且覆盖理论全集，缺失 0、重复 0。
- 数据 manifest SHA-256：`2a12395fe00289f6ca536106eb054e421ad48e330ac80eb538b58206d1536d22`。逐视频源文件 SHA、task SHA、协议源 SHA 均见 `evidence/provenance.json`。历史 Phase B 原始执行代码身份对应 `0da23b3c`；f90cda7 的 P1 可选分支不改变评分到 `select_block_ids` 之前的控制流，但未提供 Val30 P1 逐事件 ID 与 P0 的独立对拍，因此**跨完整闭环选择集合一致性 UNKNOWN**。
- 固定 B2 在线证据 Commit `857f330d357904c57cf3583038458d156295e51d` 经远程源码读取，未合并进 f90cda7；该 Mate 80 路径为 MindSpore Lite CPU FP32、4 线程，实际 native 构建 `-O0`，报告的帧级 E2E 稳定收益门未通过。不得将该路径或 P1 质量与本批 P0 拓扑混报。

## 拓扑定义与观察

Block ID 映射为 `(row=id//16,col=id%16)`。四/八邻域分量、最大分量占比、孤立块、Row-run、段长、同行段间隙、逐行容量直方图、分量包围矩形填充率都逐事件保存于 `evidence/topology_events.csv`；各视频汇总在 `evidence/topology_videos.csv`。逐事件分布以 JSON 直方图列保存，空行不形成 Row-run。相邻帧同对象同层的选择 Jaccard 平均 **0.878**（13,984 对）；同帧同对象相邻层平均 **0.612**（10,671 对）。首个活跃帧/首层记缺失，不填 0。

空间四邻域相连不等于 CPU 物理地址连续。现有 64×64 Token-major 条件帧中，一个 4×4 Block 是四组每组 4 个连续 Token，组间跨 64-Token 行；水平相邻 Block 仅在对应 Token 行局部相邻。全 16 Token 连续需要真正 Block-major 布局或显式 Packing。Row-run 指标只描述空间几何，不证明缓存命中或 GEMM 友好性。

## 固定 72 Case

预先记录于 `PROTOCOL.md`：按视频最大四邻域分量占比中位数排序、每 10 视频一层；每层取单/多对象各 1，按冻结 Row-run 规则决策。对象固定 ID 1；在 F10 至倒数第二帧的四层齐全区间取 25/50/75% 最近帧。没有缺失回退触发。精确 128 Block IDs、SHA 和来源事件文件 SHA 在 `evidence/case_manifest.json`。

| 层级 | 单对象视频／帧 | 多对象视频／帧 |
| --- | --- | --- |
| 低 | dog：22、34、46 | bike-packing：24、38、53 |
| 中 | drift-straight：19、29、38 | kite-surf：19、29、38 |
| 高 | goat：29、49、68 | soapbox：32、53、75 |

该分层只使用选择拓扑，不使用质量或性能筛选；Row-run 多样性在样本池中有体现。72 个 Case 属于 **P0 选择记录**，不是 SCMA 完整闭环样本或性能测量。

## Replay 输入契约和后端缺口

| 输入／输出 | CAT-00 现状 | 后续严格 Replay 要求 |
| --- | --- | --- |
| 选中 Block IDs、顺序、原 Token 位置 | 72 例已冻结，可回读哈希 | 保持原排序与 4×4→64×64 Token 映射，不能重排位置语义 |
| Q 与条件帧全量 K/V | 未按 72 例保存 | 每层真实 Q、投影前后条件帧 K/V，FP32 计算与原始位置/RoPE；P1 需记录 K 复用边界 |
| 其余 Memory、SMR 与 Pointer | 仅事件计数、Nk、SMR mask 哈希 | 实际 history/recent/pointer K/V、逐层 SMR mask、时间编码及所有权/生命周期 |
| 参考输出和反馈 | 未按 72 例保存 | 同状态完整 Attention 输出与 Recent Score/Value 反馈，逐位或预定严格容差对拍 |
| 执行环境 | Phase B 为 CUDA PyTorch P0；既有 C1 PC 微路径单线程 | 独立 PC CPU FP32 四线程后端、固定线程/亲和/编译优化与可观察输出，统一 GEMM、stride、Packing 计时边界 |

此前 C1 PC C++17 Runner 的 `single_thread_native=true`，A0/A1、A0/A2 修正后均 FAIL，不能作为四线程完整 Attention Replay 的性能证据。Mate 80 B2 虽是四线程 MindSpore Lite，但仅单 Train 片段且 `-O0`，不能代替 PC 四线程对照。现有 CAT-00 数据不含 GEMM 执行、真实 stride/packing 流量或线程调度日志；可移植性需在后续共同 72 Case 的同一输入与编译契约下单独验证。GPU 仅可辅助输入采集，不能混为 CPU 性能样本。

## H1 与下一步研究建议

**H1 目前仅有可用于实验设计的空间结构描述，没有正收益证据。** 128 Block 集合常见大分量，但平均约 41 Row-runs 与 token-major 跨行间隔使“直接连续访存”未经证实。后续最值得先在固定 72 Case 上隔离验证的机制是 CAT-01 的 Split-KV（共享 Q、保持完整选中集合及其他 Memory），再与 CAT-02 的等容量 Row-run/邻域组织比较；CAT-03 的物理 Block-major/Direct Access 应等待 KVR 数据组织定案。此处是建议，不构成 CAT-01–05 启动授权。

## 文件与限制

- `evidence/topology_events.csv`：逐帧对象层记录；`topology_videos.csv`：视频级汇总；`case_manifest.json`：固定 72 IDs；`provenance.json`：源哈希和覆盖。
- `evidence/topology_video_map.png`、`topology_distributions.png`：拓扑图。`analyze_topology.py` 和 `plot_topology.py` 可复算统计与图；复现方法见 `REPRODUCE.md`。
- 未上传权重、原始 DAVIS 帧、私有 Q/K/V 张量或凭据；未运行 CAT 性能矩阵、真机或新推理。所有历史 FAIL 保留；本轮无正性能结论。
