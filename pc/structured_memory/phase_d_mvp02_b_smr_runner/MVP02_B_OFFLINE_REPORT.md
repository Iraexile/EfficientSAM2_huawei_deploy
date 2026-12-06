# Phase D MVP-02-B：极简 SMR 索引及统一 Runner 离线报告

## 1. 结论

**Issue #8 离线 PC 正确性验证与统一 Runner smoke 均 PASS。**

在既有 dog-agility F7 的 20 个真实历史帧／层 Case 和 2 个无筛选控制上，B0、B1、B2 的 Feature、Position 均逐字节一致，int64 Token ID 顺序完全一致，输出 capacity 相同。三种变体对五类非法 SMR 输入均显式拒绝。B2 在全部 20 个历史 Case 中保留原 SMR 所有者并直接复用原 `vector.data()`，未复制 ID、未创建索引元数据或动态索引。

统一 Runner 完成 264 条单迭代原始计时记录和 88 项 B1/B2 对 B0 的输出／容量对照，全部通过。`prepare_read` 采用真实连续计时，不是独立阶段耗时之和。

本轮**不进行 PC 性能排名，不宣称性能收益**。成果按普通成果归档，不是正式 GACP Result，不推进任务状态。历史 `Historical policy/Context pair has no reviewed trust anchor` 问题保留，GACP 整体投影仍按 `unverified` 边界理解。

## 2. 固定身份与范围

- Task：`urn:uuid:e34b4e8c-6824-425f-9ab8-8dce57f8bff5`
- Definition SHA-256：`c4d17b195739c75cf2eb86775c91156aacbcc646e719fd78aa92b54ca0dcbdf2`
- 科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`
- 复用 MVP-01-B 普通成果：`846fab162f5632016c646b2b8ecbf241394c8c8a`

未修改正式推理入口，未重生成模型或诊断资产，未执行 HDC、真机、GPU、NPU、A/B 集成、Rolling Pool、跨帧 Cache、图复用或 MVP-02-C。Issue #9 只读核验，未执行。

## 3. 实现

三个变体共享以下语义：

1. NCHW `[1,64,64,64]` → Token-major `[4096,64]` 的 FP32 Write。
2. 同一 `AppendRow` Feature 拷贝、空间／时间 Position FP32 加法和 int64 输出 ID。
3. 同一 `OutputWorkspace::ClearAndReserveB` 预留策略。
4. 历史帧严格验证 204 个、范围 0–4095、严格递增且唯一的 SMR ID。
5. 条件帧和最近帧保持无筛选 4,096 Token 路径。

| 变体 | 实现 | 每历史 Case 读取路径 | 准备与元数据 |
|---|---|---|---|
| B0 | 原扫描＋`std::find` 基线 | 1 次 4,096 扫描、4,096 次 find、814,878 次元素比较 | 无索引 |
| B1 | 复用 MVP-01-B 双向 `SelectionTable` | 204 次直接索引，无扫描／find | 构造 4,300 写入；Build 4,708 写入；17,200 字节 |
| B2 | 原 SMR 所有者＋数据指针 | 204 次直接索引，无扫描／find | 204 次校验读取；ID 复制、逆表、排序和动态索引分配均为 0 |

20 个历史 Case 的 B0 `find` 元素比较合计 **16,297,560** 次。B1 的固定双向表是否值得其准备和元数据成本，不在本轮以单次 PC 延迟判断。B2 的零复制只针对 ID 索引，不改变 Feature／Position 输出搬运。

统一接口还预留 `SharedBlockIds` 字段，但 B 端当前拒绝非空 Block IDs；A 端未接入，本轮没有 A/B 集成结论。

## 4. 真实输入与因果映射

使用既有 M2 诊断资产，不重新运行视频：

| 读取内容 | Feature 帧 | SMR 生产帧 | 层 | tpos |
|---|---|---|---|---:|
| 条件帧 | F0 | 无 | 不适用 | 6 |
| 历史帧 | F1–F5 | 分别为 F2–F6 | 0–3 | 5、4、3、2、1 |
| 最近帧 | F6 | 无 | 不适用 | 0 |

历史 Feature F1 消费 F2 产生的 SMR，其余依此类推；F7 生成的 SMR 不用于 F7 自身历史读取。29 份输入的字节数与 SHA-256 全部登记于 `results/input_manifest.json`，公开成果不含 Tensor、模型或数据集。

## 5. 正确性结果

编译参数为 `-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic`，未启用 fast-math。登记编译器为 `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`，两个构建和两个运行退出码均为 0。

| 检查 | 数量 | 结果 |
|---|---:|---|
| 真实 Case／变体 | 22×3＝66 | 全部 PASS |
| 每 Case 的 B0/B1、B0/B2、B1/B2 两两比较 | 22×3＝66 | Feature／Position mismatch bytes 均为 0；ID 顺序一致 |
| 每变体 Feature 比较值 | 785,408 | 逐位一致 |
| 每变体 Position 比较值 | 785,408 | 逐位一致 |
| 输出 capacity 三方比较 | 每 Case 3 对 | 全部一致 |
| B2 原指针、所有者、零复制及零索引检查 | 20 个历史 Case | 全部 PASS |
| 非法契约 | 3 Variant×5 类＝15 | 全部拒绝 |

非法契约覆盖重复 ID、4096 越界、负 ID、乱序和 203 项。没有静默排序、去重、截断或放宽容差。

逐行证据见 `results/correctness_results.csv`，直接汇总见 `results/correctness_summary.json`。

## 6. 统一 Runner smoke

Runner 对 22 个 Case、3 个变体分别测量 `write`、`prepare`、`read` 和 `prepare_read`：

- 总量：22×3×4＝**264 行**，每行一次迭代，单位 ns，时钟为 `std::chrono::steady_clock`。
- 完整准备＋读取路径：Prepare 与 Read 在同一连续计时区间真实执行。
- 对照：B1/B2 的两类读取路径分别对 B0，共 22×2×2＝**88 项**，输出和容量全部一致。
- 可观察性：FNV-1a-64 Checksum 覆盖 Feature、Position 和 int64 ID 原始字节；同一 Case 的变体 Write Checksum 一致，Read 与 `prepare_read` Checksum 一致。
- 额外观测：构造／Build、校验、排序、扫描、find、直接索引、所有权、输出 capacity 和逻辑 payload 均写入 CSV。

历史 Case 的逻辑 payload 为 106,080 字节，即 204×64 个 Feature FP32、204×64 个 Position FP32 和 204 个 int64 ID；三种变体相同。原始纳秒记录完整保留在 `results/runner_smoke.csv`，操作计数与 Checksum 在 `results/runner_observations.csv`。

这些样本只证明 Runner 可执行、边界清晰且结果可观察。**没有重复采样、统计区间、ABBA、温控、真机 Profiling 或性能排名，不根据单次纳秒值选择变体。**

## 7. 证据链与脱敏

- 输入清单 SHA-256：`25f9698ccfadfc761a8d7366527f1a3705e30cd4079dcd573c440f4baa55647f`
- 组合构建 SHA-256：`519ca5b57a50ff13c427e406416446218eb62ff616dddc293b72dfe1a5c1d1d8`
- `results/source_manifest.json`：10 份当前及复用源码的原始字节 SHA-256。
- `results/build_evidence.json`：两个可执行文件的尺寸、SHA-256、编译器与固定参数。
- `results/smoke_evidence.json`：任务身份、输入／源码／构建关联、全部退出码和两项 PASS 汇总。

发布范围仅限小型 C++／Python 源码、接口与复现文档、Markdown 报告、CSV、JSON 和短文本日志。不包含真实本机路径、凭证、模型、Tensor、数据集或原始设备日志。

## 8. 限制与后续门

1. 仅为独立 PC 原型；未修改或验证正式推理入口。
2. 单次 smoke 延迟没有统计意义，不能替代后续经授权的真机实验。
3. B1 的 17,200 字节逆表可能产生 Cache 成本；B2 虽无 ID 索引复制，仍有离散 Feature Gather 和相同输出 payload。
4. 未验证跨帧／跨层复用、生命周期失效、物理 Compact、Rolling Pool 或异步 Cache。
5. 未执行 A/B 集成，也未执行 Issue #9 的 Mate 80 串行实验。
6. 普通成果归档不等于审核通过、正式 Result、Claim、Approval 或任务状态推进。

下一步保持暂停，等待 A/B 两端普通成果审核通过及用户明确真机实验授权。
