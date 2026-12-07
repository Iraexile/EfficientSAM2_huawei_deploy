# Phase D MVP-02-C 独立科研复核

## 身份、范围与结论

- 审核对象：[Issue #9](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/9)，Task `urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`，Definition SHA-256 `fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。
- 被审核的 Kimi 固定实验 Commit：`f67d650cbd83ff48d3208addb0b8e7aeaacb131d`；原报告 `pc/structured_memory/phase_d_mvp02_c_serial/MVP02_C_SERIAL_REPORT.md`，GACP 已验证其原始字节 SHA-256 `b9ed7306ae588a3895c24b32cb803ac781f4bdde76b2a140a6b915be8627f11a`。
- 本报告是独立科研复核，**不替代或修改 Kimi 的实验报告及 CSV**。本轮只读取公开固定 Commit、计算 CSV 统计并审查源码；未连接手机、运行 Runner 或新增模型/设备实验。
- GACP Bootstrap/固定协议源已验证；Issue #9 普通成果的完整性与关联已验证。正式投影仍为 `unverified`，原因是历史 Policy/Context pair 缺少 reviewed trust anchor。本复核也是普通成果，不是 Result、Approval 或 Claim。

## 原始统计复算：PASS

`recompute.py` 从固定 Commit 的 Git blob 读取四份原始 CSV，先与 `evidence_manifest.json` 的字节数、SHA-256 比对，再独立检查 pilot、三轮 ABBA、每段 5 warmup／10 正式样本、完整路径样本唯一性和非空稳定 Checksum。原始 CSV 中 A0/A1 有 540 正式阶段行、270 warmup 阶段行；其余每对各 480／240。每对 120 个正式 `full_read` 样本，合计 **480**。pilot 冻结 batch 为 A0/A1=2，其余三对=1，均为两变体首个达到 200 µs 阈值的候选 batch。所有不利样本和第三轮均保留。

| Pair | 原始 CSV SHA-256 | Mean 基线→候选 | P50 基线→候选 | P90 基线→候选 | 逐轮配对差 | 合并差 | 主筛选 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| A0/A1 | `1d584c2e9318cd0624f5bc70193b0772fef559817b208ae04394d5fa450194a1` | 197.057→244.001 µs | 164.180→205.820 µs | 295.523→321.320 µs | −48.731、−90.953、−1.149 µs | −46.944 µs | **FAIL** |
| A0/A2 | `32ef9fe987dccb71ffef1d4f03e87c0cb8d833e553c532b9280dc2c3a0d59649` | 235.638→209.026 µs | 218.829→189.688 µs | 293.922→257.953 µs | +29.367、+70.360、−19.891 µs | +26.612 µs | **FAIL** |
| B0/B1 | `7e9550b51af2801080ba45c645fca005678b1ac84071664bad7344c105db6090` | 11.331818→0.918344 ms | 10.741172→0.850312 ms | 13.496344→1.060937 ms | +9.777180、+9.923867、+11.539375 ms | +10.413474 ms | **PASS** |
| B0/B2 | `039d437a8f1b55ced7d6327fa24b4ce1a7503455e2b08bdba74288bc5f3ddd10` | 13.434310→1.040010 ms | 13.426328→1.035781 ms | 13.539843→1.057328 ms | +12.396727、+12.390805、+12.395367 ms | +12.394299 ms | **PASS** |

配对差为 baseline−candidate。Mean/P50/P90、逐轮与合并差、筛选结论与 Kimi 报告一致。A0/A2 的第三轮为负，严格按预设门槛 FAIL。A 和 B 使用异源输入且计量对象不同，不跨组比较。B1/B2 分属各自独立配对，不在此计算两者的整体排名。

**微小 CI 差异：**原 `analyze_results.py` 把 df=2 的双侧 95% t 临界值写为 `4.302655729520285`；解析值为约 `4.302652729749463`。独立复算的 CI 端点与原 JSON 最多相差 `1.694 ns`（B0/B1），不改变任何筛选结论。`recomputed_statistics.json` 保留独立值。

## Runner 与基线审查

**PASS：**Runner 使用 `std::chrono::steady_clock` 包围 batch 循环。A 的完整读取逐层连续调用 `Prepare+Read`，A1 调用固定 `ReadA1`；B 的完整读取逐 Case 连续调用 `MakePrepareInput+Prepare+Read`，包含 B1 每次重建表。写入、准备、Gather 和 Strict 分项没有相加冒充完整路径。输出 Snapshot、Checksum 与 CSV 写入在计时外。B 的 Checksum 覆盖 20 个工作区；A 的 Checksum 只覆盖四层循环结束后的最后一个工作区，前三层虽通过前置逐位预检，却缺正式每样本的独立可观察输出。这限制了 A 的反优化证据强度，不自动推翻完整路径数值。

**PASS（限定历史过滤微路径）：**B0 `Read` 对 4096 原始 Token 逐一执行 `std::find(204 IDs)`，命中后复制 Feature 并计算空间＋时间 Position，与冻结 `phase_c_video.cpp::AppendFeature` 的核心顺序及操作一致。共同的 `ClearAndReserveB`、int64 输出 ID 和输入校验施加于所有 B 变体；未发现只针对 B0 的人为额外扫描。实验没有测完整 `BuildVideoMemory` 中的条件帧、最近帧、pointer Memory 或后续 Attention。

**UNKNOWN：**`app_adapter.py` 的目标 CMake 选项包含 C++17、`-O2 -ffp-contract=off`，未声明 fast-math；`build_evidence.json` 也如此记载。但该文件由 `finalize_evidence.py` 写入固定描述，仓库未公开完整设备编译命令或二进制，故最终 ARM64 命令中的实际选项无法从公开字节独立证明。温度、频率不可读取，也不能归因第三轮波动。

## A 路径的两项诊断 FAIL

1. **一次条件帧 Write 的摊销解释：FAIL。** `AOperation(kWrite)` 在四层循环中把同一 F0 输入向同一个 Bank 写入四遍。它是“四次写入”的计时，不是正式入口每条件帧写一次 Bank 的实测。原报告的 Write 差和 break-even 不能直接用于真实一次写入／多次读取生命周期；完整 `full_read` 的筛选不受此问题影响。
2. **单独 Strict 阶段的四层语义：FAIL。** A1 的分项 `kGather` 先让四层依次覆盖同一个 scratch，`kStrict` 随后用四层 Plan 分别重排这份最终 scratch。前三层 Strict 输入不再是该层 Gather 的输出。逐层预检和完整 `ReadA1` 路径是正确的；因此 A0/A1 完整路径负收益成立，但不能把单列的 Strict 分项视为语义正确的四层归因。独立分项的和本来也不等于完整路径。

共同 Plan/Workspace 保持配对分配容量一致，但 A0 和 A2 也承担一些本身不需要的排序、逆表和 scratch 预留。因此 A1 的负收益是当前原型的实测事实，额外重排是合理机制解释而非独立证明的全部因果；A2 第三轮反转是事实，原因与定制轻量 Plan 后是否转正均为 **UNKNOWN**。A2 只测原始 64 维 Feature 的 Block Order，真实 post-RoPE K／Attention 消费未验证。

## B2 的条件与最小接入建议（未实施）

B2 的“零复制”仅指输入 SMR ID 值：`Prepare` 保存 `shared_ptr<const vector<int64_t>>` 和其 data 指针，校验 204 个 ID 严格升序、唯一且位于 `[0,4095]`；`Read` 仍复制 Feature、计算 Position 并写出 int64 ID。冻结 Phase C.2 的 `ValidIdContract` 提供相同的 ID 约束。实验中的 shared owner 保证 `Prepare→Read` 期间指针有效；正式入口由 FIFO 中的 vector 持有 ID，帧推进时 `push_back/erase` 可改变对象生命周期。**正式入口直接借用该指针的所有权与同步边界尚未验收：UNKNOWN。**

若另获接入授权，最小范围应仅在历史帧 `AppendFeature` 的过滤分支，依当前有效的升序原始 ID 直接读取 Token-major Feature 并按同一 ID 计算空间＋时间 Position。条件帧、最近帧、pointer Memory、SMR 生成、Bank 写入和 Attention 均保持原语义。先验证五历史帧×四层的 FIFO producer/consumer 对应、ID 数量／顺序／范围、`Prepare→Read` 期间所有权、工作区容量；再逐位比较完整四层 Memory 和 Position 的 Shape、顺序、数值及负例。正式在线净性能、质量和更长序列均需独立后续授权，不能由本微路径 PASS 推出。

## 复现与停点

在包含固定 Commit 对象的仓库执行：

```text
python pc/structured_memory/phase_d_mvp02_c_review/recompute.py
```

该脚本只用 `git show` 读取四份公开 CSV、pilot、run JSON 与公开证据清单，无设备调用、Tensor 载荷或新推理。机器可读结果见 `recomputed_statistics.json`。本次复核在归档后暂停；不改 Kimi 原报告，不接入正式代码，不启动 MVP-03。
