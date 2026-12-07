# Phase D MVP-02-C.1 最终独立科研复核

## 固定身份与裁决

- 对象：[Issue #9](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/9)，Task `urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`，Definition SHA-256 `fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。
- Kimi C.1 修正实验 Commit：`1f789ada975d6c6f1f8dc36535f374df3b7c0459`；主报告 `pc/structured_memory/phase_d_mvp02_c1_method_fix/MVP02_C1_METHOD_FIX_REPORT.md`，GACP ordinary artifact 已验证原始字节 SHA-256 `51a531045b793590f3fef3284dd29fe84830812cb31fbdf9e3ba59d8fc07ed87`。原始 C 实验 `f67d650cbd83ff48d3208addb0b8e7aeaacb131d` 和上一轮独立复核 `09cb7732a00633123aad8fae1af8c62be5105871` 均保留。
- 本文是另一个独立普通成果，不覆盖 C/C.1 报告，不构成正式 GACP Result、Approval、Claim 或任务状态推进。GACP Bootstrap、协议源及 C.1 普通成果完整性通过；Issue #9 正式投影仍因历史 Policy/Context trust anchor 缺失而为 `unverified`。
- **总体：A0/A1 与 A0/A2 的 C.1 完整读取性能筛选均 FAIL，统计 PASS；C.1 的“全部逐位正确性门通过”声明未被 Runner 的比较代码充分证实，证据门 FAIL。** 因此本复核不为正式入口接入提供数值正确性批准。

## 三项方法修正

| 项目 | 独立判断 | 证据和边界 |
| --- | --- | --- |
| C1-Fix-01 单次 Bank Write | **PASS（方法）** | `AOperation(kWrite)` 每 iteration 只调用一次 `AWrite`；四层 `Prepare+Read` 仍在独立完整读取阶段。Write 与 Full Read 的单位已分开。 |
| C1-Fix-02 逐层 Strict 输入 | **PASS（结构）** | 每变体四套同型 Workspace，层 L 的 Gather／Strict 使用层 L 的 Scratch；独立 Strict 分项前在计时外按层预置，batch 内读取同一预置值。完整路径仍调用固定 `ReadA1`。**诊断输出与固定路径只按哈希比较，字节级正确性另列 FAIL。** |
| C1-Fix-03 四层可观察性 | **PASS（编译器层）** | A0/A1/A2 同样在每层与每次 Write 后执行 `asm volatile("" ... : "memory")`，四层 Feature＋ID 的 FNV-1a 哈希及组合哈希在计时外写入 CSV。该空汇编是编译器 memory barrier，不是 CPU 硬件栅栏，也不证明 DRAM 流量或消除 Cache/频率偏差。 |

四套 Workspace 每变体同型预分配，分配政策相同；A0/A2 保留未使用的 scratch 容量以保持逻辑容量对照。A1 分项 Strict 的计时外预置会预热其 scratch；A1 的 Full Read 紧随额外 Strict 分项，A0/A2 没有这个阶段，因此完整路径的进场 Cache 状态并非严格等价。该影响方向和大小 **UNKNOWN**，不能把分项和作为完整路径。A1 在可能有利的 scratch 预热后仍明显为负，不能据此推导微架构原因。四层哈希虽在计时外，也可能改变后续样本的 Cache 状态。

## 正确性停止门：部分 FAIL

`mvp02c_runner.cpp::PrecheckA` 对单次 Token-major 和 Block-major Bank 相对于 stored R2 Bank 使用 `memcmp`，逐位检查全部 4096×64 个 FP32 值；A2 按原 ID 对齐后同样对 64 维 Feature 使用 `memcmp` 并检查 ID。**但 A0/A1 Strict 输出，以及每层 Gather+Strict 诊断输出与固定 `ReadA1`，只比较 64-bit FNV-1a 哈希（`ALayerChecksum`）相等，没有对 Feature 与原始 int32 ID 做逐字节 `memcmp`。** 哈希相等不等价于逐位相等。四层正式 CSV 中的稳定哈希也只证明这些记录相等／稳定，不能补成字节级对拍。

PC 与设备 `correctness.json` 的 769 个公开字节完全相同、SHA-256 均为 `eb2cbe0e2dccc88eac7f7bc7c3156ed21c3126b46db86d6170dbeebf02997978`；但文件内 `a_strict_bitwise:true` 和 `a1_layerwise_diagnostic_equals_fixed_read:true` 是上述哈希门产生的声明，不能独立证明真机字节级一致。固定 A 原型曾以旧 Bank 对固定输入做 PC 逐位对拍，且本次算法源码和输入未变；这支持算法值的可信度，**不替代 C.1 新诊断路径及设备构建的逐字节验收**。本轮不修改代码、不重跑预检；补证须由后续单独授权的正确性工作完成。

## 输入、算法与构建证据

**PASS：**固定 A 的七个文件与 `a3f741cf1b903a383fb35b832ddfdb3e5c8abd80` 逐字节相同；原 C 报告和 Codex 上轮复核报告哈希不变。相对上轮复核 Commit，新提交只新增 `phase_d_mvp02_c1_method_fix/`，B 算法及旧 CSV 未修改。R2 的三份本地原始资产 SHA-256 与 C/C.1 manifest 相同。只在内存中按公开准备规则重构 F0 `source.bin`、`stored.bin` 和四层 F7 `blocks.bin`，分别得到 `02759f82fd2f9416439abdde4576ab97778e96c4d9fb4d4e379759e5540f1933`、`f10679a751071c540d91a1762967f90afb1c654b3fdf7df337d6065734ed8142`、`8cdfd675951bb37327ee26fa39d1daf0ff7a64c736f7334724ed57a280ca946b`，与 C.1 manifest 逐项匹配；不发布原始数据或 ID。

**构建证据改善，仍有边界：**`finalize_evidence.py` 解析私有 `compile_commands.json` 的两个目标单元、检查 `-O0` 之后的目标 `-O2` 与 fast-math/LTO 缺失，并将脱敏后的参数片段写入公开 `build_evidence.json`。公开片段显示 OHOS clang 15.0.4、aarch64、C++17、`-O2 -ffp-contract=off`，两单元一致；HAP／SO 仅发布哈希，未发布二进制、完整含本机路径的命令或原始构建日志。因此比原 C 的硬编码声明更可审计，但外部审查者无法从公开字节独立重放原始编译命令或验证设备二进制的内容，最终构建真实性仍依赖该本地提取过程。无证据表明参数不公平。

## 原始样本与独立统计：PASS

`recompute.py` 只用 `git show` 读取 C.1 固定 Commit 的两个原始 CSV、两个 pilot、run JSON、统计 JSON 与公开 SHA-256 manifest；验证原始字节、全部正式行唯一性、三轮 ABBA、每段 5 warmup／10 正式样本、pilot 首个合格 batch、四层非空稳定哈希，并独立计算均值、线性插值 P50/P90、逐轮差、df=2 的 95% t CI、单次 Write 差及筛选。共 **240 个正式完整四层读取样本**，每变体每对 60 个；A0/A1 batch=1，A0/A2 batch=2。机器可读的聚合结果见 `recomputed_statistics.json`；没有新设备或模型运行。

| Pair | 原始 CSV SHA-256 | Mean A0→候选 | P50 A0→候选 | P90 A0→候选 | 三轮差 | 合并差 | CI | 筛选 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| A0/A1 | `0fe6b01e4bb345f78649ef010a8b2ea2a9730c2d7ad5477dfb72e5f1491e044b` | 165.362→245.078 µs | 156.875→242.344 µs | 180.078→257.734 µs | −74.133、−82.734、−82.281 µs | −79.716 µs | [−91.741, −67.691] µs | **FAIL** |
| A0/A2 | `05a048f267b1d51577dc265e9379fb8b15b28d37a1d00e2f86f4dc8d9fc6d079` | 158.833→167.096 µs | 151.367→152.031 µs | 182.453→224.367 µs | −5.406、+0.758、−20.141 µs | −8.263 µs | [−34.938, +18.412] µs | **FAIL** |

配对差为 baseline−candidate。A0/A1 三轮全负；A0/A2 第一和第三轮负，合并也负，全部历史负面结果保留。两组单次 Write 的候选−A0 差分别为 +27.500 µs、+18.698 µs；但四层完整读取净节省分别为 −79.716 µs、−8.263 µs。因此按冻结公式两组 break-even 均为 **“无”**，不能给出正读取次数。单次 Write 与四层读取循环的单位已正确区分；该微路径不代表真实跨帧摊销或端到端加速。

## 未知项与停点

- A1 负收益的具体 Cache／带宽／指令原因、A2 的波动成因、计时外 scratch 预置和哈希对后续样本的影响大小：**UNKNOWN**。温度与频率节点不可读，不能声称锁频。
- A2 Block Order 是否可由 post-RoPE K、正式 Dense Attention 消费；真实模型质量、完整在线视频净延迟：**UNKNOWN**。
- 真机 A0/A1 与 A1 诊断路径的严格逐位输出：**证据门 FAIL／真实性 UNKNOWN**，需字节级对拍补证后才能讨论正式入口接入。
- B0/B1 与 B0/B2 本轮未重测；原 C 的微路径 PASS 仅作为历史证据，不转移到 C.1 Runner。

本复核仅归档报告与公开 CSV 算术证据，不修改正式推理代码、不运行设备、不启动 MVP-03。完成普通成果回读后暂停，等待科研审核。
