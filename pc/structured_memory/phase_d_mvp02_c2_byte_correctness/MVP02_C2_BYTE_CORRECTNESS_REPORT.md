# Phase D MVP-02-C.2：Strict 逐字节正确性补证报告

## 1. 结论

针对 Codex 最终复核 `bd884da5c4302541848142ccc078c3f1ec9c9acb` 指出的“仅哈希相等、缺少逐字节对拍”证据缺口，本轮在 C.1 固定成果 `1f789ada975d6c6f1f8dc36535f374df3b7c0459` 上增加独立 correctness-only Runner。

**PC 与 Mate 80 四层预检均 PASS。** A0/A1 Strict，以及 A1 Gather＋Strict 与固定 `ReadA1` 的 Feature 和 Original IDs 均经 `std::memcmp` 直接比较；所有比较字节的不一致数量为 0，首个不一致位置为 `null`。原 FNV-1a 哈希机制保留为辅助证据。

本轮没有执行 pilot、ABBA、正式性能样本或其他延迟测量；C/C.1 历史成果及 C.1 两项性能 FAIL 不变。

## 2. 固定输入与实现范围

- Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`；Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。
- 使用原 R2 dog-agility F0/F7 资产。`source.bin`、`stored.bin`、`blocks.bin` 的 SHA-256 分别为 `02759f82fd2f9416439abdde4576ab97778e96c4d9fb4d4e379759e5540f1933`、`f10679a751071c540d91a1762967f90afb1c654b3fdf7df337d6065734ed8142`、`8cdfd675951bb37327ee26fa39d1daf0ff7a64c736f7334724ed57a280ca946b`。
- 固定 A 七份文件与 `a3f741cf1b903a383fb35b832ddfdb3e5c8abd80` 逐字节一致；C/C.1 报告未覆盖。
- 新 Runner 只接受 `check`，不包含 `std::chrono`、pilot、ABBA 或正式性能路径。算法函数 `ReadA0`、`ReadA1`、`ReadA2`、`Prepare` 和 Bank Write 均未修改。

## 3. 四层主要逐字节结果

下表每项均为“比较字节数／不一致字节数／首个不一致字节偏移”。Feature 每层 524,288 字节，Original IDs 每层 8,192 字节。

| Layer | A0/A1 Feature | A0/A1 Original IDs | 诊断/ReadA1 Feature | 诊断/ReadA1 Original IDs | 辅助哈希 |
|---:|---:|---:|---:|---:|---|
| 0 | 524288／0／null | 8192／0／null | 524288／0／null | 8192／0／null | `822eebdbb703838a` |
| 1 | 524288／0／null | 8192／0／null | 524288／0／null | 8192／0／null | `bdc3a7c2ba20adc3` |
| 2 | 524288／0／null | 8192／0／null | 524288／0／null | 8192／0／null | `529da80cd52cc8e8` |
| 3 | 524288／0／null | 8192／0／null | 524288／0／null | 8192／0／null | `724ece90f1dde938` |

每层的 A0/A1 两个哈希相等，固定 `ReadA1` 与 Gather＋Strict 的两个哈希也相等；这些哈希只作辅助证据，PASS 由 `memcmp` 决定。

| 主要比较合计 | 字节数 | 不一致数量 | 首个不一致位置 |
|---|---:|---:|---|
| A0/A1 Strict Feature | 2,097,152 | 0 | null |
| A0/A1 Strict Original IDs | 32,768 | 0 | null |
| 诊断／固定 ReadA1 Feature | 2,097,152 | 0 | null |
| 诊断／固定 ReadA1 Original IDs | 32,768 | 0 | null |
| **合计 Feature** | **4,194,304** | **0** | **null** |
| **合计 Original IDs** | **65,536** | **0** | **null** |

单次 Token-major／Block-major Bank Write 分别对 1,048,576 字节执行 `memcmp`，不一致均为 0。A2 Block Order IDs 及按原 ID 对齐后的 Feature／Original IDs 也全部逐字节一致。

## 4. PC 与 Mate 80 证据

两端 `correctness.json` 原始字节完全相同，SHA-256 均为：

`7a338232d33799df9187cc26826eeb72c59e5ae96ea022ddebce88cafd910c7e`

真机原生日志为：

```text
MVP02C2_CORRECTNESS_PASS A_layers=4 primary_feature_bytes=4194304 primary_original_id_bytes=65536 primary_mismatches=0 B=NOT_RUN PERFORMANCE=NOT_RUN
MVP02C2_NATIVE_EXIT=0
```

- PC：g++ 15.2.0，C++17，`-O2 -ffp-contract=off`，无 fast-math／LTO。
- Mate 80：VYG-AL00，OpenHarmony 7.0.0.111，aarch64；签名 `Mvp02C2CorrectnessAbility` 内执行原生 `check`。
- OHOS clang 15.0.4；实际 ARM64 目标参数包含后置 `-O2 -ffp-contract=off`，无 fast-math／LTO。
- 签名 HAP SHA-256：`5d45beab340bd0c891071cde109881b383250070fd7e05f56fba357d90aa4162`。
- ARM64 probe SHA-256：`aec1567790cca18fb1a6d07861747d62f984398db0f8bdb19950a75c96035d0f`。
- 探针、传输服务均已停止，应用适配文件恢复并验证。

## 5. 结论边界

本轮补足了 C.1 新诊断路径在 PC 和 Mate 80 构建上的严格字节级证据，但是否批准正式入口接入仍由后续独立复核决定。A2 仍不代表现实 post-RoPE K 或下游 Attention 收益；本轮不形成完整模型、视频质量、E2E、GPU/NPU 或 MVP-03 结论。

本成果仅以 ordinary-artifact/v1 关联 Issue #9，不是正式 GACP Result、Approval 或 Claim，不推进任务状态；历史 trust-anchor `unverified` 边界不变。
