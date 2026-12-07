# Phase D MVP-02-C.2 正确性补证协议

## 固定身份

- Issue #9 Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`。
- Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。
- C.1 固定成果及本 worktree 基线：`1f789ada975d6c6f1f8dc36535f374df3b7c0459`。
- Codex 最终独立复核：`bd884da5c4302541848142ccc078c3f1ec9c9acb`；报告原始字节 SHA-256：`08e2d4bc381fa4d998e72822e873a1225970ac0b23420156e26846108826ea4c`。
- 固定 A 实现：`a3f741cf1b903a383fb35b832ddfdb3e5c8abd80`；算法、Block IDs 与 U50-S64-P1 科研基线不变。

## 唯一目标

补齐 Codex 指出的证据缺口：C.1 对 A0/A1 Strict 输出以及 A1 Gather＋Strict 诊断输出与固定 `ReadA1` 的一致性仅以哈希相等判断。本轮以 `std::memcmp` 直接比较 Feature 和 Original IDs，并保留原 FNV-1a 哈希作为辅助证据。

## 固定输入

只使用原 R2 dog-agility F0/F7 资产。准备脚本核验三份源文件及生成 fixture 的 SHA-256；不运行模型或视频，不使用 B 资产。

## 验收门

对四层分别执行：

1. A0 与 A1 Strict 输出：Feature `524,288` 字节、Original IDs `8,192` 字节。
2. A1 Gather＋Strict 与固定 `ReadA1`：Feature `524,288` 字节、Original IDs `8,192` 字节。
3. 保留单次 Bank Write 和 A2 原 ID 对齐检查，并同样记录字节级结果。
4. 每项记录 `bytes`、`mismatch_count`、`first_mismatch_byte` 和 `memcmp_equal`。不一致数量及首个位置均以字节为单位，首个位置是从零开始的字节偏移；完全一致时为 `0` 和 `null`。
5. 只有全部 `memcmp` 相等、不一致数为零且辅助哈希相等才判定 PASS。失败仍写出诊断 JSON，不放宽判据。

主要比较的四层合计：Feature `4,194,304` 字节、Original IDs `65,536` 字节。

## 执行边界

PC 与 Mate 80 各执行一次相同的四层 `check`。C.2 Runner 不包含 pilot、ABBA、正式计时或性能排名入口；不重新测量性能，不删除或覆盖 C/C.1 证据，不修改算法，不执行 B，不启动 MVP-03。

C.1 的 A0/A1、A0/A2 性能 FAIL 和全部历史结果保持不变。本轮只是 ordinary-artifact/v1 正确性补证，不是正式 GACP Result、Approval、Claim 或任务状态推进。
