# Phase D MVP-02-C.1 冻结修正与重测协议

## 1. 身份、基准与范围

- Issue #9 Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`。
- Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`。
- 原始实验：`f67d650cbd83ff48d3208addb0b8e7aeaacb131d`。
- Codex 独立复核：`09cb7732a00633123aad8fae1af8c62be5105871`。
- 冻结科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`；U50-S64-P1 不变。

本轮只修正 A 组 Runner 的测量方法并重测 A0/A1、A0/A2。固定 A0/A1/A2 算法、R2 F0/F7 输入和四层 Block IDs 不变。B1/B2 不重测，不启动 MVP-03、完整模型推理、GPU/NPU 或新架构探索。原 MVP-02-C 目录及全部正负结论不得覆盖。

## 2. 三项强制修正

### C1-Fix-01：单次 Bank Write

每个 Write iteration 只执行一次真实 NCHW→Bank 写入。完整读取 iteration 仍串行覆盖四层 `Prepare+Read`。Write 与 Full Read 分开计时，不把四层读取循环误写成四次 Bank 生命周期写入。

### C1-Fix-02：逐层 Strict 输入

每变体预分配四套相同 `Workspace`。A1 的 Gather 诊断将层 L 写入层 L 的 Scratch；Strict 分项开始前，在计时外按同层 Plan 重新预置四套 Scratch。Strict 只读取本层 Scratch，不修改 Scratch，因此 batch 内重复 Strict 语义不变。完整路径始终调用固定 `ReadA1`，分项和不得冒充完整路径。

额外 Workspace、Scratch 预置和 Cache 影响必须披露。四套 Workspace 均在计时外分配，A0/A1/A2 类型、数量和分配政策一致。

### C1-Fix-03：四层与 batch 可观察性

完整路径每层写入独立 Workspace。每层及每次 Write iteration 后插入 GNU/Clang `volatile asm` 空指令并带 `memory` clobber，对象地址和字节数作为输入，使此前写入对编译器可观察，并阻止死存储及 batch 重复计算消除。A0/A1/A2 使用同一机制。

每个 Full Read 样本在计时外分别计算四层 Feature＋Original-ID FNV-1a 校验和及四层组合校验和。完整哈希不在计时区间内。CSV 保存四个独立层校验和，统计脚本验证每层及组合值均非空且在 60 个正式样本中稳定。

## 3. 正确性停止门

先 PC、后 Mate 80，使用同一 C++ Runner：

1. 单次 Token-major 与 Block-major Bank Write 对冻结 stored Bank 逐位一致。
2. 四层 A0/A1 Strict 输出逐位一致。
3. 四层 A2 按原始 ID 对齐逐位一致。
4. 每层独立 Gather＋Strict 诊断与固定 `ReadA1` 逐位一致。
5. 四层独立校验和、统一观测机制及 batch 防消除屏障存在；实际编译参数无 fast-math，检查 LTO 与最终优化参数。

任一数值门失败即停止对应实验，不放宽容差、不进入正式性能统计。

## 4. 工具链与输入控制

PC 使用 WSL g++；Mate 80 使用相同 OHOS ARM64 C++17 签名探针路线。目标参数保持 `-O2 -ffp-contract=off -Wall -Wextra -pedantic`，原生单线程，不启用 fast-math。Workspace 继续只在计时外预分配；除四套输出所需的同型实例外，不改变 Plan 或变体实现。

A 的三份生成 fixture 必须与原始实验逐字节一致。只传输 `a/source.bin`、`a/stored.bin`、`a/blocks.bin`，不准备或执行 B 资产。

## 5. pilot 与 ABBA

每对独立重新 pilot：batch 从 `{1,2,4,8,16,32,64}` 依次选择；每变体 5 warmup＋5 pilot，以完整四层读取路径为判据，首个使两变体 pilot 均值均至少 200 µs 的 batch 冻结给该对；若均未达到则使用 64。pilot 不混入正式统计。

每对三轮，轮内顺序 baseline→candidate→candidate→baseline，共 12 段。每段 5 warmup＋10 正式样本。每变体每对 60 个正式完整路径样本；两对合计 240 个。所有 pilot、warmup、正式样本、分项和执行顺序完整保留，不删除不利样本。

## 6. 预登记统计与判定

配对差为 `baseline-candidate`，正值代表候选获益。逐轮合并该变体两段共 20 个正式完整路径样本，总体使用每变体 60 个样本。报告 Mean/P50/P90/SD、逐轮差、合并差、三个逐轮差的 SD/范围及 df=2 的双侧 t 分布 95% CI；t 临界值使用 `4.302652729749463`。CI 仅描述不确定性，不增加门槛。

主筛选 PASS 条件：正确性通过，候选完整读取路径三轮配对均值差及合并差均为正。不设置 10% 或其他新性能门槛。

## 7. Write 摊销单位

令：

- `ΔW = mean(candidate_single_write) - mean(A0_single_write)`，单位为 ns／一次条件帧 Bank Write。
- `S = mean(A0_four_layer_full_read) - mean(candidate_four_layer_full_read)`，单位为 ns／一次四层读取循环。

若 `S <= 0`，记为“无：四层读取无净节省”。否则：

`break_even_cycles = max(0, ΔW) / S`

单位是**四层读取循环次数**。同时可报告 `4 × break_even_cycles`，单位明确为等效单层读取次数，两者不得混称。摊销公式不是额外性能判据，A2 不据此宣称真实下游 Attention 收益。

## 8. 修正前后比较与限制

原实验与 C.1 的完整路径均值、分项和判定可作描述性并置，但 C.1 引入四层独立输出、统一内存屏障和计时外四层哈希，改变工作区足迹及 Cache 状态；不得把跨 Runner 的绝对延迟差解释为算法性能变化。只有 C.1 同进程 ABBA 配对用于修正后的主筛选。

公开容量为逻辑预留／payload，不冒充 RSS 或 DRAM。Strict 独立分项的 Scratch 在计时外预置，可能处于暖 Cache；四层哈希虽在计时外，也可能影响后续样本 Cache，三者采用相同观测政策。

## 9. 交付与停止

交付独立源码 diff、PC/真机正确性 JSON、原始 CSV、pilot、统计 JSON、报告、复现说明、构建参数与证据哈希。公开内容不含 Tensor、模型、数据集、凭证、本机绝对路径、HAP、原生二进制或原始设备日志。

仅以独立固定 Commit 的 `ordinary-artifact/v1` 关联 Issue #9，明确标识 MVP-02-C.1。不是正式 Result／Approval／Claim，不推进任务状态。完成后暂停，等待 ChatGPT 与 Codex 独立复核。
