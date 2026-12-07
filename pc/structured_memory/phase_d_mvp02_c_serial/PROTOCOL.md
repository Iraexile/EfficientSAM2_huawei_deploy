# Phase D MVP-02-C 冻结执行协议

## 身份与范围

- Issue #9 Task：`urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5`
- Definition SHA-256：`fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9`
- 科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`
- 固定 A：`a3f741cf1b903a383fb35b832ddfdb3e5c8abd80`
- 固定 B：`e153320130240282d46ab741c92f9b5805c1d35b`

仅执行 A0/A1、A0/A2、B0/B1、B0/B2 的独立微路径实验。A 使用 R2 同源 F0/F7 资产，B 使用 M2 历史资产；禁止跨组计算整体加速比。A2 只诊断布局，不能据此宣称真实下游 Attention 加速。

## 编译与输入

统一 ARM64 C++17，Release `-O2 -ffp-contract=off`，不启用 fast-math，原生单线程。所有计时使用 `std::chrono::steady_clock`。PC 仅做集成正确性预检，不作性能排名。

正式前固定输入逐位预检：A0/A1 Strict 输出一致，A2 按原始 ID 对齐，A1 诊断 Gather＋Strict 与固定 `ReadA1` 一致；B1/B2 与 B0 的 Feature、Position、int64 IDs 和输出 capacity 一致。任一组失败即停止该组，不放宽容差。

## 计时边界

A 每 iteration 串行覆盖四层：分别测 Write、共同 Prepare、Gather、Strict（仅 A1 适用）以及真实连续 `Prepare+Read` 完整读取路径。A1 Gather 将 128×4096 字节写入 512 KiB scratch，Strict 再执行 2048×256 字节重排；完整路径直接调用原固定 `ReadA1`，不使用分项和代替。A0/A2 的 Read 同时作为 Gather 诊断，Strict 记为不适用。三个变体共用相同 Plan/Workspace 类型及预留容量。

B 每 iteration 串行覆盖五个历史帧×四层共 20 Case，不混入 F0/F6 控制。分别测 Write、Prepare/校验、Gather＋Position（原 Read）以及真实连续 `Prepare+Read`。B1 对象在样本外预先构造，构造成本单独披露；每次 Prepare 内真实执行表 reset/Build，不能将 Build 隐藏到计时外。B2 仍执行 204 项校验、Feature Gather、Position 和输出搬运。

输出 Snapshot、校验和、对拍、CSV 与哈希均在计时区间外。独立分项不得相加冒充完整路径。

## ABBA 与 pilot

每对三轮，轮内段顺序固定为 baseline→candidate→candidate→baseline，共 12 段。每段 5 个 warmup＋10 个正式样本，全部保留并记录执行顺序。每变体每对 60 个正式完整路径样本。

正式前每对独立 pilot：batch 从 `{1,2,4,8,16,32,64}` 依次选择；每变体 5 warmup＋5 pilot，以完整读取路径为判据，首个使两变体 pilot 均值均至少 200 µs 的 batch 冻结给这一对；若均未达到则使用 64。pilot 不混入正式统计，同对两变体使用相同 batch。

## 预登记统计与判定

配对差定义为 `baseline-candidate`，正值代表候选获益。逐轮合并该变体两段共 20 个正式样本，计算完整路径均值差；总体使用 60 对 60 样本计算合并均值差。报告 Mean/P50/P90、SD、逐轮差、合并差、3 个逐轮差的 SD/范围及 n=3 的 t 分布 95% CI。CI 仅量化不确定性，不新增通过门槛。

主筛选通过条件：逐位正确性通过，且候选完整读取路径三轮配对均值差及合并差均为正。不设置 10% 或其他新性能门槛，不删除不利轮次。

A 的 Write break-even 使用正式合并均值：

`net_read_saving_ns = mean(A0_full) - mean(candidate_full)`

`write_cost_delta_ns = mean(candidate_write) - mean(A0_write)`

若 `net_read_saving_ns <= 0`，记为“无”。否则报告 `max(0, write_cost_delta_ns) / net_read_saving_ns` 次读取；这是逻辑 break-even，不是额外性能判据。A2 不据此宣称真实下游收益。

## 容量与环境

报告一次性 Bank Write、索引准备、Workspace、Scratch、索引和逻辑 payload 的逻辑容量；不冒充 RSS/DRAM。设备环境记录唯一 HDC 目标、构建哈希、执行顺序和可读取的系统信息。温度、频率或性能计数权限不足记 `NOT AVAILABLE`，不声称锁频。A 完成后串行执行 B，不并行运行其他实验或文件服务。

## 停止与交付

不执行 MVP-03、F17 扩展、完整模型推理、GPU/NPU、新 Kernel、异步 Cache 或其他架构优化。保留全部正负结果、原始 warmup/正式 CSV、pilot、统计 JSON 和复现说明。公开成果不含 Tensor、模型、数据集、凭证、本机绝对路径或原始设备日志，仅作为 ordinary-artifact/v1 关联 Issue #9，不创建正式 Result/Approval/Claim，不推进任务状态。
