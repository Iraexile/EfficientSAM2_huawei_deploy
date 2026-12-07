# Phase D MVP-03-A：B2 Direct SMR IDs 离线候选与阻塞报告

## 身份、范围和总裁决

- 任务：[Issue #10](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/10)，Task `urn:uuid:ce341dc8-6192-4c78-a995-b1c2a2e7c04d`，Definition SHA-256 `2d69a445bd7f08cf0a608de66ff5ba315921c56aab9415901b6714ccb3e48411`。
- 候选分支 `codex/phase-d-mvp03-a` 的实际起点为 `bd884da5c4302541848142ccc078c3f1ec9c9acb`。起点的 `phase_c_video.cpp` Git blob `707e76608b0fc156226e97f94153a629d6fce1fe` 与冻结研究基线 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59` 完全相同。B 原型 `e153320130240282d46ab741c92f9b5805c1d35b` 仅作语义依据；C、C.1 与独立复核历史不覆盖。
- GACP Bootstrap 验证仓库 ID `1470223827`、固定协议源 `7cb657f255f51423e608fca3f0fa49d08f4b9202`。Issue #10 投影仍 `unverified`；Recover 报 `INTEGRITY_ERROR: Fixed definition archive is not retained by its task branch`。Issue 评论所指归档 Commit `529f966de7adbe4678a4738b3166389f0022da67` 及其定义文件可独立读取，但分支保留检查不通过。本次按用户直接授权人工执行，不创建正式 Approval、Claim、Result，不推进任务状态。
- **最终验收：BLOCKED。**真实 M2 dog-agility F7 的 F01–F06 因果对象指针缺失，不能完成规定的五历史帧×四层真实完整 Memory/Position 逐字节对拍。候选路径未获启用或合并资格。本报告将已完成的局部离线验证与缺失证据一同保留。

## 最小候选改动与真实入口

`native/phase_c_video.cpp` 将原 `AppendFeature` 和完整 `BuildVideoMemory` 原样语义抽取到 `native/phase_c_video_memory.hpp`，生产与 PC 测试调用同一模板函数。生产入口 `RunPhaseCVideo → BuildVideoMemory` 的 `kDirectSmrIdsCandidate=false` 为固定默认，继续使用 4096 Token 的 `std::find` 路径。只有候选 `directSmrIds=true` 且 FIFO 满 5 时，按原 int64 ID 顺序直接索引 Token-major `[4096,64]` FP32 Feature；Position 仍逐通道计算 `spatial[token,c]+temporal[tpos,c]`。不复制、排序、建表或持久化输入 ID；输出 Feature/Position 的必要复制保持不变。条件帧、未满 FIFO 历史、最近帧、pointer Memory 与 Position 的算术和拼接次序沿用冻结实现；Bank 写入、SMR Top-204、Block 128/256、S64、P1、BF16 RNE、模型图和权重均未改动。

候选预检在写入任何输出前检查 layer、frame、Bank 顺序/条件标记、Feature `[4096,64]`、pointer `[256]`、常量大小、FIFO 容量与五个 producer/consumer 帧对应，以及 **全部四层×五历史帧**各 204 个 int64 ID 的严格升序、唯一性和 `[0,4095]` 范围。非法输入抛出 `runtime_error`；默认旧路径不新增这些门槛。`RunPhaseCVideo` 在本帧 MA 预测前同步调用四层 Memory 读取，随后才 `fifo.push_back` 并可能 `erase`；借用的是当前 FIFO 内 vector 的元素，不保存 `data()` 指针或引用到函数返回后。该时序在源码上支持无悬空借用；真实 F7 数据级验收仍缺失。

## 真实输入与验证结果

`asset_audit.mjs` 对现有 M2 F00–F06 七份 `[64,4096]` FP32 Bank、F02–F06 四层共 20 份 `[204]` int64 SMR ID，以及 `[64,4096]` FP32 空间和 `[7,64]` FP32 时间位置常量逐原始字节核对：**29/29 与 MVP-02-B 公布的大小和 SHA-256 匹配**。审计还记录 `[256]` FP32 指针、object score、`no_obj_ptr` 与指针时间投影权重/偏置的存在性和 SHA-256。清单仅含标签、shape、dtype、大小与哈希，不含 Tensor 或本机路径，见 `asset_audit.json`。

F00 bundle 中有初始指针，但未独立证明它与 M2 因果运行的 F00 输出逐位相同。F01–F06 的 M2 因果 `obj_ptr` 原始输出既不在 M2 bundle，也不在 M2 原始诊断文件中。对应 M2 object score 全为正，正式入口会消费各帧真实 `obj_ptr`，不能换用 `no_obj_ptr`。其他 R0/R2 reference 指针属于不同运行，无法证明与 M2 因果输出逐位相同；本轮没有推理重生或混用。缺项精确列在 `asset_audit.json` 的 `missing_causal_pointer_frames`。因此 F7 完整拼接的 4 层逐位、实际 Position/pointer、Shape/容量和 ID 顺序**均未宣布 PASS**。

已经运行的 PC 测试如下，均调用与生产入口共用的 `BuildVideoMemory` 实现，而非复制候选/基线伪实现。`test_video_memory.cpp` 仅为 PC 提供同形 Tensor/Bank 类型和冻结 `SinePE1D` 公式。

| 范围 | 结果 | 证据边界 |
| --- | --- | --- |
| M2 F00 Bank 加 bundle F00 指针构建 F1，FIFO 未满，四层完整 Memory/Position | **PASS（混合来源诊断）** | 每层 `[4100,1,64]`，每个输出 1,049,600 字节；Feature、Position `memcmp` 逐 FP32 字节零差异，Shape/顺序/有限性一致，原始 ID trace 空。F00 指针同运行身份未证实，**不计为真实 M2 验收**。见 `f1_mixed_diagnostic.csv`。 |
| F8 首次滑窗边界、四层 | **PASS（synthetic 边界诊断）** | F7 Bank 及 F7 SMR 为明确复用的合成边界输入；指针也为合成占位。每层 `[9244,1,64]`，每个输出 2,366,464 字节；Feature/Position 零字节差，1020 个 int64 历史 ID 顺序 trace 相同。**不计为真实 F7 验收。** |
| 重复、乱序、负 ID、4096 越界、203/205 数量、producer/consumer 错配、缺失层 ID、错误 layer、错误 Feature shape、已满帧缺 FIFO | **12/12 PASS（拒绝门）** | 候选抛异常且预置 Memory、Position、Shape 和 ID trace 均未改变；见 `contract_diagnostic.csv`。 |
| 真实 M2 F7 五历史帧×四层完整拼接 | **BLOCKED** | 缺 F01–F06 同源因果指针；没有执行伪完整对拍。 |

比较代码使用逐元素 `memcmp`，记录每个输出的字节数、首差 FP32 索引及不一致数量；int64 trace 做逐元素及原始字节比较。零差异时首差字段为输出元素总数，表示未出现差异。哈希仅用于输入身份，不代替输出逐字节比较。未满 FIFO 的 F2–F6 全帧对拍亦因相应真实指针缺失而未验收。

## 构建、限制与后续停点

- PC 编译器：MinGW-W64 g++ 16.2.0。命令：`g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic pc/structured_memory/phase_d_mvp03_a/test_video_memory.cpp -o <local-test-exe>`，退出 0；无新模型、GPU/NPU、手机、计时或在线质量实验。OHOS 正式入口编译未执行；当前 PC 编译仅覆盖共享 helper 和测试调用。
- `-fsanitize=address,undefined` 链接失败：当前 MinGW 缺 `-lasan`、`-lubsan`，故 ASan/UBSan **不可用**，不能把预检测试当作 sanitizer 结果。
- 首次满 FIFO 的真实完整对拍、F2–F6 未满 FIFO 全帧对拍、M2 因果 pointer 来源及正式入口 OHOS 编译均 **UNKNOWN/BLOCKED**。建议下一阶段先在独立授权下取得或证明 F01–F06 原始 M2 `obj_ptr` 与可核对的 SHA-256，保持同一 M2 run，再运行现有 PC 测试的真实模式及正式编译；此处不自行重生或启用候选。
- 公开范围仅候选小型源码、审计脚本、报告与脱敏 CSV/JSON。局部 PASS 不推导在线速度、模型质量或 MVP-03-B 可行性。完成普通成果关联与回读后暂停。
