# Phase D MVP-03-A：最终离线正确性验收

## 固定身份与结论

- 任务：[Issue #10](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/10)，Task `urn:uuid:ce341dc8-6192-4c78-a995-b1c2a2e7c04d`，Definition SHA-256 `2d69a445bd7f08cf0a608de66ff5ba315921c56aab9415901b6714ccb3e48411`。
- 冻结算法基线 `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`；Codex 候选与前次局部补证 Commit `ca614fdaa2c9021226a4035b523be492f36e93e3`；Kimi 同源采集 Commit `6ac9ad69c63f0455bc074363cfa157c6c3dff545`，Run ID `MVP03A1_20261207T0900Z`。本轮只新增 PC 验证源码与脱敏证据，候选 helper 和正式入口不变，`kDirectSmrIdsCandidate=false`。
- **最终离线正确性 PASS，限此固定 F0–F7 因果资产及完整 Memory/Position 拼接。** F1–F7×四层 28/28 组 B0/B2 完整输出、Shape、实际 Token 顺序严格一致；从冻结 Git blob 自动抽取的原始 B0 与候选 helper B0 也 28/28 逐字节一致。对同一采集的 Mate 80 原始完整输出，PC B0/B2 的 Feature 和 Position 各 28/28 逐字节一致。12/12 异常输入原子拒绝通过，WSL ASan/UBSan 同一测试通过。
- 本结论不等于端到端质量、速度、跨所有设备/输入的逐位保证，也不消除历史参考诊断失败。没有真机操作、新模型运行、性能测量、候选开关启用、基线合并或 MVP-03-B。

## 122 份同源私有资产独立核验

`verify_a1_assets.mjs` 用与公开 Manifest 独立编写的固定文件契约，逐项重算 Kimi 本地私有 `results/local/<suite>/` 中 **122 份原始文件、205,870,368 字节**的 SHA-256，并核对文件名、类别、帧层、Shape、dtype、字节数和每项 Run ID。文件契约为：8 帧各 Bank／原始 Object Pointer／Score／有效 `BankEntry.ptr` 共 32；F02–F07 四层 SMR ID 共 24；F07 四层 Block ID 共 4；F01–F07 四层完整 Feature／Position 共 56；常量 6。逐文件结果见 `asset_verification.json`，122/122 PASS，目录无额外 `diag_*.bin`。FP32 文件检查有限性，int64 SMR／Block ID 检查严格升序、唯一与范围；空间 Position 的 NCHW→Token-major 原始字节转置一致。

公开 `asset_manifest.json`、`.build/run.json`、`input_provenance.json`、`validation.json`、`evidence_index.json` 与本地 suite 目录均一致指向 Run ID `MVP03A1_20261207T0900Z`；原始 `video_report.txt` 保留 `reference_injection=0 capture_a1=1 b2_enabled=0`、native exit 0、F07 `bank=7 fifo=5`。这是文件、采集契约和运行元数据的交叉核验；无头 `.bin` 本身不编码 Shape/dtype/Run ID，故其身份仍以采集源码、Manifest、目录与字节哈希共同约束。Kimi 普通成果经 GACP 完整性及任务关联验证；本轮没有把旧 M2/R2 Tensor 当作新运行输出。

**实际 Pointer 选择：**测试只将 `diag_F00`–`diag_F06_bank_entry_ptr.bin` 放入 `BankEntry.ptr`，不拿原始 `obj_ptr` 直接代替。独立审计读取每帧原始 Pointer、Score、有效 Pointer 与 no-object 常量，按冻结 `score>0 ? raw_obj_ptr : no_obj_ptr` 逐字节重算：F00–F07 八帧均为正 Score，8/8 有效 Pointer 与应选原始 Pointer 严格相等。采集源码在选择后、Bank `push_back` 前写出有效 Pointer；F07 的 Pointer 资产已核验，但因 F07 拼接只消费 F00–F06 Bank，F07 Pointer 本身不参与本轮 28 组输出。

## 三路独立 PC 对拍与设备输出

`generate_frozen_oracle.mjs` 从 **冻结 Commit 的 Git blob** 提取原始 `FTensor`、`BankEntry`、`Tok64`、`SinePE1D`、`SmrEntry`、`AppendFeature`、`BuildVideoMemory` 函数文本，在本地忽略目录生成 PC oracle；抽取的符号与完整源文件 SHA-256 见 `frozen_oracle_source.json`。测试程序分别调用该原始 B0、候选 helper B0（`directSmrIds=false`）及 B2（`true`），三路使用同一新运行 Bank、**实际有效 Pointer**、SMR IDs 与 Position 常量。它不是复制两套手写伪实现；旧 B0 与候选 B0 的任何共享错误可由冻结源码 oracle 对照揭示。

逐组比较记录见 `full_memory_28.csv`：每帧四层共 28 行，F01–F07 Token 数依次为 4100／8200／12300／16400／20500／24600／9240，Shape 均 `[tokens,1,64]`。每个 Feature 和 Position 的所有原始字节逐一比较，记录差异字节数与 0-based 首差字节；**零差异时首差字段等于该输出总字节数，表示无首差**。主门 B0/B2 Feature、Position 与冻结 B0/候选 B0 Feature、Position 均为 28/28 零差异；合计每组输出类型各比较 97,628,160 字节。Shape、有限性及顺序 28/28 PASS。F07 还将 B0/B2 的五历史帧 1020 个 int64 ID trace 逐字节对照输入顺序；F01–F06 FIFO 未满，正确保持不筛选、trace 为空。条件帧、最近帧与 pointer 拼接顺序由完整输出对冻结 oracle 的逐字节一致性共同约束。

另外，逐帧读取 Kimi **同一 Run ID** 的 56 份真实 Mate 80 `diag_Fxx_build_memory{layer}.bin` 与 `...memory_pos{layer}.bin`，分别与 PC B0/B2 输出严格比较：固定这次采集的 Feature 28/28、Position 28/28 全部零差异。`full_memory_28.csv` 分开记录 `device_b0_*` 和 `device_b2_*`；这是一项跨平台、同输入的实际观察，**主验收门仍是同平台 B0/B2 和冻结 B0 oracle**，不能泛化为任意数值路径跨平台恒等。

`negative_cases.csv` 对同一新运行 F7 Bank/FIFO 执行重复、乱序、负值、4096 越界、203/205 数量、producer/consumer 错配、缺失层、错误 layer、错误 Feature shape、已满帧缺 FIFO 等 12 项：12/12 抛出异常，预置 Feature、Position、Shape、ID trace 均未部分改写。F1–F7 的 Bank/FIFO 依源码因果顺序组装，F07 首次满 5；生产调用是同步借用当前 FIFO 中的 ID，四层 `BuildVideoMemory` 完成后才经 MA 输出 `push_back` 并在超容量时 `erase`，没有跨该时点持有 ID 指针。本轮覆盖首次满 FIFO；F08 以后实际滑窗仍需后续独立验收，不由本次 F1–F7 推断。

## 构建、sanitizer 与历史失败

- Windows PC：MinGW-W64 g++ 16.2.0，`-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic`，编译和运行退出 0。
- WSL PC：GCC 15.2.0，`-std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off -Wall -Wextra -pedantic`，编译和运行退出 0；无 ASan/UBSan 报错。同一 28 组和 12 个负例均 PASS，LF 归一化后的 `asan_full_28.csv`／`asan_negative_cases.csv` 与常规 PC CSV 原始字节相同。sanitizer 没有证明未覆盖的帧或设备端内存安全。
- `summarize_validation.mjs` 独立校验 28 个唯一帧层、每行 Shape／顺序／有限性、各比较零差异与首差哨兵、12 个负例及两工具链 CSV 一致性，输出 `validation_summary.json`。无失败样本被剔除。
- Kimi 原始新运行 `video_report.txt` 的历史参考诊断失败重新数得 **49 项浮点＋8 项 Bank 位差异＋1 项 SMR ID＝58**，全部保留。采集结构与本次同输入 B0/B2 等价性 PASS **不**改写相对旧 golden 的严格数值 FAIL，也不构成模型质量、端到端延迟或微路径性能结论。

## GACP 与停点

GACP Bootstrap 验证仓库 ID `1470223827` 和固定协议源 `7cb657f255f51423e608fca3f0fa49d08f4b9202`，Issue #10 与 Kimi、新旧 Codex ordinary artifact 的完整性/关联已核对。正式任务投影仍因 `INTEGRITY_ERROR: Fixed definition archive is not retained by its task branch` 为 `unverified`，因此本轮仅依用户直接授权人工执行与普通成果归档，不创建正式 Result、Approval、Claim 或推进任务状态。完成独立 Commit、原始字节 SHA-256 与远程回读后暂停，等待 ChatGPT 科研审核。
