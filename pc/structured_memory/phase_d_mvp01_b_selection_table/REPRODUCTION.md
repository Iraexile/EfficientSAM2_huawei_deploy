# Phase D MVP-01-B 复现说明

## 固定范围

- 科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`
- GACP Task：`urn:uuid:3f23c4ad-57f8-46c2-9c52-31698eec0178`
- Definition SHA-256：`a9a698d5e165ebbcdd49ca4b3481e911cc0c1e35f2a090a6ae2996b7c8569094`
- 仅 PC 最小正确性原型；不修改正式推理入口，不执行真机或性能验收。

## 输入资产

使用现有 dog-agility M2 因果实验的 F7 读取输入，不重新运行视频：

- `diag_F00_memory_bank.bin` 至 `diag_F06_memory_bank.bin`：每份 1,048,576 字节，原始布局为 `[64,4096]` FP32。
- `diag_F02_smr_token_ids{0..3}.bin` 至 `diag_F06_smr_token_ids{0..3}.bin`：每份 1,632 字节，即 204 个 int64 原始 Token ID。
- 匹配 M2 bundle 的 `maskmem_pos_enc.bin`：1,048,576 字节，`[64,4096]` FP32。
- 匹配 M2 bundle 的 `const_maskmem_tpos_enc.bin`：1,792 字节，`[7,64]` FP32。

Feature 与空间位置均先按现有 `Tok64` 转为 `[4096,64]` Token-major；参考路径和原型共享转换后的同一份输入。历史帧 F1–F5 分别消费下一帧 F2–F6 产生的 SMR；F7 生成的 SMR 不用于 F7 自身的历史读取。

大 Tensor、模型和数据集不纳入本目录。29 份输入的字节数和 SHA-256 见 `results/input_manifest.json`，可据此确认本地资产身份。

## 构建与运行

要求 Python 3 和支持 C++17 的编译器。可通过 `--cxx` 指定编译器，或设置 `CXX`。以下路径仅为占位符，不是归档资产：

```bash
python run_pc_test.py \
  --raw-dir /path/to/video_c2_dogagility_m2 \
  --models-dir /path/to/video_c2_dogagility_m2/models \
  --cxx /path/to/clang++
```

若使用 Zig 作为 C++ 编译驱动，`--cxx` 指向 `zig` 可执行文件，脚本会自动添加 `c++` 子命令。Windows 主机也可用 WSL 中的 `g++`：

```bash
python run_pc_test.py --wsl \
  --raw-dir C:/path/to/video_c2_dogagility_m2 \
  --models-dir C:/path/to/video_c2_dogagility_m2/models
```

本次实际登记环境为 WSL，`g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`。WSL 的 localhost 代理提示出现在日志中，不影响本地编译或测试；构建与测试退出码均为 0。

固定编译参数：

```text
-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic
```

不启用 fast-math。测试在 `.build/` 内生成可执行文件，运行产物写入 `results/`。

也可直接编译两个 C++ 源文件后运行：

```text
test_selection_table <raw-case-dir> <models-dir> <output-dir>
```

## 判据

1. 四层 × 五个历史帧，共 20 个真实 SMR Case。
2. 条件帧 F0 与最近帧 F6 各一个无筛选 Case。
3. 原型与基线 `AppendFeature` 独立 oracle 使用完全相同的 Feature、SMR、空间位置和时间位置。
4. 输出 Token 顺序一致；Feature 和 Position 均使用原始 FP32 字节 `memcmp`，不使用数值容差。
5. 重复 ID、正负越界、乱序及错误数量必须显式拒绝；不得静默排序、去重或截断。
6. 构建、测试退出码均为 0，汇总状态为 `PASS`，全部 mismatch byte 计数为 0。

## 产物

- `results/case_results.csv`：22 个逐 Case 原始判定与操作计数。
- `results/test_summary.json`：测试程序直接生成的汇总及非法契约拒绝详情。
- `results/test_stdout.txt`：测试程序标准输出。
- `results/build_log.txt`：脱敏构建参数、编译器版本及退出码。
- `results/input_manifest.json`：29 份真实输入的尺寸和 SHA-256，不含 Tensor 内容。
- `results/test_evidence.json`：固定任务身份、输入清单哈希、构建与测试汇总的关联证据。

本实验只证明该独立 PC 原型在登记输入上的逐位读取等价，不证明真机延迟、完整视频质量、跨层复用、缓存生命周期或正式入口集成正确性。
