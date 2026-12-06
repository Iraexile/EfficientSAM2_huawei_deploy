# Phase D MVP-02-B 复现说明

## 固定身份与范围

- Issue：#8，Phase D MVP-02-B。
- Task：`urn:uuid:e34b4e8c-6824-425f-9ab8-8dce57f8bff5`
- Definition SHA-256：`c4d17b195739c75cf2eb86775c91156aacbcc646e719fd78aa92b54ca0dcbdf2`
- 科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`
- 复用 MVP-01-B 普通成果 Commit：`846fab162f5632016c646b2b8ecbf241394c8c8a`
- 仅离线 PC 正确性和单次 Runner smoke；不修改正式推理入口，不重生成资产，不执行真机、A/B 集成或性能排名。

## 输入资产

使用现有 dog-agility M2 因果实验的 F7 读取输入，不重新运行视频：

- F00–F06 `diag_Fxx_memory_bank.bin`：7 份，每份 1,048,576 字节，原始 `[64,4096]` FP32。
- F02–F06 四层 `diag_Fxx_smr_token_ids{0..3}.bin`：20 份，每份 1,632 字节，即 204 个 int64 原始 Token ID。
- 匹配 M2 bundle 的 `maskmem_pos_enc.bin`：1,048,576 字节，`[64,4096]` FP32。
- 匹配 M2 bundle 的 `const_maskmem_tpos_enc.bin`：1,792 字节，`[7,64]` FP32。

历史 Feature F1–F5 分别消费下一帧 F2–F6 产生的 SMR，`tpos` 分别为 5、4、3、2、1；F0 条件帧 `tpos=6`，F6 最近帧 `tpos=0`，二者均不筛选。F7 产生的 SMR 不用于 F7 自身历史读取。

29 份输入的尺寸和 SHA-256 见 `results/input_manifest.json`。其原始字节 SHA-256 为：

```text
25f9698ccfadfc761a8d7366527f1a3705e30cd4079dcd573c440f4baa55647f
```

Tensor、模型和数据集不纳入发布目录。

## 构建与运行

要求 Python 3 和 C++17 编译器。以下路径均为占位符：

```bash
python run_pc_smoke.py \
  --raw-dir /path/to/video_c2_dogagility_m2 \
  --models-dir /path/to/video_c2_dogagility_m2/models \
  --cxx /path/to/clang++
```

Windows 主机可使用 WSL `g++`：

```bash
python run_pc_smoke.py --wsl \
  --raw-dir C:/path/to/video_c2_dogagility_m2 \
  --models-dir C:/path/to/video_c2_dogagility_m2/models
```

固定编译参数：

```text
-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic
```

不启用 fast-math。脚本分别编译并运行：

```text
test_smr_variants <raw-case-dir> <models-dir> <output-dir>
smr_runner <raw-case-dir> <models-dir> <output-dir>
```

本次登记环境为 WSL，编译器为 `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`。两个构建退出码和两个运行退出码均为 0。localhost 代理提示不影响本地编译或测试。

`results/source_manifest.json` 登记 10 份当前及复用源码的 SHA-256；`results/build_evidence.json` 登记两个可执行文件的 SHA-256。组合构建哈希为：

```text
519ca5b57a50ff13c427e406416446218eb62ff616dddc293b72dfe1a5c1d1d8
```

组合哈希覆盖编译器版本、固定参数、有序源码哈希和有序可执行文件哈希，覆盖口径记录在构建证据中。

## 验收判据

### 正确性

1. 20 个真实历史 Case＋2 个无筛选控制，各运行 B0/B1/B2，共 66 个 Case／变体检查。
2. 每个 Case 显式比较 B0/B1、B0/B2、B1/B2，共 66 组三方两两比较。
3. Feature 和 Position 使用原始 FP32 字节 `memcmp`，无数值容差；int64 ID 数量与顺序完全一致。
4. 三种变体输出 capacity 相同；操作计数符合各变体契约。
5. B2 在 20 个历史 Case 中满足 `ids_data == 原 vector.data()`、所有者被保留、ID 复制为 0、索引元数据和动态索引分配为 0。
6. 三种变体分别拒绝重复、4096 越界、负 ID、乱序和 203 项输入，共 15 项。
7. B0 历史 Case 的 `find` 元素比较总数为 16,297,560。

### Runner smoke

1. 22 Case × 3 Variant × 4 Phase＝264 行，全部执行状态为 PASS。
2. 每行 `iterations_per_sample=1`，时钟为 `steady_clock`，单位为 ns。
3. `prepare_read` 在一个连续计时区间内执行，不由独立阶段耗时相加。
4. B1/B2 的 `read` 和 `prepare_read` 分别与 B0 对拍，共 88 项；输出原始字节、int64 ID 和容量全部一致。
5. Checksum 覆盖 Feature／Position／ID 原始字节并写入观测 CSV。
6. 不生成性能排名或设备结论。

最终要求 `results/correctness_summary.json`、`results/runner_summary.json` 和 `results/smoke_evidence.json` 的状态均为 `PASS`。

## 产物

- `results/correctness_results.csv`：81 行记录，含 66 个真实检查和 15 个拒绝检查。
- `results/correctness_summary.json`、`correctness_stdout.txt`：正确性汇总与标准输出。
- `results/runner_smoke.csv`：264 条原始纳秒记录。
- `results/runner_observations.csv`：66 条操作计数、容量、payload 与 Checksum。
- `results/runner_summary.json`、`runner_stdout.txt`：Runner 汇总与标准输出。
- `results/input_manifest.json`：29 份输入身份。
- `results/source_manifest.json`：10 份源码身份。
- `results/build_log.txt`、`build_evidence.json`：脱敏构建日志、可执行文件及组合构建哈希。
- `results/smoke_evidence.json`：固定任务身份和全套退出码／汇总关联。

`.build/` 不纳入版本控制。公开内容只含小型源码、Markdown、CSV、JSON 和短文本日志。

## 尚未证明的内容

本实验不证明真机延迟、完整视频质量、A/B 集成、正式入口集成、跨帧或跨层复用、Cache 生命周期、NPU/GPU 效果或统计意义上的性能收益。Issue #9 未执行；必须等待 A/B 两端普通成果审核和用户另行真机授权。
