# QK-CF-01 Correctness Smoke Report

## 结论

**FAIL。** 两个真实工作负载均未生成 QK 输出，因此不能计算或宣称 `violations=0`、`nonfinite=0`，也不能宣称 Shape、元素顺序或输出映射通过。输入 A/B 的设备读回对拍是独立前置检查，已通过；它不等于 QK 正确性通过。

严格判定口径为 `abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref); violations=0; nonfinite=0`，未放宽容差。

| Case | 输入读回 | QK 输出 | maxabs | maxrel | violations | nonfinite | 退出码 | 结果 |
|---|---|---|---|---|---|---|---|---|
| Top-K F7 L0 | A/B PASS，maxabs=maxrel=0 | 未生成 | N/A | N/A | N/A | N/A | 21 | FAIL |
| MTP F7 L1 | A/B PASS，maxabs=maxrel=0 | 未生成 | N/A | N/A | N/A | N/A | 21 | FAIL |

`N/A` 表示没有输出可供比较，不表示数值为零或通过。

## 工作负载与预期映射

| Case | M | N | K | Scale | 预期元素数 | 预期输出字节 |
|---|---:|---:|---:|---:|---:|---:|
| Top-K F7 L0 | 4096 | 9240 | 256 | 0.0625 | 37,847,040 | 151,388,160 |
| MTP F7 L1 | 4096 | 14,767 | 256 | 0.0625 | 60,485,632 | 241,942,528 |

Reference 为 CUDA FP32、TF32=false。预期输出为 float32 row-major M×N，`linear_index=m*N+n`，Reference 分块按数字顺序拼接。两 Case 的 Reference 文件总字节与预期一致，复合哈希复核匹配。

## 输入与失败边界

- Top-K 输入元素数：A=1,048,576，B=2,365,440；输入读回 `violations=0`、`nonfinite=0`。
- MTP 输入元素数：A=1,048,576，B=3,780,352；输入读回 `violations=0`、`nonfinite=0`。
- 两 Case 均记录 `QK_CF01_FAILURE unknown_exception` 和 `APP_QK_CF01_PREFLIGHT_EXIT=21`。
- 失败发生在输入读回完成之后、任何 `QK_CF01_TIMESTAMP_OK`、输出 Shape 或输出文件出现之前。
- Runner 的非标准异常兜底只记录 `unknown_exception`，现有证据不能进一步定位到 output allocation、query pool、submit/wait、timestamp readback 或 output readback 中的某一步，也不能据此断言 QK Shader 本身已执行或失败。
- 因无 `gpu_output_*.bin`，PC 端无法开展独立全元素数值复算；该缺口明确保留，未用设备输入检查代替输出检查。

## Timestamp 与样本边界

两 Case 的队列属性均为 `timestampValidBits=64`、`timestampPeriod=156.25 ns`，但没有 Timestamp Query 成功结果。实际可用性记为 **NOT_VERIFIED**，不记为 PASS。没有诊断 GPU Kernel 时间，也没有任何正式性能样本。

`execution_count=1` 仅表示计划的一次 Smoke 尝试；没有证据确认一次 QK Dispatch 已完成。Warmup=0、Measured=0，Wave 1／Wave 2 均未启动。

## 原始证据

- `device_results/qk-cf01-preflight-20261130-130047/dynamic_topk_f007_l0_qk/fine-probe.txt`
- `device_results/qk-cf01-preflight-20261130-130047/dynamic_topk_f007_l0_qk/qk_input_checks.csv`
- `device_results/qk-cf01-preflight-20261130-130047/dynamic_mtp_f007_l1_qk/fine-probe.txt`
- `device_results/qk-cf01-preflight-20261130-130047/dynamic_mtp_f007_l1_qk/qk_input_checks.csv`
- `validation_summary.json`
