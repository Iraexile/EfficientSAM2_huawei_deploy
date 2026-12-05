# V3-MVP05 Phase B.1：CPU Inference Cost Breakdown

## 1. 测量边界与验收

基准 Commit：`0da23b3c886de4014e0b6e1ada7734b9c429d5b4`。真机为 Mate 80，MindSpore Lite CPU、FP32、4 线程；正式计时边界仅为 `OH_AI_ModelPredict`，不含 Build、输入加载、动态预检和文件传输。所有输出先通过 `atol=rtol=1e-4`；整数 IDs 精确一致。

本报告是**分模块诊断，不是端到端测量**。Image Encoder、Mask Decoder、Memory Encoder、四层 Memory Attention 和 Memory Management 不处在一次完整在线视频闭环中，禁止将其延迟相加冒充 E2E。旧四层 A3 使用 O1 IDs；S64 分核测量是另一组真实 Trace 重放，二者也不拼接为同一 E2E。

## 2. 可运行模块的实测延迟

| 模块 | 边界 | n | Mean ms | P50 ms | P90 ms | SD ms |
|---|---|---|---|---|---|---|
| image_encoder | 现有 image_encoder_000 单图图 | 10 | 3929.655 | 3930.110 | 4057.015 | 96.915 |
| mask_decoder | samheads_005 track 单次解码图 | 10 | 60.540 | 59.822 | 62.109 | 1.679 |
| memory_encoder | memenc_006 sigmoid 单帧图 | 10 | 160.657 | 164.964 | 165.362 | 5.862 |

### 真实串行四层 Memory Attention（Phase A A3 资产）

每项为同一真实 post-SMR 输入上的四层串行 O1-ID 紧凑重放；不是 S64 在线 Selector 闭环。

| Case | n | Mean ms | P50 ms | P90 ms | SD ms |
|---|---|---|---|---|---|
| bike_f07_o0 | 10 | 4068.631 | 3859.930 | 5492.415 | 1226.844 |
| blackswan_f25_o0 | 10 | 3841.258 | 3836.375 | 3848.906 | 17.320 |
| dogsjump_f33_o2 | 10 | 3877.076 | 3843.920 | 4000.541 | 69.866 |
| cows_f52_o0 | 10 | 3854.137 | 3839.010 | 3892.270 | 44.769 |

## 3. Memory Attention 内部分解

Self-Attention 使用各层真实 base；Cross-Attention 为运行时 IDs 的紧凑 K/V Gather/Pack、K/V Projection、RoPE、Attention 与 out_proj；FFN 输入由真实 Self 输出和捕获的 E0 Cross 输出构造。Data Preparation 单列 `gather_pack`，它已经包含在 Cross-Attention 内，不能再加到 Cross-Attention 上。

| Case | Layer | Self Mean ms | Compact Cross Mean ms | FFN Mean ms | 其中 Gather/Pack Mean ms |
|---|---|---|---|---|---|
| bike_f07_o0 | 0 | 208.816 | 329.613 | 82.378 | 2.649 |
| bike_f07_o0 | 1 | 212.912 | 337.372 | 82.891 | 1.610 |
| bike_f07_o0 | 2 | 209.721 | 328.854 | 82.321 | 2.019 |
| bike_f07_o0 | 3 | 208.920 | 332.669 | 82.040 | 2.200 |
| blackswan_f25_o0 | 0 | 208.962 | 331.153 | 82.173 | 2.826 |
| blackswan_f25_o0 | 1 | 212.179 | 329.784 | 84.803 | 0.546 |
| blackswan_f25_o0 | 2 | 208.329 | 329.542 | 84.608 | 2.674 |
| blackswan_f25_o0 | 3 | 208.899 | 329.279 | 82.528 | 2.594 |
| dogsjump_f33_o2 | 0 | 208.964 | 328.969 | 85.512 | 3.698 |
| dogsjump_f33_o2 | 1 | 208.424 | 328.927 | 82.725 | 2.418 |
| dogsjump_f33_o2 | 2 | 208.697 | 329.557 | 82.653 | 3.014 |
| dogsjump_f33_o2 | 3 | 209.082 | 335.736 | 82.536 | 2.957 |
| cows_f52_o0 | 0 | 208.241 | 329.254 | 82.986 | 2.578 |
| cows_f52_o0 | 1 | 210.619 | 328.338 | 82.483 | 2.667 |
| cows_f52_o0 | 2 | 208.735 | 328.749 | 84.689 | 2.905 |
| cows_f52_o0 | 3 | 211.908 | 329.029 | 82.559 | 1.062 |

## 4. Memory Management 原生真实 Bank 诊断

覆盖 BF16 rounding、条件帧、最近 6 个 mask 帧、最近 15 个 pointer、FIFO 选择、temporal position、pointer sine PE 与 Projection。每帧 Assembly 在帧 1/4/7/17 与真实参考 Tensor 对拍。下表各项独立报告，不与网络模块相加。

| 组件 | n | Mean ms | P50 ms | P90 ms | SD ms |
|---|---|---|---|---|---|
| assembly frame=1 | 30 | 7.142 | 7.150 | 7.188 | 0.043 |
| assembly frame=4 | 30 | 33.700 | 33.660 | 34.112 | 0.310 |
| assembly frame=7 | 30 | 72.939 | 72.231 | 74.580 | 2.597 |
| assembly frame=17 | 30 | 83.229 | 83.348 | 84.035 | 0.817 |
| bank_append_bf16（独立诊断） | 30 | 6.903 | 6.915 | 6.941 | 0.056 |

## 5. 解释限制

- 当前资产支持的是上述分模块与真实四层重放诊断；没有完整在线 E2E 闭环数字。
- `Self + Cross + FFN` 未覆盖每层所有归一化、残差与外围 glue；即使四层算术合计也只可作下界诊断，本报告不将其作为整层或 E2E 实测。
- NDK 接口不能完整观察内部 Padding、逐内部算子精度或所有调度细节；只声明已验证的图级 FP32 配置与数值结果。
- 原始 warmup/formal、Build、冷 Predict、进程内存与证据 SHA 均保留在 `results/raw/b1/cpu/` 和 `results/b1/`。
