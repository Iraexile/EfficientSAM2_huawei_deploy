# EfficientSAM2 V3 — Track B：Mate 80 / Kirin 9020 性能边界

## 结论

CPU 固定 ID 重放已获得真实 Mate 80 测量；NPU 状态：**EXECUTED_BUT_NOT_VALIDATED**。本报告只使用签名应用内真实 Backend 的原始计时，不以理论 FLOPs 代替延迟。当前 CPU 证据矩阵状态：**COMPLETE**；NPU 仅保留上述状态对应的设备诊断，不计入有效性能矩阵。

- 16/16 个 MindSpore Lite CPU 图先通过设备端和回收后 PC 独立数值对拍；每个输出 1,048,576 个 FP32 元素，严格 `atol=rtol=1e-4`，0 violations、0 nonfinite。
- 独立 ONNX Runtime FP32 对拍同为 16/16 PASS，最大绝对误差 2.14576721e-06；设备回收输出最大绝对误差 8.46385956e-06。
- 正式 CPU 数据采用 3 轮 ABBA，每轮 A/B/B/A，每个作业 2 次预热和 10 个正式样本；每配置每个配对共 6 个作业、60 个正式样本。Build、首次 Predict、预热和正式样本分开保存。应用只复用相同 case 的不可变模型/输入文件以减少 USB 重复传输，**每个作业仍重新 Build 并重新执行全部 Predict，不缓存推理结果**。
- **固定 ID 只用于受控性能诊断，不代表在线 Selector 已免费或可部署，也不是完整 DAVIS 端到端加速。**

## 受控重放身份与 Backend

Track A `bike-packing` F7、`obj_idx=0`（object ID 1）的真实逐层 `condition_select` Block IDs 被冻结。E0/U50 的 Nk 分别为 9240/7192；单层受控中间 Shape 为 D1=8216、D2=7704。四层图真实串行执行四层，未用单层相加冒充。

Track A 未保存 history SMR mask 的位置，只保存哈希。因此所有配置统一使用受控 history positions 4096..5115、recent positions 24576..28671 和真实条件 Block IDs。`pre` 图直接接收真实缩短的连续 K/V；`prep` 图接收全长 9240 输入，在 K/V Projection 前 Gather 固定条件块，再 Projection 和 Attention。实数 RoPE 改写保留数学语义与真实权重。

CPU 为 MindSpore Lite NDK、CPU-only、FP32、4 线程；模型由 MindSpore 2.11.0 转换。普通 shell 的原生执行路由不可用，故使用签名 `com.example.efficientsam2` Ability。NPU 模型由 CANN Kit 6.1.1.0 OMG、Kirin 9020 目标转换；设备探针选择 `HIAI_F` 并设置 `HIAI_FALLBACK_DISABLED`。只有 Build、RunSync 和输出对拍同时通过的 NPU 数据才进入性能表。

## 数值正确性与冷启动 Smoke

| backend   | case_id         |   cold_build_ms |   cold_predict_ms |     max_abs |   relative_l2 | runtime_exit_valid   | pc_output_valid   |
|:----------|:----------------|----------------:|------------------:|------------:|--------------:|:---------------------|:------------------|
| CPU       | full_D1_pre     |         158.249 |          3349.79  | 6.13928e-06 |   5.80506e-07 | True                 | True              |
| CPU       | full_D1_prep    |         122.099 |          3230.55  | 6.4373e-06  |   5.78213e-07 | True                 | True              |
| CPU       | full_D2_pre     |         124.09  |          3162.26  | 6.25849e-06 |   5.80585e-07 | True                 | True              |
| CPU       | full_D2_prep    |         119.838 |          3273.51  | 6.4373e-06  |   5.77091e-07 | True                 | True              |
| CPU       | full_D3_pre     |         119.294 |          3090.85  | 7.7486e-06  |   5.82238e-07 | True                 | True              |
| CPU       | full_D3_prep    |         118.576 |          3504.72  | 8.10623e-06 |   5.80869e-07 | True                 | True              |
| CPU       | full_D4_pre     |         125.403 |          3436.61  | 8.46386e-06 |   5.82406e-07 | True                 | True              |
| CPU       | full_D4_prep    |         128.407 |          3243.23  | 7.33137e-06 |   5.79582e-07 | True                 | True              |
| CPU       | full_E0_pre     |         120.793 |          3407.81  | 8.10623e-06 |   5.85248e-07 | True                 | True              |
| CPU       | full_U50_pre    |         117.949 |          3210.47  | 6.91414e-06 |   5.77996e-07 | True                 | True              |
| CPU       | full_U50_prep   |          95.236 |          3025.19  | 8.40425e-06 |   5.76636e-07 | True                 | True              |
| CPU       | single_D1_pre   |          35.937 |           583.394 | 2.5332e-07  |   1.79934e-07 | True                 | True              |
| CPU       | single_D2_pre   |          24.65  |           646.521 | 2.23517e-07 |   1.76429e-07 | True                 | True              |
| CPU       | single_E0_pre   |          24.818 |           701.622 | 2.45869e-07 |   1.88703e-07 | True                 | True              |
| CPU       | single_U50_pre  |          22.187 |           534.172 | 2.30968e-07 |   1.67287e-07 | True                 | True              |
| CPU       | single_U50_prep |          30.393 |           534.357 | 2.08616e-07 |   1.69064e-07 | True                 | True              |
| NPU       | single_U50_pre  |          22.214 |          2459.54  | 0.0133587   |   0.0258699   | True                 | False             |

Smoke 的 Predict 是冷执行，只用于正确性和冷启动观察，**不纳入下方稳态 Mean/P50/P90/P99/SD**。

## 正式 ABBA 配对结果

| backend   | pair            |   base_ms |   compact_ms |   available_ms |   reduction_pct |   round_min_pct |   round_max_pct | all_3_positive   | all_3_at_least_10pct   | outputs_valid   |
|:----------|:----------------|----------:|-------------:|---------------:|----------------:|----------------:|----------------:|:-----------------|:-----------------------|:----------------|
| CPU       | single_u50      |   439.188 |      352.42  |         86.768 |          19.756 |          16.388 |          22.377 | True             | True                   | True            |
| CPU       | single_u50_prep |   456.698 |      350.772 |        105.927 |          23.194 |          20.887 |          26.224 | True             | True                   | True            |
| CPU       | full_u50_pre    |  3873.68  |     3289.01  |        584.668 |          15.093 |          13.866 |          17.492 | True             | True                   | True            |
| CPU       | full_u50_prep   |  4249.64  |     3460.32  |        789.317 |          18.574 |          13.557 |          23.022 | True             | True                   | True            |
| CPU       | single_d1       |   463.4   |      399.551 |         63.85  |          13.779 |           8.874 |          19.927 | True             | False                  | True            |
| CPU       | single_d2       |   467.517 |      374.408 |         93.109 |          19.916 |          14.826 |          28.285 | True             | True                   | True            |
| CPU       | full_d3_pre     |  4339.35  |     3769.85  |        569.503 |          13.124 |           9.16  |          17.397 | True             | False                  | True            |
| CPU       | full_d3_prep    |  5590.73  |     4197.3   |       1393.43  |          24.924 |          11.504 |          39.126 | True             | True                   | True            |
| CPU       | full_d4_pre     |  4344.61  |     5064.89  |       -720.271 |         -16.578 |         -66.474 |          10.183 | False            | False                  | True            |
| CPU       | full_d4_prep    |  5556.67  |     3956.02  |       1600.65  |          28.806 |          14.516 |          34.08  | True             | True                   | True            |
| CPU       | full_d2_pre     |  4587.25  |     4898.34  |       -311.082 |          -6.781 |         -39.766 |          12.78  | False            | False                  | True            |
| CPU       | full_d2_prep    |  4424.47  |     3925.31  |        499.16  |          11.282 |           9.158 |          15.33  | True             | False                  | True            |
| CPU       | full_d1_pre     |  4343.8   |     4046.49  |        297.306 |           6.844 |           6.574 |           7.283 | True             | False                  | True            |
| CPU       | full_d1_prep    |  4885.44  |     4043.55  |        841.892 |          17.233 |           6.51  |          31.752 | True             | False                  | True            |

`available_ms = T_base − T_compact`。`round_min/max` 来自每轮 A 两次和 B 两次作业均值的配对差，三轮全部至少 10% 才标记 `all_3_at_least_10pct=True`，比仅报告总均值更严格。

## 分布、冷启动与原始样本量

| backend   | pair_id         | role     | case_id         |   jobs |   formal_samples |   warmup_samples |   mean_ms |   p50_ms |   p90_ms |   p99_ms |    sd_ms |   cold_build_mean_ms |   first_predict_mean_ms |
|:----------|:----------------|:---------|:----------------|-------:|-----------------:|-----------------:|----------:|---------:|---------:|---------:|---------:|---------------------:|------------------------:|
| CPU       | single_u50      | baseline | single_E0_pre   |      6 |               60 |               12 |   439.188 |  432.27  |  481.558 |  537.559 |   32.279 |               47.057 |                 592.71  |
| CPU       | single_u50      | compact  | single_U50_pre  |      6 |               60 |               12 |   352.42  |  342.297 |  382.569 |  401.427 |   17.642 |               45.483 |                 562.376 |
| CPU       | single_u50_prep | baseline | single_E0_pre   |      6 |               60 |               12 |   456.698 |  436.448 |  509.359 |  622.682 |   47.806 |               40.422 |                 667.641 |
| CPU       | single_u50_prep | compact  | single_U50_prep |      6 |               60 |               12 |   350.772 |  341.027 |  382.761 |  428.025 |   21.782 |               38.328 |                 521.788 |
| CPU       | full_u50_pre    | baseline | full_E0_pre     |      6 |               60 |               12 |  3873.68  | 3783.41  | 4780.47  | 4860.87  |  829.368 |              152.023 |                3399.76  |
| CPU       | full_u50_pre    | compact  | full_U50_pre    |      6 |               60 |               12 |  3289.01  | 2791.53  | 4208.02  | 4330.94  |  738.427 |              125.821 |                3100.58  |
| CPU       | full_u50_prep   | baseline | full_E0_pre     |      6 |               60 |               12 |  4249.64  | 4612.17  | 5545.04  | 5740.16  | 1108.62  |              130.582 |                3272.05  |
| CPU       | full_u50_prep   | compact  | full_U50_prep   |      6 |               60 |               12 |  3460.32  | 2791.5   | 4869.22  | 5055.28  |  977.651 |              135.567 |                2951.25  |
| CPU       | single_d1       | baseline | single_E0_pre   |      6 |               60 |               12 |   463.4   |  432.255 |  485.099 |  896.152 |   93.691 |               39.303 |                 664.028 |
| CPU       | single_d1       | compact  | single_D1_pre   |      6 |               60 |               12 |   399.551 |  386.575 |  426.478 |  488.918 |   23.407 |               46.164 |                 569.091 |
| CPU       | single_d2       | baseline | single_E0_pre   |      6 |               60 |               12 |   467.517 |  435.734 |  494.097 |  856.011 |   85.818 |               41.104 |                 637.989 |
| CPU       | single_d2       | compact  | single_D2_pre   |      6 |               60 |               12 |   374.408 |  364.678 |  401.573 |  427.083 |   18.349 |               41.767 |                 530.491 |
| CPU       | full_d3_pre     | baseline | full_E0_pre     |      6 |               60 |               12 |  4339.35  | 4750.59  | 5622.37  | 5786.38  | 1195.98  |              123.057 |                3357.16  |
| CPU       | full_d3_pre     | compact  | full_D3_pre     |      6 |               60 |               12 |  3769.85  | 3089.91  | 5065.77  | 5158.69  | 1092.75  |              132.834 |                3102.88  |
| CPU       | full_d3_prep    | baseline | full_E0_pre     |      6 |               60 |               12 |  5590.73  | 5448.12  | 8618.26  | 8910.63  | 2138.98  |              121.392 |                3896.86  |
| CPU       | full_d3_prep    | compact  | full_D3_prep    |      6 |               60 |               12 |  4197.3   | 4263.12  | 6205.92  | 7563.51  | 1532.79  |              126.647 |                3237.4   |
| CPU       | full_d4_pre     | baseline | full_E0_pre     |      6 |               60 |               12 |  4344.61  | 5121.61  | 5549.78  | 5882.93  | 1206.2   |              121.729 |                3643.57  |
| CPU       | full_d4_pre     | compact  | full_D4_pre     |      6 |               60 |               12 |  5064.89  | 5173.13  | 7795.03  | 7987.42  | 1945.9   |              147.884 |                3629.25  |
| CPU       | full_d4_prep    | baseline | full_E0_pre     |      6 |               60 |               12 |  5556.67  | 5555.2   | 8278.18  | 8455.72  | 1973.43  |              128.223 |                3844.42  |
| CPU       | full_d4_prep    | compact  | full_D4_prep    |      6 |               60 |               12 |  3956.02  | 3473.74  | 5253.68  | 5336.17  | 1114.55  |              141.793 |                3496.45  |
| CPU       | full_d2_pre     | baseline | full_E0_pre     |      6 |               60 |               12 |  4587.25  | 4834.44  | 5805.17  | 8294.26  | 1595.24  |              117.849 |                3454.4   |
| CPU       | full_d2_pre     | compact  | full_D2_pre     |      6 |               60 |               12 |  4898.34  | 5033.2   | 7559.06  | 7822.88  | 1883.55  |              124.397 |                3535.45  |
| CPU       | full_d2_prep    | baseline | full_E0_pre     |      6 |               60 |               12 |  4424.47  | 4415.12  | 4681.39  | 5493.13  |  469.901 |              148.985 |                4441.91  |
| CPU       | full_d2_prep    | compact  | full_D2_prep    |      6 |               60 |               12 |  3925.31  | 4003.39  | 4085.16  | 5068.17  |  444.625 |              154.747 |                4245.37  |
| CPU       | full_d1_pre     | baseline | full_E0_pre     |      6 |               60 |               12 |  4343.8   | 4925.73  | 5632.42  | 5767.16  | 1209.37  |              130.035 |                3378.17  |
| CPU       | full_d1_pre     | compact  | full_D1_pre     |      6 |               60 |               12 |  4046.49  | 4401.39  | 5296.93  | 5413.79  | 1146.38  |              139.916 |                3340.7   |
| CPU       | full_d1_prep    | baseline | full_E0_pre     |      6 |               60 |               12 |  4885.44  | 5375.3   | 8026.21  | 8396.89  | 1737.19  |              125.858 |                3559.37  |
| CPU       | full_d1_prep    | compact  | full_D1_prep    |      6 |               60 |               12 |  4043.55  | 4132.04  | 5336.47  | 5536.77  | 1167.18  |              135.189 |                3150.9   |

逐作业 Build/输入 Shape/RSS/逐次 Predict 位于 `results/raw/track_b/<backend>/`；逐轮配对位于 `results/analysis/track_b/paired_rounds.csv`。离群样本不删除。一次 HDC 断连发生在首个 `full_u50_pre` 尝试尚未产生结果时，该等待任务被取消。传输复用优化前的 6 个完整试点作业另存于 `results/raw/track_b/cpu_pilot_pre_cache/`，不进入正式配对统计；优化后的正式队列从头完整执行。

## NPU 转换与可观测边界

16/16 个 ONNX 均生成非空 `.omc`，原始日志和退出码位于 `results/raw/track_b/npu_conversion/`。转换日志含 CPUCL 图优化及工具警告，**转换成功不等于纯 NPU 执行成功**。只有经过禁用 fallback 的设备探针验证后，才可称为有效 HIAI_F 路径；失败仅表示当前软件、图和资源组合失败，不扩大为 Kirin 9020 普遍不支持。

实际设备诊断：设备枚举、禁用 fallback、Build 与 RunSync 返回路径已完成，但 PC 独立对拍失败——single_U50_pre: 1014969/1048576 元素超容差，max_abs=0.013358742，Relative L2=0.0258698855，nonfinite=0。因此不启动 NPU 正式 ABBA，不报告有效 NPU 延迟收益；已有 PREDICT/WARM 时间只保留为失败诊断，不进入性能表。

当前探针可观察输入/输出 dtype、byte size、Shape、Build/RunSync 返回码和输出数值，不能直接观察内部 Padding、全部内部算子精度或全部算子放置。因此不声称“无内部 Padding”或“所有内部计算均为 FP32”。CPU 的 `fp16=false` 是明确配置；NPU 内部精度保持可观测边界说明。

## 温度、频率与研究限制

普通 shell 读取 thermal zone 和 CPU cpufreq 均返回 Permission denied，故温度与频率为 **NOT AVAILABLE**，没有编造数值或声称锁频。ABBA、三轮重复和原始分布用于暴露漂移，但不能完全替代温度/频率控制。

本轮不开发新 Selector、Group-wise Kernel、真实缓存或异步 Prefetch。`T_available` 是固定 ID 条件下可留给实际 Selector 等在线机制的理论时间余量上界，不是已经实现的在线净收益。预准备与完整准备路径分别报告，完整准备后的余量更接近现有实现，但仍不是端到端部署结果。
