# V3-MVP05 Phase C.1：Native Causal Root Cause

## 1. 验收决策

**最终无注入 C2 原生因果门：FAIL。** 证据完整性验收为 `PASS`，二者独立记录；失败是数值验收结果，不是证据缺失。

- 全程 C0：`PHASE_C_VIDEO_SMOKE_FAIL frames=8 violations=57 clip_wall_ms=112043 mode=C0 reference_injection=0`。
- 最终 C2：`PHASE_C_VIDEO_SMOKE_FAIL frames=8 violations=58 clip_wall_ms=105507 mode=C2 reference_injection=0`。
- 最终 C2 沿用 Phase C 预登记 Smoke：F1–F6 以 C0 建立因果状态，F7 执行在线 C2；新增对照才是八帧全程 C0。
- 最早失败检查：`CHECK_BANK F00 memory_bank different_bits=2437 total=262144 max_abs=0.015625 first_index=12 actual=0.224609 expected=0.225586`。
- 浮点门保持 `atol=rtol=1e-4`，整数 IDs 要求精确一致；没有参考注入进入最终验收。
- C.1 新增每帧 Bank bit-pattern 检查用于定位，C0 的 57 项与旧 Phase C 的 50 项不能直接当作同一检查集比较。旧 Phase C 与 C0 在 F1–F6 的 104 个共同检查通过／失败结果完全一致。

Phase C 四层在线性能主判据仍为 **PASS**，合并延迟降低 **11.594%**；Phase C 严格验收 FAIL 与历史 Phase A FAIL 均保留。

## 2. 全程 E0 对照与参考一致性

独立 PyTorch E0 参考覆盖 dog-agility F0–F7，只使用首帧 GT。事件中的 `original_path=true`，并未在 E0 中执行 C2。F0–F6 的 Mask、Score、curr、curr_pos、Memory、Memory Position、MA 和因果 BF16 Bank 与原 Phase C 共同参考逐元素 bitwise 一致；F7 的 curr／curr_pos／Memory／Memory Position 也 bitwise 一致。

参考审计：`status=PASS`，`f0_f6_all_common_tensors_bitwise_equal=True`，`f7_pre_ma_inputs_bitwise_equal=True`。F00 的 fpn2／obj_ptr 复用已验证相同的共同 E0 首帧特征，并非新 capture 自动生成。

八帧 FP32 Memory Encoder 参考均通过 ORT，对拍最大误差范围为 2.622604e-06–3.671646e-05；其 RNE BF16 结果均与原因果 Bank 精确一致。

因此旧 F1–F6 失败已在无 V3 在线选择的 E0 路径出现，不能归因于 U50-S64-P1。

## 3. BF16 与 Memory Bank 根因

| 帧 | 原生 FP32 max abs | FP32 violations | Bank bit 差异 | 差异元素中点距离中位数 |
|---|---:|---:|---:|---:|
| F00 | 7.331371e-05 | 0 | 2437 | 3.335066e-06 |
| F01 | 3.845096e-04 | 119 | 2892 | 3.884546e-06 |
| F02 | 3.461242e-04 | 111 | 2759 | 3.963709e-06 |
| F03 | 2.012253e-04 | 31 | 2549 | 3.533438e-06 |
| F04 | 5.724877e-04 | 90 | 2682 | 3.634952e-06 |
| F05 | 3.452301e-04 | 23 | 2647 | 3.548339e-06 |
| F06 | 2.491474e-04 | 22 | 2483 | 3.419816e-06 |
| F07 | 1.704693e-04 | 4 | 2653 | 3.717840e-06 |

这些差异不是单个异常点。原生 C++ 与 NumPy 都使用标准 RNE：`bits += 0x7FFF + ((bits >> 16) & 1); bits &= 0xFFFF0000`。小 FP32 差异跨过 BF16 中点后，存储值跳变一个 BF16 ULP；不能据此断言 BF16Round 实现错误。

### 3.1 相同冻结输入下的 PyTorch／ORT／MindSpore Lite

额外 Predict 只读取冻结输入并回传诊断，不替换因果 Bank、不改变后续帧，也不具备最终验收资格。

| 帧 | MSL−PyTorch FP32 max abs | violations | MSL−ORT max abs | MSL/PyTorch Bank bit 差异 |
|---|---:|---:|---:|---:|
| F00 | 2.217293e-05 | 0 | 2.181530e-05 | 825 |
| F01 | 2.127886e-05 | 0 | 3.588200e-05 | 977 |
| F02 | 2.479553e-05 | 0 | 3.600121e-05 | 878 |
| F03 | 2.074242e-05 | 0 | 3.068894e-05 | 817 |
| F04 | 2.181530e-05 | 0 | 3.719330e-05 | 914 |
| F05 | 2.634525e-05 | 0 | 3.527105e-05 | 901 |
| F06 | 1.972914e-05 | 0 | 3.254414e-05 | 906 |
| F07 | 2.405047e-05 | 0 | 3.725290e-05 | 883 |

F0 争议元素为 NCHW `(0,43,31,30)`，即 token 2014、channel 43。

PyTorch 参考绝对值低于 BF16 中点 `1.025200e-05`。

| 输入／执行 | FP32 raw | raw bits | RNE BF16 | BF16 bits |
|---|---:|---|---:|---|
| `pytorch_frozen_input` | 2.2578022480010986 | `40107fd5` | 2.25 | `40100000` |
| `ort_frozen_input` | 2.2578029632568359 | `40107fd8` | 2.25 | `40100000` |
| `msl_frozen_input` | 2.2578003406524658 | `40107fcd` | 2.25 | `40100000` |
| `ort_native_causal_input` | 2.257814884185791 | `4010800a` | 2.265625 | `40110000` |
| `msl_native_causal_input` | 2.2578127384185791 | `40108001` | 2.265625 | `40110000` |

ORT 使用真机实际因果输入重放后，与真机 MSL 的最大误差为 2.148747e-05；真机实际输入与冻结参考输入的 pix_feat 最大差为 3.039837e-05，Mask 最大差为 0.000000e+00，Score 最大差为 0.000000e+00。

该关键元素在冻结参考输入下的 PyTorch／ORT／MSL 输出全部为 BF16 2.25；换成真机实际因果输入后，ORT／MSL 全部变为 2.265625。Mask／Score bitwise 相同而 pix_feat 存在小 FP32 差异，因此这个特定中点翻转首先由 Image Encoder 特征差异触发，而不是 BF16Round 或 Memory Encoder 单独算错。

另一方面，冻结输入下 MSL／PyTorch 每帧仍有 817–977 个 Bank bit 差异，说明其他元素还受到 Memory Encoder 后端数值差异影响。两类机制均保留，不用单元素结论覆盖全 Tensor。

### 3.2 单 ULP 干预

仅将 F1 四层 Memory 中上述 F0 元素从 2.25 改为 2.265625：ORT baseline max abs=8.642673e-06，干预后=2.375960e-03。最大误差 flat index=496546（Query 1939、Channel 162），与真机相同；真机最大误差为 2.362221e-03，两者幅度仅差 1.373887e-05。

一个边界翻转足以复现 F1 主要 MA 误差的位置和幅度，但不代表它解释全部 Bank 元素或所有后续帧。Memory Position、显式 FIFO 帧索引和 E0 的 F7 SMR IDs 均通过，不支持把主要误差归因于位置编码或 FIFO 排列。

## 4. F7 SMR Top-K 敏感性

C0 的 F7 四层 SMR IDs 均由原生检查报告 `different=0`。C2 使用实际回传的 native IDs；Score 是由同一导出图新增的 Mass 输出，其 PyTorch 图参考不是独立 Runtime 的 Mass 输出，独立 Runtime 直接约束 IDs 和 MA。

| Mode／Layer | Score max abs | Score violations | Native ID 差异 | Recall@204 | Jaccard | 参考 Top204−205 gap | 替换参考 Mass 比例 | Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 L0 | 4.312955e-06 | 0 | 0 | 1.000000 | 1.000000 | 4.371395e-08 | 0.000000e+00 | 0.999999851 |
| C0 L1 | 3.355613e-06 | 0 | 0 | 1.000000 | 1.000000 | 3.547990e-06 | 0.000000e+00 | 0.999999337 |
| C0 L2 | 5.276874e-06 | 0 | 0 | 1.000000 | 1.000000 | 5.390029e-08 | 0.000000e+00 | 0.999999924 |
| C0 L3 | 3.167428e-06 | 0 | 0 | 1.000000 | 1.000000 | 2.118119e-06 | 0.000000e+00 | 0.999999922 |
| C2 L0 | 4.312955e-06 | 0 | 0 | 1.000000 | 1.000000 | 4.371395e-08 | 0.000000e+00 | 0.999999851 |
| C2 L1 | 3.407535e-06 | 0 | 78 | 0.995098 | 0.990244 | 2.808520e-07 | 5.205125e-04 | 0.999999386 |
| C2 L2 | 5.167909e-06 | 0 | 0 | 1.000000 | 1.000000 | 2.161600e-06 | 0.000000e+00 | 0.999999915 |
| C2 L3 | 3.314926e-06 | 0 | 0 | 1.000000 | 1.000000 | 8.138013e-07 | 0.000000e+00 | 0.999999919 |

C2 Layer 1 原生返回 IDs 与对实际 Mass 做稳定 argsort 的结果一致：`True`；参考／原生阈值同分数分别为 1／1。替换／插入集合各 1／1 个，完整 IDs 和 Mass 保留在分析 JSON。

结合 Score 误差、边界间隔和实际 IDs，可区分浮点排名敏感性与排序实现错误；没有把 positional differences 直接当作集合替换数，也没有仅凭 Score 反推冒充 native IDs。

F7 SMR 在当帧 MA 之后写入 FIFO，因此当前帧 Mask／Memory 失败不能归因于它自身的 FIFO 更新。冻结片段在 F7 结束，没有 F8；可确认的后续状态影响仅是 F7 FIFO 条目的上述 ID 替换，后续帧 Mask／Memory 影响未被本实验测量，也不通过延长视频或事后添加帧补做。

## 5. 修复、回归与停止决定

只修复了测试基础设施的 `native_mode.txt` CRLF 解析／写入，并修复诊断回传列表；这些修改不改变数值路径。未实施 midpoint clamp、参考值写回、容差放宽、采样／预算变化或新 Kernel，因为没有证据支持这些作为正确性修复。

离线回归为 `PASS`：默认 C0／C2 输出契约、RNE 边界、ID 升序映射和诊断隔离全部通过。F7 C0／C2 新诊断图均通过 ORT；正式 Phase C 四层 MA 性能图和关键路径未改，保留既有性能证据，不重复无关 ABBA。

最终无注入 C2 仍为 **FAIL**，按预登记停止规则提交根因和误差传播证据并暂停审核。八帧 wall time 仅是本 Smoke 边界，不与四层 ModelPredict 或完整 DAVIS E2E 混报；未新增全量质量实验或图表。
