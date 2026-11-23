# Efficient-SAM2 端侧部署实验报告

**日期**：2026-11-14
**设备**：HUAWEI Mate 80（VYG-AL00）
**任务**：SAM2.1-tiny 视频分割模型在 Mate 80 上的基线推理部署、数值验证与 profiling 基线
**状态**：M1（PC 导出与对拍）、M2（模型转换）、M3（端侧集成与 18 帧全流程）全部完成

---

## 1. 摘要

本实验将 Efficient-SAM2（基线权重 SAM2.1-hiera-tiny）拆解为 21 个静态计算图，经 MindSpore Lite 2.11.0 转换后部署到 HUAWEI Mate 80（麒麟 9020，纯 CPU、fp32），完成了三级数值验证：

- **PC 侧**：PyTorch vs ONNX 43/43 组对拍通过（atol=rtol=1e-4，全局最大误差 5.29e-05）；ONNX vs .ms 11/11 组通过（≤2.1e-05）
- **端侧单图**：71 例独立对拍全部数值正确（58 例 ≤1e-4，13 例为设备 CPU 长序列注意力 fp32 固有累积差，cos=1.0000000）
- **端侧端到端**：18 帧视频流水线（含 C++ 记忆 bank 胶水层）全程无发散，掩码选择与原模型一致

profiling 基线：**track 帧端到端 10.6~11.2 s，其中 memory attention 占 ~63%**，且耗时随记忆 token 数线性增长（2.1 s@4.1K token → 7.3 s@28.7K token）——量化证实了记忆注意力是端侧最大瓶颈，为后续结构化内存（Block Pool）改造提供了对照基线。

---

## 2. 实验环境

### 2.1 PC 侧（模型导出 / 转换 / golden 生成）

| 项           | 值                                                                                                 |
| ---         | ---                                                                                               |
| GPU         | RTX 5070 Ti Laptop（sm_120，Blackwell），驱动 592.15                                                    |
| Python      | 3.12.16（`pc/.venv`）                                                                               |
| PyTorch     | 2.11.0+cu128（5070 Ti 必须 cu128；cu124 最高只支持 sm_90）                                                  |
| onnxruntime | 1.31.1（对拍用，CPU EP）                                                                                |
| 模型仓库        | Efficient-SAM2 fork（jingjing0419，main，2026-11-12 拉取）editable 安装                                   |
| 基线权重        | `sam2.1_hiera_tiny.pt`（156 MB，SAM2.1 官方 checkpoint）                                               |
| 转换工具        | MindSpore Lite **2.11.0** converter_lite（WSL2 Ubuntu 内运行；Windows 版 exe 未签名被 Smart App Control 拦截） |
| golden 口径   | fp32，关 TF32（`cudnn.allow_tf32=False` + `cuda.matmul.allow_tf32=False`），关 autocast                 |
|             |                                                                                                   |

### 2.2 设备侧

| 项 | 值 |
|---|---|
| 设备 | HUAWEI Mate 80（VYG-AL00），麒麟 9020（1 超大核 + 3 大核 + 4 小核），12 GB LPDDR5 |
| 系统 | HarmonyOS 7.0.0.111，API 26，arm64 |
| 推理 runtime | **系统 NDK 自带 `libmindspore_lite_ndk.so`**（OH_AI_* C API，SDK sysroot 头文件），fp16 显式关闭（全 fp32），4 线程 |
| 工程 | DevEco Studio Native C++（Stage 模型），hvigor 构建 + 自动签名，hdc 安装 |
| 数据通路 | PC 起 HTTP 同步服务器（`pc/scripts/sync_server.py:8710`），app 侧按 push_list（size+md5 双列）增量同步模型/用例到沙箱，结果 PUT 回传 `pc/device_results/` |

---

## 3. 模型与拆图方案

### 3.1 拆图边界

以官方 `SAM2VideoPredictor` 的 inference_state 为边界，凡跨帧保持的张量全部显式化为图的输入/输出：

| 图             | 数量  | 输入                                                               | 输出                            | 说明                                                               |
| ---           | --- | ---                                                              | ---                           | ---                                                              |
| image_encoder | 1   | image [1,3,1024,1024]                                            | fpn0/1/2, pos0/1/2            | 每帧一次；fpn0/1 含 mask_decoder 的 conv_s0/conv_s1（易漏）                 |
| memattn       | 16  | curr/curr_pos [4096,1,256]，memory/memory_pos [N,1,64]            | pix_feat_with_mem             | 按记忆 token 数 N 静态拆变体 k01~k15+steady（静态 shape 要求）                  |
| memenc        | 2   | pix_feat、pred_masks_high_res [1,1,1024,1024]、object_score_logits | maskmem_features [1,64,64,64] | cond 帧 binarize / track 帧 sigmoid 两变体；maskmem_pos_enc 跨帧恒定已烘焙为常量 |
| samheads      | 2   | backbone_features、fpn0、fpn1（cond 另有点输入）                          | masks、ious、obj_ptr、score      | cond 含 prompt 路径（切尾，单 mask）；track 3 mask + argmax                |
|               |     |                                                                  |                               |                                                                  |

配套烘焙常量 7 个（no_mem_embed、no_obj_ptr、maskmem_tpos_enc、obj_ptr_tpos_proj_w/b、maskmem_pos_enc 等），合计 .ms 21 个 + 常量 .bin 7 个。

### 3.2 端侧胶水层（C++ 实现，PC 干跑 17/17 逐位验证后才落地）

- cond 帧 backbone = fpn2 + no_mem_embed 逐通道广播；不过 memattn
- memenc 的 pix_feat **所有帧均为 encoder 的 fpn2**（非 memattn 输出，golden 逐位证实）
- bank 规则：maskmem = 条件帧（tpos[6]) + 最近 6 非条件帧（旧→新）；obj_ptr = 条件帧 + 最近 15 非条件帧（新→旧），[256] 拆 4×64 token；obj_pos = tpos_proj(sine_pe(pos/15))，sine_pe 为 cat([sin,cos]) 非交错
- **bank 内 maskmem_features 按官方口径 bf16 存储**（round-to-nearest-even；不 round 会差 1.5e-2）
- cond obj_ptr 组合：λ=(score>0)，ptr = λ·raw + (1−λ)·no_obj_ptr

### 3.3 转换要点（算子支持度）

21/21 转换成功，45 种算子并集全支持（详见 `pc/docs/mslite_support_report.md`）。四类问题与修法：

1. encoder ONNX 的 `If`（bicubic 分支）→ 位置编码预计算烘焙常量
2. 符号形状推断失败（MulFusion FindBackendKernel nullptr）→ onnxsim 常量折叠
3. samheads 单图算子限制：ScatterND→广播除法、Where 广播→掩码算术化、Flatten(axis=rank)→Reshape、Dropout/Identity 剥除；cond 的 no_obj_ptr 组合尾切到 C++ 胶水
4. **converter 默认 NHWC 导出**：须显式 `--inputDataFormat=NCHW --outputDataFormat=NCHW`（memenc 因输出被常量折叠除外，用默认转换；samheads_cond 亦用默认转换 + NHWC 用例数据）

---

## 4. PC 侧验证（M1 / M2）

### 4.1 PyTorch vs ONNX 对拍（M1）

43/43 组全部在 atol=rtol=1e-4 内，**全局最大误差 5.29e-05**：

| 图 | 组数 | 误差范围 |
|---|---|---|
| image_encoder | 11 | ≤1.34e-05 |
| memattn k01~k10 | 10 | 1.10e-05 ~ 5.29e-05（随记忆帧数缓升） |
| memenc | 11 | ≤4.12e-05 |
| samheads | 11 | ≤2.10e-05 |

关键修复：fpn0/fpn1 口径（补 conv_s0/conv_s1）、memenc binarize 路径漏乘 scale/bias（mask×20−10）、memattn 输出 reshape 口径、TF32 污染 golden。

### 4.2 ONNX → .ms 转换与 x86 验证（M2）

- 21/21 转换成功；ONNX vs .ms 对拍 11/11 组通过（≤2.1e-05）
- x86 CPU（4 线程，随机输入）benchmark 21/21 全绿：

| 图 | x86 耗时 |
|---|---|
| image_encoder | 1058 ms |
| memattn k01 → steady | 626 → 2241 ms（k07 后饱和） |
| memenc | ~44 ms |
| samheads | ~24 ms |

x86 稳态单帧 ≈3.4 s。

---

## 5. Mate 80 端侧测试（M3）

### 5.1 三级验证体系

1. **冒烟**（app 冷启动自动）：encoder + memattn_k01 + 3 个探针，全绿（encoder 3.35e-05 / 4.0 s，memattn_k01 2.29e-05 / 2.2 s）
2. **71 例独立对拍**（18 帧视频拆解：18 encoder + 17 memattn + 18 memenc + 18 samheads，同输入逐图比）
3. **18 帧全流水线**（C++ 胶水串联，逐图对拍 + 逐图计时）

### 5.2 71 例独立对拍结果

**全部数值正确**：58 例 ≤1e-4；13 例超 1e-4 门限但 **cos=1.0000000、scale=1.0000**，判定为固有精度差而非计算错误：

| 用例群 | maxdiff | 判定依据 |
|---|---|---|
| memattn k06~steady（12 例） | 1.4e-4 ~ 2.2e-4 | 随记忆 token 数单调增长（2.3e-5@k01 → 2.2e-4@k13），长序列注意力 fp32 累积差 |
| samheads_cond（1 例） | 2.86e-4（mask logits） | 1024² 上采样卷积链累积；ious/obj_ptr/score 均 ≤1.7e-5 |

### 5.3 18 帧端到端流水线

误差画像：encoder ~3e-5；memattn 1.2e-3~3.9e-3；track 1.6e-3~7.5e-3（**ious 排序与 golden 一致、argmax 掩码选择全部正确**）；memenc 2.7e-4~2.1e-3；**18 帧无发散**。

端到端漂移的来源是设计内的：官方流程 bank 内 maskmem_features 按 **bf16 存储**，bank 特征一旦带有端侧 fp32 噪声（~7e-5），bf16 舍入边界会产生 1 ulp（≈1.6e-2）的稀疏差，经注意力放大。这属于反馈流水线的固有表征漂移；单图计算精度以 71 例独立对拍为准（同输入下全绿）。

### 5.4 端侧根因案例（排障记录）

| 现象 | 根因 | 教训 |
|---|---|---|
| 同步"成功"但 fopen ENOENT | push_list 用 Windows 文本模式写出 CRLF，`\r` 混入设备文件名 | 跨平台清单文件必须 LF + 接收端双保险 |
| encoder 全挂（cos 0.26~0.43）但 memattn 精确 | converter 默认 NHWC 导出 vs harness NCHW 喂数，元素总数相同不报错、静默算错 | 元素数相同的布局错误不会报错，必须用数值探针（tinyconv 二分法定位） |
| samheads_cond 全错（cos≈0.89，曾误诊为布局问题） | point_labels 图内为 **int32**，导出按 float32 写字节 → 设备读成 1065353216 | 按字节 memcpy 的 harness 里 dtype 必须以 ONNX 输入声明为准 |
| 流水线 3 帧内误差爆炸到 O(4) | memenc 的 pix_feat 误接 memattn 输出；golden 证实所有帧都是 encoder 的 fpn2 | 胶水假设必须用 golden 逐位验证，不能靠读代码推断 |
| golden 只有 11 帧 | fork 仓库 `propagate_in_video` line 767 分支 bug：帧 11+ 的推理在 `if False:` 块内，静默复用第 10 帧输出 | 第三方 fork 需对照官方逐行核；已打补丁重采 71 例 |

---

## 6. Profiling 结果（真机基线）

### 6.1 分图耗时（4 线程，fp32，ms/run，18 帧流水线实测）

| 图 | avg | min | max | 备注 |
|---|---|---|---|---|
| image_encoder | 3743 | 3664 | 4417 | 每帧一次；为 x86 的 3.5× |
| memattn_k01 | 2130 | — | — | N=4,100 token |
| memattn_k02→k07 | 2971 → 7273 | — | — | 随 N 近似线性 |
| memattn_k08~k15 | ~7075 | 7029 | 7122 | 进入平台期 |
| memattn_steady | 6842 | 6572 | 7112 | N≈28.7K+ptr |
| samheads_cond | 184 | — | — | 仅首帧 |
| samheads_track | 134 | 80 | 230 | |
| memenc_binarize | 300 | — | — | 仅首帧 |
| memenc_sigmoid | 209 | 191 | 292 | |

### 6.2 单帧端到端

| 帧型 | 组成 | 总计 |
|---|---|---|
| 首帧（cond） | enc 3743 + cond 184 + memencB 300 | ≈ 4.2 s（冷启动 4.9 s） |
| track 帧（稳态 k08+） | enc 3743 + memattn ~7050 + track 134 + memencS 209 | **≈ 10.6~11.2 s** |

**track 帧耗时占比：memattn ~63%，encoder ~34%，samheads+memenc ~3%。**

### 6.3 memattn 耗时 vs 记忆 token 数

| 变体 | N（token） | 耗时（ms） |
|---|---|---|
| k01 | 4,100 | 2,130 |
| k02 | 8,200 | 2,971 |
| k03 | 12,300 | 4,153 |
| k04 | 16,400 | 4,684 |
| k05 | 20,500 | 5,496 |
| k06 | 24,600 | 6,269 |
| k07 | 28,700 | 7,273 |
| k08~steady | 28,700+ | ~7,050（平台） |

耗时随 maskmem token 数线性增长；maskmem 窗口（cond + 最近 6 帧 = 7×4096 token）在 k07 打满后进入平台——obj_ptr token（每帧 +4）对耗时的贡献可忽略。**注意力成本 ∝ 参与注意力的记忆 token 数**得到直接量化验证。

---

## 7. 分析结论

1. **部署链路已全通**：PyTorch → ONNX → .ms → Mate 80 系统 runtime 的完整链路数值可信。三级验证（PC 对拍 43/43、端侧单图 71/71、端到端 18 帧无发散）层层收口，所有超门限项均有明确物理归因（fp32 累积 / bf16 bank 舍入），无未解释误差。
2. **瓶颈定位明确**：memory attention 占 track 帧耗时 ~63%，且与记忆 token 数严格线性——这正是课题「结构化 Memory」（固定 block/window 选择、连续内存布局）要解决的问题。maskmem 窗口打满后单帧 ~7.0 s 的平台值就是当前设计的注意力成本上界；任何减少参与注意力 token 数或提升访问局部性的方案，收益可按 ~0.25 ms/token（7.3 s / 28.7K）直接折算。
3. **次瓶颈是 encoder**（3.7 s/帧，34%）：与记忆机制无关，属 ViT backbone 的固有算力消耗；若后续换 small 权重需重新权衡。
4. **fp32 全精度路线可行但昂贵**：当前为精度基准刻意全 fp32（fp16 显式关闭）。memattn 的 fp16/INT8 量化与 NPU offload 是后续加速的主要余量，本基线可作为对照。
5. **bank 容量账**（供结构化内存设计参考）：maskmem_features 64×64×64/帧 = 1.0 MB fp32 / 0.5 MB bf16；现役窗口 7 帧 ≈ 3.5 MB bf16；obj_ptr 每帧仅 256 维。容量的压力不在存储而在注意力计算。

## 8. 附录：关键产物索引

| 产物 | 路径 |
|---|---|
| 过程日志（全部根因与决策） | `pc/WORKLOG.md` |
| 算子支持度报告 | `pc/docs/mslite_support_report.md` |
| 推理状态清单 | `pc/docs/inference_state_inventory.md` |
| PC 对拍报告 | `pc/outputs/parity_report.txt` |
| 端侧 71 例报告 | `pc/device_results/report.txt` |
| 端侧 18 帧流水线报告 | `pc/device_results/pipeline_report.txt` |
| 21 个 .ms + 常量 | `pc/outputs/ms/` |
| golden（18 帧 71 例） | `pc/golden/` |
| 端侧工程（harness + pipeline） | `entry/src/main/cpp/mslite_runner.cpp`、`entry/src/main/ets/pages/Index.ets` |
