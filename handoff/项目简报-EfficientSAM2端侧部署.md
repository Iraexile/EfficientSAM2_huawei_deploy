# 项目简报：Efficient-SAM2 端侧部署（Kimi Work 工作上下文）

> 这份文档是你的完整工作上下文。先通读全文再动手；有任何假设与我写的冲突，先向我确认。

## 1. 我们是谁 / 在做什么

- 团队方向：AI infra 研究，面向**移动 SoC 的视频分割模型端侧部署**。
- 长期研究课题：**结构化 Memory**——把记忆选择单元从任意 token 改成固定 block/window，保持连续内存与有限 tensor shape，让移动 CPU/NPU 的 dense kernel 吃到压缩收益（替代现有稀疏检索的 gather 式非连续访问）。
- **本阶段任务**：在 **华为 Mate 80** 上跑通 **Efficient-SAM2 基线推理**（纯 CPU），并产出分阶段耗时数据，为后续结构化内存改造做 profiling 基线。这一步不实现 Block Pool，但**内存层接口必须为它预留**（见 §6）。

## 2. 硬件与系统环境

| 项 | 值 |
|---|---|
| 设备 | 华为 Mate 80 标准版 |
| SoC | 麒麟 9020（8 核 CPU：1×泰山超大核 + 3×大核 + 4×小核） |
| 内存 | 12 GB LPDDR5 |
| 系统 | HarmonyOS 6，API 12 |
| 部署方式 | DevEco Studio 自动化签名 + USB 调试，`hdc` 安装 .hap |

说明：麒麟 9020 有 NPU，但 HarmonyOS 的 NPU 公开接口（NNRT / MindSpore Lite NNRT delegate）在 API 12 上有已知坑（如 delegate 拿不到输入 tensor）。**本阶段一律只用 CPU 推理**，NPU 是后续阶段的事，不要在本阶段引入 NNRT 依赖。

## 3. 模型与代码来源

- 官方仓库：https://github.com/jingjing0419/Efficient-SAM2 （ICLR 2026，基于 Meta SAM2.1 改造，新增 SWR 稀疏窗口路由 + SMR 稀疏记忆检索）
- 基线权重：直接用 SAM2.1 官方 checkpoint，**从 `sam2.1_hiera_tiny.pt` 起步**（最省内存、最快验证流程），跑通后再换 small。
- 权重下载（fb 官方链接，仓库 README 也有）：`https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt`
- **开发机有 GPU**：RTX 5070 Ti。装 CUDA 版 PyTorch（≥2.5.1，注意驱动匹配 5070 Ti 需要较新的 CUDA 12.x）。GPU 用来加速仓库验证、推理 demo 和 ONNX 导出/对拍；ONNX 导出时图仍保持 fp32（见 §5）。
- 注意：该仓库**没有提供 ONNX 导出脚本**，需要我们自己包一层（见 §5）。

## 4. 总体链路（你要搭建的）

```
PC 侧（CPU，无 GPU）                          手机侧
─────────────────────                        ─────────────────────────
PyTorch Efficient-SAM2 (tiny)
   │
   ├─ 拆成 4 个模块，分别导出 ONNX（CPU/fp32，关 autocast）
   │      ① image encoder（ViT backbone，1024 输入，每帧一次）
   │      ② memory attention（当前帧特征 × memory bank → 条件化特征）
   │      ③ memory encoder（当前 mask → 新 memory token，写入 bank）
   │      ④ prompt encoder + mask decoder（出 mask）
   │
   ├─ converter_lite --fmk=ONNX --modelFile=xxx.onnx --outputFile=xxx   →  xxx.ms
   │
   └─ .ms × 4 + 预处理参数  放入 DevEco 工程 resources/rawfile/
                                                      │
                                              HarmonyOS 应用（Native C++ 模板）
                                                ArkTS 薄 UI + C++ 推理核心
                                                      │
                                              逐帧：预处理 → ① → ② → ④ → ③（更新 bank）
                                                      │
                                              输出 mask 叠加显示 + 每阶段耗时打点
```

## 5. PC 侧脚本工作（先做，风险最高）

1. 装 CUDA 版 PyTorch（≥2.5.1），克隆 Efficient-SAM2 仓库，加载 tiny 权重在 GPU 上跑通**单帧**前向（先不碰视频流）。
2. 写 `export_onnx.py`：把上述 4 个模块各自包成 `nn.Module`，`torch.onnx.export` 导出。要点：
   - 导出的图保持 fp32：trace 时模型和 dummy input 用 fp32，不要 trace bf16/autocast 路径（trace 本身在 GPU 或 CPU 上做均可，GPU 上更快）；
   - SAM2 代码里有少量 CUDA 假设（autocast、device 硬编码），GPU 环境正好绕开；如果哪天要 CPU 导出再按需小改；
   - **SMR 逻辑导出要点**：TopK 的 k 固定成常量、mask 队列显式化成输入/输出 tensor（FIFO 逻辑留在 C++ 侧）——导出后的图必须全是静态 shape，方便端侧转换与后续结构化内存方案；
   - 拆图边界 = SAM2 官方 predictor 的推理状态（`inference_state`）字段：凡是要跨帧保持的张量，都变成图的显式输入/输出。
3. 精度对拍：同一输入喂 PyTorch（GPU）与 onnxruntime（GPU 或 CPU 均可），逐张量比对（`atol=1e-4` 级别），四张图全过再往下。
4. 转换 `.ms`：MindSpore Lite 的 `converter_lite`。**转完先跑 converter/benchmark 验证支持度**——若 top-k / gather / dynamic 相关算子不被支持，反馈给我，我们讨论拆图绕行方案（比如 top-k 移到 C++ 手写）。
5. 产出：4 个 `.ms` + 1 份《算子支持度报告》+ 对拍误差表。

## 6. 手机侧工程（DevEco Studio）

- 模板：**Native C++**（Stage 模型，Compile SDK ≥ API 12）。
- 依赖集成：官方发布的鸿蒙版 MindSpore Lite：`libmindspore-lite.so` → `entry/src/main/cpp/libs/arm64-v8a`，头文件 → `cpp/include`，CMake 链接；`build-profile.json5` 声明 `externalNativeOptions`。
- 推理 C++ 侧结构（这是硬性设计要求）：

```
cpp/
├── inference/
│   ├── model_manager.{h,cpp}     // 4 个 Model 的加载/释放，线程绑定大核、4 线程、fp16
│   ├── sam2_pipeline.{h,cpp}     // 帧循环：①→②→④→③，显式管理 inference state
│   ├── memory_bank.{h,cpp}       // ★ 跨帧记忆管理
│   │                              //   v1：连续大块 buffer（对齐 4KB）
│   │                              //   接口预留：window-major 布局、per-window 选择 id 列表、
│   │                              //   pin/驱逐（Block Pool / Block Table / Selection Table 语义）
│   ├── image_preprocess.{h,cpp}  // resize 1024 + normalize + HWC→CHW（NEON）
│   └── profiler.{h,cpp}          // ★ 耗时 + 内存双维度打点（见 §7.5），输出到 hilog/CSV
└── types / napi_glue（ArkTS 交互：start/pause、当前 FPS 与耗时、mask bitmap）
```

- **memory_bank 是研究核心**：v1 虽然用普通连续 buffer，但读写一律按 window 粒度（window id → 偏移），选择逻辑（哪些 window 参与 attention）与存储布局解耦——这就是后续 Block Pool 方案的落点，不许把 token 级 gather 写死在流程里。
- UI 极简：一个运行/暂停按钮 + FPS + 四阶段耗时表（Text 组件）+ mask 显示区。不需要任何美观设计。
- 输入：第一版**不接相机**。把测试视频在电脑上抽帧成 JPG 序列打进 `rawfile`，app 内循环读帧跑推理。

## 7. 验收标准（Definition of Done）

1. Mate 80 真机上：给定 20 帧图片序列 + 第 1 帧框选 prompt，逐帧输出 mask，叠加显示正确（与 PC 上 PyTorch 输出肉眼一致）；
2. §7.5 的 profiling 数据表完整产出（≥60 帧，时间 + 内存双维度），汇总报告可读、可复现；
3. 4 个 `.ms` 全部转成功，算子支持度报告无红色项（有绕行方案也可接受）；
4. 工程结构符合 §6，`memory_bank` 接口具备 window 粒度读写能力。

## 7.5 Profiling 要求（导师点名的交付物，硬指标）

profiler 模块必须同时采集**时间**和**内存**两个维度，输出为一张逐帧表格（hilog + 导出 CSV）：

| 字段 | 含义 | 采集方式 |
|---|---|---|
| `frame_id` | 帧序号 | 计数器 |
| `t_pre / t_enc / t_matt / t_dec / t_memenc` | 五阶段耗时（ms） | `std::chrono`，见 §6 |
| `rss_mb` | 进程 RSS（MB） | 每 10 帧读一次 `/proc/self/status` 的 VmRSS |
| `bank_mb` | memory bank 当前占用（MB） | memory_bank 模块自报 |
| `kv_bytes_per_frame` | 每帧新增 K/V 字节数 | memory_bank 模块自报（用于容量账：8×8 window × 64 维 × fp16，一帧 ≈1MB，与理论值核对） |

要求：

1. 连续跑 ≥ 60 帧不崩溃，`rss_mb` 曲线无持续上涨（排查泄漏）；
2. 60 帧结束时输出汇总：各阶段总耗时占比、平均/峰值帧耗时、bank 峰值占用；
3. 用 DevEco Profiler / SmartPerf 对跑一次整体曲线，与我们自采数据交叉验证（偏差 < 10%）；
4. 这张表就是后续「结构化内存改造」的对照基线——**数据必须可复现**（同输入同配置重跑两次，耗时波动 < 5%）。

## 8. 已知坑与红线

- ❌ 本阶段不上 NPU/NNRT（§2 已说明原因）；不追求实时帧率。
- ❌ 不要试图修改系统/获取 root；只用公开 API。
- ⚠️ converter_lite 版本与 MindSpore Lite runtime 版本保持一致；转换与推理用同一版本。
- ⚠️ SAM2 的 inference state 张量较多（当前帧 K/V、上一帧 K/V、mask features、obj ptr 等），拆图时以官方 `SAM2VideoPredictor` 代码为准核对，漏一个状态就是 bug。
- ⚠️ 1024×1024 输入在 CPU 上很慢属正常；若内存吃紧，预处理输出可先降到 512 验证流程（最终对齐 1024 指标时再改回）。

## 9. 里程碑建议

| 里程碑 | 内容 | 预计 |
|---|---|---|
| M1 | PC 侧：单帧前向跑通 + 4 个 ONNX 导出 + 对拍通过 | 1–2 天 |
| M2 | 4 个 .ms 转换成功 + 算子支持度报告 | 0.5 天 |
| M3 | 手机工程跑通 image-only 单帧分割 | 1 天 |
| M4 | 视频帧序列流式推理 + 双维度 profiling（§7.5）+ 验收 1–4 | 1–2 天 |

## 10. 下一步（你收到本简报后）

先复述你对任务的理解 + 列出你发现的风险点，然后给一份 M1 的详细执行计划（需要我确认的事项清单）。确认后开工。

---

## 11. 进展纪要（2026-11-14 更新：M1–M3 完成，M4 进行中）

> 详细过程数据见 `pc/WORKLOG.md`；设备对拍报告在 `pc/device_results/`。

### 11.1 实际技术路线（与 §4–§6 的偏差及原因）

- **拆图**：不是 4 个 .ms，而是 **21 个**：image_encoder ×1、memattn ×16（按记忆 token 数 N 静态拆变体 k01~k15+steady）、memenc ×2（cond 帧 binarize / track 帧 sigmoid）、samheads ×2（cond 含 prompt 路径 / track），另有 7 个烘焙常量 .bin（maskmem_pos_enc、tpos_enc、proj 权重等）。全部 NCHW 转换，仅 samheads_cond 用默认（NHWC I/O）转换。
- **runtime**：用 HarmonyOS **系统 NDK 自带 `libmindspore_lite_ndk.so`**（OH_AI_* C API），未走 §6 的自带 .so 方案——系统内置免去打包 100MB+ 库，且版本与系统对齐。
- **验证架构**：PC 侧 HTTP 增量同步（size+md5）把模型+golden 推到 app 沙箱，native 对拍 harness 逐例跑 .ms 与 golden 比（atol=rtol=1e-4），报告回传 PC。三个入口：冒烟 / 71 例独立对拍 / 18 帧全流水线。

### 11.2 精度结论（验收 §7.3 已达成）

- **71 例独立对拍（同输入逐图）**：全部数值正确。58 例 ≤1e-4；13 例超门限但 **cos=1.0000000、scale=1.0000**（memattn k06+ 长序列注意力 fp32 累积差 1.4e-4~2.2e-4、samheads_cond mask logits 2.9e-4），属固有精度差，非计算错误。
- **18 帧端到端流水线（端侧 C++ 胶水）**：全程无发散，ious 排序与 golden 一致、mask 选择正确。残留 1e-3 量级漂移 = 官方 **bf16 bank 存储**的舍入边界效应（bank 内 maskmem_features 按 bf16 存，1 ulp≈1.6e-2）经注意力放大，属设计内表征漂移。

### 11.3 关键根因记录（复排查用）

1. **samheads_cond 全错（cos≈0.89）**：`point_labels` 在图里是 **int32**，导出脚本按 float32 写字节 → 设备读成 1065353216。教训：harness 按字节 memcpy，dtype 必须以 ONNX 输入声明为准。（此前误诊为 NCHW 布局问题）
2. **memenc pix_feat 来源**：所有帧都是 **encoder 的 fpn2**，不是 memattn 输出（golden 逐位证实）。接错会在 3 帧内误差爆炸到 O(4)。
3. **官方仓库 fork 帧 11+ bug**：`propagate_in_video` line 767 `if frame_idx > 10:` 内推理在 `if False:` 块里 → 11 帧后静默复用第 10 帧输出。已打补丁重采 golden。
4. cond 帧 backbone = fpn2 + no_mem_embed 广播；bank 规则（cond 在前 tpos[6]、最近 6 非 cond 帧 maskmem、最近 15 帧 ptr 新→旧、sine_pe cat([sin,cos]) 非交错、bf16 round-to-nearest-even）全部 PC 干跑 17/17 逐位验证后才写 C++。

### 11.4 真机 profiling 基线（时间维度，4 线程 fp32，ms/run）

| 图 | avg | min | max | 备注 |
|---|---|---|---|---|
| image_encoder | 3743 | 3664 | 4417 | 每帧一次 |
| memattn_k01→k07 | 2130→7273 | — | — | 随 N 近似线性 |
| memattn_k08~steady | ~7070 | 7029 | 7122 | 平台期 |
| samheads_cond | 184 | — | — | 仅首帧 |
| samheads_track | 134 | 80 | 230 | |
| memenc_binarize / sigmoid | 300 / 209 | — | — | |
| **track 帧端到端** | **~10.8 s** | — | — | **memattn 占 ~66%** |

### 11.5 距 §7 验收还差（M4 剩余）

- [ ] mask 叠加显示 UI（当前只有对拍 harness，无画面）
- [ ] ≥60 帧连续运行 + 内存维度采集（rss_mb / bank_mb / kv_bytes_per_frame，§7.5）
- [ ] SmartPerf / DevEco Profiler 交叉验证（偏差 <10%）
- [ ] memory_bank 模块化为 window 粒度接口（当前 bank 逻辑在 RunPipeline 内联，需抽成 §6 要求的独立模块）
- [ ] 预处理 NEON 化（image_preprocess，当前用 golden 输入绕过）
