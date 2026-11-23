# Efficient-SAM2 端侧部署 — 工作日志

> 过程性数据记录：环境、版本、坑、决策依据。随进度持续更新。

## 环境（PC 侧）

| 项 | 值 |
|---|---|
| GPU | RTX 5070 Ti Laptop（sm_120，Blackwell） |
| 驱动 | 592.15 Game Ready（可升级 621.14，2026-11-04 发布） |
| Python | 3.12.16（venv: `pc/.venv`） |
| PyTorch | 2.11.0+cu128（**必须 cu128**：cu124 最高只支持 sm_90，5070 Ti 跑不了） |
| torchvision | 0.26.0+cu128 |
| SAM2 包 | Efficient-SAM2 fork（jingjing0419，main 分支 zip，2026-11-12 拉取）editable 安装 |
| 权重 | `pc/checkpoints/sam2.1_hiera_tiny.pt`（156,008,466 B，来源 hf-mirror/facebook/sam2.1-hiera-tiny） |

## 网络环境备忘

- GitHub 直连 git clone 被重置 → 用 codeload.github.com zip 直连成功
- dl.fbaipublicfiles.com SSL 失败 → hf-mirror.com 可用
- download.pytorch.org 主域名**不支持 Range 断点续传**；download-r2.pytorch.org **支持**（分段并行下载方案）
- PyPI 官方源慢；阿里云 pypi 镜像可用（小包装依赖快）
- wheel 完整性：分段下载后必须 SHA256 校验（曾有一次因残留 curl 进程双写同一文件导致损坏）

## Fork（Efficient-SAM2）与官方 SAM2 的差异点

1. **必须调 `predictor.init_memory_info(enable_MeP_info=...)`**，否则 track_step 报 `enable_MeP_info` AttributeError。初始化 `mem_info` 字典（window_sizes、sel_win_ids、mem_masks、obj_scores 等），挂到 `image_encoder.trunk.mem_info`。基线 = `enable_MeP_info=False`。
2. **必须外部初始化打点字段**：`predictor.time_log = {}` + `image_encoder/memory_attention/memory_encoder/sam_mask_decoder` 各自的 `FW_time_log = []`（参考 tools/vos_inference.py:150-154）。`time_log` 逐帧记录 IE/Mem_attn/MD/Mem_E 四段——与我们要的拆图边界一致。
3. CUDA 后处理扩展 `sam2._C` 未编译（SAM2_BUILD_CUDA=0，Windows 无 nvcc），仅影响 fill_holes 后处理，主结果不受影响。
4. 代码里存在多个 predictor 变体：sam2_video_predictor.py（主）、`*_with_bypass*`、`*_mem_filter*`、`*_stg`——基线用主文件。

## M1 验证记录

- [x] GPU matmul 冒烟：torch 2.11.0+cu128，device=RTX 5070 Ti Laptop，capability (12,0)
- [x] 单帧前向：truck.jpg + box [500,382,1100,720] → mask 67,735 px（truck 车斗侧面，合理），overlay: `pc/outputs/single_frame_overlay.png`
- [x] 3 帧传播探针（`pc/scripts/probe_shapes.py`）：全部状态张量形状/dtype 实测记录 → `pc/docs/inference_state_inventory.md`
- [ ] 4 图 ONNX 导出
- [ ] onnxruntime 对拍

## 拆图要点（详见 inventory 文档）

- 基线必须显式 `predictor.Mem_Frame_Prune = False`（该属性不在 __init__，由外部 tools 设置，frame≥1 传播时会访问）
- 条件帧不过 memory attention（directly_add_no_mem_embed=True）
- 条件帧 box prompt → 单 mask 输出（2pt > multimask_max_pt_num=1）；跟踪帧 0pt → 3 mask + argmax IoU
- bank 容量账：64×64×64/帧 = 1.0MB fp32 / 0.5MB bf16
- 待决策 D1（静态 shape）/ D2（bank dtype）/ D3（fill_holes）/ D4（mask prompt 路径）

## 待办 / 风险

- NVML 仍坏（nvidia-smi 不可用）；**不影响 torch CUDA**。修复路径：NVIDIA App 升级 621.14（清洁安装，需用户操作）
- nvidia-app MCP 已配置到用户级 `home/mcp.json`，可查询驱动状态/应用列表
- GPU 上默认 bf16 autocast 路径；ONNX 导出必须 fp32（brief §5）

## 2026-11-12 对拍收尾（43/43 PASS）

### 修复的三个对拍问题

1. **image_encoder fpn0/fpn1 口径错误**：`SAM2Base.forward_image`（sam2_base.py:765）在裸 encoder 输出之上还会过 `sam_mask_decoder.conv_s0/conv_s1`（256→32/64 通道），这才是 samheads 实际消费的高分特征。ONNX wrapper 最初只导出裸 encoder 输出（fpn0=[1,256,256,256]），与 golden（[1,32,256,256]）不符。修复：`ImageEncoderW` 内补 conv_s0/conv_s1，重新导出。
2. **memenc_binarize 漏乘 scale/bias**：`_encode_new_memory` 对 binarize 路径同样施加 `mask*20-10`（即 {0,1}→{-10,+10}），wrapper 漏掉导致 max|Δ|=2.03。修复后 3.81e-06。
3. **memattn 输出 shape 口径**：ONNX 输出 BCHW [1,256,64,64]，golden 记的是原始 [4096,1,256]。修 capture 端，记录 reshape 后的 BCHW。
4. **TF32 污染 golden**：capture_golden.py 开头补 `cudnn.allow_tf32=False` + `cuda.matmul.allow_tf32=False`，重采 18 帧。
5. capture 补记 `high_res_multimasks`；parity_check 修 shape-mismatch/缺 key 的判定逻辑，增加 max_rel 输出。

### 对拍结果（outputs/parity_report.txt）

- 43/43 组在 atol=rtol=1e-4 内；全局最大误差 5.29e-05（memattn_k10 / pix_feat_with_mem）
- image_encoder 11 组：≤1.34e-05；memattn k01-k10 10 组：1.10e-05~5.29e-05（随记忆帧数缓升）
- memenc 11 组：≤4.12e-05；samheads 11 组：≤2.10e-05
- 命令：`python scripts/parity_check.py > outputs/parity_report.txt`

M1（PC 侧导出 + 数值验证）完成。下一步 M2：MindSpore Lite converter_lite 转 .ms + 算子支持度报告。

## 2026-11-12 M2 起步：converter 环境与安全策略坑

- 版本决策：runtime 是随 HAP 打包的（简报 L71），converter 与 runtime 同版即可 → 选官网最新稳定版 **MindSpore Lite 2.11.0**
- 官网自 2.0 起**不再发布 ohos 独立包**（最后的 ohos 包是 2.0.0a0 aarch32/Hi3516）；HarmonyOS NEXT 上经 ohpm `@mindspore/lite` 或自集成 .so，M3 再定
- Windows 工具包已下载解压（`pc/tools/mindspore-lite-2.11.0-win-x64`），但 `converter_lite.exe` **未签名**，被系统 Smart App Control + UMCI 策略拦截（exe 禁运行，DLL 也 WinError 4551）；Unblock-File 无效
- 用户决策（2026-11-12）：走 WSL2 方案，不动 Smart App Control
- Linux 版 2.11.0 已预下载：`pc/tools/mindspore-lite-2.11.0-linux-x64.tar.gz`（66MB，待 WSL 就绪后解压使用）

## 2026-11-12~13 M2 转换：21/21 成功 + 算子支持度报告

### 工具链
- MindSpore Lite **2.11.0**（官网最新稳定版；runtime 随 HAP 打包，converter 同版即可）
- Windows 版 converter_lite.exe 未签名 → Smart App Control + UMCI 拦截（exe + DLL 都禁）→ 用户决策走 **WSL2 Ubuntu + Linux 版工具链**
- WSL 内 LD_LIBRARY_PATH 需含 `tools/converter/lib`、`runtime/lib`、`runtime/third_party/glog`

### 四类问题与修法（详见 docs/mslite_support_report.md）
1. image_encoder 的 ONNX `If`（bicubic 分支）→ pos embed 预计算烘焙常量（export_onnx.py patch）
2. 符号形状推断失败 → MulFusion FindBackendKernel nullptr → onnxsim 常量折叠
3. samheads 单图限制：ScatterND（原地索引赋值→广播除法）、NNACL Where 广播 ret 137（掩码算术化）、Flatten(axis=rank)（→Reshape）、Dropout/Identity（后处理剥除）；cond 的 no_obj_ptr 组合尾切到 C++ 胶水（no_obj_ptr.npy 已导出）
4. Windows 策略拦截 → WSL2

### 关键文件
- `scripts/prepare_mslite.py`：cond（切尾+sim+fix）/track（sim+fix）后处理流水线
- `scripts/strip_dropout.py`：Dropout/Identity/退化 Flatten 修复
- `scripts/cut_tail_cond.py`：cond 切尾 + no_obj_ptr.npy 导出
- `scripts/parity_check_mslite.py`：变体对 golden 对拍（11/11 PASS，≤2.1e-05）
- `outputs/ms/`：21 个 .ms + no_obj_ptr.npy + convert_log.txt + benchmark_log.txt
- `docs/mslite_support_report.md`：算子支持度报告（45 种算子并集全支持）

### 端侧胶水层待办（M3）
1. cond 帧 obj_ptr 组合（λ·raw+(1−λ)·no_obj_ptr）
2. cond 帧 masks 直接用 multimasks
3. track 帧 argmax(ious) 三选一

### benchmark 全绿（2026-11-13，x86 CPU 4线程随机输入）
- 21/21 OK；image_encoder 1058ms，memattn k01→steady 626→2241ms（k07 后饱和），memenc ~44ms，samheads ~24ms
- 稳态单帧 ≈3.4s（x86）；memattn 28K token 注意力是端侧最大瓶颈，M3 重点

## 2026-11-13 M3：设备端集成与 NCHW 布局根因定位（冒烟全绿）

### 设备与工具链事实

- 设备：VYG-AL00（Mate 80），HarmonyOS 7.0.0.111，API 26，arm64，已解锁，USB 连接
- runtime 路线：**系统 NDK 自带 `libmindspore_lite_ndk.so`**（头文件在 SDK sysroot/usr/include/mindspore/），零集成成本，CMake 直接链接
- 构建：`DEVECO_SDK_HOME=D:\DevEco Studio\sdk` + jbr/bin 入 PATH + hvigorw assembleHap；签名自动生效
- hdc：`MSYS2_ARG_CONV_EXCL='*'` 必须设置，否则 /data/... 被 git-bash 转成 Windows 路径
- 数据传输：**HTTP 同步**（hdc file send 进不了应用沙箱）：PC 跑 `pc/scripts/sync_server.py 8710`（GET 发文件 + PUT /upload 收结果到 `pc/device_results/`）；app 冷启动自动同步+冒烟；UI 第二个按钮触发 43 例全量（可用 uitest uiInput click 640 1077 点）
- app 沙箱 filesDir = `/data/storage/el2/base/haps/entry/files`，native POSIX 可直接用（勿再翻译成 /data/app/...，那条路是错的）

### 大坑 1：CRLF 污染 push_list（曾误判为沙箱权限问题）

`make_push_list.py` 曾用 Windows 文本模式写 push_list.txt → CRLF → `\r` 混进设备端文件名 → 表现为"同步成功但 fopen ENOENT/文件神秘消失"。修复：`open(..., newline='\n')` + app 侧 `replace(/\r/g,'')` 双保险。**之前对沙箱挂载/权限的所有排查结论都是这个 bug 的烟幕。**

### 大坑 2（核心根因）：converter 默认 NHWC 导出 vs harness NCHW 喂数

- 现象：memattn（无 4D I/O）设备端精确通过（2.3e-05），encoder 全挂（fpn cos 0.26~0.43），pos*（烘焙常量输出）精确通过 → I/O 管道没问题，错在计算
- 定位法（模型二分）：tinyconv（3→8 通道 3x3 卷积）cos=0.036；enc_cut_conv（仅 patch embed）cos=0.759；enc_cut_embed/blk0 也挂 → 当时误判"系统 runtime Conv kernel 坏"
- **真相**：MindSpore Lite converter 默认把 4D 输入模型导成 **NHWC 数据排布**（.ms 内输入 shape 已是 [1,8,8,3]，只有 post_perm 没有 pre_perm）；harness 按 ONNX 声明的 NCHW 喂数据，元素总数相同不报错，静默算出垃圾
- **修复**：全部模型加 `--inputDataFormat=NCHW --outputDataFormat=NCHW` 重转（converter 自动插入 pre/post permute）→ tinyconv 2.4e-07、enc_cut_conv 8.9e-07、encoder 全输出 ≤3.4e-05 cos=1.0、enc_cut_blk0 8.8e-07，全绿
- 旧 NHWC 版 .ms 备份在 `pc/outputs/ms_nhwc_default/`

### memenc 特例：输出被常量折叠导致 outputDataFormat=NCHW 崩溃

- `maskmem_pos_enc` = Cast(Transpose(position_encoding))，不依赖输入 → 被常量折叠成 parameter → converter 的 specify_graph_output_format "cast node to cnode failed"
- 验证：11 组 golden 的 pos_enc **逐位相同** → 烘焙为常量 `pc/outputs/ms/maskmem_pos_enc.bin`（[1,64,64,64] fp32，+ .npy 备份）
- ONNX 裁成单输出 maskmem_features（`onnx/memenc_*_fonly.onnx`）→ 转换成功；device_vectors 11 个 memenc 用例同步删除 pos_enc 行
- 流水线胶水：memattn 的 memory_pos_enc 输入由 C++ 从烘焙常量加载，逐帧复用

### 其他坑

- app 重活必须在 taskpool 跑（UI 线程 4s+ napi 调用会 APP_INPUT_BLOCK 被杀）；本 SDK @Concurrent 只允许 import 符号+局部变量（模块级函数/const 全不行）
- 设备模型文件用 .dat 后缀（早期怀疑 .ms 被系统删，实为 CRLF 锅，命名沿用至今）
- 冒烟结果判读：按 smoke.txt mtime 判断新鲜度，连续逐字节相同=没更新
- WSL 无 pip/sudo/gcc → x86 侧 .ms 数值验证走不通，数值验证只能在设备上做
- enc_cut_embed 探针仍 FAIL（cos=0.315）但 enc_cut_blk0 PASS → 探针自身切割口径问题，真实模型全绿，不再追

### 冒烟最终状态（2026-11-13 19:25）

| 用例 | 结果 | maxdiff | 耗时 |
|---|---|---|---|
| image_encoder（6 输出） | OK | 3.35e-05 | 3995ms |
| memattn_k01 | OK | 2.29e-05 | 2198ms |
| tinyconv | OK | 2.4e-07 | 0.7ms |
| enc_cut_conv / blk0 | OK | 8.9e-07 / 8.8e-07 | 112 / 299ms |

下一步：43 例全量对拍（5.8GB 全量同步 + runAllCases）→ C++ 全流水线骨架 → 18 帧端侧对拍 → profiling 基线表。

### 43→71 例全量对拍（19:55-23:00 进展）

- 首轮 43 例：27 OK / 16 ERR。encoder 11/11、memenc 11/11 全绿；memattn k06-k10 超容差（见下）；samheads 11 例 ModelBuild status=-1
- **samheads 加载失败根因**：我批量重转时把 M2 已废弃的未修复版 samheads_cond/track.onnx 覆盖了正式 .ms——正式源是 `*_fix.onnx`（onnxsim 常量折叠修 MulFusion FindBackendKernel nullptr）。用 _fix 重转后 x86+设备均通过
- **fork 帧 11+ 分支 bug**：`propagate_in_video` line 767 `if frame_idx > 10:` 内部的推理调用在 `if False:` 块里 → 帧 11-17 静默复用第 10 帧输出。这是 43 例只有 11 帧的原因。修复：禁用该分支（改 `if False:`），重采 golden 得 **71 例**（18 encoder + 17 memattn + 18 memenc + 18 samheads），前 43 例与旧 golden 逐位一致
- **samheads_cond 特例**：NCHW 转换后 cond 数值错（prompt 路径，track 无点输入不受影响）；回退默认（NHWC I/O）转换 + 用例数据 NHWC 排布。注意：切尾后模型无 low/high_res_masks 输出（cond 单 mask，multimasks 即 masks）
- **memattn k06+ 容差**：maxdiff 1.4e-4~2.2e-4 超 1e-4 门限，但 cos=1.0000000，误差随记忆 token 数单调增长（2.3e-5@k01 → 2.2e-4@k13）→ 设备 CPU kernel 长序列注意力的固有 fp32 累积差，非计算错误。待写基线表时单独标注口径
- **app/harness 修复**：RunAllCases OK 判定前缀 bug（`r=="OK"` → `rfind("OK",0)==0`）；report.txt 回传；同步增量化为 size+md5 双一致（曾因"内容变 size 不变"漏同步 samheads_001 用例）

### 胶水层 PC 侧干跑验证（glue_dryrun.py）—— 17/17 逐位通过

- cond 帧：`samheads 输入 backbone = fpn2 + no_mem_embed`（逐位一致）
- bank 规则坐实：maskmem = 条件帧(tpos[6]) + 最近 6 帧(tpos[(k-p)-1])；ptr = 条件帧(pos=k) + 最近 15 非条件帧(pos=t_diff，新→旧)；ptr [256] 拆 4×64 token；obj_pos = tpos_proj(sine_pe(pos/15,256)) repeat_interleave(4)
- sine_pe 精确口径：`dim_t=10000^(2*(i//2)/128)`，`cat([sin,cos])`（非交错）
- **bank 内 maskmem_features 按官方口径 bf16 存储**（不 round 会差 1.5e-2）
- 常量已导出：`const_maskmem_tpos_enc/no_mem_embed/no_mem_pos_enc/obj_ptr_tpos_proj_w/b`（.npy+.bin）
- 干跑结果：d_mem=0.00e+00（逐位），d_pos≤4.8e-07，17 帧全过 → C++ 胶水有了经过验证的参照实现

### samheads_cond 设备端修复定案（2026-11-13 晚）

- **真根因**：`point_labels` 在 ONNX/.ms 中是 **int32**，但 golden npz 里存的是 float32 值，导出脚本原样 tofile → 设备端把 `0x3F800000`（1.0f）当 int32 读 = 1065353216，prompt 标签全乱。之前"NCHW 转换算错 prompt 路径"是误诊，NCHW/NHWC 都栽在同一 dtype bug 上
- **证据**：PC 侧用 ONNX + NHWC 转回 NCHW 的数据复算 golden，5 个输出全部 cos=1.000000 / maxdiff ≤1.9e-05（check_cond_vectors.py）；设备端修复前 maxdiff=21.8/cos=0.89，修复后 cos=1.000000、scale=1.0000
- **修复**：export_device_vectors.py 对 `*point_labels` 强制 `astype(np.int32)`；重导用例 + 重生成 push_list（642 行）+ 增量同步（34 文件）+ 全量对拍
- **结果**：71 例 = 58 OK + 13 FAIL，13 个 FAIL 全部是 cos=1.0000000/scale=1.0000 的纯精度差：
  - memattn k06~steady 12 例：1.4e-4~2.2e-4，随记忆 token 数单调增（长序列注意力 fp32 累积差，前面已定论）
  - samheads_cond 1 例：mask logits 2.86e-4（1024² 上采样卷积链累积），ious/obj_ptr/object_score_logits 均 ≤1.7e-5
  - 口径：门限仍 1e-4 不改；基线表中这 13 例单独标注"精度固有差，非计算错误"
- **教训**：harness 输入 memcpy 是按字节的，dtype 全靠 case.txt 声明对齐模型真实 dtype；导出侧必须以 ONNX 输入 dtype 为准

### C++ 全流水线（18 帧端到端）—— 跑通 + 基线（2026-11-14 凌晨）

- **实现**：`RunPipeline`（mslite_runner.cpp）+ napi `runPipeline` + 第三个按钮"全流水线 18 帧"。逐帧 encoder→(memattn)→samheads→memenc，bank 胶水全部 C++ 实现（bf16 round / tok64 / sine_pe / tpos_proj / ptr 窗口规则照搬 glue_dryrun.py），逐图对拍 golden + 逐图计时，报告 `pipeline_report.txt`
- **两个实现 bug 及修复**：
  1. caseDir 的 `char b[64]` 截断（vectorDir 47+graph 路径共 65 字符）→ `image_encoder_000` 变成 `image_encoder_0`，ENOENT。改 128
  2. **memenc 的 pix_feat 来源**：我错用了 memattn 输出（pix_feat_with_mem），golden 证明所有帧都是 **encoder 的 fpn2**（memenc_006.in_pix_feat vs image_encoder_003.out_fpn2 maxdiff=0.0）。修复前误差 3 帧就爆炸到 O(4)，修复后全链路稳定
- **端到端误差画像**（修复后）：enc ~3e-5 OK；memattn 输入 mem 因 **bf16 bank 存储**（官方设计）有 1-ulp(≈1.6e-2) 稀疏差 → memattn 输出 1.2e-3~3.9e-3；track 1.6e-3~7.5e-3（ious 排序与 golden 一致、m 选择正确）；memenc 2.7e-4~2.1e-3；**18 帧无发散**。这是反馈流水线的固有表征漂移（bf16 舍入边界 + fp32 噪声经注意力放大），非计算错误——单图精度以 71 例独立对拍为准（同输入下全绿）
- **ui 操作坑**：`hdc shell ls` 按字典序，`layout_7*` 排在 `layout_19*` 后 → tail 拿到旧文件误判 UI。必须 `ls -t` 或 dumpLayout 返回的精确文件名
- **真机 profiling 基线**（4 线程，fp32，ms/run；n=18 帧流水线实测）：

| 图 | avg | min | max |
|---|---|---|---|
| image_encoder | 3743 | 3664 | 4417 |
| memattn_k01→k07 | 2130→7273 | （随 N 线性到 k07 饱和） | |
| memattn_k08~steady | ~7030~7122 | 平台期 | |
| samheads_cond | 184 | — | — |
| samheads_track | 134 | 80 | 230 |
| memenc_binarize | 300 | — | — |
| memenc_sigmoid | 209 | 191 | 292 |

  - 单帧端到端：首帧 ~4.9s；track 帧 ~10.8s（k07+ 平台期，memattn 占 66%）
  - memattn k01→k07 近似线性（2.1s→7.3s），k08 起进入平台 ~7.1s（kv 计算量饱和）

## 2026-11-16 NPU（NNRT）可行性实验

### 背景与改动
- 岁弦要求测 NPU。app 新增 device 参数（cpu/nnrt），UI 加「全部对拍（NPU）」「全流水线 18 帧（NPU）」「NPU 探针」三个入口；报告头部记录 device 与 NNRT 设备枚举。
- hilog 对第三方 native 库的日志全打码（<private>），`param set hilog.private false` 无效；诊断只能靠自建探针把结果写进报告文件。

### 探测结论（全部实测）
- 设备枚举：`nnrt_devices n=2: [NPU_ohos.boot.hardware.kirin9020_v2_0] [HIAI_F]`（麒麟 9020 NPU 在 NNRT 可见）。
- KIRIN_NPU device type 在 HarmonyOS 上官方明确不支持，只能走 NNRT。
- **模型级**：tinyconv、memenc_sigmoid、enc_cut_conv、enc_cut_embed 构建成功（tinyconv 推理 2.6~6.2ms，误差 1.4e-3，fp16 特征）；image_encoder、memattn_k01、samheads_cond、enc_cut_blk0（单个 transformer block）全部 BUILD-FAIL status=-1。
- fp16 开关、频率档、provider/device 指定、NHWC/NCHW、转换端 fp16、optimizeTransformer：对结果无影响。
- 形状胶水假设被否：fold_static.py 把 blk0 从 167 算子折到 30（ORT 实测 shape 传播，折叠后与 golden 逐位一致），转换成功但设备上仍 BUILD-FAIL。
- **算子级**（单算子微型模型逐一探测）：MatMul(2D/4D)、Reshape、Conv 支持；**LayerNormalization、Softmax、Transpose、Split 全部 BUILD-FAIL**。
- 关键行为：context 里同时加了 CPU 兜底设备，但 MindSpore Lite 2.11 NDK 对 NNRT 不支持的算子**不做 CPU 回落，整个模型直接构建失败**。

### 结论
经 NNRT 路径，麒麟 9020 NPU 无法承载 EfficientSAM2 的 transformer 计算图（缺 LayerNorm/Softmax/Transpose/Split 支持，且无混合执行回落）；纯 CNN 子图（如 memenc）可上 NPU。瓶颈图 memattn 恰好是 transformer，NPU 路被堵死。

## 2026-11-22 GPU 路径实测（导师要求）

### PC GPU（RTX 5070 Ti Laptop，CUDA）
- onnxruntime-gpu 1.32 要求 CUDA 13，本机 torch 是 cu128（CUDA 12.8），CUDA 提供器静默加载失败退化 CPU（首次 71 例跑在 CPU 上，作废）。
- 换 onnxruntime-gpu 1.22.0（CUDA 12 配套），需把 `.venv/Lib/site-packages/torch/lib`（含 cublasLt64_12.dll、cudnn64_9.dll）加进 PATH 才能加载 CUDA 提供器；os.add_dll_directory 对 ORT 的 LoadLibraryEx(ALTERED_SEARCH_PATH) 无效。
- `pc/scripts/gpu_bench.py`：71 例同输入、预热 3 计 10 取中位数 → `pc/outputs/gpu_bench.json`。
- samheads_001（cond）输入 golden 是 NHWC、ONNX 是 NCHW，转置后补测成功（6.0ms）。
- 结果：enc 46.7ms / memattn 稳态 50.2ms / memenc 2.7ms / samheads 5.1ms；整机约 105ms/帧（~9.5fps）。memattn 在 GPU 上仍线性增长（k01 15.8ms → 稳态 50.2ms，约 1.5ms/千条）。
- 证据链（GPU 真在跑）：PROVIDERS=CUDAExecutionProvider；60s 持续负载 1238 次迭代 avg 48.5ms；torch 独立验证 8192³ matmul 9.9 TFLOPS + 776MB 显存。
- 注意：本机 NVML 损坏（nvidia-smi "Unknown Error"），NVIDIA GPU 活动面板看不到进程是监控栈问题，不是 GPU 没工作。

### 手机 GPU（麒麟 9020 Mali）
- SDK 头文件 types.h 有 OH_AI_DEVICETYPE_GPU 枚举；mslite_runner.cpp 加 "gpu" 设备、Index.ets 加「全部对拍（GPU）」按钮。
- 实测 71 例（含纯卷积图）全部 ModelBuildFromFile status=-2：系统 libmindspore_lite_ndk.so 未编译 GPU 后端，接口保留实现缺失。
- 结论：手机端三条加速路径封盘——GPU 无后端、NPU 缺 Transformer 算子（见 11-16）、只剩 CPU + 算法侧改造。
- 报告已更新（7.6 节 + 图 6 + 8.4 边界 + 附录 B）。
- 插曲：Windows Smart App Control 突然拦截 BiSheng clang++（之前能用），用户将 SAC 从"打开"改为"关闭"后构建恢复。
