# P3.1 FP32 FlashAttention C0 受控性能复核与瓶颈诊断

## 结论

- `dynamic_topk_f007_l0`：Baseline SDPA GPU P50 **1880.712448 ms**，C0 Flash **2898.465408 ms**，Flash 相对变化 **+54.115%**。
- `dynamic_mtp_f007_l1`：Baseline SDPA GPU P50 **3087.266048 ms**，C0 Flash **4619.763712 ms**，Flash 相对变化 **+49.639%**。

两个 Case 的三轮 P50 均显示 C0 较慢，负面现象具有跨轮重复性；按任务书停止，不扩展 24 Case。

本结果只覆盖固定 Replay 的 SDPA 算子，不包括 Selection、QKV Projection、RoPE、FFN、最近帧 Score 统计或完整视频闭环。GPU Timestamp、Host Encode、Submit/Wait 是不同口径，不能相加。

## 实验控制与来源

- 两组 `model.param` 各有且仅有 1 行差异：SDPA `19=0` 与 `19=1`；输入、权重、参考输出和布局文件逐字节一致。
- 原始非融合 SDPA 从完整 Score 分配到返回的源码尾部与历史实现逐行一致；Flash 只通过显式实验参数进入 C0。
- SAM2.1 Hiera Tiny checkpoint SHA-256：`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`。P0 使用 `build_sam2_video_predictor`、`build_WB_model`，`disable_WB=True` 仅关闭编码器 Window Bypass，动态 Memory Attention 剪枝保持启用。
- 24 个动态 Replay 来源于 Top-K/MTP × Frame 7/12/17 × Layer 0–3；本轮严格只选 Top-K F7 L0 与 MTP F7 L1。
- FP32、单 Head、Nq=4096、D=256、Scale=0.0625；C0 固定 Bq=4、Bkv=32、Bd=32、local size 256、非 Cooperative Matrix。
- 每轮 ABBA；每个 run 为 3 Warmup + 10 Measured + 1 独立 Correctness。每个 Variant 每轮 20 个 measured，三轮 60 个；正式计时没有诊断读回。

## 性能原始结果

| Case | Variant | N | GPU P50 (ms) | GPU P90 (ms) | GPU Mean (ms) | GPU Std (ms) | Encode P50 (ms) | Submit/Wait P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dynamic_topk_f007_l0 | baseline | 60 | 1880.712448 | 1900.819366 | 1876.998413 | 20.976869 | 0.423203 | 1882.790937 |
| dynamic_topk_f007_l0 | flash | 60 | 2898.465408 | 2924.863642 | 2902.124553 | 21.567203 | 0.235547 | 2900.067812 |
| dynamic_mtp_f007_l1 | baseline | 60 | 3087.266048 | 3119.534234 | 3075.551620 | 53.928269 | 0.425312 | 3089.603203 |
| dynamic_mtp_f007_l1 | flash | 60 | 4619.763712 | 4651.038157 | 4619.773449 | 34.042899 | 0.236484 | 4621.455000 |

### 跨轮 GPU P50（ms）

| Case | Variant | Round 1 | Round 2 | Round 3 | Dispatch | 外部 Vulkan Barrier |
|---|---|---:|---:|---:|---:|---:|
| dynamic_topk_f007_l0 | baseline | 1880.712448 | 1881.937664 | 1874.341312 | [6.0] | [16.0] |
| dynamic_topk_f007_l0 | flash | 2900.559360 | 2899.872128 | 2893.036544 | [1.0] | [5.0] |
| dynamic_mtp_f007_l1 | baseline | 3080.924800 | 3089.750784 | 3095.123840 | [6.0] | [16.0] |
| dynamic_mtp_f007_l1 | flash | 4621.289728 | 4619.763712 | 4613.382656 | [1.0] | [5.0] |

Buffer live/peak、所有 Host 指标和原始样本见 CSV/JSON；峰值是 Runner 观测到的请求分配量，不是 DRAM 计数器。真实热状态共取得 5 份有效记录：Top-K 第 2/3 轮、MTP 第 1/2 轮及套件结束后；Top-K 第 1 轮与套件开始前仅有服务帮助输出，不视为有效温度样本。有效记录中电池温度由 37.0°C（环境 24.439°C）升至 39.0°C（环境 25.170°C）。频率和硬件计数器未获取，标 N/A；不得据此判定热降频。

## 正确性

24 个 run 在 measured 后分别执行独立读回；共 72 项 raw primary/raw secondary/final 对拍，失败 0 项。容差为 `abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref)`，正确性迭代不计入性能样本。

## C0 Shader 瓶颈审计

- C0 每个 Workgroup 处理 4 个 Query 行，共 1024 个 Query Workgroup。Top-K/MTP 分别串行经过 289/462 个 KV Tile，每 Tile 有 8 个 Dot Tile；Online Softmax 的 running max、sum 和输出修正形成跨 Tile 串行依赖。
- Q 在每个 KV Tile、每个 Dot Tile 都重新加载，仅在当前 Workgroup 的 4 行与当前 K Tile 内复用。K 使用 Shared Memory，但没有跨 Query Workgroup 复用。V 不使用 Tile Shared Memory，4 行各自直接读取，且不同 Query Workgroup 重读。
- 每 KV Tile 静态包含 33 次 Shader `barrier()`：Dot Tile 16、Score 1、max 写入 1、max 归约 6、correction 1、sum 写入 1、sum 归约 6、sum 更新 1。每 Workgroup 约 9537/15246 次；这是 Shader 内部同步，不是外部 Vulkan Barrier。
- 每线程 4 个 FP32 输出累积元素及 1 个 qkm 累积元素；Shared Memory 按声明为 6352 B。实际寄存器数、Occupancy、Spill 无通用 Vulkan 查询，保持 N/A。
- Top-K/MTP 的理论 QK+PV 计算量约 38.75/61.94 GFLOP（按有效 Nk）；逻辑加载地址量可估算，但不是实际 DRAM 流量。
- Baseline 非融合路径是 QK GEMM → 独立 Softmax → QKV GEMM；`sdpa_cross` 使用 8×8 local size，每个线程 4×4 输出，K 维 8 宽循环展开并使用局部 Tile。QK dispatcher 为 ceil(Nk/4)×ceil(Nq/4)，QKV 为 ceil(256/4)×ceil(Nq/4)。其完整 Score Buffer 物化成本真实存在，但不能据此推定 C0 必然更快。

## 后续候选（仅设计，不实施）

1. **提高 Query Tile**：只改变 Bq 与 Workgroup 映射，提高 K/V 跨 Query 复用；需重新核算 Shared Memory、寄存器和 Occupancy，数值逐 Tile 顺序保持可审计。
2. **V Tile 缓存与同步精简**：只改变 V 的局部缓存及归约实现，减少直接重读和 33 次/Tile 同步；完整 32×256 FP32 V Tile 单项即需 32768 B，等于设备 Shared Memory 上限，必须分块并重新预算，不能假设直接加入现有 C0。归约重排可能改变 FP32 舍入。
3. **Subgroup 归约**：只替换 max/sum 的 Shared Memory 树归约，利用设备已报告的 Subgroup 能力；减少同步与 scratch，但需验证跨 Subgroup 边界和数值顺序。
4. **KV 分块并行 + 二级归并**：将串行 KV 改为并行 partial attention 后归并，增加部分结果 Buffer 与第二次 Kernel；适合诊断串行依赖是否主导，归并顺序带来数值风险。

## 证据与限制

- 运行时 SPIR-V 未暴露，标记 N/A；没有把 GLSL 源文本哈希称为 SPIR-V 哈希。
- 没有将 PC 结果外推至 Mate 80 之外的设备，也没有将 SDPA Replay 结果外推为完整 EfficientSAM2 或端到端视频性能。
- 全部已回传原始 CSV、模型输出、服务器日志、热状态记录、逐轮正确性和哈希均保留。ETS 过滤仅回传 `p31_` 文件，未包含 `p31-probe.txt`；应用私有逐 run stdout 因 `run-as` 不存在且直接读取返回 `permission denied` 而未导出。这不影响已回传的 240 个性能样本与 72 项正确性证据。完成后暂停，未实施 C1/C2/C3、FP16 或 24 Case 扩展。
