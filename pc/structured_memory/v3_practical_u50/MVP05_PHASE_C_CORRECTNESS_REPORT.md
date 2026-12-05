# V3-MVP05 Phase C：Correctness Report

## 1. 验收标准与参考链

所有浮点检查维持 `atol=rtol=1e-4`，同时要求 violations=0、nonfinite=0；Block IDs、SMR Token IDs 和 RoPE Position IDs 必须逐元素精确一致。参考链为真实 PyTorch Runtime → 串行导出图 → ONNX Runtime CPU → MindSpore Lite 模型 → Mate 80 原生输出。没有事后放宽容差。

C0 参考是原始 E0 Runtime；C1／C2 参考是独立 PyTorch S64 Runtime。设备参考 Tensor 来自独立 Runtime，不是导出图自身输出的循环自证。P0／P1 还在 PyTorch 中直接进行等价验证。

## 2. Runtime、图与 ORT 对拍

| Case | Runtime→Graph 浮点数 | 最大绝对误差 | ORT 浮点数 | 最大绝对误差 | P0/P1 直接检查 | P0/P1 浮点最大误差 |
|---|---:|---:|---:|---:|---:|---:|
| bike_f07_o0 | 3 | 1.978874e-05 | 3 | 5.960464e-06 | 29 | 0.000000e+00 |
| blackswan_f25_o0 | 3 | 8.702278e-06 | 3 | 8.583069e-06 | 29 | 0.000000e+00 |
| dogsjump_f33_o2 | 3 | 7.867813e-06 | 3 | 4.887581e-06 | 29 | 0.000000e+00 |
| cows_f52_o0 | 3 | 7.450581e-06 | 3 | 8.285046e-06 | 29 | 0.000000e+00 |


四个正式 Case 的 P0／P1 直接浮点输出逐元素完全一致，IDs 全部精确一致。开发 Case `development_dogagility_f07_o0` 额外验证 107 个浮点中间输出和 16 个整数输出：Runtime→Graph 最大绝对误差 6.484985e-05，ORT 最大绝对误差 2.384186e-05，整数全部精确一致。检查覆盖四层 Block IDs、S64 Score、原始 RoPE 坐标、紧凑 K/V、各层 Attention、最终 MA、recent score 与 SMR 更新语义。

## 3. Mate 80 四层在线验收

| Case | Smoke＋ABBA 浮点检查 | 最大绝对误差 | 最大 Relative L2 | 整数 IDs 检查 | 结果 |
|---|---:|---:|---:|---:|---|
| bike_f07_o0 | 12 | 4.053116e-05 | 5.190628e-06 | 32 | PASS |
| blackswan_f25_o0 | 12 | 2.495572e-05 | 4.288029e-06 | 32 | PASS |
| dogsjump_f33_o2 | 12 | 2.944469e-05 | 4.087398e-06 | 32 | PASS |
| cows_f52_o0 | 12 | 2.622604e-05 | 4.013241e-06 | 32 | PASS |


所有正式样本运行前均通过同一真实输入的数值预检；四层在线 IDs 在 C1／C2 中逐层精确匹配。上表同时包含独立 Smoke 与 ABBA 预检，性能计时不因后续延迟高低改变数值验收结论。

## 4. 原生八帧因果闭环

**移动端严格语义门：FAIL。** `dog-agility` F0–F7 共执行 102 项浮点检查和 28 项整数检查，浮点最大绝对误差 1.562500e-02。范围包括首帧 Mask-prompt／ObjPtr、F1–F7 Encoder 当前特征与位置、四层 Memory／Position 组装、逐帧 MA、1,024×1,024 Mask Logits、Object Score、Memory Encoder、F2–F7 SMR IDs 和 F7 四层动态 Block IDs。这里的 violations 是失败检查项数，不是逐元素错误数。

采集 Hook 的 `image.npy` 目录标签曾整体偏一帧，且没有生成 F07 文件；原采集文件全部保留、未覆盖。原生 bundle 不使用这些错位输入，而是按原 `load_video_frames_from_jpg_images` 批量预处理从 JPEG 重建全部八帧。F1–F7 与错位采集文件的 7 项对应关系均逐元素完全一致，恢复过程没有重跑模型或视频推理，清单见 `results/phase_c/video/input_recovery.json`。

原 `F*_memory_encoder_o0.npy` 是已经进入因果 Memory Bank 的 BF16 舍入结果，不能作为舍入前 FP32 Memory Encoder 输出的直接参考。现使用冻结的逐帧 Encoder／Mask／Score Tensor，仅运行原始 PyTorch Memory Encoder 恢复八帧 FP32 参考；没有重跑完整视频。所有参考经原 ONNX 图对拍通过，且 BF16 舍入后与原因果 Bank 逐元素完全一致，证据见 `results/phase_c/video/memory_encoder_fp32_reference.json`。

首次 Mask-prompt 转换保留了 7 个推理态 Dropout 恒等节点，converter 返回成功但真机 Build 失败；原始探针与转换日志均保留。修复仅移除这些恒等节点，未使用的 Dropout mask 输出不参与重写，修复后剩余节点为 0，四项 ORT 输出和因果 ObjPtr 参考全部重新通过严格对拍。

首帧 `add_new_mask` 使用 resize 后的软 Mask，原生输入按 `(high_res_masks+10)/20` 恢复，不能再次阈值化；`mask_binary.bin` 只是为既有 ABI 保留的文件名。SMR Top-204 的升序输出使用显式秩映射，不依赖后端对 `TopK(largest=0)` 的解释。设备缓存按 bundle 清单 SHA-256 隔离。Memory Bank 改为显式帧索引后，F03–F06 的 Memory Position 与 SMR 均通过，F07 四层在线 Block IDs 也全部精确一致，证明历史／最近帧顺序和在线选择结构正确。

最终设备记录：`PHASE_C_VIDEO_SMOKE_FAIL frames=8 violations=50 clip_wall_ms=104500`。尽管结构检查得到上述正向结果，BF16 Memory Bank 仍存在一个存储 ULP 的差异，F01–F7 的 MA／Mask／Memory Encoder 有超出严格 FP32 容差的元素，F07 layer1 的 SMR 有 78／204 个 ID 不同。因而本轮不能宣称移动端严格语义等价通过，也没有放宽容差或删除这些失败检查。条件帧 Memory 在参考运行中保持不修改；F1 不写 FIFO、F2–F7 写入的执行语义已实际跑通。主机参考 wall time 只用于质量参考，未作为移动端性能。

## 5. 结论边界

C0／C1／C2 的四层独立 Runtime、ORT 与真机数值门通过，但移动端八帧严格语义门为 FAIL。本轮沿用 Phase B 已冻结的 U50-S64 质量结论，没有把八帧 Smoke 扩展成全 DAVIS 质量声明，也不将四层性能主判据通过解释为完整移动端验收通过。
