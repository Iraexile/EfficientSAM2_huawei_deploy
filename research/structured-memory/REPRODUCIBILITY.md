# 可复现说明

## 环境与设备

历史实验跨多个环境，不能假定一个统一环境可以重放全部结果：

- PC 算法实验：Windows，PyTorch，RTX 5070 Ti Laptop；精确包版本和运行参数以各阶段脚本、Manifest 与日志为准。
- 手机实验：华为 Mate 80 / Maleoon 920，Vulkan / ncnn；设备能力、驱动、Shader / Build Hash 和 Runner 信息以各阶段证据为准。
- Native / Vulkan：C++、CMake、Python/NumPy、Vulkan SDK / glslang 工具链；各目录提供构建脚本或配置时优先使用其固定参数。

不得把当前 PC 驱动或第三方 ncnn 最新版本代替历史构建。修改过的 SDPA 源码与 Shader 仅按显式白名单归档，完整第三方树需按对应版本说明另行取得。

## 复现入口

1. 先读 `manifests/EXPERIMENT_INDEX.csv`，确定设备、Case、样本数和验收口径。
2. 按 `manifests/FILE_INDEX.csv` 从归档路径追溯本地原路径。
3. 阅读相应 Acceptance / Implementation / Profiling 报告和运行日志，再执行同目录脚本；不要根据文件名猜测参数。
4. Shader 使用各实验已有的 `.comp`、`.spv`、`.hex.h` 与构建配置；历史编译产物哈希不能由源码哈希替代。
5. 对拍必须检查 Shape、顺序、数据值、Query / Token / Frame / Layer 映射，而非只检查输出存在。
6. 性能重放须保持 Warmup、Measured、ABBA 或其他原始顺序，分别报告 GPU Timestamp、CPU Encode / Submit / Wait 和 Pair Wall；重叠区间不得相加。

## 输入与限制

公开包不包含模型权重、ONNX、`.npz` / `.npy` / `.bin`、Raw GPU / CPU 输出、HAP、可执行程序与完整系统日志。因而：

- CSV / JSON / Markdown 可独立复核历史统计、验收与结论。
- 完整 P0–P4 数值重放需要本地私有 Trace、模型、设备 Runner 和第三方依赖，不能仅凭公开归档完成。
- `EXCLUDED_FILES.csv` 给出排除项的原路径、大小、原因及可计算时的 SHA-256；没有声称这些大文件已上传。
- 历史报告中“通过”仅适用于列出的 Case 和容差。K07 / Steady、SM3-C D/E Segment、QK-CF-01 等失败不得改写为通过。
- 本目录是只读历史基线；复现实验应在新输出目录进行，不覆盖历史 CSV、日志或报告。
