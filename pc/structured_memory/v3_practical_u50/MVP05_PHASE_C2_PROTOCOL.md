# V3-MVP05 Phase C.2：Cross-backend Numerical Robustness Protocol

## 1. 决策与冻结范围

基准 Commit：`eb322bd244ace6cf3d4553ab7a1dd42d8c6dcfe6`。本协议在任何 Phase C.2 质量结果产生前冻结。

保留 Phase A FAIL、Phase C 严格 FAIL、Phase C.1 原生因果数值 FAIL 及其证据完整性 PASS。Phase C 四层在线性能主判据 PASS 和合并延迟降低 11.594% 不变。本阶段不是强制跨后端逐位一致修复，不新增算法候选。

冻结 U50-S64-P1、4×4 Block、每层 Top-128、固定 S64 坐标、P1 Post-RoPE K 复用、原始 SMR Top-204、BF16 RNE Memory Bank 和 FP32 计算。禁止 midpoint clamp、参考写回、单元素硬编码、冻结后续 Memory 或 Block IDs。

## 2. 四组独立因果路径

| ID | 实现 |
|---|---|
| R0 | PyTorch E0 |
| R2 | PyTorch U50-S64-P1，F7 起持续在线 |
| M0 | Mate 80／MindSpore Lite CPU／FP32／4 线程 E0 |
| M2 | Mate 80／MindSpore Lite CPU／FP32／4 线程 U50-S64-P1，F7 起持续在线 |

只允许首帧 GT 初始化。四条路径分别生成并消费自己的 Mask、Logits、Memory、FIFO 和在线 IDs。参考 Tensor 仅用于导出同输入对拍与离线诊断，不进入任何后续状态。M2 的在线帧集合严格为 F7–F17，不再只运行 F7。

主片段为 Train／dog-agility F0–F17，共 18 帧。数据实际有 25 帧，本阶段预登记只使用 `00000.jpg`–`00017.jpg`，F18–F24 不补入。对象 ID 为 1，原图尺寸 854×480。

仅当主片段通过全部结构与质量门，才运行预登记 Train／blackswan 和 Train／cows 的 F0–F17；两者均为单对象。每个泛化视频独立通过相同门槛，不能用跨视频平均掩盖失败。主片段失败则不启动泛化，也不展开全量 Val 真机实验。

## 3. 同输入门与因果诊断分离

导出图的同输入 PyTorch／ORT 浮点门保持 `atol=rtol=1e-4`，整数 IDs 精确一致。原生索引结构要求：

- Block IDs：恰好 128 个、`[0,255]` 内、唯一且升序。
- SMR IDs：恰好 204 个、`[0,4095]` 内、唯一且升序。
- FIFO：五项上限，生产帧与五个历史消费帧的映射逐帧核对。
- 每路径 18 帧完整，输出有限，无后端错误、参考注入或在线帧集合偏差。

因果跨后端浮点误差、BF16 Bank bit mismatch 和相对参考的 IDs Recall/Jaccard 是鲁棒性诊断，不通过注入或 clamp 消除，也不把参考 IDs 差异误称为索引结构错误。

## 4. 指标与预登记质量门

Mask Logits 以 `align_corners=false` 双线性插值到原始 480×854 后，`logits > 0` 二值化。J 与 Boundary F 使用未修改的 DAVIS 2017 评价语义，`void_pixels=None`。先计算每对象逐帧指标，再计算对象时间均值和不加权对象宏平均。短片段结果仅为鲁棒性筛选，不作为 DAVIS 官方全量或排行榜结果。

评价范围：

- `full`：F1–F17，排除由 GT 初始化的 F0。
- `post_f7`：F7–F17。

四个有方向配对为 `R0/R2`、`R0/M0`、`R2/M2`、`M0/M2`，差值统一为“后一路径减前一路径”。

1. **平均质量门**：每个配对、每个范围的 ΔJ 和 ΔJ&F 均不得低于 `-0.01`。
2. **最差帧门**：每个配对在 F1–F17 的逐帧 ΔJ 和 ΔJ&F 最小值均不得低于 `-0.05`。
3. **持续退化门**：F7–F17 内若连续三帧均同时满足 ΔJ `< -0.01` 和 ΔJ&F `< -0.01`，该配对失败。
4. **总判定**：四个配对须全部通过上述三类门；M0/M2 接近不能单独证明部署正确。

这些阈值在结果前固定，不根据观察到的误差或质量重新调整。另完整报告 F7 后质量变化、最差帧、连续退化、FIFO 消费和 Memory 误差传播。

## 5. 诊断与证据

逐帧保存四组原始分辨率预测 PNG、原生 1024×1024 Mask Logits、FP32 Memory Encoder 输出、BF16 Bank、SMR／Block IDs 和可用评分。发布：

- GT IoU、Boundary F、J&F 及四个配对差值。
- Logits Relative L2、FP32 Memory 误差、Bank bit mismatch。
- Block／SMR IDs Recall、Jaccard、替换／插入集合。
- Block Top128/129 与 SMR Top204/205 边界评分间隔。
- 非有限值、结构违规、FIFO 生产／消费帧映射。
- 原生分帧 wall time 只描述本闭环边界，不与 Phase C 四层 ModelPredict 或完整 DAVIS E2E 混报。

原始大 Tensor、模型和设备 Bundle 保留本地并写入 SHA-256 证据清单；逐帧 CSV/JSON、预测 PNG 和可视化作为可复现交付。

## 6. Qualitative Evaluation

全部可视化在计时结束后离线生成，不计入推理延迟。统一坐标、尺寸、颜色和透明度：

- 六列对照：原始帧、GT、PC E0、PC V3、Mate 80 E0、Mate 80 V3。
- 预测 Overlay 统一青色、透明度 0.45；GT 为黄色。每幅标注真实帧号和该路径 J／F／J&F。
- FP/FN 差分：FP 红色、FN 蓝色；另导出 M0 与 M2 预测差分，M0-only 橙色、M2-only 品红色。
- 四组逐帧 J、Boundary F、J&F 曲线均标记 F7 在线启用位置。
- 导出完整 F0–F17 六列 Mask Overlay 对照视频，固定面板几何和指标字体。
- 核心报告展示 F0、F7、中间帧 F12、末帧 F17 及质量差异最大帧。最后者按四个配对、F1–F17 中最大绝对 ΔJ&F 选择；同值取最早帧，再按配对登记顺序，不只挑选效果好的样本。

## 7. 后续修复与停止

只有真实质量出现上述不可接受退化，或发现可复现实现错误，才可提出数值路径修复。FP32 Bank 等精度策略必须另立受控变体，分别验证质量、延迟和内存，不在本轮混入。

本轮只修复长片段暴露的可复现结构实现错误，并用同输入参考回归证明算法语义不变。正式 Phase C 性能图和关键路径若未修改，不重复无关 ABBA。完成后生成 Cross-backend Report、Research Decision、逐帧指标、全部实际预测与可视化，更新复现说明，独立提交、推送、远程回读并暂停审核。
