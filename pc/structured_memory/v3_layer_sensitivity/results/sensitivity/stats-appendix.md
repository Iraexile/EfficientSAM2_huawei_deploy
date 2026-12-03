# Phase C Statistical Appendix

## 分析单位与参考

分析单位是 8 个独立的单层干预运行：2 个目标帧 × 4 个干预层。所有质量指标衡量候选与同一目标帧 E0 的一致性，不是与地面真值的准确率。两帧属于同一视频，每层每帧仅一次运行，不进行显著性检验。

## 特征误差

对候选张量 \(x\) 与 E0 张量 \(y\)：

\[
\mathrm{Relative\ L2}=\frac{\|x-y\|_2}{\|y\|_2},\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_i(x_i-y_i)^2}.
\]

`propagation_metrics.csv` 同时保存误差 L2、参考 L2 和最大绝对误差。相对误差分母随层与阶段改变，因此不同阶段数值不能直接解释为统一尺度的能量比例。

记录阶段包括 `layer_input`、Self-Attention 增量与 Residual、`ca_query`、`ca_output`、CA Residual、FFN 增量、层输出，以及最终 `memory_attention_output`。C01 使用各层 `layer_output` 和最终 MA；C03 使用 CA、CA Residual、层输出、最终 MA 和 Logits。

## Mask 指标

Mask 由最终 Logits 大于 0 得到。对候选 Mask \(M\) 与 E0 Mask \(R\)：

\[
\mathrm{IoU}=\frac{|M\cap R|}{|M\cup R|},\qquad
\mathrm{Dice}=\frac{2|M\cap R|}{|M|+|R|}.
\]

Boundary F1 使用 2 像素容差，列为 `boundary_f1_tolerance2px`。面积是二值 Mask 的像素数；候选面积减 E0 面积用于描述扩张或收缩方向。没有 GT，因此不使用“精度提升”“质量达标”或“统计非劣”。

## 描述性比值

`strict_c_decoder_response.csv` 的 `logits_to_memory_attention_relative_l2_ratio` 为：

\[
\frac{\mathrm{Relative\ L2}_{logits}}
{\mathrm{Relative\ L2}_{memory\ attention}}.
\]

它只用于比较本次运行的相对响应。由于两个 Relative L2 具有不同参考张量与分母，该比值不是 Decoder Jacobian、传播系数或普遍放大率。

## 控制与完整性

- 普通与详细 E0：F0–F14 Logits/Mask 逐位一致，26 个共同中间张量逐位一致。
- 8/8 候选：干预层之前所有已记录共同特征逐位一致。
- 8/8 候选：条件 Memory 前后逐位一致。
- 8/8 候选：目标帧 4 个预算事件，恰有 1 个 O1 事件，且位于目标层。
- F7 所有候选实际 Nk=7192；F14 为 7220。
- 8/8 候选指标有限，无空 Mask、无新增完全目标丢失。
- 原始详细张量保留在本地 `results/sensitivity/raw/`，不提交大型 NPZ。

候选相对 P0 的 Mask 不再逐位一致是干预后的预期结果，不属于控制失败。控制的目标是插桩不改变 E0，以及目标层之前不存在额外污染。

## 未执行项目

C4 等幅真实误差方向注入未执行，因此无法分离相同局部 Relative L2 下的层间传播差异。Phase D B75 和 640 Blocks 等预算闭环未执行。没有 Profiling、GT 质量评估、跨视频统计或加速结论。
