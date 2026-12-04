# Phase D strict analysis

所有 Mask 指标均为相对 E0 的一致性，不是 GT 准确率；仅一个视频，不进行独立视频显著性包装。

| 配置 | Mean IoU | Median IoU | Min IoU | P10 IoU | Mean Dice | Mean Boundary F1 | Mean Logits Rel. L2 | 质量门槛 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Uniform B75 | 0.940519 | 0.958020 | 0.692722 | 0.948633 | 0.967410 | 0.851660 | 0.124009 | FAIL |
| Uniform B62.5 | 0.880534 | 0.937884 | 0.702824 | 0.720034 | 0.933430 | 0.707236 | 0.306597 | FAIL |
| Protect L0 | 0.947803 | 0.981843 | 0.694780 | 0.919008 | 0.971130 | 0.873886 | 0.101325 | FAIL |

## D3−D2 等预算配对

- Mean IoU 差：+0.067269；Min IoU 差：-0.008044。
- D3 优于 D2：9/11 帧；最大改善 F15（+0.255555）；最大退化 F14（-0.008044）。
- Logits Relative L2 配对均值差：-0.205272；Memory Encoder 差：-0.034445；FIFO drift 差：-0.056319。

## 计算量边界

D2/D3 每帧跨层条件 Token 均为 10240；实际 Nk、主路径 QK/PV 与 O1 probe QK/PV 分列于 `strict_d_compute_metrics.csv`。预算 256 的层直接执行原始路径，不做额外 probe。

O1 是候选自身当前状态的完整 Attention Oracle，因此任何通过质量门槛的配置都不是低成本 Selector 或加速证明。
