# Phase D Final Figure QA

日期：2026-12-04。检查对象为最终 D01–D08 PNG/PDF，初始图宽为 183 mm 或 92 mm，PNG 为 600 dpi。

## 自动检查

- `validate_figure.py --strict`：21 PASS / 0 WARN / 0 FAIL。
- 最终布局面板对齐：八图均通过 1.5 pt 严格门槛。
- PDF 文本字号：八图均通过最小 5 pt 门槛，实际检测最小为 5.5 pt 或更大。
- PDF 碰撞：D01–D08 均为 PASS，0 FAIL、0 WARN。
- D06、D07、D08 报告的 contained overlays 分别为 3、64、4 项；均属于点、轮廓、文字或色条等预期图元，已结合最终图目视确认，不构成遮挡问题。

## 最终尺寸目视检查

| 图 | 面板与检查结论 |
|---|---|
| D01 | a：逐帧 IoU、E0 与历史 B50 曲线和图例清晰；b：Mean/Minimum 点、单行图例、阈值线与分组标签无交叉或遮挡；底部限制说明完整。 |
| D02 | 已执行预算点的 Mean/Minimum、阈值线、外部图例和坐标标签均可读；没有插值曲线或虚构候选点。 |
| D03 | a–d 四个 D3−D2 配对差面板的方向标题、零线、正负颜色、坐标和底注清楚；F15 改善与 F14 退化可辨。 |
| D04 | 上排三幅局部 O1 误差和下排三幅相对 E0 整体漂移热图均可读；L0–L3、F7–F17、共享对数色条与精确零灰色单元清楚，D3 L0 的局部零与整体非零没有混淆。 |
| D05 | a–d 分别对应 L0–L3；全局平均排除 Mass 实线与逐 Query P90 虚线、共享图例、坐标和底注无重叠。 |
| D06 | a–c 分别显示 Memory Encoder Relative L2、生成 FIFO 和消费 FIFO 的 Mask Jaccard；三条候选曲线、图例与坐标均清晰。 |
| D07 | a–p 共 16 个面板均检查：F7/F14 的 Logits、Mask 轮廓和四层真实 Block 选择一一对应；黑色 E0 轮廓、青色候选轮廓、蓝色选中 Block、L0–L3 标注和共同对称色条可辨，底注与图例一致。 |
| D08 | a–c 分别显示实际 Nk 总和、主路径 QK+PV、含 O1 probe 的 QK+PV；D2/D3 主路径重合与 probe-inclusive 差异可辨，底注明确 Token 和计算量口径。 |

结论：八图可用于 Phase D 报告。自动与目视 QA 不替代 `validation.json` 和 `strict_d_validation.json` 的数值、闭环正确性与质量门槛检查。

## 证据边界

- 仅一个 bedroom18 视频、18 帧；质量指标是相对 E0 的一致性，不是 GT 准确率。
- 没有独立视频显著性检验、置信区间或不确定性区间；逐帧配对只是描述性比较。
- 没有 Profiling、实测时延或加速曲线，不能从理论 FLOPs 推断加速。
