# EfficientSAM2 本周科研完整报告（WR-02 v4 Final）

## 一、研究问题与模型位置

本周从上周已验证的 U50-S64-P1（SCMA）出发，研究四层 Memory Attention 的进一步真实降时。模型、权重、首帧提示、SMR 与后续因果反馈保持冻结。报告按五步证据链展开：空间连通性发现、几何与 Kernel 优化边界、Query 减量、联合真机收益、六视频质量验证。Cross 只压缩条件 Bank 的 K/V 列，完整 4096 个 Cross Query 不变；Self 在完整 QKV Projection 与 RoPE 后减少当前 Query 行，K/V 保持完整。完整主线为 26 页，技术附录为 12 页。

## 二、发现空间聚集与跨帧稳定性

CAT-00/00V 在 30 视频、61 对象、14,228 个真实事件上分析 4/8 连通、Row-run、跨帧与层间集合稳定性。真实 compact/fragmented 实例说明空间聚集与碎片化并存：最大连通分量平均占比 79.4%，相邻帧 Jaccard 相似度为 0.878。该发现构成后续连通分组、布局与跨帧复用研究的动机，但不直接等价于性能收益。

## 三、几何连通性与理论收益不必然转化为加速

CAT-01 的 D/Q/KV/H 保持相同有效交互数，Q/KV/H 均未超过 Dense；CAT-02A/AR 改进空间规划后仍未反转完整路径负结果。KVR 复用的是条件 Bank 投影后的 K/V 向量而非旧 Attention 输出，R1 六视频平均节省 1.963%，但最终 RCR08 未启用。CAT-TIR 的逻辑写入减少不等于稳定完整收益。K-01 的 Query-major、KV-major 与层级归并均未超过成熟 Dense Kernel，说明成熟规则化执行具有明显优势。

## 四、从 Profiling 转向 Query 减量与二维恢复

MA-PROF 表明主要成本在大矩阵 QK/PV，而非 Selector 或 Packing。CFA-00/01 证明当前帧 Self 具有全局且 Query 特异的 Key 依赖，简单局部窗口与共享 Key 支持存在风险。CFA-02.1 修复重复 Output Projection 后，共享 Key 支持仍因 Gather、多个小 SDPA 与 Scatter 而未获净收益，研究因此从改变执行组织转向减少真实矩阵行数。

RCR-01 比较 Self/Cross/Recent 的真实矩阵减量方向，选择规则 Self 进入完整因果验证。Q75 具有保守收益，原 Q50 在 soapbox 上越过质量门。F/D/I 依赖驱动代表与一维恢复虽改善部分局部指标，仍未通过任务质量门，且性能阶段 NOT_RUN。RCR-06 固定 A/D 棋盘格代表，仅比较 R0/R1/R2 的更新恢复；R1 使用块内双代表均值，R2 使用跨块四邻域。R1 以完整六视频覆盖、质量门通过与更简单执行组织成为最终候选。恢复发生在一次 OutProj 后，最终与各自原始 residual 相加。

## 五、SCMA 与 Q50-R1 的联合真机收益及质量

最终 R 为 SCMA+B2+Q50-R1，不包含 CAT、KVR、TIR、CFA 或自写 Kernel。同批 RCR08 四臂 E/S/Q/R 的完整 MA 为 4616.230/4250.456/3980.358/3788.670 ms，原生 E2E 为 10822.055/10465.973/10192.823/10024.050 ms。逐轮直接 E→R 的 MA 降时为 17.909509%，E2E 为 7.365959%；R 相对 Q 的 MA 降时为 4.811497%。六视频 R−S J&F 为 −0.060156 pp，E 仅有共同三视频覆盖，不能与六视频混算。该组合无需重新训练或开发新的 Attention Kernel。R 仍约 10.02 秒/帧，n=4，HWM 未下降，温度与系统库身份仍有未知项。

## 六、研究决策、交互与证据边界

保留 SCMA+B2+Q50-R1 作为独立研究候选，暂缓现有实证不足的复杂执行策略。后续重点是扩大真实质量覆盖并定位 Encoder、Decoder 与 Host 剩余瓶颈，不把理想理论收益当成实测预测。私有完整版内嵌 418 帧、6 个独立视频与 1 个合集，支持六视频切换、同步六面板、逐帧指标、F7/最差帧、图片缩放及播放/暂停/seek。技术附录提供真实逐帧 J/F/J&F 曲线、绝对值/相对 SCMA 差值与 F7 标记；E 缺失视频显式 DEFERRED，不补值。

- 公开 HTML：`EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html`
- 逐页讲稿：`FINAL_REPORT_SPEAKER_NOTES.md`
- 截图总览：`FINAL_CONTACT_SHEET.jpg`
- 证据索引：`EVIDENCE_INDEX_FINAL.json`
- 构建与复现：`make_v4_final.py`、`report.final.app.js`、`REPRODUCTION.md`
- 验收：`VISUAL_FINAL_ACCEPTANCE.md`、双版验收摘要与静态审计

本轮只读整理固定科研证据，未重新运行任何模型、PC 或设备实验，未修改实验数据。历史失败与负面结果均保留。
