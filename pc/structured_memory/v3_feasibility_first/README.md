# V3 Feasibility-First

基准 Commit：`8e238e8c71d9b0264f537aaf2cf9383b8b6857a1`。当前分支：`research/v3-feasibility-first`。

本轮只回答固定 Block 压缩在 DAVIS 真实质量与 Mate 80 CPU/NPU Dense Kernel 上是否存在可行交集。最新协议为 `EXPERIMENT_PROTOCOL.md`；`SUPERSEDED_BENCHMARK_PROTOCOL.md` 仅保留被暂停的全面复测授权，不指导本轮执行。

- Track A：G0、E0、U50、D2、D3、D1、D4；完整 DAVIS 2017 Val 30 视频，首帧 GT 初始化，F7 起裁剪。
- Track B：零 Selector 成本，真实缩短 Nk，单层与串行四层 MA；硬件或权限不可用时明确 BLOCKED，不用 GPU 替代。
- Track C：仅在质量、Shape、模型路径与预算匹配时建立联合关系。
- 数据集、权重、评价器、大型 Tensor、预测 PNG 和计时缓存不提交 Git。

数据清单、多目标适配、bedroom18 回归和两个 Train Smoke 运行已通过；正式 Val 矩阵按 `src/run_track_a.py` 执行。官方评价与最终质量结论以 `results/validation/evaluation_control.json` 和正式报告为准。复现顺序见 `REPRODUCTION.md`。
