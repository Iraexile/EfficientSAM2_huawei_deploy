"""Generate the final Track A and Track C reports from validated result tables."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from analyze_track_a import markdown_table
from io_utils import sha256_file, write_json

CANDIDATES = ["U50", "D2", "D3", "D1", "D4"]


def main() -> None:
    configs = pd.read_csv(ROOT / "results/analysis/config_summary.csv")
    paired = pd.read_csv(ROOT / "results/analysis/paired_video_metrics.csv")
    stats = pd.read_csv(ROOT / "results/analysis/paired_statistics.csv")
    bootstrap = pd.read_csv(ROOT / "results/analysis/bootstrap.csv")
    hardware = json.loads((ROOT / "results/validation/hardware/connection.json").read_text(encoding="utf-8"))
    analysis_validation = json.loads((ROOT / "results/analysis/validation.json").read_text(encoding="utf-8"))
    if analysis_validation["status"] != "PASS":
        raise RuntimeError("Analysis validation must pass before core report generation")

    quality_pass = configs[(configs["config_id"].isin(CANDIDATES)) & (configs["quality_screen_delta_at_least_minus_1pp"] == True)]["config_id"].tolist()
    official_ci = bootstrap[(bootstrap["comparison"].isin([f"{c}_vs_E0" for c in CANDIDATES])) & (bootstrap["scope"] == "official_semisupervised") & (bootstrap["metric"] == "J&F")]
    active_ci = bootstrap[(bootstrap["comparison"].isin([f"{c}_vs_E0" for c in CANDIDATES])) & (bootstrap["scope"] == "f7_to_end") & (bootstrap["metric"] == "J&F")]
    equal = stats[(stats["scope"] == "f7_to_end") & (stats["comparison"].isin(["D3_vs_D2", "D4_vs_D1"]))]
    equal_ci = bootstrap[(bootstrap["scope"] == "f7_to_end") & (bootstrap["metric"] == "J&F") & (bootstrap["comparison"].isin(["D3_vs_D2", "D4_vs_D1"]))]
    equal = equal.merge(equal_ci[["comparison", "ci95_low", "ci95_high"]], on="comparison")
    worst = paired[(paired["scope"] == "f7_to_end") & (paired["config_id"].isin(CANDIDATES))].sort_values("delta_JF").groupby("config_id", as_index=False).first()

    report_a = f"""# EfficientSAM2 V3 — Track A：DAVIS 2017 Val 质量可行性

## 结论

30 个 Val 视频、7 个配置、共 210 个完整视频任务已执行；运行时与证据完整性均为 PASS，官方评价和范围指标均通过一致性校验。

预登记探索性质量筛选要求官方 ΔJ&F 相对 E0 不低于 −1 个百分点。达到该参考的候选为：**{', '.join(quality_pass) if quality_pass else '无'}**。这只是质量筛选，不是部署验收；在线 O1 是高成本诊断参考。

## 主结果

{markdown_table(configs, ['config_id', 'budgets', 'official_J', 'official_F', 'official_JF', 'official_delta_JF_vs_E0', 'complete_video_object_macro_JF', 'f7_object_macro_JF', 'main_qkpv_flops_reduction_vs_E0'])}

- G0：完整原始 Memory；E0：原始 Top-K SMR 全条件预算。
- 官方 J/F/J&F：固定官方评价器，semi-supervised，排除首尾帧，61 对象宏平均；CSV 保留三位小数。
- 完整视频与 F7–末帧使用同一官方 J/F 函数另行计算，均明确标为诊断范围。
- FLOPs Reduction 为全部 Val 视频 F7–末帧真实主路径 QK+PV 相对 E0 的理论减少比例；不是延迟。

## 视频级配对统计

### 官方范围 ΔJ&F 的 Bootstrap

{markdown_table(official_ci, ['comparison', 'observed', 'ci95_low', 'ci95_high', 'bootstrap_sd'])}

### F7–末帧 ΔJ&F 的 Bootstrap

{markdown_table(active_ci, ['comparison', 'observed', 'ci95_low', 'ci95_high', 'bootstrap_sd'])}

每个视频先等权聚合其对象，再以 30 个视频为重采样单位执行 10,000 次配对 Bootstrap，seed=20261204。这里观测值是视频宏平均差，不等于上表官方 61 对象宏平均差。

## Layer-aware 等预算比较

{markdown_table(equal, ['comparison', 'mean_delta_JF', 'ci95_low', 'ci95_high', 'median_delta_JF', 'min_delta_JF', 'max_delta_JF', 'videos_delta_below_minus_0p01'])}

D3−D2 比较 `[256,128,128,128]` 与 `[160,160,160,160]`；D4−D1 比较 `[256,256,128,128]` 与 `[192,192,192,192]`。表中同时给出均值、区间和最差视频，不以少数案例代替完整分布。

## 参考一致性与反馈漂移

{markdown_table(configs, ['config_id', 'active_mask_iou_mean', 'active_mask_iou_min', 'active_mask_iou_p10', 'active_logits_relative_l2_mean', 'active_memory_relative_l2_mean', 'generated_fifo_jaccard_mean', 'consumed_fifo_jaccard_mean'])}

这些量均相对同视频、同对象的 E0，不是 GT 精度。Min/P10 使用 F7–末帧全部对象—帧对。G0 是完整 Memory 路径，从早期帧起即可与 Top-K E0 不同；其早期差异只作诊断，不错误要求逐位一致。

## 每个候选的最差视频（F7–末帧）

{markdown_table(worst, ['config_id', 'sequence', 'candidate_JF', 'reference_JF', 'delta_JF', 'new_target_loss'] if 'new_target_loss' in worst.columns else ['config_id', 'sequence', 'candidate_JF', 'reference_JF', 'delta_JF'])}

完整逐视频、逐对象和逐帧数据分别位于 `results/analysis/paired_video_metrics.csv`、`results/raw/track_a/quality/<Config>/object_metrics.csv` 和 `frame_metrics.csv`。

## 图件

![条件保留与质量](figures/fig_a1_condition_retention_quality.png)

![理论计算量与质量](figures/fig_a2_flops_quality.png)

![D3 与 D2 等预算配对差](figures/fig_a3_d3_minus_d2.png)

![D4 与 D1 等预算配对差](figures/fig_a4_d4_minus_d1.png)

![逐视频质量退化分布](figures/fig_a5_quality_degradation_distribution.png)

## 边界

本轮没有围绕 bedroom18 F14 调参，没有全面复测 SVD、QUEST、Prefetch、缓存或 Temporal Reuse。候选的在线 O1 Probe FLOPs 单独记录，未计入主路径压缩收益，也未宣称 O1 可部署。质量是否值得继续投入还必须与 Track B 的真实设备收益取交集。
"""
    (ROOT / "V3_FEASIBILITY_A_DAVIS_QUALITY.md").write_text(report_a, encoding="utf-8", newline="\n")

    joint_rows = configs[["config_id", "official_JF", "official_delta_JF_vs_E0", "main_qkpv_flops_reduction_vs_E0", "pareto_quality_vs_flops_reduction"]].copy()
    joint_rows["CPU_MA_Latency"] = "BLOCKED / NOT RUN"
    joint_rows["NPU_MA_Latency"] = "BLOCKED / NOT RUN"
    joint_rows["Available_Budget"] = "NOT COMPUTABLE"
    pareto = configs[configs["pareto_quality_vs_flops_reduction"]]["config_id"].tolist()
    report_c = f"""# EfficientSAM2 V3 — Track C：质量—性能联合决策

## 当前决策

**联合质量—性能可行交集：BLOCKED，尚不能判定。**

Track A 已提供真实 DAVIS 质量与理论主路径计算量；Track B 因当前 HDC 无目标而 BLOCKED，CPU/NPU 本轮均未执行。因此不能把理论 FLOPs 减少解释为 Mate 80 延迟收益，也不能在协议的情况 A–D 中作出有硬件依据的最终选择。

## 核心决策表

{markdown_table(joint_rows, ['config_id', 'official_JF', 'official_delta_JF_vs_E0', 'main_qkpv_flops_reduction_vs_E0', 'CPU_MA_Latency', 'NPU_MA_Latency', 'Available_Budget'], floatfmt='.5f')}

`Available_Budget = T_base − T_compact` 需要同设备、同路径、固定 ID 的配对实测；当前没有合法的 `T_base` 或 `T_compact`，故全部保持 NOT COMPUTABLE。

## 已成立与未成立的部分

- 质量探索性筛选通过项：**{', '.join(quality_pass) if quality_pass else '无'}**。
- 仅按真实 DAVIS 质量与理论 QK+PV 计算量构成的 Pareto 集合：**{', '.join(pareto)}**。这不是质量—实测性能 Pareto。
- 预登记“完整四层固定 ID 路径至少 10% 可重复延迟降低”：**NOT RUN**。
- CPU 性能边界：**BLOCKED / NOT RUN**。
- NPU 性能边界：**BLOCKED / NOT RUN**。
- 在线 Selector 部署收益：**未主张**；O1 仅为诊断参考。

## 对研究纪律的影响

不能因为硬件未连接而宣称“质量与硬件收益均不足”（情况 D），也不能因为理论 FLOPs 减少而宣称“存在明确可行交集”（情况 A）。当前合法结论是：质量边界已量化，硬件收益证据缺失，联合决策暂停。

## 唯一后续实验入口

连接 Mate 80 后，按 `V3_FEASIBILITY_B_HARDWARE.md` 的顺序先完成数值正确性，再对与 Track A 匹配的 E0/D2/D3/D1/D4 Shape 执行真实紧凑、零在线 Selector、单层及串行四层 ABBA 测量。完成后才更新本表的 CPU/NPU 延迟和 Available Budget，并作情况 A–D 决策。
"""
    (ROOT / "V3_FEASIBILITY_C_JOINT_DECISION.md").write_text(report_c, encoding="utf-8", newline="\n")
    write_json(ROOT / "manifests/report_generation.json", {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "generator_sha256": sha256_file(HERE / "generate_core_reports.py"),
        "config_summary_sha256": sha256_file(ROOT / "results/analysis/config_summary.csv"),
        "hardware_connection_sha256": sha256_file(ROOT / "results/validation/hardware/connection.json"),
        "quality_screen_candidates": quality_pass,
        "quality_flops_pareto_configs": pareto,
        "hardware_status": hardware["status"],
        "joint_decision": "BLOCKED" if hardware["status"] == "BLOCKED" else "REQUIRES_REVIEW",
    })
    print("Generated Track A and Track C core reports", flush=True)


if __name__ == "__main__":
    main()
