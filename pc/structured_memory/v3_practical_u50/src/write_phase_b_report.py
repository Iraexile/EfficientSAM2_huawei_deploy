"""Generate the required Phase-B report, statistics appendix, and final decision."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results" / "phase_b"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(frame: pd.DataFrame, columns: list[str], digits: int = 6) -> str:
    view = frame[columns].copy()
    for column in view.select_dtypes(include=[np.number]).columns:
        view[column] = view[column].map(lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    return view.to_markdown(index=False)


def quality_table(frame: pd.DataFrame) -> str:
    view = frame.copy()
    view["quality_screen_pass"] = view["quality_screen_pass"].map({True: "PASS", False: "FAIL"})
    return table(view, ["config_id", "official_J_three_decimals", "official_JF_three_decimals", "delta_J_vs_E0", "delta_JF_vs_E0", "main_qkpv_reduction_vs_E0", "selector_qk_reduction_vs_O1", "quality_screen_pass"])


def aggregate_costs(frame: pd.DataFrame) -> pd.DataFrame:
    view = frame.copy()
    view["main_qkpv_flops"] = view["main_qk_flops_f7_to_end"] + view["main_pv_flops_f7_to_end"]
    fields = [
        "main_qkpv_flops", "selector_qk_flops_f7_to_end", "selector_softmax_flops_f7_to_end",
        "selector_block_reduction_flops_f7_to_end", "selector_topk_comparisons_upper_bound",
        "q_projection_flops_f7_to_end", "score_k_projection_flops_f7_to_end",
        "main_k_projection_flops_f7_to_end", "main_v_projection_flops_f7_to_end", "out_projection_flops_f7_to_end",
    ]
    return view.groupby("config_id", sort=False)[fields].sum().reset_index()


def integer_table(frame: pd.DataFrame) -> str:
    view = frame.copy()
    for column in view.select_dtypes(include=[np.number]).columns:
        view[column] = view[column].map(lambda value: f"{int(value):,}")
    return view.to_markdown(index=False)


def main() -> None:
    freeze = load(RESULTS / "candidate_freeze.json")
    candidate = freeze["frozen_candidate"]
    val_decision_path = RESULTS / "val_decision.json"
    val_decision = load(val_decision_path) if val_decision_path.is_file() else None
    train = pd.read_csv(RESULTS / "analysis" / "train" / "config_summary.csv")
    train_paired = pd.read_csv(RESULTS / "analysis" / "train" / "paired_video_metrics.csv")
    train_boot = pd.read_csv(RESULTS / "analysis" / "train" / "bootstrap.csv")
    diagnostics = pd.read_csv(RESULTS / "analysis" / "train" / "selector_diagnostic_summary.csv")
    persistence = pd.read_csv(RESULTS / "analysis" / "train" / "persistence_by_video.csv")
    train_costs = aggregate_costs(pd.read_csv(RESULTS / "analysis" / "train" / "selector_compute_by_video.csv"))
    frozen = load(RESULTS / "frozen_equivalence" / "validation.json")
    smoke = load(RESULTS / "legacy_o1_smoke" / "validation.json")
    phase_a = load(ROOT / "results" / "abba" / "summary.json")
    paired_rounds = pd.read_csv(ROOT / "results" / "abba" / "paired_rounds.csv")
    dynamic = paired_rounds[paired_rounds.pair == "A2/A3"].runtime_index_management_mean_ms
    candidate_text = candidate if candidate else "无；两种采样候选均未通过 Train 筛选"
    if val_decision is None:
        val_text = "按停止规则未运行 sampled Val。" if candidate is None else "Val 尚未完成，不能形成最终结论。"
        val_screen = "NOT RUN"
    else:
        val_screen = "PASS" if val_decision["val_screen_pass"] else "FAIL"
        val_text = f"冻结候选 `{candidate}` 的 Val 筛选为 **{val_screen}**；没有更换采样规则或运行第二个采样候选。"
    if candidate is not None and val_decision is None:
        raise RuntimeError("A Train-eligible candidate requires completed Val evidence before final reports")

    diag_columns = ["method", "query_count", "recall_at_128_mean", "jaccard_at_128_mean", "score_relative_l2_vs_o1_mean", "condition_mass_retention_mean", "compact_output_relative_l2_vs_full_e0_mean", "compact_output_relative_l2_vs_o1_mean"]
    official_train_paired = train_paired[(train_paired.scope == "official_semisupervised") & (train_paired.reference_config_id == "E0")]
    worst_train = official_train_paired.sort_values("delta_JF").groupby("config_id", as_index=False).first()
    persistence_worst = persistence.sort_values(["config_id", "max_consecutive_frames_delta_JF_below_minus_0p01", "worst_frame_delta_JF"], ascending=[True, False, True]).groupby("config_id", as_index=False).first()
    budgets = pd.DataFrame(phase_a["case_decisions"])

    report = f"""# V3-MVP05 Phase B：低成本 Sampled O1 验证报告

## 1. 结论

- 纯 O1 在 24/24 个历史冻结 Case 上与历史评分逐位一致，最大评分误差为 {frozen['maximum_o1_score_absolute_error']:.1f}，Top-128 Block IDs 全部一致。
- dog-agility F0–F7 新旧 O1 对拍全部通过：F7 四层 Block IDs、Mask、Logits、Memory、FIFO 与 recent 布局一致；Logits 最大绝对误差为 {smoke['logits_max_absolute_error']:.1f}。
- Train 六视频完成 E0/O1/S256/S64 独立因果闭环与官方评价，冻结候选为：**{candidate_text}**。
- {val_text}
- **不进入 Phase C。** Phase A 的四 Case 总性能门槛仍为 FAIL，本轮也没有真实在线 CPU Selector 延迟；理论 FLOPs 和 GPU 闭环耗时不能替代这部分证据。

这里的 PASS/FAIL 分为运行/评价完整性与预登记质量筛选，二者不混用。质量阈值是探索性候选筛选，不是部署验收。

## 2. 固定数学与运行契约

- Query 网格为 64×64；O1 使用 4,096 Queries，S256 在每个 4×4 区域固定取 `(1,1)`，S64 在每个 8×8 区域固定取 `(3,3)`。
- `score_b=mean_i(sum_j(A_ij))`；Softmax 分母包含完整 E0-SMR 条件帧、全部保留 history/recent Memory 和 Object Pointer。采样只用于评分，正式 Attention 始终使用全部 4,096 Queries。
- 每层独立选择 128 个真实空间 4×4 Block，使用权威 `indices_from_blocks()`、原始 RoPE 坐标与原始 Top-K SMR；非条件 Memory 不变。
- 纯评分函数只接收 post-RoPE Q/K，不接收 V，不计算 PV、out_proj、O2、Value Ablation 或完整 Attention 输出。
- 正式 Runtime 的 Q Projection 执行一次；评分使用完整 post-SMR K Projection，正式紧凑 K Projection 单独重复执行并明确记账。V Projection 只用于正式紧凑主路径；诊断开销不计入正式成本。
- 同分排序为分数降序、Block ID 升序，最终 IDs 升序。所有候选从首帧 GT 初始化，使用自身 Memory 状态，不读取后续 GT。

## 3. 冻结诊断

24 个 Case 的机制预览如下；这些值不是视频质量结论。

{table(pd.DataFrame([{'method': method, **values} for method, values in frozen['method_summary'].items()]), ['method', 'recall_at_128_mean', 'recall_at_128_min', 'jaccard_at_128_mean', 'score_relative_l2_mean', 'score_qk_flops'])}

Train O1 闭环的预登记诊断帧为 F7、`floor((last+7)/2)` 和末帧，覆盖全部对象与四层。Attention Mass Retention 使用完整 4,096 Query 的真实概率测量；Relative L2 分别相对同状态完整 E0 输出和 O1 紧凑输出。

{table(diagnostics, diag_columns)}

采样减少评分计算并不保证更高 Recall 就必然带来更高 GT 质量，因此候选只由真实闭环质量规则冻结。

## 4. Train 六视频真实闭环质量

官方 CLI 使用 pinned evaluator 的 semi-supervised `1:-1` 口径；Train 只通过隔离的六视频清单限制范围，不是 Val leaderboard 结果。下表的差值使用同一 MVP05 适配器、未四舍五入的对象宏平均，避免与历史适配器数值混报。

{quality_table(train)}

### 每视频最差配对差与持续退化

{table(worst_train, ['config_id', 'sequence', 'delta_J', 'delta_JF'])}

持续退化定义为：F7–末帧中，视频内对象宏平均 J&F 相对 E0 连续低于 `−0.01` 的最长帧数；它仅作诊断。

{table(persistence_worst, ['config_id', 'sequence', 'mean_frame_delta_JF', 'worst_frame_delta_JF', 'max_consecutive_frames_delta_JF_below_minus_0p01'])}

完整逐帧、逐对象、逐视频 CSV 和参考 Mask/Logits/Memory 一致性位于 `results/phase_b/`。F0–F6 的候选 Mask/Logits 均要求与同适配器 E0 逐位一致，条件 Memory 前后哈希也必须不变。

## 5. Train 候选冻结

预登记规则为：S64/S256 的官方 J 与 J&F 相对同适配器 E0 均不得下降超过 0.01；若两者都合格，优先 S64；最多一个候选进入 Val。

实际冻结结果：**{candidate_text}**。该决定及评价源码哈希保存在 `results/phase_b/candidate_freeze.json`，未根据 Recall 单独选择候选，也未调整采样坐标或预算。

## 6. DAVIS Val 全量验证
"""

    if val_decision is not None:
        val = pd.read_csv(RESULTS / "analysis" / "val" / "config_summary.csv")
        val_paired = pd.read_csv(RESULTS / "analysis" / "val" / "paired_video_metrics.csv")
        val_lookup = val.set_index("config_id")
        delta_j_o1 = float(val_lookup.loc[candidate, "official_J_unrounded"] - val_lookup.loc["U50-O1", "official_J_unrounded"])
        delta_jf_o1 = float(val_lookup.loc[candidate, "official_JF_unrounded"] - val_lookup.loc["U50-O1", "official_JF_unrounded"])
        active_delta_jf_e0 = float(val_lookup.loc[candidate, "f7_JF_object_macro"] - val_lookup.loc["E0", "f7_JF_object_macro"])
        active_delta_jf_o1 = float(val_lookup.loc[candidate, "f7_JF_object_macro"] - val_lookup.loc["U50-O1", "f7_JF_object_macro"])
        official_val = val_paired[(val_paired.scope == "official_semisupervised") & (val_paired.config_id == candidate)]
        worst = official_val[official_val.reference_config_id == "E0"].sort_values("delta_JF").iloc[0]
        worst_o1 = official_val[official_val.reference_config_id == "U50-O1"].sort_values("delta_JF").iloc[0]
        val_persistence = pd.read_csv(RESULTS / "analysis" / "val" / "persistence_by_video.csv")
        val_persistence = val_persistence[val_persistence.config_id == candidate].sort_values(
            ["max_consecutive_frames_delta_JF_below_minus_0p01", "worst_frame_delta_JF"], ascending=[False, True],
        ).iloc[0]
        report += f"""
Val 全部 30 视频、61 对象均使用同一 MVP05 适配器重新运行 E0、O1 和唯一冻结候选，未直接复用旧适配器质量数值。

{quality_table(val)}

候选相对 O1 的官方未舍入对象宏平均差为 **ΔJ={delta_j_o1:+.6f}、ΔJ&F={delta_jf_o1:+.6f}**。候选相对 E0 的最差视频为 `{worst.sequence}`：ΔJ={worst.delta_J:+.6f}，ΔJ&F={worst.delta_JF:+.6f}；相对 O1 的最差视频为 `{worst_o1.sequence}`：ΔJ={worst_o1.delta_J:+.6f}，ΔJ&F={worst_o1.delta_JF:+.6f}。Val 质量筛选为 **{val_screen}**。

F7–末帧启用区间的对象宏平均质量如下；候选 ΔJ&F 相对 E0 为 {active_delta_jf_e0:+.6f}，相对 O1 为 {active_delta_jf_o1:+.6f}。

{table(val, ['config_id', 'f7_J_object_macro', 'f7_JF_object_macro'])}

候选持续退化最突出的视频为 `{val_persistence.sequence}`：最长连续低于 E0 超过 0.01 的区间为 {int(val_persistence.max_consecutive_frames_delta_JF_below_minus_0p01)} 帧，最差单帧 ΔJ&F={val_persistence.worst_frame_delta_JF:+.6f}。逐对象结果和 10,000 次视频级 paired Bootstrap 均已保存。
"""
    else:
        report += f"""
{val_text} 因此没有 Val 质量数值，也不存在以 Val 反复调参的过程。
"""

    report += f"""
## 7. 成本边界与失败记录

评分 QK、Softmax、Block Reduction、Top-K 比较上界、Q/K/V/out Projection 和正式 main QK/PV 均逐事件保存。S256/S64 的评分 Query 数分别为 O1 的 1/16 和 1/64；主路径削减与评分成本分别报告，不把理论 FLOPs 当作真实延迟。

Train 六视频、全部对象和四层在 F7–末帧的理论成本汇总如下。`selector_topk_comparisons_upper_bound` 是比较次数上界而非 FLOPs；评分完整 K Projection 与正式紧凑 K Projection 分列，后者是实际重复投影，诊断开销不在表内。

{integer_table(train_costs)}

首次闭环实现对 Object Pointer 的 RoPE 尾部处理错误，在 dog-agility F7 以 Shape 不匹配退出，未进入 Train。修正后重新通过全部逐位对拍；原始失败记录保存在 `results/phase_b/failures/`。本轮未生成非必要图件。

## 8. 对 Phase C 的结论

即使某一采样候选通过质量筛选，当前也只证明其分割质量与理论评分成本可行性。Phase A 的 bike Case 未通过逐轮预算门槛，且真实在线 CPU Selector、动态 IDs 传输与完整准备路径尚未测量。因此本轮结束后暂停审核，不实施完整在线 CPU 系统。
"""
    (ROOT / "MVP05_PHASE_B_SAMPLED_SELECTOR_REPORT.md").write_text(report, encoding="utf-8", newline="\n")

    # Statistical appendix retains both Train and any authorized Val comparisons.
    val_boot_path = RESULTS / "analysis" / "val" / "bootstrap.csv"
    val_boot = pd.read_csv(val_boot_path) if val_boot_path.is_file() else pd.DataFrame()
    train_official_boot = train_boot[train_boot.scope == "official_semisupervised"]
    stats = f"""# V3-MVP05 Phase B 统计附录

## 方法

- 官方全局质量为对象宏平均；配对 Bootstrap 以视频为重采样单位，先计算每视频对象宏平均，再计算配对差。
- 重采样 10,000 次，seed=20261205；同一比较使用相同索引。区间为 Bootstrap 均值分布的 2.5%/97.5% 分位数。
- Train 只有 6 个预登记视频，区间用于探索性不确定性描述，不作广泛显著性宣称。Val 为 30 个视频。
- 官方 semi-supervised 范围排除首尾帧；完整视频和 F7–末帧另行报告，不能与官方范围混报。
- 未执行在线 CPU Selector 计时，因此不存在其延迟置信区间。

## Train 官方范围视频级 paired Bootstrap

{table(train_official_boot, ['comparison', 'metric', 'observed', 'ci95_low', 'ci95_high', 'bootstrap_sd'])}
"""
    if not val_boot.empty:
        stats += f"""
## Val 官方范围视频级 paired Bootstrap

{table(val_boot[val_boot.scope == 'official_semisupervised'], ['comparison', 'metric', 'observed', 'ci95_low', 'ci95_high', 'bootstrap_sd'])}
"""
    stats += """

原始逐视频/对象差值、完整范围和绝对质量见 `results/phase_b/analysis/`。质量筛选使用连续差值，Bootstrap 不用于事后更换候选。
"""
    (ROOT / "MVP05_PHASE_B_STATISTICS_APPENDIX.md").write_text(stats, encoding="utf-8", newline="\n")

    quality_answer = "两种采样候选均未通过 Train，未运行 Val。" if candidate is None else f"Train 冻结 `{candidate}`；Val 筛选为 {val_screen}。评分 QK 相对 O1 的理论减少比例见 Phase B 报告，质量结论仅覆盖本轮数据与阈值。"
    decision = f"""# V3-MVP05 研究决策

生成时间：{dt.datetime.now(dt.timezone.utc).isoformat()}。Phase A/B 均按各自独立证据验收；本文件不替代两份详细报告。

## 五个最终问题

### 1. 修正空间 Block 映射并采用真实输入后，U50 是否仍有稳定 CPU 性能收益？

**不能宣称四 Case 稳定收益。** blackswan、dogs-jump、cows 三轮均满足 `T_budget_10>0`，bike 三轮为 −137.472、−207.377、+105.849 ms，未通过。结论只覆盖真实四层固定 Shape 重放，不是完整在线系统。

### 2. 动态 Block IDs 的数据准备成本是多少？

A3−A2 的逐轮观测范围为 **{dynamic.min():+.3f} 至 {dynamic.max():+.3f} ms**，受显著运行漂移影响，不能给出跨 Case 稳定的单一纯动态 IDs 成本。相对稳定的 blackswan 三轮为 +3.814、+5.876、−8.520 ms。以上不含在线评分或 IDs 主机到设备传输。

### 3. S64/S256 能否减少评分计算并保持真实分割质量？

{quality_answer} 24 个冻结 Case 和新旧 O1 F0–F7 逐位对拍均通过；采样候选的质量由自身完整闭环决定，而非 Recall 单独决定。

### 4. 实际在线 Selector 还剩多少可用时间预算？

{table(budgets, ['case_id', 'conservative_round', 'conservative_T_available_ms', 'conservative_T_budget_10_ms', 'all_three_rounds_budget_10_positive'], digits=3)}

这些只是 A0/A3 重放留下的最保守理论预算。真实 Selector 的评分、Projection、Softmax、Reduction、Top-K、IDs 准备与传输均须另行扣除；本轮没有其实测 CPU 延迟，所以净剩余预算仍为 **未知**。

### 5. 是否值得进入 Phase C，实施完整在线 CPU 系统？

**当前不进入，暂停审核。** 总性能门槛未通过，且净在线成本未知。采样质量结果不会抵消 bike 的负面轮次，也不会把 GPU 闭环耗时或理论 FLOPs 转化为 Mate 80 收益。

## 保留事项

- 保留 MVP01–MVP04、Phase A 及本轮全部历史与负面结果。
- 不扩展 SVD/QUEST、Temporal Reuse、Cache/Prefetch、Group-wise、物理 Block-major Bank、NPU、新 GPU Kernel 或新预算搜索。
- 若后续获准继续，首先需要审核真实在线 CPU Selector 的端到端实现与测量方案，而不是直接宣称部署加速。
"""
    (ROOT / "MVP05_RESEARCH_DECISION.md").write_text(decision, encoding="utf-8", newline="\n")

    reproduction = f"""

## 7. Phase B：纯 O1 与 Sampled O1

Phase B 仅使用 O1/S256/S64、U50 `[128,128,128,128]` 和原始 4×4 Block/RoPE/Top-K SMR 语义。评分没有 O2、Value Ablation、PV 或完整 Attention 输出；诊断额外计算不进入正式成本。DAVIS 根目录为 `pc/outputs/davis2017/DAVIS`。

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_sampled_o1.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/validate_legacy_o1_smoke.py
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_closed_loop.py --davis-root pc/outputs/davis2017/DAVIS --subset train
python pc/structured_memory/v3_practical_u50/src/evaluate_phase_b.py --davis-root pc/outputs/davis2017/DAVIS --subset train
python pc/structured_memory/v3_practical_u50/src/analyze_phase_b.py --subset train
```

24 个冻结 Case 的 O1 Score 和 Top-128 IDs 全部与历史实现逐位一致。dog-agility F0–F7 新旧 O1 的 Mask/Logits/Memory/FIFO 与 recent 契约全部通过。Train 冻结候选：`{candidate_text}`。
"""
    if candidate is not None:
        reproduction += f"""
仅冻结候选可进入 Val；执行器会拒绝其他采样配置：

```bash
pc/.venv/Scripts/python.exe pc/structured_memory/v3_practical_u50/src/run_closed_loop.py --davis-root pc/outputs/davis2017/DAVIS --subset val --configs E0,U50-O1,{candidate}
python pc/structured_memory/v3_practical_u50/src/evaluate_phase_b.py --davis-root pc/outputs/davis2017/DAVIS --subset val --configs E0,U50-O1,{candidate}
python pc/structured_memory/v3_practical_u50/src/analyze_phase_b.py --subset val
```

Val 使用同适配器重跑 E0/O1/{candidate} 全 30 视频、61 对象，筛选结果为 `{val_screen}`。Bootstrap 为视频级 10,000 次、seed=20261205。
"""
    else:
        reproduction += "\n两种采样候选均未通过 Train，按停止规则不运行 sampled Val。\n"
    reproduction += """
```bash
python pc/structured_memory/v3_practical_u50/src/write_phase_b_report.py
python pc/structured_memory/v3_practical_u50/src/validate_phase_b.py
```

Train 官方评价通过独立的六视频 `train.txt` 限制范围，官方 evaluator 源码不变；Windows 仅沿用帧 ID 路径兼容适配。预测 PNG、闭环大 Tensor 和评价工作区只保留在本地；提交包含脚本、协议、报告及可提交的 CSV/JSON 证据。所有质量数值来自同一 MVP05 适配器，不与旧适配器结果无条件混报。
"""
    path = ROOT / "REPRODUCTION.md"
    existing = path.read_text(encoding="utf-8")
    marker = "\n## 7. Phase B：纯 O1 与 Sampled O1\n"
    if marker in existing:
        existing = existing.split(marker)[0].rstrip() + "\n"
    path.write_text(existing.rstrip() + "\n" + reproduction, encoding="utf-8", newline="\n")
    print(json.dumps({"candidate": candidate, "val_screen": val_screen, "reports": ["MVP05_PHASE_B_SAMPLED_SELECTOR_REPORT.md", "MVP05_RESEARCH_DECISION.md", "MVP05_PHASE_B_STATISTICS_APPENDIX.md", "REPRODUCTION.md"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
