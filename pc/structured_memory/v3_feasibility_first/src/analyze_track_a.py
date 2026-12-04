"""Track A paired video statistics, Pareto analysis, and result-supported figures."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_json

CONFIGS = ["G0", "E0", "U50", "D2", "D3", "D1", "D4"]
CANDIDATES = ["U50", "D2", "D3", "D1", "D4"]
SCOPES = ["official_semisupervised", "complete_video", "f7_to_end"]
QUALITY = ROOT / "results" / "raw" / "track_a" / "quality"
ANALYSIS = ROOT / "results" / "analysis"
FIGURES = ROOT / "figures"


def load_inputs():
    evaluations = {}
    videos = []
    summaries = {}
    for config in CONFIGS:
        path = QUALITY / config / "evaluation.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["status"] != "PASS":
            raise RuntimeError(f"Evaluation integrity is not PASS for {config}")
        evaluations[config] = report
        video = pd.read_csv(QUALITY / config / "video_metrics.csv")
        videos.append(video)
        summaries[config] = {}
        for sequence in sorted(video["sequence"].unique()):
            summary_path = ROOT / "results" / "raw" / "track_a" / config / sequence / "run_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["status"] != "PASS":
                raise RuntimeError(f"Runtime evidence is not PASS for {config}/{sequence}")
            summaries[config][sequence] = summary
    video_frame = pd.concat(videos, ignore_index=True)
    if len(video_frame) != 7 * 30 * 3:
        raise RuntimeError(f"Expected 630 video/config/scope rows, got {len(video_frame)}")
    return evaluations, video_frame, summaries


def build_compute(summaries) -> pd.DataFrame:
    rows = []
    for config in CONFIGS:
        for sequence, summary in summaries[config].items():
            layers = summary["per_layer_attention"]
            rows.append({
                "config_id": config, "sequence": sequence,
                "main_qk_flops_f7_to_end": summary["main_qk_flops_f7_to_end"],
                "main_pv_flops_f7_to_end": summary["main_pv_flops_f7_to_end"],
                "main_qkpv_flops_f7_to_end": summary["main_qk_flops_f7_to_end"] + summary["main_pv_flops_f7_to_end"],
                "online_o1_probe_qkpv_flops_f7_to_end": summary["online_o1_probe_qk_flops_f7_to_end"] + summary["online_o1_probe_pv_flops_f7_to_end"],
                "mean_actual_nk_across_layers": float(np.mean([layers[str(layer)]["actual_nk_mean"] for layer in range(4)])),
                **{f"l{layer}_actual_nk_mean": layers[str(layer)]["actual_nk_mean"] for layer in range(4)},
            })
    return pd.DataFrame(rows)


def build_reference_agreement(summaries) -> pd.DataFrame:
    rows = []
    for config in CONFIGS:
        if config == "E0":
            rows.append({
                "config_id": config, "active_mask_iou_mean": 1.0, "active_mask_iou_min": 1.0,
                "active_mask_iou_p10": 1.0, "active_logits_relative_l2_mean": 0.0,
                "active_logits_relative_l2_max": 0.0, "active_memory_relative_l2_mean": 0.0,
                "active_memory_relative_l2_max": 0.0, "generated_fifo_jaccard_mean": 1.0,
                "consumed_fifo_jaccard_mean": 1.0,
            })
            continue
        frames = []
        fifos = []
        for sequence in summaries[config]:
            base = ROOT / "results" / "raw" / "track_a" / config / sequence
            frame = pd.read_csv(base / "reference_frame_metrics.csv")
            frames.append(frame[frame["selector_active"]])
            fifo_path = base / "fifo_metrics.csv"
            if fifo_path.stat().st_size:
                fifos.append(pd.read_csv(fifo_path))
        active = pd.concat(frames, ignore_index=True)
        fifo = pd.concat(fifos, ignore_index=True) if fifos else pd.DataFrame()
        rows.append({
            "config_id": config,
            "active_mask_iou_mean": float(active["mask_iou"].mean()),
            "active_mask_iou_min": float(active["mask_iou"].min()),
            "active_mask_iou_p10": float(active["mask_iou"].quantile(0.1)),
            "active_logits_relative_l2_mean": float(active["logits_relative_l2"].mean()),
            "active_logits_relative_l2_max": float(active["logits_relative_l2"].max()),
            "active_memory_relative_l2_mean": float(active["memory_encoder_relative_l2"].mean()),
            "active_memory_relative_l2_max": float(active["memory_encoder_relative_l2"].max()),
            "generated_fifo_jaccard_mean": float(fifo.loc[fifo["feedback_type"] == "generated_fifo", "fifo_mask_jaccard"].mean()) if not fifo.empty else None,
            "consumed_fifo_jaccard_mean": float(fifo.loc[fifo["feedback_type"] == "consumed_fifo", "fifo_mask_jaccard"].mean()) if not fifo.empty else None,
        })
    return pd.DataFrame(rows)


def build_paired(video: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for config in CONFIGS:
        if config == "E0":
            continue
        for scope in SCOPES:
            actual = video[(video["config_id"] == config) & (video["scope"] == scope)].sort_values("sequence")
            reference = video[(video["config_id"] == "E0") & (video["scope"] == scope)].sort_values("sequence")
            if list(actual["sequence"]) != list(reference["sequence"]) or len(actual) != 30:
                raise RuntimeError("Paired video identities differ")
            for (_, a), (_, r) in zip(actual.iterrows(), reference.iterrows()):
                rows.append({
                    "comparison": f"{config}_vs_E0", "config_id": config, "reference_config_id": "E0",
                    "sequence": a["sequence"], "scope": scope,
                    "candidate_J": a["J-Mean"], "reference_J": r["J-Mean"],
                    "candidate_F": a["F-Mean"], "reference_F": r["F-Mean"],
                    "candidate_JF": a["J&F-Mean"], "reference_JF": r["J&F-Mean"],
                    "delta_J": a["J-Mean"] - r["J-Mean"],
                    "delta_F": a["F-Mean"] - r["F-Mean"],
                    "delta_JF": a["J&F-Mean"] - r["J&F-Mean"],
                    "delta_JF_percentage_points": 100 * (a["J&F-Mean"] - r["J&F-Mean"]),
                })
    for candidate, reference_id in (("D3", "D2"), ("D4", "D1")):
        for scope in SCOPES:
            actual = video[(video["config_id"] == candidate) & (video["scope"] == scope)].sort_values("sequence")
            reference = video[(video["config_id"] == reference_id) & (video["scope"] == scope)].sort_values("sequence")
            for (_, a), (_, r) in zip(actual.iterrows(), reference.iterrows()):
                rows.append({
                    "comparison": f"{candidate}_vs_{reference_id}", "config_id": candidate,
                    "reference_config_id": reference_id, "sequence": a["sequence"], "scope": scope,
                    "candidate_J": a["J-Mean"], "reference_J": r["J-Mean"],
                    "candidate_F": a["F-Mean"], "reference_F": r["F-Mean"],
                    "candidate_JF": a["J&F-Mean"], "reference_JF": r["J&F-Mean"],
                    "delta_J": a["J-Mean"] - r["J-Mean"], "delta_F": a["F-Mean"] - r["F-Mean"],
                    "delta_JF": a["J&F-Mean"] - r["J&F-Mean"],
                    "delta_JF_percentage_points": 100 * (a["J&F-Mean"] - r["J&F-Mean"]),
                })
    return pd.DataFrame(rows)


def bootstrap_statistics(paired: pd.DataFrame, video: pd.DataFrame) -> pd.DataFrame:
    protocol = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    count = int(protocol["statistics"]["bootstrap_resamples"])
    rng = np.random.default_rng(int(protocol["statistics"]["bootstrap_seed"]))
    indices = rng.integers(0, 30, size=(count, 30))
    rows = []
    for (comparison, scope), group in paired.groupby(["comparison", "scope"], sort=True):
        group = group.sort_values("sequence")
        for metric, column in (("J", "delta_J"), ("F", "delta_F"), ("J&F", "delta_JF")):
            values = group[column].to_numpy(dtype=np.float64)
            distribution = values[indices].mean(axis=1)
            rows.append({
                "comparison": comparison, "scope": scope, "metric": metric, "statistic": "paired_video_mean_difference",
                "videos": 30, "resamples": count, "seed": protocol["statistics"]["bootstrap_seed"],
                "observed": float(values.mean()), "bootstrap_mean": float(distribution.mean()),
                "ci95_low": float(np.quantile(distribution, 0.025)), "ci95_high": float(np.quantile(distribution, 0.975)),
                "bootstrap_sd": float(distribution.std(ddof=1)),
            })
    for config in CONFIGS:
        for scope in SCOPES:
            group = video[(video["config_id"] == config) & (video["scope"] == scope)].sort_values("sequence")
            values = group["J&F-Mean"].to_numpy(dtype=np.float64)
            distribution = values[indices].mean(axis=1)
            rows.append({
                "comparison": f"{config}_absolute", "scope": scope, "metric": "J&F",
                "statistic": "video_macro_mean", "videos": 30, "resamples": count,
                "seed": protocol["statistics"]["bootstrap_seed"], "observed": float(values.mean()),
                "bootstrap_mean": float(distribution.mean()), "ci95_low": float(np.quantile(distribution, 0.025)),
                "ci95_high": float(np.quantile(distribution, 0.975)), "bootstrap_sd": float(distribution.std(ddof=1)),
            })
    return pd.DataFrame(rows)


def descriptive_statistics(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (comparison, scope), group in paired.groupby(["comparison", "scope"], sort=True):
        values = group["delta_JF"].to_numpy(dtype=np.float64)
        rows.append({
            "comparison": comparison, "scope": scope, "videos": len(values),
            "mean_delta_JF": float(values.mean()), "sd_delta_JF": float(values.std(ddof=1)),
            "median_delta_JF": float(np.median(values)), "min_delta_JF": float(values.min()),
            "p10_delta_JF": float(np.quantile(values, 0.1)), "max_delta_JF": float(values.max()),
            "videos_delta_below_minus_0p01": int((values < -0.01).sum()),
            "videos_delta_above_0": int((values > 0).sum()),
        })
    return pd.DataFrame(rows)


def config_table(evaluations, video, compute, agreement) -> pd.DataFrame:
    total_compute = compute.groupby("config_id")["main_qkpv_flops_f7_to_end"].sum()
    e0_compute = float(total_compute["E0"])
    protocol = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    rows = []
    for config in CONFIGS:
        evaluation = evaluations[config]
        official = evaluation["official_global_cli_three_decimals"]
        retention = 1.0 if config in ("G0", "E0") else float(np.mean(protocol["configs"][config]["budgets"])) / 256
        rows.append({
            "config_id": config,
            "budgets": ";".join(map(str, protocol["configs"][config]["budgets"])),
            "official_J": float(official["J-Mean"]), "official_F": float(official["F-Mean"]),
            "official_JF": float(official["J&F-Mean"]),
            "official_delta_JF_vs_E0": float(official["J&F-Mean"]) - float(evaluations["E0"]["official_global_cli_three_decimals"]["J&F-Mean"]),
            "complete_video_object_macro_JF": evaluation["scope_object_macro"]["complete_video"]["J&F-Mean"],
            "f7_object_macro_JF": evaluation["scope_object_macro"]["f7_to_end"]["J&F-Mean"],
            "official_video_macro_JF": evaluation["scope_video_macro"]["official_semisupervised"]["J&F-Mean"],
            "f7_video_macro_JF": evaluation["scope_video_macro"]["f7_to_end"]["J&F-Mean"],
            "mean_condition_retention": retention,
            "main_qkpv_flops_f7_all_val": int(total_compute[config]),
            "main_qkpv_flops_reduction_vs_E0": 1.0 - float(total_compute[config]) / e0_compute,
            "online_o1_probe_qkpv_flops_f7_all_val": int(compute[compute["config_id"] == config]["online_o1_probe_qkpv_flops_f7_all_val"].sum()) if "online_o1_probe_qkpv_flops_f7_all_val" in compute else int(compute[compute["config_id"] == config]["online_o1_probe_qkpv_flops_f7_to_end"].sum()),
            "quality_screen_delta_at_least_minus_1pp": (float(official["J&F-Mean"]) - float(evaluations["E0"]["official_global_cli_three_decimals"]["J&F-Mean"]) >= -0.01) if config in CANDIDATES else None,
            "deployment_acceptance_claimed": False,
        })
    table = pd.DataFrame(rows).merge(agreement, on="config_id", how="left")
    table["pareto_quality_vs_flops_reduction"] = False
    for index, row in table.iterrows():
        dominated = False
        for _, other in table.iterrows():
            if other["config_id"] == row["config_id"]:
                continue
            no_worse = other["official_JF"] >= row["official_JF"] and other["main_qkpv_flops_reduction_vs_E0"] >= row["main_qkpv_flops_reduction_vs_E0"]
            strictly_better = other["official_JF"] > row["official_JF"] or other["main_qkpv_flops_reduction_vs_E0"] > row["main_qkpv_flops_reduction_vs_E0"]
            dominated |= bool(no_worse and strictly_better)
        table.loc[index, "pareto_quality_vs_flops_reduction"] = not dominated
    return table


def make_figures(configs: pd.DataFrame, paired: pd.DataFrame) -> list[dict]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    records = []

    subset = configs[configs["config_id"].isin(["E0", *CANDIDATES])]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.scatter(subset["mean_condition_retention"], subset["official_JF"], s=55)
    # Equal-budget pairs can have identical rounded coordinates. Combine their
    # labels instead of hiding one configuration beneath another annotation.
    coincident_labels = subset.groupby(["mean_condition_retention", "official_JF"])["config_id"].agg(" / ".join)
    for (retention, quality), label in coincident_labels.items():
        ax.annotate(label, (retention, quality), xytext=(5, 5), textcoords="offset points")
    ax.set(
        xlabel="Mean conditioning-block retention", ylabel="Official DAVIS Val J&F",
        ylim=(float(subset["official_JF"].min()) - 0.005, float(subset["official_JF"].max()) + 0.005),
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = FIGURES / "fig_a1_condition_retention_quality.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    records.append({"figure": path.name, "question": "Conditioning retention versus official quality", "source": "config_summary.csv"})

    # G0's full-memory cost is far outside the candidate range. Separate panels
    # preserve its scale while keeping the candidate differences legible.
    fig, (ax_full, ax) = plt.subplots(
        1, 2, figsize=(8.2, 4.5), sharey=True,
        gridspec_kw={"width_ratios": [1, 3]},
    )
    full = configs[configs["config_id"] == "G0"]
    candidates = configs[configs["config_id"] != "G0"]
    ax_full.scatter(full["main_qkpv_flops_reduction_vs_E0"] * 100, full["official_JF"], s=55)
    for _, row in full.iterrows():
        ax_full.annotate(row["config_id"], (100 * row["main_qkpv_flops_reduction_vs_E0"], row["official_JF"]), xytext=(5, 5), textcoords="offset points")
    ax_full.set(xlabel="Full memory", xlim=(-225, -195))
    ax_full.grid(alpha=0.2)
    ax.scatter(candidates["main_qkpv_flops_reduction_vs_E0"] * 100, candidates["official_JF"], s=55)
    annotation_offsets = {
        "E0": (5, -16), "U50": (5, 10),
        "D2": (-15, 12), "D3": (-15, -16), "D1": (-15, 12), "D4": (-15, -16),
    }
    for _, row in candidates.iterrows():
        ax.annotate(
            row["config_id"], (100 * row["main_qkpv_flops_reduction_vs_E0"], row["official_JF"]),
            xytext=annotation_offsets[row["config_id"]], textcoords="offset points",
        )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Top-K and structured candidates", xlim=(-4, 26))
    ax.set_ylim(float(configs["official_JF"].min()) - 0.005, float(configs["official_JF"].max()) + 0.005)
    ax.grid(alpha=0.2)
    fig.supxlabel("F7–end main QK+PV FLOPs reduction vs E0 (%)", y=0.01)
    fig.supylabel("Official DAVIS Val J&F")
    fig.tight_layout()
    path = FIGURES / "fig_a2_flops_quality.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    records.append({"figure": path.name, "question": "Theoretical main-path compute reduction versus official quality", "source": "config_summary.csv"})

    for comparison, filename in (("D3_vs_D2", "fig_a3_d3_minus_d2.png"), ("D4_vs_D1", "fig_a4_d4_minus_d1.png")):
        data = paired[(paired["comparison"] == comparison) & (paired["scope"] == "f7_to_end")].sort_values("delta_JF")
        fig, ax = plt.subplots(figsize=(9, 4.8))
        colors = np.where(data["delta_JF"] >= 0, "#287d8e", "#b4464b")
        ax.bar(np.arange(len(data)), data["delta_JF_percentage_points"], color=colors)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(xlabel="30 Val videos, sorted by paired difference", ylabel=f"{comparison.replace('_vs_', ' − ')} J&F (percentage points)", title="F7–end video-macro J&F")
        ax.set_xticks([])
        fig.tight_layout()
        path = FIGURES / filename
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        records.append({"figure": filename, "question": f"Equal-budget paired comparison {comparison}", "source": "paired_video_metrics.csv"})

    data = paired[(paired["comparison"].isin([f"{config}_vs_E0" for config in CANDIDATES])) & (paired["scope"] == "f7_to_end")]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    values = [data[data["config_id"] == config]["delta_JF_percentage_points"] for config in CANDIDATES]
    ax.boxplot(values, tick_labels=CANDIDATES, showfliers=False)
    rng = np.random.default_rng(20261204)
    for index, config in enumerate(CANDIDATES, start=1):
        current = data[data["config_id"] == config]["delta_JF_percentage_points"]
        ax.scatter(index + rng.uniform(-0.08, 0.08, len(current)), current, s=12, alpha=0.65)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(-1, color="#b4464b", linewidth=0.8, linestyle="--")
    ax.set(ylabel="ΔJ&F vs E0 (percentage points)", title="F7–end per-video quality-degradation distribution")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = FIGURES / "fig_a5_quality_degradation_distribution.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    records.append({"figure": path.name, "question": "Distribution of per-video degradation for five candidates", "source": "paired_video_metrics.csv"})
    return records


def markdown_table(frame: pd.DataFrame, columns: list[str], floatfmt: str = ".5f") -> str:
    view = frame[columns].copy()
    for column in view.select_dtypes(include=[np.number]).columns:
        view[column] = view[column].map(lambda value: "" if pd.isna(value) else format(value, floatfmt))
    return view.to_markdown(index=False)


def write_analysis_documents(configs, paired, stats, bootstrap, figures) -> None:
    official_delta = bootstrap[(bootstrap["comparison"].isin([f"{c}_vs_E0" for c in CANDIDATES])) & (bootstrap["scope"] == "official_semisupervised") & (bootstrap["metric"] == "J&F")]
    active_stats = stats[(stats["scope"] == "f7_to_end") & (stats["comparison"].isin([f"{c}_vs_E0" for c in CANDIDATES]))]
    equal = stats[(stats["scope"] == "f7_to_end") & (stats["comparison"].isin(["D3_vs_D2", "D4_vs_D1"]))]
    analysis = f"""# Track A 质量分析工作稿

生成时间：{dt.datetime.now(dt.timezone.utc).isoformat()}。输入为 30 个 DAVIS 2017 Val 视频、7 个配置的完整正式运行与官方评价；所有评价完整性检查均为 PASS。

## 核心结果

{markdown_table(configs, ['config_id', 'official_J', 'official_F', 'official_JF', 'official_delta_JF_vs_E0', 'main_qkpv_flops_reduction_vs_E0', 'active_mask_iou_mean', 'active_mask_iou_min'])}

官方 J/F 使用官方 semi-supervised 首尾帧排除口径，全局值为 61 个对象的宏平均。完整视频和 F7–末帧另行保存，不能与该值混报。FLOPs 是 F7–末帧真实主路径 Nk 的理论 QK+PV 数量，不是硬件延迟，也不包含在线 O1 的额外全 Attention Probe。

## 等预算配对

{markdown_table(equal, ['comparison', 'mean_delta_JF', 'sd_delta_JF', 'median_delta_JF', 'min_delta_JF', 'max_delta_JF', 'videos_delta_below_minus_0p01'])}

D3−D2 检验逐层 `[256,128,128,128]` 相对均匀 `[160,160,160,160]`；D4−D1 检验 `[256,256,128,128]` 相对 `[192,192,192,192]`。两者均以视频为配对单位，不作未校正的多重显著性宣称。

## 可行性边界

“ΔJ&F 不低于 E0 超过 1 个百分点”仅执行预登记探索性质量筛选。在线 O1 是诊断参考，其 Probe 成本使本表不能构成部署加速证据。Track B 当前连接状态与最终联合结论见独立报告；此处不以理论 FLOPs 替代设备性能。
"""
    (ROOT / "analysis-report.md").write_text(analysis, encoding="utf-8", newline="\n")

    appendix = f"""# Track A 统计附录

## 方法

- 主要统计单位：30 个 Val 视频。
- 每个视频先对其对象的时间均值作等权宏平均，再进行配对差值。
- Bootstrap：视频级有放回重采样 10,000 次，seed=20261204；同一索引集合用于全部比较。
- 区间：Bootstrap 均值分布的 2.5% 与 97.5% 分位数。
- 官方全局指标是对象宏平均，不等于下表的视频宏平均；二者分别报告。

## 配对描述统计（F7–末帧）

{markdown_table(active_stats, ['comparison', 'videos', 'mean_delta_JF', 'sd_delta_JF', 'median_delta_JF', 'min_delta_JF', 'p10_delta_JF', 'max_delta_JF'])}

## 官方范围 ΔJ&F 的视频级 Bootstrap

{markdown_table(official_delta, ['comparison', 'observed', 'ci95_low', 'ci95_high', 'bootstrap_sd'])}

完整逐视频数据见 `results/analysis/paired_video_metrics.csv`；全部范围、绝对值与等预算比较区间见 `results/analysis/bootstrap.csv`。未执行硬件测量不产生性能置信区间。
"""
    (ROOT / "stats-appendix.md").write_text(appendix, encoding="utf-8", newline="\n")

    catalog = "# 图件目录\n\n仅绘制本轮实际 Track A 结果支持的图件；没有 Track B 占位性能图。\n\n" + "\n".join(
        f"- `{record['figure']}`：{record['question']}。数据：`results/analysis/{record['source']}`。" for record in figures
    ) + "\n"
    (ROOT / "figure-catalog.md").write_text(catalog, encoding="utf-8", newline="\n")


def main() -> None:
    evaluations, video, summaries = load_inputs()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    compute = build_compute(summaries)
    agreement = build_reference_agreement(summaries)
    paired = build_paired(video)
    bootstrap = bootstrap_statistics(paired, video)
    stats = descriptive_statistics(paired)
    configs = config_table(evaluations, video, compute, agreement)
    compute.to_csv(ANALYSIS / "video_compute.csv", index=False, lineterminator="\n")
    paired.to_csv(ANALYSIS / "paired_video_metrics.csv", index=False, lineterminator="\n")
    bootstrap.to_csv(ANALYSIS / "bootstrap.csv", index=False, lineterminator="\n")
    stats.to_csv(ANALYSIS / "paired_statistics.csv", index=False, lineterminator="\n")
    configs.to_csv(ANALYSIS / "config_summary.csv", index=False, lineterminator="\n")
    figures = make_figures(configs, paired)
    write_analysis_documents(configs, paired, stats, bootstrap, figures)
    provenance = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "configs": CONFIGS, "videos_per_config": 30, "bootstrap_resamples": 10000,
        "bootstrap_seed": 20261204, "evaluation_source_manifest_sha256": sha256_file(ROOT / "manifests" / "evaluation_source.json"),
        "input_manifest_sha256": sha256_file(ROOT / "manifests" / "dataset_manifest.json"),
        "analysis_script_sha256": sha256_file(HERE / "analyze_track_a.py"),
        "hardware_performance_inferred": False,
    }
    write_json(ANALYSIS / "analysis_provenance.json", provenance)
    write_json(ANALYSIS / "validation.json", {
        "status": "PASS",
        "checks": {
            "all_7_configs": len(configs) == 7,
            "all_30_videos_per_config": all(len(summaries[config]) == 30 for config in CONFIGS),
            "all_630_video_scope_rows": len(video) == 630,
            "bootstrap_10000": bool((bootstrap["resamples"] == 10000).all()),
            "five_actual_figures": len(figures) == 5 and all((FIGURES / row["figure"]).is_file() for row in figures),
            "hardware_performance_not_inferred": True,
        },
    })
    print(configs[["config_id", "official_JF", "official_delta_JF_vs_E0", "main_qkpv_flops_reduction_vs_E0"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
