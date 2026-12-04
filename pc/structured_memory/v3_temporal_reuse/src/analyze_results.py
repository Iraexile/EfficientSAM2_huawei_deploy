"""Strict descriptive summaries for MVP04; no inferential statistics or figures."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .mvp03_bridge import MVP03  # noqa: F401
from v3_mvp03_src.io_utils import write_json

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results" / "summary"
POLICIES = {
    key: tuple(value) for key, value in json.loads(
        (HERE / "configs" / "temporal_reuse.json").read_text(encoding="utf-8")
    )["refresh_schedules"].items()
}
METRICS = [
    "recall_at_128", "jaccard", "retained_condition_mass", "global_mass_loss",
    "query_mass_loss_p90", "query_mass_loss_p99", "query_mass_loss_max",
    "output_relative_l2", "output_relative_l2_to_current_trace",
    "theoretical_amortized_selector_cuda_ms_per_frame_including_cold_start",
]


def describe(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        for metric in METRICS:
            values = group[metric].astype(float)
            rows.append({
                **dict(zip(groups, keys)), "metric": metric, "n": len(values),
                "mean": values.mean(), "std": values.std(ddof=1), "p50": values.median(),
                "min": values.min(), "max": values.max(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    metrics = pd.read_csv(SUMMARY / "temporal_reuse_metrics.csv")
    overall = describe(metrics, ["demand_trace", "reuse_policy"])
    by_layer = describe(metrics, ["demand_trace", "reuse_policy", "layer"])
    by_age = describe(metrics, ["demand_trace", "reuse_policy", "frames_since_refresh"])
    overall.to_csv(SUMMARY / "temporal_reuse_summary.csv", index=False)
    by_layer.to_csv(SUMMARY / "temporal_reuse_by_layer.csv", index=False)
    by_age.to_csv(SUMMARY / "temporal_reuse_by_age.csv", index=False)
    metrics.loc[metrics["frame"] == 14].to_csv(SUMMARY / "temporal_reuse_f14.csv", index=False)

    worst = []
    for (trace, policy), group in metrics.groupby(["demand_trace", "reuse_policy"]):
        for metric, mode in [
            ("recall_at_128", "min"), ("retained_condition_mass", "min"),
            ("query_mass_loss_max", "max"), ("output_relative_l2", "max"),
            ("output_relative_l2_to_current_trace", "max"),
        ]:
            value = getattr(group[metric], mode)()
            selected = group.loc[group[metric] == value].iloc[0]
            worst.append({
                "demand_trace": trace, "reuse_policy": policy, "metric": metric,
                "worst_value": value, "frame": int(selected["frame"]), "layer": int(selected["layer"]),
                "selection_source_frame": int(selected["selection_source_frame"]),
                "frames_since_refresh": int(selected["frames_since_refresh"]),
            })
    pd.DataFrame(worst).to_csv(SUMMARY / "temporal_reuse_worst_cases.csv", index=False)

    pivot = overall.loc[overall["metric"] == "recall_at_128"].pivot(
        index="reuse_policy", columns="demand_trace", values="mean"
    )
    output_pivot = overall.loc[overall["metric"] == "output_relative_l2"].pivot(
        index="reuse_policy", columns="demand_trace", values="mean"
    )
    cost_pivot = overall.loc[
        overall["metric"] == "theoretical_amortized_selector_cuda_ms_per_frame_including_cold_start"
    ].pivot(index="reuse_policy", columns="demand_trace", values="mean")
    facts = {
        "primary_question": "Can less frequent Selector refresh reuse important Blocks without unacceptable current-set, Mass, or compact-output degradation?",
        "unit_of_analysis": "One frozen Frame x Layer Case within one Trace and fixed refresh schedule; technical cases, not independent videos",
        "row_count": len(metrics), "overall_group_n": 33, "by_layer_group_n": 11,
        "policies": {key: list(value) for key, value in POLICIES.items()},
        "mean_recall_at_128": pivot.to_dict(),
        "mean_output_relative_l2_to_full": output_pivot.to_dict(),
        "mean_theoretical_amortized_selector_cuda_ms_per_frame": cost_pivot.to_dict(),
        "f14_row_count": len(metrics.loc[metrics["frame"] == 14]),
        "no_inferential_statistics": True,
        "no_cross_video_generalization": True,
        "no_new_profiling_or_video": True,
        "figures_generated": False,
    }
    write_json(SUMMARY / "temporal_reuse_analysis_facts.json", facts)
    display = overall.loc[overall["metric"].isin([
        "recall_at_128", "retained_condition_mass", "global_mass_loss", "output_relative_l2",
        "output_relative_l2_to_current_trace", "theoretical_amortized_selector_cuda_ms_per_frame_including_cold_start",
    ])]
    print(display.to_string(index=False))
    print("\nF14 Recall/Output:")
    print(metrics.loc[metrics["frame"] == 14, [
        "demand_trace", "reuse_policy", "layer", "selection_source_frame", "recall_at_128",
        "retained_condition_mass", "query_mass_loss_max", "output_relative_l2", "output_relative_l2_to_current_trace",
    ]].to_string(index=False))
    print("\nWorst cases:")
    print(pd.DataFrame(worst).to_string(index=False))


if __name__ == "__main__":
    main()
