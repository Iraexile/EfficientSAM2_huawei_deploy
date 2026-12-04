"""Strict descriptive summaries for the frozen Phase B evaluation cases."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results" / "summary"

METRICS = [
    "score_rmse",
    "score_mae",
    "score_relative_l2",
    "query_spearman_mean",
    "query_spearman_min",
    "query_top128_token_recall_mean",
    "query_top128_token_recall_min",
    "query_top8_block_recall_mean",
    "query_top8_block_recall_min",
    "global_condition_mass_top128_block_recall",
    "global_condition_mass_spearman",
    "global_block_mean_absolute_rank_error",
    "global_block_max_absolute_rank_error",
    "query_relative_l2_p50",
    "query_relative_l2_p90",
    "query_relative_l2_p99",
    "query_relative_l2_max",
    "query_max_score_signed_bias_mean",
    "query_max_score_absolute_error_mean",
    "query_max_score_absolute_error_max",
    "query_min_score_signed_bias_mean",
    "svd_energy_retention",
    "joint_saliency_concentration",
]


def summarize_long(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(group_columns, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if not len(values):
                continue
            rows.append({
                **dict(zip(group_columns, keys)),
                "metric": metric,
                "n": len(values),
                "mean": values.mean(),
                "std": values.std(ddof=1) if len(values) > 1 else 0.0,
                "p50": np.median(values),
                "min": values.min(),
                "max": values.max(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    scores = pd.read_csv(SUMMARY / "phase_b_score_metrics.csv")
    transforms = pd.read_csv(SUMMARY / "phase_b_transform_checks.csv")
    assert len(scores) == 108
    assert len(scores[["frame", "layer"]].drop_duplicates()) == 18
    assert set(scores["method"]) == {"B0", "B1", "B2"}
    assert set(scores["rank"]) == {32, 64}
    assert bool(transforms["allclose_atol_1e-4_rtol_1e-4"].all())
    assert bool(transforms["finite"].all())

    overall = summarize_long(scores, ["method", "rank"])
    by_layer = summarize_long(scores, ["method", "rank", "layer"])
    overall.to_csv(SUMMARY / "phase_b_metric_summary.csv", index=False, lineterminator="\n")
    by_layer.to_csv(SUMMARY / "phase_b_metric_summary_by_layer.csv", index=False, lineterminator="\n")

    key_columns = ["frame", "layer", "rank"]
    b1 = scores[scores["method"] == "B1"].set_index(key_columns)
    b2 = scores[scores["method"] == "B2"].set_index(key_columns)
    assert b1.index.equals(b2.index)
    paired = b2[METRICS] - b1[METRICS]
    paired.columns = [f"b2_minus_b1__{column}" for column in paired.columns]
    paired = paired.reset_index()
    paired.to_csv(SUMMARY / "phase_b_paired_b2_minus_b1.csv", index=False, lineterminator="\n")

    worst = scores.sort_values("score_relative_l2", ascending=False).head(12).copy()
    worst.to_csv(SUMMARY / "phase_b_worst_relative_l2_cases.csv", index=False, lineterminator="\n")
    transform_summary = transforms.groupby("role").agg(
        n=("frame", "size"),
        max_absolute_error=("max_absolute_error", "max"),
        max_relative_l2=("relative_l2", "max"),
    ).reset_index()
    transform_summary.to_csv(SUMMARY / "phase_b_transform_summary.csv", index=False, lineterminator="\n")

    facts = {
        "overall": overall.to_dict(orient="records"),
        "by_layer_relative_l2": by_layer[by_layer["metric"] == "score_relative_l2"].to_dict(orient="records"),
        "b2_minus_b1": [
            {
                "rank": int(rank),
                "score_relative_l2_mean": float(group["b2_minus_b1__score_relative_l2"].mean()),
                "score_relative_l2_negative_count": int((group["b2_minus_b1__score_relative_l2"] < 0).sum()),
                "query_relative_l2_max_mean_delta": float(group["b2_minus_b1__query_relative_l2_max"].mean()),
                "query_top128_token_recall_mean_delta": float(group["b2_minus_b1__query_top128_token_recall_mean"].mean()),
                "query_top8_block_recall_mean_delta": float(group["b2_minus_b1__query_top8_block_recall_mean"].mean()),
                "global_condition_mass_top128_block_recall_mean_delta": float(group["b2_minus_b1__global_condition_mass_top128_block_recall"].mean()),
                "n": len(group),
            }
            for rank, group in paired.groupby("rank")
        ],
        "worst_relative_l2_case": json.loads(worst.iloc[0].to_json()),
        "transform_summary": transform_summary.to_dict(orient="records"),
        "inferential_tests_performed": False,
        "same_video_exploratory_validation_only": True,
    }
    (SUMMARY / "phase_b_analysis_facts.json").write_text(
        json.dumps(facts, indent=2, ensure_ascii=False, allow_nan=False, default=lambda value: value.item()),
        encoding="utf-8",
    )

    primary_metrics = [
        "score_relative_l2", "query_spearman_mean", "query_top128_token_recall_mean",
        "query_top8_block_recall_mean", "global_condition_mass_top128_block_recall",
        "global_condition_mass_spearman", "query_relative_l2_max",
    ]
    compact = overall[overall["metric"].isin(primary_metrics)].copy()
    print(compact.to_string(index=False))
    print("\nB2-B1 paired deltas, mean over 18 cases per rank:")
    delta_columns = [
        "rank", "b2_minus_b1__score_relative_l2", "b2_minus_b1__query_spearman_mean",
        "b2_minus_b1__query_top128_token_recall_mean", "b2_minus_b1__query_top8_block_recall_mean",
        "b2_minus_b1__global_condition_mass_top128_block_recall",
    ]
    print(paired.groupby("rank")[delta_columns[1:]].mean().reset_index().to_string(index=False))
    print("\nTransform summary:")
    print(transform_summary.to_string(index=False))


if __name__ == "__main__":
    main()
