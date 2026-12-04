"""Strict descriptive analysis for Phase C selection, bounds, replay and cost."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results" / "summary"
SELECTIONS = HERE / "results" / "raw" / "phase_c_selections"

REPLAY_METRICS = [
    "o1_recall_at_128", "block_jaccard", "condition_attention_mass", "selected_attention_mass",
    "retained_condition_mass", "excluded_global_mass", "query_mass_loss_p50",
    "query_mass_loss_p90", "query_mass_loss_p99", "query_mass_loss_max", "output_relative_l2",
    "output_rmse", "output_cosine_similarity", "output_query_relative_l2_p50",
    "output_query_relative_l2_p90", "output_query_relative_l2_p99", "output_query_relative_l2_max",
    "output_relative_l2_to_o1", "output_rmse_to_o1", "output_relative_l2_increment_vs_o1",
]
BOUND_METRICS = [
    "upper_bound_gap_mean", "upper_bound_gap_p50", "upper_bound_gap_p90", "upper_bound_gap_p99",
    "upper_bound_gap_min", "upper_bound_gap_max", "upper_bound_violation_count",
    "zero_tolerance_violation_count", "maximum_violation",
]
PAIRS = [
    ("X1_Q4096", "O1", "X1_target_vs_O1"),
    ("Q1_Q4096", "X1_Q4096", "Q1_full_quest_slack_Q4096"),
    ("Q1_Q64", "X1_Q64", "Q1_full_quest_slack_Q64"),
    ("Q2_B2r64_Q64", "X1_Q64", "Q2_low_rank_vs_true_Q64"),
    ("Q3_B2r64_Q64", "X1_Q64", "Q3_residual_vs_true_Q64"),
    ("Q3_B2r64_Q64", "Q2_B2r64_Q64", "Q3_vs_Q2_residual_increment"),
]


def summarize_long(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if not len(values):
                continue
            rows.append({
                **dict(zip(groups, keys)), "metric": metric, "n": len(values),
                "mean": values.mean(), "std": values.std(ddof=1) if len(values) > 1 else 0.0,
                "p50": np.median(values), "min": values.min(), "max": values.max(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    replay = pd.read_csv(SUMMARY / "phase_c_replay_metrics.csv")
    bounds = pd.read_csv(SUMMARY / "phase_c_bound_metrics.csv")
    costs = pd.read_csv(SUMMARY / "phase_c_selector_cost_summary.csv")
    invariance = pd.read_csv(SUMMARY / "phase_c_key_invariance.csv")
    assert len(replay) == 144 and len(bounds) == 72 and len(costs) == 12
    assert bool(invariance["post_rope_bitwise"].all() and invariance["pre_projection_condition_bitwise"].all())

    overall = summarize_long(replay, ["method"], REPLAY_METRICS)
    by_layer = summarize_long(replay, ["method", "layer"], REPLAY_METRICS)
    bound_summary = summarize_long(bounds, ["method"], BOUND_METRICS)
    overall.to_csv(SUMMARY / "phase_c_method_summary.csv", index=False, lineterminator="\n")
    by_layer.to_csv(SUMMARY / "phase_c_method_summary_by_layer.csv", index=False, lineterminator="\n")
    bound_summary.to_csv(SUMMARY / "phase_c_bound_summary.csv", index=False, lineterminator="\n")

    pair_rows = []
    for frame in (12, 13, 14, 15, 16, 17):
        for layer in (1, 2, 3):
            with np.load(SELECTIONS / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
                for candidate, reference, role in PAIRS:
                    a = set(source[f"{candidate}_blocks"].tolist())
                    b = set(source[f"{reference}_blocks"].tolist())
                    intersection = len(a & b)
                    pair_rows.append({
                        "frame": frame, "layer": layer, "candidate": candidate, "reference": reference,
                        "role": role, "recall_at_128": intersection / 128,
                        "jaccard": intersection / len(a | b),
                    })
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(SUMMARY / "phase_c_pairwise_selection.csv", index=False, lineterminator="\n")
    pair_summary = summarize_long(pairs, ["role"], ["recall_at_128", "jaccard"])
    pair_summary.to_csv(SUMMARY / "phase_c_pairwise_selection_summary.csv", index=False, lineterminator="\n")

    facts = {
        "overall": overall.to_dict(orient="records"),
        "by_layer": by_layer.to_dict(orient="records"),
        "bound_summary": bound_summary.to_dict(orient="records"),
        "pair_summary": pair_summary.to_dict(orient="records"),
        "cost_summary": costs.to_dict(orient="records"),
        "cost_combinations_over_phase_a_budget": int((costs["cuda_mean_minus_available_budget_ms"] > 0).sum()),
        "cost_combination_count": len(costs),
        "key_invariance_rows": len(invariance),
        "all_keys_bitwise_invariant": True,
        "worst_replay_relative_l2": json.loads(replay.sort_values("output_relative_l2", ascending=False).iloc[0].to_json()),
        "inferential_tests_performed": False,
        "random_baseline": "one fixed deterministic seed per case; not a random-distribution estimate",
        "same_video_exploratory_validation_only": True,
    }
    (SUMMARY / "phase_c_analysis_facts.json").write_text(
        json.dumps(facts, indent=2, ensure_ascii=False, allow_nan=False, default=lambda value: value.item()) + "\n",
        encoding="utf-8", newline="\n",
    )

    primary = overall[overall["metric"].isin([
        "o1_recall_at_128", "retained_condition_mass", "query_mass_loss_p99", "query_mass_loss_max",
        "output_relative_l2", "output_relative_l2_to_o1", "output_query_relative_l2_max",
    ])]
    print(primary.to_string(index=False))
    print("\nPairwise selection:")
    print(pair_summary.to_string(index=False))
    print("\nBound gaps:")
    print(bound_summary[bound_summary["metric"].isin(["upper_bound_gap_mean", "upper_bound_gap_p99", "upper_bound_gap_max"])].to_string(index=False))
    print("\nWorst output replay:")
    print(json.dumps(facts["worst_replay_relative_l2"], indent=2))


if __name__ == "__main__":
    main()
