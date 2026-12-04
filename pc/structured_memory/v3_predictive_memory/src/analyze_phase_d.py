"""Strict descriptive summaries and cross-gate validation for Phase D."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io_utils import write_json

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"


def long_summary(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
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
    prediction = pd.read_csv(SUMMARY / "phase_d_prediction_metrics.csv")
    layers = pd.read_csv(SUMMARY / "phase_d_layer_prediction.csv")
    cache = pd.read_csv(SUMMARY / "phase_d_cache_metrics.csv")
    reuse = pd.read_csv(SUMMARY / "phase_d_reuse_distance.csv")
    assert len(prediction) == 198 and len(layers) == 99 and len(cache) == 1584

    prediction_metrics = [
        "prediction_recall_at_128", "prediction_precision", "prediction_jaccard",
        "miss_blocks", "false_prefetch_blocks",
    ]
    scoped = []
    for scope, frame in (
        ("all_f7_f17_including_cold", prediction),
        ("warm_f8_f17", prediction[prediction["frame"] >= 8]),
    ):
        current = frame.copy()
        current["evaluation_scope"] = scope
        scoped.append(long_summary(
            current, ["demand_trace", "predictor", "evaluation_scope"], prediction_metrics,
        ))
    prediction_summary = pd.concat(scoped, ignore_index=True)
    prediction_summary.to_csv(SUMMARY / "phase_d_prediction_summary.csv", index=False, lineterminator="\n")
    long_summary(prediction, ["demand_trace", "predictor", "layer"], prediction_metrics).to_csv(
        SUMMARY / "phase_d_prediction_by_layer.csv", index=False, lineterminator="\n",
    )

    layer_metrics = [
        "query_relative_l2", "query_rmse", "query_cosine_mean", "query_cosine_min",
        "q64_score_relative_l2", "q64_score_rmse", "q2_recall_at_128", "o1_recall_at_128",
    ]
    layer_summary = long_summary(layers, ["variant"], layer_metrics)
    layer_summary.to_csv(SUMMARY / "phase_d_layer_prediction_summary.csv", index=False, lineterminator="\n")
    long_summary(layers, ["variant", "layer"], layer_metrics).to_csv(
        SUMMARY / "phase_d_layer_prediction_by_layer.csv", index=False, lineterminator="\n",
    )

    cache_groups = ["demand_trace", "capacity_blocks", "policy", "prefetch_mode"]
    cache_summary = cache.groupby(cache_groups).agg(
        n=("frame", "size"),
        demand_hit_rate_mean=("demand_hit_rate", "mean"),
        demand_hit_rate_std=("demand_hit_rate", "std"),
        demand_hit_rate_min=("demand_hit_rate", "min"),
        cache_miss_blocks_mean=("cache_miss_blocks", "mean"),
        critical_path_new_prepare_blocks_mean=("critical_path_new_prepare_blocks", "mean"),
        prefetch_accuracy_mean=("prefetch_accuracy", "mean"),
        prefetch_demand_coverage_mean=("prefetch_demand_coverage", "mean"),
        prefetch_new_prepare_blocks_mean=("prefetch_new_prepare_blocks", "mean"),
        false_prefetch_blocks_mean=("false_prefetch_blocks", "mean"),
        redundant_prefetch_blocks_mean=("redundant_prefetch_blocks", "mean"),
        new_prepare_block_events_mean=("new_prepare_block_events", "mean"),
        new_memory64_logical_bytes_mean=("new_memory64_logical_bytes", "mean"),
        new_projected_kv_logical_bytes_mean=("new_projected_kv_logical_bytes", "mean"),
        repack_memory64_logical_bytes_per_frame=("repack_memory64_logical_bytes", "mean"),
        repack_projected_kv_logical_bytes_per_frame=("repack_projected_kv_logical_bytes", "mean"),
        peak_resident_blocks_max=("peak_resident_blocks", "max"),
        cumulative_working_set_size_final=("cumulative_working_set_size", "max"),
        reuse_distance_mean_of_frame_means=("reuse_distance_mean_finite", "mean"),
    ).reset_index()
    final_evictions = cache[cache["frame"] == 17].groupby(cache_groups)["eviction_count"].sum().reset_index().rename(
        columns={"eviction_count": "eviction_count_total"}
    )
    cache_summary = cache_summary.merge(final_evictions, on=cache_groups, validate="one_to_one")
    cache_summary.to_csv(SUMMARY / "phase_d_cache_summary.csv", index=False, lineterminator="\n")

    reuse_rows = []
    for (trace, layer), group in reuse.groupby(["demand_trace", "layer"]):
        finite = group["reuse_distance_distinct_blocks"].dropna().to_numpy(dtype=np.float64)
        reuse_rows.append({
            "demand_trace": trace, "layer": layer, "demand_occurrences": len(group),
            "cold_first_use_count": int(group["cold_first_use"].sum()),
            "finite_reuse_count": len(finite),
            "reuse_distance_mean": finite.mean(), "reuse_distance_std": finite.std(ddof=1),
            "reuse_distance_p50": np.median(finite), "reuse_distance_min": finite.min(),
            "reuse_distance_max": finite.max(),
        })
    reuse_summary = pd.DataFrame(reuse_rows)
    reuse_summary.to_csv(SUMMARY / "phase_d_reuse_summary.csv", index=False, lineterminator="\n")

    gates = {}
    for name in ("access", "cache", "layer"):
        gates[name] = json.loads((CORRECTNESS / f"phase_d_{name}_validation.json").read_text(encoding="utf-8"))
        assert gates[name]["status"] == "PASS"
    q2_t0 = prediction[(prediction["demand_trace"] == "Q2") & (prediction["predictor"] == "T0")].sort_values(["layer", "frame"])
    q2_t2 = prediction[(prediction["demand_trace"] == "Q2") & (prediction["predictor"] == "T2")].sort_values(["layer", "frame"])
    t2_equals_t0_q2 = bool(np.array_equal(q2_t0["miss_blocks"].to_numpy(), q2_t2["miss_blocks"].to_numpy()))
    validation = {
        "phase": "D", "access_gate": gates["access"]["status"],
        "cache_gate": gates["cache"]["status"], "layer_gate": gates["layer"]["status"],
        "prediction_summary_scopes": ["all_f7_f17_including_cold", "warm_f8_f17"],
        "t2_equals_t0_for_q2_trace": t2_equals_t0_q2,
        "o1_and_q2_cache_results_never_mixed": True,
        "active_set_independent_of_resident_and_prefetch": gates["cache"]["all_active_sets_unchanged"],
        "compact_repack_counted_every_frame": gates["cache"]["full_compact_repack_counted_every_frame"],
        "logical_bytes_not_dram_traffic": True,
        "real_async_prefetch_or_latency_measured": False,
        "d3_quality_gate_pass": False,
        "d3_quality_source": "V3-MVP02 frozen quality FAIL; Phase D does not reevaluate segmentation",
        "same_video_exploratory_validation_only": True,
        "phase_e_closed_loop_executed": False,
    }
    validation["status"] = "PASS" if all([
        gates[name]["status"] == "PASS" for name in gates
    ]) and t2_equals_t0_q2 else "FAIL"
    write_json(CORRECTNESS / "phase_d_validation.json", validation)

    facts = {
        "prediction_summary": prediction_summary.to_dict(orient="records"),
        "prediction_by_layer": long_summary(prediction, ["demand_trace", "predictor", "layer"], prediction_metrics).to_dict(orient="records"),
        "layer_prediction_summary": layer_summary.to_dict(orient="records"),
        "layer_prediction_by_layer": long_summary(layers, ["variant", "layer"], layer_metrics).to_dict(orient="records"),
        "cache_summary": cache_summary.to_dict(orient="records"),
        "reuse_summary": reuse_summary.to_dict(orient="records"),
        "t2_equals_t0_for_q2_trace": t2_equals_t0_q2,
        "inferential_tests_performed": False,
        "same_video_exploratory_validation_only": True,
        "real_async_prefetch_or_latency_measured": False,
    }
    (SUMMARY / "phase_d_analysis_facts.json").write_text(
        json.dumps(facts, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(prediction_summary[prediction_summary["metric"] == "prediction_recall_at_128"].to_string(index=False))
    print("\nLayer prediction:")
    print(layer_summary[layer_summary["metric"].isin(["query_relative_l2", "q64_score_relative_l2", "q2_recall_at_128", "o1_recall_at_128"])].to_string(index=False))
    print("\nPhase D validation:", validation["status"])


if __name__ == "__main__":
    main()
