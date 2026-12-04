"""Cross-artifact Phase A consistency checks and report-ready descriptive statistics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io_utils import write_json

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def distribution(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size), "mean": float(array.mean()),
        "std": float(array.std(ddof=1)), "p50": float(np.quantile(array, 0.5)),
        "min": float(array.min()), "max": float(array.max()),
        "positive_count": int((array > 0).sum()), "nonpositive_count": int((array <= 0).sum()),
    }


def main() -> None:
    replay = read_json(CORRECTNESS / "phase_a_replay_gate.json")
    single = read_json(CORRECTNESS / "phase_a_single_layer_validation.json")
    video = read_json(CORRECTNESS / "phase_a_video_validation.json")
    stage = read_json(CORRECTNESS / "phase_a_stage_validation.json")
    quick = pd.read_csv(SUMMARY / "phase_a_quick_statistics.csv")
    formal = pd.read_csv(SUMMARY / "phase_a_formal_abba_statistics.csv")
    pairs = pd.read_csv(SUMMARY / "phase_a_paired_differences.csv")
    video_runs = pd.read_csv(SUMMARY / "phase_a_video_runs.csv")
    video_stats = pd.read_csv(SUMMARY / "phase_a_video_statistics.csv")
    video_budget = read_json(SUMMARY / "phase_a_video_budget.json")
    profiler = pd.read_csv(SUMMARY / "phase_a_profiler_summary.csv")
    stage_checks = pd.read_csv(CORRECTNESS / "phase_a_staged_path_checks.csv")

    assert replay["profiling_eligible"] is True
    assert single["status"] == video["status"] == stage["status"] == "PASS"
    assert single["quick_sample_count"] == 360 and single["formal_sample_count"] == 360
    assert len(formal) == 6 and set(formal["sample_count"]) == {60}
    assert len(quick) == 36 and set(quick["sample_count"]) == {10}
    assert len(video_runs) == 9
    assert set(video_runs["frames"]) == {18} and set(video_runs["ma_call_count"]) == {17}
    assert bool(video_runs["final_masks_bitwise_historical"].all())
    assert len(stage_checks) == 3 and bool(stage_checks["bitwise"].all())
    assert bool(stage_checks["recent_score_bitwise"].all() and stage_checks["recent_value_bitwise"].all())
    assert len(profiler) == 9 and set(profiler["profiled_actual_calls"]) == {1}

    pair_stats = {}
    for (protocol, layer), group in pairs.groupby(["protocol", "layer"]):
        pair_stats[f"{protocol}_L{layer}"] = distribution(group["t_available_cuda_ms"])
    quick_a1 = quick[(quick["variant"] == "A1") & (quick["layer"] > 0)].set_index(["frame", "layer"])
    quick_a2 = quick[(quick["variant"] == "A2") & (quick["layer"] > 0)].set_index(["frame", "layer"])
    a2_over_a1 = quick_a2["cuda_ms_mean"] / quick_a1["cuda_ms_mean"]
    a2_minus_a1 = quick_a2["cuda_ms_mean"] - quick_a1["cuda_ms_mean"]
    video_by_variant = video_stats.set_index("variant")
    recomputed_video = float(
        video_by_variant.loc["E0", "video_wall_ms_mean"]
        - video_by_variant.loc["D3-Fixed-ID", "video_wall_ms_mean"]
    )
    recomputed_ma = float(
        video_by_variant.loc["E0", "active_ma_cuda_ms_per_call_mean"]
        - video_by_variant.loc["D3-Fixed-ID", "active_ma_cuda_ms_per_call_mean"]
    )
    assert np.isclose(recomputed_video, video_budget["t_available_video_wall_ms_e0_minus_fixed"], rtol=0, atol=1e-9)
    assert np.isclose(recomputed_ma, video_budget["t_available_complete_ma_cuda_ms_per_active_call_e0_minus_fixed"], rtol=0, atol=1e-9)

    quick_case_means = pairs[pairs["protocol"] == "quick"].groupby(["frame", "layer"])["t_available_cuda_ms"].mean()
    quick_compressed_means = quick_case_means[quick_case_means.index.get_level_values("layer") > 0]
    summary = {
        "phase": "A", "primary_question": "Does fixed D3 compaction create repeatable time headroom after real Gather and compact Attention?",
        "unit_of_analysis": "CUDA Event sample within one frozen state; paired A0/A1 differences; technical repetitions, not independent videos",
        "metric_direction": "Lower time is better; positive T_available=A0-A1 is beneficial",
        "formal_paired_t_available_cuda_ms": pair_stats,
        "quick_compressed_cases": len(quick_compressed_means),
        "quick_positive_mean_budget_cases": int((quick_compressed_means > 0).sum()),
        "quick_nonpositive_mean_budget_cases": int((quick_compressed_means <= 0).sum()),
        "a2_over_a1_quick_mean_ratio": distribution(a2_over_a1),
        "a2_minus_a1_quick_cuda_ms": distribution(a2_minus_a1),
        "video_wall_t_available_ms": recomputed_video,
        "complete_ma_t_available_ms_per_active_call": recomputed_ma,
        "video_run_count_per_variant": 3,
        "video_active_ma_calls_per_variant": 33,
        "no_inferential_hypothesis_test": True,
        "no_multiple_comparison_correction": "Not applicable: no p-values or inferential significance claims",
        "different_boundaries_not_additive": True,
        "d3_quality_gate_pass": False,
        "d3_quality_source": "V3-MVP02 frozen quality result; Phase A is profiling only",
        "observed_cuda_kernel_counts": {
            variant: sorted(set(profiler[profiler["variant"] == variant]["cuda_kernel_count"].tolist()))
            for variant in ("A0", "A1", "A2")
        },
    }
    write_json(SUMMARY / "phase_a_analysis_summary.json", summary)
    validation = {
        "phase": "A-overall", "status": "PASS",
        "replay_single_layer_video_stage_gates_pass": True,
        "sample_and_call_counts_verified": True,
        "video_budget_recomputed_from_csv": True,
        "all_staged_outputs_bitwise": True,
        "negative_results_retained": True,
        "quality_fail_preserved": True,
    }
    write_json(CORRECTNESS / "phase_a_validation.json", validation)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
