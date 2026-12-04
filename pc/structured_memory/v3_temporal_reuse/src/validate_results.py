"""Independent CSV/Trace validation for MVP04; does not execute the model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .mvp03_bridge import MVP03
from v3_mvp03_src.io_utils import write_json
HERE = Path(__file__).resolve().parents[1]
MVP03_RAW = MVP03 / "results" / "raw"
SUMMARY = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"
POLICIES = {
    key: tuple(value) for key, value in json.loads(
        (HERE / "configs" / "temporal_reuse.json").read_text(encoding="utf-8")
    )["refresh_schedules"].items()
}


def latest_refresh_frame(frame, schedule):
    return max(source for source in schedule if source <= frame)


def selection_set_metrics(current, selected):
    current_set, selected_set = set(current.tolist()), set(selected.tolist())
    intersection = len(current_set & selected_set)
    return {
        "recall_at_128": intersection / 128,
        "jaccard": intersection / len(current_set | selected_set),
        "new_blocks_vs_current": len(current_set - selected_set),
        "replaced_blocks_vs_current": len(selected_set - current_set),
    }


def main() -> None:
    metrics = pd.read_csv(SUMMARY / "temporal_reuse_metrics.csv")
    costs = pd.read_csv(SUMMARY / "temporal_reuse_cost_model.csv")
    audit = pd.read_csv(SUMMARY / "memory_preparation_logical_bytes.csv")
    main_validation = json.loads((CORRECTNESS / "temporal_reuse_validation.json").read_text(encoding="utf-8"))
    audit_validation = json.loads((CORRECTNESS / "memory_preparation_audit_validation.json").read_text(encoding="utf-8"))
    assert main_validation["status"] == "PASS" and audit_validation["status"] == "PASS"
    assert len(metrics) == 264 and len(costs) == 24 and len(audit) == 33

    max_set_metric_error = 0.0
    phase_c_errors = []
    t0_rows = 0
    for row in metrics.itertuples(index=False):
        trace_key = row.demand_trace.lower()
        schedule = POLICIES[row.reuse_policy]
        expected_source = latest_refresh_frame(int(row.frame), schedule)
        assert row.selection_source_frame == expected_source <= row.frame
        with np.load(MVP03_RAW / "phase_d_trace" / f"f{int(row.frame):03d}_l{int(row.layer)}.npz", allow_pickle=False) as source:
            current = source[f"{trace_key}_blocks"].copy()
        with np.load(MVP03_RAW / "phase_d_trace" / f"f{expected_source:03d}_l{int(row.layer)}.npz", allow_pickle=False) as source:
            expected_selected = source[f"{trace_key}_blocks"].copy()
        selected = np.asarray(json.loads(row.selected_block_ids), dtype=np.int64)
        assert np.array_equal(selected, expected_selected)
        expected = selection_set_metrics(current, selected)
        for key, value in expected.items():
            max_set_metric_error = max(max_set_metric_error, abs(float(getattr(row, key)) - value))
        assert row.frames_since_refresh == row.frame - expected_source
        assert bool(row.is_refresh_frame) == (row.frame in schedule)
        assert bool(row.selector_called) == (row.frame in schedule)
        assert row.selector_calls_total_per_layer == len(schedule)
        expected_sequence_cost = len(schedule) * row.historical_per_call_cuda_ms + row.one_time_metadata_initialization_ms
        assert np.isclose(row.theoretical_amortized_selector_cuda_ms_per_frame_including_cold_start, expected_sequence_cost / 11)
        assert np.isfinite(row.output_relative_l2) and np.isfinite(row.output_relative_l2_to_current_trace)
        if row.reuse_policy == "R1":
            assert row.recall_at_128 == 1.0 and row.output_relative_l2_to_current_trace == 0.0
        if expected_source == row.frame - 1:
            with np.load(MVP03_RAW / "phase_d_predictions" / f"{trace_key}_f{int(row.frame):03d}_l{int(row.layer)}.npz", allow_pickle=False) as source:
                assert np.array_equal(selected, source[f"{row.demand_trace}_T0_blocks"])
            t0_rows += 1
        if row.reuse_policy == "R1" and row.frame >= 12:
            phase_c = pd.read_csv(MVP03 / "results" / "summary" / "phase_c_replay_metrics.csv")
            method = "O1" if row.demand_trace == "O1" else "Q2_B2r64_Q64"
            reference = phase_c.loc[
                (phase_c["frame"] == row.frame) & (phase_c["layer"] == row.layer) & (phase_c["method"] == method)
            ]
            assert len(reference) == 1
            reference = reference.iloc[0]
            for ours, theirs in [
                ("output_relative_l2", "output_relative_l2"),
                ("retained_condition_mass", "retained_condition_mass"),
                ("global_mass_loss", "excluded_global_mass"),
                ("query_mass_loss_p90", "query_mass_loss_p90"),
                ("query_mass_loss_p99", "query_mass_loss_p99"),
                ("query_mass_loss_max", "query_mass_loss_max"),
            ]:
                phase_c_errors.append(abs(float(getattr(row, ours)) - float(reference[theirs])))

    assert t0_rows > 0
    # CSV round-tripping may change a rational Jaccard by one binary64 ULP.
    assert max_set_metric_error <= 1e-15
    assert max(phase_c_errors) < 1e-6
    f14 = metrics.loc[metrics["frame"] == 14]
    assert len(f14) == 24
    validation = {
        "phase": "MVP04-A-independent-validation",
        "row_count": len(metrics), "cost_row_count": len(costs), "logical_byte_case_count": len(audit),
        "all_selected_ids_match_scheduled_trace_source": True,
        "no_future_information": True,
        "nonrefresh_does_not_use_unscheduled_previous_oracle": True,
        "set_metric_max_absolute_error": max_set_metric_error,
        "phase_d_t0_equivalence_row_count": t0_rows,
        "phase_c_r1_comparison_count": len(phase_c_errors) // 6,
        "phase_c_r1_max_absolute_error": max(phase_c_errors),
        "f14_row_count": len(f14), "expected_f14_row_count": 24,
        "theoretical_cost_includes_f7_cold_start": True,
        "new_profiling_or_video_executed": False,
        "status": "PASS",
    }
    write_json(CORRECTNESS / "temporal_reuse_independent_validation.json", validation)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
