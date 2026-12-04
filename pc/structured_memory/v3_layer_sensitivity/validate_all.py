"""Rebuild the root A/B/C/D execution and artifact validation summary."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D_RUNS = ["D1_Uniform_B75", "D2_Uniform_B62_5", "D3_Protect_L0"]


def load(relative: str):
    return json.loads((HERE / relative).read_text(encoding="utf-8"))


def csv_rows(relative: str):
    with (HERE / relative).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    full = load("results/correctness/phase_a_full_control.json")
    frozen = load("results/correctness/phase_a_frozen_budget_checks.json")
    online = load("results/correctness/phase_a_online_budget_check.json")
    b = load("results/attribution/strict_validation.json")
    b_meta = load("results/attribution/analysis_metadata.json")
    c = load("results/sensitivity/strict_c_validation.json")
    c_source = load("results/sensitivity/validation.json")
    d = load("results/closed_loop/validation.json")
    d_strict = load("results/closed_loop/strict_d_validation.json")
    paired = load("results/closed_loop/paired_comparison.json")
    b_qa = load("figures/qa/B_qa_summary.json")
    c_qa = load("figures/qa/C_qa_summary.json")
    d_qa = load("figures/qa/D_qa_summary.json")
    meta = load("run_meta.json")

    d_frames = csv_rows("results/closed_loop/strict_d_per_frame_quality.csv")
    d_layers = csv_rows("results/closed_loop/strict_d_layer_metrics.csv")
    d_compute = csv_rows("results/closed_loop/strict_d_compute_metrics.csv")
    d_pair = csv_rows("results/closed_loop/strict_d_pairwise_d3_minus_d2.csv")

    a_pass = all([
        full["p0_final_masks_bitwise"], full["generated_fifo_bitwise"],
        full["consumed_fifo_bitwise"], full["all_256_layers_use_original_path"],
        full["condition_memory_unmodified"], len(frozen) == 4,
        all(row["status"] == "PASS" for row in frozen), online["status"] == "PASS",
    ])
    b_pass = all([
        b_meta["status"] == "PASS", b["case_count"] == 24,
        b["full_reference_bitwise_cases"] == 24,
        b["source_mass_sum_max_absolute_error"] < 1e-6,
        b["identity_max_absolute_error"] < 1e-5,
        b["projection_bound_violations"] == 0,
        b["all_case_conditioning_L0_above_L1_L2_L3"],
    ])
    c_pass = c["status"] == "PASS" and c_source["status"] == "PASS" and c["intervention_count"] == 8

    d0 = d["checks"]["d0_control"]
    d0_pass = all([
        d0["p0_final_masks_bitwise"], d0["mvp01_e0_masks_bitwise"],
        d0["mvp01_e0_logits_bitwise"], d0["generated_fifo_bitwise"],
        d0["consumed_fifo_bitwise"], d0["condition_memory_unmodified"],
        d0["all_256_layers_original_without_probe"],
        d0["generated_fifo_count"] == 64, d0["consumed_fifo_count"] == 44,
        d0["selector_event_count"] == 44,
    ])
    expected_probes = {
        "D0_E0": 0, "D1_Uniform_B75": 44,
        "D2_Uniform_B62_5": 44, "D3_Protect_L0": 33,
    }
    d_execution_pass = all([
        d["status"] == "PASS", d["execution_status_not_quality_pass"],
        d["checks"]["candidate_count"] == 3,
        set(d["checks"]["only_authorized_candidate_configs"]) == set(D_RUNS),
        d["checks"]["all_18_frames"], d["checks"]["all_44_events"],
        d["checks"]["expected_probe_counts"] == expected_probes,
        d["checks"]["all_condition_memory_unmodified"],
        d["checks"]["all_outputs_finite"],
        d["checks"]["d2_d3_condition_tokens_10240_every_frame"], d0_pass,
    ])
    d2_d3_compute = [row for row in d_compute if row["run_id"] in D_RUNS[1:]]
    d2_d3_tokens_ok = len(d2_d3_compute) == 22 and all(
        int(row["condition_tokens"]) == 10240 for row in d2_d3_compute
    )
    d2_d3_nk_equal = all(
        next(row for row in d_compute if row["run_id"] == "D2_Uniform_B62_5" and row["frame_id"] == frame)["actual_nk_sum"]
        == next(row for row in d_compute if row["run_id"] == "D3_Protect_L0" and row["frame_id"] == frame)["actual_nk_sum"]
        for frame in [str(value) for value in range(7, 18)]
    )
    d_strict_pass = all([
        d_strict["status"] == "PASS", d_strict["execution_validation_status"] == "PASS",
        d_strict["candidate_count"] == 3, set(d_strict["candidate_runs"]) == set(D_RUNS),
        d_strict["per_frame_row_count"] == 72, len(d_frames) == 72,
        d_strict["layer_row_count"] == 176, len(d_layers) == 176,
        d_strict["compute_row_count"] == 44, len(d_compute) == 44,
        d_strict["paired_frame_count"] == 11, len(d_pair) == 11,
        d_strict["d2_d3_condition_tokens_10240_every_frame"], d2_d3_tokens_ok,
        d_strict["d2_d3_main_nk_sum_equal_every_frame"], d2_d3_nk_equal,
        d_strict["d3_l0_original_path_no_probe"],
        d_strict["d3_l0_local_compression_error_zero"],
        d_strict["d3_l0_overall_drift_nonzero_frames"] == 10,
        d_strict["d3_l0_overall_drift_max"] > 0,
        not d_strict["d2_d3_total_flops_including_probe_equal_every_frame"],
        not d_strict["oracle_quality_reference_obtained"],
    ])
    d_quality_all_failed = (
        len(d["candidates"]) == 3
        and {row["run_id"] for row in d["candidates"]} == set(D_RUNS)
        and all(not row["quality_gate_pass"] for row in d["candidates"])
        and not paired["d2_quality_gate_pass"] and not paired["d3_quality_gate_pass"]
    )

    qa_pass = all([
        b_qa["all_pass"], c_qa["all_pass"], d_qa["all_pass"], len(d_qa["figures"]) == 8,
        all(row["figure"].startswith("D") for row in d_qa["figures"]),
        all((row["collision_summary"] or {}).get("fail", 1) == 0
            for row in b_qa["figures"] + c_qa["figures"] + d_qa["figures"]),
        all(row["text_returncode"] == 0 and row["collision_returncode"] == 0
            and row["collision_verdict"] == "PASS" for row in d_qa["figures"]),
    ])
    d_pass = d_execution_pass and d_strict_pass and d_quality_all_failed

    command = [
        sys.executable, "-m", "unittest", "discover",
        "-s", str(HERE / "tests"), "-t", str(HERE), "-v",
    ]
    tests = subprocess.run(command, cwd=HERE.parents[2], text=True, capture_output=True,
                           encoding="utf-8", errors="replace")
    test_pass = tests.returncode == 0 and "Ran 3 tests" in tests.stderr and "OK" in tests.stderr
    summary = {
        "experiment": "V3-MVP02",
        "phase": "A/B/C/D",
        "status": "PASS" if all([a_pass, b_pass, c_pass, d_pass, qa_pass, test_pass]) else "FAIL",
        "status_meaning": "Execution, correctness, artifact integrity and figure QA only; not candidate quality.",
        "branch": "research/v3-layer-sensitivity-mvp02",
        "base_commit": meta["base_commit"],
        "phase_a": {
            "status": "PASS" if a_pass else "FAIL",
            "full_control": full,
            "frozen_budget_cases": frozen,
            "online_mixed_budget": online,
        },
        "phase_b": {"status": "PASS" if b_pass else "FAIL", **b},
        "phase_c": c,
        "phase_d": "EXECUTED / ALL CANDIDATES FAILED QUALITY GATE" if d_quality_all_failed else "EXECUTED / UNEXPECTED QUALITY OUTCOME",
        "phase_d_validation": {
            **d_strict,
            "status": "PASS" if d_pass else "FAIL",
            "d0_control_pass": d0_pass,
            "execution_pass": d_execution_pass,
            "strict_artifact_pass": d_strict_pass,
            "quality_gate_pass": False if d_quality_all_failed else None,
            "candidate_quality": [
                {
                    "run_id": row["run_id"], "budgets": row["budgets"],
                    "mean_iou": row["selector_interval_mean_iou"],
                    "min_iou": row["selector_interval_min_iou"],
                    "quality_gate_pass": row["quality_gate_pass"],
                }
                for row in d["candidates"]
            ],
            "paired_comparison": paired,
        },
        "unit_tests": {
            "status": "PASS" if test_pass else "FAIL",
            "count": 3,
            "returncode": tests.returncode,
            "command": "pc/.venv/Scripts/python.exe -m unittest discover -s pc/structured_memory/v3_layer_sensitivity/tests -t pc/structured_memory/v3_layer_sensitivity -v",
        },
        "figure_qa": {
            "status": "PASS" if qa_pass else "FAIL",
            "phase_b_figures": len(b_qa["figures"]),
            "phase_c_figures": len(c_qa["figures"]),
            "phase_d_figures": len(d_qa["figures"]),
            "phase_b_reviewed_warning_figures": [row["figure"] for row in b_qa["figures"] if row["collision_verdict"] == "REVIEW REQUIRED"],
            "phase_c_reviewed_warning_figures": [row["figure"] for row in c_qa["figures"] if row["collision_verdict"] == "REVIEW REQUIRED"],
            "phase_d_reviewed_warning_figures": [row["figure"] for row in d_qa["figures"] if row["collision_verdict"] == "REVIEW REQUIRED"],
            "visual_reports": ["figures/qa/B_VISUAL_QA.md", "figures/qa/C_VISUAL_QA.md", "figures/qa/D_VISUAL_QA.md"],
        },
        "c4_equal_amplitude_injection": "NOT RUN",
        "c4": "NOT RUN",
        "profiling_or_speedup_conclusion": "NONE",
        "research_decision": "PAUSE FOR REVIEW / NO QUALIFIED ORACLE REFERENCE / NO LOW-COST SELECTOR GO",
        "ground_truth_available": False,
        "scope": "Source/weight audit, 24 frozen replay cases, 8 isolated single-layer interventions, and 3 authorized 18-frame closed-loop candidates in one video; no cross-video statistical claim.",
        "environment": meta["environment"],
    }
    (HERE / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": summary["status"], "A": a_pass, "B": b_pass, "C": c_pass,
        "D_execution_and_artifacts": d_pass, "D_all_candidates_quality_fail": d_quality_all_failed,
        "figure_qa": qa_pass, "unit_tests": test_pass,
    }, indent=2))
    if summary["status"] != "PASS":
        print(tests.stdout)
        print(tests.stderr)
        raise SystemExit("Final validation failed")


if __name__ == "__main__":
    main()
