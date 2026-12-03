"""Rebuild the root A/B/C validation summary from archived phase artifacts."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(relative: str):
    return json.loads((HERE / relative).read_text(encoding="utf-8"))


def main() -> None:
    full = load("results/correctness/phase_a_full_control.json")
    frozen = load("results/correctness/phase_a_frozen_budget_checks.json")
    online = load("results/correctness/phase_a_online_budget_check.json")
    b = load("results/attribution/strict_validation.json")
    b_meta = load("results/attribution/analysis_metadata.json")
    c = load("results/sensitivity/strict_c_validation.json")
    c_source = load("results/sensitivity/validation.json")
    b_qa = load("figures/qa/B_qa_summary.json")
    c_qa = load("figures/qa/C_qa_summary.json")
    meta = load("run_meta.json")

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
    qa_pass = b_qa["all_pass"] and c_qa["all_pass"] and all(
        (row["collision_summary"] or {}).get("fail", 1) == 0
        for row in b_qa["figures"] + c_qa["figures"]
    )

    command = [
        sys.executable, "-m", "unittest", "discover",
        "-s", str(HERE / "tests"), "-t", str(HERE), "-v",
    ]
    tests = subprocess.run(command, cwd=HERE.parents[2], text=True, capture_output=True,
                           encoding="utf-8", errors="replace")
    test_pass = tests.returncode == 0 and "Ran 3 tests" in tests.stderr and "OK" in tests.stderr
    summary = {
        "experiment": "V3-MVP02",
        "phase": "A/B/C",
        "status": "PASS" if all([a_pass, b_pass, c_pass, qa_pass, test_pass]) else "FAIL",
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
            "phase_b_reviewed_warning_figures": [row["figure"] for row in b_qa["figures"] if row["collision_verdict"] == "REVIEW REQUIRED"],
            "phase_c_reviewed_warning_figures": [row["figure"] for row in c_qa["figures"] if row["collision_verdict"] == "REVIEW REQUIRED"],
            "visual_reports": ["figures/qa/B_VISUAL_QA.md", "figures/qa/C_VISUAL_QA.md"],
        },
        "c4_equal_amplitude_injection": "NOT RUN",
        "phase_d": "NOT EXECUTED / NOT AUTHORIZED",
        "profiling_or_speedup_conclusion": "NONE",
        "ground_truth_available": False,
        "scope": "Source/weight audit, 24 frozen replay cases, and 8 isolated single-layer interventions in one video; no cross-video statistical claim.",
        "environment": meta["environment"],
    }
    (HERE / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"status": summary["status"], "A": a_pass, "B": b_pass, "C": c_pass,
                      "figure_qa": qa_pass, "unit_tests": test_pass}, indent=2))
    if summary["status"] != "PASS":
        print(tests.stdout)
        print(tests.stderr)
        raise SystemExit("Final validation failed")


if __name__ == "__main__":
    main()
