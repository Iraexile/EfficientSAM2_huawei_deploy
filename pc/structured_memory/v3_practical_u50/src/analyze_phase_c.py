"""Strict Phase C ABBA, logical-traffic and fresh-process memory analysis."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw/phase_c/cpu"
OUT = ROOT / "results/phase_c"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
MODES = ["c0", "c1", "c2"]


def stats(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size), "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)), "p90_ms": float(np.percentile(array, 90)),
        "p99_ms": float(np.percentile(array, 99)), "sd_ms": float(array.std(ddof=1)),
        "min_ms": float(array.min()), "max_ms": float(array.max()),
    }


def logical_traffic(case):
    manifest = json.loads((ROOT / f"artifacts/phase_c_models/{case}/c0/manifest.json").read_text(encoding="utf-8"))
    shape = manifest["input_shapes"]["memory0"]
    n = int(shape[0])
    nc = n - 2048
    nq, s64, width, f32 = 4096, 64, 64, 4
    rows = []
    for mode in MODES:
        # Explicit logical tensor-element traffic, not DRAM traffic or measured bytes.
        # Includes K/V projection or gather read+write, attention score write,
        # softmax read+write, and attention-weighted V reads. Query-side and FFN
        # traffic is common and omitted for all modes.
        full_projection = 2 * n * width * f32
        compact_projection = 2 * nc * width * f32
        compact_gather = 2 * nc * width * f32
        full_score = nq * n * f32
        compact_score = nq * nc * f32
        if mode == "c0":
            components = {
                "k_projection_rw": full_projection, "v_projection_rw": full_projection,
                "qk_score_write": full_score, "softmax_rw": 2 * full_score,
                "pv_score_read": full_score, "pv_v_read": n * width * f32,
            }
        else:
            components = {
                "score_full_k_projection_rw": full_projection,
                "s64_score_write": s64 * n * f32, "s64_softmax_rw": 2 * s64 * n * f32,
                "compact_v_gather_rw": compact_gather, "compact_v_projection_rw": compact_projection,
                "main_qk_score_write": compact_score, "main_softmax_rw": 2 * compact_score,
                "main_pv_score_read": compact_score, "main_pv_v_read": nc * width * f32,
            }
            if mode == "c1":
                components["compact_k_gather_rw"] = compact_gather
                components["compact_k_projection_rw"] = compact_projection
            else:
                components["compact_post_rope_k_gather_rw"] = compact_gather
        rows.append({"case": case, "mode": mode, "input_k": n, "compact_k": nc,
                     **components, "total_logical_bytes": sum(components.values()),
                     "definition": "selected K/V and attention tensor logical reads+writes; excludes common Q/FFN; not hardware DRAM measurement"})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries, differences, raw_formal, traffic = [], [], [], []
    case_decisions = {}
    for case in CASES:
        suite = RAW / f"abba_{case}"
        probe = (suite / "probe.txt").read_text(encoding="utf-8", errors="replace")
        if "MVP05_B1_EXIT=0" not in probe:
            raise RuntimeError(f"ABBA probe is not PASS: {case}")
        for line in probe.splitlines():
            if line.startswith("COMPARE ") and "violations=0" not in line:
                raise RuntimeError(f"Float validation failure: {case}: {line}")
            if line.startswith("COMPARE_INT ") and "exact=1" not in line:
                raise RuntimeError(f"Integer validation failure: {case}: {line}")
        data = pd.read_csv(suite / "samples.csv")
        formal = data[data.phase == "formal"].copy()
        if len(data) != 216 or len(formal) != 180:
            raise RuntimeError(f"Unexpected sample cardinality {case}: all={len(data)} formal={len(formal)}")
        if set(formal.model) != set(MODES):
            raise RuntimeError(f"Mode missing {case}")
        formal.insert(0, "case", case)
        raw_formal.append(formal)
        means = {}
        for mode in MODES:
            values = formal.loc[formal.model == mode, "ms"].to_numpy()
            if len(values) != 60:
                raise RuntimeError(f"Expected 60 samples {case}/{mode}")
            row = {"case": case, "mode": mode, **stats(values)}
            summaries.append(row)
            means[mode] = float(values.mean())
        for mode in ("c1", "c2"):
            baseline = means["c0"]
            difference = baseline - means[mode]
            summaries.append({"case": case, "mode": f"c0_minus_{mode}", "n": 60,
                              "mean_ms": difference, "latency_reduction_percent": 100 * difference / baseline,
                              "speedup_c0_over_mode": baseline / means[mode],
                              "secondary_10_percent_met": 100 * difference / baseline >= 10})
        case_rounds = []
        for round_id in (1, 2, 3):
            current = formal[formal["round"] == round_id]
            round_means = {mode: float(current.loc[current.model == mode, "ms"].mean()) for mode in MODES}
            for mode in ("c1", "c2"):
                baseline_values = current.loc[current.model == "c0", "ms"].to_numpy()
                mode_values = current.loc[current.model == mode, "ms"].to_numpy()
                if len(baseline_values) != 20 or len(mode_values) != 20:
                    raise RuntimeError(f"Round cardinality {case} R{round_id}")
                difference = round_means["c0"] - round_means[mode]
                row = {"case": case, "comparison": f"c0_minus_{mode}", "round": round_id,
                       "c0_mean_ms": round_means["c0"], "mode_mean_ms": round_means[mode],
                       "difference_ms": difference, "latency_reduction_percent": 100 * difference / round_means["c0"],
                       "positive": difference > 0}
                differences.append(row)
                if mode == "c2":
                    case_rounds.append(difference)
        primary = [row for row in differences if row["case"] == case and row["comparison"] == "c0_minus_c2"]
        pooled = means["c0"] - means["c2"]
        case_decisions[case] = {
            "round_differences_ms": case_rounds,
            "round_difference_mean_ms": float(np.mean(case_rounds)),
            "round_difference_sd_ms": float(np.std(case_rounds, ddof=1)),
            "round_difference_min_ms": float(np.min(case_rounds)),
            "round_difference_max_ms": float(np.max(case_rounds)),
            "pooled_difference_ms": pooled,
            "all_three_rounds_positive": all(value > 0 for value in case_rounds),
            "pooled_positive": pooled > 0,
        }
        case_decisions[case]["repeatable_positive"] = (
            case_decisions[case]["all_three_rounds_positive"] and case_decisions[case]["pooled_positive"]
        )
        traffic.extend(logical_traffic(case))
    memory_rows = []
    pid_pattern = re.compile(r"PID stage=\S+ pid=(\d+)")
    for case in CASES:
        for mode in MODES:
            path = RAW / f"memory_{case}_{mode}/probe.txt"
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            pids = sorted(set(pid_pattern.findall(text)))
            hwm = [int(value) for value in re.findall(r"PROCESS stage=\S+ vmrss_kb=\S+ vmhwm_kb=(\d+)", text)]
            memory_rows.append({"case": case, "mode": mode, "pid_count": len(pids), "pids": ";".join(pids),
                                "vmhwm_kb": max(hwm) if hwm else None,
                                "single_fresh_process_valid": len(pids) == 1 and "MVP05_B1_EXIT=0" in text})
    summary_df = pd.DataFrame(summaries)
    difference_df = pd.DataFrame(differences)
    raw_df = pd.concat(raw_formal, ignore_index=True)
    all_rows = []
    for case in CASES:
        data = pd.read_csv(RAW / f"abba_{case}/samples.csv")
        data.insert(0, "case", case)
        all_rows.append(data)
    all_df = pd.concat(all_rows, ignore_index=True)
    traffic_df = pd.DataFrame(traffic).fillna(0)
    memory_df = pd.DataFrame(memory_rows)
    summary_df.to_csv(OUT / "abba_summary.csv", index=False)
    difference_df.to_csv(OUT / "round_differences.csv", index=False)
    all_df.to_csv(OUT / "device_samples.csv", index=False)
    raw_df.to_csv(OUT / "formal_samples.csv", index=False)
    traffic_df.to_csv(OUT / "logical_traffic.csv", index=False)
    memory_df.to_csv(OUT / "fresh_process_memory.csv", index=False)
    overall = all(item["repeatable_positive"] for item in case_decisions.values())
    memory_complete = len(memory_rows) == 12 and all(row["single_fresh_process_valid"] for row in memory_rows)
    overall_c0 = float(raw_df[raw_df.model == "c0"].ms.mean())
    overall_c2 = float(raw_df[raw_df.model == "c2"].ms.mean())
    overall_reduction = 100 * (overall_c0 - overall_c2) / overall_c0
    result = {
        "status": "PASS", "all_raw_samples_retained": True, "sample_filtering": False,
        "all_sample_count": len(all_df), "formal_sample_count": len(raw_df), "cases": case_decisions,
        "primary_c2_vs_c0_repeatable_positive": overall,
        "secondary_10_percent_by_case": {
            case: 100 * (float(raw_df[(raw_df.case == case) & (raw_df.model == "c0")].ms.mean()) -
                         float(raw_df[(raw_df.case == case) & (raw_df.model == "c2")].ms.mean())) /
            float(raw_df[(raw_df.case == case) & (raw_df.model == "c0")].ms.mean()) >= 10
            for case in CASES
        },
        "overall_c0_mean_ms": overall_c0, "overall_c2_mean_ms": overall_c2,
        "overall_latency_reduction_percent": overall_reduction,
        "secondary_10_percent_overall": overall_reduction >= 10,
        "fresh_process_memory_complete": memory_complete,
        "logical_traffic_is_not_measured_dram": True,
        "historical_phase_a_fail_unchanged": True,
    }
    (OUT / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
