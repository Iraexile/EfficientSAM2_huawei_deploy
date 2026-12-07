#!/usr/bin/env python3
"""Validate raw device CSVs and compute only the preregistered statistics."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "results/local/device"
PUBLIC = ROOT / "results/device"
PAIRS = {
    "A0_A1": ("A0", "A1"),
    "A0_A2": ("A0", "A2"),
    "B0_B1": ("B0", "B1"),
    "B0_B2": ("B0", "B2"),
}
T_CRIT_DF2_95 = 4.302655729520285


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summary(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean_ns": float(np.mean(array)),
        "sd_ns": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "p50_ns": float(np.quantile(array, 0.50, method="linear")),
        "p90_ns": float(np.quantile(array, 0.90, method="linear")),
        "min_ns": float(np.min(array)),
        "max_ns": float(np.max(array)),
    }


def main() -> None:
    if not LOCAL.is_dir():
        raise RuntimeError("device results not collected")
    correctness = json.loads((LOCAL / "correctness.json").read_text(encoding="utf-8"))
    run_summary = json.loads((LOCAL / "run_summary.json").read_text(encoding="utf-8"))
    if correctness.get("status") != "PASS" or run_summary.get("status") != "PASS":
        raise RuntimeError("device precheck or run did not pass")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    for name in ("correctness.json", "run_summary.json"):
        shutil.copyfile(LOCAL / name, PUBLIC / name)

    result = {
        "schema": "phase-d-mvp02-c-statistics/v1",
        "task_id": "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5",
        "definition_sha256": "fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9",
        "paired_difference": "baseline-candidate; positive favors candidate",
        "quantile_method": "linear interpolation",
        "uncertainty": "three round differences; two-sided t 95% CI, df=2; descriptive only",
        "correctness_precheck": "PASS",
        "cross_suite_speedup_computed": False,
        "pairs": {},
    }
    phase_rows = []
    for pair, (baseline, candidate) in PAIRS.items():
        raw_path = LOCAL / f"{pair}_raw.csv"
        rows = load_csv(raw_path)
        run = json.loads((LOCAL / f"{pair}_run.json").read_text(encoding="utf-8"))
        batch = int(run["batch"])
        if any(int(row["batch"]) != batch or row["status"] != "PASS" for row in rows):
            raise RuntimeError(f"batch/status inconsistency: {pair}")
        for round_id in (1, 2, 3):
            round_rows = [row for row in rows if int(row["round"]) == round_id]
            order = []
            for segment in sorted({int(row["segment"]) for row in round_rows}):
                variants = {row["variant"] for row in round_rows if int(row["segment"]) == segment}
                if len(variants) != 1:
                    raise RuntimeError(f"segment variant inconsistency: {pair}")
                order.append(next(iter(variants)))
            if order != [baseline, candidate, candidate, baseline]:
                raise RuntimeError(f"ABBA order mismatch: {pair} round {round_id}: {order}")
        formal = [row for row in rows if row["sample_kind"] == "formal"]
        warmup = [row for row in rows if row["sample_kind"] == "warmup"]
        expected_formal = 540 if pair == "A0_A1" else 480
        if len(formal) != expected_formal or len(warmup) != expected_formal // 2:
            raise RuntimeError(f"raw row cardinality mismatch: {pair}")
        if len({row["variant"] for row in formal}) != 2:
            raise RuntimeError(f"variant cardinality mismatch: {pair}")

        phases = {}
        for variant in (baseline, candidate):
            variant_rows = [row for row in formal if row["variant"] == variant]
            phase_names = sorted({row["phase"] for row in variant_rows})
            phases[variant] = {}
            for phase in phase_names:
                selected = [row for row in variant_rows if row["phase"] == phase]
                values = [int(row["elapsed_ns"]) / batch for row in selected]
                if len(values) != 60:
                    raise RuntimeError(f"phase sample count mismatch: {pair} {variant} {phase}")
                stats = summary(values)
                stats["batch"] = batch
                phases[variant][phase] = stats
                phase_rows.append({"pair": pair, "variant": variant, "phase": phase,
                                   "batch": batch, **stats})
            full_rows = [row for row in variant_rows if row["phase"] == "full_read"]
            checksums = {row["output_checksum"] for row in full_rows}
            if len(checksums) != 1 or "" in checksums:
                raise RuntimeError(f"output checksum instability: {pair} {variant}")
            phases[variant]["full_read"]["stable_output_checksum"] = next(iter(checksums))

        round_differences = []
        round_details = []
        for round_id in (1, 2, 3):
            means = {}
            for variant in (baseline, candidate):
                values = [int(row["elapsed_ns"]) / batch for row in formal
                          if int(row["round"]) == round_id and row["variant"] == variant
                          and row["phase"] == "full_read"]
                if len(values) != 20:
                    raise RuntimeError(f"round sample count mismatch: {pair}")
                means[variant] = float(np.mean(values))
            difference = means[baseline] - means[candidate]
            round_differences.append(difference)
            round_details.append({"round": round_id, "baseline_mean_ns": means[baseline],
                                  "candidate_mean_ns": means[candidate],
                                  "difference_ns": difference})
        base_mean = phases[baseline]["full_read"]["mean_ns"]
        cand_mean = phases[candidate]["full_read"]["mean_ns"]
        overall = base_mean - cand_mean
        diff_sd = statistics.stdev(round_differences)
        diff_mean = statistics.mean(round_differences)
        half_width = T_CRIT_DF2_95 * diff_sd / math.sqrt(3)
        main_pass = all(value > 0 for value in round_differences) and overall > 0
        pair_result = {
            "suite": run["suite"],
            "batch": batch,
            "baseline": baseline,
            "candidate": candidate,
            "formal_csv_rows": len(formal),
            "warmup_csv_rows": len(warmup),
            "phases": phases,
            "rounds": round_details,
            "overall_full_read_difference_ns": overall,
            "overall_full_read_reduction_fraction": overall / base_mean,
            "full_read_speedup_baseline_over_candidate": base_mean / cand_mean,
            "round_difference_mean_ns": diff_mean,
            "round_difference_sd_ns": diff_sd,
            "round_difference_min_ns": min(round_differences),
            "round_difference_max_ns": max(round_differences),
            "round_difference_t95_ci_ns": [diff_mean - half_width, diff_mean + half_width],
            "preregistered_main_screen_pass": main_pass,
            "new_performance_threshold_added": False,
        }
        if pair.startswith("A"):
            write_delta = (phases[candidate]["write"]["mean_ns"] -
                           phases[baseline]["write"]["mean_ns"])
            pair_result["write_cost_delta_ns"] = write_delta
            if overall <= 0:
                pair_result["write_break_even_reads"] = None
                pair_result["write_break_even_label"] = "无：完整读取路径无净节省"
            else:
                pair_result["write_break_even_reads"] = max(0.0, write_delta) / overall
                pair_result["write_break_even_label"] = "逻辑读取次数；非额外性能判据"
        result["pairs"][pair] = pair_result
        for suffix in ("raw.csv", "pilot.csv", "run.json"):
            shutil.copyfile(LOCAL / f"{pair}_{suffix}", PUBLIC / f"{pair}_{suffix}")

    result["logical_capacity"] = {
        "capacity_not_rss_or_dram": True,
        "A": {
            "bank_bytes_per_variant": 1048576,
            "plan_bytes_per_layer": 33280,
            "workspace_reserved_bytes_per_variant": 1056768,
            "workspace_feature_bytes": 524288,
            "workspace_original_id_bytes": 8192,
            "workspace_scratch_bytes": 524288,
            "a1_scratch_used": True,
            "a0_a2_scratch_used": False,
            "strict_and_inverse_plan_shared_conservative_preparation": True,
            "output_logical_payload_bytes_per_layer": 532480,
        },
        "B": {
            "bank_bytes_per_case_variant": 1048576,
            "b1_selection_table_bytes_per_case": 17200,
            "b1_constructor_writes": 4300,
            "b1_reset_build_writes_per_prepare": 4708,
            "b1_constructor_and_initial_build_outside_samples": True,
            "every_measured_prepare_rebuilds_table": True,
            "b2_index_metadata_bytes": 0,
            "b2_id_values_copied": 0,
            "b2_other_work_retained": True,
            "history_output_logical_payload_bytes_per_case": 106080,
        },
    }
    (PUBLIC / "statistics.json").write_text(json.dumps(result, indent=2) + "\n",
                                              encoding="utf-8", newline="\n")
    with (PUBLIC / "phase_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phase_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(phase_rows)
    files = []
    for path in sorted(PUBLIC.iterdir()):
        if path.is_file() and path.name != "evidence_manifest.json":
            files.append({"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    (PUBLIC / "evidence_manifest.json").write_text(json.dumps({
        "schema": "phase-d-mvp02-c-public-evidence/v1", "files": files,
        "raw_device_logs_published": False, "local_absolute_paths_published": False,
    }, indent=2) + "\n", encoding="utf-8", newline="\n")
    for pair, value in result["pairs"].items():
        print(f"{pair} diff_us={value['overall_full_read_difference_ns']/1000:.6f} "
              f"reduction={value['overall_full_read_reduction_fraction']*100:.6f}% "
              f"rounds={[round(v['difference_ns']/1000, 6) for v in value['rounds']]} "
              f"PASS={value['preregistered_main_screen_pass']}")


if __name__ == "__main__":
    main()
