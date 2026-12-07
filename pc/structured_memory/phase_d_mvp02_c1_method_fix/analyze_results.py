#!/usr/bin/env python3
"""Validate C.1 raw A-only CSVs and compute the preregistered statistics."""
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
PAIRS = {"A0_A1": ("A0", "A1"), "A0_A2": ("A0", "A2")}
T_CRIT_DF2_95 = 4.302652729749463
LAYER_COLUMNS = [f"layer{i}_checksum" for i in range(4)]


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
        "n": int(array.size), "mean_ns": float(np.mean(array)),
        "sd_ns": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "p50_ns": float(np.quantile(array, 0.50, method="linear")),
        "p90_ns": float(np.quantile(array, 0.90, method="linear")),
        "min_ns": float(np.min(array)), "max_ns": float(np.max(array)),
    }


def main() -> None:
    if not LOCAL.is_dir():
        raise RuntimeError("device results not collected")
    correctness = json.loads((LOCAL / "correctness.json").read_text(encoding="utf-8"))
    run_summary = json.loads((LOCAL / "run_summary.json").read_text(encoding="utf-8"))
    if correctness.get("status") != "PASS" or run_summary.get("status") != "PASS":
        raise RuntimeError("device precheck or run did not pass")
    if correctness.get("b_executed") or run_summary.get("b_retested"):
        raise RuntimeError("B must not be executed in C.1")
    if run_summary.get("formal_full_read_samples_total") != 240:
        raise RuntimeError("C.1 full-read sample total mismatch")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    for name in ("correctness.json", "run_summary.json"):
        shutil.copyfile(LOCAL / name, PUBLIC / name)

    result = {
        "schema": "phase-d-mvp02-c1-statistics/v1",
        "task_id": "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5",
        "definition_sha256": "fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9",
        "original_experiment_commit": "f67d650cbd83ff48d3208addb0b8e7aeaacb131d",
        "review_commit": "09cb7732a00633123aad8fae1af8c62be5105871",
        "paired_difference": "baseline-candidate; positive favors candidate",
        "quantile_method": "linear interpolation",
        "uncertainty": "three round differences; two-sided t 95% CI, df=2; descriptive only",
        "t_critical_df2_95": T_CRIT_DF2_95,
        "correctness_precheck": "PASS",
        "formal_full_read_samples_total": 240,
        "b_retested": False,
        "pairs": {},
    }
    phase_rows = []
    full_total = 0
    layer_checksums_by_pair = {}
    for pair, (baseline, candidate) in PAIRS.items():
        rows = load_csv(LOCAL / f"{pair}_raw.csv")
        run = json.loads((LOCAL / f"{pair}_run.json").read_text(encoding="utf-8"))
        batch = int(run["batch"])
        if any(int(row["batch"]) != batch or row["status"] != "PASS" for row in rows):
            raise RuntimeError(f"batch/status inconsistency: {pair}")
        if len({(row["round"], row["segment"], row["sample_kind"], row["sample_index"],
                 row["variant"], row["phase"]) for row in rows}) != len(rows):
            raise RuntimeError(f"duplicate raw measurement key: {pair}")

        candidates = [1, 2, 4, 8, 16, 32, 64]
        if batch not in candidates:
            raise RuntimeError(f"unknown frozen batch: {pair} {batch}")
        pilot_rows = load_csv(LOCAL / f"{pair}_pilot.csv")
        expected_batches = candidates[:candidates.index(batch) + 1]
        pilot_batches = sorted({int(row["batch"]) for row in pilot_rows})
        if pilot_batches != expected_batches:
            raise RuntimeError(f"pilot batch sequence mismatch: {pair}")
        for pilot_batch in expected_batches:
            selected = [row for row in pilot_rows if int(row["batch"]) == pilot_batch]
            if len(selected) != 20 or list(dict.fromkeys(row["variant"] for row in selected)) != [baseline, candidate]:
                raise RuntimeError(f"pilot cardinality/order mismatch: {pair} {pilot_batch}")
            means = {}
            for variant in (baseline, candidate):
                variant_rows = [row for row in selected if row["variant"] == variant]
                warm = [row for row in variant_rows if row["sample_kind"] == "warmup"]
                measured = [row for row in variant_rows if row["sample_kind"] == "pilot"]
                if len(warm) != 5 or len(measured) != 5:
                    raise RuntimeError(f"pilot warmup/sample mismatch: {pair} {pilot_batch}")
                means[variant] = float(np.mean([int(row["elapsed_ns"]) for row in measured]))
            reaches_target = all(value >= 200000.0 for value in means.values())
            if pilot_batch != batch and reaches_target:
                raise RuntimeError(f"pilot did not freeze first qualifying batch: {pair}")
            if pilot_batch == batch and batch != 64 and not reaches_target:
                raise RuntimeError(f"frozen batch did not reach pilot target: {pair}")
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

        phases = {}
        pair_checksums = {}
        for variant in (baseline, candidate):
            variant_rows = [row for row in formal if row["variant"] == variant]
            phases[variant] = {}
            for phase in sorted({row["phase"] for row in variant_rows}):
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
            full_total += len(full_rows)
            combined = {row["output_checksum"] for row in full_rows}
            if len(combined) != 1 or "" in combined:
                raise RuntimeError(f"combined checksum instability: {pair} {variant}")
            phases[variant]["full_read"]["stable_output_checksum"] = next(iter(combined))
            layer_values = {}
            for column in LAYER_COLUMNS:
                values = {row[column] for row in full_rows}
                if len(values) != 1 or "" in values:
                    raise RuntimeError(f"layer checksum instability: {pair} {variant} {column}")
                layer_values[column] = next(iter(values))
                phases[variant]["full_read"][f"stable_{column}"] = next(iter(values))
            pair_checksums[variant] = layer_values
        if pair == "A0_A1" and pair_checksums["A0"] != pair_checksums["A1"]:
            raise RuntimeError("A0/A1 per-layer full output checksum mismatch")
        layer_checksums_by_pair[pair] = pair_checksums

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
            "suite": "A_R2", "batch": batch, "baseline": baseline, "candidate": candidate,
            "formal_csv_rows": len(formal), "warmup_csv_rows": len(warmup),
            "formal_full_read_samples_per_variant": 60,
            "phases": phases, "rounds": round_details,
            "overall_full_read_difference_ns": overall,
            "overall_full_read_reduction_fraction": overall / base_mean,
            "full_read_speedup_baseline_over_candidate": base_mean / cand_mean,
            "round_difference_mean_ns": diff_mean, "round_difference_sd_ns": diff_sd,
            "round_difference_min_ns": min(round_differences),
            "round_difference_max_ns": max(round_differences),
            "round_difference_t95_ci_ns": [diff_mean - half_width, diff_mean + half_width],
            "preregistered_main_screen_pass": main_pass,
            "new_performance_threshold_added": False,
        }
        write_delta = phases[candidate]["write"]["mean_ns"] - phases[baseline]["write"]["mean_ns"]
        pair_result["single_write_cost_delta_ns"] = write_delta
        pair_result["write_unit"] = "one NCHW-to-Bank write"
        pair_result["full_read_unit"] = "one four-layer Prepare+Read cycle"
        if overall <= 0:
            pair_result["write_break_even_four_layer_read_cycles"] = None
            pair_result["write_break_even_equivalent_single_layer_reads"] = None
            pair_result["write_break_even_label"] = "无：四层读取无净节省"
        else:
            cycles = max(0.0, write_delta) / overall
            pair_result["write_break_even_four_layer_read_cycles"] = cycles
            pair_result["write_break_even_equivalent_single_layer_reads"] = 4 * cycles
            pair_result["write_break_even_label"] = "四层读取循环次数；另列等效单层读取次数；非额外性能判据"
        result["pairs"][pair] = pair_result
        for suffix in ("raw.csv", "pilot.csv", "run.json"):
            shutil.copyfile(LOCAL / f"{pair}_{suffix}", PUBLIC / f"{pair}_{suffix}")

    if full_total != 240:
        raise RuntimeError(f"full-read sample cardinality mismatch: {full_total}")
    result["logical_capacity"] = {
        "capacity_not_rss_or_dram": True,
        "bank_bytes_per_variant": 1048576,
        "plan_bytes_per_layer": 33280,
        "plan_bytes_four_layers_per_variant": 133120,
        "workspace_instances_per_variant": 4,
        "workspace_bytes_per_instance": 1056768,
        "workspace_reserved_bytes_per_variant": 4227072,
        "additional_workspace_bytes_vs_original_per_variant": 3170304,
        "workspace_feature_bytes_per_layer": 524288,
        "workspace_original_id_bytes_per_layer": 8192,
        "workspace_scratch_bytes_per_layer": 524288,
        "output_logical_payload_bytes_four_layers": 2129920,
        "same_preallocated_workspace_policy_all_variants": True,
        "strict_scratch_prefill_outside_timing": True,
        "strict_scratch_cache_effect_disclosed": True,
        "four_layer_hash_outside_timing_cache_effect_disclosed": True,
        "strict_and_inverse_plan_shared_conservative_preparation": True,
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
        "schema": "phase-d-mvp02-c1-public-evidence/v1", "files": files,
        "raw_device_logs_published": False, "local_absolute_paths_published": False,
        "original_results_overwritten": False, "b_results_included": False,
    }, indent=2) + "\n", encoding="utf-8", newline="\n")
    for pair, value in result["pairs"].items():
        print(f"{pair} diff_us={value['overall_full_read_difference_ns']/1000:.6f} "
              f"reduction={value['overall_full_read_reduction_fraction']*100:.6f}% "
              f"rounds={[round(v['difference_ns']/1000, 6) for v in value['rounds']]} "
              f"PASS={value['preregistered_main_screen_pass']}")


if __name__ == "__main__":
    main()
