"""Aggregate KVR-01 numerical, latency, amortization, and CAT-screening evidence."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics as st

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEQUENCES = ("bike-packing", "drift-straight")
VARIANTS = ("R0", "R1", "R2", "R3", "R4")
K_FULL_GFLOPS = 0.536870912  # Four layers: 2 * 4096 * 64 * 256 FLOPs.
V_COMPACT_GFLOPS = 0.268435456  # Four layers: 2 * 2048 * 64 * 256 FLOPs.
V_FULL_GFLOPS = K_FULL_GFLOPS
V_TOKEN_GFLOPS = 32768 / 1e9


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values), "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)), "p90": float(np.percentile(array, 90)),
        "sd": st.stdev(values) if len(values) > 1 else 0.0,
        "min": float(array.min()), "max": float(array.max()),
    }


def boolean(value: str) -> bool:
    return value == "True"


def numerical_analysis() -> dict:
    aggregate = {"status": "PASS", "sequences": {}, "atol": 1e-4, "rtol": 1e-4}
    worst_rows = []
    for sequence in SEQUENCES:
        summary = json.loads((OUT / f"{sequence}.numerical_summary.json").read_text(encoding="utf-8"))
        metrics = read_csv(OUT / f"{sequence}.numerical_metrics.csv")
        ids = read_csv(OUT / f"{sequence}.id_diagnostics.csv")
        assert summary["frames"] == list(range(7, 18)), (sequence, "Incomplete numerical frames")
        assert len(metrics) == 11 * 164 + 112, (sequence, len(metrics))
        variant_ids = [row for row in ids if row["variant"] in VARIANTS[1:]]
        capture_ids = [row for row in ids if row["variant"] == "CPU-R0-vs-captured-P1"]
        sequence_result = {
            "status": summary["status"], "metric_checks": len(metrics),
            "metric_violations": sum(int(row["violations"]) for row in metrics),
            "nonfinite": sum(int(row["nonfinite"]) for row in metrics),
            "byte_equal_checks": sum(boolean(row["byte_equal"]) for row in metrics),
            "max_absolute_error": max(float(row["max_absolute_error"]) for row in metrics),
            "max_relative_l2": max(float(row["relative_l2"]) for row in metrics),
            "variant_id_comparisons": len(variant_ids),
            "variant_id_exact": sum(boolean(row["exact"]) for row in variant_ids),
            "variant_id_min_recall": min(float(row["recall"]) for row in variant_ids),
            "variant_id_min_jaccard": min(float(row["jaccard"]) for row in variant_ids),
            "captured_p1_cpu_r0_id_exact": sum(boolean(row["exact"]) for row in capture_ids),
            "captured_p1_cpu_r0_id_comparisons": len(capture_ids),
            "captured_p1_cpu_r0_metrics_within_tolerance": summary["captured_p1_cpu_r0_metrics_within_tolerance"],
        }
        aggregate["sequences"][sequence] = sequence_result
        for key in sorted({(row["variant"], row["test"], row["metric"]) for row in metrics}):
            selected = [row for row in metrics if (row["variant"], row["test"], row["metric"]) == key]
            worst = max(selected, key=lambda row: (int(row["violations"]), float(row["max_absolute_error"])))
            worst_rows.append({
                "sequence": sequence, "variant": key[0], "test": key[1], "metric": key[2],
                "checks": len(selected), "all_pass": all(boolean(row["pass"]) for row in selected),
                "byte_equal_checks": sum(boolean(row["byte_equal"]) for row in selected),
                "total_violations": sum(int(row["violations"]) for row in selected),
                "worst_frame": worst["frame"], "worst_layer": worst["layer"],
                "max_absolute_error": max(float(row["max_absolute_error"]) for row in selected),
                "max_relative_l2": max(float(row["relative_l2"]) for row in selected),
            })
    aggregate["status"] = "PASS" if all(
        sequence["status"] == "PASS" for sequence in aggregate["sequences"].values()) else "FAIL"
    write_csv(OUT / "numerical_worst_by_metric.csv", worst_rows)
    write_json(OUT / "numerical_aggregate.json", aggregate)
    return aggregate


def performance_analysis() -> dict:
    run_rows, pair_rows, cumulative_rows, theory_rows = [], [], [], []
    aggregate = {"status": "PASS", "sequences": {}, "measurement_boundary": (
        "Four-layer serial Self-Attention + dynamic S64 Selector + compact Cross-Attention + FFN + recent; "
        "initialization reported separately; asset loading excluded; not E2E") }
    for sequence in SEQUENCES:
        rows = read_csv(OUT / f"{sequence}_performance_raw.csv")
        assert len(rows) == 3 * 5 * 11, (sequence, len(rows))
        for row in rows:
            for field in ("round", "frame", "online_N"):
                row[field] = int(row[field])
            for field in ("init_ms", "frame_ms", "cumulative_ms", "selector_kv_prepare_ms", "cross_attention_ms"):
                row[field] = float(row[field])
            for field in ("condition_union_tokens", "cache_allocated_bytes", "cache_effective_payload_bytes",
                          "process_peak_working_set_bytes", "full_k_logical_bytes",
                          "compact_kv_logical_bytes", "attention_scores_logical_bytes"):
                row[field] = int(row[field])
        by_run = {(row["round"], row["variant"]): [] for row in rows}
        for row in rows:
            by_run[(row["round"], row["variant"])].append(row)
        for selected in by_run.values():
            selected.sort(key=lambda row: row["online_N"])
            assert [row["online_N"] for row in selected] == list(range(1, 12))
        sequence_result = {"variants": {}, "paired_crossover": {}}
        for variant in VARIANTS:
            variant_rows = [row for row in rows if row["variant"] == variant]
            steady = [row["frame_ms"] for row in variant_rows if row["online_N"] >= 2]
            runs = []
            for round_id in range(3):
                selected = by_run[(round_id, variant)]
                total = selected[-1]["cumulative_ms"]
                run = {
                    "sequence": sequence, "round": round_id, "variant": variant,
                    "init_ms": selected[0]["init_ms"], "online_ms": sum(row["frame_ms"] for row in selected),
                    "selector_kv_prepare_ms": sum(row["selector_kv_prepare_ms"] for row in selected),
                    "cross_attention_ms": sum(row["cross_attention_ms"] for row in selected),
                    "steady_frame_ms_N2_N11": sum(row["frame_ms"] for row in selected if row["online_N"] >= 2),
                    "total_ms_including_init": total,
                    "cache_allocated_bytes": selected[-1]["cache_allocated_bytes"],
                    "cache_effective_payload_bytes": selected[-1]["cache_effective_payload_bytes"],
                    "process_peak_working_set_bytes": max(row["process_peak_working_set_bytes"] for row in selected),
                    "r4_union_tokens_N11": selected[-1]["condition_union_tokens"] if variant == "R4" else 0,
                }
                runs.append(run)
                run_rows.append(run)
                reference = by_run[(round_id, "R0")]
                reference_total = reference[-1]["cumulative_ms"]
                reference_online = sum(row["frame_ms"] for row in reference)
                pair = {
                    "sequence": sequence, "round": round_id, "variant": variant,
                    "r0_total_ms": reference_total, "variant_total_ms": total,
                    "paired_net_ms": reference_total - total,
                    "paired_reduction_percent": 100 * (reference_total - total) / reference_total,
                    "paired_speedup": reference_total / total,
                    "r0_online_ms_excluding_init": reference_online,
                    "variant_online_ms_excluding_init": run["online_ms"],
                    "paired_online_net_ms_excluding_init": reference_online - run["online_ms"],
                }
                pair_rows.append(pair)
            totals = [run["total_ms_including_init"] for run in runs]
            sequence_result["variants"][variant] = {
                "frame_ms_all": stats([row["frame_ms"] for row in variant_rows]),
                "frame_ms_steady_N2_N11": stats(steady),
                "selector_kv_prepare_ms_all": stats([row["selector_kv_prepare_ms"] for row in variant_rows]),
                "cross_attention_ms_all": stats([row["cross_attention_ms"] for row in variant_rows]),
                "init_ms": stats([run["init_ms"] for run in runs]),
                "total_ms_including_init_N11": stats(totals),
                "cache_allocated_bytes": max(run["cache_allocated_bytes"] for run in runs),
                "cache_allocated_MiB": max(run["cache_allocated_bytes"] for run in runs) / 2**20,
                "cache_effective_payload_bytes": max(run["cache_effective_payload_bytes"] for run in runs),
                "full_k_logical_bytes_per_frame": stats([row["full_k_logical_bytes"] for row in variant_rows]),
                "compact_kv_logical_bytes_per_frame": stats([row["compact_kv_logical_bytes"] for row in variant_rows]),
                "attention_scores_logical_bytes_per_frame": stats([row["attention_scores_logical_bytes"] for row in variant_rows]),
                "process_peak_working_set_bytes": max(run["process_peak_working_set_bytes"] for run in runs),
                "paired_total_net_ms": stats([
                    row["paired_net_ms"] for row in pair_rows
                    if row["sequence"] == sequence and row["variant"] == variant]),
                "paired_total_reduction_percent": stats([
                    row["paired_reduction_percent"] for row in pair_rows
                    if row["sequence"] == sequence and row["variant"] == variant]),
                "paired_online_net_ms_excluding_init": stats([
                    row["paired_online_net_ms_excluding_init"] for row in pair_rows
                    if row["sequence"] == sequence and row["variant"] == variant]),
                "positive_paired_rounds": sum(
                    row["paired_net_ms"] > 0 for row in pair_rows
                    if row["sequence"] == sequence and row["variant"] == variant),
            }
            for n in range(1, 12):
                selected = [by_run[(round_id, variant)][n - 1]["cumulative_ms"] for round_id in range(3)]
                reference = [by_run[(round_id, "R0")][n - 1]["cumulative_ms"] for round_id in range(3)]
                paired = [r0 - value for r0, value in zip(reference, selected)]
                cumulative_rows.append({
                    "sequence": sequence, "variant": variant, "online_N": n,
                    "variant_mean_cumulative_ms": st.mean(selected), "r0_mean_cumulative_ms": st.mean(reference),
                    "mean_paired_net_ms": st.mean(paired), "sd_paired_net_ms": st.stdev(paired),
                    "positive_rounds": sum(value > 0 for value in paired),
                    "mean_reduction_percent": 100 * st.mean(paired) / st.mean(reference),
                })
            crossover = next((n for n in range(1, 12) if all(
                by_run[(round_id, variant)][n - 1]["cumulative_ms"] < by_run[(round_id, "R0")][n - 1]["cumulative_ms"]
                for round_id in range(3))), None)
            sustained_crossover = next((n for n in range(1, 12) if all(
                by_run[(round_id, variant)][m - 1]["cumulative_ms"] < by_run[(round_id, "R0")][m - 1]["cumulative_ms"]
                for m in range(n, 12) for round_id in range(3))), None)
            sequence_result["paired_crossover"][variant] = {
                "earliest_N_all_three_rounds_faster": crossover,
                "sustained_N_all_three_rounds_faster_through_N11": sustained_crossover,
                "no_crossover_within_measured_N1_N11": crossover is None,
                "no_sustained_crossover_within_measured_N1_N11": sustained_crossover is None,
            }
            r4_first = by_run[(0, "R4")]
            for n in range(1, 12):
                union_tokens = r4_first[n - 1]["condition_union_tokens"]
                theory = {
                    "R0": n * (K_FULL_GFLOPS + V_COMPACT_GFLOPS),
                    "R1": K_FULL_GFLOPS + n * V_COMPACT_GFLOPS,
                    "R2": n * K_FULL_GFLOPS + V_FULL_GFLOPS,
                    "R3": K_FULL_GFLOPS + V_FULL_GFLOPS,
                    "R4": K_FULL_GFLOPS + union_tokens * V_TOKEN_GFLOPS,
                }
                theory_rows.append({
                    "sequence": sequence, "variant": variant, "online_N": n,
                    "r4_actual_cumulative_union_tokens_all_layers": union_tokens,
                    "condition_projection_GFLOPs": theory[variant],
                    "scope": "Condition K/V projection only; common dynamic and attention compute excluded; not latency",
                })
        aggregate["sequences"][sequence] = sequence_result
    write_csv(OUT / "performance_run_summary.csv", run_rows)
    write_csv(OUT / "performance_paired_rounds.csv", pair_rows)
    write_csv(OUT / "performance_cumulative_by_n.csv", cumulative_rows)
    write_csv(OUT / "theoretical_condition_projection_by_n.csv", theory_rows)
    write_json(OUT / "performance_aggregate.json", aggregate)
    return aggregate


def cache_behavior_analysis() -> dict:
    result = {"schema": "kvr01-cache-behavior/v1", "sequences": {}}
    for sequence in SEQUENCES:
        rows = read_csv(OUT / f"{sequence}.cache_events.csv")
        performance_rows = read_csv(OUT / f"{sequence}_performance_raw.csv")
        sequence_result = {"variants": {}}
        for variant in VARIANTS:
            timed = [row for row in performance_rows if row["variant"] == variant and int(row["round"]) == 0]
            assert len(timed) == 11
            k_tokens = sum(int(row["condition_k_projection_tokens"]) for row in timed)
            expected_k = 180224 if variant in ("R0", "R2") else 0
            assert k_tokens == expected_k, (sequence, variant, k_tokens)
            item = {
                "online_condition_k_projection_tokens_all_layers": k_tokens,
                "expected_online_condition_k_projection_tokens": expected_k,
                "full_condition_k_repeated_online": k_tokens != 0,
            }
            if variant == "R4":
                selected = [row for row in rows if row["variant"] == variant]
                assert len(selected) == 44
                after_first = [row for row in selected if int(row["frame"]) > 7]
                misses = sum(int(row["condition_v_miss_tokens"]) for row in after_first)
                final = [row for row in selected if int(row["frame"]) == 17]
                union_by_layer = {int(row["layer"]): int(row["condition_union_tokens"]) for row in final}
                item.update({
                    "v_miss_tokens_after_first": misses,
                    "post_first_selected_v_cache_hit_rate": 1 - misses / (2048 * len(after_first)),
                    "cumulative_union_tokens_by_layer_N11": union_by_layer,
                    "cumulative_union_tokens_all_layers_N11": sum(union_by_layer.values()),
                })
            sequence_result["variants"][variant] = item
        invalidation = json.loads((OUT / f"{sequence}_invalidation_tests.json").read_text(encoding="utf-8"))
        sequence_result["invalidation_status"] = invalidation["status"]
        sequence_result["invalidation_checks"] = len(invalidation["tests"])
        result["sequences"][sequence] = sequence_result
    result["scope"] = "Actual dynamic-selector Replay cache events; initialization counters are enforced by the single initialize call per run"
    write_json(OUT / "cache_behavior_summary.json", result)
    return result


def cat_analysis() -> dict:
    selection = json.loads((OUT / "sample_selection.json").read_text(encoding="utf-8"))
    union = read_csv(OUT / "p0_cumulative_union_by_frame.csv")
    selected_n11 = [row for row in union if int(row["online_N"]) == 11]
    result = {
        "scope": "P0 topology-only screening across six CAT-00 videos; not actual SCMA online IDs and not CAT acceleration evidence",
        "videos": selection["all_videos"],
        "selected_sequences": [row["sequence"] for row in selection["selected"]],
        "selected_by_frozen_pre_performance_rule": selection["frozen_before_performance"],
        "mean_selected_row_runs_N11": st.mean(float(row["selected_row_runs"]) for row in selected_n11),
        "mean_selected_largest4_share_N11": st.mean(float(row["selected_largest4_share"]) for row in selected_n11),
        "interpretation": (
            "A token-major full Post-RoPE K / Projected V bank can serve both temporal reuse and CAT Gather. "
            "Shared allocation and validity metadata are potentially reusable; zero-copy, block-contiguity, "
            "CAT speedup, and mobile benefit remain unverified."),
    }
    write_json(OUT / "cat_synergy_analysis.json", result)
    return result


def main() -> None:
    numerical = numerical_analysis()
    performance = performance_analysis()
    cache = cache_behavior_analysis()
    cat = cat_analysis()
    write_json(OUT / "analysis_summary.json", {
        "schema": "kvr01-analysis-summary/v1",
        "numerical_status": numerical["status"], "performance_status": performance["status"],
        "causal_closed_loop_quality_claim": False, "mobile_or_cat_performance_claim": False,
        "raw_tensors_models_dataset_predictions_published": False,
        "files": [
            "numerical_aggregate.json", "numerical_worst_by_metric.csv",
            "performance_run_summary.csv", "performance_paired_rounds.csv",
            "performance_cumulative_by_n.csv", "theoretical_condition_projection_by_n.csv",
            "cache_behavior_summary.json", "cat_synergy_analysis.json",
        ],
    })
    print(json.dumps({"status": "PASS", "numerical": numerical["status"],
                      "performance": performance["status"], "cache_sequences": len(cache["sequences"])}, indent=2))


if __name__ == "__main__":
    main()
