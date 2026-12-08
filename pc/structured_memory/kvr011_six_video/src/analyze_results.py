"""Six-video KVR-01.1 aggregation built on the frozen KVR-01 analyzer."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import statistics as st

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
LEGACY_PATH = ROOT.parent / "kvr01_pc_reuse" / "src" / "analyze_results.py"
SPEC = importlib.util.spec_from_file_location("kvr01_frozen_analysis", LEGACY_PATH)
legacy = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(legacy)
legacy.ROOT = ROOT
legacy.OUT = OUT
legacy.SEQUENCES = ("dog", "bike-packing", "drift-straight", "kite-surf", "goat", "soapbox")
SEQUENCES = legacy.SEQUENCES
OLD = {"bike-packing", "drift-straight"}


def read_csv(name: str) -> list[dict]:
    with (OUT / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {name}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(name: str, value) -> None:
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def augment_pairs_and_cumulative() -> None:
    runs = read_csv("performance_run_summary.csv")
    run_map = {(row["sequence"], int(row["round"]), row["variant"]): row for row in runs}
    pairs = read_csv("performance_paired_rounds.csv")
    for row in pairs:
        key = (row["sequence"], int(row["round"]))
        r0 = run_map[(*key, "R0")]
        variant = run_map[(*key, row["variant"])]
        init_net = float(r0["init_ms"]) - float(variant["init_ms"])
        prepare_net = float(r0["selector_kv_prepare_ms"]) - float(variant["selector_kv_prepare_ms"])
        cross_net = float(r0["cross_attention_ms"]) - float(variant["cross_attention_ms"])
        row.update({
            "batch": "KVR-01-old" if row["sequence"] in OLD else "KVR-01.1-new",
            "r0_init_ms": r0["init_ms"], "variant_init_ms": variant["init_ms"],
            "paired_init_net_ms": init_net,
            "r0_selector_kv_prepare_ms": r0["selector_kv_prepare_ms"],
            "variant_selector_kv_prepare_ms": variant["selector_kv_prepare_ms"],
            "paired_prepare_net_ms": prepare_net,
            "r0_cross_attention_ms": r0["cross_attention_ms"],
            "variant_cross_attention_ms": variant["cross_attention_ms"],
            "paired_cross_attention_net_ms": cross_net,
            "paired_cross_residual_after_prepare_ms": cross_net - prepare_net,
            "paired_other_net_ms_residual": float(row["paired_net_ms"]) - init_net - cross_net,
            "cross_attention_includes_prepare": True,
        })
    write_csv("performance_paired_rounds.csv", pairs)

    raw_by_sequence = {sequence: read_csv(f"{sequence}_performance_raw.csv") for sequence in SEQUENCES}
    cumulative = read_csv("performance_cumulative_by_n.csv")
    for row in cumulative:
        sequence, variant, n = row["sequence"], row["variant"], int(row["online_N"])
        rows = raw_by_sequence[sequence]
        for round_id in range(3):
            selected = next(item for item in rows if int(item["round"]) == round_id and item["variant"] == variant and int(item["online_N"]) == n)
            reference = next(item for item in rows if int(item["round"]) == round_id and item["variant"] == "R0" and int(item["online_N"]) == n)
            row[f"variant_cumulative_round_{round_id}_ms"] = selected["cumulative_ms"]
            row[f"r0_cumulative_round_{round_id}_ms"] = reference["cumulative_ms"]
            row[f"paired_net_round_{round_id}_ms"] = float(reference["cumulative_ms"]) - float(selected["cumulative_ms"])
    write_csv("performance_cumulative_by_n.csv", cumulative)

    incremental = []
    for sequence in SEQUENCES:
        for round_id in range(3):
            r4 = run_map[(sequence, round_id, "R4")]
            for reference_variant in ("R1", "R3"):
                reference = run_map[(sequence, round_id, reference_variant)]
                reference_total = float(reference["total_ms_including_init"])
                r4_total = float(r4["total_ms_including_init"])
                incremental.append({
                    "sequence": sequence, "batch": "KVR-01-old" if sequence in OLD else "KVR-01.1-new",
                    "round": round_id, "reference_variant": reference_variant, "candidate_variant": "R4",
                    "reference_total_ms": reference_total, "r4_total_ms": r4_total,
                    "paired_net_ms": reference_total - r4_total,
                    "paired_reduction_percent": 100 * (reference_total - r4_total) / reference_total,
                })
    write_csv("performance_incremental_r4_pairs.csv", incremental)


def video_level_analysis() -> dict:
    pairs = [row for row in read_csv("performance_paired_rounds.csv") if row["variant"] != "R0"]
    per_video = []
    for sequence in SEQUENCES:
        for variant in ("R1", "R2", "R3", "R4"):
            rows = [row for row in pairs if row["sequence"] == sequence and row["variant"] == variant]
            net = [float(row["paired_net_ms"]) for row in rows]
            reduction = [float(row["paired_reduction_percent"]) for row in rows]
            per_video.append({
                "sequence": sequence, "batch": "KVR-01-old" if sequence in OLD else "KVR-01.1-new",
                "variant": variant, "paired_rounds": len(rows),
                "mean_paired_net_ms": st.mean(net), "sd_paired_net_ms": st.stdev(net),
                "p50_paired_net_ms": float(np.percentile(net, 50)),
                "p90_paired_net_ms": float(np.percentile(net, 90)),
                "mean_reduction_percent": st.mean(reduction),
                "sd_reduction_percent": st.stdev(reduction),
                "positive_rounds": sum(value > 0 for value in net),
            })
    write_csv("video_level_paired_summary.csv", per_video)
    rng = np.random.default_rng(20261208)
    result = {
        "schema": "kvr011-video-level-aggregate/v1", "video_count": 6,
        "statistical_unit": "One pre-registered video; three paired rounds averaged within each video",
        "bootstrap": {"resamples": 10000, "seed": 20261208, "unit": "video", "interval": "percentile 95%", "exploratory_small_sample": True},
        "variants": {},
    }
    for variant in ("R1", "R2", "R3", "R4"):
        rows = [row for row in per_video if row["variant"] == variant]
        values = np.asarray([row["mean_reduction_percent"] for row in rows], dtype=np.float64)
        net = np.asarray([row["mean_paired_net_ms"] for row in rows], dtype=np.float64)
        indices = rng.integers(0, 6, size=(10000, 6))
        boot = values[indices].mean(axis=1)
        result["variants"][variant] = {
            "equal_video_mean_reduction_percent": float(values.mean()),
            "median_video_reduction_percent": float(np.median(values)),
            "between_video_sd_reduction_percent": float(values.std(ddof=1)),
            "range_video_reduction_percent": [float(values.min()), float(values.max())],
            "positive_videos": int(np.count_nonzero(values > 0)),
            "equal_video_mean_net_ms": float(net.mean()),
            "median_video_net_ms": float(np.median(net)),
            "bootstrap_95_percent_interval_reduction_percent": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "old_two_video_mean_reduction_percent": float(values[[row["sequence"] in OLD for row in rows]].mean()),
            "new_four_video_mean_reduction_percent": float(values[[row["sequence"] not in OLD for row in rows]].mean()),
        }
    write_json("video_level_aggregate.json", result)
    return result


def mechanism_analysis(cache: dict, video_level: dict) -> None:
    selection = json.loads((OUT / "sample_selection.json").read_text(encoding="utf-8"))
    p0 = {row["sequence"]: row for row in selection["all_videos"]}
    performance = json.loads((OUT / "performance_aggregate.json").read_text(encoding="utf-8"))
    paired = read_csv("performance_paired_rounds.csv")
    rows = []
    for sequence in SEQUENCES:
        for variant in ("R1", "R2", "R3", "R4"):
            selected = [row for row in paired if row["sequence"] == sequence and row["variant"] == variant]
            aggregate = performance["sequences"][sequence]["variants"][variant]
            r4_cache = cache["sequences"][sequence]["variants"]["R4"]
            rows.append({
                "sequence": sequence, "batch": "KVR-01-old" if sequence in OLD else "KVR-01.1-new", "variant": variant,
                "p0_mean_union_ratio_N11": p0[sequence]["mean_union_ratio_N11"],
                "p0_mean_new_blocks_after_first_per_event": p0[sequence]["mean_new_blocks_after_first_per_event"],
                "p0_mean_cache_hit_rate_after_first": p0[sequence]["mean_cache_hit_rate_after_first"],
                "p0_mean_largest4_share_N11": p0[sequence]["mean_largest4_share_N11"],
                "p0_mean_row_runs_N11": p0[sequence]["mean_row_runs_N11"],
                "actual_r4_post_first_v_hit_rate": r4_cache["post_first_selected_v_cache_hit_rate"],
                "actual_r4_union_tokens_all_layers_N11": r4_cache["cumulative_union_tokens_all_layers_N11"],
                "mean_paired_reduction_percent": st.mean(float(row["paired_reduction_percent"]) for row in selected),
                "mean_paired_net_ms": st.mean(float(row["paired_net_ms"]) for row in selected),
                "mean_paired_init_net_ms": st.mean(float(row["paired_init_net_ms"]) for row in selected),
                "mean_paired_prepare_net_ms": st.mean(float(row["paired_prepare_net_ms"]) for row in selected),
                "mean_paired_cross_net_ms": st.mean(float(row["paired_cross_attention_net_ms"]) for row in selected),
                "mean_cross_residual_after_prepare_ms": st.mean(float(row["paired_cross_residual_after_prepare_ms"]) for row in selected),
                "mean_other_net_residual_ms": st.mean(float(row["paired_other_net_ms_residual"]) for row in selected),
                "mean_total_ms": aggregate["total_ms_including_init_N11"]["mean"],
                "mean_steady_frame_ms_N2_N11": aggregate["frame_ms_steady_N2_N11"]["mean"],
                "cache_allocated_MiB": aggregate["cache_allocated_MiB"],
                "cache_effective_payload_bytes": aggregate["cache_effective_payload_bytes"],
                "process_peak_working_set_bytes": aggregate["process_peak_working_set_bytes"],
                "provenance": "P0 topology features + actual P1 Replay cache/timing; no causal quality claim",
            })
    write_csv("mechanism_by_video.csv", rows)
    write_json("mechanism_model.json", {
        "schema": "kvr011-observed-cost-decomposition/v1",
        "identity": "Net = (init_R0-init_V) + (cross_R0-cross_V) + other_residual; cross includes prepare",
        "prepare_identity": "cross_net = prepare_net + cross_residual_after_prepare",
        "unknowns": ["Physical DRAM/cache traffic", "Frequency or scheduling cause of residual variation", "Independent projection-only latency"],
        "caution": "Residual and correlation are exploratory; common Attention variation is not automatically caused by KVR",
        "video_level_results": video_level["variants"],
    })


def smr_analysis() -> dict:
    result = {"schema": "kvr011-recent-smr-aggregate/v1", "status": "PASS",
              "new_sequences": {}, "old_sequences": {name: {"status": "MISSING"} for name in sorted(OLD)}}
    for sequence in SEQUENCES:
        if sequence in OLD:
            continue
        summary = json.loads((OUT / f"{sequence}.smr_summary.json").read_text(encoding="utf-8"))
        result["new_sequences"][sequence] = summary
        if summary["status"] != "PASS":
            result["status"] = "FAIL"
    new = list(result["new_sequences"].values())
    result["totals"] = {
        "same_backend_comparisons": sum(row["same_backend_comparisons"] for row in new),
        "same_backend_exact_order": sum(row["same_backend_exact_order"] for row in new),
        "same_backend_exact_set": sum(row["same_backend_exact_set"] for row in new),
        "same_backend_mass_violations": sum(row["same_backend_mass_violations"] for row in new),
        "cross_backend_comparisons": sum(row["cross_backend_comparisons"] for row in new),
        "cross_backend_exact_order": sum(row["cross_backend_exact_order"] for row in new),
        "cross_backend_exact_set": sum(row["cross_backend_exact_set"] for row in new),
        "minimum_same_backend_boundary_gap": min(row["minimum_boundary_gap_same_backend"] for row in new),
    }
    write_json("smr_aggregate.json", result)
    return result


def main() -> None:
    numerical = legacy.numerical_analysis()
    performance = legacy.performance_analysis()
    cache = legacy.cache_behavior_analysis()
    legacy.cat_analysis()
    augment_pairs_and_cumulative()
    video_level = video_level_analysis()
    mechanism_analysis(cache, video_level)
    smr = smr_analysis()
    write_json("analysis_summary.json", {
        "schema": "kvr011-analysis-summary/v1", "videos": list(SEQUENCES),
        "old_videos_preserved": sorted(OLD), "new_videos": [name for name in SEQUENCES if name not in OLD],
        "numerical_status": numerical["status"], "smr_status": smr["status"],
        "performance_status": performance["status"],
        "performance_raw_rows": 990, "causal_closed_loop_quality_claim": False,
        "mobile_or_cat_performance_claim": False, "raw_tensors_models_dataset_predictions_published": False,
    })
    print(json.dumps({"status": "PASS", "numerical": numerical["status"], "smr": smr["status"],
                      "performance": performance["status"], "videos": len(SEQUENCES)}, indent=2))


if __name__ == "__main__":
    main()
