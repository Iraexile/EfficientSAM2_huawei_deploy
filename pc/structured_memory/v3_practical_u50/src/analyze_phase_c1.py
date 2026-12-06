"""Analyze Phase C.1 native BF16 storage and F7 SMR ranking evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw/phase_c/cpu"


def bf16_round(value):
    value = np.asarray(value, dtype=np.float32)
    bits = value.view(np.uint32).copy()
    bits += np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    bits &= np.uint32(0xFFFF0000)
    return bits.view(np.float32)


def midpoint_value(value):
    value = np.asarray(value, dtype=np.float32)
    bits = value.view(np.uint32).copy() & np.uint32(0x7FFFFFFF)
    lower_bits = bits & np.uint32(0xFFFF0000)
    upper_bits = lower_bits + np.uint32(0x10000)
    lower = lower_bits.view(np.float32).astype(np.float64)
    upper = upper_bits.view(np.float32).astype(np.float64)
    return (lower + upper) / 2


def midpoint_distance(value):
    value = np.asarray(value, dtype=np.float32)
    return np.abs(np.abs(value.astype(np.float64)) - midpoint_value(value))


def float_stats(actual, expected):
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = 1e-4 + 1e-4 * np.abs(expected.astype(np.float64))
    norm = np.linalg.norm(expected.astype(np.float64).ravel())
    return {
        "count": int(delta.size), "max_absolute_error": float(delta.max()),
        "mean_absolute_error": float(delta.mean()), "p90_absolute_error": float(np.quantile(delta, .9)),
        "p99_absolute_error": float(np.quantile(delta, .99)),
        "relative_l2": float(np.linalg.norm((actual - expected).astype(np.float64).ravel()) / norm) if norm else None,
        "violations": int(np.count_nonzero(delta > tolerance)),
        "nonfinite": int(np.count_nonzero(~np.isfinite(actual))),
        "pass": bool(np.all(delta <= tolerance) and np.isfinite(actual).all()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()
    directory = RAW / args.suite
    bundle = ROOT / f"artifacts/phase_c1_bundles/{args.suite}"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    mode = manifest["mode"]
    ref = ROOT / ("artifacts/phase_c1_video/e0_reference" if mode == "C0" else "artifacts/phase_c_video/reference")
    report = (directory / "video_report.txt").read_text(encoding="utf-8", errors="replace")
    records = []
    for frame in range(8):
        fn = f"F{frame:02d}"
        expected_raw = np.load(ref / fn / "memory_encoder_fp32.npy", allow_pickle=False)
        expected_bank = np.load(ref / f"{fn}_memory_encoder_o0.npy", allow_pickle=False)
        actual_raw = np.fromfile(directory / f"diag_{fn}_memory_encoder.bin", dtype=np.float32).reshape(expected_raw.shape)
        actual_bank = bf16_round(actual_raw)
        different = actual_bank.view(np.uint32) != expected_bank.view(np.uint32)
        indices = np.argwhere(different)
        midpoint = midpoint_value(expected_raw)
        signed_distance = np.abs(expected_raw.astype(np.float64)) - midpoint
        distance = np.abs(signed_distance)
        mismatch_distance = distance[different]
        mismatches = []
        for index in indices[:32]:
            index = tuple(int(value) for value in index)
            mismatches.append({
                "index": index, "expected_raw": float(expected_raw[index]), "actual_raw": float(actual_raw[index]),
                "expected_raw_bits": f"{int(expected_raw.view(np.uint32)[index]):08x}",
                "actual_raw_bits": f"{int(actual_raw.view(np.uint32)[index]):08x}",
                "expected_bank": float(expected_bank[index]), "actual_bank": float(actual_bank[index]),
                "expected_bank_bits": f"{int(expected_bank.view(np.uint32)[index]):08x}",
                "actual_bank_bits": f"{int(actual_bank.view(np.uint32)[index]):08x}",
                "expected_signed_midpoint_distance": float(signed_distance[index]),
                "absolute_midpoint_distance": float(distance[index]),
            })
        records.append({
            "frame": frame, "raw_fp32": float_stats(actual_raw, expected_raw),
            "bank_bit_differences": int(different.sum()), "bank_max_absolute_error": float(np.max(np.abs(actual_bank - expected_bank))),
            "mismatch_reference_midpoint_distance": {
                "min": float(mismatch_distance.min()) if mismatch_distance.size else None,
                "median": float(np.median(mismatch_distance)) if mismatch_distance.size else None,
                "p90": float(np.quantile(mismatch_distance, .9)) if mismatch_distance.size else None,
                "max": float(mismatch_distance.max()) if mismatch_distance.size else None,
            },
            "mismatches": mismatches,
        })
    smr_records = []
    if (directory / "diag_F07_smr_mass0.bin").is_file():
        for layer in range(4):
            mass_base = 9 if mode == "C2" else 5
            id_base = 5 if mode == "C2" else 1
            actual_mass = np.fromfile(directory / f"diag_F07_smr_mass{layer}.bin", dtype=np.float32)
            expected_mass = np.fromfile(bundle / f"models/F07/ref_{mass_base + layer}.bin", dtype=np.float32)
            expected_ids = np.fromfile(bundle / f"models/F07/ref_{id_base + layer}.bin", dtype=np.int64)
            derived_ids = np.sort(np.argsort(-actual_mass, kind="stable")[:204].astype(np.int64))
            native_ids_path = directory / f"diag_F07_smr_token_ids{layer}.bin"
            actual_ids = (np.fromfile(native_ids_path, dtype=np.int64) if native_ids_path.is_file()
                          else derived_ids)
            id_source = "native_returned_ids" if native_ids_path.is_file() else "stable_argsort_derivation_only"
            expected_set, actual_set = set(expected_ids.tolist()), set(actual_ids.tolist())
            intersection = len(expected_set & actual_set)
            union = len(expected_set | actual_set)
            replaced = sorted(expected_set - actual_set)
            inserted = sorted(actual_set - expected_set)
            ref_sorted = np.sort(expected_mass)[::-1]
            actual_sorted = np.sort(actual_mass)[::-1]
            ref_threshold = float(ref_sorted[203])
            actual_threshold = float(actual_sorted[203])
            expected_ranks = np.empty(4096, dtype=np.int64)
            actual_ranks = np.empty(4096, dtype=np.int64)
            expected_ranks[np.argsort(-expected_mass, kind="stable")] = np.arange(4096)
            actual_ranks[np.argsort(-actual_mass, kind="stable")] = np.arange(4096)
            match = re.search(rf"CHECK_INT F07 smr_token_ids{layer} different=(\d+)", report)
            reported_different = int(match.group(1)) if match else None
            smr_records.append({
                "layer": layer, "score_error": float_stats(actual_mass, expected_mass),
                "id_source": id_source,
                "reported_positional_differences": reported_different,
                "actual_positional_differences": int(np.count_nonzero(actual_ids != expected_ids)),
                "derived_positional_differences": int(np.count_nonzero(derived_ids != expected_ids)),
                "derived_ids_match_native_report": reported_different == int(np.count_nonzero(derived_ids != expected_ids)),
                "native_ids_match_stable_derivation": bool(np.array_equal(actual_ids, derived_ids)),
                "recall_at_204": intersection / 204, "jaccard_at_204": intersection / union,
                "replaced_count": len(replaced), "inserted_count": len(inserted),
                "replaced_ids": replaced, "inserted_ids": inserted,
                "replaced_reference_attention_mass": float(expected_mass[replaced].sum()),
                "replaced_reference_mass_fraction": float(expected_mass[replaced].sum() / expected_mass.sum()),
                "inserted_native_attention_mass": float(actual_mass[inserted].sum()),
                "reference_top204_score": ref_threshold, "reference_top205_score": float(ref_sorted[204]),
                "reference_boundary_gap": ref_threshold - float(ref_sorted[204]),
                "native_top204_score": actual_threshold, "native_top205_score": float(actual_sorted[204]),
                "native_boundary_gap": actual_threshold - float(actual_sorted[204]),
                "reference_scores_at_threshold": int(np.count_nonzero(expected_mass == ref_threshold)),
                "native_scores_at_threshold": int(np.count_nonzero(actual_mass == actual_threshold)),
                "rank_spearman": float(np.corrcoef(expected_ranks, actual_ranks)[0, 1]),
                "selected_ids_canonical_ascending": bool(np.all(actual_ids[:-1] < actual_ids[1:])),
            })
    checks = []
    for line in report.splitlines():
        if line.startswith(("CHECK ", "CHECK_INT ", "CHECK_BANK ")):
            checks.append(line)
    final = next((line for line in reversed(report.splitlines()) if line.startswith("PHASE_C_VIDEO_SMOKE_")), "")
    result = {
        "suite": args.suite, "mode": mode, "diagnostic_injection": manifest["diagnostic_injection"],
        "final_acceptance_eligible": manifest["final_acceptance_eligible"], "final_line": final,
        "bf16_records": records, "smr_records": smr_records, "check_lines": checks,
        "historical_phase_c_fail_preserved": True, "historical_phase_a_fail_preserved": True,
    }
    output = ROOT / f"results/phase_c1/analysis_{args.suite}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (ROOT / f"results/phase_c1/bf16_{args.suite}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("frame", "raw_max_abs", "raw_violations", "bank_bit_differences", "bank_max_abs"))
        writer.writeheader()
        for row in records:
            writer.writerow({"frame": row["frame"], "raw_max_abs": row["raw_fp32"]["max_absolute_error"],
                             "raw_violations": row["raw_fp32"]["violations"],
                             "bank_bit_differences": row["bank_bit_differences"],
                             "bank_max_abs": row["bank_max_absolute_error"]})
    print(json.dumps({"suite": args.suite, "final": final,
                      "bank_differences": [row["bank_bit_differences"] for row in records],
                      "smr": [{key: value for key, value in row.items() if key not in ("replaced_ids", "inserted_ids", "score_error")}
                              for row in smr_records]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
