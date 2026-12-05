"""Publish complete MVP05 raw timings, strict statistics, budgets, and evidence hashes."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw/phase_a/cpu"
OUT = ROOT / "results/abba"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
PAIR_MODES = [("A0", "A1"), ("A0", "A2"), ("A0", "A3"), ("A2", "A3")]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def stats(values):
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(array.size), "mean_ms": float(array.mean()),
            "p50_ms": float(np.percentile(array, 50)), "p90_ms": float(np.percentile(array, 90)),
            "p99_ms": float(np.percentile(array, 99)), "sd_ms": float(array.std(ddof=1))}


def parse_probe(text):
    build = re.search(r"^BUILD .* ms=([0-9.]+)$", text, re.M)
    preflight = re.search(r"^PREFLIGHT phase=primary status=0 ms=([0-9.]+)$", text, re.M)
    compares = re.findall(r"^COMPARE phase=(\S+) output=(\S+) max_abs=(\S+) relative_l2=(\S+) violations=(\d+) total=(\d+) nonfinite=(\d+)", text, re.M)
    return {"build_ms": float(build.group(1)) if build else None,
            "cold_primary_predict_ms": float(preflight.group(1)) if preflight else None,
            "max_absolute_error": max((float(row[2]) for row in compares), default=None),
            "max_relative_l2": max((float(row[3]) for row in compares), default=None),
            "violations": sum(int(row[4]) for row in compares),
            "nonfinite": sum(int(row[6]) for row in compares),
            "dynamic_same_build_pass": "DYNAMIC_ID_CHECK same_build=1 sequence=primary_alternate_primary primary_alternate_output_different=1 restored_primary_pass=1" in text}


def main():
    raw_rows, job_rows, evidence = [], [], []
    jobs = {}
    for directory in sorted(RAW.iterdir()):
        if not directory.is_dir() or "__A" not in directory.name:
            continue
        match = re.search(r"_r(\d+)_(\d+)_(\w+)__(A[0-3])$", directory.name)
        if not match:
            continue
        round_id, position, case_id, mode = int(match.group(1)), int(match.group(2)), match.group(3), match.group(4)
        tag = directory.name[:match.start()]
        probe_path = directory / "probe.txt"
        probe = probe_path.read_text(encoding="utf-8", errors="replace")
        metrics = parse_probe(probe)
        if "MVP05_CPU_EXIT=0" not in probe or metrics["violations"] or metrics["nonfinite"]:
            raise RuntimeError(f"Invalid device job: {directory}")
        if mode == "A3" and not metrics["dynamic_same_build_pass"]:
            raise RuntimeError(f"Dynamic-ID same-Build check missing: {directory}")
        with (directory / "samples.csv").open(newline="", encoding="utf-8") as handle:
            samples = list(csv.DictReader(handle))
        if len(samples) != 12:
            raise RuntimeError(f"Expected 12 timed samples: {directory}")
        job = {"job": directory.name, "tag": tag, "case_id": case_id, "mode": mode,
               "round": round_id, "position": position, **metrics,
               "probe_sha256": sha256(probe_path), "samples_sha256": sha256(directory / "samples.csv"),
               "output_sha256": sha256(directory / "output_0.bin")}
        job_rows.append(job); jobs[directory.name] = job
        for row in samples:
            raw_rows.append({"case_id": case_id, "mode": mode, "pair_tag": tag,
                             "round": round_id, "abba_position": position, "job": directory.name,
                             "phase": row["phase"], "iteration": int(row["iteration"]), "ms": float(row["ms"]),
                             "probe_sha256": job["probe_sha256"], "samples_sha256": job["samples_sha256"]})
        for name in ("probe.txt", "samples.csv", "output_0.bin"):
            path = directory / name
            evidence.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    expected_jobs = len(CASES) * len(PAIR_MODES) * 12
    if len(job_rows) != expected_jobs:
        raise RuntimeError(f"Expected {expected_jobs} formal jobs, found {len(job_rows)}")
    write_csv(OUT / "raw_samples.csv", raw_rows)
    write_csv(OUT / "job_metrics.csv", job_rows)
    write_csv(OUT / "device_evidence_manifest.csv", evidence)

    summaries = []
    for case in CASES:
        for a, b in PAIR_MODES:
            tag = f"{case}_{a.lower()}_{b.lower()}"
            for mode in (a, b):
                values = [row["ms"] for row in raw_rows if row["pair_tag"] == tag and row["mode"] == mode and row["phase"] == "formal"]
                summaries.append({"case_id": case, "pair": f"{a}/{b}", "mode": mode, **stats(values)})
    write_csv(OUT / "latency_summary.csv", summaries)

    round_rows = []
    for case in CASES:
        for a, b in PAIR_MODES:
            tag = f"{case}_{a.lower()}_{b.lower()}"
            for round_id in range(1, 4):
                row = {"case_id": case, "pair": f"{a}/{b}", "round": round_id}
                for mode in (a, b):
                    values = [r["ms"] for r in raw_rows if r["pair_tag"] == tag and r["mode"] == mode and r["round"] == round_id and r["phase"] == "formal"]
                    if len(values) != 20:
                        raise RuntimeError(f"Expected 20 formal values for {tag} round {round_id} {mode}")
                    row[f"{mode}_mean_ms"] = statistics.mean(values)
                    row[f"{mode}_median_ms"] = statistics.median(values)
                row["latency_reduction_mean_fraction"] = (row[f"{a}_mean_ms"] - row[f"{b}_mean_ms"]) / row[f"{a}_mean_ms"]
                if a == "A0":
                    row["T_available_ms"] = row["A0_mean_ms"] - row[f"{b}_mean_ms"]
                    row["T_budget_10_ms"] = 0.9 * row["A0_mean_ms"] - row[f"{b}_mean_ms"]
                    row["T_available_median_sensitivity_ms"] = row["A0_median_ms"] - row[f"{b}_median_ms"]
                    row["T_budget_10_median_sensitivity_ms"] = 0.9 * row["A0_median_ms"] - row[f"{b}_median_ms"]
                if (a, b) == ("A2", "A3"):
                    row["runtime_index_management_mean_ms"] = row["A3_mean_ms"] - row["A2_mean_ms"]
                    row["runtime_index_management_median_ms"] = row["A3_median_ms"] - row["A2_median_ms"]
                round_rows.append(row)
    write_csv(OUT / "paired_rounds.csv", round_rows)

    case_decisions = []
    for case in CASES:
        rows = [r for r in round_rows if r["case_id"] == case and r["pair"] == "A0/A3"]
        conservative = min(rows, key=lambda r: r["T_budget_10_ms"])
        case_decisions.append({"case_id": case, "all_three_rounds_budget_10_positive": all(r["T_budget_10_ms"] > 0 for r in rows),
                               "conservative_round": conservative["round"],
                               "conservative_T_available_ms": min(r["T_available_ms"] for r in rows),
                               "conservative_T_budget_10_ms": conservative["T_budget_10_ms"],
                               "median_sensitivity_T_available_ms": [r["T_available_median_sensitivity_ms"] for r in rows],
                               "median_sensitivity_T_budget_10_ms": [r["T_budget_10_median_sensitivity_ms"] for r in rows]})
    smoke_rows = []
    for path in sorted(RAW.glob("final_smoke_*")):
        probe = path.joinpath("probe.txt").read_text(encoding="utf-8", errors="replace")
        match = re.search(r"final_smoke_(\w+)__(A[0-3])$", path.name)
        smoke_metrics = parse_probe(probe)
        smoke_rows.append({"case_id": match.group(1), "mode": match.group(2), **smoke_metrics,
                           "pass": ("MVP05_CPU_EXIT=0" in probe and not smoke_metrics["violations"]
                                    and not smoke_metrics["nonfinite"]
                                    and (match.group(2) != "A3" or smoke_metrics["dynamic_same_build_pass"])),
                           "probe_sha256": sha256(path / "probe.txt")})
    write_csv(OUT / "smoke_summary.csv", smoke_rows)
    summary = {"status": "PASS", "formal_jobs": len(job_rows), "formal_samples": sum(r["phase"] == "formal" for r in raw_rows),
               "warmup_samples": sum(r["phase"] == "warmup" for r in raw_rows), "smoke_jobs": len(smoke_rows),
               "all_smoke_pass": len(smoke_rows) == 16 and all(r["pass"] for r in smoke_rows),
               "all_dynamic_ids_same_build_pass": all(r["dynamic_same_build_pass"] for r in job_rows if r["mode"] == "A3"),
               "strict_atol": 1e-4, "strict_rtol": 1e-4,
               "max_absolute_error": max(r["max_absolute_error"] for r in job_rows),
               "max_relative_l2": max(r["max_relative_l2"] for r in job_rows),
               "case_decisions": case_decisions,
               "overall_all_cases_rounds_budget_10_positive": all(r["all_three_rounds_budget_10_positive"] for r in case_decisions),
               "temperature": "NOT_AVAILABLE_PERMISSION_DENIED", "cpu_frequency": "NOT_AVAILABLE_PERMISSION_DENIED"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
