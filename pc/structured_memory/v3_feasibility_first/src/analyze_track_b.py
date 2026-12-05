"""Validate raw Track B outputs and summarize CPU/NPU ABBA measurements."""
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw/track_b"
MODELS = ROOT / "artifacts/track_b/models"
OUT = ROOT / "results/analysis/track_b"
CASES = [
    "single_E0_pre", "single_D1_pre", "single_D2_pre", "single_U50_pre", "single_U50_prep",
    "full_E0_pre", "full_U50_pre", "full_U50_prep", "full_D3_pre", "full_D3_prep",
    "full_D4_pre", "full_D4_prep", "full_D2_pre", "full_D2_prep", "full_D1_pre", "full_D1_prep",
]
PAIRS = [
    ("single_u50", "single_E0_pre", "single_U50_pre"),
    ("single_u50_prep", "single_E0_pre", "single_U50_prep"),
    ("full_u50_pre", "full_E0_pre", "full_U50_pre"),
    ("full_u50_prep", "full_E0_pre", "full_U50_prep"),
    ("single_d1", "single_E0_pre", "single_D1_pre"),
    ("single_d2", "single_E0_pre", "single_D2_pre"),
    ("full_d3_pre", "full_E0_pre", "full_D3_pre"),
    ("full_d3_prep", "full_E0_pre", "full_D3_prep"),
    ("full_d4_pre", "full_E0_pre", "full_D4_pre"),
    ("full_d4_prep", "full_E0_pre", "full_D4_prep"),
    ("full_d2_pre", "full_E0_pre", "full_D2_pre"),
    ("full_d2_prep", "full_E0_pre", "full_D2_prep"),
    ("full_d1_pre", "full_E0_pre", "full_D1_pre"),
    ("full_d1_prep", "full_E0_pre", "full_D1_prep"),
]


def case_id(job: str) -> str:
    matches = [case for case in CASES if job.endswith(case)]
    if len(matches) != 1: raise ValueError(f"Cannot identify case: {job}")
    return matches[0]


def number(line: str, key: str, default=float("nan")) -> float:
    match = re.search(rf"(?:^|\s){re.escape(key)}=([-+0-9.eE]+)", line)
    return float(match.group(1)) if match else default


def validate_output(backend: str, job: str, directory: Path) -> dict:
    case = case_id(job)
    output = directory / "output_0.bin"
    reference = MODELS / case / "ref_output_0.bin"
    row = {"backend": backend, "job_id": job, "case_id": case, "status": "MISSING",
           "elements": 0, "max_abs": float("nan"), "relative_l2": float("nan"), "violations": 0, "nonfinite": 0}
    if not output.is_file() or not reference.is_file(): return row
    got = np.fromfile(output, dtype=np.float32); ref = np.fromfile(reference, dtype=np.float32)
    row["elements"] = int(ref.size)
    if got.shape != ref.shape or got.size != 1048576:
        row["status"] = "FAIL_SHAPE"; return row
    delta = np.abs(got - ref)
    row.update(max_abs=float(delta.max()), relative_l2=float(np.linalg.norm(got-ref)/(np.linalg.norm(ref)+1e-30)),
               violations=int(np.count_nonzero(delta > 1e-4 + 1e-4*np.abs(ref))),
               nonfinite=int(np.count_nonzero(~np.isfinite(got))))
    row["status"] = "PASS" if row["violations"] == 0 and row["nonfinite"] == 0 else "FAIL"
    return row


def cpu_samples(job: str, directory: Path):
    probe_path = directory / "probe.txt"
    if not probe_path.is_file(): return None
    probe = probe_path.read_text(encoding="utf-8", errors="replace")
    sample_path = directory / "samples.csv"
    if not sample_path.is_file(): return None
    frame = pd.read_csv(sample_path)
    lines = probe.splitlines()
    build = next((number(line, "ms") for line in lines if line.startswith("BUILD ")), float("nan"))
    first = next((number(line, "ms") for line in lines if line.startswith("SAMPLE ")), float("nan"))
    valid = "TRACK_B_CPU_EXIT=0" in probe and "violations=0" in probe and "nonfinite=0" in probe
    return frame, build, first, valid


def npu_samples(job: str, directory: Path):
    probe_path = directory / "probe.txt"
    if not probe_path.is_file(): return None
    lines = probe_path.read_text(encoding="utf-8", errors="replace").splitlines()
    warm = [number(line, "ms") for line in lines if line.startswith("WARM iter=") and "rc=0" in line]
    if not warm: return None
    frame = pd.DataFrame({"phase": "formal", "iteration": range(len(warm)), "ms": warm})
    build = next((number(line, "ms") for line in lines if line.startswith("BUILD ")), float("nan"))
    first = next((number(line, "ms") for line in lines if line.startswith("PREDICT ")), float("nan"))
    valid = "CANN_PROBE_EXIT=0" in lines and "FALLBACK_DISABLED rc=0" in lines
    return frame, build, first, valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    validations = []
    for backend, parser_fn in (("CPU", cpu_samples), ("NPU", npu_samples)):
        root = RAW / backend.lower()
        if root.is_dir():
            for directory in sorted(p for p in root.iterdir() if p.is_dir()):
                if (directory / "probe.txt").is_file(): validations.append(validate_output(backend, directory.name, directory))
    validation_frame = pd.DataFrame(validations)
    validation_frame.to_csv(OUT / "device_output_validation.csv", index=False, lineterminator="\n")
    validation_lookup = {(r.backend, r.job_id): r.status for r in validation_frame.itertuples()} if len(validation_frame) else {}

    performance, rounds, decisions, smoke = [], [], [], []
    for backend, parser_fn in (("CPU", cpu_samples), ("NPU", npu_samples)):
        root = RAW / backend.lower()
        if not root.is_dir(): continue
        for directory in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("smoke_")):
            parsed = parser_fn(directory.name, directory)
            if parsed is None: continue
            frame, build, first, valid = parsed
            output_valid = validation_lookup.get((backend, directory.name)) == "PASS"
            lines = (directory / "probe.txt").read_text(encoding="utf-8", errors="replace").splitlines()
            compare = next((line for line in lines if line.startswith("COMPARE ")), "")
            validated = validation_frame[(validation_frame.backend == backend) & (validation_frame.job_id == directory.name)]
            pc_max_abs = float(validated.max_abs.iloc[0]) if len(validated) else number(compare, "max_abs")
            pc_relative_l2 = float(validated.relative_l2.iloc[0]) if len(validated) else number(compare, "relative_l2")
            smoke.append({"backend": backend, "job_id": directory.name, "case_id": case_id(directory.name),
                          "runtime_exit_valid": valid, "pc_output_valid": output_valid,
                          "cold_build_ms": build, "cold_predict_ms": first, "formal_or_smoke_ms": float(frame["ms"].iloc[-1]),
                          "max_abs": pc_max_abs, "relative_l2": pc_relative_l2})
        for tag, baseline, compact in PAIRS:
            for round_id in range(1, 4):
                jobs = [f"{tag}_r{round_id}_{position}_{case}" for position, case in enumerate((baseline, compact, compact, baseline))]
                parsed = [parser_fn(job, root / job) for job in jobs]
                if any(item is None for item in parsed):
                    # CPU requires the full matrix; NPU is an explicitly scoped
                    # priority matrix and may legitimately contain only smoke
                    # or a subset of completed pairs.
                    if args.allow_partial or backend == "NPU": continue
                    raise RuntimeError(f"Missing {backend} pair jobs: {jobs}")
                means = [float(item[0].loc[item[0]["phase"] == "formal", "ms"].mean()) for item in parsed]
                base_mean = (means[0] + means[3]) / 2; compact_mean = (means[1] + means[2]) / 2
                rounds.append({"backend": backend, "pair_id": tag, "round": round_id, "baseline_case": baseline,
                               "compact_case": compact, "baseline_mean_ms": base_mean, "compact_mean_ms": compact_mean,
                               "delta_compact_minus_base_ms": compact_mean-base_mean,
                               "latency_reduction": (base_mean-compact_mean)/base_mean})
            pair_rounds = [r for r in rounds if r["backend"] == backend and r["pair_id"] == tag]
            if backend == "NPU" and len(pair_rounds) != 3: continue
            if not pair_rounds: continue
            for role, case in (("baseline", baseline), ("compact", compact)):
                jobs = [f"{tag}_r{round_id}_{position}_{case}" for round_id in range(1, 4) for position in range(4)
                        if (root / f"{tag}_r{round_id}_{position}_{case}").is_dir()]
                # Select only jobs belonging to this exact case, excluding the other side of the pair.
                jobs = [job for job in jobs if case_id(job) == case]
                frames, builds, firsts = [], [], []
                valid = True
                for job in jobs:
                    frame, build, first, runtime_valid = parser_fn(job, root / job)
                    frames.append(frame); builds.append(build); firsts.append(first)
                    valid &= runtime_valid and validation_lookup.get((backend, job)) == "PASS"
                formal = pd.concat(frames).query("phase == 'formal'")["ms"].to_numpy(float)
                warmup = pd.concat(frames).query("phase == 'warmup'")["ms"].to_numpy(float)
                performance.append({"backend": backend, "pair_id": tag, "role": role, "case_id": case,
                                    "jobs": len(jobs), "formal_samples": len(formal), "warmup_samples": len(warmup),
                                    "mean_ms": formal.mean(), "p50_ms": np.quantile(formal, .5), "p90_ms": np.quantile(formal, .9),
                                    "p99_ms": np.quantile(formal, .99), "sd_ms": formal.std(ddof=1),
                                    "min_ms": formal.min(), "max_ms": formal.max(), "cold_build_mean_ms": np.mean(builds),
                                    "first_predict_mean_ms": np.mean(firsts), "runtime_and_pc_output_valid": valid})
            base = next(r for r in performance if r["backend"] == backend and r["pair_id"] == tag and r["role"] == "baseline")
            comp = next(r for r in performance if r["backend"] == backend and r["pair_id"] == tag and r["role"] == "compact")
            reductions = np.array([r["latency_reduction"] for r in pair_rounds])
            decisions.append({"backend": backend, "pair_id": tag, "baseline_case": baseline, "compact_case": compact,
                              "baseline_mean_ms": base["mean_ms"], "compact_mean_ms": comp["mean_ms"],
                              "available_budget_ms": base["mean_ms"]-comp["mean_ms"],
                              "latency_reduction": (base["mean_ms"]-comp["mean_ms"])/base["mean_ms"],
                              "round_reduction_mean": reductions.mean(), "round_reduction_sd": reductions.std(ddof=1),
                              "round_reduction_min": reductions.min(), "round_reduction_max": reductions.max(),
                              "all_3_rounds_positive": bool(np.all(reductions > 0)),
                              "repeatable_at_least_10pct": bool(np.all(reductions >= .1)),
                              "runtime_and_pc_output_valid": base["runtime_and_pc_output_valid"] and comp["runtime_and_pc_output_valid"]})
    pd.DataFrame(smoke).to_csv(OUT / "smoke_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(performance).to_csv(OUT / "performance_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(rounds).to_csv(OUT / "paired_rounds.csv", index=False, lineterminator="\n")
    pd.DataFrame(decisions).to_csv(OUT / "pair_decisions.csv", index=False, lineterminator="\n")
    expected_smoke = {(backend, f"smoke_{case}") for backend in ("CPU",) for case in CASES}
    actual_smoke = {(r["backend"], r["job_id"]) for r in smoke if r["runtime_exit_valid"] and r["pc_output_valid"]}
    complete = expected_smoke.issubset(actual_smoke)
    status = "PARTIAL" if args.allow_partial else ("PASS" if complete else "FAIL")
    (OUT / "validation.json").write_text(json.dumps({"status": status, "cpu_smoke_valid": len(actual_smoke),
        "cpu_smoke_expected": len(expected_smoke), "all_device_outputs_valid": bool(len(validation_frame) and (validation_frame["status"] == "PASS").all()),
        "temperature": "NOT_AVAILABLE_PERMISSION_DENIED", "cpu_frequency": "NOT_AVAILABLE_PERMISSION_DENIED"}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "smoke": len(smoke), "performance_rows": len(performance), "pair_decisions": len(decisions)}, indent=2))


if __name__ == "__main__": main()
