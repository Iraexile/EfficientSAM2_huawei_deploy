"""Analyze the frozen three-round ABBA runs without filtering any samples."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import shutil
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw"
OUT = ROOT / "results/profile"
T_CRITICAL_95_DF2 = 4.302653

RUN_METRICS = (
    "build_memory_online_sum_ms",
    "ma_module_online_sum_ms",
    "model_predict_online_sum_ms",
    "online_frames_wall_ms",
    "frames_wall_ms",
    "clip_wall_ms",
    "initialization_ms",
)
FRAME_METRICS = (
    "build_memory_ms",
    "ma_module_ms",
    "model_predict_ms",
    "frame_wall_ms",
)


def percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def distribution(values):
    return {
        "n": len(values),
        "mean_ms": statistics.fmean(values),
        "p50_ms": percentile(values, 0.50),
        "p90_ms": percentile(values, 0.90),
        "sd_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_ms": min(values),
        "max_ms": max(values),
    }


def parse_environment(text):
    result = {"temperatures": {}, "cpu_frequencies": {}, "process": {}, "loadavg": {}}
    for line in text.splitlines():
        if line.startswith("TEMP "):
            match = re.match(r"TEMP stage=(\w+) path=(\S+) value=(-?\d+)", line)
            if match:
                stage, path, value = match.groups()
                zone = re.search(r"thermal_zone(\d+)", path)
                key = zone.group(1) if zone else path
                result["temperatures"].setdefault(stage, {})[key] = int(value)
        elif line.startswith("CPU_FREQ "):
            match = re.match(r"CPU_FREQ stage=(\w+) cpu=(\d+) value=(\d+)", line)
            if match:
                stage, cpu, value = match.groups()
                result["cpu_frequencies"].setdefault(stage, {})[cpu] = int(value)
        elif line.startswith("PROCESS "):
            match = re.match(r"PROCESS stage=(\w+) vmrss_kb=(-?\d+) vmhwm_kb=(-?\d+) threads=(-?\d+)", line)
            if match:
                stage, rss, hwm, threads = match.groups()
                result["process"][stage] = {
                    "vmrss_kb": int(rss), "vmhwm_kb": int(hwm), "threads": int(threads)
                }
        elif line.startswith("LOADAVG "):
            match = re.match(r"LOADAVG stage=(\w+) ([\d.]+) ([\d.]+) ([\d.]+)", line)
            if match:
                stage = match.group(1)
                result["loadavg"][stage] = [float(match.group(i)) for i in range(2, 5)]
    return result


def load_runs(plan):
    runs = {}
    combined = []
    for job in plan["jobs"]:
        suite = job["suite"]
        directory = RAW / suite
        report = (directory / "video_report.txt").read_text(encoding="utf-8")
        probe = (directory / "probe.txt").read_text(encoding="utf-8")
        assert "MVP05_PHASE_C_VIDEO_EXIT=0" in probe
        assert "PHASE_C2_VIDEO_PASS frames=18" in report
        expected_b2 = 1 if job["b2_enabled"] else 0
        assert f"b2_enabled={expected_b2}" in report
        assert "write_diagnostics=0" in report and "reference_checks=0" in report
        assert "reference_injection=0" in report
        with (directory / "samples.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 18
        for row in rows:
            for key, value in list(row.items()):
                if key != "frame":
                    row[key] = float(value)
                    assert math.isfinite(row[key]) and row[key] >= 0, (suite, key, value)
            row["frame"] = int(row["frame"])
            assert all(math.isfinite(row[key]) and row[key] >= 0 for key in FRAME_METRICS)
        timing = re.search(
            r"TIMING_SUMMARY initialization_ms=([\d.]+) frames_wall_ms=([\d.]+) "
            r"online_frames_wall_ms=([\d.]+) clip_wall_ms=([\d.]+)", report
        )
        assert timing, suite
        initialization, frames_wall, online_wall, clip_wall = map(float, timing.groups())
        online = [row for row in rows if row["frame"] >= 7]
        assert len(online) == 11
        values = {
            "build_memory_online_sum_ms": sum(row["build_memory_ms"] for row in online),
            "ma_module_online_sum_ms": sum(row["ma_module_ms"] for row in online),
            "model_predict_online_sum_ms": sum(row["model_predict_ms"] for row in online),
            "online_frames_wall_ms": online_wall,
            "frames_wall_ms": frames_wall,
            "clip_wall_ms": clip_wall,
            "initialization_ms": initialization,
        }
        # Six-significant-digit text rounds each frame by at most 0.05 ms in this range.
        # The absolute cap covers only 18-fold accumulation of that serialization noise.
        assert math.isclose(online_wall, sum(row["frame_wall_ms"] for row in online), rel_tol=0.0, abs_tol=1.0)
        assert math.isclose(frames_wall, sum(row["frame_wall_ms"] for row in rows), rel_tol=0.0, abs_tol=1.0)
        record = {**job, "metrics": values, "rows": rows, "environment": parse_environment(report)}
        runs[suite] = record
        for row in rows:
            combined.append({
                "suite": suite, "variant": job["variant"], "round": job["round"],
                "repetition": job["repetition"], "letter": job["letter"], **row,
            })
        target = OUT / "raw" / f"{suite}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(directory / "samples.csv", target)
    return runs, combined


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads((OUT / "run_plan.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "profile" and len(plan["jobs"]) == 12
    runs, combined = load_runs(plan)
    assert len(combined) == 216
    write_csv(OUT / "all_frame_timings.csv", combined)

    distributions = {}
    for variant in ("B0", "B2"):
        variant_runs = [run for run in runs.values() if run["variant"] == variant]
        assert len(variant_runs) == 6
        for metric in FRAME_METRICS:
            values = [row[metric] for run in variant_runs for row in run["rows"] if row["frame"] >= 7]
            assert len(values) == 66
            distributions[f"{variant}.{metric}.F7_F17_frames"] = distribution(values)
        for metric in RUN_METRICS:
            distributions[f"{variant}.{metric}.runs"] = distribution([run["metrics"][metric] for run in variant_runs])

    paired_rows = []
    paired_summaries = {}
    for metric in RUN_METRICS:
        deltas = []
        for round_id in (1, 2, 3):
            b0_suites = [f"profile_r{round_id}_a1_b0", f"profile_r{round_id}_a2_b0"]
            b2_suites = [f"profile_r{round_id}_b1_b2", f"profile_r{round_id}_b2_b2"]
            b0 = statistics.fmean(runs[suite]["metrics"][metric] for suite in b0_suites)
            b2 = statistics.fmean(runs[suite]["metrics"][metric] for suite in b2_suites)
            delta = b0 - b2
            deltas.append(delta)
            paired_rows.append({
                "metric": metric, "round": round_id, "b0_mean_ms": b0, "b2_mean_ms": b2,
                "paired_delta_b0_minus_b2_ms": delta,
                "latency_reduction_percent": 100 * delta / b0,
                "speedup_b0_over_b2": b0 / b2,
                "b0_a1_ms": runs[b0_suites[0]]["metrics"][metric],
                "b0_a2_ms": runs[b0_suites[1]]["metrics"][metric],
                "b2_b1_ms": runs[b2_suites[0]]["metrics"][metric],
                "b2_b2_ms": runs[b2_suites[1]]["metrics"][metric],
            })
        mean_delta = statistics.fmean(deltas)
        sd_delta = statistics.stdev(deltas)
        half_width = T_CRITICAL_95_DF2 * sd_delta / math.sqrt(3)
        ci_low, ci_high = mean_delta - half_width, mean_delta + half_width
        all_positive = all(value > 0 for value in deltas)
        stable = all_positive and ci_low > 0
        if stable:
            decision = "STABLE_POSITIVE_NET_GAIN"
        elif mean_delta > 0:
            decision = "POSITIVE_MEAN_NOT_IDENTIFIABLE"
        elif mean_delta < 0:
            decision = "MEAN_REGRESSION"
        else:
            decision = "NO_MEAN_CHANGE"
        paired_summaries[metric] = {
            "paired_deltas_b0_minus_b2_ms": deltas,
            "mean_delta_ms": mean_delta,
            "sample_sd_delta_ms": sd_delta,
            "paired_t_95_ci_ms": [ci_low, ci_high],
            "t_critical_df2": T_CRITICAL_95_DF2,
            "all_three_round_deltas_positive": all_positive,
            "stable_positive_net_gain": stable,
            "decision": decision,
        }
    write_csv(OUT / "round_paired_metrics.csv", paired_rows)

    environment_rows = []
    for suite, run in runs.items():
        environment = run["environment"]
        row = {"suite": suite, "variant": run["variant"], "round": run["round"]}
        for stage in ("start", "end"):
            process = environment["process"].get(stage, {})
            for key in ("vmrss_kb", "vmhwm_kb", "threads"):
                row[f"{stage}_{key}"] = process.get(key)
            loads = environment["loadavg"].get(stage)
            for index, name in enumerate(("load1", "load5", "load15")):
                row[f"{stage}_{name}"] = loads[index] if loads else None
            for zone in ("0", "1"):
                row[f"{stage}_thermal_zone{zone}_raw"] = environment["temperatures"].get(stage, {}).get(zone)
            frequencies = list(environment["cpu_frequencies"].get(stage, {}).values())
            row[f"{stage}_cpu_frequency_count"] = len(frequencies)
            row[f"{stage}_cpu_frequency_mean_khz"] = statistics.fmean(frequencies) if frequencies else None
        environment_rows.append(row)
    write_csv(OUT / "environment_summary.csv", environment_rows)

    summary = {
        "schema": "phase-d-mvp03-b-online-performance/v1",
        "source_manifest_sha256": plan["source_manifest_sha256"],
        "sequence": plan["sequence"], "frames": plan["frames"], "online_frames": plan["online_frames"],
        "backend": plan["backend"], "threads": plan["threads"],
        "run_count": len(runs), "frame_row_count": len(combined),
        "abba_order_per_round": ["B0(a1)", "B2(b1)", "B2(b2)", "B0(a2)"],
        "all_runs_retained": True, "diagnostic_tensor_io_disabled": True,
        "reference_checks_disabled_in_profile": True, "reference_injection": False,
        "frame_distributions": distributions,
        "paired_summary": paired_summaries,
        "decision_rule": "Three positive round deltas and paired t 95% CI lower bound > 0",
        "small_sample_caveat": "n=3 paired rounds; confidence intervals are descriptive, not proof of a population model",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(runs), "frame_rows": len(combined), "paired_summary": paired_summaries}, indent=2))


if __name__ == "__main__":
    main()
