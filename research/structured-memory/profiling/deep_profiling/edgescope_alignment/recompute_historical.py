from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
AN = OUT / "analysis"
FIG = OUT / "figures"
AN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
USED: dict[Path, str] = {}
STATS: list[dict] = []
ORDER: list[dict] = []
PAIRED_ROWS: list[dict] = []
PAIRED_SUMMARY: list[dict] = []
CORRECTNESS: list[dict] = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def remember(path: Path) -> None:
    if path not in USED:
        USED[path] = sha256(path)


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    remember(path)
    return pd.read_csv(path, **kwargs)


def read_json(path: Path):
    remember(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict] | pd.DataFrame) -> None:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(path, index=False, encoding="utf-8")


def values_desc(values) -> dict:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0, "mean": np.nan, "std_pop": np.nan, "min": np.nan,
                "p50": np.nan, "p90": np.nan, "p99": np.nan, "max": np.nan,
                "p99_over_p50": np.nan}
    p50, p90, p99 = np.quantile(x, [0.5, 0.9, 0.99], method="linear")
    return {"n": len(x), "mean": np.mean(x), "std_pop": np.std(x, ddof=0),
            "min": np.min(x), "p50": p50, "p90": p90, "p99": p99,
            "max": np.max(x), "p99_over_p50": p99 / p50 if p50 != 0 else np.nan}


def summarize(df: pd.DataFrame, dataset: str, groups: list[str], metrics: dict[str, str],
              evidence: str, extras: dict | None = None) -> None:
    for key, part in df.groupby(groups, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        base = {"dataset": dataset, **dict(zip(groups, key)), "evidence_class": evidence,
                "quantile_method": "linear", "std_method": "population"}
        if extras:
            base.update(extras)
        for column, metric in metrics.items():
            d = values_desc(part[column])
            STATS.append({**base, "metric": metric, **d})


def wide_row(part: pd.DataFrame, metrics: dict[str, str]) -> dict:
    result = {}
    for column, metric in metrics.items():
        result.update({f"{metric}_{k}": v for k, v in values_desc(part[column]).items()})
    return result


def order_analysis(df: pd.DataFrame, dataset: str, groups: list[str], metric: str,
                   sequence_columns: list[str]) -> None:
    for key, part in df.groupby(groups, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        part = part.sort_values(sequence_columns)
        x = part[metric].to_numpy(dtype=float)
        if len(x) < 2:
            continue
        k = max(1, math.ceil(len(x) * 0.25))
        first = float(x[0])
        warm = values_desc(x[1:])["p50"]
        slow_index = int(np.argmax(x))
        slow = part.iloc[slow_index]
        ORDER.append({"dataset": dataset, **dict(zip(groups, key)), "metric": metric,
                      "n": len(x), "first_formal_ms": first,
                      "warm_excluding_first_p50_ms": warm,
                      "first_over_warm": first / warm if warm else np.nan,
                      "early25_n": k, "early25_mean_ms": float(np.mean(x[:k])),
                      "late25_mean_ms": float(np.mean(x[-k:])),
                      "late_vs_early_percent": float((np.mean(x[-k:]) / np.mean(x[:k]) - 1) * 100),
                      "slowest_ms": float(x[slow_index]),
                      "slowest_sequence": json.dumps({c: slow[c] for c in sequence_columns}, default=lambda value: value.item() if hasattr(value, "item") else str(value)),
                      "cold_scope": "first retained formal sample; not an application cold start"})


def bootstrap_ci(delta: np.ndarray, relative: np.ndarray, seed: int, n_boot: int = 5000):
    rng = np.random.default_rng(seed)
    n = len(delta)
    boots_d, boots_r = [], []
    for start in range(0, n_boot, 250):
        count = min(250, n_boot - start)
        indices = rng.integers(0, n, size=(count, n))
        boots_d.extend(np.mean(delta[indices], axis=1))
        boots_r.extend(np.mean(relative[indices], axis=1))
    return (*np.quantile(boots_d, [0.025, 0.975], method="linear"),
            *np.quantile(boots_r, [0.025, 0.975], method="linear"))


def permutation_p(delta: np.ndarray, seed: int, n_perm: int = 10000) -> float:
    rng = np.random.default_rng(seed + 1)
    observed = abs(float(np.mean(delta)))
    n = len(delta)
    exceed = 0
    for start in range(0, n_perm, 250):
        count = min(250, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(count, n))
        exceed += int(np.sum(np.abs(np.mean(delta * signs, axis=1)) >= observed))
    return (exceed + 1) / (n_perm + 1)


def paired_analysis(merged: pd.DataFrame, dataset: str, case_columns: list[str],
                    metrics: dict[str, str], a_name: str, b_name: str,
                    permutation_metrics: set[str], evidence: str) -> None:
    grouped = [(None, merged)] if not case_columns else merged.groupby(case_columns, dropna=False, sort=True)
    for case_key, case_frame in grouped:
        if case_columns:
            case_key = case_key if isinstance(case_key, tuple) else (case_key,)
            case_data = dict(zip(case_columns, case_key))
        else:
            case_data = {}
        for column, metric in metrics.items():
            a = case_frame[f"{column}_a"].to_numpy(float)
            b = case_frame[f"{column}_b"].to_numpy(float)
            good = np.isfinite(a) & np.isfinite(b)
            if not np.any(good):
                continue
            a_good, b_good = a[good], b[good]
            delta = b_good - a_good
            relative = np.full(len(delta), np.nan)
            nonzero = a_good != 0
            relative[nonzero] = (b_good[nonzero] / a_good[nonzero] - 1) * 100
            relative_complete = bool(np.isfinite(relative).all())
            seed_text = f"{dataset}|{case_data}|{metric}"
            seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
            ci = bootstrap_ci(delta, relative, seed) if relative_complete else (np.nan,) * 4
            p_value = permutation_p(delta, seed) if metric in permutation_metrics else np.nan
            PAIRED_SUMMARY.append({"dataset": dataset, **case_data, "metric": metric,
                                   "a": a_name, "b": b_name, "delta_definition": "b_minus_a",
                                   "n_pairs": len(delta), "paired_delta_mean": np.mean(delta),
                                   "paired_delta_p50": np.quantile(delta, 0.5, method="linear"),
                                   "paired_delta_p90": np.quantile(delta, 0.9, method="linear"),
                                   "paired_delta_p99": np.quantile(delta, 0.99, method="linear"),
                                   "relative_change_mean_percent": float(np.nanmean(relative)) if np.isfinite(relative).any() else np.nan,
                                   "delta_bootstrap95_low": ci[0], "delta_bootstrap95_high": ci[1],
                                   "relative_bootstrap95_low_percent": ci[2],
                                   "relative_bootstrap95_high_percent": ci[3],
                                   "paired_signflip_permutation_p_two_sided": p_value,
                                   "evidence_class": evidence,
                                   "inference_note": "project supplement; not an EdgeScope requirement"})
            for index, (av, bv, dv, rv) in enumerate(zip(a_good, b_good, delta, relative)):
                PAIRED_ROWS.append({"dataset": dataset, **case_data, "metric": metric,
                                    "pair_index": index, "a": a_name, "b": b_name,
                                    "a_value": av, "b_value": bv, "delta_b_minus_a": dv,
                                    "relative_change_percent": rv})


def correctness(dataset: str, df: pd.DataFrame, pass_column: str, label: str) -> None:
    normalized = df[pass_column].astype(str).str.lower()
    passed = normalized.isin(["1", "true"]) | normalized.str.startswith("pass")
    CORRECTNESS.append({"dataset": dataset, "check_type": label, "records": len(df),
                        "passed": int(passed.sum()), "failed": int((~passed).sum())})


# P3.1: actual ABBA pairing and retained warmup/measured order.
p31_dir = ROOT / "pc/structured_memory/flash_attention/phase3_1"
p31 = read_csv(p31_dir / "all_raw_samples.csv")
p31 = p31[p31.layer_type == "SDPA"].copy()
p31["variant"] = p31.variant.replace({"flash": "C0_flash"})
p31m = p31[p31.phase == "measured"].copy().sort_values(["case", "run", "iteration"])
p31_metrics = {"gpu_ms": "gpu_ms", "host_encode_ms": "encode_ms", "host_submit_wait_ms": "submit_wait_ms"}
summarize(p31m, "P3.1", ["case", "variant"], p31_metrics, "confirmatory_60_samples")
for metric in p31_metrics:
    order_analysis(p31m, "P3.1", ["case", "variant"], metric, ["run", "iteration"])
correctness("P3.1", read_csv(p31_dir / "all_correctness.csv"), "pass", "raw primary/secondary/final")

run_cold = []
for (case, variant, round_id, run), part in p31.groupby(["case", "variant", "round", "run"]):
    warm = part[part.phase == "warmup"].sort_values("iteration")
    measured = part[part.phase == "measured"].sort_values("iteration")
    if len(warm) and len(measured):
        run_cold.append({"case": case, "variant": variant, "round": round_id, "run": run,
                         "first_warmup_gpu_ms": warm.iloc[0].gpu_ms,
                         "warmup_gpu_p50_ms": values_desc(warm.gpu_ms)["p50"],
                         "first_measured_gpu_ms": measured.iloc[0].gpu_ms,
                         "measured_gpu_p50_ms": values_desc(measured.gpu_ms)["p50"],
                         "note": "executor run boundary; not process/app cold start"})
write_csv(AN / "P31_RUN_BOUNDARY_COLD.csv", run_cold)

p31_pairs = []
for (case, round_id), part in p31m.groupby(["case", "round"]):
    for a_pos, b_pos, block in [(1, 2, "inner"), (4, 3, "outer")]:
        a = part[(part.variant == "baseline") & (part.abba_position == a_pos)].sort_values("iteration")
        b = part[(part.variant == "C0_flash") & (part.abba_position == b_pos)].sort_values("iteration")
        assert len(a) == len(b) == 10
        for iteration, (_, ar), (_, br) in zip(a.iteration, a.iterrows(), b.iterrows()):
            p31_pairs.append({"case": case, "round": round_id, "abba_block": block,
                              "iteration": iteration, "pair_kind": f"{a_pos}->{b_pos}",
                              **{f"{c}_a": ar[c] for c in p31_metrics},
                              **{f"{c}_b": br[c] for c in p31_metrics}})
paired_analysis(pd.DataFrame(p31_pairs), "P3.1", ["case"], p31_metrics,
                "baseline", "C0_flash", set(p31_metrics.values()), "confirmatory_60_pairs")

thermal_rows = []
for path in sorted((p31_dir / "device_results/thermal_actual").glob("*.json")):
    data = read_json(path)
    stdout = data["queries"]["thermal_zones"]["stdout"]
    temps = {name: int(value) / 1000 for name, value in re.findall(r"Type: ([^\n]+)\nTemperature: (\d+)", stdout)}
    thermal_rows.append({"label": data["label"], "pc_time": data["pc_time"],
                         "battery_c": temps.get("Battery"), "ambient_c": temps.get("ambient"),
                         "system_h_c": temps.get("system_h"), "shell_back_c": temps.get("shell_back"),
                         "thermal_level_stdout": data["queries"]["thermal_level"]["stdout"].strip(),
                         "source": str(path.relative_to(ROOT))})
write_csv(AN / "P31_THERMAL_TIMELINE.csv", thermal_rows)

# P4 A/B: per-iteration Softmax sum and outer SDPA share, never median-of-medians addition.
p4_dir = ROOT / "pc/p4"
dispatch = read_csv(p4_dir / "results/dispatch_samples.csv")
dynamic_dispatch = dispatch[(dispatch.phase == "measured") & dispatch.graph.str.contains("dynamic")].copy()
summarize(dynamic_dispatch, "P4-A/B", ["case", "name"],
          {"gpu_dispatch_ms": "gpu_dispatch_ms", "gpu_preparation_ms": "gpu_preparation_ms"},
          "diagnostic_10_samples_per_dispatch")
order_analysis(dynamic_dispatch, "P4-A/B", ["case", "name"], "gpu_dispatch_ms", ["iteration", "layer", "index"])
correctness("P4-A/B", read_csv(p4_dir / "results/correctness.csv"), "pass", "two saved-output checks per case")
correctness("P4-A/B", read_csv(p4_dir / "results/independent_numerical_validation.csv"), "pass_strict", "independent saved-output recheck")

outer_frames = []
for path in sorted((p4_dir / "device_results/p4-20261129-210448-full").glob("p4_dynamic_*/fine_samples.csv")):
    frame = read_csv(path)
    outer_frames.append(frame[(frame.phase == "measured") & (frame.layer_type == "SDPA")])
outer = pd.concat(outer_frames, ignore_index=True)
summarize(outer, "P4-A/B", ["graph"], {"gpu_ms": "outer_sdpa_gpu_ms", "host_encode_ms": "encode_ms",
                                      "host_submit_wait_ms": "submit_wait_ms"}, "diagnostic_10_samples")
order_analysis(outer, "P4-A/B", ["graph"], "gpu_ms", ["iteration"])

per_iteration = dynamic_dispatch.pivot_table(index=["case", "iteration"], columns="name",
                                              values="gpu_dispatch_ms", aggfunc="first").reset_index()
softmax_names = ["softmax_reduce_max", "softmax_exp_sub_max", "softmax_reduce_sum", "softmax_div_sum"]
per_iteration["softmax_four_sum"] = per_iteration[softmax_names].sum(axis=1)
per_iteration = per_iteration.merge(outer[["graph", "iteration", "gpu_ms"]],
                                    left_on=["case", "iteration"], right_on=["graph", "iteration"], how="left")
per_iteration["qk_share_percent"] = per_iteration.sdpa_cross_QK / per_iteration.gpu_ms * 100
per_iteration["softmax_share_percent"] = per_iteration.softmax_four_sum / per_iteration.gpu_ms * 100
per_iteration["pv_share_percent"] = per_iteration.sdpa_cross_PV / per_iteration.gpu_ms * 100
shape_by_case = {}
for case, part in dynamic_dispatch[dynamic_dispatch.name == "sdpa_cross_QK"].groupby("case"):
    fields = part.iloc[0].constants.split(";")
    shape_by_case[case] = (int(fields[1]), int(fields[2]), int(fields[3]))
per_iteration["Nq"] = per_iteration.case.map(lambda c: shape_by_case[c][0])
per_iteration["Nk"] = per_iteration.case.map(lambda c: shape_by_case[c][1])
per_iteration["D"] = per_iteration.case.map(lambda c: shape_by_case[c][2])
component_metrics = {"sdpa_cross_QK": "QK_ms", "softmax_four_sum": "Softmax_four_sum_ms",
                     "sdpa_cross_PV": "PV_ms", "gpu_ms": "outer_SDPA_ms",
                     "qk_share_percent": "QK_share_percent", "softmax_share_percent": "Softmax_share_percent",
                     "pv_share_percent": "PV_share_percent"}
summarize(per_iteration, "P4-A/B", ["case", "Nq", "Nk", "D"], component_metrics,
          "diagnostic_10_paired_iterations")
case_components = []
for (case, nq, nk, dim), part in per_iteration.groupby(["case", "Nq", "Nk", "D"]):
    row = {"case": case, "Nq": nq, "Nk": nk, "D": dim,
           "FLOPs_each_QK_PV": 2 * nq * nk * dim}
    row.update(wide_row(part, component_metrics))
    row["QK_effective_GFLOPs_at_p50"] = row["FLOPs_each_QK_PV"] / row["QK_ms_p50"] / 1e6
    row["PV_effective_GFLOPs_at_p50"] = row["FLOPs_each_QK_PV"] / row["PV_ms_p50"] / 1e6
    case_components.append(row)
write_csv(AN / "P4_CASE_COMPONENTS_RECOMPUTED.csv", case_components)
write_csv(AN / "P4_PER_ITERATION_COMPONENTS.csv", per_iteration)

# P4 Deep: only correctness-gated formal runs; other attempts remain excluded and auditable.
p4c_dir = p4_dir / "checkpoint2"
primary_runs = {"c2-20261129-224319-all", "c2-20261129-225817-slm", "c2-20261129-230224-fill"}
calibration_parts, validation = [], []
for sample_path in sorted((p4c_dir / "device_results").glob("c2-*/*/fine_calibration_samples.csv")):
    run = sample_path.parent.parent.name
    if run not in primary_runs:
        continue
    samples = read_csv(sample_path)
    checks = read_csv(sample_path.with_name("fine_calibration_checks.csv"))
    inputs = read_csv(sample_path.with_name("fine_input_checks.csv"))
    expected = (0, 1, 2) if "-slm" in run else (0, 2)
    for variant in expected:
        part = samples[samples.variant == variant].copy()
        check = checks[checks.variant == variant]
        usable = (len(part) == 12 and len(check) == 1 and int(check.iloc[0]["pass"]) == 1
                  and len(inputs) > 0 and bool((inputs["pass"] == 1).all()))
        validation.append({"run": run, "job": sample_path.parent.name, "variant": variant,
                           "samples": len(part), "correctness_pass": len(check) == 1 and int(check.iloc[0]["pass"]),
                           "input_checks": len(inputs), "all_inputs_pass": bool((inputs["pass"] == 1).all()),
                           "usable": usable})
        if usable:
            part["run"] = run
            part["job"] = sample_path.parent.name
            part["case"] = re.sub(r"^c2(slm|fill)?_", "", part["job"].iloc[0])
            calibration_parts.append(part)
write_csv(AN / "P4DEEP_VALIDATION_REVIEW.csv", validation)
cal = pd.concat(calibration_parts, ignore_index=True)
cal["implementation"] = cal.variant.map({0: "SDPA_SLM0", 1: "SDPA_SLM1", 2: "ncnn_GEMM"})
cal_metrics = {"gpu_compute_ms": "gpu_compute_ms", "gpu_total_ms": "gpu_total_ms",
               "encode_ms": "encode_ms", "submit_wait_ms": "submit_wait_ms"}
summarize(cal, "P4-Deep", ["run", "case", "variant", "implementation", "M", "N", "K", "transB"],
          cal_metrics, "diagnostic_12_samples")
for metric in ["gpu_compute_ms"]:
    order_analysis(cal, "P4-Deep", ["run", "case", "variant"], metric, ["round", "repeat", "slot"])
matrix_rows = []
for key, part in cal.groupby(["run", "case", "variant", "implementation", "M", "N", "K", "transB"]):
    run, case, variant, implementation, M, N, K, transB = key
    row = {"run": run, "case": case, "variant": variant, "implementation": implementation,
           "M": M, "N": N, "K": K, "transB": transB, "FLOPs": 2 * M * N * K,
           "logical_min_bytes": 4 * (M * K + N * K + M * N)}
    row["arithmetic_intensity_flops_per_byte"] = row["FLOPs"] / row["logical_min_bytes"]
    row.update(wide_row(part, cal_metrics))
    row["effective_GFLOPs_at_p50"] = row["FLOPs"] / row["gpu_compute_ms_p50"] / 1e6
    row["logical_min_GBs_at_p50"] = row["logical_min_bytes"] / row["gpu_compute_ms_p50"] / 1e6
    matrix_rows.append(row)
write_csv(AN / "P4DEEP_MATRIX_RECOMPUTED.csv", matrix_rows)

slm = cal[cal.run == "c2-20261129-225817-slm"]
for a_variant, b_variant in [(0, 1), (0, 2)]:
    a = slm[slm.variant == a_variant]
    b = slm[slm.variant == b_variant]
    merged = a.merge(b, on=["case", "round", "repeat"], suffixes=("_a", "_b"), validate="one_to_one")
    paired_analysis(merged, "P4-Deep-SLM", ["case"], cal_metrics,
                    f"variant_{a_variant}", f"variant_{b_variant}", {"gpu_compute_ms"},
                    "diagnostic_12_pairs")

# Equal-FLOPs dynamic QK/PV pairing, same primary run/round/repeat and variant.
real = cal[(cal.run == "c2-20261129-224319-all") & cal.case.str.startswith("dynamic_")].copy()
real["dynamic_case"] = real.case.str.replace(r"_(qk|pv)$", "", regex=True)
real["operation"] = np.where(real.transB == 1, "QK", "PV")
qkpv = real[real.operation == "QK"].merge(real[real.operation == "PV"],
    on=["dynamic_case", "variant", "round", "repeat"], suffixes=("_a", "_b"), validate="one_to_one")
paired_analysis(qkpv, "P4-Deep-QK-PV", ["dynamic_case", "variant"], cal_metrics,
                "QK", "PV", set(), "diagnostic_12_pairs_equal_FLOPs_not_a_b_optimization")

micro_parts = []
for path in sorted((p4c_dir / "device_results/c2-20261129-223442-raw").glob("*/fine_micro_samples.csv")):
    part = read_csv(path)
    part["job"] = path.parent.name
    micro_parts.append(part)
micro = pd.concat(micro_parts, ignore_index=True)
micro_metrics = {"gpu_ms": "gpu_ms", "encode_ms": "encode_ms", "submit_ms": "submit_ms", "wait_ms": "wait_ms"}
summarize(micro, "P4-Deep-Micro", ["job", "kind", "words", "stride", "width", "variant"],
          micro_metrics, "diagnostic_12_samples")
micro_rows = []
for key, part in micro.groupby(["job", "kind", "words", "stride", "width", "variant"]):
    job, kind, words, stride, width, variant = key
    row = {"job": job, "kind": kind, "words": words, "stride": stride, "width": width, "variant": variant,
           "logical_bytes": int(part.iloc[0].logical_bytes), "FLOPs": int(part.iloc[0].FLOPs)}
    row.update(wide_row(part, micro_metrics))
    row["logical_GBs_at_p50"] = row["logical_bytes"] / row["gpu_ms_p50"] / 1e6
    row["effective_GFLOPs_at_p50"] = row["FLOPs"] / row["gpu_ms_p50"] / 1e6
    micro_rows.append(row)
write_csv(AN / "P4DEEP_MICRO_RECOMPUTED.csv", micro_rows)

schedule_dir = p4c_dir / "device_results/c2-20261129-231626-schedule"
schedule_parts = []
for path in sorted(schedule_dir.glob("*/fine_schedule_samples.csv")):
    part = read_csv(path)
    part["job"] = path.parent.name
    checks = pd.concat([read_csv(check) for check in sorted(path.parent.glob("fine_schedule_checks_w*.csv"))], ignore_index=True)
    assert (checks["pass"] == 1).all()
    schedule_parts.append(part)
schedule = pd.concat(schedule_parts, ignore_index=True)
schedule = schedule[schedule["round"] >= 0].copy()
schedule["mode_name"] = schedule["mode"].map({0: "per_layer_submit_wait", 1: "single_graph_batched", 2: "two_independent_workers"})
schedule_metrics = {"pair_wall_ms": "pair_wall_ms", "sum_gpu_ms": "sum_gpu_ms",
                    "sum_encode_ms": "sum_encode_ms", "sum_submit_wait_ms": "sum_submit_wait_ms"}
summarize(schedule, "P4-Deep-Schedule", ["job", "mode", "mode_name"], schedule_metrics,
          "diagnostic_12_samples")
order_analysis(schedule, "P4-Deep-Schedule", ["job", "mode"], "pair_wall_ms", ["round", "repeat"])
for a_mode, b_mode in [(0, 1)]:
    a, b = schedule[schedule["mode"] == a_mode], schedule[schedule["mode"] == b_mode]
    merged = a.merge(b, on=["job", "round", "repeat"], suffixes=("_a", "_b"), validate="one_to_one")
    paired_analysis(merged, "P4-Deep-Schedule", ["job"], schedule_metrics,
                    "per_layer", "batched", {"pair_wall_ms"}, "diagnostic_12_pairs")

gap_rows = []
for path in sorted(schedule_dir.glob("*/fine_schedule_timeline_w*.csv")):
    timeline = read_csv(path)
    timeline = timeline[timeline["round"] >= 0]
    for key, part in timeline.groupby(["mode", "round", "repeat", "worker", "submission"]):
        part = part.sort_values("dispatch")
        records = part.to_dict("records")
        for previous, current in zip(records, records[1:]):
            gap_ticks = int(current["begin_tick"]) - int(previous["end_tick"])
            gap_rows.append({"job": path.parent.name, "mode": key[0], "worker": key[3],
                             "gap_ticks": gap_ticks, "gap_ms": gap_ticks * 156.25 / 1e6,
                             "previous": previous["name"], "next": current["name"]})
gaps = pd.DataFrame(gap_rows)
write_csv(AN / "P4DEEP_DISPATCH_GAPS_RECOMPUTED.csv", gaps)
summarize(gaps, "P4-Deep-Schedule", ["job", "mode", "worker"], {"gap_ms": "dispatch_gap_ms"},
          "diagnostic_tick_differences")

# SM4-B: formal lifecycle, single operator, index-ready, storage supplement and capacity.
sm4_dir = ROOT / "pc/structured_memory_v2/vulkan/final_results"
life = read_csv(sm4_dir / "lifecycle_samples.csv").sort_values(["policy", "round", "repeat", "slot"])
life_metrics = {"wall_ms": "wall_ms", "index_ms": "index_ms", "allocator_ms": "allocator_ms",
                "upload_ms": "upload_ms", "encode_ms": "encode_ms", "submit_ms": "submit_ms",
                "wait_ms": "wait_ms", "compaction_gpu_ms": "migration_gpu_ms",
                "gather_gpu_ms": "gather_gpu_ms", "position_gpu_ms": "position_gpu_ms"}
summarize(life, "SM4-B", ["policy", "baseline"], life_metrics, "confirmatory_60_samples")
for metric in ["wall_ms", "gather_gpu_ms"]:
    order_analysis(life, "SM4-B", ["policy", "baseline"], metric, ["round", "repeat", "slot"])
for a_base, b_base in [(0, 1), (1, 2), (0, 2)]:
    a, b = life[life.baseline == a_base], life[life.baseline == b_base]
    merged = a.merge(b, on=["policy", "round", "repeat"], suffixes=("_a", "_b"), validate="one_to_one")
    paired_analysis(merged, "SM4-B-Lifecycle", ["policy"], life_metrics,
                    f"B{a_base}", f"B{b_base}", {"wall_ms", "gather_gpu_ms"}, "confirmatory_60_pairs")
assert not (life.baseline == 3).any(), "B3 must not enter formal performance ranking"

single = read_csv(sm4_dir / "single_operator_samples.csv")
single_metrics = {"gather_gpu_ms": "gather_gpu_ms", "position_gpu_ms": "position_gpu_ms",
                  "encode_ms": "encode_ms", "submit_ms": "submit_ms", "wait_ms": "wait_ms", "wall_ms": "wall_ms"}
summarize(single, "SM4-B-SingleOperator", ["policy", "baseline", "prediction", "frame", "layer"],
          single_metrics, "confirmatory_60_samples_per_case")
assert not (single.baseline == 3).any()

index = read_csv(sm4_dir / "index_samples.csv")
index_metrics = {c: c for c in ["wall_ms", "mask_readback_ms", "cpu_index_ms", "metadata_upload_ms",
                                "gpu_index_ms", "count_readback_ms", "allocator_ms"]}
summarize(index, "SM4-B-IndexReady", ["policy", "path"], index_metrics, "supplementary_960_samples_per_path")
cpu_idx, gpu_idx = index[index.path == "CPU"], index[index.path == "GPU"]
merged = cpu_idx.merge(gpu_idx, on=["policy", "round", "repeat", "frame"], suffixes=("_a", "_b"), validate="one_to_one")
paired_analysis(merged, "SM4-B-IndexReady", ["policy"], index_metrics,
                "CPU", "GPU", {"wall_ms"}, "supplementary_960_pairs_not_full_lifecycle")

storage = read_csv(sm4_dir / "storage_samples.csv")
summarize(storage, "SM4-B-BF16Bits", ["policy", "baseline", "storage_bytes"], life_metrics,
          "supplementary_12_samples")
fp32, bf16 = storage[storage.storage_bytes == 4], storage[storage.storage_bytes == 2]
merged = fp32.merge(bf16, on=["policy", "baseline", "round", "repeat"], suffixes=("_a", "_b"), validate="one_to_one")
paired_analysis(merged, "SM4-B-BF16Bits", ["policy", "baseline"], life_metrics,
                "FP32", "BF16Bits", {"wall_ms"}, "supplementary_12_pairs")

capacity = read_csv(sm4_dir / "capacity_trials.csv")
capacity_rows = []
for key, part in capacity.groupby(["policy", "baseline", "depth", "storage_bytes"]):
    passed = part[part.status == "PASS"]
    oom = part[part.status == "OOM"]
    capacity_rows.append({"policy": key[0], "baseline": key[1], "depth": key[2], "storage_bytes": key[3],
                          "minimum_observed_pass_bytes": passed.bytes.min() if len(passed) else np.nan,
                          "maximum_observed_oom_bytes": oom.bytes.max() if len(oom) else np.nan,
                          "trials": len(part), "scope": "observed page-granular search; not a proof of global minimum"})
write_csv(AN / "SM4_CAPACITY_REVIEW.csv", capacity_rows)
memory_rows = []
for source_name, frame in [("formal_FP32", life), ("storage_supplement", storage)]:
    for key, part in frame.groupby(["policy", "baseline", "storage_bytes"]):
        memory_rows.append({"source": source_name, "policy": key[0], "baseline": key[1], "storage_bytes": key[2],
                            **{f"max_{c}": part[c].max() for c in ["peak_payload", "peak_occupied", "metadata_peak",
                            "host_backing", "feature_vkbuffer", "feature_allocate_request"]}, "samples": len(part)})
write_csv(AN / "SM4_MEMORY_REVIEW.csv", memory_rows)
correctness("SM4-B", read_csv(sm4_dir / "numeric_validation.csv"), "bitwise_feature_ID_position", "native and independent oracle")
correctness("SM4-B", read_csv(sm4_dir / "faults.csv"), "status", "lifecycle fault injection")

trace = read_csv(sm4_dir / "operator_timestamp_samples.csv")
trace_audit = trace.groupby(["policy", "job", "epoch"]).size().reset_index(name="timestamp_rows")
write_csv(AN / "SM4_TRACE_AUDIT.csv", trace_audit)
summarize(trace, "SM4-B-LifecycleTrace", ["policy", "job", "shader"], {"gpu_ms": "dispatch_plus_following_barrier_ms"},
          "lifecycle_trace_not_formal_operator_performance")

# Shared outputs.
write_csv(AN / "UNIFIED_STATS.csv", STATS)
write_csv(AN / "ORDER_EFFECTS.csv", ORDER)
write_csv(AN / "PAIRED_SAMPLES.csv", PAIRED_ROWS)
write_csv(AN / "PAIRED_COMPARISONS.csv", PAIRED_SUMMARY)
write_csv(AN / "CORRECTNESS_AUDIT.csv", CORRECTNESS)

# Time-series figures. No outlier removal.
for case in sorted(p31m.case.unique()):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for variant, part in p31m[p31m.case == case].groupby("variant"):
        part = part.sort_values(["run", "iteration"])
        ax.plot(np.arange(len(part)), part.gpu_ms, label=variant, linewidth=1.2)
    ax.set_title(f"P3.1 retained execution order: {case}")
    ax.set_xlabel("Formal SDPA sample sequence")
    ax.set_ylabel("GPU timestamp (ms)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / f"p31_{case}_timeseries.png", dpi=170)
    plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(11, 8))
for ax, case in zip(axes, ["dynamic_topk_f007_l0_qk", "shape_m4096_n8192_k256_t1"]):
    part = cal[(cal.case == case) & (cal.run == "c2-20261129-225817-slm")]
    for implementation, group in part.groupby("implementation"):
        group = group.sort_values(["round", "repeat", "slot"])
        ax.plot(np.arange(len(group)), group.gpu_compute_ms, marker="o", markersize=3, label=implementation)
    ax.set_title(f"P4 Deep SLM diagnostic series: {case}")
    ax.set_ylabel("GPU compute (ms)")
    ax.grid(alpha=0.2)
    if len(part):
        ax.legend()
axes[-1].set_xlabel("Retained sample sequence")
fig.tight_layout()
fig.savefig(FIG / "p4deep_slm_qk_timeseries.png", dpi=170)
plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(11, 8))
for ax, policy in zip(axes, ["topk", "mtp"]):
    part = life[life.policy == policy]
    for baseline, group in part.groupby("baseline"):
        group = group.sort_values(["round", "repeat", "slot"])
        ax.plot(np.arange(len(group)), group.wall_ms, label=f"B{baseline}", linewidth=1.1)
    ax.set_title(f"SM4-B lifecycle formal series: {policy}")
    ax.set_ylabel("Lifecycle wall (ms)")
    ax.grid(alpha=0.2)
    ax.legend()
axes[-1].set_xlabel("Retained sample sequence")
fig.tight_layout()
fig.savefig(FIG / "sm4b_lifecycle_timeseries.png", dpi=170)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
for name, part in schedule.groupby("mode_name"):
    part = part.sort_values(["job", "round", "repeat"])
    ax.plot(np.arange(len(part)), part.pair_wall_ms, label=name, linewidth=1.1)
ax.set_title("P4 Deep scheduling diagnostic series (two jobs concatenated)")
ax.set_xlabel("Retained sample sequence")
ax.set_ylabel("Pair wall (ms)")
ax.grid(alpha=0.2)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "p4deep_schedule_timeseries.png", dpi=170)
plt.close(fig)

# Verify that every source used is byte-identical after analysis.
changed = [str(path) for path, digest in USED.items() if sha256(path) != digest]
assert not changed, f"Historical source changed: {changed}"
source_rows = [{"path": str(path.relative_to(ROOT)), "sha256": digest, "bytes": path.stat().st_size}
               for path, digest in sorted(USED.items(), key=lambda item: str(item[0]))]
write_csv(OUT / "SOURCE_HASHES.csv", source_rows)
output_hashes = []
for path in sorted(OUT.rglob("*")):
    if path.is_file() and path.suffix in {".csv", ".json", ".png", ".py"} and path.name != "OUTPUT_HASHES.csv":
        output_hashes.append({"path": str(path.relative_to(OUT)), "sha256": sha256(path), "bytes": path.stat().st_size})
write_csv(OUT / "OUTPUT_HASHES.csv", output_hashes)
manifest = {"status": "PASS", "sources_read": len(USED), "source_bytes_unchanged": True,
            "unified_stat_rows": len(STATS), "order_effect_rows": len(ORDER),
            "paired_comparison_rows": len(PAIRED_SUMMARY), "paired_sample_rows": len(PAIRED_ROWS),
            "correctness_rows": CORRECTNESS,
            "definitions": {"quantiles": "numpy linear interpolation, q=0.50/0.90/0.99",
                            "std": "population, ddof=0", "outliers": "retained",
                            "early_late": "ceil(25% of retained ordered samples) at each end",
                            "bootstrap": "5000 pair resamples; deterministic seed; percentile 95% CI",
                            "permutation": "10000 paired sign flips where reported; two-sided",
                            "B3": "correctness only; excluded from all performance rankings"}}
(AN / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
