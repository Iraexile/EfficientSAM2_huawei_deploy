"""Validate raw timestamp CSVs and add model-stage semantics without changing raw data."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def stats(x):
    x = np.asarray(x, dtype=float)
    return pd.Series({"n": len(x), "gpu_p50_ms": np.percentile(x, 50),
                      "gpu_p90_ms": np.percentile(x, 90), "gpu_mean_ms": x.mean(),
                      "gpu_std_ms": x.std(ddof=1), "gpu_min_ms": x.min(), "gpu_max_ms": x.max()})


def full_stage(name):
    m = re.fullmatch(r"gemm_(\d+)", name)
    if m:
        i = int(m.group(1))
        if not 0 <= i < 40:
            raise ValueError(name)
        if i < 4:
            return f"layer{i}_cross_k_proj"
        layer, offset = divmod(i - 4, 9)
        stages = ["self_q_proj", "self_k_proj", "self_v_proj", "self_out_proj",
                  "cross_q_proj", "cross_v_proj", "cross_out_proj", "ffn_linear1", "ffn_linear2"]
        return f"layer{layer}_{stages[offset]}"
    m = re.fullmatch(r"sdpa_(\d+)", name)
    if m:
        i = int(m.group(1))
        if not 227 <= i <= 234:
            raise ValueError(name)
        layer, offset = divmod(i - 227, 2)
        return f"layer{layer}_{'self' if offset == 0 else 'cross'}_sdpa"
    return None


def theory_case(graph):
    if graph == "memattn_k01":
        return "G0_k01", "G0"
    if graph == "memattn_k07":
        return "G0_k07", "G0"
    if graph == "memattn_steady":
        return "G0_steady", "G0"
    m = re.fullmatch(r"dynamic_(topk|mtp)_f(\d{3})_l(\d)", graph)
    if m:
        return f"E0_{m.group(1)}_f{m.group(2)}_l{m.group(3)}", "E0"
    raise ValueError(graph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    graph_dirs = sorted(p for p in run.iterdir() if p.is_dir() and (p / "fine_samples.csv").exists())
    if not graph_dirs:
        raise SystemExit("No raw graph directories")
    theory = pd.read_csv(HERE / "theory_stage_details.csv")
    all_raw = []
    validation = {"run": str(run), "graphs": {}, "errors": []}
    for directory in graph_dirs:
        graph = directory.name
        raw = pd.read_csv(directory / "fine_samples.csv")
        measured = raw[raw.phase == "measured"].copy()
        tc, group = theory_case(graph)
        for name in measured.layer_name.unique():
            if name.startswith(("gemm_", "sdpa_")):
                if group == "G0":
                    semantic = full_stage(name)
                elif name == "gemm_0":
                    semantic = "cross_out_proj_only"
                elif name == "sdpa_3":
                    semantic = "cross_sdpa_only"
                else:
                    raise ValueError(f"Unexpected dynamic layer {graph}/{name}")
                measured.loc[measured.layer_name == name, "stage"] = semantic
        measured["stage"] = measured["stage"].fillna(measured["layer_type"])
        counts = measured.groupby("layer_index").iteration.nunique()
        expected = set(range(4, 14))
        errors = []
        if set(measured.iteration.unique()) != expected or not (counts == 10).all():
            errors.append("measured iteration/layer count mismatch")
        phases = raw.groupby("layer_index").iteration.nunique()
        if not (phases == 14).all():
            errors.append("cold/warmup/measured layer count mismatch")
        gpu = measured[measured.timestamp0.notna()]
        if (gpu.gpu_ms < 0).any() or (gpu.timestamp1 < gpu.timestamp0).any():
            errors.append("negative or wrapped timestamp")
        if set(gpu.timestamp_period_ns.unique()) != {156.25} or set(gpu.timestamp_valid_bits.unique()) != {64}:
            errors.append("unexpected timestamp period/valid bits")
        sdpa = measured[measured.layer_type == "SDPA"]
        if sdpa.empty or set(sdpa.dispatch_count.unique()) != {6} or set(sdpa.barrier_count.unique()) != {16}:
            errors.append("SDPA dispatch/barrier mismatch")
        runtime = pd.read_csv(directory / "fine_runtime.csv")
        if runtime.empty or runtime[["use_flash_attention", "use_cooperative_matrix"]].any().any():
            errors.append("unexpected SDPA runtime path")
        correct = pd.read_csv(directory / "fine_correctness.csv")
        cm = correct[correct.phase == "measured"]
        if len(cm) != 10:
            errors.append("correctness sample count mismatch")
        validation["graphs"][graph] = {
            "measured_iterations": 10, "raw_layers": int(raw.layer_index.nunique()),
            "all_correct": bool(cm["pass"].astype(bool).all()),
            "max_violations": int(cm.violations.max()), "max_nonfinite": int(cm.nonfinite.max()),
            "maxabs": float(cm.maxabs.max()), "max_relative_l2": float(cm.relative_l2.max()),
            "errors": errors, "timestamp_period_ns": 156.25, "timestamp_valid_bits": 64,
            "sdpa_dispatch_per_layer": 6, "sdpa_barrier_per_layer": 16,
        }
        validation["errors"].extend(f"{graph}: {x}" for x in errors)
        measured["theory_case"] = tc
        measured["group"] = group
        all_raw.append(measured)
    raw = pd.concat(all_raw, ignore_index=True)
    per_iter = raw.groupby(["graph", "theory_case", "group", "iteration", "stage"], as_index=False).agg(
        gpu_ms=("gpu_ms", "sum"), host_submit_wait_ms=("host_submit_wait_ms", "sum"),
        dispatch_count=("dispatch_count", "sum"), barrier_count=("barrier_count", "sum"))
    stage = per_iter.groupby(["graph", "theory_case", "group", "stage"], sort=False).gpu_ms.apply(stats).reset_index()
    extras = per_iter.groupby(["graph", "theory_case", "group", "stage"], sort=False).agg(
        host_submit_wait_p50_ms=("host_submit_wait_ms", "median"),
        dispatch_count=("dispatch_count", "max"), barrier_count=("barrier_count", "max")).reset_index()
    stage = stage.merge(extras, on=["graph", "theory_case", "group", "stage"])
    stage.to_csv(run / "stage_summary.csv", index=False)

    rows = []
    table_d = []
    for (graph, tc, group), g in raw.groupby(["graph", "theory_case", "group"], sort=False):
        per_graph = g.groupby("iteration").gpu_ms.sum()
        total_p50 = float(per_graph.median())
        sdpa_mask = g.stage.str.endswith("sdpa") | g.stage.str.endswith("sdpa_only")
        proj_mask = g.stage.str.contains("q_proj|k_proj|v_proj|out_proj", regex=True)
        gemm_mask = g.layer_type == "Gemm"
        def p50_sum(mask):
            z = g[mask].groupby("iteration").gpu_ms.sum()
            return float(z.median()) if len(z) else 0.0
        sdpa_ms, gemm_ms, proj_ms = p50_sum(sdpa_mask), p50_sum(gemm_mask), p50_sum(proj_mask)
        t = theory[theory.case == tc]
        if group == "G0":
            theory_sdpa = t[t.kind == "SDPA"].flops.sum() / 1e9
            theory_gemm = t[t.kind == "GEMM"].flops.sum() / 1e9
            nk = int(t[t.stage == "cross_sdpa"].nk.iloc[0])
            scope = "Full Memory Attention fixed-shape graph; all GEMM includes FFN"
            replay_projection_scope = "all self/cross QKV and output projections; FFN excluded"
        else:
            theory_sdpa = t[t.stage == "cross_sdpa"].flops.sum() / 1e9
            theory_gemm = t[t.stage == "cross_out_proj"].flops.sum() / 1e9
            nk = int(t[t.stage == "cross_sdpa"].nk.iloc[0])
            scope = "Dynamic cross-attention Trace Replay only: SDPA + output projection; not full Memory Attention"
            replay_projection_scope = "cross output projection only; QKV projections and RoPE not replayed on device"
        c = validation["graphs"][graph]
        correctness = "PASS" if c["all_correct"] else f"DIAGNOSTIC_PRECISION_FAIL max_violations={c['max_violations']}"
        rows.append({"graph": graph, "case": tc, "group": group, "Nk": nk,
                     "total_gpu_p50_ms": total_p50, "sdpa_gpu_p50_ms": sdpa_ms,
                     "gemm_gpu_p50_ms": gemm_ms, "projection_gpu_p50_ms": proj_ms,
                     "sdpa_percent_of_measured_path": 100 * sdpa_ms / total_p50,
                     "gemm_percent_of_measured_path": 100 * gemm_ms / total_p50,
                     "sdpa_gemm_time_ratio": sdpa_ms / gemm_ms,
                     "theory_sdpa_gflops": theory_sdpa, "theory_gemm_gflops": theory_gemm,
                     "theory_sdpa_gemm_flops_ratio": theory_sdpa / theory_gemm,
                     "sdpa_effective_gflops_per_s": theory_sdpa / (sdpa_ms / 1000),
                     "gemm_effective_gflops_per_s": theory_gemm / (gemm_ms / 1000),
                     "correctness": correctness, "scope": scope,
                     "projection_scope": replay_projection_scope})
        table_d.append({"Case": graph, "G0/E0": group, "Nk": nk,
                        "SDPA GPU P50 ms": sdpa_ms,
                        "Projection GPU P50 ms": proj_ms,
                        "Other GPU P50 ms": total_p50 - sdpa_ms - proj_ms,
                        "Total GPU P50 ms": total_p50, "Correctness": correctness,
                        "Scope / N.A.": replay_projection_scope +
                        ("; dynamic QKV projection/RoPE/FFN/device token selection = N/A" if group == "E0" else "")})
    pd.DataFrame(rows).to_csv(run / "case_metrics.csv", index=False)
    pd.DataFrame(table_d).to_csv(run / "table_d.csv", index=False)
    (run / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"graphs": len(graph_dirs), "validation_errors": validation["errors"]}, indent=2))
    print(pd.DataFrame(rows)[["graph", "total_gpu_p50_ms", "sdpa_gpu_p50_ms", "gemm_gpu_p50_ms",
                              "sdpa_percent_of_measured_path", "correctness"]].to_string(index=False))


if __name__ == "__main__":
    main()
