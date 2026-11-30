"""Regenerate all aggregate fine-GPU statistics from raw per-layer samples."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def stats(group, value="gpu_ms"):
    x = group[value].astype(float).to_numpy()
    return pd.Series({
        "n": len(x),
        "p50_ms": np.percentile(x, 50),
        "p90_ms": np.percentile(x, 90),
        "mean_ms": x.mean(),
        "std_ms": x.std(ddof=1) if len(x) > 1 else 0.0,
        "min_ms": x.min(),
        "max_ms": x.max(),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="Directory containing per-graph fine_samples.csv")
    args = parser.parse_args()
    root = args.run.resolve()
    frames = []
    correctness = []
    empty = []
    for graph_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        sample = graph_dir / "fine_samples.csv"
        if sample.exists():
            frames.append(pd.read_csv(sample))
        correct = graph_dir / "fine_correctness.csv"
        if correct.exists():
            correctness.append(pd.read_csv(correct))
        empty_file = graph_dir / "fine_empty.csv"
        if empty_file.exists():
            empty.append(pd.read_csv(empty_file))
    if not frames:
        raise SystemExit(f"No fine_samples.csv found under {root}")
    raw = pd.concat(frames, ignore_index=True)
    measured = raw[raw["phase"] == "measured"].copy()
    if measured.empty:
        raise SystemExit("No measured samples; cold/warmup are never promoted to steady state")

    keys = ["graph", "layer_index", "layer_name", "layer_type"]
    layer = measured.groupby(keys, sort=False, dropna=False).apply(stats, include_groups=False).reset_index()
    extras = measured.groupby(keys, sort=False, dropna=False).agg(
        host_encode_p50_ms=("host_encode_ms", "median"),
        host_submit_wait_p50_ms=("host_submit_wait_ms", "median"),
        dispatch_count=("dispatch_count", "max"),
        barrier_count=("barrier_count", "max"),
        workgroups=("workgroups", "max"),
        scope=("scope", "first"),
    ).reset_index()
    layer = layer.merge(extras, on=keys, how="left")
    layer.to_csv(root / "summary_layers.csv", index=False)

    # First sum within each graph replay, then compute statistics across the 10 replays.
    per_iteration = measured.groupby(["graph", "iteration", "layer_type"], as_index=False).agg(
        gpu_ms=("gpu_ms", "sum"),
        host_encode_ms=("host_encode_ms", "sum"),
        host_submit_wait_ms=("host_submit_wait_ms", "sum"),
        dispatch_count=("dispatch_count", "sum"),
        barrier_count=("barrier_count", "sum"),
    )
    type_summary = per_iteration.groupby(["graph", "layer_type"], sort=False).apply(
        stats, include_groups=False).reset_index()
    type_summary.to_csv(root / "summary_types.csv", index=False)

    graph_iteration = per_iteration.groupby(["graph", "iteration"], as_index=False).agg(
        gpu_ms=("gpu_ms", "sum"),
        host_encode_ms=("host_encode_ms", "sum"),
        host_submit_wait_ms=("host_submit_wait_ms", "sum"),
        dispatch_count=("dispatch_count", "sum"),
        barrier_count=("barrier_count", "sum"),
    )
    graph_summary = graph_iteration.groupby("graph", sort=False).apply(stats, include_groups=False).reset_index()
    for kind in ["SDPA", "Gemm"]:
        values = per_iteration[per_iteration["layer_type"] == kind].groupby(
            ["graph", "iteration"])["gpu_ms"].sum()
        graph_iteration[kind] = [values.get((g, i), 0.0) for g, i in zip(
            graph_iteration["graph"], graph_iteration["iteration"])]
    graph_iteration["sdpa_percent"] = 100 * graph_iteration["SDPA"] / graph_iteration["gpu_ms"]
    graph_iteration["gemm_percent"] = 100 * graph_iteration["Gemm"] / graph_iteration["gpu_ms"]
    graph_iteration["sdpa_gemm_time_ratio"] = graph_iteration["SDPA"] / graph_iteration["Gemm"]
    graph_extra = graph_iteration.groupby("graph", sort=False).agg(
        sdpa_percent_p50=("sdpa_percent", "median"),
        sdpa_percent_p90=("sdpa_percent", lambda x: np.percentile(x, 90)),
        gemm_percent_p50=("gemm_percent", "median"),
        gemm_percent_p90=("gemm_percent", lambda x: np.percentile(x, 90)),
        sdpa_gemm_time_ratio_p50=("sdpa_gemm_time_ratio", "median"),
        host_encode_p50_ms=("host_encode_ms", "median"),
        host_submit_wait_p50_ms=("host_submit_wait_ms", "median"),
    ).reset_index()
    graph_summary = graph_summary.merge(graph_extra, on="graph", how="left")
    graph_summary.to_csv(root / "summary_graphs.csv", index=False)
    graph_iteration.to_csv(root / "summary_graph_iterations.csv", index=False)

    # Table C keeps the layer scope explicit; it is not a whole-video pipeline table.
    table_c = layer.rename(columns={
        "graph": "case", "layer_name": "stage", "p50_ms": "gpu_p50_ms",
        "p90_ms": "gpu_p90_ms", "host_submit_wait_p50_ms": "host_submit_wait_ms"
    })[["case", "stage", "layer_type", "dispatch_count", "gpu_p50_ms", "gpu_p90_ms",
        "host_submit_wait_ms", "n", "scope"]]
    table_c["correctness"] = "see fine_correctness.csv; graph-level checkpoint"
    table_c.to_csv(root / "table_c.csv", index=False)

    analysis = {
        "source": str(root),
        "steady_rule": "phase == measured only; cold and warmup excluded",
        "graphs": graph_summary.to_dict(orient="records"),
        "timestamp_empty": {},
        "correctness": {},
        "dynamic_smr": "N/A until real P0 trace replay is measured; Full G0 is not E0",
    }
    if empty:
        empty_raw = pd.concat(empty, ignore_index=True)
        empty_measured = empty_raw[empty_raw["phase"] == "measured"]
        analysis["timestamp_empty"] = {
            "n": int(len(empty_measured)),
            "gpu_p50_ms": float(empty_measured["gpu_ms"].median()),
            "gpu_p90_ms": float(np.percentile(empty_measured["gpu_ms"], 90)),
        }
    if correctness:
        correct = pd.concat(correctness, ignore_index=True)
        correct_measured = correct[correct["phase"] == "measured"]
        analysis["correctness"] = {
            str(g): {
                "n": int(len(x)),
                "all_pass": bool(x["pass"].astype(bool).all()),
                "maxabs": float(x["maxabs"].max()),
                "max_violations": int(x["violations"].max()),
                "max_nonfinite": int(x["nonfinite"].max()),
            } for g, x in correct_measured.groupby("graph")
        }
    (root / "analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    print(graph_summary.to_string(index=False))
    print("Wrote aggregates to", root)


if __name__ == "__main__":
    main()
