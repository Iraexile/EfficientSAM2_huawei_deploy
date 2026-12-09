"""Aggregate MA-PROF-01 raw timings without deleting adverse samples."""
from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def stats(series):
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    return {"n": int(x.size), "mean_ms": float(np.mean(x)), "p50_ms": float(np.percentile(x, 50)),
            "p90_ms": float(np.percentile(x, 90)), "sd_ms": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
            "min_ms": float(np.min(x)), "max_ms": float(np.max(x))}


def main():
    frames = pd.read_csv(OUT / "frame_timings.csv")
    events = pd.read_csv(OUT / "layer_component_timings.csv")
    recent = pd.read_csv(OUT / "recent_marginal_timings.csv")
    expected_frames = 3 * 3 * 2 * 11
    expected_layers = 3 * 3 * 11 * 4
    assert len(frames) == expected_frames and len(events) == expected_layers and len(recent) == expected_layers
    assert np.isfinite(frames.frame_ms).all()

    frame_stats = []
    for (sequence, mode), group in frames.groupby(["sequence", "mode"]):
        frame_stats.append({"sequence": sequence, "mode": mode, **stats(group.frame_ms)})
    pd.DataFrame(frame_stats).to_csv(OUT / "frame_statistics.csv", index=False)

    pair_rows = []
    for (sequence, round_id), group in frames.groupby(["sequence", "round"]):
        sums = group.groupby("mode").frame_ms.sum()
        means = group.groupby("mode").frame_ms.mean()
        pair_rows.append({"sequence": sequence, "round": round_id,
                          "plain_online_sum_ms": sums["plain"], "profiled_online_sum_ms": sums["profiled"],
                          "instrumentation_delta_ms": sums["profiled"] - sums["plain"],
                          "instrumentation_delta_percent": 100 * (sums["profiled"] / sums["plain"] - 1),
                          "plain_mean_frame_ms": means["plain"], "profiled_mean_frame_ms": means["profiled"]})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(OUT / "instrumentation_paired_rounds.csv", index=False)

    nonnested = ["self.total", "prepare.total", "cross.formal_total", "ffn.total"]
    events["coarse_covered_ms"] = events[nonnested].sum(axis=1)
    events["uncovered_residual_ms"] = events.layer_total - events.coarse_covered_ms
    events["coverage_fraction"] = events.coarse_covered_ms / events.layer_total
    per_frame = events.groupby(["sequence", "round", "frame"], as_index=False).sum(numeric_only=True)

    component_names = [c for c in events.columns if c.startswith(("self.", "prepare.", "selector.", "cross.", "ffn.", "recent.raw"))]
    component_names += ["layer_total", "coarse_covered_ms", "uncovered_residual_ms"]
    component_rows = []
    for sequence, group in per_frame.groupby("sequence"):
        denominator = group.layer_total.mean()
        for component in component_names:
            row = {"sequence": sequence, "component": component, **stats(group[component])}
            row["share_of_four_layer_total_percent"] = 100 * row["mean_ms"] / denominator
            component_rows.append(row)
    for component in ["input_transform_ms", "final_norm_ms"]:
        group = frames[frames["mode"] == "profiled"]
        for sequence, subset in group.groupby("sequence"):
            component_rows.append({"sequence": sequence, "component": component, **stats(subset[component]),
                                   "share_of_four_layer_total_percent": np.nan})
    components = pd.DataFrame(component_rows)
    components.to_csv(OUT / "component_statistics.csv", index=False)

    recent_stats = []
    for sequence, group in recent.groupby(["sequence", "round", "frame"]).sum(numeric_only=True).reset_index().groupby("sequence"):
        for component in ["recent.softmax", "recent.query_mean", "recent.top204", "recent.marginal_total"]:
            recent_stats.append({"sequence": sequence, "component": component, **stats(group[component])})
    pd.DataFrame(recent_stats).to_csv(OUT / "recent_statistics.csv", index=False)

    # Descriptive ranking stability across the three fixed videos.
    ranking = {}
    for component in nonnested + ["self.qk", "self.softmax", "self.pv", "cross.qk", "cross.softmax", "cross.pv"]:
        subset = components[components.component == component].set_index("sequence")
        ranking[component] = {s: float(subset.loc[s, "mean_ms"]) for s in sorted(subset.index)}

    plain_means = frames[frames["mode"] == "plain"].groupby("sequence").frame_ms.mean()
    amdahl = []
    for component in nonnested + ["self.qk", "self.softmax", "self.pv", "cross.qk", "cross.softmax", "cross.pv", "recent.marginal_total"]:
        source = components if component != "recent.marginal_total" else pd.DataFrame(recent_stats)
        for sequence, row in source[source.component == component].set_index("sequence").iterrows():
            p = row.mean_ms / plain_means[sequence]
            amdahl.append({"sequence": sequence, "component": component, "measured_component_ms": row.mean_ms,
                           "uninstrumented_r0_frame_ms": plain_means[sequence],
                           "complete_elimination_latency_upper_bound_percent": 100 * p,
                           "complete_elimination_speedup_upper_bound": 1 / (1 - p) if p < 1 else None,
                           "50_percent_component_reduction_frame_gain_percent": 50 * p,
                           "note": "Amdahl accounting only; not measured optimization gain"})
    pd.DataFrame(amdahl).to_csv(OUT / "amdahl_upper_bounds.csv", index=False)

    # Coarse stacked means: disjoint measured outer intervals only.
    order = ["dog", "bike-packing", "drift-straight"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bottom = np.zeros(len(order))
    colors = {"self.total": "#315C8C", "prepare.total": "#D99A2B", "cross.formal_total": "#A44545", "ffn.total": "#4B8063"}
    for component in nonnested:
        values = [components[(components.sequence == s) & (components.component == component)].mean_ms.iloc[0] for s in order]
        ax.bar(order, values, bottom=bottom, label=component, color=colors[component])
        bottom += np.asarray(values)
    residual = [components[(components.sequence == s) & (components.component == "uncovered_residual_ms")].mean_ms.iloc[0] for s in order]
    ax.bar(order, residual, bottom=bottom, label="uncovered residual", color="#B9BDC4")
    ax.set_ylabel("Mean ms per frame, four serial layers")
    ax.set_title("MA-PROF-01 R0 disjoint measured boundaries")
    ax.legend(ncol=3, fontsize=9); ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(FIG / "four_layer_coarse_breakdown.png", dpi=180); plt.close(fig)

    fine = ["self.qk", "self.softmax", "self.pv", "cross.qk", "cross.softmax", "cross.pv"]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    width = .25; x = np.arange(len(fine))
    for i, sequence in enumerate(order):
        values = [components[(components.sequence == sequence) & (components.component == c)].mean_ms.iloc[0] for c in fine]
        ax.bar(x + (i - 1) * width, values, width, label=sequence)
    ax.set_xticks(x, fine, rotation=20, ha="right"); ax.set_ylabel("Mean ms per frame, four layers")
    ax.set_title("Attention core fine-grained timings")
    ax.legend(); ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(FIG / "attention_core_breakdown.png", dpi=180); plt.close(fig)

    # Actual-shape accounting and measured GEMM throughput; not a hardware peak claim.
    shape_path = OUT / "shape_audit.json"
    if shape_path.exists():
        shape = json.loads(shape_path.read_text(encoding="utf-8"))
        assert shape["status"] == "PASS"
        shape_rows = pd.DataFrame(shape["rows"])
        nq = int(shape_rows.query_tokens.unique().item()); dim = int(shape_rows.head_dim.unique().item())
        assert nq == 4096 and dim == 256 and shape_rows.dtype.unique().tolist() == ["float32"]
        nk = float(shape_rows.compact_kv_tokens.mean())
        nk_range = [int(shape_rows.compact_kv_tokens.min()), int(shape_rows.compact_kv_tokens.max())]
        self_gflops = 4 * (4 * nq * nq * dim) / 1e9
        cross_gflops = 4 * (4 * nq * nk * dim) / 1e9
        mechanism = {"schema": "ma-prof01-mechanism-accounting/v1", "q": nq,
                     "compact_kv_mean": nk, "compact_kv_range_F7_F17": nk_range,
                     "head_dim": dim, "layers": 4,
                     "self_qk_plus_pv_gflops_four_layers": self_gflops,
                     "cross_qk_plus_pv_gflops_four_layers_at_mean_kv": cross_gflops,
                     "self_score_mib_per_layer": nq * nq * 4 / 2**20,
                     "cross_score_mib_per_layer_at_mean_kv": nq * nk * 4 / 2**20,
                     "recent_raw_score_mib_per_layer": nq * nq * 4 / 2**20,
                     "effective_gflops_per_second_using_only_measured_qk_pv": {},
                     "interpretation_limit": "Descriptive logical FLOPs divided by measured QK+PV time; not peak utilization, DRAM traffic, or proof of compute/bandwidth bound."}
        for sequence in order:
            c = components[components.sequence == sequence].set_index("component")
            self_ms = c.loc["self.qk", "mean_ms"] + c.loc["self.pv", "mean_ms"]
            cross_ms = c.loc["cross.qk", "mean_ms"] + c.loc["cross.pv", "mean_ms"]
            mechanism["effective_gflops_per_second_using_only_measured_qk_pv"][sequence] = {
                "self": self_gflops / (self_ms / 1000), "cross": cross_gflops / (cross_ms / 1000)}
        (OUT / "mechanism_accounting.json").write_text(json.dumps(mechanism, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "schema": "ma-prof01-statistics/v1", "status": "COMPLETE", "all_runs_retained": True,
        "raw_frame_rows": len(frames), "raw_layer_rows": len(events), "raw_recent_rows": len(recent),
        "videos": sorted(frames.sequence.unique().tolist()), "frames_per_mode_per_round": 11, "rounds": 3,
        "coarse_ranking_ms": ranking,
        "coverage_fraction_by_video": {s: float(g.coverage_fraction.mean()) for s, g in events.groupby("sequence")},
        "residual_ms_by_video": {s: float(g.uncovered_residual_ms.mean()) for s, g in events.groupby("sequence")},
        "instrumentation_delta_percent_range": [float(pairs.instrumentation_delta_percent.min()), float(pairs.instrumentation_delta_percent.max())],
        "hardware_cache_dram_occupancy_counters": "UNKNOWN",
        "independent_recent_diagnostic_not_added_to_r0": True,
        "theoretical_flops_not_used_as_latency": True,
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
