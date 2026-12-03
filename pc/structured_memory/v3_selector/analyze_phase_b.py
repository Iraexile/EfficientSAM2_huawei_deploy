"""Strict Phase B analysis and publication figures from canonical CSV/NPZ results.

The independent unit is a frozen policy × frame × layer case. R0's three seeds
are averaged within each case before paired comparisons; 36 random rows are not
treated as independent replicates. Intervals are descriptive case-bootstrap CIs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw"
SUMMARY = HERE / "results" / "summary"
LOCALITY = HERE / "results" / "locality"
ANALYSIS = HERE / "results" / "analysis"
FIGURES = HERE / "figures"
for directory in (SUMMARY, ANALYSIS, FIGURES):
    directory.mkdir(parents=True, exist_ok=True)

try:
    import pubfig as pf
    PUBFIG = getattr(pf, "__version__", "available")
except ImportError:
    pf = None
    PUBFIG = "missing"

COLORS = {"O1": "#0072B2", "O2": "#009E73", "S1": "#D55E00", "R0": "#666666", "T0": "#CC79A7"}
MARKERS = {"O1": "o", "O2": "s", "S1": "^", "R0": "x", "T0": "D"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "lines.linewidth": 1.4, "savefig.facecolor": "white",
})


def export(fig: plt.Figure, stem: str, width: str = "double", height_mm: float = 80) -> None:
    base = FIGURES / stem
    if pf is not None:
        pf.batch_export(
            fig, str(base), formats=("pdf", "svg", "png"), spec="nature",
            width=width, height_mm=height_mm, dpi=300,
        )
    else:
        for suffix in ("pdf", "svg", "png"):
            fig.savefig(base.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def case_view(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["smr_policy", "frame_id", "layer_id", "case", "block_budget", "budget_label"]
    candidates = raw[raw.selector_method.isin(["S1", "O1", "O2", "T0"])]
    rows.extend(candidates[keys + ["selector_method", "relative_l2", "condition_mass_retention", "kv_reduction"]].to_dict("records"))
    random = raw[raw.selector_method.eq("R0")]
    for key, group in random.groupby(keys, sort=True):
        record = dict(zip(keys, key))
        record.update({
            "selector_method": "R0",
            "relative_l2": group.relative_l2.mean(),
            "condition_mass_retention": group.condition_mass_retention.mean(),
            "kv_reduction": group.kv_reduction.mean(),
        })
        rows.append(record)
    return pd.DataFrame(rows)


def bootstrap_interval(values: np.ndarray, seed: int = 20261203, n_boot: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975], method="linear"))


def main() -> None:
    raw = pd.read_csv(RAW / "phase_b_cases.csv")
    importance = pd.read_csv(LOCALITY / "importance_summary.csv")
    cross_layer = pd.read_csv(LOCALITY / "cross_layer_overlap.csv")
    nonadjacent = pd.read_csv(LOCALITY / "temporal_nonadjacent.csv")
    ablation = pd.read_csv(RAW / "ablation_identity_checks.csv")
    assert len(raw) == 528 and raw.case.nunique() == 24
    cases = case_view(raw)
    cases.to_csv(SUMMARY / "phase_b_case_metrics.csv", index=False)

    paired_rows = []
    rng_offset = 0
    for policy in ("topk", "mtp"):
        for budget in (64, 128, 192):
            subset = cases[(cases.smr_policy == policy) & (cases.block_budget == budget)]
            pivot = subset.pivot(index="case", columns="selector_method", values="relative_l2")
            assert len(pivot) == 12 and not pivot.isna().any().any()
            for left, right in (("O1", "R0"), ("O2", "R0"), ("S1", "R0"), ("T0", "R0"), ("O2", "O1"), ("T0", "O1"), ("T0", "O2")):
                delta = (pivot[left] - pivot[right]).to_numpy()
                low, high = bootstrap_interval(delta, seed=20261203 + rng_offset)
                rng_offset += 1
                paired_rows.append({
                    "smr_policy": policy, "block_budget": budget,
                    "budget_label": f"B{budget * 100 // 256}", "comparison": f"{left}_minus_{right}",
                    "case_count": len(delta), "random_seeds_per_case": 3,
                    "mean_difference": delta.mean(), "median_difference": np.median(delta),
                    "min_difference": delta.min(), "max_difference": delta.max(),
                    "case_bootstrap_ci95_low": low, "case_bootstrap_ci95_high": high,
                    "left_better_case_count": int((delta < 0).sum()),
                    "right_better_case_count": int((delta > 0).sum()),
                    "direction": "negative favors left; positive favors right",
                    "interval_method": "percentile bootstrap over 12 paired cases; 10000 resamples; R0 first averaged over seeds",
                })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(SUMMARY / "phase_b_paired_differences.csv", index=False)

    means = cases.groupby(["smr_policy", "selector_method", "block_budget"], as_index=False).agg(
        relative_l2_mean=("relative_l2", "mean"), relative_l2_min=("relative_l2", "min"),
        relative_l2_max=("relative_l2", "max"), condition_mass_retention_mean=("condition_mass_retention", "mean"),
        kv_reduction_mean=("kv_reduction", "mean"),
    )
    b50 = means[means.block_budget.eq(128)].copy()
    condition_mass_range = [float(importance.condition_attention_mass.min()), float(importance.condition_attention_mass.max())]
    spearman_by_layer = importance.groupby("layer_id").o1_o2_spearman.agg(["mean", "min", "max"])
    cross_b50 = cross_layer[(cross_layer.block_budget == 128) & cross_layer.selector_method.isin(["O1", "O2", "S1"])]
    nonadjacent_oracle = nonadjacent[nonadjacent.selector_method.isin(["O1", "O2"])]
    metrics = {
        "experiment": "V3B-MVP01", "case_count": 24, "raw_row_count": len(raw),
        "candidate_replay_count": int((raw.selector_method != "E0").sum()),
        "primary_question": "At equal conditioning-token budgets, which fixed 4x4 block selector preserves full-attention outputs better than random, and does the low-cost spatial prior suffice?",
        "unit_of_analysis": "one frozen policy × frame × layer case; n=12 cases per policy; R0 seeds averaged within case",
        "primary_metric": "post-output-projection Relative L2 versus E0; lower is better; epsilon=1e-12",
        "b50_means": b50.to_dict("records"),
        "condition_attention_mass_range": condition_mass_range,
        "spearman_by_layer": spearman_by_layer.to_dict("index"),
        "ablation_identity_checks": len(ablation),
        "ablation_max_absolute_difference": float(ablation.absolute_difference.max()),
        "ablation_min_denominator_range": [float(importance.min_ablation_denominator.min()), float(importance.min_ablation_denominator.max())],
        "cross_layer_b50_pairwise_jaccard": cross_b50.groupby(["smr_policy", "selector_method"]).pairwise_jaccard_mean.agg(["mean", "min", "max"]).reset_index().to_dict("records"),
        "nonadjacent_oracle_jaccard_by_gap": nonadjacent_oracle.groupby(["selector_method", "frame_gap"]).jaccard.agg(["mean", "min", "max"]).reset_index().to_dict("records"),
        "pubfig": PUBFIG,
    }
    (ANALYSIS / "analysis_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # B01: all four layers retain their own scale; no cross-layer color equivalence is implied.
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.8), constrained_layout=True)
    for layer, ax in enumerate(axes):
        data = np.load(RAW / "importance" / f"dynamic_topk_f007_l{layer}.npz")
        matrix = data["o1_block"]
        image = ax.imshow(matrix / matrix.max(), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"L{layer} (ρ = {importance[(importance.smr_policy == 'topk') & (importance.frame_id == 7) & (importance.layer_id == layer)].o1_o2_spearman.iloc[0]:.3f})")
        ax.set_xlabel("Block x")
        ax.set_ylabel("Block y" if layer == 0 else "")
    fig.colorbar(image, ax=axes, shrink=0.8, label="O1 mass / panel maximum")
    export(fig, "B01_block_importance_heatmap", height_mm=65)

    # B02: spatial prior and Oracle importance are visibly different; high-score blocks are mostly background.
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.0), constrained_layout=True)
    data = np.load(RAW / "importance" / "dynamic_topk_f007_l1.npz")
    ax = axes[0]
    ax.imshow(data["mask_binary"], cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    ax.contour(data["boundary"].astype(float), levels=[0.5], colors=["#D55E00"], linewidths=0.45)
    ax.set_title("Mask + boundary")
    for ax, key, title in ((axes[1], "o1_block", "O1 mass"), (axes[2], "o2_block", "O2 RMS")):
        matrix = data[key]
        ax.imshow(matrix / matrix.max(), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title)
    ax = axes[3]
    x = np.arange(4)
    fg = importance[importance.smr_policy.eq("topk")].groupby("layer_id").o1_top64_foreground_fraction.mean().reindex(x)
    bd = importance[importance.smr_policy.eq("topk")].groupby("layer_id").o1_top64_boundary_fraction.mean().reindex(x)
    bg = importance[importance.smr_policy.eq("topk")].groupby("layer_id").o1_top64_background_nonboundary_fraction.mean().reindex(x)
    ax.bar(x, fg, color="#009E73", label="Foreground")
    ax.bar(x, bd, bottom=fg, color="#E69F00", label="Boundary")
    ax.bar(x, bg, bottom=fg + bd, color="#56B4E9", label="Other background")
    ax.set_xticks(x, [f"L{i}" for i in x])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Token fraction")
    ax.set_title("O1 top 64 blocks")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=1, frameon=False)
    for a in axes[:3]:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Top-K F7 L1; composition averaged over F7/F12/F17", fontsize=9)
    export(fig, "B02_foreground_background_importance", height_mm=85)

    # B03: rank scatter exposes the weak L0 relation that high-layer correlations would hide.
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), constrained_layout=True)
    for ax, layer in zip(axes[:2], (0, 3)):
        data = np.load(RAW / "importance" / f"dynamic_topk_f007_l{layer}.npz")
        o1_rank = pd.Series(data["o1_block"].ravel()).rank(method="average").to_numpy()
        o2_rank = pd.Series(data["o2_block"].ravel()).rank(method="average").to_numpy()
        ax.scatter(o1_rank, o2_rank, s=12, alpha=0.65, color=COLORS["O1"], edgecolors="none")
        ax.plot([1, 256], [1, 256], color="#888888", linestyle="--", linewidth=0.8)
        rho = importance[(importance.smr_policy == "topk") & (importance.frame_id == 7) & (importance.layer_id == layer)].o1_o2_spearman.iloc[0]
        ax.set_title(f"Top-K F7 L{layer}: ρ = {rho:.3f}")
        ax.set_xlabel("O1 importance rank")
        ax.set_ylabel("O2 ablation rank")
        ax.set_aspect("equal", adjustable="box")
    ax = axes[2]
    for policy, color in (("topk", "#0072B2"), ("mtp", "#D55E00")):
        group = importance[importance.smr_policy.eq(policy)]
        stats = group.groupby("layer_id").o1_o2_spearman.agg(["mean", "min", "max"])
        ax.plot(stats.index, stats["mean"], marker="o", color=color, label=policy.upper())
        ax.fill_between(stats.index, stats["min"], stats["max"], color=color, alpha=0.15)
    ax.set_xticks(range(4))
    ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("Layer")
    ax.set_ylabel("O1/O2 Spearman ρ")
    ax.set_title("Mean and range over frames")
    ax.legend(frameon=False)
    export(fig, "B03_o1_o2_rank_relationship", height_mm=75)

    def budget_figure(metric: str, ylabel: str, stem: str) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharex=True, constrained_layout=True)
        for ax, policy in zip(axes, ("topk", "mtp")):
            for method in ("O1", "O2", "S1", "R0", "T0"):
                subset = cases[(cases.smr_policy == policy) & (cases.selector_method == method)]
                stats = subset.groupby("block_budget")[metric].agg(["mean", "min", "max"]).reindex([64, 128, 192])
                x = stats.index.to_numpy() * 100 / 256
                ax.plot(x, stats["mean"], marker=MARKERS[method], color=COLORS[method], label=method)
                ax.fill_between(x, stats["min"], stats["max"], color=COLORS[method], alpha=0.09)
            ax.set_title(policy.upper())
            ax.set_xlabel("Conditioning-token budget (%)")
            ax.set_xticks([25, 50, 75])
            ax.grid(axis="y", alpha=0.18, linewidth=0.5)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(frameon=False, ncol=2)
        export(fig, stem, height_mm=80)

    budget_figure("condition_mass_retention", "Retained conditioning attention mass", "B04_budget_attention_mass")
    budget_figure("relative_l2", "Relative L2 versus E0 (lower is better)", "B05_budget_relative_l2")

    # B06: token-level cross-layer union uses token sets for T0 and block sets for others;
    # this figure is restricted to structured methods to avoid mixing granularity.
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0), constrained_layout=True)
    for ax, policy in zip(axes, ("topk", "mtp")):
        subset = cross_b50[cross_b50.smr_policy.eq(policy)]
        stats = subset.groupby("selector_method").pairwise_jaccard_mean.agg(["mean", "min", "max"]).reindex(["O1", "O2", "S1"])
        x = np.arange(3)
        ax.bar(x, stats["mean"], color=[COLORS[m] for m in stats.index], width=0.65)
        ax.errorbar(x, stats["mean"], yerr=[stats["mean"] - stats["min"], stats["max"] - stats["mean"]], fmt="none", ecolor="#333333", capsize=3, linewidth=0.7)
        ax.set_xticks(x, stats.index)
        ax.set_ylim(0, 1.05)
        ax.set_title(policy.upper())
        ax.set_xlabel("Structured selector at B50")
    axes[0].set_ylabel("Mean pairwise cross-layer Jaccard")
    export(fig, "B06_cross_layer_overlap_b50", height_mm=70)

    print(json.dumps({"status": "PASS", "figures": 6, "pubfig": PUBFIG, "case_rows": len(cases), "paired_rows": len(paired)}, indent=2))


if __name__ == "__main__":
    main()
