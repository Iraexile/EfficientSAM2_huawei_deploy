"""Strict Phase B tables and B01-B10 scientific figures (Python backend)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
DATA = HERE / "results" / "attribution"
RAW = DATA / "raw"
FIG = HERE / "figures"
QA = FIG / "qa"
FIG.mkdir(exist_ok=True)
QA.mkdir(exist_ok=True)

SCRIPTS = os.environ.get("NATURE_FIGURE_SCRIPTS")
if not SCRIPTS:
    raise SystemExit("Set NATURE_FIGURE_SCRIPTS to the nature-figure scripts directory")
sys.path.insert(0, SCRIPTS)
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})
LAYER_COLORS = ["#315C8C", "#4C956C", "#E09F3E", "#9C6644"]
BUDGET_COLORS = {"B50": "#315C8C", "B75": "#D17A22"}
SOURCE_COLORS = {"Conditioning": "#315C8C", "History": "#4C956C", "Recent": "#E09F3E", "Object pointer": "#7B6D8D"}
NOTE = "Mean with min–max bands over 6 frozen cases per layer (2 SMR policies × 3 frames); one video, not independent videos."


def panel_labels(axes) -> None:
    flat = np.asarray(axes).ravel()
    for index, ax in enumerate(flat):
        ax.annotate(
            chr(ord("a") + index), xy=(0, 1), xycoords="axes fraction",
            xytext=(-14, 5), textcoords="offset points", fontsize=8,
            fontweight="bold", ha="left", va="bottom", annotation_clip=False,
        )


def plain_log_ticks(axis) -> None:
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0e}"))
    axis.set_minor_formatter(NullFormatter())


def save(fig, stem: str, axes, note: str = NOTE, exclude_axes=None) -> None:
    layout = fig.get_layout_engine()
    if note and layout is not None:
        # fig.text is outside constrained-layout accounting; reserve note and panel-label bands.
        layout.set(rect=(0.0, 0.065, 1.0, 0.95))
    fig.canvas.draw()
    panel_labels(axes)
    if note:
        fig.text(0.01, 0.005, note, fontsize=6, ha="left", va="bottom")
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=str(QA / f"{stem}.alignment.json"),
        overlay_svg=str(QA / f"{stem}.alignment.svg"), tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
        exclude_axes=exclude_axes or [],
    )
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    svg_path = FIG / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    # Matplotlib emits trailing spaces inside SVG path data; normalize without changing geometry.
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    fig.savefig(FIG / f"{stem}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def layer_mean_range(ax, frame: pd.DataFrame, column: str, color: str, label: str) -> None:
    grouped = frame.groupby("layer")[column]
    x = np.arange(4)
    mean = grouped.mean().reindex(x).to_numpy()
    low = grouped.min().reindex(x).to_numpy()
    high = grouped.max().reindex(x).to_numpy()
    ax.plot(x, mean, marker="o", markersize=3, lw=1.4, color=color, label=label)
    ax.fill_between(x, low, high, color=color, alpha=0.14, lw=0)
    ax.set_xticks(x, [f"L{i}" for i in x])


def source_frame(source: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["case", "policy", "frame", "layer"]
    for key, group in source.groupby(keys):
        record = dict(zip(keys, key))
        for name, label in (("conditioning", "Conditioning"), ("recent", "Recent"), ("object_pointer", "Object pointer")):
            row = group[group.source == name].iloc[0]
            record[f"{label}_mass"] = row.mass_mean
            record[f"{label}_normalized"] = row.mass_mean / row.token_count
        history = group[group.source.str.startswith("history_")]
        record["History_mass"] = history.mass_mean.sum()
        record["History_normalized"] = history.mass_mean.sum() / history.token_count.sum()
        rows.append(record)
    return pd.DataFrame(rows)


def b01(source: pd.DataFrame) -> None:
    data = source_frame(source)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    for label, color in SOURCE_COLORS.items():
        layer_mean_range(axes[0], data, f"{label}_mass", color, label)
        layer_mean_range(axes[1], data, f"{label}_normalized", color, label)
    axes[0].set_ylabel("Full-softmax attention mass")
    axes[1].set_ylabel("Mass per source token")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(ncol=2, loc="upper right")
    for ax in axes:
        ax.set_xlabel("Memory Attention layer")
    save(fig, "B01_memory_source_attention_mass", axes)


def b02(entropy: pd.DataFrame) -> None:
    data = entropy[entropy.scope.isin(["query_block", "global_block"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    for scope, color in (("query_block", "#315C8C"), ("global_block", "#D17A22")):
        subset = data[data.scope == scope]
        layer_mean_range(axes[0], subset, "effective_count_mean", color, "Per query" if scope == "query_block" else "Aggregated queries")
        layer_mean_range(axes[1], subset, "normalized_entropy_mean", color, "Per query" if scope == "query_block" else "Aggregated queries")
    axes[0].set_ylabel("Effective number of blocks")
    axes[1].set_ylabel("Normalized entropy")
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(loc="upper right")
    for ax in axes:
        ax.set_xlabel("Memory Attention layer")
    save(fig, "B02_token_block_entropy", axes)


def b03(curves: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), constrained_layout=True)
    for layer, ax in enumerate(axes.ravel()):
        for method, color, label in (
            ("shared_global_O1", "#315C8C", "Shared global O1"),
            ("query_independent_diagnostic", "#D17A22", "Query-independent diagnostic"),
        ):
            subset = curves[(curves.layer == layer) & (curves.method == method)]
            pivot = subset.pivot(index="block_count", columns="case", values="retained_condition_mass")
            x = pivot.index.to_numpy()
            mean = pivot.mean(axis=1).to_numpy()
            ax.plot(x, mean, lw=1.3, color=color, label=label)
            ax.fill_between(x, pivot.min(axis=1).to_numpy(), pivot.max(axis=1).to_numpy(), color=color, alpha=0.14, lw=0)
        ax.axvline(128, color="#777777", lw=0.7, ls=":")
        ax.axvline(192, color="#777777", lw=0.7, ls="--")
        ax.set_title(f"L{layer}")
        ax.set_xlim(1, 256)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("Conditioning block budget")
        ax.set_ylabel("Retained conditioning mass")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    save(fig, "B03_block_budget_retained_mass", axes)


def load_raw() -> dict[str, dict]:
    return {path.stem: dict(np.load(path)) for path in sorted(RAW.glob("*.npz"))}


def b04(raw: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), constrained_layout=True)
    image = None
    for layer, ax in enumerate(axes.ravel()):
        matrices = []
        for record in raw.values():
            if int(record["query_group"][0]) < 0:  # pragma: no cover - array integrity sentinel
                raise RuntimeError("Invalid query group")
        for case, record in raw.items():
            layer_id = int(case.rsplit("_l", 1)[1])
            if layer_id == layer:
                matrices.append(record["block_mass"] / np.maximum(record["condition_mass"][:, None], 1e-12))
        mean = np.mean(matrices, axis=0)
        image = ax.imshow(mean, aspect="auto", origin="upper", interpolation="nearest",
                          norm=LogNorm(vmin=1e-6, vmax=max(1e-3, float(np.max(mean)))), cmap="viridis")
        ax.set_title(f"L{layer}; mean over 6 cases")
        ax.set_xlabel("Conditioning block")
        ax.set_ylabel("Query index (64×64 raster)")
    cax = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75, label="Condition-normalized block mass")
    cax.set_ticks([1e-6, 1e-5, 1e-4, 1e-3])
    cax.ax.set_yticklabels(["0.000001", "0.00001", "0.0001", "0.001"])
    save(fig, "B04_query_wise_block_demand", axes, exclude_axes=[cax.ax])


def b05(raw: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4), constrained_layout=True)
    image = None
    for row, budget in enumerate(("B50", "B75")):
        for layer in range(4):
            matrices = [record[f"group_overlap_{budget}"] for case, record in raw.items()
                        if int(case.rsplit("_l", 1)[1]) == layer]
            ax = axes[row, layer]
            image = ax.imshow(np.mean(matrices, axis=0), vmin=0, vmax=1, origin="upper", cmap="viridis", interpolation="nearest")
            ax.set_title(f"{budget} · L{layer}")
            ax.set_xlabel("Query group")
            ax.set_ylabel("Query group")
            ax.set_xticks([0, 31, 63])
            ax.set_yticks([0, 31, 63])
    cax = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.7, label="Top-K set overlap")
    save(fig, "B05_query_group_overlap_matrix", axes, exclude_axes=[cax.ax])


def b06(raw: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.5))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.12, wspace=0.32, hspace=0.62)
    for row, budget in enumerate(("B50", "B75")):
        for layer in range(4):
            records = [record for case, record in raw.items() if int(case.rsplit("_l", 1)[1]) == layer]
            x = np.concatenate([record[f"delta_{budget}"] for record in records])
            y = np.concatenate([record[f"value_difference_{budget}"] for record in records])
            ax = axes[row, layer]
            ax.hexbin(x, y, gridsize=45, bins="log", mincnt=1, cmap="viridis", rasterized=True)
            ax.set_title(f"{budget} · L{layer}")
            ax.set_xlabel("Dropped full-softmax mass δ")
            if layer == 0:
                ax.set_ylabel("Value difference L2 norm")
            else:
                ax.tick_params(axis="y", labelleft=False)
    note = "All 24,576 queries per layer-budget panel; hexbin color is log query count. Six frozen cases per layer, one video."
    save(fig, "B06_mass_loss_value_difference", axes, note=note)


def b07(errors: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), constrained_layout=True)
    for budget, color in BUDGET_COLORS.items():
        subset = errors[errors.budget_name == budget]
        if not (subset.identity_max_absolute_error > 0).all():
            raise RuntimeError("Log-scale identity errors must be strictly positive")
        layer_mean_range(axes[0, 0], subset, "mass_loss_mean", color, budget)
        layer_mean_range(axes[0, 1], subset, "value_difference_mean", color, budget)
        layer_mean_range(axes[1, 0], subset, "actual_error_pre_mean", color, f"{budget} actual")
        grouped = subset.groupby("layer").identity_product_mean.mean()
        axes[1, 0].plot(np.arange(4), grouped.reindex(np.arange(4)), ls="--", lw=1.1, color=color)
        layer_mean_range(axes[1, 1], subset, "identity_max_absolute_error", color, budget)
    axes[0, 0].set_ylabel("Mean dropped mass δ")
    axes[0, 1].set_ylabel("Mean value difference")
    axes[1, 0].set_ylabel("Mean output error")
    axes[1, 0].plot([], [], color="#555555", ls="--", label="Identity: δ × value difference")
    axes[1, 1].set_ylabel("Max |actual − δD|")
    axes[1, 1].set_yscale("log")
    plain_log_ticks(axes[1, 1].yaxis)
    for ax in axes.ravel():
        ax.set_xlabel("Memory Attention layer")
    axes[0, 0].legend()
    axes[1, 0].legend(ncol=2, fontsize=5.5)
    save(fig, "B07_attention_error_decomposition", axes)


def b08(errors: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), constrained_layout=True)
    for budget, color in BUDGET_COLORS.items():
        subset = errors[errors.budget_name == budget]
        layer_mean_range(axes[0, 0], subset, "global_relative_l2_pre_projection", color, budget)
        layer_mean_range(axes[0, 1], subset, "global_relative_l2_post_projection", color, budget)
        layer_mean_range(axes[1, 0], subset, "original_norm_pre_mean", color, budget)
        layer_mean_range(axes[1, 1], subset, "projection_error_amplification", color, f"{budget} measured")
    spectral = errors.groupby("layer").projection_operator_spectral_norm.mean()
    axes[1, 1].plot(np.arange(4), spectral.reindex(np.arange(4)), color="#222222", marker="s", markersize=3, lw=1.1, label="Operator spectral norm")
    axes[0, 0].set_ylabel("Pre-projection Relative L2")
    axes[0, 1].set_ylabel("Post-projection Relative L2")
    axes[1, 0].set_ylabel("Mean original pre-projection norm")
    axes[1, 1].set_ylabel("Error norm amplification")
    for ax in axes.ravel():
        ax.set_xlabel("Memory Attention layer")
    axes[0, 0].legend()
    axes[1, 1].legend(fontsize=5.5)
    save(fig, "B08_projection_error_comparison", axes)


def b09(spectra: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), constrained_layout=True)
    for ax, feature in zip(axes, ("Q", "K", "V")):
        for layer, color in enumerate(LAYER_COLORS):
            subset = spectra[(spectra.feature == feature) & (spectra.layer == layer)]
            pivot = subset.pivot(index="singular_index", columns="case", values="singular_value")
            x = pivot.index.to_numpy()
            ax.semilogy(x, pivot.mean(axis=1), color=color, lw=1.2, label=f"L{layer}")
            ax.fill_between(x, pivot.min(axis=1).to_numpy(), pivot.max(axis=1).to_numpy(), color=color, alpha=0.12, lw=0)
        ax.set_title(feature)
        ax.set_xlabel("Singular index")
        ax.set_ylabel("Singular value")
        ax.set_xlim(1, 256)
        plain_log_ticks(ax.yaxis)
    axes[0].legend(ncol=2)
    save(fig, "B09_qkv_singular_value_spectra", axes)


def b10(raw: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4), constrained_layout=True)
    image = None
    for row, budget in enumerate(("B50", "B75")):
        for layer in range(4):
            frequency = np.zeros((64, 64), dtype=np.float64)
            records = [(case, record) for case, record in raw.items() if int(case.rsplit("_l", 1)[1]) == layer]
            for _, record in records:
                error = record[f"actual_error_{budget}"]
                count = max(1, int(np.ceil(0.01 * len(error))))
                worst = np.argsort(-error, kind="stable")[:count]
                np.add.at(frequency.ravel(), worst, 1)
            ax = axes[row, layer]
            image = ax.imshow(frequency, vmin=0, vmax=6, cmap="magma", origin="upper", interpolation="nearest")
            ax.set_title(f"{budget} · L{layer}")
            ax.set_xlabel("Query x")
            ax.set_ylabel("Query y")
            ax.set_xticks([0, 31, 63])
            ax.set_yticks([0, 31, 63])
    cax = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.7, label="Cases in worst 1% (0–6)")
    note = "Frequency of each query in the worst 1% by pre-projection error; all 6 cases per layer, no single-case selection."
    save(fig, "B10_worst_query_spatial_distribution", axes, note=note, exclude_axes=[cax.ax])


def strict_tables(source, entropy, overlap, errors, features, manifest) -> None:
    cond = source[source.source == "conditioning"].copy()
    cond.groupby("layer").mass_mean.agg(["min", "mean", "max"]).to_csv(DATA / "strict_conditioning_mass_by_layer.csv")
    errors.groupby(["budget_name", "layer"])[
        ["mass_loss_mean", "value_difference_mean", "actual_error_pre_mean", "original_norm_pre_mean",
         "global_relative_l2_pre_projection", "global_relative_l2_post_projection", "projection_error_amplification"]
    ].mean().to_csv(DATA / "strict_error_factors_by_layer.csv")
    overlap.groupby(["budget_name", "layer"])[
        ["query_overlap_mean", "near_overlap_mean", "far_overlap_mean", "shared_mass_loss_mean",
         "independent_mass_loss_mean", "group_union_ratio"]
    ].mean().to_csv(DATA / "strict_query_heterogeneity_by_layer.csv")
    entropy[entropy.scope.isin(["query_block", "global_block"])].groupby(["scope", "layer"])[
        ["normalized_entropy_mean", "effective_count_mean"]
    ].mean().to_csv(DATA / "strict_entropy_by_layer.csv")
    features.groupby(["feature", "layer"])[
        ["effective_rank_entropy_singular_values", "energy_r16", "energy_r32", "energy_r64", "energy_r128"]
    ].mean().to_csv(DATA / "strict_feature_compressibility.csv")
    checks = {
        "case_count": int(len(manifest)),
        "full_reference_bitwise_cases": int(manifest.frozen_full_output_bitwise.sum()),
        "source_mass_sum_max_absolute_error": float(manifest.source_mass_sum_max_absolute_error.max()),
        "identity_max_absolute_error": float(errors.identity_max_absolute_error.max()),
        "projection_bound_violations": int((~errors.projection_amplification_within_operator_bound).sum()),
        "zero_delta_queries": int(errors.zero_delta_query_count.sum()),
        "zero_pre_projection_denominators": int(errors.zero_original_pre_norm_count.sum()),
        "zero_post_projection_denominators": int(errors.zero_original_post_norm_count.sum()),
        "all_case_conditioning_L0_above_L1_L2_L3": bool(
            cond[cond.layer == 0].mass_mean.min() > cond[cond.layer != 0].mass_mean.max()
        ),
        "scope": "One video; no cross-video significance, causal generalization, quality gate or speedup claim.",
        "phase_d": "NOT EXECUTED / NOT AUTHORIZED",
    }
    (DATA / "strict_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


def main() -> None:
    source = pd.read_csv(DATA / "memory_source_mass.csv")
    entropy = pd.read_csv(DATA / "entropy_summary.csv")
    curves = pd.read_csv(DATA / "block_topk_curves.csv")
    overlap = pd.read_csv(DATA / "query_overlap.csv")
    errors = pd.read_csv(DATA / "error_decomposition.csv")
    features = pd.read_csv(DATA / "feature_summary.csv")
    spectra = pd.read_csv(DATA / "feature_singular_values.csv")
    manifest = pd.read_csv(DATA / "case_manifest.csv")
    strict_tables(source, entropy, overlap, errors, features, manifest)
    raw = load_raw()
    if len(raw) != 24:
        raise RuntimeError(f"Expected 24 raw case files, got {len(raw)}")
    for function, args in (
        (b01, (source,)), (b02, (entropy,)), (b03, (curves,)),
        (b04, (raw,)), (b05, (raw,)), (b06, (raw,)),
        (b07, (errors,)), (b08, (errors,)), (b09, (spectra,)), (b10, (raw,)),
    ):
        print(f"FIGURE {function.__name__.upper()}", flush=True)
        function(*args)
    print("Phase B strict analysis and figures complete", flush=True)


if __name__ == "__main__":
    main()
