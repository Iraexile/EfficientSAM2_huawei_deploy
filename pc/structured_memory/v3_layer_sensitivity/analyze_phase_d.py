"""Strict Phase D analysis and D01-D08 figures from executed runs only."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize

HERE = Path(__file__).resolve().parent
DATA = HERE / "results" / "closed_loop"
RAW = DATA / "raw"
FIG = HERE / "figures"
QA = FIG / "qa"
FIG.mkdir(exist_ok=True)
QA.mkdir(exist_ok=True)
HIST = HERE.parent / "v3_selector" / "results" / "quality"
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
RUNS = ["D0_E0", "D1_Uniform_B75", "D2_Uniform_B62_5", "D3_Protect_L0"]
CANDIDATES = RUNS[1:]
LABELS = {
    "D0_E0": "E0 B100", "D1_Uniform_B75": "Uniform B75",
    "D2_Uniform_B62_5": "Uniform B62.5", "D3_Protect_L0": "Protect L0",
    "HIST_B50": "Historical Uniform B50",
}
COLORS = {
    "D0_E0": "#333333", "D1_Uniform_B75": "#4C956C",
    "D2_Uniform_B62_5": "#315C8C", "D3_Protect_L0": "#D17A22", "HIST_B50": "#8A8A8A",
}
NOTE = "Top-K O1, one 18-frame video; mask metrics are E0 agreement, not ground-truth accuracy; no profiling."


def default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=default), encoding="utf-8")


def panel_labels(axes) -> None:
    for index, ax in enumerate(np.asarray(axes).ravel()):
        ax.annotate(
            chr(ord("a") + index), xy=(0, 1), xycoords="axes fraction",
            xytext=(-14, 5), textcoords="offset points", fontsize=8,
            fontweight="bold", ha="left", va="bottom", annotation_clip=False,
        )


def save(fig, stem: str, axes, note: str = NOTE, exclude_axes=None) -> None:
    layout = fig.get_layout_engine()
    if note and layout is not None:
        layout.set(rect=(0.0, 0.065, 1.0, 0.96))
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
    svg = FIG / f"{stem}.svg"
    fig.savefig(svg, bbox_inches="tight")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    fig.savefig(FIG / f"{stem}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def load_data():
    frames = pd.read_csv(DATA / "per_frame_quality.csv")
    layers = pd.read_csv(DATA / "layer_metrics.csv")
    feedback = pd.read_csv(DATA / "feedback_metrics.csv")
    summary = pd.read_csv(DATA / "closed_loop_summary.csv")
    compute = pd.read_csv(DATA / "compute_metrics.csv")
    dynamics = pd.read_csv(DATA / "selection_dynamics.csv")
    validation = json.loads((DATA / "validation.json").read_text(encoding="utf-8"))
    return frames, layers, feedback, summary, compute, dynamics, validation


def strict_analysis(frames, layers, feedback, summary, compute, dynamics, validation):
    if validation["status"] != "PASS":
        raise RuntimeError("Phase D execution gate did not pass")
    expected = (len(frames) == 72 and len(layers) == 176 and len(compute) == 44 and len(summary) == 4)
    if not expected:
        raise RuntimeError(f"Unexpected table sizes: frames={len(frames)} layers={len(layers)} compute={len(compute)} summary={len(summary)}")
    historical_frames = pd.read_csv(HIST / "per_frame_quality.csv")
    historical_summary = pd.read_csv(HIST / "closed_loop_summary.csv")
    hist_frames = historical_frames[historical_frames.run_id == "topk_O1_B50"].copy()
    hist_summary = historical_summary[historical_summary.run_id == "topk_O1_B50"].copy()
    if len(hist_frames) != 18 or len(hist_summary) != 1:
        raise RuntimeError("Historical B50 auxiliary reference is incomplete")
    hist_frames.to_csv(DATA / "strict_d_historical_b50_per_frame.csv", index=False)
    hist_summary.to_csv(DATA / "strict_d_historical_b50_summary.csv", index=False)

    d2 = frames[frames.run_id == RUNS[2]].set_index("frame_id")
    d3 = frames[frames.run_id == RUNS[3]].set_index("frame_id")
    active = list(range(7, 18))
    pair = pd.DataFrame({"frame_id": active})
    for column in ["iou", "mask_logits_relative_l2", "memory_encoder_relative_l2", "memory_attention_relative_l2"]:
        pair[f"d3_minus_d2_{column}"] = [float(d3.loc[f, column] - d2.loc[f, column]) for f in active]
    fifo_rows = []
    for run_id in (RUNS[2], RUNS[3]):
        rows = feedback[(feedback.run_id == run_id) & (feedback.frame_id >= 7)]
        means = rows.groupby("frame_id").fifo_mask_jaccard.mean()
        fifo_rows.append(means)
    pair["d3_minus_d2_fifo_drift"] = [
        float((1 - fifo_rows[1].loc[f]) - (1 - fifo_rows[0].loc[f])) for f in active
    ]
    l2_ca = layers[layers.run_id == RUNS[2]].set_index(["frame_id", "layer_id"])
    l3_ca = layers[layers.run_id == RUNS[3]].set_index(["frame_id", "layer_id"])
    for layer in range(4):
        pair[f"d3_minus_d2_L{layer}_overall_ca_relative_l2"] = [
            float(l3_ca.loc[(f, layer), "overall_ca_relative_l2"] - l2_ca.loc[(f, layer), "overall_ca_relative_l2"])
            for f in active
        ]
    pair.to_csv(DATA / "strict_d_pairwise_d3_minus_d2.csv", index=False)
    s2 = summary[summary.run_id == RUNS[2]].iloc[0]
    s3 = summary[summary.run_id == RUNS[3]].iloc[0]
    best = pair.loc[pair.d3_minus_d2_iou.idxmax()]
    worst = pair.loc[pair.d3_minus_d2_iou.idxmin()]
    paired = {
        "comparison": "D3 Protect-L0 minus D2 Uniform-B62.5, matched by frame",
        "mean_iou_difference": float(s3.selector_interval_mean_iou - s2.selector_interval_mean_iou),
        "mean_paired_iou_difference": float(pair.d3_minus_d2_iou.mean()),
        "min_iou_difference": float(s3.selector_interval_min_iou - s2.selector_interval_min_iou),
        "d3_better_frame_count": int((pair.d3_minus_d2_iou > 0).sum()),
        "d3_worse_frame_count": int((pair.d3_minus_d2_iou < 0).sum()),
        "d3_equal_frame_count": int((pair.d3_minus_d2_iou == 0).sum()),
        "maximum_improvement_frame": int(best.frame_id),
        "maximum_improvement_iou": float(best.d3_minus_d2_iou),
        "maximum_degradation_frame": int(worst.frame_id),
        "maximum_degradation_iou": float(worst.d3_minus_d2_iou),
        "mean_logits_relative_l2_difference": float(pair.d3_minus_d2_mask_logits_relative_l2.mean()),
        "mean_memory_encoder_relative_l2_difference": float(pair.d3_minus_d2_memory_encoder_relative_l2.mean()),
        "mean_memory_attention_relative_l2_difference": float(pair.d3_minus_d2_memory_attention_relative_l2.mean()),
        "mean_fifo_drift_difference": float(pair.d3_minus_d2_fifo_drift.mean()),
        "d2_quality_gate_pass": bool(s2.quality_gate_pass),
        "d3_quality_gate_pass": bool(s3.quality_gate_pass),
        "scope": "Descriptive paired comparison in one video; 11 frames are not 11 independent videos.",
    }
    dump(DATA / "paired_comparison.json", paired)

    frames.to_csv(DATA / "strict_d_per_frame_quality.csv", index=False)
    layers.to_csv(DATA / "strict_d_layer_metrics.csv", index=False)
    feedback.to_csv(DATA / "strict_d_feedback_metrics.csv", index=False)
    compute.to_csv(DATA / "strict_d_compute_metrics.csv", index=False)
    dynamics.to_csv(DATA / "strict_d_selection_dynamics.csv", index=False)
    summary.to_csv(DATA / "strict_d_closed_loop_summary.csv", index=False)
    d3_l0 = layers[(layers.run_id == RUNS[3]) & (layers.layer_id == 0)]
    d2d3_compute = compute[compute.run_id.isin([RUNS[2], RUNS[3]])]
    checks = {
        "status": "PASS", "execution_validation_status": validation["status"],
        "candidate_runs": CANDIDATES, "candidate_count": 3,
        "per_frame_row_count": len(frames), "layer_row_count": len(layers),
        "compute_row_count": len(compute), "paired_frame_count": len(pair),
        "d2_d3_condition_tokens_10240_every_frame": bool((d2d3_compute.condition_tokens == 10240).all()),
        "d3_l0_original_path_no_probe": bool((d3_l0.original_path == True).all() and (d3_l0.oracle_full_attention_probes == 0).all()),
        "d3_l0_local_compression_error_zero": bool((d3_l0.local_ca_relative_l2 == 0).all()),
        "d3_l0_overall_drift_nonzero_frames": int((d3_l0.overall_ca_relative_l2 > 0).sum()),
        "d3_l0_overall_drift_max": float(d3_l0.overall_ca_relative_l2.max()),
        "d2_d3_main_nk_sum_equal_every_frame": bool(np.array_equal(
            compute[compute.run_id == RUNS[2]].actual_nk_sum.to_numpy(),
            compute[compute.run_id == RUNS[3]].actual_nk_sum.to_numpy(),
        )),
        "d2_d3_total_flops_including_probe_equal_every_frame": bool(np.array_equal(
            compute[compute.run_id == RUNS[2]].total_qk_pv_flops_including_probe.to_numpy(),
            compute[compute.run_id == RUNS[3]].total_qk_pv_flops_including_probe.to_numpy(),
        )),
        "oracle_quality_reference_obtained": bool(summary[summary.run_id.isin(CANDIDATES)].quality_gate_pass.any()),
        "quality_gate": "mean IoU>=0.98; min IoU>=0.90; no >=2-frame new target loss",
        "quality_metrics": "E0 agreement, no ground truth",
        "c4": "NOT RUN", "profiling_or_speedup": "NOT RUN / NO CONCLUSION",
    }
    dump(DATA / "strict_d_validation.json", checks)
    dump(DATA / "analysis_metadata.json", {
        "status": "PASS", "source": "Executed D0 control and D1/D2/D3 closed loops; historical B50 is auxiliary only",
        "paired_comparison": paired, "figure_count": 8,
        "full_budget_mass_note": validation["full_budget_mass_contract"],
        "flops_contract": validation["flops_contract"],
    })
    return pair, paired, checks


def d01(frames, summary):
    hist_frames = pd.read_csv(DATA / "strict_d_historical_b50_per_frame.csv")
    hist_summary = pd.read_csv(DATA / "strict_d_historical_b50_summary.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for run_id in CANDIDATES:
        rows = frames[(frames.run_id == run_id) & (frames.frame_id >= 7)]
        axes[0].plot(rows.frame_id, rows.iou, marker="o", ms=2.8, lw=1.3, color=COLORS[run_id], label=LABELS[run_id])
    axes[0].plot(hist_frames.frame_id, hist_frames.iou, ls="--", lw=1.1, color=COLORS["HIST_B50"], label=LABELS["HIST_B50"])
    axes[0].axhline(1.0, color=COLORS["D0_E0"], lw=1.0, label=LABELS["D0_E0"])
    axes[0].axhline(0.98, color="#666666", ls=":", lw=0.8)
    axes[0].axhline(0.90, color="#888888", ls="-.", lw=0.8)
    axes[0].set(xlabel="Video frame", ylabel="Mask IoU versus E0", xticks=[7, 10, 14, 17], ylim=(0.65, 1.02))
    axes[0].grid(axis="y", alpha=0.18)
    axes[0].legend(ncol=2, loc="lower left")
    x = np.arange(len(CANDIDATES) + 1)
    means = [summary[summary.run_id == r].iloc[0].selector_interval_mean_iou for r in CANDIDATES]
    mins = [summary[summary.run_id == r].iloc[0].selector_interval_min_iou for r in CANDIDATES]
    means.append(hist_summary.selector_interval_mean_iou)
    mins.append(hist_summary.selector_interval_min_iou)
    axes[1].scatter(x - 0.06, means, marker="o", s=28, color="#315C8C", label="Mean")
    axes[1].scatter(x + 0.06, mins, marker="s", s=24, color="#D17A22", label="Minimum")
    axes[1].axhline(0.98, color="#666666", ls=":", lw=0.8)
    axes[1].axhline(0.90, color="#888888", ls="-.", lw=0.8)
    axes[1].set_xticks(x, ["B75", "B62.5", "Protect\nL0", "Historical\nB50"])
    axes[1].set(ylabel="F7–F17 summary IoU", ylim=(0.65, 1.02))
    axes[1].grid(axis="y", alpha=0.18)
    axes[1].legend(loc="center", bbox_to_anchor=(0.5, 0.35), ncol=2)
    save(fig, "D01_closed_loop_iou_curves", axes)


def d02(summary):
    hist = pd.read_csv(DATA / "strict_d_historical_b50_summary.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    points = [(100.0, 1.0, 1.0, "D0_E0")]
    for run_id, budget in zip(CANDIDATES, [75.0, 62.5, 62.5]):
        row = summary[summary.run_id == run_id].iloc[0]
        points.append((budget, row.selector_interval_mean_iou, row.selector_interval_min_iou, run_id))
    points.append((50.0, hist.selector_interval_mean_iou, hist.selector_interval_min_iou, "HIST_B50"))
    for budget, mean, minimum, run_id in points:
        ax.scatter([budget], [mean], marker="o", s=42, color=COLORS[run_id], label=f"{LABELS[run_id]} mean")
        ax.scatter([budget], [minimum], marker="s", s=32, color=COLORS[run_id], alpha=0.65)
    ax.axhline(0.98, color="#666666", ls=":", lw=0.8)
    ax.axhline(0.90, color="#888888", ls="-.", lw=0.8)
    ax.set(xlabel="Mean condition-token budget (% of E0)", ylabel="F7–F17 IoU versus E0", xticks=[50, 62.5, 75, 100], ylim=(0.65, 1.02))
    ax.grid(alpha=0.18)
    ax.legend(fontsize=5.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "D02_condition_compression_quality", np.asarray([ax]), note=NOTE + " Circles=mean; squares=minimum; executed points only, no interpolation.")


def d03(pair):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)
    specs = [
        ("d3_minus_d2_iou", "Δ Mask IoU", "Higher favors Protect L0"),
        ("d3_minus_d2_mask_logits_relative_l2", "Δ Mask Logits Relative L2", "Lower favors Protect L0"),
        ("d3_minus_d2_memory_encoder_relative_l2", "Δ Memory Encoder Relative L2", "Lower favors Protect L0"),
        ("d3_minus_d2_fifo_drift", "Δ FIFO drift (1 − Jaccard)", "Lower favors Protect L0"),
    ]
    for ax, (column, ylabel, title) in zip(axes.ravel(), specs):
        values = pair[column].to_numpy()
        colors = ["#315C8C" if value >= 0 else "#D17A22" for value in values]
        ax.bar(pair.frame_id, values, color=colors, width=0.75)
        ax.axhline(0, color="#444444", lw=0.7)
        ax.set(xlabel="Video frame", ylabel=ylabel, title=title, xticks=[7, 10, 14, 17])
        ax.grid(axis="y", alpha=0.16)
    save(fig, "D03_equal_budget_pairwise_differences", axes, note=NOTE + " Δ=D3 Protect L0−D2 Uniform B62.5; matched-frame descriptive comparison.")


def d04(layers):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), constrained_layout=True)
    matrices = {}
    for row_index, metric in enumerate(["local_ca_relative_l2", "overall_ca_relative_l2"]):
        for col_index, run_id in enumerate(CANDIDATES):
            rows = layers[layers.run_id == run_id]
            matrix = rows.pivot(index="frame_id", columns="layer_id", values=metric).loc[list(range(7, 18)), list(range(4))].to_numpy()
            matrices[(row_index, col_index)] = matrix
    positive = np.concatenate([m[m > 0] for m in matrices.values()])
    norm = LogNorm(vmin=max(1e-5, float(positive.min())), vmax=float(positive.max()))
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("#E7E7E7")
    image = None
    for (row, col), matrix in matrices.items():
        ax = axes[row, col]
        image = ax.imshow(np.ma.masked_where(matrix <= 0, matrix), norm=norm, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(4), [f"L{i}" for i in range(4)])
        ax.set_yticks(range(11), list(range(7, 18)))
        if row == 0:
            ax.set_title(LABELS[CANDIDATES[col]])
        if col == 0:
            ax.set_ylabel("Video frame")
        ax.set_xlabel("Layer")
    axes[0, 0].text(-0.42, 0.5, "Local O1 error", transform=axes[0, 0].transAxes, rotation=90, rotation_mode="anchor", va="center", fontsize=7)
    axes[1, 0].text(-0.42, 0.5, "Overall drift vs E0", transform=axes[1, 0].transAxes, rotation=90, rotation_mode="anchor", va="center", fontsize=7)
    cax = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="Cross-Attention Relative L2 (log scale)")
    cax.ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda value, _: f"{value:.0e}"))
    cax.ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    save(fig, "D04_layer_attention_error_heatmaps", axes, note=NOTE + " Grey=exact zero; uncut D3 L0 local error is zero, while overall drift is measured against E0.", exclude_axes=[cax.ax])


def d05(layers):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    for layer, ax in enumerate(axes.ravel()):
        for run_id in CANDIDATES:
            rows = layers[(layers.run_id == run_id) & (layers.layer_id == layer)].sort_values("frame_id")
            ax.plot(rows.frame_id, rows.excluded_global_mass, marker="o", ms=2.5, lw=1.2, color=COLORS[run_id], label=LABELS[run_id])
            ax.plot(rows.frame_id, rows.query_mass_loss_p90, ls="--", lw=0.8, color=COLORS[run_id], alpha=0.75)
        ax.set(title=f"L{layer}", xlabel="Video frame", ylabel="Condition Attention Mass Loss", xticks=[7, 10, 14, 17])
        ax.grid(axis="y", alpha=0.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=5.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "D05_layer_condition_mass_loss", axes, note=NOTE + " Solid=global mean excluded mass; dashed=per-query P90 mass loss.")


def d06(frames, feedback):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), constrained_layout=True)
    for run_id in CANDIDATES:
        rows = frames[(frames.run_id == run_id) & (frames.frame_id >= 7)]
        axes[0].plot(rows.frame_id, rows.memory_encoder_relative_l2, marker="o", ms=2.5, lw=1.2, color=COLORS[run_id], label=LABELS[run_id])
        for index, kind in enumerate(["generated_fifo", "consumed_fifo"], start=1):
            subset = feedback[(feedback.run_id == run_id) & (feedback.feedback_type == kind) & (feedback.frame_id >= 7)]
            means = subset.groupby("frame_id").fifo_mask_jaccard.mean()
            axes[index].plot(means.index, means.values, marker="o", ms=2.5, lw=1.2, color=COLORS[run_id])
    axes[0].set_ylabel("Memory Encoder Relative L2")
    axes[1].set_ylabel("Generated FIFO Mask Jaccard")
    axes[2].set_ylabel("Consumed FIFO Mask Jaccard")
    for ax in axes:
        ax.set(xlabel="Video frame", xticks=[7, 10, 14, 17])
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(fontsize=5.5, loc="best")
    save(fig, "D06_memory_fifo_feedback_drift", axes)


def selection_image(block_ids_by_layer):
    selected = np.zeros((33, 33), dtype=np.float32)
    selected[:] = 0.15
    for layer in range(4):
        block_map = np.zeros(256, dtype=np.float32)
        block_ids = np.asarray(block_ids_by_layer[layer], dtype=np.int64)
        block_map[block_ids] = 1.0
        block_map = block_map.reshape(16, 16)
        row, col = divmod(layer, 2)
        r, c = row * 17, col * 17
        selected[r:r + 16, c:c + 16] = block_map
        if col == 0:
            selected[r:r + 16, c + 16] = np.nan
        if row == 0:
            selected[r + 16, c:c + 16] = np.nan
    return selected


def d07(frames):
    events = {run_id: json.loads((DATA / f"selection_events_{run_id}.json").read_text(encoding="utf-8")) for run_id in RUNS}
    raw = {run_id: np.load(RAW / f"{run_id}.npz") for run_id in RUNS}
    maxabs = max(float(np.abs(raw[r]["logits"][f]).max()) for r in RUNS for f in (7, 14))
    norm = Normalize(vmin=-maxabs, vmax=maxabs)
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.4), constrained_layout=True)
    image = None
    for frame_index, frame in enumerate((7, 14)):
        logit_row, selection_row = frame_index * 2, frame_index * 2 + 1
        for col, run_id in enumerate(RUNS):
            ax = axes[logit_row, col]
            logits = raw[run_id]["logits"][frame]
            mask = raw[run_id]["masks"][frame]
            reference = raw[RUNS[0]]["masks"][frame]
            image = ax.imshow(logits, cmap="RdBu_r", norm=norm, interpolation="nearest")
            if np.any(reference) and not np.all(reference):
                ax.contour(reference.astype(float), levels=[0.5], colors=["black"], linewidths=0.55)
            if run_id != RUNS[0] and np.any(mask) and not np.all(mask):
                ax.contour(mask.astype(float), levels=[0.5], colors=["#00D8D8"], linewidths=0.55)
            iou = frames[(frames.run_id == run_id) & (frames.frame_id == frame)].iloc[0].iou
            ax.set_title(f"{LABELS[run_id]}\nIoU={iou:.4f}", fontsize=6)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"F{frame} logits + mask")
            selection_ax = axes[selection_row, col]
            run_events = [e for e in events[run_id] if e["frame"] == frame]
            by_layer = {e["layer"]: e["block_ids"] for e in run_events}
            selection_ax.imshow(selection_image(by_layer), cmap=mpl.colors.ListedColormap(["#D9D9D9", "#315C8C"]), vmin=0.15, vmax=1.0, interpolation="nearest")
            for layer in range(4):
                row, col2 = divmod(layer, 2)
                selection_ax.text(col2 * 17 + 1, row * 17 + 3, f"L{layer}", color="#222222", fontsize=5.5, ha="left", va="top")
            selection_ax.set_xticks([]); selection_ax.set_yticks([])
            if col == 0:
                selection_ax.set_ylabel(f"F{frame} selected blocks")
    cax = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.55, label="Mask logit (common symmetric scale)")
    for handle in raw.values():
        handle.close()
    save(fig, "D07_f7_f14_masks_logits_selections", axes, note=NOTE + " Black=E0 mask contour; cyan=candidate contour; blue=selected 4×4 block.", exclude_axes=[cax.ax])


def d08(compute):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), constrained_layout=True)
    for run_id in RUNS:
        rows = compute[compute.run_id == run_id].sort_values("frame_id")
        axes[0].plot(rows.frame_id, rows.actual_nk_sum, marker="o", ms=2.3, lw=1.15, color=COLORS[run_id], label=LABELS[run_id])
        axes[1].plot(rows.frame_id, rows.main_qk_pv_flops / 1e9, marker="o", ms=2.3, lw=1.15, color=COLORS[run_id])
        axes[2].plot(rows.frame_id, rows.total_qk_pv_flops_including_probe / 1e9, marker="o", ms=2.3, lw=1.15, color=COLORS[run_id])
    axes[0].set_ylabel("Sum of actual Nk across layers")
    axes[1].set_ylabel("Main compact QK+PV (GFLOP)")
    axes[2].set_ylabel("Main + O1 probe QK+PV (GFLOP)")
    for ax in axes:
        ax.set(xlabel="Video frame", xticks=[7, 10, 14, 17])
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(fontsize=5.5, loc="best")
    save(fig, "D08_actual_nk_theoretical_flops", axes, note=NOTE + " D2/D3 condition tokens=10240 per frame; full Nk and probe-inclusive FLOPs are reported separately.")


def write_analysis_documents(summary, layers, pair, paired, checks):
    candidates = summary[summary.run_id.isin(CANDIDATES)].copy()
    lines = [
        "# Phase D strict analysis", "", "所有 Mask 指标均为相对 E0 的一致性，不是 GT 准确率；仅一个视频，不进行独立视频显著性包装。", "",
        "| 配置 | Mean IoU | Median IoU | Min IoU | P10 IoU | Mean Dice | Mean Boundary F1 | Mean Logits Rel. L2 | 质量门槛 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in candidates.iterrows():
        lines.append(f"| {LABELS[row.run_id]} | {row.selector_interval_mean_iou:.6f} | {row.selector_interval_median_iou:.6f} | {row.selector_interval_min_iou:.6f} | {row.selector_interval_p10_iou:.6f} | {row.selector_interval_mean_dice:.6f} | {row.selector_interval_mean_boundary_f1_tolerance2px:.6f} | {row.selector_interval_mean_logits_relative_l2:.6f} | {'PASS' if row.quality_gate_pass else 'FAIL'} |")
    lines += ["", "## D3−D2 等预算配对", "", f"- Mean IoU 差：{paired['mean_iou_difference']:+.6f}；Min IoU 差：{paired['min_iou_difference']:+.6f}。",
              f"- D3 优于 D2：{paired['d3_better_frame_count']}/11 帧；最大改善 F{paired['maximum_improvement_frame']}（{paired['maximum_improvement_iou']:+.6f}）；最大退化 F{paired['maximum_degradation_frame']}（{paired['maximum_degradation_iou']:+.6f}）。",
              f"- Logits Relative L2 配对均值差：{paired['mean_logits_relative_l2_difference']:+.6f}；Memory Encoder 差：{paired['mean_memory_encoder_relative_l2_difference']:+.6f}；FIFO drift 差：{paired['mean_fifo_drift_difference']:+.6f}。",
              "", "## 计算量边界", "", "D2/D3 每帧跨层条件 Token 均为 10240；实际 Nk、主路径 QK/PV 与 O1 probe QK/PV 分列于 `strict_d_compute_metrics.csv`。预算 256 的层直接执行原始路径，不做额外 probe。", "",
              "O1 是候选自身当前状态的完整 Attention Oracle，因此任何通过质量门槛的配置都不是低成本 Selector 或加速证明。", ""]
    (DATA / "analysis-report.md").write_text("\n".join(lines), encoding="utf-8")
    stats = ["# Phase D statistics appendix", "", "- 观察单位：同一 bedroom18 视频的 F7–F17；D2/D3 采用逐帧配对描述。", "- 汇总：Mean、Median、Min、线性分位数 P10；Boundary F1 容差 2 px。", "- 持续目标丢失：新增空 Mask 连续至少 2 帧；恢复 episode 使用 IoU≥0.98 阈值。", "- 不计算跨视频 p 值或置信区间，不把 11 帧当作独立视频样本。", "- 局部误差：候选自身完整 Attention 为参考；整体漂移：E0 同帧同层输出为参考。", "- 256 预算层：无额外 probe，局部裁剪误差和 Mass Loss 按定义为零，完整条件 Mass 不另测；相对 E0 漂移仍实测。", "- FLOPs：NQ=4096、D=256，QK=2·NQ·Nk·D，PV=2·NQ·Nk·D；主路径和 probe 分开报告。", "- 无 GT、无 Profiling、无加速结论。", ""]
    (DATA / "stats-appendix.md").write_text("\n".join(stats), encoding="utf-8")
    catalog = ["# Phase D figure catalog", "", "1. D01：三条候选逐帧 IoU，含 E0 与历史 B50。", "2. D02：条件帧预算与实际闭环质量，只有已执行点。", "3. D03：D2/D3 等预算逐帧配对差。", "4. D04：四层局部与整体 Cross-Attention 误差热图。", "5. D05：各层条件 Mass Loss 曲线。", "6. D06：Memory Encoder 与 FIFO 反馈漂移。", "7. D07：F7/F14 Mask、Logits 和真实选择。", "8. D08：实际 Nk 与理论 QK/PV FLOPs。", "", "没有性能或加速曲线。", ""]
    (DATA / "figure-catalog.md").write_text("\n".join(catalog), encoding="utf-8")


def main():
    frames, layers, feedback, summary, compute, dynamics, validation = load_data()
    pair, paired, checks = strict_analysis(frames, layers, feedback, summary, compute, dynamics, validation)
    dump(DATA / "figure_contract.json", {
        "core_conclusion": "Executed layer-aware and uniform budgets can be compared by mask agreement, local error, overall drift, feedback, and actual compute accounting without implying speedup.",
        "evidence_chain": ["D01-D03 quality and equal-budget pairing", "D04-D05 local mechanisms and mass loss", "D06 feedback", "D07 real masks/logits/selections", "D08 Nk/FLOPs boundary"],
        "archetypes": {"D01-D06-D08": "quantitative grid", "D07": "image plate + quant"},
        "backend": "python", "export": "PNG 600 dpi, PDF, SVG, TIFF; 5 pt glyph floor; 1.5 pt alignment gate",
        "statistics": "One video; matched-frame descriptive comparison; no independent-video significance claim",
    })
    write_analysis_documents(summary, layers, pair, paired, checks)
    for function, args in [
        (d01, (frames, summary)), (d02, (summary,)), (d03, (pair,)), (d04, (layers,)),
        (d05, (layers,)), (d06, (frames, feedback)), (d07, (frames,)), (d08, (compute,)),
    ]:
        print(f"FIGURE {function.__name__.upper()}", flush=True)
        function(*args)
    print("Phase D strict analysis and eight figures complete", flush=True)


if __name__ == "__main__":
    main()
