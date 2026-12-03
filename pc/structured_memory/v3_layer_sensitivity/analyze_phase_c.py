"""Strict Phase C tables and C01-C03 scientific figures (Python backend)."""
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
DATA = HERE / "results" / "sensitivity"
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
FRAME_COLORS = {7: "#315C8C", 14: "#D17A22"}
NOTE = "One isolated Top-K O1 B50 intervention per cell; E0 agreement, not ground-truth accuracy; one video."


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
    # Normalize generated path-data whitespace without changing SVG geometry.
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    fig.savefig(FIG / f"{stem}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def layer_output_matrix(metrics: pd.DataFrame, frame: int) -> np.ndarray:
    matrix = np.zeros((4, 5), dtype=np.float64)
    for intervention in range(4):
        subset = metrics[(metrics.frame == frame) & (metrics.intervened_layer == intervention)]
        for observed in range(4):
            value = subset[(subset.observed_layer == observed) & (subset.stage == "layer_output")]
            matrix[intervention, observed] = value.relative_l2.iloc[0]
        final = subset[subset.stage == "memory_attention_output"]
        matrix[intervention, 4] = final.relative_l2.iloc[0]
    return matrix


def c01(metrics: pd.DataFrame) -> None:
    matrices = [layer_output_matrix(metrics, frame) for frame in (7, 14)]
    stacked = np.stack(matrices)
    if not np.isfinite(stacked).all() or (stacked < 0).any():
        raise RuntimeError("Propagation matrix must be finite and non-negative")
    positive = stacked[stacked > 0]
    if not len(positive):
        raise RuntimeError("Log color scale requires strictly positive entries")
    norm = LogNorm(vmin=0.005, vmax=0.25)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("#E7E7E7")
    image = None
    for ax, matrix, frame in zip(axes, matrices, (7, 14)):
        masked = np.ma.masked_where(matrix <= 0, matrix)
        image = ax.imshow(masked, norm=norm, cmap=cmap, origin="upper", interpolation="nearest")
        for row in range(4):
            for column in range(5):
                value = matrix[row, column]
                text_color = "#222222" if value == 0 or norm(value) > 0.55 else "white"
                ax.text(column, row, "0" if value == 0 else f"{value:.3f}",
                        ha="center", va="center", fontsize=5.5, color=text_color)
        ax.set_title(f"F{frame}")
        ax.set_xticks(range(5), ["L0 out", "L1 out", "L2 out", "L3 out", "Memory\nattention"])
        ax.set_yticks(range(4), [f"Only-L{layer}" for layer in range(4)])
        ax.set_xlabel("Observed feature")
        ax.set_ylabel("Intervention")
    cax = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.78, label="Relative L2 (log color scale)")
    cax.set_ticks([0.005, 0.01, 0.05, 0.1, 0.2])
    cax.ax.set_yticklabels(["0.005", "0.01", "0.05", "0.1", "0.2"])
    note = NOTE + " Grey cells are exact pre-intervention zeros."
    save(fig, "C01_layer_to_layer_error_propagation_matrix", axes, note=note, exclude_axes=[cax.ax])


def c02(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), constrained_layout=True)
    for frame in (7, 14):
        subset = summary[summary.frame == frame].sort_values("intervened_layer")
        x = subset.intervened_layer.to_numpy()
        for ax, column, label in zip(
            axes, ("iou", "dice", "boundary_f1_tolerance2px"),
            ("IoU", "Dice", "Boundary F1 (2 px)"),
        ):
            ax.plot(x, subset[column], marker="o", markersize=3, lw=1.4,
                    color=FRAME_COLORS[frame], label=f"F{frame}")
    for ax, title in zip(axes, ("IoU", "Dice", "Boundary F1")):
        ax.set_title(title)
        ax.set_xlabel("Intervened layer")
        ax.set_xticks(range(4), [f"L{layer}" for layer in range(4)])
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_ylabel("Agreement with E0 mask")
    axes[0].legend(loc="lower right")
    save(fig, "C02_intervention_layer_mask_agreement", axes)


def stage_sequence(metrics: pd.DataFrame, summary: pd.DataFrame, frame: int, intervention: int):
    subset = metrics[(metrics.frame == frame) & (metrics.intervened_layer == intervention)]
    positions, values = [], []
    for layer in range(intervention, 4):
        for offset, stage in enumerate(("ca_output", "residual_output", "layer_output")):
            row = subset[(subset.observed_layer == layer) & (subset.stage == stage)]
            positions.append(3 * layer + offset)
            values.append(float(row.relative_l2.iloc[0]))
    final = subset[subset.stage == "memory_attention_output"]
    positions.append(12)
    values.append(float(final.relative_l2.iloc[0]))
    logit = summary[(summary.frame == frame) & (summary.intervened_layer == intervention)]
    positions.append(13)
    values.append(float(logit.mask_logits_relative_l2.iloc[0]))
    return positions, values


def c03(metrics: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.5), constrained_layout=True)
    labels = []
    for layer in range(4):
        labels.extend([f"L{layer}\nCA", f"L{layer}\nRes", f"L{layer}\nFFN out"])
    labels.extend(["Memory\nattention", "Mask\nlogits"])
    for ax, frame in zip(axes, (7, 14)):
        for intervention in range(4):
            x, y = stage_sequence(metrics, summary, frame, intervention)
            if not np.isfinite(y).all() or not (np.asarray(y) > 0).all():
                raise RuntimeError("Log trajectory requires finite strictly positive values")
            ax.semilogy(x, y, marker="o", markersize=2.7, lw=1.25,
                        color=LAYER_COLORS[intervention], label=f"Only-L{intervention}")
        ax.set_title(f"F{frame}")
        ax.set_xlim(-0.25, 13.25)
        ax.set_xticks(range(14), labels, fontsize=5.5)
        ax.set_ylabel("Relative L2")
        plain_log_ticks(ax.yaxis)
    axes[1].set_xlabel("Network stage (curves start at their isolated intervention)")
    axes[0].legend(ncol=4, loc="lower left")
    note = NOTE + " Stage-specific reference norms differ; trajectories are not equal-amplitude sensitivity tests."
    save(fig, "C03_intermediate_feature_error_trajectories", axes, note=note)


def strict_tables(metrics: pd.DataFrame, summary: pd.DataFrame, controls: dict, validation: dict) -> None:
    selected = summary[[
        "frame", "intervened_layer", "local_ca_relative_l2", "local_residual_relative_l2",
        "local_ffn_delta_relative_l2", "memory_attention_relative_l2", "mask_logits_relative_l2",
        "iou", "dice", "boundary_f1_tolerance2px", "candidate_area", "reference_area",
        "candidate_empty", "new_target_loss", "oracle_actual_nk",
    ]].sort_values(["frame", "intervened_layer"])
    selected.to_csv(DATA / "strict_c_intervention_summary.csv", index=False)
    matrix_rows = []
    for frame in (7, 14):
        matrix = layer_output_matrix(metrics, frame)
        for intervention in range(4):
            matrix_rows.append({
                "frame": frame, "intervened_layer": intervention,
                **{f"L{layer}_output_relative_l2": matrix[intervention, layer] for layer in range(4)},
                "memory_attention_relative_l2": matrix[intervention, 4],
            })
    pd.DataFrame(matrix_rows).to_csv(DATA / "strict_c_layer_output_matrix.csv", index=False)
    decoder = selected.copy()
    decoder["logits_to_memory_attention_relative_l2_ratio"] = (
        decoder.mask_logits_relative_l2 / decoder.memory_attention_relative_l2
    )
    decoder["candidate_minus_reference_area"] = decoder.candidate_area - decoder.reference_area
    decoder.to_csv(DATA / "strict_c_decoder_response.csv", index=False)
    l0 = selected[selected.intervened_layer == 0].set_index("frame")
    checks = {
        "status": "PASS",
        "intervention_count": int(len(selected)),
        "ordinary_detailed_controls_bitwise": bool(controls["status"] == "PASS"),
        "all_pre_intervention_features_bitwise": bool(summary.pre_intervention_features_bitwise.all()),
        "all_condition_memory_unmodified": bool(summary.condition_memory_unmodified.all()),
        "all_event_counts_four": bool((summary.event_count == 4).all()),
        "all_oracle_counts_one_at_target": bool(
            (summary.oracle_event_count == 1).all()
            and (summary.oracle_layer == summary.intervened_layer).all()
        ),
        "no_empty_or_new_target_loss": bool(not summary.candidate_empty.any() and not summary.new_target_loss.any()),
        "L0_lowest_iou_both_frames": bool(all(
            selected[selected.frame == frame].set_index("intervened_layer").iou.idxmin() == 0
            for frame in (7, 14)
        )),
        "L0_largest_logits_relative_l2_both_frames": bool(all(
            selected[selected.frame == frame].set_index("intervened_layer").mask_logits_relative_l2.idxmax() == 0
            for frame in (7, 14)
        )),
        "F14_F7_L0_local_ca_ratio": float(l0.loc[14, "local_ca_relative_l2"] / l0.loc[7, "local_ca_relative_l2"]),
        "F14_F7_L0_memory_attention_ratio": float(l0.loc[14, "memory_attention_relative_l2"] / l0.loc[7, "memory_attention_relative_l2"]),
        "F14_F7_L0_logits_relative_l2_ratio": float(l0.loc[14, "mask_logits_relative_l2"] / l0.loc[7, "mask_logits_relative_l2"]),
        "c4_equal_amplitude_injection": "NOT RUN",
        "scope": "Two frames in one video; one run per intervention; E0 agreement, no ground truth or statistical generalization.",
        "phase_d": "NOT EXECUTED / NOT AUTHORIZED",
        "source_validation_status": validation["status"],
    }
    if not all([
        checks["intervention_count"] == 8, checks["ordinary_detailed_controls_bitwise"],
        checks["all_pre_intervention_features_bitwise"], checks["all_condition_memory_unmodified"],
        checks["all_event_counts_four"], checks["all_oracle_counts_one_at_target"],
        checks["no_empty_or_new_target_loss"], validation["status"] == "PASS",
    ]):
        raise RuntimeError("Phase C strict validation failed")
    (DATA / "strict_c_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


def main() -> None:
    metrics = pd.read_csv(DATA / "propagation_metrics.csv")
    summary = pd.read_csv(DATA / "intervention_summary.csv")
    controls = json.loads((DATA / "control_checks.json").read_text(encoding="utf-8"))
    validation = json.loads((DATA / "validation.json").read_text(encoding="utf-8"))
    if len(summary) != 8 or len(metrics) != 264:
        raise RuntimeError(f"Unexpected Phase C table sizes: summary={len(summary)}, metrics={len(metrics)}")
    strict_tables(metrics, summary, controls, validation)
    for function, args in ((c01, (metrics,)), (c02, (summary,)), (c03, (metrics, summary))):
        print(f"FIGURE {function.__name__.upper()}", flush=True)
        function(*args)
    print("Phase C strict analysis and figures complete", flush=True)


if __name__ == "__main__":
    main()
