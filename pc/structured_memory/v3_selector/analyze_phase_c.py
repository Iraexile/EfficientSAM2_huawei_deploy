"""Phase C figures from executed 18-frame closed-loop results only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from analyze_phase_b import export

HERE = Path(__file__).resolve().parent
QUALITY = HERE / "results" / "quality"
ANALYSIS = HERE / "results" / "analysis"
RAW = HERE / "results" / "raw"
VIDEO = HERE.parents[1] / "golden" / "video18"
ANALYSIS.mkdir(parents=True, exist_ok=True)
RUN_COLORS = {"topk_S1_B50": "#D55E00", "mtp_S1_B50": "#E69F00", "topk_O1_B50": "#0072B2"}
RUN_LABELS = {"topk_S1_B50": "Top-K S1", "mtp_S1_B50": "MTP S1", "topk_O1_B50": "Top-K O1"}


def main() -> None:
    frames = pd.read_csv(QUALITY / "per_frame_quality.csv")
    feedback = pd.read_csv(QUALITY / "feedback_metrics.csv")
    summaries = pd.read_csv(QUALITY / "closed_loop_summary.csv")
    candidates = summaries[summaries.selector_method.isin(["S1", "O1"])].copy()
    assert len(candidates) == 3

    # C01: only executed B50/B100 points are shown; deliberately no interpolation.
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), constrained_layout=True)
    for ax, policy in zip(axes, ("topk", "mtp")):
        ax.scatter([100], [1.0], marker="o", s=45, color="#333333")
        ax.annotate("E0 B100", (100, 1.0), xytext=(-4, -14), textcoords="offset points", ha="right")
        for run_id, color in RUN_COLORS.items():
            row = candidates[candidates.run_id == run_id]
            if row.empty or row.iloc[0].smr_policy != policy:
                continue
            row = row.iloc[0]
            ax.scatter([50], [row.selector_interval_mean_iou], marker="o", s=48, color=color)
            ax.scatter([50], [row.selector_interval_min_iou], marker="x", s=48, color=color)
            mean_offset = 8 if row.selector_method == "O1" else -16
            ax.annotate(f"{row.selector_method} mean", (50, row.selector_interval_mean_iou), xytext=(8, mean_offset), textcoords="offset points", color=color)
            ax.annotate(f"{row.selector_method} min", (50, row.selector_interval_min_iou), xytext=(8, -3), textcoords="offset points", color=color)
        ax.axhline(0.98, color="#009E73", linestyle="--", linewidth=0.8)
        ax.axhline(0.90, color="#CC79A7", linestyle=":", linewidth=0.9)
        ax.text(41, 0.981, "Mean gate 0.98", color="#007A5E", va="bottom", fontsize=7)
        ax.text(41, 0.901, "Minimum gate 0.90", color="#A05583", va="bottom", fontsize=7)
        ax.set_title(policy.upper())
        ax.set_xlabel("Conditioning-token budget (%)")
        ax.set_xticks([50, 100])
        ax.set_xlim(40, 110)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Mask IoU versus same-policy E0")
    axes[0].set_ylim(min(0.85, candidates.selector_interval_min_iou.min() - 0.03), 1.01)
    axes[1].set_ylim(axes[0].get_ylim())
    fig.suptitle("Executed budgets only; no B25/B75 closed-loop interpolation", fontsize=9)
    export(fig, "C01_budget_mask_iou", height_mm=80)

    # C02: per-frame agreement and cumulative logits error over the active interval.
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4), constrained_layout=True)
    for run_id, color in RUN_COLORS.items():
        rows = frames[frames.run_id == run_id].sort_values("frame_id")
        axes[0].plot(rows.frame_id, rows.iou, marker="o", markersize=3, color=color, label=RUN_LABELS[run_id])
        active = rows[rows.frame_id >= 7]
        cumulative = active.mask_logits_relative_l2.expanding().mean()
        axes[1].plot(active.frame_id, cumulative, marker="o", markersize=3, color=color, label=RUN_LABELS[run_id])
    for ax in axes:
        ax.axvspan(7, 17, color="#999999", alpha=0.08)
        ax.axvline(14, color="#666666", linestyle=":", linewidth=0.8)
        ax.set_xticks([0, 7, 12, 14, 17])
        ax.set_xlabel("Video frame")
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Mask IoU versus E0")
    axes[0].set_title("Per-frame agreement")
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("Cumulative mean Mask Logits Relative L2")
    axes[1].set_title("Error accumulation over F7–F17")
    export(fig, "C02_per_frame_quality_and_accumulation", height_mm=80)

    # C03: feedback error and generated SMR-mask overlap.
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2), constrained_layout=True)
    for run_id, color in RUN_COLORS.items():
        rows = feedback[feedback.run_id == run_id]
        attention = rows[rows.feedback_type == "attention"].groupby("frame_id").attention_relative_l2.mean()
        fifo = rows[rows.feedback_type == "generated_smr_mask"].groupby("frame_id").smr_mask_jaccard.mean()
        memory = frames[(frames.run_id == run_id) & (frames.frame_id >= 7)].groupby("frame_id").memory_relative_l2.mean()
        axes[0].plot(attention.index, attention.values, marker="o", markersize=3, color=color, label=RUN_LABELS[run_id])
        axes[1].plot(memory.index, memory.values, marker="o", markersize=3, color=color)
        axes[2].plot(fifo.index, fifo.values, marker="o", markersize=3, color=color)
    axes[0].set_title("Attention output drift")
    axes[0].set_ylabel("Mean Relative L2 versus E0")
    axes[1].set_title("Memory Encoder output drift")
    axes[1].set_ylabel("Relative L2 versus E0")
    axes[2].set_title("Generated SMR-mask overlap")
    axes[2].set_ylabel("Mean four-layer Jaccard")
    for ax in axes:
        ax.set_xlabel("Video frame")
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(frameon=False)
    export(fig, "C03_feedback_and_fifo_drift", height_mm=80)

    # C04: each candidate's worst active frame and its actual online selection.
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 8.5), constrained_layout=True)
    for row_index, run_id in enumerate(RUN_COLORS):
        summary = candidates[candidates.run_id == run_id].iloc[0]
        policy = summary.smr_policy
        frame = int(summary.worst_selector_frame)
        candidate = np.load(QUALITY / run_id / "video_res_masks.npz")["masks"][frame]
        reference = np.load(QUALITY / f"{policy}_E0_B100" / "video_res_masks.npz")["masks"][frame]
        image = np.asarray(Image.open(VIDEO / f"{frame:05d}.jpg"))
        ax = axes[row_index, 0]
        ax.imshow(image)
        ax.set_ylabel(f"{RUN_LABELS[run_id]}\nWorst F{frame}", fontsize=9)
        axes[row_index, 1].imshow(reference, cmap="Greys", vmin=0, vmax=1)
        axes[row_index, 2].imshow(candidate, cmap="Greys", vmin=0, vmax=1)
        if summary.selector_method == "S1":
            selection = np.load(RAW / "selections" / f"dynamic_{policy}_f007_l0.npz".replace(".npz", "/S1_B50.npz"))["block_ids"]
            selection_title = "S1 selection (static)"
        else:
            events = json.loads((QUALITY / run_id / "selection_events.json").read_text(encoding="utf-8"))
            event = next(e for e in events if e["frame"] == frame and e["layer"] == 0)
            selection = np.asarray(event["block_ids"], dtype=np.int64)
            selection_title = "O1 selection (L0)"
        block_map = np.zeros(256, dtype=np.float32)
        block_map[selection] = 1.0
        axes[row_index, 3].imshow(block_map.reshape(16, 16), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        axes[row_index, 3].set_title(f"{selection_title}\nIoU={summary.worst_selector_frame_iou:.4f}")
        for ax in axes[row_index]:
            ax.set_xticks([])
            ax.set_yticks([])
    for col, title in enumerate(("Original frame", "E0 mask", "Candidate mask")):
        axes[0, col].set_title(title)
    export(fig, "C04_worst_frames_and_selections", height_mm=190)

    metrics = {
        "candidate_count": len(candidates),
        "candidate_summaries": candidates.to_dict("records"),
        "figure_count": 4,
        "all_figures_from_executed_runs": True,
        "budget_curve_limitation": "Only B50 candidates and B100 E0 were executed; C01 uses points without interpolation.",
    }
    (ANALYSIS / "phase_c_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "figures": 4, "runs": list(RUN_COLORS)}, indent=2))


if __name__ == "__main__":
    main()
