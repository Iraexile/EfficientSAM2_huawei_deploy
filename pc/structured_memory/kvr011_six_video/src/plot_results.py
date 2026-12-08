"""Generate six-video cumulative, per-round and video-level KVR-01.1 figures."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEQUENCES = ("dog", "bike-packing", "drift-straight", "kite-surf", "goat", "soapbox")
VARIANTS = ("R0", "R1", "R2", "R3", "R4")
COLORS = {"R0": "#222222", "R1": "#2878b5", "R2": "#f28e2b", "R3": "#59a14f", "R4": "#d62728"}


def read_csv(name):
    with (OUT / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cumulative_figures(cumulative):
    absolute, axes = plt.subplots(2, 3, figsize=(16, 9))
    paired, paired_axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, paired_axis, sequence in zip(axes.flat, paired_axes.flat, SEQUENCES):
        for variant in VARIANTS:
            rows = [row for row in cumulative if row["sequence"] == sequence and row["variant"] == variant]
            rows.sort(key=lambda row: int(row["online_N"]))
            n = [int(row["online_N"]) for row in rows]
            axis.plot(n, [float(row["variant_mean_cumulative_ms"]) for row in rows],
                      marker="o", markersize=3, linewidth=1.6, label=variant, color=COLORS[variant])
            if variant != "R0":
                for round_id in range(3):
                    paired_axis.plot(n, [float(row[f"paired_net_round_{round_id}_ms"]) for row in rows],
                                     linewidth=0.7, alpha=0.25, color=COLORS[variant])
                paired_axis.plot(n, [float(row["mean_paired_net_ms"]) for row in rows],
                                 marker="o", markersize=3, linewidth=1.6, label=variant, color=COLORS[variant])
        for current in (axis, paired_axis):
            current.set_title(sequence)
            current.set_xlabel("Online frames N (F7–F17)")
            current.grid(alpha=0.22)
        axis.set_ylabel("Initialization + Replay (ms)")
        paired_axis.set_ylabel("R0 − variant cumulative (ms)")
        paired_axis.axhline(0, color="#555555", linewidth=0.8)
        axis.legend(ncol=3, fontsize=8)
        paired_axis.legend(ncol=2, fontsize=8)
    absolute.suptitle("KVR-01.1 measured cumulative Replay latency (three-round means)", fontsize=15)
    paired.suptitle("Cumulative paired net benefit; faint lines are individual rounds (positive = faster)", fontsize=15)
    absolute.tight_layout(rect=(0, 0, 1, 0.96))
    paired.tight_layout(rect=(0, 0, 1, 0.96))
    absolute.savefig(OUT / "kvr011_cumulative_absolute.png", dpi=180)
    paired.savefig(OUT / "kvr011_cumulative_paired_rounds.png", dpi=180)
    plt.close(absolute)
    plt.close(paired)


def video_figure(per_video, mechanism):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(SEQUENCES))
    width = 0.19
    for index, variant in enumerate(("R1", "R2", "R3", "R4")):
        values = []
        errors = []
        for sequence in SEQUENCES:
            row = next(row for row in per_video if row["sequence"] == sequence and row["variant"] == variant)
            values.append(float(row["mean_reduction_percent"]))
            errors.append(float(row["sd_reduction_percent"]))
        axes[0].bar(x + (index - 1.5) * width, values, width, yerr=errors, capsize=2,
                    label=variant, color=COLORS[variant], alpha=0.88)
    axes[0].axhline(0, color="#555555", linewidth=0.8)
    axes[0].set_xticks(x, SEQUENCES, rotation=25, ha="right")
    axes[0].set_ylabel("Paired latency reduction at N=11 (%)")
    axes[0].set_title("Per-video mean ± SD across three paired rounds")
    axes[0].legend(ncol=4)
    axes[0].grid(axis="y", alpha=0.22)

    r4 = [row for row in mechanism if row["variant"] == "R4"]
    for row in r4:
        hit = 100 * float(row["actual_r4_post_first_v_hit_rate"])
        reduction = float(row["mean_paired_reduction_percent"])
        color = "#9db8d2" if row["batch"] == "KVR-01-old" else "#d62728"
        axes[1].scatter(hit, reduction, s=55, color=color)
        axes[1].annotate(row["sequence"], (hit, reduction), xytext=(4, 4), textcoords="offset points", fontsize=9)
    axes[1].axhline(0, color="#555555", linewidth=0.8)
    axes[1].set_xlabel("Actual R4 post-first selected-V hit rate (%)")
    axes[1].set_ylabel("R4 paired latency reduction (%)")
    axes[1].set_title("High logical hit rate does not determine net latency")
    axes[1].grid(alpha=0.22)
    fig.text(0.5, 0.01, "Old two videos are blue; new four are red. Six pre-registered videos are exploratory, not Val30 significance.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "kvr011_video_level_summary.png", dpi=180)
    plt.close(fig)


def main():
    cumulative_figures(read_csv("performance_cumulative_by_n.csv"))
    video_figure(read_csv("video_level_paired_summary.csv"), read_csv("mechanism_by_video.csv"))
    print(json.dumps({"status": "PASS", "figures": [
        "kvr011_cumulative_absolute.png", "kvr011_cumulative_paired_rounds.png", "kvr011_video_level_summary.png"]}, indent=2))


if __name__ == "__main__":
    main()
