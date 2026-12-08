"""Generate the two core KVR-01 figures from archived CSV/JSON results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEQUENCES = ("bike-packing", "drift-straight")
VARIANTS = ("R0", "R1", "R2", "R3", "R4")
COLORS = {"R0": "#222222", "R1": "#2878b5", "R2": "#f28e2b", "R3": "#59a14f", "R4": "#d62728"}


def read_csv(name):
    with (OUT / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    cumulative = read_csv("performance_cumulative_by_n.csv")
    selection = json.loads((OUT / "sample_selection.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, sequence in zip(axes[0], SEQUENCES):
        for variant in VARIANTS:
            rows = [row for row in cumulative if row["sequence"] == sequence and row["variant"] == variant]
            rows.sort(key=lambda row: int(row["online_N"]))
            axis.plot([int(row["online_N"]) for row in rows],
                      [float(row["variant_mean_cumulative_ms"]) for row in rows],
                      marker="o", markersize=3, linewidth=1.6, label=variant, color=COLORS[variant])
        axis.set_title(f"{sequence}: measured cumulative Replay latency")
        axis.set_xlabel("Online frames N (F7–F17)")
        axis.set_ylabel("Initialization + Replay (ms)")
        axis.grid(alpha=0.22)
        axis.legend(ncol=3, fontsize=9)
    videos = selection["all_videos"]
    names = [row["sequence"] for row in videos]
    selected = {row["sequence"] for row in selection["selected"]}
    bar_colors = ["#d62728" if name in selected else "#9db8d2" for name in names]
    axes[1, 0].bar(names, [100 * float(row["mean_union_ratio_N11"]) for row in videos], color=bar_colors)
    axes[1, 0].set_title("P0 cumulative selected-token union at N=11")
    axes[1, 0].set_ylabel("Union / 4096 condition tokens (%)")
    axes[1, 0].tick_params(axis="x", rotation=35)
    axes[1, 0].grid(axis="y", alpha=0.22)
    axes[1, 1].bar(names, [100 * float(row["mean_cache_hit_rate_after_first"]) for row in videos], color=bar_colors)
    axes[1, 1].set_title("P0 post-first-frame cache hit rate")
    axes[1, 1].set_ylabel("Selected-block cache hits (%)")
    axes[1, 1].set_ylim(94, 100)
    axes[1, 1].tick_params(axis="x", rotation=35)
    axes[1, 1].grid(axis="y", alpha=0.22)
    fig.suptitle("KVR-01 condition K/V temporal reuse (PC CPU, FP32, four threads)", fontsize=14)
    fig.text(0.5, 0.005,
             "Red bars are the two pre-registered Replay videos. P0 topology is not actual SCMA online ID evidence.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    target = OUT / "kvr01_amortization.png"
    fig.savefig(target, dpi=180)
    print(target)

    theory = read_csv("theoretical_condition_projection_by_n.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for axis, sequence in zip(axes, SEQUENCES):
        for variant in VARIANTS:
            rows = [row for row in theory if row["sequence"] == sequence and row["variant"] == variant]
            rows.sort(key=lambda row: int(row["online_N"]))
            axis.plot([int(row["online_N"]) for row in rows],
                      [float(row["condition_projection_GFLOPs"]) for row in rows],
                      marker="o", markersize=3, linewidth=1.6, label=variant, color=COLORS[variant])
        axis.set_title(f"{sequence}: theoretical condition projection")
        axis.set_xlabel("Online frames N (F7–F17)")
        axis.set_ylabel("Cumulative projection (GFLOPs)")
        axis.grid(alpha=0.22)
        axis.legend(ncol=3, fontsize=9)
    fig.suptitle("KVR-01 dense projection cost model — not measured latency", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    target = OUT / "kvr01_theoretical_projection.png"
    fig.savefig(target, dpi=180)
    print(target)


if __name__ == "__main__":
    main()
