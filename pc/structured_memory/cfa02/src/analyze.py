"""Aggregate CFA-02 public evidence and generate reproducible figures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def mean(values):
    return float(np.mean(values)) if values else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ab", required=True, type=Path)
    p.add_argument("--c", required=True, type=Path)
    p.add_argument("--private", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    support = read(args.ab / "support.csv")
    pairs = read(args.ab / "pairs.csv")
    fixed = read(args.ab / "fixed.csv")
    states = read(args.ab / "b_state.csv")
    numerical = read(args.ab / "numerical.json") if False else json.loads((args.ab / "numerical.json").read_text())
    c_numerical = read(args.c / "numerical.csv")
    decision = json.loads((args.c / "decision.json").read_text())
    selection = json.loads((args.c / "selection.json").read_text())
    videos = ("dog", "kite-surf", "goat", "soapbox")

    # Equal-video summaries: each video contributes its mean over available states.
    support_summary = []
    for layer in range(4):
        for tau in (.9, .95, .99, .995, .999, 1.0):
            video_means = [mean([float(r["mean"]) for r in support if r["video"] == video and int(r["layer"]) == layer and
                                   int(r["key_size"]) == 4 and float(r["tau"]) == tau]) for video in videos]
            state_p05 = [float(r["p05"]) for r in support if int(r["layer"]) == layer and int(r["key_size"]) == 4 and float(r["tau"]) == tau]
            support_summary.append(dict(layer=layer, tau=tau, video_equal_mean=mean(video_means),
                                        state_p05_mean=mean(state_p05), states=len(state_p05)))
    pair_summary = []
    for layer in (2, 3):
        for support_name in ("top64", "0.950", "0.990", "0.995", "0.999"):
            for direction in ("horizontal", "vertical", "diag_down", "diag_up"):
                for distance in (1, 2, 4, 8, 16, 32):
                    rows = [r for r in pairs if int(r["layer"]) == layer and r["support"] == support_name and
                            r["direction"] == direction and int(r["distance"]) == distance]
                    pair_summary.append(dict(layer=layer, support=support_name, direction=direction, distance=distance,
                        jaccard=mean([float(r["jaccard_mean"]) for r in rows]),
                        common_left=mean([float(r["common_left_mean"]) for r in rows]),
                        common_right=mean([float(r["common_right_mean"]) for r in rows]), states=len(rows)))
    fixed_summary = []
    for size in (1, 2, 4, 8, 16, 32, 64):
        for layer in range(4):
            rows = [r for r in fixed if int(r["key_size"]) == 4 and float(r["tau"]) == .995 and
                    int(r["query_h"]) == size and int(r["query_w"]) == size and int(r["layer"]) == layer]
            fixed_summary.append(dict(layer=layer, query_side=size, ratio=mean([float(r["ratio"]) for r in rows]),
                                      union=mean([float(r["union_mean"]) for r in rows]), states=len(rows)))
    b_summary = []
    for g in (1, 4, 16):
        methods = sorted(set(r["method"] for r in states if int(r["g"]) == g))
        for method in methods:
            video_values = []
            for video in videos:
                video_values.append(mean([float(r["ratio"]) for r in states if r["video"] == video and int(r["g"]) == g and r["method"] == method]))
            rows = [r for r in states if int(r["g"]) == g and r["method"] == method]
            b_summary.append(dict(g=g, method=method, video_equal_ratio=mean(video_values),
                                  planning_ms_mean=mean([float(r["planning_ms"]) for r in rows]),
                                  accepted_moves_mean=mean([float(r["accepted_moves"]) for r in rows]), states=len(rows)))
    hard = []
    for video in videos:
        for frame in (7, 8, 17):
            for layer in range(4):
                data = np.load(args.private / f"{video}_F{frame:02d}_L{layer}.npz")
                bits = np.unpackbits(data["s4_t0.995"], axis=-1, count=256, bitorder="little")
                counts = bits.sum(axis=1)
                ids = np.argsort(-counts, kind="stable")[:3]
                for query in ids:
                    hard.append(dict(video=video, frame=frame, layer=layer, query=int(query),
                                     y=int(query // 64), x=int(query % 64), support=int(counts[query])))
    with (args.out / "hard_samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(hard[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(hard)

    summary = dict(actual_videos=list(videos), missing_videos=["bike-packing", "drift-straight"],
        query_rows=len(videos) * 3 * 4 * 4096, layer_states=len(videos) * 3 * 4,
        reference_checks=dict(count=len(numerical), ma_pass=all(r["ma_pass"] for r in numerical),
            cross_pass=all(r["cross_pass"] for r in numerical), block_equal=all(r["block_equal"] for r in numerical),
            ma_max_abs=max(r["ma_max_abs"] for r in numerical), cross_max_abs=max(r["cross_max_abs"] for r in numerical),
            smr="NOT_EVALUATED: CFA-01 SDPA patch disables recent return"),
        support=support_summary, pairs=pair_summary, fixed=fixed_summary, b=b_summary,
        c_selection=selection, c_decision=decision,
        c_numerical_checks=len(c_numerical), h1="Supported locally only on four available videos; see pair Jaccard/common-mass distributions.",
        h2="Compare equal-g adaptive vs fixed C on four videos; proxy improvement is not latency.",
        h3="UNKNOWN/BLOCKED: tau=100% serial MA numerical gate failed before formal performance.",
        full_sequence_quality="NOT_RUN; two fixed inputs missing and C numerical gate failed")
    dump(args.out / "summary.json", summary)

    # Mass-support curves.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for layer in range(4):
        rows = [r for r in support_summary if r["layer"] == layer]
        ax.plot([100 * r["tau"] for r in rows], [r["video_equal_mean"] for r in rows], marker="o", label=f"L{layer}")
    ax.set(xlabel="Retained mass threshold (%)", ylabel="Mean 4x4-block support", title="CFA-02 full-query support (four available videos)")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(args.out / "support_curves.png", dpi=180); plt.close(fig)

    # Direction/distance structure at tau=99.5%.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, layer in zip(axes, (2, 3)):
        for direction in ("horizontal", "vertical", "diag_down", "diag_up"):
            rows = [r for r in pair_summary if r["layer"] == layer and r["support"] == "0.995" and r["direction"] == direction]
            ax.plot([r["distance"] for r in rows], [r["jaccard"] for r in rows], marker="o", label=direction)
        ax.set(xlabel="Query displacement", title=f"L{layer}, tau=99.5%", xscale="log", xticks=(1, 2, 4, 8, 16, 32))
        ax.set_xticklabels((1, 2, 4, 8, 16, 32)); ax.grid(alpha=.25)
    axes[0].set_ylabel("Mean support Jaccard"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(args.out / "spatial_pairs.png", dpi=180); plt.close(fig)

    # Fixed grid proxy cost.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for layer in range(4):
        rows = [r for r in fixed_summary if r["layer"] == layer]
        ax.plot([r["query_side"] for r in rows], [r["ratio"] for r in rows], marker="o", label=f"L{layer}")
    ax.set(xlabel="Square Query-group side", ylabel="C / dense C", title="Fixed spatial grouping proxy", xscale="log")
    ax.set_xticks((1, 2, 4, 8, 16, 32, 64)); ax.set_xticklabels((1, 2, 4, 8, 16, 32, 64))
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(args.out / "fixed_group_cost.png", dpi=180); plt.close(fig)

    # Equal-g adaptive comparison.
    fig, ax = plt.subplots(figsize=(10, 4.8))
    methods = ("B2_fixed", "B3_quadtree", "B4_rectangle", "B5_fixed_migrate", "B6_quadtree_migrate", "B6_rectangle_migrate")
    for g in (4, 16):
        values = [next(r["video_equal_ratio"] for r in b_summary if r["g"] == g and r["method"] == method) for method in methods]
        ax.plot(range(len(methods)), values, marker="o", label=f"g={g}/macro")
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=25, ha="right")
    ax.set(ylabel="C / dense C", title="Spatial partition methods (equal group counts)"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(args.out / "adaptive_partition_cost.png", dpi=180); plt.close(fig)

    # Actual dependency and plan heatmaps for a predeclared representative state.
    data = np.load(args.private / "dog_F07_L3.npz")
    plans = np.load(args.private / "plans_dog_F07_L3.npz")
    support_bits = np.unpackbits(data["s4_t0.995"], axis=-1, count=256, bitorder="little")
    figures = ((data["mass4"].mean(axis=0).reshape(16, 16), "Mean block mass", "magma"),
               (support_bits.mean(axis=0).reshape(16, 16), "Query support frequency", "viridis"),
               (plans["t0.995_g16_B2_fixed"].reshape(64, 64), "Fixed grid labels, g=16/macro", "tab20"),
               (plans["t0.995_g16_B6_rectangle_migrate"].reshape(64, 64), "Rectangle DP + migration labels", "tab20"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (image, title, cmap) in zip(axes.ravel(), figures):
        im = ax.imshow(image, cmap=cmap, interpolation="nearest"); ax.set_title(title); fig.colorbar(im, ax=ax, shrink=.75)
    fig.suptitle("dog F07 L3, tau=99.5% (illustrative fixed state)")
    fig.tight_layout(); fig.savefig(args.out / "dependency_partition_heatmaps.png", dpi=180); plt.close(fig)
    print("analysis complete", len(hard), "hard samples")


if __name__ == "__main__":
    main()
