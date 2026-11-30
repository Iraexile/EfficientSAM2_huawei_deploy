"""Generate five audit figures from saved aggregate CSVs; no device execution."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
SKILL_SCRIPTS = Path(r"C:\Users\hp\AppData\Roaming\kimi-desktop\daimon-share\daimon\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

RUN = ROOT / "pc" / "device_results" / "gpu_fine_profile" / "run1"
DYN = ROOT / "pc" / "device_results" / "gpu_fine_profile" / "dynamic_run1"
host = pd.read_csv(HERE / "audit_scopes_host.csv").set_index("scope")
g0 = pd.read_csv(RUN / "case_metrics.csv")
e0 = pd.read_csv(DYN / "case_metrics.csv")
g0_iter = pd.read_csv(RUN / "summary_graphs.csv").set_index("graph")
e0_iter = pd.read_csv(DYN / "summary_graphs.csv").set_index("graph")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "font.size": 7.2,
    "axes.titlesize": 9,
    "axes.titlepad": 24,
    "axes.labelsize": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "none",
    "legend.framealpha": 1.0,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})
C = {"sdpa": "#3B6FB6", "gemm": "#E08A2E", "other": "#A9B4C2", "topk": "#247BA0", "mtp": "#C65D4B"}


def finish(fig, name, source, bottom=0.15):
    fig.text(0.01, 0.012, source, ha="left", va="bottom", fontsize=6.1, color="#4A4A4A")
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=str(OUT / f"{name}.alignment.json"),
        overlay_svg=str(OUT / f"{name}.alignment.svg"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
    )
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def stacked_percent(ax, values, labels, colors):
    bottom = np.zeros(len(values))
    x = np.arange(len(values))
    for key, color in zip(labels, colors):
        heights = values[key].to_numpy()
        ax.bar(x, heights, bottom=bottom, width=0.68, color=color, label=key.upper() if key != "other" else "Other")
        bottom += heights
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of measured time (%)")
    ax.set_xticks(x)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)


# Figure 1: old Host versus new GPU timing, deliberately grouped by case.
fig, ax = plt.subplots(figsize=(8.0, 4.8))
keys = ["memattn_k01", "memattn_k07", "memattn_steady"]
labels = ["K01", "K07", "steady"]
x = np.arange(3)
width = 0.34
for offset, timing, hatch in [(-width / 2, "Host Submit/Wait (n=1)", None), (width / 2, "Vulkan GPU Timestamp (n=10)", None)]:
    for j, key in enumerate(keys):
        if timing.startswith("Host"):
            row = host.loc[key]
            parts = [row.sdpa_pct, row.gemm_pct, row.other_pct]
        else:
            row = g0.loc[g0.graph == key].iloc[0]
            parts = [row.sdpa_percent_of_measured_path, row.gemm_percent_of_measured_path,
                     100 - row.sdpa_percent_of_measured_path - row.gemm_percent_of_measured_path]
        bottom = 0
        for value, part, color in zip(parts, ["SDPA", "GEMM", "Other"], [C["sdpa"], C["gemm"], C["other"]]):
            ax.bar(j + offset, value, bottom=bottom, width=width, color=color,
                   alpha=0.58 if timing.startswith("Host") else 1.0, hatch=hatch,
                   edgecolor="white", linewidth=0.35)
            bottom += value
ax.set_xticks(x, labels)
ax.set_ylim(0, 100)
ax.set_ylabel("Share of measured time (%)")
ax.set_title("Timing scope changes the reported SDPA/GEMM shares")
ax.text(0.5, 1.01, "Paired bars compare measurement scopes, not speedup", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7, color="#4A4A4A")
legend = [Line2D([0], [0], color=C["sdpa"], lw=7, label="SDPA"),
          Line2D([0], [0], color=C["gemm"], lw=7, label="GEMM"),
          Line2D([0], [0], color=C["other"], lw=7, label="Other"),
          Line2D([0], [0], color="#777777", lw=7, alpha=0.58, label="Host Submit/Wait (single diagnostic run)"),
          Line2D([0], [0], color="#333333", lw=7, label="GPU Timestamp P50 (n=10)")]
ax.legend(handles=legend, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=6.5)
fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.28)
finish(fig, "fig1_host_vs_gpu_shares",
       "Sources: audit_scopes_host.csv; run1/case_metrics.csv. G0 Full fixed-shape graphs. K07/steady: diagnostic precision-fail samples.")


# Figure 2: absolute G0 operator distribution.
fig, ax = plt.subplots(figsize=(7.2, 4.8))
plot = g0.set_index("graph").loc[keys]
other = plot.total_gpu_p50_ms - plot.sdpa_gpu_p50_ms - plot.gemm_gpu_p50_ms
values = pd.DataFrame({"sdpa": plot.sdpa_gpu_p50_ms, "gemm": plot.gemm_gpu_p50_ms, "other": other}).reset_index(drop=True)
stacked_percent(ax, values / 1000.0, ["sdpa", "gemm", "other"], [C["sdpa"], C["gemm"], C["other"]])
ax.set_ylabel("GPU time P50 (s; source values in ms)")
ax.set_xticks(np.arange(3), labels)
ax.set_ylim(0, 34)
ax.set_title("G0 Full Memory Attention: measured GPU time distribution")
ax.legend(ncol=3, loc="upper left")
for i, total in enumerate(plot.total_gpu_p50_ms):
    ax.text(i, total / 1000 + 0.6, f"{total/1000:.2f} s", ha="center", fontsize=7)
fig.subplots_adjust(left=0.11, right=0.98, top=0.88, bottom=0.17)
finish(fig, "fig2_g0_operator_gpu_time",
       "Source: run1/case_metrics.csv. Vulkan GPU Timestamp P50, n=10 per graph; includes internal GPU barriers. Other = total - SDPA - GEMM.")


# Figure 3: dynamic Cross SDPA only.
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for policy, color in [("topk", C["topk"]), ("mtp", C["mtp"])]:
    subset = e0[e0.graph.str.contains(f"dynamic_{policy}")].copy()
    subset["frame"] = subset.graph.str.extract(r"f(\d+)").astype(int)
    subset["layer"] = subset.graph.str.extract(r"l(\d)").astype(int)
    subset = subset.sort_values(["Nk", "frame", "layer"])
    ax.scatter(subset.Nk, subset.sdpa_gpu_p50_ms, s=24, color=color, alpha=0.85, label=policy.upper())
    for frame, group in subset.groupby("frame"):
        group = group.sort_values("Nk")
        ax.plot(group.Nk, group.sdpa_gpu_p50_ms, color=color, alpha=0.25, linewidth=0.8)
ax.set_xlabel("Actual dynamic K/V length Nk (tokens)")
ax.set_ylabel("Cross SDPA GPU time P50 (ms)")
ax.set_title("Dynamic SMR Trace Replay: Cross SDPA time versus Nk")
ax.grid(color="#E5E7EB", linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
fig.subplots_adjust(left=0.11, right=0.98, top=0.89, bottom=0.29)
finish(fig, "fig3_dynamic_sdpa_vs_nk",
       "Source: dynamic_run1/case_metrics.csv. 24 real Trace Replay cases; GPU P50, n=10 per point. Cross SDPA only; no G0 Self+Cross data mixed in.")


# Figure 4: theory and measurement, with matching scopes from case_metrics.
fig, ax = plt.subplots(figsize=(7.2, 5.2))
for data, scope, marker in [(g0, "G0 Full", "o"), (e0, "E0 Cross-only", "s")]:
    for op, color, xcol, ycol in [
        ("SDPA", C["sdpa"], "theory_sdpa_gflops", "sdpa_gpu_p50_ms"),
        ("GEMM", C["gemm"], "theory_gemm_gflops", "gemm_gpu_p50_ms")]:
        ax.scatter(data[xcol], data[ycol], s=30 if scope.startswith("G0") else 20,
                   color=color, marker=marker, alpha=0.8, edgecolor="white", linewidth=0.35)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Theoretical computation (GFLOPs; 1 MAC = 2 FLOPs)")
ax.set_ylabel("Measured GPU time P50 (ms)")
ax.set_title("Theoretical FLOPs and measured GPU time are not interchangeable")
ax.grid(which="both", color="#E5E7EB", linewidth=0.55)
ax.set_axisbelow(True)
handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=C["sdpa"], markeredgecolor="white", markersize=7, label="SDPA"),
           Line2D([0], [0], marker="o", color="none", markerfacecolor=C["gemm"], markeredgecolor="white", markersize=7, label="GEMM"),
           Line2D([0], [0], marker="o", color="#555555", linestyle="None", markersize=7, label="G0 Full (3 cases)"),
           Line2D([0], [0], marker="s", color="#555555", linestyle="None", markersize=6, label="E0 Cross-only (24 cases)")]
ax.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=6.7)
fig.subplots_adjust(left=0.12, right=0.98, top=0.89, bottom=0.28)
finish(fig, "fig4_theory_vs_measured",
       "Sources: run1 and dynamic_run1 case_metrics.csv. Theory=GFLOPs; measurement=Vulkan GPU P50, n=10. Scope-matched fields; not a fitted latency model.")


# Figure 5: schematic overlapping intervals, not a synchronized trace.
selected = [
    (RUN, "memattn_k01", "G0 K01", g0_iter),
    (RUN, "memattn_k07", "G0 K07", g0_iter),
    (RUN, "memattn_steady", "G0 steady", g0_iter),
    (DYN, "dynamic_topk_f007_l0", "E0 Top-K F7 L0", e0_iter),
    (DYN, "dynamic_mtp_f007_l1", "E0 MTP F7 L1", e0_iter),
    (DYN, "dynamic_mtp_f017_l2", "E0 MTP F17 L2", e0_iter),
]
fig, ax = plt.subplots(figsize=(8.0, 4.9))
y = np.arange(len(selected))[::-1]
for yi, (_, graph, label, summary) in zip(y, selected):
    row = summary.loc[graph]
    host_ms = row.host_submit_wait_p50_ms
    gpu_ms = row.p50_ms
    ax.plot([0, host_ms], [yi, yi], color="#B8C0CC", linewidth=8, solid_capstyle="butt")
    ax.plot([0, gpu_ms], [yi, yi], color=C["sdpa"] if graph.startswith("memattn") else C["topk"], linewidth=3.2, solid_capstyle="butt")
    ax.plot(host_ms, yi, marker="|", color="#596474", markersize=9)
ax.set_yticks(y, [item[2] for item in selected])
ax.set_xlabel("Time from a common plotting origin (ms)")
ax.set_title("Host Submit/Wait and GPU execution overlap")
ax.text(0.5, 1.01, "Schematic intervals; not hardware-trace aligned; do not add the two durations",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color="#4A4A4A")
ax.grid(axis="x", color="#E5E7EB", linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(handles=[Line2D([0], [0], color="#B8C0CC", lw=7, label="Host Submit/Wait P50"),
                   Line2D([0], [0], color=C["sdpa"], lw=3, label="GPU execution P50")],
          loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
fig.subplots_adjust(left=0.19, right=0.98, top=0.86, bottom=0.28)
finish(fig, "fig5_host_gpu_overlap",
       "Sources: run1 and dynamic_run1 summary_graphs.csv; n=10 per case. Host interval includes overlapping GPU work; common origin is visualization only.")

print(f"Generated five figure sets in {OUT}")
