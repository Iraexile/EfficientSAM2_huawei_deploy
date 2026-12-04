"""Render the Phase A quantitative grid from immutable summary CSV files."""
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results" / "summary"
FIGURES = HERE / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "C:/Users/hp/AppData/Roaming/kimi-desktop/daimon-share/daimon/skills/nature-figure/scripts")
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 6.5,
    "axes.labelsize": 6.5,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})
COLORS = {"A0": "#59636E", "A1": "#2E6F9E", "A2": "#C66A32"}
MARKERS = {"A0": "o", "A1": "s", "A2": "^"}

quick = pd.read_csv(SUMMARY / "phase_a_quick_statistics.csv")
formal = pd.read_csv(SUMMARY / "phase_a_formal_abba_statistics.csv")
pairs = pd.read_csv(SUMMARY / "phase_a_paired_differences.csv")
quick = quick[quick["layer"] > 0].copy()
quick["case"] = quick.apply(lambda row: f"F{int(row.frame)}\nL{int(row.layer)}", axis=1)
case_order = [f"F{frame}\nL{layer}" for frame in (7, 12, 17) for layer in (1, 2, 3)]
quick["case"] = pd.Categorical(quick["case"], categories=case_order, ordered=True)
quick = quick.sort_values(["case", "variant"])
formal = formal.sort_values(["layer", "variant"])

fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 155 / 25.4), constrained_layout=True)
a, b, c, d = axes.ravel()
for label, axis in zip("abcd", axes.ravel()):
    axis.text(-0.16, 1.05, label, transform=axis.transAxes, fontsize=8, fontweight="bold", va="top")

# Panel a: deterministic shape/work contract for all nine compressed quick cases.
x = np.arange(len(case_order))
for variant in ("A0", "A1"):
    subset = quick[quick["variant"] == variant].set_index("case").loc[case_order]
    a.plot(x, subset["actual_nk"], marker=MARKERS[variant], ms=3.2, lw=1.1,
           color=COLORS[variant])
a.set_xticks(x, case_order)
a.set_ylabel("Actual main-path Nk")
a.set_xlabel("Frozen state")
a.set_title("Real Gather produces a shorter attention input")
a.grid(axis="y", color="#D9DEE3", lw=0.5)
a.set_axisbelow(True)
work_axis = a.secondary_yaxis(
    "right", functions=(lambda nk: nk * 4 * 4096 * 256 / 1e9, lambda work: work * 1e9 / (4 * 4096 * 256))
)
work_axis.set_ylabel("Main QK + PV work (GFLOP)", fontsize=6.5)
work_axis.tick_params(labelsize=6)

# Panel b: formal ABBA timing; technical repeats and SD are explicit.
layers = np.array([1, 2, 3])
offsets = {"A0": -0.09, "A1": 0.09}
for variant in ("A0", "A1"):
    subset = formal[formal["variant"] == variant].set_index("layer").loc[layers]
    b.errorbar(layers + offsets[variant], subset["cuda_ms_mean"], yerr=subset["cuda_ms_std"],
               marker=MARKERS[variant], ms=4, lw=1.1, capsize=2.5, color=COLORS[variant])
b.set_xticks(layers, [f"L{layer}" for layer in layers])
b.set_ylabel("CUDA time (ms)")
b.set_xlabel("Layer at F7")
b.set_title("Formal ABBA (n=60 per variant)")
b.grid(axis="y", color="#D9DEE3", lw=0.5)
b.set_axisbelow(True)

# Panel c: every quick case, including negative A1 results and full A2 probe cost.
for variant in ("A0", "A1", "A2"):
    subset = quick[quick["variant"] == variant].set_index("case").loc[case_order]
    c.errorbar(x, subset["cuda_ms_mean"], yerr=subset["cuda_ms_std"], marker=MARKERS[variant],
               ms=3, lw=0.9, capsize=1.8, color=COLORS[variant])
if not bool((quick["cuda_ms_mean"] > 0).all()):
    raise ValueError("Log-scale timing values must be strictly positive")
c.set_yscale("log")
c.set_yticks([5, 10, 50], ["5", "10", "50"])
c.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
c.set_xticks(x, case_order)
c.set_ylabel("CUDA time (ms, log scale)")
c.set_xlabel("Frozen state")
c.set_title("Quick screen (n=10 per variant)")
c.grid(axis="y", which="both", color="#D9DEE3", lw=0.45)
c.set_axisbelow(True)

# Panel d: paired A0-A1 budget with the same SD definition in quick and formal protocols.
quick_pairs = pairs[(pairs["protocol"] == "quick") & (pairs["layer"] > 0)].copy()
quick_grouped = quick_pairs.groupby(["frame", "layer"])["t_available_cuda_ms"].agg(["mean", "std"]).reset_index()
quick_grouped["case"] = quick_grouped.apply(lambda row: f"F{int(row.frame)}\nL{int(row.layer)}", axis=1)
quick_grouped["case"] = pd.Categorical(quick_grouped["case"], categories=case_order, ordered=True)
quick_grouped = quick_grouped.sort_values("case")
d.errorbar(x - 0.07, quick_grouped["mean"], yerr=quick_grouped["std"], fmt="o", ms=3.2,
           lw=0.8, capsize=1.8, color=COLORS["A1"])
formal_pairs = pairs[pairs["protocol"] == "formal_abba"]
formal_grouped = formal_pairs.groupby("layer")["t_available_cuda_ms"].agg(["mean", "std"]).reindex(layers)
formal_x = np.array([case_order.index(f"F7\nL{layer}") for layer in layers])
d.errorbar(formal_x + 0.09, formal_grouped["mean"], yerr=formal_grouped["std"], fmt="D", ms=3.5,
           lw=0.9, capsize=2, color="#222222")
d.axhline(0, color="#222222", lw=0.8)
d.set_xticks(x, case_order)
d.set_ylabel("T available = A0 − A1 (ms)")
d.set_xlabel("Frozen state")
d.set_title("Positive remaining budget is not universal")
d.grid(axis="y", color="#D9DEE3", lw=0.5)
d.set_axisbelow(True)

legend_handles = [
    *[mpl.lines.Line2D([], [], color=COLORS[v], marker=MARKERS[v], linestyle="None", ms=4, label=v)
      for v in ("A0", "A1", "A2")],
    mpl.lines.Line2D([], [], color=COLORS["A1"], marker="o", linestyle="None", ms=4,
                     label="Quick paired mean ± SD"),
    mpl.lines.Line2D([], [], color="#222222", marker="D", linestyle="None", ms=4,
                     label="Formal paired mean ± SD"),
]
fig.legend(handles=legend_handles, loc="outside upper center", ncols=3, handletextpad=0.5, columnspacing=1.5)

fig.canvas.draw()
base = FIGURES / "phase_a_single_layer"
alignment = require_matplotlib_panel_alignment(
    fig, json_out=f"{base}.alignment.json", overlay_svg=f"{base}.alignment.svg",
    tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True,
    strict=True, exclude_axes=[work_axis],
)
fig.savefig(base.with_suffix(".pdf"))
fig.savefig(base.with_suffix(".svg"))
fig.savefig(base.with_suffix(".png"), dpi=300)
fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)

source = pd.concat([
    quick.assign(panel="a,c", protocol="quick"),
    formal.assign(panel="b", protocol="formal_abba"),
], ignore_index=True)
source.to_csv(FIGURES / "phase_a_single_layer_source.csv", index=False, lineterminator="\n")
quick_grouped.assign(panel="d", protocol="quick").to_csv(
    FIGURES / "phase_a_budget_paired_source.csv", index=False, lineterminator="\n"
)
print({"figure": str(base), "alignment": alignment.get("verdict", alignment.get("status")), "panels": 4})
