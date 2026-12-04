"""Render the Phase B skewing evidence from immutable evaluation summaries."""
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
COLORS = {"B0": "#69747C", "B1": "#2E6F9E", "B2": "#B65C38"}
MARKERS = {32: "o", 64: "s"}
GROUPS = [(method, rank) for method in ("B0", "B1", "B2") for rank in (32, 64)]
LABELS = [f"{method}\nr={rank}" for method, rank in GROUPS]

scores = pd.read_csv(SUMMARY / "phase_b_score_metrics.csv")
paired = pd.read_csv(SUMMARY / "phase_b_paired_b2_minus_b1.csv")
assert len(scores) == 108 and len(paired) == 36
assert not scores.isna().drop(columns=["svd_energy_retention"]).any().any()

fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 145 / 25.4), constrained_layout=True)
a, b, c, d = axes.ravel()
for label, axis in zip("abcd", axes.ravel()):
    axis.text(-0.16, 1.05, label, transform=axis.transAxes, fontsize=8, fontweight="bold", va="top")

x = np.arange(len(GROUPS), dtype=float)

def grouped_summary(axis, metric: str, ylabel: str, title: str) -> None:
    for index, (method, rank) in enumerate(GROUPS):
        values = scores[(scores["method"] == method) & (scores["rank"] == rank)][metric].to_numpy()
        assert len(values) == 18 and np.isfinite(values).all()
        axis.errorbar(index, values.mean(), yerr=values.std(ddof=1), color=COLORS[method],
                      marker=MARKERS[rank], ms=4.2, lw=1.0, capsize=2.3)
    axis.set_xticks(x, LABELS)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(axis="y", color="#D9DEE3", lw=0.5)
    axis.set_axisbelow(True)

# Panel a: primary score approximation evidence; all 18 held-out frames/layers per group.
grouped_summary(a, "score_relative_l2", "Score relative L2", "SVD coordinates reduce score error")
a.set_ylim(bottom=0)

# Panel b: per-query ranking evidence, complementary to global score magnitude.
grouped_summary(b, "query_top128_token_recall_mean", "Query Top-128 token recall", "Low-rank scores preserve local ranking")
b.set_ylim(0, 1.04)

# Panel c: condition-internal Softmax aggregation is explicitly only a diagnostic.
grouped_summary(c, "global_condition_mass_top128_block_recall", "Global Top-128 block recall",
                "Condition-mass ranking (diagnostic)")
c.set_ylim(0, 1.04)

# Panel d: paired B2-B1 changes expose the small and rank-dependent incremental effect.
for index, rank in enumerate((32, 64)):
    values = paired.loc[paired["rank"] == rank, "b2_minus_b1__score_relative_l2"].to_numpy()
    assert len(values) == 18 and np.isfinite(values).all()
    jitter = np.linspace(-0.12, 0.12, len(values))
    d.scatter(np.full(len(values), index) + jitter, values, s=10, color=COLORS["B2"],
              marker=MARKERS[rank], alpha=0.55, linewidths=0)
    d.errorbar(index, values.mean(), yerr=values.std(ddof=1), fmt="D", ms=4.5,
               color="#222222", lw=1.0, capsize=2.5, zorder=4)
d.axhline(0, color="#222222", lw=0.8)
d.set_xticks([0, 1], ["r=32", "r=64"])
d.set_ylabel("B2 − B1 score relative L2")
d.set_title("Paired gain from joint-saliency reordering")
d.grid(axis="y", color="#D9DEE3", lw=0.5)
d.set_axisbelow(True)

handles = [
    mpl.lines.Line2D([], [], color=COLORS[method], marker=MARKERS[rank], lw=0.8, ms=4,
                     label=f"{method}, r={rank}")
    for method, rank in GROUPS
]
handles.append(mpl.lines.Line2D([], [], color="#222222", marker="D", linestyle="None", ms=4,
                                label="Paired mean ± SD"))
fig.legend(handles=handles, loc="outside upper center", ncols=4, handletextpad=0.4, columnspacing=1.0)

fig.canvas.draw()
base = FIGURES / "phase_b_skewing"
alignment = require_matplotlib_panel_alignment(
    fig, json_out=f"{base}.alignment.json", overlay_svg=f"{base}.alignment.svg",
    tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
)
fig.savefig(base.with_suffix(".pdf"))
fig.savefig(base.with_suffix(".svg"))
fig.savefig(base.with_suffix(".png"), dpi=300)
fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)

scores.to_csv(FIGURES / "phase_b_skewing_source.csv", index=False, lineterminator="\n")
paired.to_csv(FIGURES / "phase_b_paired_source.csv", index=False, lineterminator="\n")
print({"figure": str(base), "alignment": alignment.get("verdict", alignment.get("status")), "panels": 4})
