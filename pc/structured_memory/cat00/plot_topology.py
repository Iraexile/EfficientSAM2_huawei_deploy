"""Plot frozen CAT-00 video topology and event distributions."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
OUT=HERE/"evidence"
with (OUT/"topology_videos.csv").open(encoding="utf-8",newline="") as f: videos=list(csv.DictReader(f))
with (OUT/"topology_events.csv").open(encoding="utf-8",newline="") as f: events=list(csv.DictReader(f))
selected={v["sequence"]:v for v in json.loads((OUT/"case_manifest.json").read_text())["selected_videos"]}
fig,ax=plt.subplots(figsize=(9,6))
for v in videos:
    x=float(v["largest4_share_median"]); y=float(v["mean_run_median"])
    mark=v["sequence"] in selected
    ax.scatter(x,y,s=100 if mark else 35,c="#df6b2d" if mark else "#5c8eaa",
               edgecolors="black" if mark else "none",marker="s" if int(v["objects"])>1 else "o")
    if mark:
        offset={"kite-surf":(-52,-13),"drift-straight":(4,11)}.get(v["sequence"],(4,3))
        ax.annotate(v["sequence"],(x,y),xytext=offset,textcoords="offset points",fontsize=8)
ax.set(xlabel="Median largest 4-neighbor component share",ylabel="Median mean row-run length (blocks)",
       title="CAT-00 Val30 topology; labeled videos form the fixed 72-case pool")
ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/"topology_video_map.png",dpi=180); plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,3.5))
for ax,key,title in zip(axs,("components4","components8","row_runs"),
                        ("4-neighbor components","8-neighbor components","Row-runs")):
    vals=[int(r[key]) for r in events]
    ax.hist(vals,bins=range(min(vals),max(vals)+2),color="#4d88ad",edgecolor="white")
    ax.set(xlabel=title,ylabel="Object-frame-layer events")
fig.tight_layout(); fig.savefig(OUT/"topology_distributions.png",dpi=180); plt.close(fig)
print("CAT-00 plots PASS")
