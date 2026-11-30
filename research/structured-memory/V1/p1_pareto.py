# P1 Pareto aggregation + figure.
# Panel A: mask-level recall vs redundancy for all scanned combos.
# Panel B: closed-loop mean IoU vs theoretical KV bytes/call, with P0 references.
import os, sys, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "pc/structured_memory/p1"
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- load mask-level stats ----------
stats = list(csv.DictReader(open(f"{BASE}/p1b_stats.csv", encoding="utf-8")))

# ---------- load replay results ----------
replay = {}
for fn in os.listdir(BASE):
    if fn.startswith("replay_") and fn.endswith(".json"):
        tag = fn[len("replay_"):-len(".json")]
        rows = json.load(open(os.path.join(BASE, fn), encoding="utf-8"))
        replay[tag] = rows

# ---------- closed loop ----------
closed = {}
for tag in os.listdir(f"{BASE}/closed"):
    p = f"{BASE}/closed/{tag}/summary.json"
    if os.path.exists(p):
        closed[tag] = json.load(open(p, encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

# ---- Panel A ----
ax = axes[0]
for src, mk, color in [("topk", "o", "#d62728"), ("mtp", "s", "#1f77b4")]:
    xs = [float(r["redundancy"]) for r in stats if r["src"] == src]
    ys = [float(r["recall_mean"]) for r in stats if r["src"] == src]
    ws = [int(r["w"]) for r in stats if r["src"] == src]
    for w, mkw in [(4, "o"), (8, "s"), (16, "^")]:
        xx = [x for x, w2 in zip(xs, ws) if w2 == w]
        yy = [y for y, w2 in zip(ys, ws) if w2 == w]
        ax.scatter(xx, yy, marker=mkw, s=45, alpha=0.75,
                   label=f"{src} w={w}", c=color)
ax.axhline(1.0, color="gray", lw=0.5, ls="--")
ax.set_xlabel("redundancy = structured read tokens / original SMR tokens")
ax.set_ylabel("token recall vs original SMR (mean)")
ax.set_title("A. Mask-level scan (54 combos x 2 mask sources)")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)

# ---- Panel B ----
ax = axes[1]
KB = 2 * 256 * 4 / 1e6  # MB per K+V token
points = []
# P0 references (per-call pruned-region tokens: topk=1020, mtp=mean, full=20480)
p0_topk_iou = 0.9870
p0_mtp_iou = 0.9904
ax.scatter([1020 * KB], [p0_topk_iou], marker="*", s=200, c="#d62728",
           label="orig Top-K SMR (P0)")
ax.scatter([2988 * KB], [p0_mtp_iou], marker="*", s=200, c="#1f77b4",
           label="orig MTP SMR (P0)")
ax.scatter([20480 * KB], [1.0], marker="*", s=200, c="gray",
           label="Full attention (P0)")
for tag, s in closed.items():
    ev = s["events"]
    n_struct = np.mean([e["n_struct"] for e in ev]) if ev else 0
    iou = s["iou_vs"]["full"]["mean"]
    src = s["masksrc"]
    color = "#d62728" if src == "topk" else "#1f77b4"
    ax.scatter([n_struct * KB], [iou], s=90, c=color,
               edgecolors="k", zorder=5)
    offsets = {"w4_anyhit_topk": (6, -14), "w8_anyhit_topk": (6, -14),
               "w4_threshold_0.1_topk": (-70, 8), "w4_anyhit_mtp": (6, 6),
               "w4_threshold_0.1_mtp": (-80, -14), "w8_anyhit_mtp": (-80, 6)}
    ax.annotate(tag.replace("_" + src, ""), (n_struct * KB, iou),
                textcoords="offset points",
                xytext=offsets.get(tag, (6, -10)), fontsize=8)
    points.append(dict(tag=tag, tokens=float(n_struct),
                       MB=float(n_struct * KB), iou_mean=iou,
                       iou_min=s["iou_vs"]["full"]["min"],
                       masksrc=src,
                       sel_ms=s["sel_time_total_ms"]))
ax.set_xlabel("theoretical KV bytes per pruned call (MB, fp32 C=256, K+V)")
ax.set_ylabel("closed-loop mean IoU vs Full (18 frames)")
ax.set_title("B. Closed-loop candidates vs P0 references")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3)
ax.set_ylim(0.96, 1.005)

plt.tight_layout()
plt.savefig(f"{BASE}/pareto.png", dpi=150)
print("saved", f"{BASE}/pareto.png")

# ---------- text summary for the report ----------
out = dict(closed_points=points)
for tag, rows in replay.items():
    rel = [r["relL2"] for r in rows]
    t_o = [r["t_orig_ms"] for r in rows]
    t_s = [r["t_struct_ms"] for r in rows]
    out.setdefault("replay", {})[tag] = dict(
        relL2_mean=sum(rel) / len(rel), relL2_max=max(rel),
        t_orig_ms=sum(t_o) / len(t_o), t_struct_ms=sum(t_s) / len(t_s),
        n=len(rows))
json.dump(out, open(f"{BASE}/pareto_summary.json", "w", encoding="utf-8"), indent=1)
for tag, v in out.get("replay", {}).items():
    print(f"replay {tag}: relL2={v['relL2_mean']:.4f} t_orig={v['t_orig_ms']:.2f}ms "
          f"t_struct={v['t_struct_ms']:.2f}ms")
for p in points:
    print(f"closed {p['tag']}: {p['tokens']:.0f} tok {p['MB']:.2f}MB "
          f"IoU mean={p['iou_mean']:.4f} min={p['iou_min']:.4f} "
          f"sel_overhead={p['sel_ms']:.0f}ms")
