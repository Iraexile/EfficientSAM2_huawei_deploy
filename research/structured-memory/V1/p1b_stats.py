# P1-B fast phase: mask/token-level statistics for all window x selection combos.
# Reads P0 consumed masks only; no model execution.
# Metrics: orig tokens, selected windows, read tokens, redundancy, token recall
# vs the original SMR mask, theoretical K+V bytes. Both mask sources (topk, mtp).
import os, sys, csv, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_window_lib import structured_token_mask, theory_bytes

BASE = "pc/structured_memory"
OUT = f"{BASE}/p1"
os.makedirs(OUT, exist_ok=True)

COMBOS = []
for w in [4, 8, 16]:
    COMBOS.append((w, "anyhit", None))
    for t in [0.1, 0.25, 0.5, 0.75]:
        COMBOS.append((w, "threshold", t))
    for k in [4, 8, 16, 32]:
        COMBOS.append((w, "topk", k))

rows = []
for src in ["topk", "mtp"]:
    masks = {}
    for f in range(7, 18):
        for l in range(4):
            masks[(f, l)] = np.load(
                f"{BASE}/p0/{src}/masks/consume_f{f:03d}_o0_l{l}.npy")
    for w, mode, param in COMBOS:
        agg = dict(orig=0, read=0, win=0)
        recalls = []
        for (f, l), m in masks.items():
            _, st = structured_token_mask(m, w, mode, param)
            agg["orig"] += st["orig_tokens"]
            agg["read"] += st["read_tokens"]
            agg["win"] += st["sel_windows"]
            recalls.append(st["recall"])
        n = len(masks)
        rows.append(dict(
            src=src, w=w, mode=mode, param="" if param is None else param,
            orig_tokens=agg["orig"], read_tokens=agg["read"],
            sel_windows=agg["win"],
            redundancy=round(agg["read"] / agg["orig"], 3),
            recall_min=round(min(recalls), 4),
            recall_mean=round(sum(recalls) / n, 4),
            read_tokens_per_call=round(agg["read"] / n, 1),
            theory_kv_MB=round(theory_bytes(agg["read"] / n) / 1e6, 2),
        ))

csv_path = f"{OUT}/p1b_stats.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as fo:
    wr = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)

# readable summary: per src, sorted by (w, redundancy)
for src in ["topk", "mtp"]:
    print(f"\n===== mask source: {src} =====")
    print(f"{'w':>3} {'mode':>9} {'param':>5} {'read/call':>9} {'redun':>6} "
          f"{'recall_min':>10} {'recall_mean':>11} {'KV_MB':>7}")
    for r in sorted([r for r in rows if r["src"] == src],
                    key=lambda r: (r["w"], r["redundancy"])):
        print(f"{r['w']:>3} {r['mode']:>9} {str(r['param']):>5} "
              f"{r['read_tokens_per_call']:>9} {r['redundancy']:>6} "
              f"{r['recall_min']:>10} {r['recall_mean']:>11} {r['theory_kv_MB']:>7}")
print("\nwritten", csv_path)
