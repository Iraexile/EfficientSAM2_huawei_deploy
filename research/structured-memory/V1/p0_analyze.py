# P0 acceptance analysis: read the three 18-frame traces and emit a summary json
# + console tables used by the acceptance report.
import json, os
import numpy as np

BASE = "pc/structured_memory/p0"
CFGS = ["full", "topk", "mtp"]


def load_events(cfg):
    with open(f"{BASE}/{cfg}/events.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


summary = {}
masks = {c: np.load(f"{BASE}/{c}/video_res_masks.npz")["masks"] for c in CFGS}

# ---- IoU vs full ----
ious = {}
for c in ["topk", "mtp"]:
    a, b = masks["full"], masks[c]
    per = []
    for f in range(len(a)):
        i = (a[f] & b[f]).sum()
        u = (a[f] | b[f]).sum()
        per.append(float(i / u))
    ious[c] = per
    print(f"{c}: IoU vs full per frame: " +
          " ".join(f"{v:.3f}" for v in per))
    print(f"{c}: min={min(per):.4f} mean={sum(per)/len(per):.4f}")

# ---- event statistics ----
for c in ["topk", "mtp"]:
    ev = load_events(c)
    gen = [e for e in ev if e["event"] == "mask_gen"]
    ca = [e for e in ev if e["event"] == "ca_forward"]
    ca_pruned = [e for e in ca if e["prune_active"]]
    frames_gen = sorted({e["frame"] for e in gen})
    frames_pruned = sorted({e["frame"] for e in ca_pruned})
    kept_gen = {}
    for e in gen:
        kept_gen.setdefault(e["frame"], e["kept_per_layer"])
    # per-layer kept at consumption
    kept_cons = {}
    for e in ca_pruned:
        kept_cons.setdefault((e["frame"], e["layer"]), e["kept"])
    summary[c] = {
        "frames_with_mask_gen": frames_gen,
        "frames_with_pruning": frames_pruned,
        "n_ca_forward": len(ca),
        "n_ca_pruned": len(ca_pruned),
        "gen_kept_per_layer_by_frame": {str(k): v for k, v in kept_gen.items()},
        "consumed_kept": {f"f{f}_l{l}": v for (f, l), v in sorted(kept_cons.items())},
        "iou_vs_full": ious[c],
        "iou_min": min(ious[c]),
        "iou_mean": sum(ious[c]) / len(ious[c]),
    }
    print(f"\n[{c}] mask_gen frames: {frames_gen}")
    print(f"[{c}] pruning frames : {frames_pruned}")
    print(f"[{c}] ca_forward total={len(ca)} pruned={len(ca_pruned)}")
    for f in frames_pruned:
        row = [kept_cons.get((f, l)) for l in range(4)]
        nk = [e for e in ca_pruned if e["frame"] == f and e["layer"] == 0][0]
        print(f"  frame {f}: N_k={nk['N_k']} N_k_p={nk.get('N_k_p')} "
              f"kept/layer={row}")

# consumed mask files sanity: bool length 20480
for c in ["topk", "mtp"]:
    d = f"{BASE}/{c}/masks"
    cons = sorted(f for f in os.listdir(d) if f.startswith("consume_"))
    gens = sorted(f for f in os.listdir(d) if f.startswith("gen_"))
    ok = True
    for fn in cons:
        m = np.load(os.path.join(d, fn))
        if m.dtype != np.bool_ or m.size != 5 * 4096:
            ok = False
            print(f"BAD consumed mask {c}/{fn}: {m.dtype} {m.shape}")
    print(f"[{c}] mask files: generated={len(gens)} consumed={len(cons)} "
          f"shape_ok={ok}")
    summary[c]["mask_files"] = {"generated": len(gens), "consumed": len(cons),
                                "shape_ok": ok}

with open(f"{BASE}/analysis_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("\nsummary written to", f"{BASE}/analysis_summary.json")
