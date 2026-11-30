# P1-A step 1: 8x8 Any-hit structured selection on the P0 consumed masks.
# Validates mapping correctness (window ids, token ids, order, forced-region
# semantics) BEFORE any attention replay. Frame 7 four layers first, then 7..17.
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_window_lib import (GRID, NFRAMES, TOKENS_PER_FRAME, token_window_ids,
                           mask_to_window_counts, select_windows, expand_windows,
                           structured_token_mask, theory_bytes)

BASE = "pc/structured_memory"
OUT = f"{BASE}/p1"
os.makedirs(OUT, exist_ok=True)

W = 8  # 8x8 tokens per window -> 64 windows per frame
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ---- static mapping checks ----
ids = token_window_ids(W)
check("window id range", ids.min() == 0 and ids.max() == 63,
      f"min={ids.min()} max={ids.max()}")
check("window size uniform", np.all(np.bincount(ids) == W * W),
      f"counts={np.unique(np.bincount(ids))}")
# token 0 -> window 0; token 63 (row0 last) -> window 7; token 64*8 -> window 8
check("raster->window mapping", ids[0] == 0 and ids[63] == 7 and ids[8 * GRID] == 8,
      f"ids[0]={ids[0]} ids[63]={ids[63]} ids[512]={ids[8*GRID]}")

for src in ["topk", "mtp"]:
    print(f"\n===== mask source: {src} =====")
    for layer in range(4):
        for frame in [7]:
            m = np.load(f"{BASE}/p0/{src}/masks/consume_f{frame:03d}_o0_l{layer}.npy")
            new_m, st = structured_token_mask(m, W, "anyhit")
            # ---- correctness ----
            nz = np.nonzero(new_m)[0]
            check(f"{src} f{frame} l{layer}: token ids sorted (original order)",
                  np.all(np.diff(nz) > 0), f"n={nz.size}")
            per_frame = []
            ok_recall, ok_block = True, True
            for f in range(NFRAMES):
                seg_new = new_m[f * TOKENS_PER_FRAME:(f + 1) * TOKENS_PER_FRAME]
                seg_old = m[f * TOKENS_PER_FRAME:(f + 1) * TOKENS_PER_FRAME]
                ok_recall &= bool(np.all(seg_old <= seg_new))
                ok_block &= (seg_new.sum() % (W * W) == 0)
                per_frame.append(int(seg_new.sum() // (W * W)))
            check(f"{src} f{frame} l{layer}: any-hit recall == 1.0", ok_recall)
            check(f"{src} f{frame} l{layer}: reads are whole windows",
                  ok_block, f"windows/frame={per_frame}")
            # save artifacts
            np.savez(f"{OUT}/p1a_{src}_f{frame:03d}_l{layer}_w8_anyhit.npz",
                     orig_mask=m, struct_mask=new_m,
                     token_ids=nz.astype(np.int64))
            print(f"  {src} f{frame} l{layer}: orig={st['orig_tokens']} "
                  f"read={st['read_tokens']} windows={st['sel_windows']} "
                  f"redundancy={st['redundancy']:.2f}x "
                  f"theoryKV={theory_bytes(st['read_tokens'])/1e6:.2f}MB")

# ---- aggregate stats frames 7..17 ----
print("\n===== aggregate (frames 7..17, 8x8 any-hit) =====")
for src in ["topk", "mtp"]:
    agg = {"orig_tokens": 0, "read_tokens": 0, "sel_windows": 0}
    n = 0
    for f in range(7, 18):
        for l in range(4):
            m = np.load(f"{BASE}/p0/{src}/masks/consume_f{f:03d}_o0_l{l}.npy")
            _, st = structured_token_mask(m, W, "anyhit")
            for k in agg:
                agg[k] += st[k]
            n += 1
    print(f"{src}: n={n} orig={agg['orig_tokens']} read={agg['read_tokens']} "
          f"redundancy={agg['read_tokens']/agg['orig_tokens']:.2f}x "
          f"windows/sel={agg['sel_windows']}")

fails = [c for c in checks if not c[1]]
print(f"\nchecks: {len(checks)-len(fails)}/{len(checks)} passed")
sys.exit(1 if fails else 0)
