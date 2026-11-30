# P2-A data prep: real token/window index files + PC reference outputs for the
# Mate 80 Vulkan microbenchmarks. Pure numpy, no model execution.
#
# Memory buffer on device is generated from an integer formula identical to this
# one, so gather/pack outputs must match these references bit-exactly (pure copy).
import os, sys, json, hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_window_lib import (GRID, NFRAMES, TOKENS_PER_FRAME, mask_to_window_counts,
                           select_windows, expand_windows, structured_token_mask,
                           window_token_ids)

BASE = "pc/structured_memory"
OUT = f"{BASE}/p2a/data"
os.makedirs(OUT, exist_ok=True)

DIM = 256
TOTAL_TOKENS = NFRAMES * TOKENS_PER_FRAME  # 20480 pruned region

# candidates: (tag, mask_src, w, mode, param)
CANDIDATES = [
    ("w4thr01_topk", "topk", 4, "threshold", 0.1),
    ("w4thr01_mtp", "mtp", 4, "threshold", 0.1),
    ("w8anyhit_mtp", "mtp", 8, "anyhit", None),
]
FRAMES = [7, 12, 17]          # representative subset
LAYERS = [0, 1, 2, 3]


def mem_value(i, c):
    # exact same formula must be implemented in the device kernel (integers only)
    return ((i * 131 + c * 7) % 1024) / 1024.0


def gen_memory():
    i = np.arange(TOTAL_TOKENS, dtype=np.int64)[:, None]
    c = np.arange(DIM, dtype=np.int64)[None, :]
    return (((i * 131 + c * 7) % 1024).astype(np.float32) / np.float32(1024.0))


manifest = {"dim": DIM, "nframes_mem": NFRAMES, "tokens_per_frame": TOKENS_PER_FRAME,
            "total_tokens": TOTAL_TOKENS, "grid": GRID,
            "mem_formula": "mem[i,c] = ((i*131 + c*7) % 1024) / 1024.0 (fp32)",
            "cases": []}

mem = None  # lazily generated per case to keep memory small

for tag, src, w, mode, param in CANDIDATES:
    for f in FRAMES:
        for l in LAYERS:
            m = np.load(f"{BASE}/p0/{src}/masks/consume_f{f:03d}_o0_l{l}.npy")
            struct_m, st = structured_token_mask(m, w, mode, param)
            orig_ids = np.nonzero(m)[0].astype(np.int32)
            struct_ids = np.nonzero(struct_m)[0].astype(np.int32)
            # window ids global: frame_in_mem * nwin + wid, per memory frame
            win_ids, win_counts = [], []
            wti = window_token_ids(w)
            ordered = []
            for fm in range(NFRAMES):
                seg = m[fm * TOKENS_PER_FRAME:(fm + 1) * TOKENS_PER_FRAME]
                counts = mask_to_window_counts(seg, w)
                win = select_windows(counts, mode, param)
                nwin = (GRID // w) ** 2
                ids = np.nonzero(win)[0]
                win_ids.append((ids + fm * nwin).astype(np.int32))
                win_counts.append(len(ids))
                for wid in ids:
                    ordered.append(wti[wid] + fm * TOKENS_PER_FRAME)
            win_ids = np.concatenate(win_ids)
            ordered_ids = (np.concatenate(ordered).astype(np.int64)
                           if ordered else np.zeros(0, dtype=np.int64))
            # window-major order selects exactly the same token SET as struct mask
            assert np.array_equal(np.sort(ordered_ids),
                                  np.sort(struct_ids.astype(np.int64)))
            case = f"{tag}_f{f:02d}_l{l}"
            orig_ids.tofile(f"{OUT}/{case}_orig.idx")
            struct_ids.tofile(f"{OUT}/{case}_struct.idx")
            np.array(win_counts, dtype=np.int32).tofile(f"{OUT}/{case}_wincnt.bin")
            win_ids.tofile(f"{OUT}/{case}_win.idx")
            # references
            if mem is None:
                mem = gen_memory()
            ref_g = mem[orig_ids.astype(np.int64)]
            ref_p = mem[ordered_ids]  # window-major compact order (device layout)
            ref_g.tofile(f"{OUT}/ref_{case}_gather.bin")
            ref_p.tofile(f"{OUT}/ref_{case}_pack.bin")
            manifest["cases"].append(dict(
                case=case, tag=tag, mask_src=src, frame=f, layer=l,
                w=w, mode=mode, param=param,
                n_orig=int(orig_ids.size), n_struct=int(struct_ids.size),
                n_windows=int(win_ids.size),
                win_counts=win_counts,
                files=[f"{case}_orig.idx", f"{case}_struct.idx",
                       f"{case}_win.idx", f"{case}_wincnt.bin",
                       f"ref_{case}_gather.bin", f"ref_{case}_pack.bin"]))
            print(f"{case}: n_orig={orig_ids.size} n_struct={struct_ids.size} "
                  f"n_win={win_ids.size}")

# self-check: window expansion == struct ids
for c in manifest["cases"]:
    assert c["n_struct"] == c["n_windows"] * c["w"] * c["w"], c["case"]

with open(f"{OUT}/manifest.json", "w", encoding="utf-8") as fo:
    json.dump(manifest, fo, indent=1)
print(f"\ncases={len(manifest['cases'])} written to {OUT}")
