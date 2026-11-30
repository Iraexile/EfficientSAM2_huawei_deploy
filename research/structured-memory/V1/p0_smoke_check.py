# Smoke checks: encoder isolation (full vs topk on unpruned frames) + mask IoU.
import numpy as np

BASE = "pc/structured_memory/p0"
for f in range(1, 7):
    a = np.load(f"{BASE}/smoke_full/ma_io/ma_f{f:03d}.npz")
    b = np.load(f"{BASE}/smoke_topk/ma_io/ma_f{f:03d}.npz")
    dc = np.abs(a["curr"] - b["curr"]).max()
    dm = np.abs(a["memory"] - b["memory"]).max()
    do = np.abs(a["out"] - b["out"]).max()
    print(f"frame {f}: max|dcurr|={dc:.3e} max|dmemory|={dm:.3e} max|dout|={do:.3e}")

a = np.load(f"{BASE}/smoke_full/video_res_masks.npz")["masks"]
b = np.load(f"{BASE}/smoke_topk/video_res_masks.npz")["masks"]
for f in range(9):
    i = (a[f] & b[f]).sum()
    u = (a[f] | b[f]).sum()
    print(f"frame {f}: IoU(topk,full)={i/u:.4f}")
