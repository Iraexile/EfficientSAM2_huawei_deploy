# P0 hardening checks on the official 18-frame traces:
#  1. encoder isolation: curr identical (full vs topk/mtp) on unpruned frames 1..6
#  2. FIFO wiring: mask consumed at frame f == concat of masks generated at f-5..f-1
#  3. num_k_exclude_rope == num_obj_ptr_tokens of the same ma call
import json
import numpy as np

BASE = "pc/structured_memory/p0"

# ---- 1. encoder isolation ----
print("== encoder isolation (max|diff| of ma inputs, full vs smr) ==")
for cfg in ["topk", "mtp"]:
    worst = 0.0
    for f in range(1, 7):
        a = np.load(f"{BASE}/full/ma_io/ma_f{f:03d}.npz")
        b = np.load(f"{BASE}/{cfg}/ma_io/ma_f{f:03d}.npz")
        dc = float(np.abs(a["curr"] - b["curr"]).max())
        worst = max(worst, dc)
    print(f"full vs {cfg}: worst max|dcurr| over frames 1..6 = {worst}")

# ---- 2. FIFO wiring ----
print("\n== consumed mask == concat(generated masks of previous 5 frames) ==")
for cfg in ["topk", "mtp"]:
    bad = 0
    for f in range(7, 18):
        for l in range(4):
            cons = np.load(f"{BASE}/{cfg}/masks/consume_f{f:03d}_o0_l{l}.npy")
            gens = [np.load(f"{BASE}/{cfg}/masks/gen_f{g:03d}_o0.npz")[f"layer{l}"]
                    for g in range(f - 5, f)]
            expect = np.concatenate(gens)
            if not np.array_equal(cons, expect):
                bad += 1
                print(f"MISMATCH {cfg} f={f} l={l}")
    print(f"{cfg}: checked 11 frames x 4 layers, mismatches={bad}")

# ---- 3. num_k_exclude_rope vs num_obj_ptr_tokens ----
print("\n== num_k_exclude_rope == num_obj_ptr_tokens ==")
for cfg in ["topk", "mtp"]:
    ev = [json.loads(l) for l in open(f"{BASE}/{cfg}/events.jsonl", encoding="utf-8")]
    ma = {e["frame"]: e["num_obj_ptr_tokens"] for e in ev if e["event"] == "ma_call"}
    bad = 0
    for e in ev:
        if e["event"] == "ca_forward" and e["num_k_exclude_rope"] != ma.get(e["frame"]):
            bad += 1
    print(f"{cfg}: mismatches={bad}")
