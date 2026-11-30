# P2-A: compare pulled device outputs against PC references (exact values+order).
# Usage: p2a_compare.py <logs_dir>/out
import os, sys, json
import numpy as np

BASE = "pc/structured_memory/p2a/data"

def main(out_dir):
    m = json.load(open(f"{BASE}/manifest.json"))
    n_ok = n_bad = n_missing = 0
    for c in m["cases"]:
        case = c["case"]
        for kind, n in [("gather", c["n_orig"]), ("pack", c["n_struct"])]:
            got_p = os.path.join(out_dir, f"{case}_{kind}.bin")
            ref_p = f"{BASE}/ref_{case}_{kind}.bin"
            if not os.path.exists(got_p):
                print(f"MISSING {case}_{kind}")
                n_missing += 1
                continue
            got = np.fromfile(got_p, dtype=np.float32)
            ref = np.fromfile(ref_p, dtype=np.float32)
            if got.shape != ref.shape:
                print(f"SHAPE {case}_{kind}: got {got.shape} ref {ref.shape}")
                n_bad += 1
                continue
            if np.array_equal(got, ref):
                n_ok += 1
            else:
                d = np.abs(got - ref)
                bad = int((d > 0).sum())
                print(f"DIFF {case}_{kind}: {bad}/{got.size} maxabs={d.max():.3e}")
                n_bad += 1
    print(f"\ncompare: ok={n_ok} diff={n_bad} missing={n_missing} "
          f"of {len(m['cases'])*2}")
    return 1 if (n_bad or n_missing) else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
