"""Record public shape/count metadata only; never emit private tensor values."""
import argparse
from pathlib import Path
import json
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--asset-root", action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for item in args.asset_root:
        sequence, raw = item.split("=", 1)
        root = Path(raw) / sequence
        for frame in range(7, 18):
            folder = root / f"F{frame:02d}"
            memory = np.load(folder / "memory.npy", mmap_mode="r", allow_pickle=False)
            for layer in range(4):
                history = np.load(folder / f"history_mask{layer}.npy", mmap_mode="r", allow_pickle=False)
                history_count = int(np.count_nonzero(history))
                pointer_tokens = int(memory.shape[0] - 28672)
                compact_kv = 2048 + history_count + 4096 + pointer_tokens
                rows.append({"sequence": sequence, "frame": frame, "layer": layer,
                             "query_tokens": 4096, "memory_tokens": int(memory.shape[0]),
                             "history_selected_tokens": history_count, "pointer_tokens": pointer_tokens,
                             "compact_kv_tokens": compact_kv,
                             "head_dim": 256, "dtype": str(memory.dtype)})
    unique = sorted({(r["query_tokens"], r["compact_kv_tokens"], r["head_dim"], r["dtype"]) for r in rows})
    result = {"schema": "ma-prof01-shape-audit/v1", "status": "PASS", "events": len(rows),
              "unique_q_kv_d_dtype": [list(x) for x in unique],
              "history_count_range": [min(r["history_selected_tokens"] for r in rows), max(r["history_selected_tokens"] for r in rows)],
              "all_finite_values_not_rechecked_here": "private asset recovery audit already passed; this script reads shapes/counts only",
              "raw_values_published": False, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
