"""Theory-only Query sparsity scenarios; does not implement or validate an algorithm."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
src = pd.read_csv(HERE / "theory_stage_details.csv")
rows = []
for case, g in src.groupby("case", sort=False):
    cross = g[g.stage == "cross_sdpa"]
    self_sdpa = g[g.stage == "self_sdpa"]
    if cross.empty:
        raise ValueError(f"{case}: missing cross_sdpa")
    c = cross.iloc[0]
    self_flops = float(self_sdpa.flops.sum())
    original = float(cross.flops.sum())
    row = {
        "case": case, "group": c.group, "frame": c.frame, "layer": c.layer,
        "nq_original": int(c.nq), "nk": int(c.nk), "dtype": c.dtype,
        "cross_sdpa_original_gflops": original / 1e9,
        "all_sdpa_original_gflops": (original + self_flops) / 1e9,
        "scope": "Cross SDPA QK^T + Attention*V only; K/V and all other stages unchanged",
    }
    for keep in (0.5, 0.25, 0.1):
        tag = int(keep * 100)
        new_cross = original * keep
        row[f"nq_keep_{tag}pct"] = int(c.nq * keep)
        row[f"cross_sdpa_keep_{tag}pct_gflops"] = new_cross / 1e9
        row[f"cross_sdpa_reduction_{tag}pct"] = (1 - keep) * 100
        row[f"all_sdpa_keep_{tag}pct_gflops"] = (new_cross + self_flops) / 1e9
        row[f"all_sdpa_reduction_{tag}pct"] = 100 * (original - new_cross) / (original + self_flops) if original + self_flops else 100 * (1 - keep)
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(HERE / "query_sparsity_theory.csv", index=False)
print(out[["case", "nq_original", "nk", "cross_sdpa_original_gflops",
           "cross_sdpa_keep_50pct_gflops", "cross_sdpa_keep_25pct_gflops",
           "cross_sdpa_keep_10pct_gflops"]].to_string(index=False))
