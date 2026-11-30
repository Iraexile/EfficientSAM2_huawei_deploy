from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
A = ROOT / "analysis"
out = []

def emit(title, frame):
    out.append(f"\n## {title}\n")
    out.append(frame.to_string(index=False))

stats = pd.read_csv(A / "UNIFIED_STATS.csv")
pairs = pd.read_csv(A / "PAIRED_COMPARISONS.csv")
order = pd.read_csv(A / "ORDER_EFFECTS.csv")

emit("DATASETS", stats.groupby(["dataset", "evidence_class"]).size().reset_index(name="rows"))
emit("P31 GPU", stats[(stats.dataset == "P3.1") & (stats.metric == "gpu_ms")][["case","variant","n","mean","std_pop","min","p50","p90","p99","max","p99_over_p50"]])
emit("SM4 PAIRS LIFECYCLE", pairs[(pairs.dataset == "SM4-B") & (pairs.metric.isin(["wall_ms","gpu_ms","gather_ms","position_ms","index_ms","migration_ms","upload_ms"]))][["case","metric","a","b","n_pairs","paired_delta_mean","relative_change_mean_percent","delta_bootstrap95_low","delta_bootstrap95_high","evidence_class"]])
emit("SM4 PAIRS OTHER", pairs[pairs.dataset != "SM4-B"].groupby(["dataset","metric","evidence_class"]).size().reset_index(name="rows"))
emit("SM4 STATS INDEX", stats[(stats.dataset == "SM4-B") & (stats.metric.str.contains("index|wall", case=False, na=False))][["case","variant","metric","n","mean","p50","p90","p99","evidence_class","policy","baseline"]].head(100))
emit("P4DEEP GAP SUMMARY", pd.read_csv(A / "P4DEEP_DISPATCH_GAPS_RECOMPUTED.csv").groupby(["job","mode","previous","next"]).gap_ms.agg(["count","mean","median","max"]).reset_index())
emit("P4DEEP MICRO", pd.read_csv(A / "P4DEEP_MICRO_RECOMPUTED.csv").head(100))
emit("P31 BOUNDARY", pd.read_csv(A / "P31_RUN_BOUNDARY_COLD.csv"))

(ROOT / "analysis" / "REPORT_INPUT_DIGEST.txt").write_text("\n".join(out), encoding="utf-8", newline="\n")
print(ROOT / "analysis" / "REPORT_INPUT_DIGEST.txt")
