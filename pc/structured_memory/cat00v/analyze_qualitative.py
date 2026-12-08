"""Descriptive metrics supporting CAT-00V qualitative reading; no new model data."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
CAT00 = HERE.parent / "cat00" / "evidence"
OUT = HERE / "evidence"
with (CAT00 / "topology_events.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    r["frame"] = int(r["frame"]); r["object_id"] = int(r["object_id"]); r["layer"] = int(r["layer"])
    for k in ("components4", "largest4", "largest4_share", "row_runs", "mean_run", "mean_fill4", "isolated4"):
        r[k] = float(r[k])
    r["component4_hist"] = {int(k): int(v) for k, v in json.loads(r["component4_hist"]).items()}
    for k in ("temporal_jaccard_prev", "layer_jaccard_prev"):
        r[k] = float(r[k]) if r[k] else None

def key(r): return f"{r['sequence']}/F{r['frame']:05d}/O{r['object_id']}/L{r['layer']}"
def summary(values):
    values = sorted(values)
    return {"n": len(values), "mean": st.mean(values), "median": st.median(values),
            "p10": values[round(.1 * (len(values)-1))], "p90": values[round(.9 * (len(values)-1))],
            "min": values[0], "max": values[-1]}

sizes = []
for r in rows:
    ss = sorted((s for s, n in r["component4_hist"].items() for _ in range(n)), reverse=True)
    r["_sizes"] = ss
    sizes.append(ss)

result = {
    "dominant_component": {
        "largest4_share": summary([r["largest4_share"] for r in rows]),
        "fraction_share_ge_0p50": sum(r["largest4_share"] >= .5 for r in rows) / len(rows),
        "fraction_share_ge_0p75": sum(r["largest4_share"] >= .75 for r in rows) / len(rows),
        "fraction_single_component": sum(r["components4"] == 1 for r in rows) / len(rows),
        "lowest_share_examples": [key(r) for r in sorted(rows, key=lambda r: (r["largest4_share"], r["components4"]))[:12]],
    },
    "secondary_components": {
        "fraction_second_at_least_half_largest": sum(len(s) > 1 and s[1] >= .5*s[0] for s in sizes) / len(sizes),
        "fraction_second_at_least_16_blocks": sum(len(s) > 1 and s[1] >= 16 for s in sizes) / len(sizes),
        "fraction_at_least_10_components": sum(r["components4"] >= 10 for r in rows) / len(rows),
        "fraction_isolated_blocks_ge_8": sum(r["isolated4"] >= 8 for r in rows) / len(rows),
        "comparable_multi_region_examples": [key(r) for r in sorted(rows, key=lambda r: (-(r["_sizes"][1] if len(r["_sizes"])>1 else 0), r["largest4_share"]))[:12]],
    },
    "spatial_patterns": {
        "components4": summary([r["components4"] for r in rows]),
        "row_runs": summary([r["row_runs"] for r in rows]),
        "mean_run": summary([r["mean_run"] for r in rows]),
        "mean_fill4": summary([r["mean_fill4"] for r in rows]),
        "longest_mean_run_examples": [key(r) for r in sorted(rows, key=lambda r: (-r["mean_run"], r["row_runs"]))[:12]],
        "highest_component_examples": [key(r) for r in sorted(rows, key=lambda r: (-r["components4"], r["largest4_share"]))[:12]],
    },
    "temporal": {},
    "layers": {},
}
temporal = [r for r in rows if r["temporal_jaccard_prev"] is not None]
result["temporal"] = {"jaccard": summary([r["temporal_jaccard_prev"] for r in temporal]),
                      "fraction_below_0p50": sum(r["temporal_jaccard_prev"] < .5 for r in temporal)/len(temporal),
                      "fraction_below_0p70": sum(r["temporal_jaccard_prev"] < .7 for r in temporal)/len(temporal),
                      "lowest_examples": [key(r) for r in sorted(temporal, key=lambda r: r["temporal_jaccard_prev"])[:20]]}
layer = [r for r in rows if r["layer_jaccard_prev"] is not None]
result["layers"]["adjacent_jaccard"] = summary([r["layer_jaccard_prev"] for r in layer])
result["layers"]["fraction_below_0p40"] = sum(r["layer_jaccard_prev"] < .4 for r in layer)/len(layer)
result["layers"]["lowest_examples"] = [key(r) for r in sorted(layer, key=lambda r: r["layer_jaccard_prev"])[:20]]
for l in range(4):
    rr = [r for r in rows if r["layer"] == l]
    result["layers"][f"L{l}"] = {"largest4_share_mean": st.mean(r["largest4_share"] for r in rr),
                                  "components4_mean": st.mean(r["components4"] for r in rr),
                                  "row_runs_mean": st.mean(r["row_runs"] for r in rr)}
by_video = defaultdict(list)
for r in rows: by_video[r["sequence"]].append(r)
video = {}
for seq, rr in sorted(by_video.items()):
    tt = [r["temporal_jaccard_prev"] for r in rr if r["temporal_jaccard_prev"] is not None]
    video[seq] = {"largest4_share_mean": st.mean(r["largest4_share"] for r in rr),
                  "components4_mean": st.mean(r["components4"] for r in rr),
                  "row_runs_mean": st.mean(r["row_runs"] for r in rr),
                  "temporal_jaccard_mean": st.mean(tt)}
result["videos"] = video
result["video_extremes"] = {
    "lowest_dominance": sorted(video, key=lambda s: video[s]["largest4_share_mean"])[:5],
    "highest_dominance": sorted(video, key=lambda s: -video[s]["largest4_share_mean"])[:5],
    "most_components": sorted(video, key=lambda s: -video[s]["components4_mean"])[:5],
    "least_temporal_stability": sorted(video, key=lambda s: video[s]["temporal_jaccard_mean"])[:8],
}
(OUT / "qualitative_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)+"\n", encoding="utf-8", newline="\n")
print(json.dumps(result, ensure_ascii=False))
