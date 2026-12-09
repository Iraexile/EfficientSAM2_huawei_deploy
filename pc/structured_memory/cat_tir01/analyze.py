"""Continuous P1 selection deltas and measured paired timing summaries."""
from __future__ import annotations
import argparse,csv,json,statistics,random
from pathlib import Path
def read_csv(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def bset(ids):
    if len(ids)!=128 or len(set(ids))!=128:raise ValueError("invalid selection")
    return sum(1<<int(x) for x in ids)
def p1_stats(roots,out):
    rows=[]
    for seq,p in roots.items():
        events=json.loads((p/"selection_events.json").read_text(encoding="utf-8"))
        bylayer={i:[] for i in range(4)}
        for e in events:bylayer[int(e["layer"])].append(e)
        for layer,ev in bylayer.items():
            ev.sort(key=lambda x:int(x["frame"]))
            if [int(x["frame"]) for x in ev]!=list(range(7,18)):raise ValueError(seq+" missing frame")
            anchor=bset(ev[0]["block_ids"]);prev=0
            for i,e in enumerate(ev):
                cur=bset(e["block_ids"]);add=(cur&~prev).bit_count();delete=(prev&~cur).bit_count()
                drift=(cur&~anchor).bit_count()
                rows.append({"sequence":seq,"frame":int(e["frame"]),"layer":layer,"initial":int(i==0),
                    "add":add,"delete":delete,"xor":(cur^prev).bit_count(),
                    "anchor_drift_add":drift,"rolling_payload_blocks":add,
                    "full_payload_blocks":128,
                    "fixed_anchor_rebuild_payload_blocks":128+drift if i else 128,
                    "fallback_32":int(i==0 or add>32)})
                prev=cur
    write_csv(out/"continuous_p1_deltas.csv",rows)
    summary={"events":len(rows),"updates":len(rows)-24,"by_layer":{},"by_video":[]}
    for layer in range(4):
        a=[x for x in rows if x["layer"]==layer];u=[x for x in a if not x["initial"]]
        summary["by_layer"][str(layer)]={"events":len(a),"mean_add":statistics.mean(x["add"] for x in u),
            "max_add":max(x["add"] for x in u),"mean_anchor_drift":statistics.mean(x["anchor_drift_add"] for x in u),
            "rolling_writes":sum(x["rolling_payload_blocks"] for x in a),
            "full_writes":128*len(a),"fixed_anchor_writes":sum(x["fixed_anchor_rebuild_payload_blocks"] for x in a),
            "fallback_32_count":sum(x["fallback_32"] for x in a)}
    for seq in roots:
        for layer in range(4):
            a=[x for x in rows if x["sequence"]==seq and x["layer"]==layer]
            summary["by_video"].append({"sequence":seq,"layer":layer,"rolling_writes":sum(x["rolling_payload_blocks"] for x in a),
                "full_writes":128*11,"mean_add":statistics.mean(x["add"] for x in a[1:]),
                "mean_anchor_drift":statistics.mean(x["anchor_drift_add"] for x in a[1:])})
    (out/"continuous_p1_deltas_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary
def performance(out):
    raw=read_csv(out/"performance_raw.csv")
    layers=read_csv(out/"performance_layer_raw.csv")
    expected=6*4*4*11
    if len(raw)!=expected or len(layers)!=expected*4:
        raise ValueError(("incomplete timing",len(raw),len(layers),expected))
    variants=("T0","T1","T2","T23")
    totals={}
    for r in raw:
        if int(r["frame"])==17:
            totals[(r["sequence"],int(r["round"]),r["mode"])]=float(r["cumulative_ms"])
    paired=[]
    for seq in sorted(set(r["sequence"] for r in raw)):
        for rd in range(4):
            t={v:totals[(seq,rd,v)] for v in variants}
            paired.append({"sequence":seq,"round":rd,**{v+"_total_ms":t[v] for v in variants},
                "T1_minus_T2_ms":t["T1"]-t["T2"],
                "T0_minus_T2_ms":t["T0"]-t["T2"],
                "T0_minus_T23_ms":t["T0"]-t["T23"],
                "T23_minus_T2_ms":t["T23"]-t["T2"]})
    write_csv(out/"paired_rounds.csv",paired)
    cumulative=[]
    for seq in sorted(set(r["sequence"] for r in raw)):
        for rd in range(4):
            for n in range(1,12):
                t={v:next(float(r["cumulative_ms"]) for r in raw if r["sequence"]==seq and int(r["round"])==rd and r["mode"]==v and int(r["online_N"])==n) for v in variants}
                cumulative.append({"sequence":seq,"round":rd,"online_N":n,
                    "T0_minus_T2_ms":t["T0"]-t["T2"],"T1_minus_T2_ms":t["T1"]-t["T2"],
                    "T0_minus_T23_ms":t["T0"]-t["T23"],"T23_minus_T2_ms":t["T23"]-t["T2"]})
    write_csv(out/"cumulative_by_n.csv",cumulative)
    video=[]
    for seq in sorted(set(r["sequence"] for r in raw)):
        a=[r for r in paired if r["sequence"]==seq]
        video.append({"sequence":seq,**{key+"_mean":statistics.mean(float(r[key]) for r in a) for key in
            ("T1_minus_T2_ms","T0_minus_T2_ms","T0_minus_T23_ms","T23_minus_T2_ms")}})
    for row in video:
        seq=row["sequence"]
        for metric in ("T0_minus_T2_ms","T1_minus_T2_ms","T0_minus_T23_ms","T23_minus_T2_ms"):
            positives={n:all(r[metric]>0 for r in cumulative if r["sequence"]==seq and r["online_N"]==n) for n in range(1,12)}
            row[metric+"_first_all_rounds_positive_N"]=next((n for n in range(1,12) if positives[n]),None)
            row[metric+"_sustained_all_rounds_positive_N"]=next((n for n in range(1,12) if all(positives[j] for j in range(n,12))),None)
    pack=[]
    for layer in range(4):
        for mode in variants:
            a=[r for r in layers if int(r["layer"])==layer and r["mode"]==mode]
            pack.append({"layer":layer,"mode":mode,"n":len(a),
                "pack_ms_mean":statistics.mean(float(r["pack_ms"]) for r in a),
                "prepare_ms_mean":statistics.mean(float(r["selector_kv_prepare_ms"]) for r in a),
                "cross_ms_mean":statistics.mean(float(r["cross_attention_ms"]) for r in a),
                "written_mean":statistics.mean(float(r["written"] or 0) for r in a)})
    write_csv(out/"per_layer_means.csv",pack)
    summary={"rows":len(raw),"layer_rows":len(layers),"paired_rounds":len(paired),"video":video,
        "mean_T1_minus_T2_ms":statistics.mean(r["T1_minus_T2_ms"] for r in paired),
        "mean_T0_minus_T2_ms":statistics.mean(r["T0_minus_T2_ms"] for r in paired),
        "mean_T0_minus_T23_ms":statistics.mean(r["T0_minus_T23_ms"] for r in paired),
        "mean_T23_minus_T2_ms":statistics.mean(r["T23_minus_T2_ms"] for r in paired),
        "T2_beats_T1_rounds":sum(r["T1_minus_T2_ms"]>0 for r in paired),
        "T2_beats_T0_rounds":sum(r["T0_minus_T2_ms"]>0 for r in paired),
        "T23_beats_T0_rounds":sum(r["T0_minus_T23_ms"]>0 for r in paired)}
    robust={}
    for metric in ("T1_minus_T2_ms","T0_minus_T2_ms","T0_minus_T23_ms","T23_minus_T2_ms"):
        vals=[float(r[metric]) for r in paired]
        video_means=[statistics.mean(float(r[metric]) for r in paired if r["sequence"]==seq) for seq in sorted(set(r["sequence"] for r in paired))]
        rng=random.Random(20261209)
        boots=sorted(statistics.mean(rng.choices(video_means,k=6)) for _ in range(10000))
        robust[metric]={"round_median_ms":statistics.median(vals),"positive_rounds":sum(v>0 for v in vals),
          "round_min_ms":min(vals),"round_max_ms":max(vals),"video_mean_median_ms":statistics.median(video_means),
          "exploratory_video_bootstrap_95_ms":[boots[250],boots[9749]],
          "mean_excluding_bike_packing_ms":statistics.mean(float(r[metric]) for r in paired if r["sequence"]!="bike-packing")}
    summary["robustness"]=robust
    (out/"performance_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary
def main():
    ap=argparse.ArgumentParser()
    for n in ("old","new","output"):ap.add_argument("--"+n,type=Path,required=True)
    ap.add_argument("--performance",action="store_true")
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    roots={"bike-packing":a.old/"bike-packing","drift-straight":a.old/"drift-straight",
      **{v:a.new/v for v in ("dog","kite-surf","goat","soapbox")}}
    p=p1_stats(roots,a.output)
    print("P1",json.dumps({"events":p["events"],"by_layer":p["by_layer"]}))
    if a.performance:
        q=performance(a.output);print("PERFORMANCE",json.dumps(q))
if __name__=="__main__":main()
