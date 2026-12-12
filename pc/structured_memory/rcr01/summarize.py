"""Recompute RCR-01 paired and diagnostic summaries from archived evidence."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics as st

import numpy as np

E=Path(__file__).resolve().parent/"evidence"
TIMES=("total_ms","core_ms","select_ms","output_ms","feedback_qk_ms","smr_ms")

def read(name):
    with (E/(name+".csv")).open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    assert all(None not in row and None not in row.values() for row in rows)
    return rows

def quant(x):
    return dict(zip(("min","p05","p50","p95","max"),
                    np.quantile(np.asarray(x,dtype=float),[0,.05,.5,.95,1]).tolist()))

def paired(rows):
    buckets=defaultdict(list)
    for row in rows:
        key=tuple(row[x] for x in ("video","layer","baseline","candidate","round"))
        buckets[key].append(row)
    pairs=[]
    for (video,layer,base,cand,round_id),group in sorted(buckets.items()):
        group.sort(key=lambda r:int(r["slot"]))
        assert len(group)==4
        expected=(base,cand,cand,base) if round_id!="1" else (cand,base,base,cand)
        assert tuple(r["choice"] for r in group)==expected
        b=[r for r in group if r["choice"]==base]
        c=[r for r in group if r["choice"]==cand]
        row=dict(video=video,layer=int(layer),baseline=base,candidate=cand,round=int(round_id))
        for metric in TIMES:
            row[metric]=dict(base=st.mean(float(r[metric]) for r in b),
                             candidate=st.mean(float(r[metric]) for r in c))
            row[metric]["delta"]=row[metric]["base"]-row[metric]["candidate"]
        pairs.append(row)
    return pairs

def aggregate(pairs):
    output=[]
    for base,cand in sorted({(r["baseline"],r["candidate"]) for r in pairs}):
        rows=[r for r in pairs if r["baseline"]==base and r["candidate"]==cand]
        assert len(rows)==12
        item=dict(baseline=base,candidate=cand,pairs=len(rows),
                  total_wins=sum(r["total_ms"]["delta"]>0 for r in rows))
        for metric in TIMES:
            item[metric]=dict(baseline=st.mean(r[metric]["base"] for r in rows),
                              candidate=st.mean(r[metric]["candidate"] for r in rows),
                              paired_delta=quant([r[metric]["delta"] for r in rows]))
        output.append(item)
    return output

def main():
    timings=read("timing")
    errors=read("numerical")
    raw=read("recent_retention")
    assert len(timings)==528 and len(raw)==32768
    pairs=paired(timings)
    assert len(pairs)==132
    controls=json.loads((E/"controls.json").read_text(encoding="utf-8"))
    smrs=json.loads((E/"smr.json").read_text(encoding="utf-8"))
    assert len(controls)==8 and all(x["pass"] for x in controls)
    assert len(smrs)==20
    assert all(r["top204_shared"]==204 and r["top204_rank_equal"]==204 and r["raw_pass"]
               for r in smrs if r["variant"]!="q75_weighted_smr")
    ratios=[r for r in errors if r["region"]=="all"]
    gates={}
    for candidate in sorted({r["variant"] for r in ratios}):
        states=[r for r in ratios if r["variant"]==candidate]
        f=[r for r in smrs if r["variant"]==candidate]
        gates[candidate]=dict(
            states=len(states), p95_state_ratio=quant([r["p95_state_ratio"] for r in states]),
            max_state_ratio=quant([r["max_state_ratio"] for r in states]),
            local_gate_pass=sum(float(r["p95_state_ratio"])<=.01 and float(r["max_state_ratio"])<=.05 for r in states),
            top204_overlap=[r["top204_shared"] for r in f],
            ordered_positions=[r["top204_rank_equal"] for r in f])
    omitted=[]
    for video,layer,variant in sorted({(r["video"],r["layer"],r["variant"]) for r in raw}):
        items=[r for r in raw if (r["video"],r["layer"],r["variant"])==(video,layer,variant)]
        omitted.append(dict(video=video,layer=int(layer),variant=variant,
                            omitted_mass=quant([r["omitted_mass"] for r in items]),
                            worst_query=int(max(items,key=lambda r:float(r["omitted_mass"]))["query"])))
    (E/"summary.json").write_text(json.dumps(dict(timing_rows=len(timings),timing=aggregate(pairs),
        paired_rounds=pairs,gates=gates,omitted_mass=omitted),indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for row in aggregate(pairs):
        print(row["baseline"],row["candidate"],round(row["total_ms"]["baseline"],2),
              round(row["total_ms"]["candidate"],2),row["total_wins"])
    for name,result in gates.items():
        print(name,result["local_gate_pass"], result["p95_state_ratio"]["max"],result["max_state_ratio"]["max"],result["top204_overlap"])

if __name__=="__main__":
    main()
