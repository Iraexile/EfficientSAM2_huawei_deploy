"""CAT-00: audit frozen Phase-B selection events and measure spatial topology."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics as st
import struct
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = REPO / "pc/structured_memory/v3_practical_u50/results/phase_b/raw/val/U50-S64"
VAL = (REPO/"pc/structured_memory/v3_feasibility_first/manifests/dataset_manifest.csv")
OUT = HERE/"evidence"
OUT.mkdir(exist_ok=True)
sha = lambda b: hashlib.sha256(b).hexdigest()
def write_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8",newline="\n")
def write_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def comp(ids,diagonal):
    unseen=set(ids); sizes=[]; fills=[]
    steps=((-1,0),(1,0),(0,-1),(0,1))
    if diagonal: steps+=((-1,-1),(-1,1),(1,-1),(1,1))
    while unseen:
        start=min(unseen); unseen.remove(start); group=[start]; stack=[start]
        while stack:
            b=stack.pop(); r,c=divmod(b,16)
            for dr,dc in steps:
                rr,cc=r+dr,c+dc
                n=rr*16+cc
                if 0<=rr<16 and 0<=cc<16 and n in unseen:
                    unseen.remove(n); stack.append(n); group.append(n)
        sizes.append(len(group))
        rr=[x//16 for x in group]; cc=[x%16 for x in group]
        fills.append(len(group)/((max(rr)-min(rr)+1)*(max(cc)-min(cc)+1)))
    return sizes,fills
def topology(ids):
    a=set(ids); c4,f4=comp(ids,False); c8,f8=comp(ids,True)
    runs=[]; gaps=[]; occupancy=[]
    for r in range(16):
        cols=sorted(x%16 for x in a if x//16==r); occupancy.append(len(cols))
        if not cols: continue
        length=1; end=cols[0]
        for c in cols[1:]:
            if c==end+1: length+=1
            else:
                runs.append(length); gaps.append(c-end-1); length=1
            end=c
        runs.append(length)
    return {
        "components4":len(c4),"components8":len(c8),
        "largest4":max(c4),"largest8":max(c8),
        "largest4_share":max(c4)/128,"largest8_share":max(c8)/128,
        "isolated4":sum(x==1 for x in c4),"isolated8":sum(x==1 for x in c8),
        "mean_component4":st.mean(c4),"mean_component8":st.mean(c8),
        "component4_hist":json.dumps(dict(sorted(Counter(c4).items()))),
        "component8_hist":json.dumps(dict(sorted(Counter(c8).items()))),
        "row_runs":len(runs),"mean_run":st.mean(runs),"max_run":max(runs),
        "run_hist":json.dumps(dict(sorted(Counter(runs).items()))),
        "row_gaps":len(gaps),"mean_gap":st.mean(gaps) if gaps else 0,
        "max_gap":max(gaps) if gaps else 0,
        "gap_hist":json.dumps(dict(sorted(Counter(gaps).items()))),
        "row_occupancy_hist":json.dumps(dict(sorted(Counter(occupancy).items()))),
        "mean_fill4":st.mean(f4),"mean_fill8":st.mean(f8),
        "weighted_fill4":sum(c4)/sum(s/f for s,f in zip(c4,f4)),
        "weighted_fill8":sum(c8)/sum(s/f for s,f in zip(c8,f8)),
        "global_fill":128/((max(x//16 for x in a)-min(x//16 for x in a)+1)*(max(x%16 for x in a)-min(x%16 for x in a)+1)),
    }
def jaccard(a,b): return len(a&b)/len(a|b)
with VAL.open(encoding="utf-8",newline="") as f:
    manifest={r["sequence"]:r for r in csv.DictReader(f) if r["subset"]=="val" and r["status"]=="PASS"}
assert len(manifest)==30 and sum(int(r["object_count"]) for r in manifest.values())==61
records=[]; events={}; audit=[]; canonical_source=None
for seq in sorted(manifest):
    folder=SOURCE/seq
    task=json.loads((folder/"task.json").read_text(encoding="utf-8"))
    summary=json.loads((folder/"run_summary.json").read_text(encoding="utf-8"))
    data=json.loads((folder/"selection_events.json").read_text(encoding="utf-8"))
    assert task==summary["task"] and summary["status"]=="PASS" and all(summary["checks"].values())
    assert task["config_id"]=="U50-S64" and task["subset"]=="val" and task["sequence"]==seq
    assert task["budgets"]==[128]*4 and task["frame_count"]==int(manifest[seq]["frame_count"])
    assert task["object_ids"]==[int(x) for x in manifest[seq]["first_frame_object_ids"].split(";")]
    assert len(data)==(task["frame_count"]-7)*len(task["object_ids"])*4
    if canonical_source is None: canonical_source=task["source_sha256"]
    assert task["source_sha256"]==canonical_source
    observed=set()
    for e in data:
        f=int(e["frame"]); oid=int(e["object_id"]); layer=int(e["layer"]); ids=e["block_ids"]
        key=(seq,f,oid,layer)
        assert key not in observed; observed.add(key)
        assert 7<=f<task["frame_count"] and oid in task["object_ids"] and layer in range(4)
        assert e["method"]=="S64" and e["block_budget"]==128 and e["selector_query_count"]==64
        assert e["formal_compact_k_projection_repeated"] is True
        assert len(ids)==128 and ids==sorted(set(ids)) and 0<=ids[0] and ids[-1]<256
        assert sha(struct.pack("<128q",*ids))==e["block_ids_sha256"]
        events[key]=(ids,e)
    expected={(seq,f,oid,l) for f in range(7,task["frame_count"]) for oid in task["object_ids"] for l in range(4)}
    assert observed==expected
    audit.append({"sequence":seq,"frames":task["frame_count"],"objects":len(task["object_ids"]),"events":len(data),
                  "selection_sha256":sha((folder/"selection_events.json").read_bytes()),
                  "task_sha256":sha((folder/"task.json").read_bytes())})
assert len(events)==14228
for key,(ids,e) in sorted(events.items()):
    seq,f,oid,l=key; m=topology(ids)
    prev=events.get((seq,f-1,oid,l)); prior=events.get((seq,f,oid,l-1))
    records.append({"sequence":seq,"frame":f,"object_id":oid,"layer":l,
                    "block_ids_sha256":e["block_ids_sha256"],
                    "temporal_jaccard_prev":jaccard(set(ids),set(prev[0])) if prev else "",
                    "layer_jaccard_prev":jaccard(set(ids),set(prior[0])) if prior else "",**m})
write_csv("topology_events.csv",records)
metrics=("components4","components8","largest4_share","largest8_share","isolated4","isolated8",
         "row_runs","mean_run","max_run","row_gaps","mean_gap","max_gap","mean_fill4","mean_fill8",
         "weighted_fill4","weighted_fill8","global_fill","temporal_jaccard_prev","layer_jaccard_prev")
video=[]
for seq in sorted(manifest):
    rs=[r for r in records if r["sequence"]==seq]
    v={"sequence":seq,"objects":int(manifest[seq]["object_count"]),"frames":int(manifest[seq]["frame_count"]),"events":len(rs)}
    for metric in metrics:
        values=[float(r[metric]) for r in rs if r[metric]!=""]
        v[metric+"_mean"]=st.mean(values) if values else ""
        v[metric+"_median"]=st.median(values) if values else ""
    video.append(v)
write_csv("topology_videos.csv",video)
ranked=sorted(video,key=lambda v:(v["largest4_share_median"],v["sequence"]))
selected=[]; tier_rows=[]
for name,group in zip(("low","mid","high"),(ranked[:10],ranked[10:20],ranked[20:])):
    mid=st.median(v["mean_run_median"] for v in group)
    tier_rows.append({"tier":name,"videos":[v["sequence"] for v in group],"four_component_median_range":[group[0]["largest4_share_median"],group[-1]["largest4_share_median"]],"row_run_median":mid})
    for klass in ("single","multi"):
        eligible=[v for v in group if (v["objects"]==1)==(klass=="single")]
        assert eligible, f"Missing {klass} in {name}"
        if name=="low": order=sorted(eligible,key=lambda v:(-v["mean_run_median"],v["sequence"]))
        elif name=="mid": order=sorted(eligible,key=lambda v:(abs(v["mean_run_median"]-mid),v["sequence"]))
        else: order=sorted(eligible,key=lambda v:(v["mean_run_median"],v["sequence"]))
        selected.append({"tier":name,"class":klass,**order[0]})
cases=[]
for v in selected:
    seq=v["sequence"]; last=int(v["frames"])-1
    eligible=[f for f in range(10,last) if all((seq,f,1,l) in events for l in range(4))]
    assert len(eligible)>=3
    targets=[eligible[0]+q*(eligible[-1]-eligible[0]) for q in (.25,.5,.75)]
    chosen=[]
    for target in targets:
        f=min((f for f in eligible if f not in chosen),key=lambda f:(abs(f-target),f))
        chosen.append(f)
    for f in chosen:
        for l in range(4):
            ids,e=events[(seq,f,1,l)]
            cases.append({"case_id":f"{seq}_f{f:05d}_o1_l{l}","tier":v["tier"],"object_class":v["class"],
                          "sequence":seq,"frame":f,"object_id":1,"layer":l,"block_ids":ids,
                          "block_ids_sha256":e["block_ids_sha256"],"source_event_file_sha256":next(x["selection_sha256"] for x in audit if x["sequence"]==seq),
                          "path":"Phase-B P0","precision":"FP32","replay_input_status":"selection_ids_only"})
assert len(cases)==72 and len({c["case_id"] for c in cases})==72
write_json("case_manifest.json",{"protocol":"CAT-00/1","source_commit":"f90cda717d4eafdda9bf111e836a4f9cdbd51a59",
                                 "selected_videos":[{"sequence":v["sequence"],"tier":v["tier"],"class":v["class"]} for v in selected],
                                 "tiers":tier_rows,"cases":cases})
source_paths={
    "protocol":"pc/structured_memory/v3_practical_u50/configs/protocol.json",
    "runner":"pc/structured_memory/v3_practical_u50/src/run_closed_loop.py",
    "adapter":"pc/structured_memory/v3_practical_u50/src/davis_runtime.py",
    "sampled_o1":"pc/structured_memory/v3_practical_u50/src/sampled_o1.py",
    "sampled_runtime":"pc/structured_memory/v3_practical_u50/src/sampled_runtime.py",
    "historical_block_selection":"pc/structured_memory/v3_layer_sensitivity/src/block_selection.py",
    "historical_runtime":"pc/structured_memory/v3_layer_sensitivity/src/runtime.py",
    "historical_closed_loop":"pc/structured_memory/v3_layer_sensitivity/src/closed_loop.py",
    "historical_replay":"pc/structured_memory/v3_layer_sensitivity/src/replay.py",
}
source_verify={}
for name,path in source_paths.items():
    commit="0da23b3c" if name in ("adapter","sampled_runtime") else "f90cda717d4eafdda9bf111e836a4f9cdbd51a59"
    content=subprocess.check_output(["git","show",f"{commit}:{path}"],cwd=REPO)
    source_verify[name]={"commit":commit,"sha256":sha(content),"matches_task":sha(content)==canonical_source[name]}
assert all(v["matches_task"] for v in source_verify.values())
write_json("provenance.json",{"status":"PASS","videos":30,"objects":61,"events":len(events),"cases":len(cases),
                               "phase_b_source_sha256":canonical_source,"source_verification":source_verify,
                               "dataset_manifest_sha256":sha((REPO/"pc/structured_memory/v3_feasibility_first/manifests/dataset_manifest.json").read_bytes()),
                               "per_video":audit,
                               "p0_not_p1":True,"no_new_model_run":True})
print(json.dumps({"videos":30,"objects":61,"events":len(events),"cases":len(cases),
                  "selected":[v["sequence"] for v in selected],
                  "global_means":{m:st.mean(float(r[m]) for r in records) for m in ("components4","components8","row_runs","largest4_share","mean_run","mean_fill4")}},ensure_ascii=False))
