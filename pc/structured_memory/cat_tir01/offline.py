"""CAT-TIR-01: deterministic P0 topology and update-cost accounting."""
import argparse,csv,json,statistics
from pathlib import Path
VIDEOS=("dog","bike-packing","drift-straight","kite-surf","goat","soapbox")
def bits(ids):
    if len(ids)!=128 or len(set(ids))!=128 or min(ids)<0 or max(ids)>255:
        raise ValueError("invalid 128-of-256 selection")
    return sum(1<<i for i in ids)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    groups={};records=[]
    for p in sorted(a.raw.glob("*/selection_events.json")):
        seq=p.parent.name
        for e in json.loads(p.read_text(encoding="utf-8")):
            if e.get("event")!="condition_select":continue
            key=(seq,int(e["object_id"]),int(e["layer"]))
            groups.setdefault(key,[]).append((int(e["frame"]),bits(e["block_ids"])))
    for (seq,obj,layer),events in sorted(groups.items()):
        events.sort()
        if len(set(f for f,_ in events))!=len(events):raise ValueError("duplicate frame")
        anchor=events[0][1];prev=None
        for index,(frame,cur) in enumerate(events):
            add=(cur & ~(prev if prev is not None else 0)).bit_count()
            delete=((prev if prev is not None else 0)&~cur).bit_count()
            drift_add=(cur&~anchor).bit_count()
            drift_delete=(anchor&~cur).bit_count()
            rec=dict(sequence=seq,object_id=obj,layer=layer,frame=frame,index=index,
                rolling_add=add,rolling_delete=delete,rolling_xor=(cur^(prev if prev is not None else 0)).bit_count(),
                anchor_add=drift_add,anchor_delete=drift_delete,
                fixed_anchor_rebuild_writes=128+drift_add if index else 128,
                full_rebuild_writes=128,rolling_writes=add,
                is_consecutive=bool(prev is not None and frame==events[index-1][0]+1))
            for th in (8,16,32,64):
                rec["hybrid_writes_"+str(th)]=128 if index==0 or add>th else add
                rec["hybrid_rebuild_"+str(th)]=int(index==0 or add>th)
            records.append(rec);prev=cur
    fields=list(records[0])
    with (a.output/"p0_frames.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    summary={"events":len(records),"sequences":len(groups),"scope":"P0 topology; no physical transfer or latency inference",
        "per_layer":{},"per_video":[]}
    for layer in range(4):
        rows=[r for r in records if r["layer"]==layer];updates=[r for r in rows if r["index"]>0]
        summary["per_layer"][str(layer)]={
            "events":len(rows),"updates":len(updates),
            "rolling_add_mean":statistics.mean(r["rolling_add"] for r in updates),
            "rolling_add_p90":sorted(r["rolling_add"] for r in updates)[int(.9*(len(updates)-1))],
            "rolling_add_max":max(r["rolling_add"] for r in updates),
            "anchor_drift_add_mean":statistics.mean(r["anchor_add"] for r in updates),
            "anchor_drift_add_p90":sorted(r["anchor_add"] for r in updates)[int(.9*(len(updates)-1))],
            "exact_same":sum(r["rolling_add"]==0 for r in updates),
            "over_32":sum(r["rolling_add"]>32 for r in updates),
            "full_writes":sum(r["full_rebuild_writes"] for r in rows),
            "rolling_writes":sum(r["rolling_writes"] for r in rows),
            "fixed_anchor_writes":sum(r["fixed_anchor_rebuild_writes"] for r in rows),
            "hybrid_32_writes":sum(r["hybrid_writes_32"] for r in rows),
            "hybrid_32_rebuilds":sum(r["hybrid_rebuild_32"] for r in rows)}
    for seq in sorted(set(k[0] for k in groups)):
        for layer in range(4):
            rows=[r for r in records if r["sequence"]==seq and r["layer"]==layer]
            if not rows:continue
            summary["per_video"].append(dict(sequence=seq,layer=layer,events=len(rows),
                rolling_add_mean=statistics.mean(r["rolling_add"] for r in rows[1:]) if len(rows)>1 else None,
                anchor_drift_mean=statistics.mean(r["anchor_add"] for r in rows[1:]) if len(rows)>1 else None,
                rolling_writes=sum(r["rolling_writes"] for r in rows),
                full_writes=128*len(rows)))
    (a.output/"p0_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"events":len(records),"groups":len(groups),"per_layer":summary["per_layer"]},ensure_ascii=False))
if __name__=="__main__":main()
