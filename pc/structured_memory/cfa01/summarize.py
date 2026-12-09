"""Summarize exported diagnostics without private model or DAVIS inputs."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
E = BASE/"evidence"
QS = (.05,.25,.5,.75,.95)

def read(name):
    with (E/(name+".csv")).open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
        assert all(None not in row and None not in row.values() for row in rows), name
        return rows

def summary(rows, metrics):
    result = {"count":len(rows)}
    for field in metrics:
        samples=np.array([float(row[field]) for row in rows])
        result[field]=dict(zip(("p05","p25","p50","p75","p95","max"),
                               [*np.quantile(samples,QS).tolist(),samples.max()]))
    return result

def grouped(rows, keys, metrics):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return [{**dict(zip(keys,ids)),**summary(group,metrics)} for ids,group in sorted(groups.items())]

def cfa00():
    old=json.loads((BASE.parent/"cfa00/evidence/layer_diagnostics.json").read_text(encoding="utf-8"))
    assert len([r for r in old if r["path"]=="self"])==72
    rows=[]
    for row in old:
        if row["path"]!="self":
            continue
        m=row["metrics"]
        rows.append(dict(video=row["video"],frame=row["frame"],layer=row["layer"],
                         adjacent=m["attn_local"][1],far=m["attn_nonlocal"][1],
                         top16=m["sampled_attention_top16_energy"]))
    return rows

def main():
    queries,pairs,tiles,strategies,costs=(read(x) for x in ("query","pair","tile","strategy","cost"))
    manifest=json.loads((E/"sample_manifest.json").read_text(encoding="utf-8"))
    maps=json.loads((E/"maps.json").read_text(encoding="utf-8"))
    assert len(manifest["cases"])==18 and len(maps)==144
    assert sum(len(c["files"]) for c in manifest["cases"])==234
    for count,rows in ((55296,queries),(331776,pairs),(6912,tiles),(61440,strategies),(432,costs)):
        assert len(rows)==count,(len(rows),count)
    tq=("tokens","blocks","token_block_cover","bbox_area","components","dist_p50","dist_p90","local_mass","normalized_entropy","block_mass")
    pv=("cosine","jaccard","weighted_jaccard","common_mass_q","common_mass_other","union","intersect")
    tv=("union","intersection","reuse","union_mass_min","extra_fraction")
    sv=("mass","recall","precision","relative_delta","error_over_residual")
    cv=("acquire_scores_ms","block_reduce_ms","update_maps_ms","query_lookup_ms")
    stages=grouped(strategies,("video","frame","layer","size","strategy"),sv)
    temporal=[g for g in stages if g["strategy"]=="temporal"]
    assert all(row["frame"]=="8" and row["source_frame"]=="7" for row in strategies if row["strategy"]=="temporal")
    assert all(int(r["loaded_blocks"])*int(r["size"])**2==1024 for r in strategies)
    counter=[]
    for layer in range(4):
        cohort=[r for r in pairs if r["layer"]==str(layer) and r["size"]=="4" and r["relation"]=="adjacent"
                and r["support"]=="top_budget" and float(r["cosine"])>=.95]
        counter.extend(sorted(cohort,key=lambda r:float(r["jaccard"]))[:3])
    projected=[]
    for row in maps:
        a=row["region_ids"]
        counts=len(set(b for m in a for b in m))
        projected.append(dict(video=row["video"],frame=row["frame"],layer=row["layer"],size=row["size"],
            unique_projected_tokens=counts*row["size"]**2,
            logical_tile_load_bytes=sum(len(b) for b in a)*row["size"]**2*2*256*4,
            map_uint16_bytes=sum(len(b) for b in a)*2))
    costs_all=summary(costs,cv)
    old=cfa00()
    result=dict(files={kind:len(rows) for kind,rows in zip(("query","pair","tile","strategy","cost"),(queries,pairs,tiles,strategies,costs))},
        old_recheck=grouped(old,("layer",),("adjacent","far","top16")),old_cases=old,
        query=grouped(queries,("layer","size","threshold"),tq),
        query_video=grouped(queries,("video","layer","size","threshold"),tq),
        pairs=grouped(pairs,("layer","size","relation","support"),pv),
        high_cosine=grouped([r for r in pairs if float(r["cosine"])>=.95],("layer","size","relation","support"),pv),
        tiles=grouped(tiles,("layer","size","threshold"),tv),
        strategies=grouped([r for r in strategies if r["frame"]=="8"],("layer","size","strategy"),sv),
        stages=stages,regions=grouped([r for r in strategies if r["frame"]=="8"],
                  ("layer","size","strategy","region"),sv),
        costs=costs_all, costs_by_size=grouped(costs,("size",),cv),
        counterexamples=counter,worst_temporal=sorted([r for r in strategies if r["strategy"]=="temporal"],
                                                   key=lambda r:float(r["mass"]))[:12],
        projections=projected,projection_summary=grouped(projected,("layer","size"),("unique_projected_tokens",)),
        temporal_gates=dict(strata=len(temporal),pass_count=sum(
            g["mass"]["p05"]>=.99 and g["error_over_residual"]["p95"]<=.01 for g in temporal),
            mass_pass=sum(g["mass"]["p05"]>=.99 for g in temporal),
            error_pass=sum(g["error_over_residual"]["p95"]<=.01 for g in temporal)))
    (E/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(result["files"], result["temporal_gates"])

if __name__=="__main__":
    main()
