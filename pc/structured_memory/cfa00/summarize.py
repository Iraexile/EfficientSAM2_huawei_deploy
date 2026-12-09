"""Recompute CFA-00 aggregates from public diagnostics and ABBA samples."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics as st

E = Path(__file__).resolve().parent / "evidence"

def read(name):
    return json.loads((E / name).read_text(encoding="utf-8"))

def med(rows, key, index=1):
    return st.median(row["metrics"][key][index] for row in rows)

def get_abba(name, dimensions):
    grouped = defaultdict(list)
    with (E / name).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[tuple(row[key] for key in dimensions)].append(row)
    result = defaultdict(list)
    for key, rows in grouped.items():
        rows = sorted(rows, key=lambda row: int(row["slot"]))
        assert [int(row["slot"]) for row in rows] == [0,1,2,3]
        assert rows[0]["variant"] == rows[3]["variant"] == "dense"
        assert rows[1]["variant"] == rows[2]["variant"] != "dense"
        d,c,b,a = (float(row["ms"]) for row in rows)
        result[key[-2]].append(dict(video=key[0],round=int(key[-1]),dense=(d+a)/2,candidate=(b+c)/2))
    for key, rows in result.items():
        assert len(rows)==9 and len({row["video"] for row in rows})==3
    return {key:dict(mean_dense=st.mean(row["dense"] for row in rows),
                     mean_candidate=st.mean(row["candidate"] for row in rows),
                     median_delta=st.median(row["dense"]-row["candidate"] for row in rows),
                     wins=sum(row["dense"]>row["candidate"] for row in rows),rounds=rows)
            for key,rows in result.items()}

def main():
    raw=read("layer_diagnostics.json")
    temp=read("temporal_diagnostics.json")
    reg=read("region_diagnostics.json")
    assert len(raw)==144 and len(temp)==48 and len(reg)==72
    assert sum(len(x["files"]) for x in read("sample_manifest.json"))==234
    layers=[]
    for kind in ("self","cross"):
        for l in range(4):
            rows=[r for r in raw if r["path"]==kind and r["layer"]==l]
            seq=[r for r in temp if r["path"]==kind and r["layer"]==l]
            layer=dict(path=kind,layer=l,n=len(rows),local_q=med(rows,"q_local"),
                       far_q=med(rows,"q_nonlocal"),local_attn=med(rows,"attn_local"),
                       far_attn=med(rows,"attn_nonlocal"),local_update_err=med(rows,"update_relative_local"),
                       q_error_correlation=st.median(r["metrics"]["q_cos_vs_local_update_error"] for r in rows),
                       q_top16_energy=st.median(r["metrics"]["sampled_q_top16_energy"] for r in rows),
                       attn_top16_energy=st.median(r["metrics"]["sampled_attention_top16_energy"] for r in rows),
                       attn_participation_rank=st.median(r["metrics"]["sampled_attention_participation_rank"] for r in rows),
                       unique_q_min=min(r["metrics"]["unique_q"] for r in rows),
                       temporal_same_q=med(seq,"same_q_cos"),temporal_best_q=med(seq,"best_local_q_cos"),
                       temporal_same_update=med(seq,"same_update_rel"),temporal_best_update=med(seq,"best_local_update_rel"))
            if kind=="self":
                layer.update(local_window_mass=med(rows,"local_radius4_mass"),
                             local_window_p95_error=med(rows,"local_radius4_preprojection_error",2))
            layers.append(layer)
    window_fails=[r for r in raw if r["path"]=="self" and
                  (r["metrics"]["local_radius4_mass"][0]<.99 or
                   r["metrics"]["local_radius4_preprojection_error"][2]>.01)]
    counter=[]
    for kind in ("self","cross"):
        rows=[{**{k:r[k] for k in ("video","frame","layer","path")},**a}
              for r in raw if r["path"]==kind for a in r["counterexamples"] if "q_cosine" in a]
        counter.extend(sorted(rows,key=lambda a:a["update_rel_l2"],reverse=True)[:3])
    high=[r for r in reg if r.get("count")]
    region={}
    for name in ("interior","boundary","background"):
        rows=[r for r in high if r["region"]==name]
        region[name]=dict(strata=len(rows),median_p95_error=st.median(r["error_p95"] for r in rows),
            worst=max(rows,key=lambda r:r["worst_error"]),
            worst_low_update=max(rows,key=lambda r:r["bottom_residual_decile_max_error"]))
    tests={}
    for mode in ("capture","self_sdpa","cross_tile"):
        rows=[r for r in read("numerical.json") if r["mode"]==mode]
        expected=72 if mode=="capture" else 12
        assert len(rows)==expected
        tests[mode]=dict(rows=len(rows),ma_bitwise=sum(r["ma"]["bitwise"] for r in rows),
                         block_equal=sum(r["block_equal"] for r in rows))
        for metric in ("ma","cross","self_update","recent","recent_v"):
            if metric in rows[0]:
                tests[mode][metric]=dict(max_abs=max(r[metric]["max_abs"] for r in rows),
                    failed=sum(not r[metric]["pass"] for r in rows),
                    nonfinite=sum(r[metric]["nonfinite"] for r in rows),
                    bitwise=sum(r[metric]["bitwise"] for r in rows))
        if mode!="capture":
            tests[mode].update(smr_set=sum(r["smr_set"] for r in rows),smr_order=sum(r["smr_order"] for r in rows))
    result=dict(layers=layers,window_failures=len(window_fails),similar_query_counterexamples=counter,
        regions=region,numerical=tests,serial=get_abba("timing.csv",("video","candidate","round")),
        isolated=get_abba("isolated_timing.csv",("video","path","round")))
    (E/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
