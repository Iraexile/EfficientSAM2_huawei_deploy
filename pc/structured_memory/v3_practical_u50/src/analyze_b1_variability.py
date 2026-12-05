"""Phase A variability diagnostics over every raw sample; optional B.1 same-process pairing."""
from __future__ import annotations
import csv,json,math,re,statistics
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=ROOT/"results/b1/variability";RAW=ROOT/"results/raw/phase_a/cpu"
def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def corr(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and x.std()>0 and y.std()>0 else None
def slope(y):return float(np.polyfit(np.arange(len(y)),y,1)[0]) if len(y)>1 else 0.0
def clusters(values,k=3):
    x=np.asarray(values,float);centers=np.quantile(x,np.linspace(0,1,k+2)[1:-1]);labels=np.zeros(len(x),int)
    for _ in range(100):
        labels=np.argmin(np.abs(x[:,None]-centers[None,:]),axis=1);new=np.array([x[labels==i].mean() if np.any(labels==i) else centers[i] for i in range(k)])
        if np.array_equal(new,centers):break
        centers=new
    order=np.argsort(centers);mapping={old:new for new,old in enumerate(order)};centers=centers[order];labels=np.array([mapping[i] for i in labels])
    return centers,labels
def main():
    samples=list(csv.DictReader((ROOT/"results/abba/raw_samples.csv").open(encoding="utf-8")));jobs=list(csv.DictReader((ROOT/"results/abba/job_metrics.csv").open(encoding="utf-8")))
    for r in samples:r["ms"]=float(r["ms"]);r["iteration"]=int(r["iteration"])
    jobrows=[]
    for j in jobs:
        rows=[r for r in samples if r["job"]==j["job"] and r["phase"]=="formal"];rows.sort(key=lambda r:r["iteration"]);y=[r["ms"] for r in rows];p=RAW/j["job"]/"probe.txt"
        jobrows.append({"job":j["job"],"case_id":j["case_id"],"mode":j["mode"],"tag":j["tag"],"round":j["round"],"position":j["position"],"mtime_ns":p.stat().st_mtime_ns,"build_ms":float(j["build_ms"]),"cold_ms":float(j["cold_primary_predict_ms"]),"formal_mean_ms":statistics.mean(y),"formal_min_ms":min(y),"formal_max_ms":max(y),"iteration_slope_ms_per_sample":slope(y),"first3_mean_ms":statistics.mean(y[:3]),"last7_mean_ms":statistics.mean(y[7:]),"last7_minus_first3_ms":statistics.mean(y[7:])-statistics.mean(y[:3])})
    jobrows.sort(key=lambda r:r["mtime_ns"]);write_csv(OUT/"phase_a_job_variability.csv",jobrows)
    clusterrows=[]
    for case in sorted(set(r["case_id"] for r in samples)):
        for mode in ["A0","A3"]:
            selected=[r for r in samples if r["case_id"]==case and r["mode"]==mode and r["phase"]=="formal" and r["pair_tag"].endswith("a0_a3")]
            centers,labels=clusters([r["ms"] for r in selected]);names=["low","middle","high"]
            for i,c in enumerate(centers):
                vals=[r["ms"] for r,l in zip(selected,labels) if l==i]
                clusterrows.append({"case_id":case,"mode":mode,"cluster":names[i],"center_ms":float(c),"count":len(vals),"min_ms":min(vals),"max_ms":max(vals),"all_samples_retained":True})
    write_csv(OUT/"phase_a_latency_regimes.csv",clusterrows)
    summary={"phase_a_fail_unchanged":True,"raw_formal_samples":sum(r["phase"]=="formal" for r in samples),"raw_warmup_samples":sum(r["phase"]=="warmup" for r in samples),"jobs":[]}
    for case in sorted(set(r["case_id"] for r in jobrows)):
        for mode in ["A0","A3"]:
            rr=[r for r in jobrows if r["case_id"]==case and r["mode"]==mode and r["tag"].endswith("a0_a3")]
            summary["jobs"].append({"case_id":case,"mode":mode,"n":len(rr),"job_order_mean_correlation":corr(range(len(rr)),[r["formal_mean_ms"] for r in rr]),"build_vs_formal_mean_correlation":corr([r["build_ms"] for r in rr],[r["formal_mean_ms"] for r in rr]),"cold_vs_formal_mean_correlation":corr([r["cold_ms"] for r in rr],[r["formal_mean_ms"] for r in rr]),"mean_iteration_slope_ms_per_sample":statistics.mean(r["iteration_slope_ms_per_sample"] for r in rr),"mean_last7_minus_first3_ms":statistics.mean(r["last7_minus_first3_ms"] for r in rr),"job_mean_range_ms":[min(r["formal_mean_ms"] for r in rr),max(r["formal_mean_ms"] for r in rr)]})
    # ABBA position diagnostics retain all paired rounds and never alter the original budget.
    pairs=list(csv.DictReader((ROOT/"results/abba/paired_rounds.csv").open(encoding="utf-8")));positionrows=[]
    for r in samples:
        if r["pair_tag"].endswith("a0_a3") and r["phase"]=="formal":positionrows.append({"case_id":r["case_id"],"mode":r["mode"],"position":r["abba_position"],"round":r["round"],"iteration":r["iteration"],"ms":r["ms"]})
    write_csv(OUT/"phase_a_a0_a3_all_formal_by_position.csv",positionrows)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"phase_a_variability_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
