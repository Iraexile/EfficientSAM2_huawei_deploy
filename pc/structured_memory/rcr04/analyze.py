"""Recompute RCR-04 paired performance and native DAVIS metrics."""
from pathlib import Path
import argparse,csv,json
from statistics import mean,median,stdev
import numpy as np
import torch
from PIL import Image
ORDER=("ABBA","BAAB","ABBA")

def read(path):
    with path.open(encoding="utf-8",newline="") as stream:return list(csv.DictReader(stream))
def stats(values):
    v=np.asarray(values,dtype=np.float64)
    return dict(mean=float(v.mean()),p50=float(np.quantile(v,.5)),p90=float(np.quantile(v,.9)),
                min=float(v.min()),max=float(v.max()))
def interval(values):
    m=mean(values)
    radius=4.302652729911275*stdev(values)/(len(values)**.5)
    return [m-radius,m+radius]
def evaluate(private,dataset,evaluator):
    import sys
    sys.path.insert(0,str(evaluator))
    sys.path.insert(0,str(evaluator.parent/"davis2017-evaluation-deps"))
    from davis2017.metrics import db_eval_iou,db_eval_boundary
    records=[]
    for r,order in enumerate(ORDER,1):
        for slot,arm in enumerate(order):
            job=f"profile_r{r}_s{slot}_{arm}"
            root=private/"results/raw"/job
            for f in range(18):
                path=root/f"diag_F{f:02d}_mask_logits.bin"
                logits=np.fromfile(path,dtype=np.float32)
                assert logits.size==1024*1024 and np.isfinite(logits).all()
                with Image.open(dataset/f"Annotations/480p/dog/{f:05d}.png") as img:gt=np.array(img)==1
                small=torch.nn.functional.interpolate(torch.from_numpy(logits.reshape(1,1,1024,1024)),
                       size=gt.shape,mode="bilinear",align_corners=False)[0,0].numpy()
                mask=small>0
                records.append(dict(job=job,round=r,slot=slot,arm=arm,frame=f,
                                    J=float(db_eval_iou(gt,mask)),F=float(db_eval_boundary(gt,mask)),
                                    mask_pixels=int(mask.sum()),gt_pixels=int(gt.sum())))
    return records

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--evaluator",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    a.out.mkdir(exist_ok=True)
    timings=[];runs=[]
    for r,order in enumerate(ORDER,1):
        for slot,arm in enumerate(order):
            job=f"profile_r{r}_s{slot}_{arm}"
            raw=a.private/"results/raw"/job
            assert "KVR02_VIDEO_EXIT=0" in (raw/"probe.txt").read_text()
            rows=read(raw/"samples.csv")
            assert [int(x["frame"]) for x in rows]==list(range(18))
            for row in rows:
                values={k:float(v) for k,v in row.items()}
                assert all(np.isfinite(v) for v in values.values())
                timings.append(dict(job=job,round=r,slot=slot,arm=arm,**values))
            active=rows[7:]
            runs.append(dict(job=job,round=r,slot=slot,arm=arm,
                             ma_ms=sum(float(x["ma_module_ms"]) for x in active),
                             e2e_ms=sum(float(x["frame_wall_ms"]) for x in active)))
    paired=[]
    for r in range(1,4):
        arms={arm:[x for x in runs if x["round"]==r and x["arm"]==arm] for arm in "AB"}
        result=dict(round=r,order=ORDER[r-1])
        for metric in ("ma_ms","e2e_ms"):
            x,y=(mean(v[metric] for v in arms[arm]) for arm in "AB")
            result[metric]=x-y
            result[metric+"_reduction_pct"]=100*(x-y)/x
        paired.append(result)
    summary={key:dict(mean=mean(x[key] for x in paired),median=median(x[key] for x in paired),
                     ci95=interval([x[key] for x in paired]),positive=sum(x[key]>0 for x in paired))
             for key in ("ma_ms","e2e_ms","ma_ms_reduction_pct","e2e_ms_reduction_pct")}
    distributions={arm:{metric:stats([r[metric] for r in timings if r["arm"]==arm and r["frame"]>=7])
                    for metric in ("ma_module_ms","frame_wall_ms")} for arm in "AB"}
    quality=evaluate(a.private,a.dataset,a.evaluator)
    def qmean(arm,field,active=False):
        return 100*mean(float(r[field]) for r in quality if r["arm"]==arm and (r["frame"]>=7 if active else 0<r["frame"]<17))
    quality_summary={arm:{field:qmean(arm,field) for field in ("J","F")} for arm in "AB"}
    for row in quality_summary.values():row["JF"]=(row["J"]+row["F"])/2
    active_quality={arm:{field:qmean(arm,field,True) for field in ("J","F")} for arm in "AB"}
    for row in active_quality.values():row["JF"]=(row["J"]+row["F"])/2
    delta=quality_summary["B"]["JF"]-quality_summary["A"]["JF"]
    passed=summary["ma_ms"]["mean"]>0 and summary["ma_ms"]["median"]>0 and summary["ma_ms"]["positive"]>=2
    passed=passed and summary["e2e_ms_reduction_pct"]["mean"]>=-2 and summary["e2e_ms_reduction_pct"]["median"]>=-2 and delta>=-1
    # Stability uses each actual paired slot's native masks, preserving individual runs.
    stability=[]
    for r,order in enumerate(ORDER,1):
        reference=[x for x in quality if x["round"]==r and x["arm"]=="A"]
        for slot,arm in enumerate(order):
            if arm!="B":continue
            current=[x for x in quality if x["round"]==r and x["slot"]==slot]
            empties=severe=worst_empty=worst_severe=0
            for row in current:
                base=[x for x in reference if x["frame"]==row["frame"]]
                baseline_jf=mean((v["J"]+v["F"])/2 for v in base)
                empty=row["mask_pixels"]==0 and row["gt_pixels"]>0 and any(v["mask_pixels"]>0 for v in base)
                bad=100*((row["J"]+row["F"])/2-baseline_jf)<=-10
                empties=empties+1 if empty else 0
                severe=severe+1 if bad else 0
                worst_empty=max(worst_empty,empties);worst_severe=max(worst_severe,severe)
            stability.append(dict(round=r,slot=slot,new_empty_streak=worst_empty,severe_streak=worst_severe))
    passed=passed and all(x["new_empty_streak"]<2 and x["severe_streak"]<5 for x in stability)
    result=dict(paired=paired,statistics=summary,frame_distributions=distributions,quality=quality_summary,
                quality_delta_pp=delta,active_quality=active_quality,stability=stability,symbol_gates_passed=passed)
    for name,rows in (("frame-timings.csv",timings),("run-timings.csv",runs),("frame-quality.csv",quality)):
        with (a.out/name).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(rows)
    (a.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":main()
