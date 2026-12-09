"""CFA-00 offline region check and isolated attention timing."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from replay import VIDEOS, TIMED, N, SCALE, Replay, attention, load_case, relrows, differences, dump, write_csv

def region_map(gt, video, frame):
    path = gt / video / f"{frame:05d}.png"
    with Image.open(path) as image:
        ids = np.array(image.resize((64,64),Image.Resampling.NEAREST))
    target = torch.from_numpy((ids==1).copy())[None,None].float()
    dilated = F.max_pool2d(target,3,stride=1,padding=1)[0,0].bool()
    eroded = (1-F.max_pool2d(1-target,3,stride=1,padding=1))[0,0].bool()
    valid = torch.from_numpy((ids!=255).copy())
    return {"interior": (eroded & valid).flatten(),
            "boundary": (dilated & ~eroded & valid).flatten(),
            "background": (~dilated & valid).flatten()}, int(target.sum())

def test_regions(info, mask):
    q,k,v,update,state=info
    q,k,v=q[0,0],k[0,0],v[0,0]
    idx=torch.where(mask)[0]
    all_ids=torch.arange(N)
    records=[]
    for rows in idx.split(256):
        if not len(rows):
            continue
        p=torch.softmax(q[rows] @ k.T * SCALE,dim=-1)
        keep=((rows[:,None]//64-all_ids//64).abs()<=4)&((rows[:,None]%64-all_ids%64).abs()<=4)
        local=p*keep
        mass=local.sum(-1)
        err=relrows(p@v,(local/mass[:,None].clamp_min(1e-30))@v)
        ratio=update[0,rows].norm(dim=-1)/state[0,rows].norm(dim=-1).clamp_min(1e-8)
        records.extend(zip(rows.tolist(),mass.tolist(),err.tolist(),ratio.tolist()))
    if not records:
        return {"count":0}
    a=np.array(records)
    i=int(np.argmax(a[:,2]))
    small=a[a[:,3]<=np.quantile(a[:,3],.1)]
    return dict(count=len(a),mass_p05=float(np.quantile(a[:,1],.05)),
                error_p50=float(np.quantile(a[:,2],.5)), error_p95=float(np.quantile(a[:,2],.95)),
                worst_query=int(a[i,0]),worst_error=float(a[i,2]),worst_retained_mass=float(a[i,1]),
                bottom_residual_decile_max_error=float(small[:,2].max()),
                bottom_residual_decile_ratio_max=float(small[:,3].max()))

def timed(info,name,pointers):
    q,k,v=info[:3]
    candidate="sdpa" if name=="self" else "tile"
    a,b=attention(q,k,v,"dense",pointers)
    c,d=attention(q,k,v,candidate,pointers)
    checks=dict(output=differences(c,a),recent=differences(d,b) if b is not None else None)
    del a,b,c,d
    paths=[]
    if candidate=="sdpa":
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            attention(q,k,v,candidate,pointers)
        paths=[x.key for x in prof.key_averages() if "attention" in x.key]
    rows=[]
    if checks["output"]["pass"] and (checks["recent"] is None or checks["recent"]["pass"]):
        for mode in ("dense",candidate):
            attention(q,k,v,mode,pointers)
        for round_id in range(3):
            for slot,mode in enumerate(("dense",candidate,candidate,"dense")):
                start=time.perf_counter_ns()
                output,recent=attention(q,k,v,mode,pointers)
                elapsed=(time.perf_counter_ns()-start)/1e6
                rows.append(dict(path=name,round=round_id,slot=slot,variant=mode,ms=elapsed,
                                 observed=float(output[0,0,0,0])))
                del output,recent
    return checks,paths,rows

def main():
    p=argparse.ArgumentParser()
    for name in ("workspace","kvr01","kvr011","out","gt"):
        p.add_argument("--"+name,required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    replay=Replay(args.workspace)
    rows,results,timings=[],[],[]
    for video in VIDEOS:
        data,_=load_case(args.kvr01 if video in ("bike-packing","drift-straight") else args.kvr011,video,7)
        masks,target_size=region_map(args.gt,video,7)
        _,details=replay.run(data,inspect=True)
        if (video,7) in TIMED:
            for label,name in (("self_data","self"),("cross_data","cross")):
                checks,ops,samples=timed(details[0][label],name,
                    data["memory"].shape[0]-28672 if name=="cross" else None)
                results.append(dict(video=video,frame=7,layer=0,path=name,checks=checks,operators=ops))
                timings.extend(dict(video=video,frame=7,layer=0,**s) for s in samples)
        for layer, d in enumerate(details):
            for region, mask in masks.items():
                rows.append(dict(video=video,frame=7,layer=layer,region=region,target_grid_tokens=target_size,
                                 **test_regions(d["self_data"],mask)))
        print(video,"region diagnostics",target_size,flush=True)
        del details,d
    dump(args.out/"region_diagnostics.json",rows)
    dump(args.out/"isolated_numerical.json",results)
    write_csv(args.out/"isolated_timing.csv",timings)

if __name__=="__main__":
    with torch.inference_mode():
        main()
