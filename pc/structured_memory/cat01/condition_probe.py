"""CAT-01 condition-frame-only diagnostic; excludes other Memory and formal output projection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
from pathlib import Path
import threading
import torch
import bench

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/"evidence"
COND=2048

def run(data,strategy):
    q=data["q"];k=data["k"][:COND];v=data["v"][:COND]
    begin=time.perf_counter_ns()
    if strategy=="D":
        scores=(q@k.T)*bench.SCALE
        output=torch.softmax(scores,dim=1)@v
        kernel_end=time.perf_counter_ns()
        return output,dict(total_ms=(kernel_end-begin)/1e6,kernel_ms=(kernel_end-begin)/1e6,
                           pack_ms=0,merge_ms=0,active_workers=1)
    if strategy=="Q":
        work=[(q[i*1024:(i+1)*1024],k,v) for i in range(4)]
        func=bench.task_q
    elif strategy=="KV":
        work=[(q,k[i*512:(i+1)*512].contiguous(),v[i*512:(i+1)*512].contiguous()) for i in range(4)]
        func=bench.task
    else:
        work=[(q[i*2048:(i+1)*2048],k[j*1024:(j+1)*1024].contiguous(),
               v[j*1024:(j+1)*1024].contiguous()) for i in range(2) for j in range(2)]
        func=bench.task
    packed=time.perf_counter_ns()
    barrier=threading.Barrier(4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(func,*parts,barrier) for parts in work]
        rs=[x.result() for x in futures]
    if strategy=="Q":
        output=torch.cat([x[2]/x[1] for x in rs],dim=0)
    else:
        n=4 if strategy=="KV" else 2
        parts=[]
        for start in range(0,4,n):
            group=rs[start:start+n]
            m=torch.stack([x[0] for x in group]).max(dim=0).values
            factors=[torch.exp(x[0]-m) for x in group]
            l=sum((f*x[1] for f,x in zip(factors,group)))
            z=sum((f*x[2] for f,x in zip(factors,group)))
            parts.append(z/l)
        output=torch.cat(parts,dim=0)
    end=time.perf_counter_ns()
    return output,dict(total_ms=(end-begin)/1e6,kernel_ms=max(x[4] for x in rs),
                       pack_ms=(packed-begin)/1e6,merge_ms=(end-packed)/1e6-max(x[4] for x in rs),
                       active_workers=len(set(x[7] for x in rs)))

def main():
    p=argparse.ArgumentParser();p.add_argument("--shard",required=True);a=p.parse_args()
    idx,count=map(int,a.shard.split("/"))
    ids=[c for n,c in enumerate(bench.screen_cases()) if n%count==idx]
    affinity=bench.affinity_four()
    torch.set_num_interop_threads(1)
    checks=[];timings=[]
    for case_id in ids:
        data=bench.load_case(case_id)
        with torch.no_grad():
            torch.set_num_threads(4)
            ref,_=run(data,"D")
            for strategy in ("Q","KV","H"):
                torch.set_num_threads(1)
                out,_=run(data,strategy)
                error=(out-ref).abs().max().item()
                checks.append(dict(case_id=case_id,strategy=strategy,max_abs=error,pass_gate=error<=1e-4))
                if error>1e-4:continue
                for _ in range(2):
                    torch.set_num_threads(4);run(data,"D")
                    torch.set_num_threads(1);run(data,strategy)
                for round_no in range(6):
                    for slot,variant in enumerate(("D",strategy,strategy,"D")):
                        torch.set_num_threads(4 if variant=="D" else 1)
                        _,sample=run(data,variant)
                        timings.append(dict(case_id=case_id,strategy=strategy,round=round_no,
                                            slot=slot,variant=variant,**sample))
                print("CONDITION",case_id,strategy,error,flush=True)
    for name,rows in (("checks",checks),("timings",timings)):
        with (EVIDENCE/f"condition_part{idx}_{name}.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (EVIDENCE/f"condition_part{idx}_method.json").write_text(json.dumps({
        "cases":ids,"affinity":affinity,"conditional_tokens":COND,
        "boundary":"isolated condition-frame Attention only; no other Memory, recent feedback or output projection",
        "purpose":"mechanism diagnostic; not formal online output or full-path latency",
        "warmup":2,"formal_rounds":6,"pair_order":"D,C,C,D"
    },indent=2)+"\n")
    print(json.dumps({"cases":len(ids),"timings":len(timings),
                      "failures":sum(not x["pass_gate"] for x in checks)}))
if __name__=="__main__":main()
