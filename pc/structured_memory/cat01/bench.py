"""CAT-01 PC replay: four-thread Dense, Split-Q, Split-KV and Hybrid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import threading
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PRIVATE = Path(os.environ["CAT01_PRIVATE_ROOT"]).resolve()
CASES = json.loads((REPO / "pc/structured_memory/cat00/evidence/case_manifest.json").read_text())["cases"]
EVIDENCE = HERE / "evidence"
EVIDENCE.mkdir(exist_ok=True)
SCALE = 256 ** -0.5
NQ = 4096
COND = 2048
STRATEGIES = ("Q", "KV", "H")
SMOKE = ("dog_f00022_o1_l0", "drift-straight_f00029_o1_l2", "soapbox_f00075_o1_l3")

def screen_cases():
    order = list(dict.fromkeys(c["sequence"] for c in CASES))
    layers = ((0,1),(2,3),(0,1),(2,3),(0,1),(2,3))
    result = []
    for seq, pair in zip(order,layers):
        frames = list(dict.fromkeys(c["frame"] for c in CASES if c["sequence"] == seq))
        for frame, layer in zip(frames[:2],pair):
            result.append(next(c["case_id"] for c in CASES if c["sequence"] == seq and c["frame"] == frame and c["layer"] == layer))
    assert len(result) == 12
    return result

def load_case(case_id):
    source = PRIVATE / "cases" / case_id
    meta = json.loads((source / "meta.json").read_text())
    with np.load(source / "replay.npz") as data:
        q = torch.from_numpy(data["q_post"][0,0].copy())
        k = torch.from_numpy(data["k_selected_post"][0,0].copy())
        v = torch.from_numpy(data["v_selected_post"][0,0].copy())
        weight = torch.from_numpy(data["out_proj_weight"].copy())
        bias = torch.from_numpy(data["out_proj_bias"].copy())
        reference = torch.from_numpy(data["output_ref"][0].copy())
        recent_ref = torch.from_numpy(data["recent_scores"][0,0].copy())
    assert q.shape == (NQ,256) and k.shape == v.shape and k.shape[1] == 256
    assert meta["selected_nk"] == k.shape[0]
    return dict(q=q,k=k,v=v,weight=weight,bias=bias,reference=reference,
                recent_ref=recent_ref,meta=meta)

def partitions(nk, count):
    other = np.array_split(np.arange(COND,nk,dtype=np.int64),count)
    groups=[]
    for i in range(count):
        condition = np.arange(i*COND//count,(i+1)*COND//count,dtype=np.int64)
        indices = np.concatenate((condition,other[i]))
        groups.append(torch.from_numpy(indices))
    assert sorted(np.concatenate([x.numpy() for x in groups]).tolist()) == list(range(nk))
    return groups

def pack(data, strategy):
    if strategy in ("D","Q"):
        return [(data["k"],data["v"],torch.arange(data["k"].shape[0]))]
    count = 4 if strategy == "KV" else 2
    return [(data["k"].index_select(0,idx),data["v"].index_select(0,idx),idx)
            for idx in partitions(data["k"].shape[0],count)]

def task(q,k,v,barrier):
    barrier.wait()
    begin=time.perf_counter_ns()
    if k.shape[0] == 0:
        scores=q.new_empty((q.shape[0],0))
        m=q.new_full((q.shape[0],1),float("-inf"))
        l=q.new_zeros((q.shape[0],1))
        z=q.new_zeros((q.shape[0],v.shape[1]))
        done=time.perf_counter_ns()
        return m,l,z,scores,(done-begin)/1e6,begin,done,threading.get_ident()
    scores=(q @ k.T) * SCALE
    m=scores.max(dim=1,keepdim=True).values
    p=torch.exp(scores-m)
    l=p.sum(dim=1,keepdim=True)
    z=p @ v
    done=time.perf_counter_ns()
    return m,l,z,scores,(done-begin)/1e6,begin,done,threading.get_ident()

def task_q(q,k,v,barrier):
    barrier.wait()
    begin=time.perf_counter_ns()
    if k.shape[0] == 0:
        scores=q.new_empty((q.shape[0],0))
        m=q.new_full((q.shape[0],1),float("-inf"))
        l=q.new_zeros((q.shape[0],1))
        z=q.new_zeros((q.shape[0],v.shape[1]))
        done=time.perf_counter_ns()
        return m,l,z,scores,(done-begin)/1e6,begin,done,threading.get_ident()
    scores=(q @ k.T) * SCALE
    attended=torch.softmax(scores,dim=1) @ v
    done=time.perf_counter_ns()
    ones=torch.ones((q.shape[0],1),dtype=q.dtype)
    return ones,ones,attended,scores,(done-begin)/1e6,begin,done,threading.get_ident()
def execute(data, strategy):
    pack_start=time.perf_counter_ns()
    groups=pack(data,strategy)
    packed=time.perf_counter_ns()
    recent_start=data["meta"]["recent_score_start"]
    recent_end=recent_start+4096
    q=data["q"]
    if strategy == "D":
        scores=(q @ groups[0][0].T)*SCALE
        probs=torch.softmax(scores,dim=1)
        attended=probs @ groups[0][1]
        kernel_end=time.perf_counter_ns()
        recent=scores[:,recent_start:recent_end].contiguous()
        kernel_ms=(kernel_end-packed)/1e6
        worker_count=1;overlap_ms=kernel_ms
    else:
        if strategy == "Q":
            work=[(i,q[i*1024:(i+1)*1024],groups[0][0],groups[0][1],groups[0][2])
                  for i in range(4)]
        elif strategy == "KV":
            work=[(i,q,*groups[i]) for i in range(4)]
        else:
            work=[(i*2+j,q[i*2048:(i+1)*2048],*groups[j])
                  for i in range(2) for j in range(2)]
        barrier=threading.Barrier(4)
        with ThreadPoolExecutor(max_workers=4) as pool:
            work_fn=task_q if strategy=="Q" else task
            futures=[pool.submit(work_fn,item[1],item[2],item[3],barrier) for item in work]
            results=[f.result() for f in futures]
        kernel_ms=max(x[4] for x in results)
        worker_count=len(set(x[7] for x in results))
        overlap_ms=max(0,min(x[6] for x in results)-max(x[5] for x in results))/1e6
        if strategy == "Q":
            attended=torch.cat([x[2]/x[1] for x in results],dim=0)
            recent=torch.cat([x[3][:,recent_start:recent_end] for x in results],dim=0).contiguous()
        else:
            attended_parts=[]
            recent_parts=[]
            qgroups=1 if strategy == "KV" else 2
            kvcount=4 if strategy == "KV" else 2
            for qi in range(qgroups):
                rs=results[qi*kvcount:(qi+1)*kvcount]
                m=torch.stack([x[0] for x in rs]).max(dim=0).values
                factors=[torch.exp(x[0]-m) for x in rs]
                l=sum((f*x[1] for f,x in zip(factors,rs)))
                z=sum((f*x[2] for f,x in zip(factors,rs)))
                attended_parts.append(z/l)
                scores_recent=torch.empty((rs[0][3].shape[0],4096),dtype=torch.float32)
                for j,x in enumerate(rs):
                    idx=groups[j][2]
                    mask=(idx>=recent_start)&(idx<recent_end)
                    scores_recent[:,idx[mask]-recent_start]=x[3][:,mask]
                recent_parts.append(scores_recent)
            attended=torch.cat(attended_parts,dim=0)
            recent=torch.cat(recent_parts,dim=0)
    output=attended @ data["weight"].T + data["bias"]
    finish=time.perf_counter_ns()
    return output,recent,dict(pack_ms=(packed-pack_start)/1e6,
                              kernel_ms=kernel_ms,active_workers=worker_count,overlap_ms=overlap_ms,total_ms=(finish-pack_start)/1e6,
                              orchestration_ms=(finish-packed)/1e6-kernel_ms)

def diagnostics(candidate,reference,recent,recent_reference):
    diff=(candidate-reference).abs()
    score_diff=(recent-recent_reference).abs()
    max_abs=diff.max().item()
    normalized=max_abs/max(reference.abs().max().item(),1e-12)
    rows=(0,1024,2048,3072,4095)
    top_mismatch=0
    for row in rows:
        if not torch.equal(torch.topk(recent[row],16).indices,
                           torch.topk(recent_reference[row],16).indices):
            top_mismatch+=1
    return dict(output_max_abs=max_abs,output_normalized_max=normalized,
                output_relative_l2=(torch.linalg.vector_norm(candidate-reference)/
                                   torch.linalg.vector_norm(reference)).item(),
                recent_max_abs=score_diff.max().item(),
                top16_mismatched_rows=top_mismatch,
                output_allclose=bool(torch.allclose(candidate,reference,atol=1e-4,rtol=1e-4)),
                gate_pass=bool(max_abs<=1e-4 and normalized<=1e-4 and
                               score_diff.max().item()<=1e-4 and top_mismatch==0))

def affinity_four():
    if os.name != "nt":
        return {"status":"unsupported","logical_cpu_count":os.cpu_count()}
    import ctypes
    kernel=ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    process=kernel.GetCurrentProcess()
    proc_mask=ctypes.c_size_t()
    system_mask=ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(process,ctypes.byref(proc_mask),ctypes.byref(system_mask)):
        return {"status":"query_failed"}
    available=[i for i in range(64) if proc_mask.value & (1<<i)]
    target=sum(1<<i for i in available[:4])
    if len(available)<4 or not kernel.SetProcessAffinityMask(process,target):
        return {"status":"pin_failed","available":available}
    return {"status":"pinned","logical_cpus":available[:4],"original_mask":proc_mask.value}

def write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("smoke","screen","full"),required=True)
    parser.add_argument("--strategies",default="Q,KV,H")
    parser.add_argument("--shard",default="",help="zero-based index/count")
    args=parser.parse_args()
    selected=[x for x in args.strategies.split(",") if x in STRATEGIES]
    ids=SMOKE if args.stage=="smoke" else screen_cases() if args.stage=="screen" else tuple(c["case_id"] for c in CASES)
    prefix=args.stage
    if args.shard:
        shard_index,shard_count=map(int,args.shard.split("/"))
        assert 0<=shard_index<shard_count
        ids=tuple(case_id for n,case_id in enumerate(ids) if n%shard_count==shard_index)
        prefix=f"{args.stage}_part{shard_index}"
    affinity=affinity_four()
    torch.set_num_interop_threads(1)
    env={"torch":torch.__version__,"mkl":torch.backends.mkl.is_available(),
         "cpu":platform.processor(),"logical_cpu_count":os.cpu_count(),
         "affinity":affinity,"stage":args.stage,"strategies":selected,
         "case_ids":ids,"shard":args.shard,"warmup":2,"formal_rounds":6,"pair_order":"D,C,C,D"}
    (EVIDENCE/f"{prefix}_environment.json").write_text(json.dumps(env,indent=2)+"\n")
    diagnostics_rows=[]
    timing_rows=[]
    for case_id in ids:
        data=load_case(case_id)
        torch.set_num_threads(4)
        with torch.no_grad():
            dense,recent_dense,_=execute(data,"D")
            gpu=diagnostics(dense,data["reference"],recent_dense,data["recent_ref"])
            gpu["case_id"]=case_id;gpu["strategy"]="CPU_D_vs_P1_GPU"
            diagnostics_rows.append(gpu)
            for strategy in selected:
                torch.set_num_threads(1)
                candidate,recent,_=execute(data,strategy)
                result=diagnostics(candidate,dense,recent,recent_dense)
                result["case_id"]=case_id;result["strategy"]=strategy
                diagnostics_rows.append(result)
                print("CHECK",case_id,strategy,result["gate_pass"],result["output_max_abs"],
                      result["recent_max_abs"],result["top16_mismatched_rows"],flush=True)
                if args.stage=="smoke" or not result["gate_pass"]:
                    continue
                for _ in range(2):
                    torch.set_num_threads(4);execute(data,"D")
                    torch.set_num_threads(1);execute(data,strategy)
                for round_index in range(6):
                    for ordinal,variant in enumerate(("D",strategy,strategy,"D")):
                        torch.set_num_threads(4 if variant=="D" else 1)
                        _,_,timing=execute(data,variant)
                        timing_rows.append(dict(case_id=case_id,strategy=strategy,
                           variant=variant,round=round_index,order=ordinal,
                           nk=int(data["k"].shape[0]),nq=NQ,head_dim=256,
                           logical_gflops=4*NQ*data["k"].shape[0]*256/1e9,**timing))
                print("TIMED",case_id,strategy,flush=True)
        write_csv(EVIDENCE/f"{prefix}_diagnostics.csv",diagnostics_rows)
        write_csv(EVIDENCE/f"{prefix}_timings.csv",timing_rows)
    print(json.dumps({"stage":args.stage,"cases":len(ids),"checks":len(diagnostics_rows),
                      "timings":len(timing_rows),"candidate_failures":
                      sum(not x["gate_pass"] for x in diagnostics_rows if x["strategy"]!="CPU_D_vs_P1_GPU")}),flush=True)

if __name__=="__main__": main()
