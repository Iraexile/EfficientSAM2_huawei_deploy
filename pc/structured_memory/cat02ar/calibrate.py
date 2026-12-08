"""Calibrate task service costs on the centroid sample; held-out samples remain untouched."""
import runtime
import json,csv,time
from pathlib import Path
import numpy as np
import torch,triton
import replay as r
from kernels import attention_chunkd,merge
from native import frontier_make
from plans import tokens
HERE=Path(__file__).resolve().parent
def bench(call,rounds=7):
    call();torch.cuda.synchronize()
    times=[]
    for _ in range(rounds):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record();call();b.record();b.synchronize();times.append(a.elapsed_time(b))
    return times
def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--private',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((HERE.parent/'cat01/evidence/capture_manifest.json').read_text())
    cid=json.loads((HERE/'evidence/phase2/design.json').read_text())['chosen'][0]
    case=next(c for c in manifest['cases'] if c['case_id']==cid)
    d=r.load(case,args.private)
    allids=tokens(case['block_ids'])+list(range(4096,9276));records=[];models=[]
    for bq,warps in [(16,4),(16,8),(32,8)]:
        # One homogeneous CTA per SM. Approximate single-wave service, not counter-measured occupancy.
        nq=46*bq;q=d['q_post'][:nq];rec=torch.empty(nq,4096,device='cuda')
        p=torch.empty(1,nq,256,device='cuda');lse=torch.empty(1,nq,device='cuda')
        local=[]
        for length in [128,512,2048]:
            for layout in ['consecutive','spread']:
                ix=np.array(allids[:length] if layout=='consecutive' else np.array(allids)[np.linspace(0,7227,length).astype(int)],np.int32)
                st=torch.tensor([0],device='cuda',dtype=torch.int32);ln=torch.tensor([length],device='cuda',dtype=torch.int32);di=torch.tensor(ix,device='cuda')
                def call():
                    return attention_chunkd[(46,1)](q,d['k_full_post'],d['v_full_post'],di,st,ln,p,lse,rec,nq,1,bq,32,'tf32x3',num_warps=warps,num_stages=1)
                ker=call();ts=bench(call)
                row=dict(bq=bq,warps=warps,length=length,regions=len(set(ix//64)),layout=layout,
                         times_ms=ts,median_ms=float(np.median(ts)),registers=ker.n_regs,spills=ker.n_spills,shared=ker.metadata.shared)
                local.append(row);records.append(row)
        # Exhaustive active-set nonnegative least squares for 3 coefficients.
        X=np.array([[1,x['length'],x['regions']] for x in local],float);y=np.array([x['median_ms'] for x in local])
        best=(float('inf'),None)
        for mask in range(1,8):
            cols=[i for i in range(3) if mask>>i&1];v=np.linalg.lstsq(X[:,cols],y,rcond=None)[0]
            if min(v)<0:continue
            coef=np.zeros(3);coef[cols]=v;err=float(np.sum((X@coef-y)**2))
            if err<best[0]:best=(err,coef)
        coef=best[1]
        models.append(dict(bq=bq,warps=warps,overhead=coef[0],alpha=coef[1],beta=coef[2],fit_sse=best[0],
                           observed=y.tolist(),predicted=(X@coef).tolist()))
    r.save(out/'service.json',dict(training_case=cid,records=records,models=models,
          caveat='46-CTA event service proxy; cache warm, cannot infer measured SM occupancy; nonnegative active-set regression'))
    # Evaluate model-predicted work waves and actual full attention for all bounded candidate frontiers.
    data=[];nq=4096
    for model in models:
        bq=model['bq'];w=model['warps']
        for ns in [1,2,4,8,16]:
            ts0=time.perf_counter_ns();ix,st,ln=frontier_make(case['block_ids'],ns,model['alpha'],model['beta'],model['overhead'])
            plan_ms=(time.perf_counter_ns()-ts0)/1e6
            costs=[model['overhead']+model['alpha']*int(l)+model['beta']*len(set(ix[s:s+l]//64)) for s,l in zip(st,ln)]
            # Explicit longest-task-first schedule on 46 surrogate slots. One CTA/SM assumption.
            slots=np.zeros(46)
            for c in sorted(costs*triton.cdiv(nq,bq),reverse=True):slots[slots.argmin()]+=c
            npart=len(ln);di,ds,dl=[torch.tensor(a,device='cuda') for a in (ix,st,ln)]
            p=torch.empty(npart,nq,256,device='cuda');ls=torch.empty(npart,nq,device='cuda')
            rec=torch.empty(nq,4096,device='cuda');att=torch.empty(nq,256,device='cuda')
            def call():
                attention_chunkd[(triton.cdiv(nq,bq),npart)](d['q_post'],d['k_full_post'],d['v_full_post'],di,ds,dl,p,ls,rec,nq,npart,bq,32,'tf32x3',num_warps=w,num_stages=1)
                merge[(nq,)](p,ls,att,nq,npart,triton.next_power_of_2(npart))
            times=bench(call)
            mt=bench(lambda:merge[(nq,)](p,ls,att,nq,npart,triton.next_power_of_2(npart)))
            data.append(dict(bq=bq,warps=w,splits=ns,lengths=ln.tolist(),plan_ms=plan_ms,
                             wave_model_ms=float(max(slots)),merge_ms=float(np.median(mt)),
                             times_ms=times,median_ms=float(np.median(times)),**{k:model[k] for k in ['alpha','beta','overhead']}))
    # Actual training choice is labeled empirical; retain model prediction failures.
    chosen=min(data,key=lambda x:x['median_ms']+x['plan_ms'])
    r.save(out/'frontiers.json',dict(training_case=cid,records=data,chosen=chosen,rule='empirical training choice; evaluate unchanged on 5 held-out cases'))
    print(json.dumps(dict(models=models,chosen=chosen)),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
