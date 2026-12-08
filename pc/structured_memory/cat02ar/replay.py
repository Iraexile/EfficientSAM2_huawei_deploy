"""Predeclared topology sampling, FP32 diagnostics, paired full post-projection GPU replay."""
import runtime
import argparse,csv,hashlib,json,time,platform,subprocess
from pathlib import Path
import numpy as np
import torch,triton
from kernels import attention,attention_chunkd,merge
from plans import make,features,tokens
KERNEL=attention; DEFAULT_BQ=16; DEFAULT_CAP=32; WARPS=4
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
HERE=Path(__file__).resolve().parent
clock=time.perf_counter_ns
def save(p,x):p.write_text(json.dumps(x,indent=2)+"\n",encoding="utf-8")
def select(manifest,out):
    cases=json.loads(manifest.read_text())['cases']
    fs=[features(set(c['block_ids'])) for c in cases]
    keys=list(fs[0]);x=np.array([[f[k] for k in keys] for f in fs],float)
    x=(x-x.mean(0))/np.maximum(x.std(0),1)
    chosen=[min(range(72),key=lambda i:(np.linalg.norm(x[i]),cases[i]['case_id']))]
    while len(chosen)<6:
        seq={cases[i]['sequence'] for i in chosen}
        candidates=[i for i in range(72) if cases[i]['sequence'] not in seq]
        chosen.append(max(candidates,key=lambda i:(min(np.linalg.norm(x[i]-x[j]) for j in chosen),cases[i]['case_id'])))
    design=dict(rule="standardized topology/address maximin, distinct videos; start nearest global centroid; no timing used",
                feature_keys=keys,cases=[dict(case_id=c['case_id'],**f) for c,f in zip(cases,fs)],
                chosen=[cases[i]['case_id'] for i in chosen])
    save(out/'design.json',design)
    return [cases[i] for i in chosen]
def load(c,root):
    p=root/'cases'/c['case_id']/'replay.npz'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==c['replay_file_record']['sha256']
    with np.load(p,allow_pickle=False) as z:
        names=['q_post','k_full_post','v_full_post','k_selected_post','v_selected_post',
               'out_proj_weight','out_proj_bias','output_ref','recent_scores','recent_v']
        data={k:torch.as_tensor(np.ascontiguousarray(z[k].squeeze()),device='cuda') for k in names}
    ids=tokens(c['block_ids'])+list(range(4096,9276))
    assert data['q_post'].shape==(4096,256)
    assert torch.equal(data['k_full_post'][ids],data['k_selected_post'])
    assert torch.equal(data['v_full_post'][ids],data['v_selected_post'])
    assert torch.equal(data['v_full_post'][5116:9212],data['recent_v'])
    return data
def execute(d,blocks,mode,bq=None,cap=None,events=False):
    bq=bq or DEFAULT_BQ;cap=cap or DEFAULT_CAP
    t0=clock()
    ix,st,ln,g=make(blocks,'single' if mode=='dense' else mode,cap)
    t1=clock()
    ix,st,ln=[torch.as_tensor(a,device='cuda') for a in (ix,st,ln)]
    nparts=len(ln);q=d['q_post'];nq=len(q)
    start=torch.cuda.Event(enable_timing=True);mid=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    start.record()
    if mode=='dense':
        k=d['k_full_post'].index_select(0,ix.long());v=d['v_full_post'].index_select(0,ix.long())
        s=(q@k.T)/16
        rec=s[:,3068:7164].contiguous()
        att=s.softmax(-1)@v
        mid.record()
        kr=None
    else:
        part=torch.empty(nparts,nq,256,device='cuda');lse=torch.empty(nparts,nq,device='cuda')
        rec=torch.empty(nq,4096,device='cuda');att=torch.empty(nq,256,device='cuda')
        kr=KERNEL[(triton.cdiv(nq,bq),nparts)](q,d['k_full_post'],d['v_full_post'],ix,st,ln,part,lse,rec,nq,nparts,bq,32,'tf32x3',num_warps=WARPS,num_stages=1)
        mid.record()
        merge[(nq,)](part,lse,att,nq,nparts,triton.next_power_of_2(nparts))
    out=torch.nn.functional.linear(att,d['out_proj_weight'],d['out_proj_bias'])
    end.record();end.synchronize();t2=clock()
    stats=dict(total_ms=(t2-t0)/1e6,plan_ms=(t1-t0)/1e6,gpu_ms=start.elapsed_time(end),
               attention_ms=start.elapsed_time(mid),merge_projection_ms=mid.elapsed_time(end),
               parts=nparts,cond_parts=len(g),min_blocks=min(map(len,g)),max_blocks=max(map(len,g)),
               registers=kr.n_regs if kr else 0,shared=kr.metadata.shared if kr else 0,
               bq=bq,cap=cap,spills=kr.n_spills if kr else 0)
    return out,rec,stats
def smr(raw):
    mass=raw.softmax(-1).mean(0);idx=mass.topk(205).indices
    return idx[:204],float(mass[idx[203]]-mass[idx[204]])
def check(o,r,ref,raw):
    rank,margin=smr(raw);a,_=smr(r)
    ab=float((o-ref).abs().max())
    return dict(abs=ab,normalized=ab/max(float(ref.abs().max()),1e-30),
                raw_abs=float((r-raw).abs().max()),rank_diff=int((a!=rank).sum()),
                set_diff=len(set(a.cpu().tolist())-set(rank.cpu().tolist())),margin=margin)
def main():
    global make,KERNEL,DEFAULT_BQ,DEFAULT_CAP,WARPS
    ap=argparse.ArgumentParser();ap.add_argument('--private',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--only',type=int,default=6)
    ap.add_argument('--rounds',type=int,default=8);ap.add_argument('--native',action='store_true');ap.add_argument('--kernel',default='original');ap.add_argument('--bq',type=int,default=16);ap.add_argument('--cap',type=int,default=32);ap.add_argument('--warps',type=int,default=4);args=ap.parse_args()
    DEFAULT_BQ=args.bq;DEFAULT_CAP=args.cap;WARPS=args.warps
    if args.native:
        from native import native_make
        make=native_make
    if args.kernel=='chunkd':KERNEL=attention_chunkd
    args.out.mkdir(exist_ok=True,parents=True)
    chosen=select(HERE.parent/'cat01/evidence/capture_manifest.json',args.out)
    modes=['dense','single','flat','geometry','direct','morton','component','shuffle']
    save(args.out/'environment.json',dict(torch=torch.__version__,triton=triton.__version__,platform=platform.platform(),
         gpu=str(torch.cuda.get_device_properties(0)),tf32_dense=False,triton_dot='tf32x3',input_output='FP32',
         timing='synchronized wall includes Python planning/metadata H2D/allocation/full attention/recent/merge/projection; CUDA events separately',
         boundary='post-projection resident GPU inputs to projected output and recent logits; excludes selection, input H2D, projection/RoPE, SMR update',
         native=args.native,kernel=args.kernel,bq=args.bq,cap=args.cap,warps=args.warps,modes=modes,repeats=args.rounds,prewarm=2,hardware_counters='UNKNOWN'))
    with (args.out/'timings.csv').open('w',newline='') as f:
        writer=None
        for ci,c in enumerate(chosen[:args.only]):
            d=load(c,args.private);b=c['block_ids']
            ref,raw,_=execute(d,b,'dense')
            checks={'captured':check(d['output_ref'],d['recent_scores'],ref,raw)}
            for mode in modes:
                o,r,s=execute(d,b,mode)
                checks[mode]=check(o,r,ref,raw)
                checks[mode]['resources']=s
                # Absolute scores can exceed 1e-4 in extreme magnitudes; keep failures, don't silently relax.
                if max(checks[mode]['abs'],checks[mode]['normalized'],checks[mode]['raw_abs'])>1e-4 or checks[mode]['set_diff']:
                    save(args.out/(c['case_id']+'_diagnostics.json'),checks)
                    raise AssertionError((mode,checks[mode]))
                execute(d,b,mode)
            save(args.out/(c['case_id']+'_diagnostics.json'),checks)
            save(args.out/(c['case_id']+'_partitions.json'),{m:make(b,m,32)[3] for m in modes if m!='dense'})
            print('verified',c['case_id'],flush=True)
            for repeat in range(args.rounds):
                order=np.random.default_rng(20261208+repeat).permutation(modes)
                if ci%2:order=order[::-1]
                for slot,mode in enumerate(order):
                    o,r,s=execute(d,b,mode)
                    row=dict(case_id=c['case_id'],repeat=repeat,slot=slot,mode=mode,**s)
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);f.flush()
            print('timed',c['case_id'],flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
