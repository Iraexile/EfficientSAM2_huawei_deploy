"""Interleaved controlled intervention, with identical numerical payload and token count."""
import runtime
import csv,json,time
from pathlib import Path
import numpy as np
import torch,triton
import replay as r
import native
from native import frontier_make
from plans import tokens
from kernels import attention_chunkd
HERE=Path(__file__).resolve().parent
def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--private',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    cid=json.loads((HERE/'evidence/phase2/design.json').read_text())['chosen'][0]
    case=next(c for c in json.loads((HERE.parent/'cat01/evidence/capture_manifest.json').read_text())['cases'] if c['case_id']==cid)
    d0=r.load(case,args.private);old=tokens(case['block_ids'])
    coef=json.loads((HERE/'evidence/calibration/frontiers.json').read_text())['chosen']
    r.KERNEL=attention_chunkd;r.DEFAULT_BQ=coef['bq'];r.WARPS=coef['warps']
    topologies={'rectangle':list(range(128)),'checker':[i for i in range(256) if (i//16+i%16)%2==0]}
    modes=['dense','flat','geometry','fastgeometry','frontier']
    # Identity of both geometric implementations is checked on all 72 cases + controls before timing.
    def plan(blocks,mode,cap=32):
        if mode=='frontier':
            ix,st,ln=frontier_make(blocks,coef['splits'],coef['alpha'],coef['beta'],coef['overhead'])
        else:
            b=np.asarray(blocks,np.int32);ix=np.empty(7228,np.int32);st=np.empty(400,np.int32);ln=np.empty(400,np.int32)
            n=native.lib.plan(b.ctypes.data,dict(flat=0,geometry=1,fastgeometry=5,single=4)[mode],cap,ix.ctypes.data,st.ctypes.data,ln.ctypes.data)
            st=st[:n];ln=ln[:n]
        if layout=='canonical':ix=lookup[ix]
        return ix,st,ln,[range(max(1,int(l)//16)) for s,l in zip(st,ln) if s<2048]
    layout='spatial';lookup=None
    allcases=json.loads((HERE.parent/'cat01/evidence/capture_manifest.json').read_text())['cases']
    for b in [c['block_ids'] for c in allcases]+list(topologies.values()):
        a=plan(b,'geometry');z=plan(b,'fastgeometry')
        assert all(np.array_equal(x,y) for x,y in zip(a[:3],z[:3]))
    r.make=plan
    jobs=[];checks={}
    for name,b in topologies.items():
        for ly in ['spatial','canonical']:
            data=dict(d0);data['k_full_post']=d0['k_full_post'].clone();data['v_full_post']=d0['v_full_post'].clone()
            t=tokens(b);dest=t if ly=='spatial' else list(range(2048))
            data['k_full_post'][dest]=d0['k_full_post'][old];data['v_full_post'][dest]=d0['v_full_post'][old]
            look=np.arange(9276,dtype=np.int32);look[t]=np.arange(2048)
            layout=ly;lookup=look
            ref,raw,_=r.execute(data,b,'dense')
            checks[name+'_'+ly]={'invariant':r.check(ref,raw,d0['output_ref'],d0['recent_scores'])}
            for mode in modes:
                o,rec,_=r.execute(data,b,mode);ck=r.check(o,rec,ref,raw)
                assert max(ck['abs'],ck['raw_abs'])<1e-4 and ck['set_diff']==0
                checks[name+'_'+ly][mode]=ck;r.execute(data,b,mode)
                jobs.append((name,ly,mode,data,b,look))
    r.save(out/'diagnostics.json',checks)
    rows=[]
    # Full 20-job random permutation each round: topology/layout/mode interleaved.
    for repeat in range(12):
        for slot,ji in enumerate(np.random.default_rng(7129+repeat).permutation(len(jobs))):
            name,layout,mode,data,b,lookup=jobs[ji]
            o,rec,s=r.execute(data,b,mode)
            rows.append(dict(repeat=repeat,slot=slot,topology=name,layout=layout,mode=mode,**s))
    with (out/'timings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    r.save(out/'design.json',dict(case=cid,rounds=12,seed_base=7129,geometry_identity_cases=74,
           intervention='paired K/V post-RoPE payload permutation; layout preparation excluded; native plan/metadata/complete attention/output projection included',
           readback='reference output/recent invariant checked; no selection or quality changes asserted'))
    import statistics as st
    summary={}
    for mode in modes:
        v={}
        for name in topologies:
            for ly in ['spatial','canonical']:
                ss=[x for x in rows if x['mode']==mode and x['topology']==name and x['layout']==ly]
                v[name+'_'+ly]={key:st.median(x[key] for x in ss) for key in ['total_ms','plan_ms','gpu_ms','attention_ms']}
        # Difference in differences per paired repeat, GPU and synchronized end-to-end separately.
        for metric in ['total_ms','gpu_ms']:
            vals=[]
            for rep in range(12):
                def at(t,l):return next(x[metric] for x in rows if x['repeat']==rep and x['mode']==mode and x['topology']==t and x['layout']==l)
                vals.append((at('checker','spatial')-at('rectangle','spatial'))-(at('checker','canonical')-at('rectangle','canonical')))
            v[metric+'_interaction']=dict(median=st.median(vals),min=min(vals),max=max(vals),positive=sum(x>0 for x in vals),raw=vals)
        summary[mode]=v
    r.save(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
