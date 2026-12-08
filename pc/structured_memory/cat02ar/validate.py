"""Held-out validation and controlled address-topology intervention."""
import runtime
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch,triton
import replay as r
from plans import make as python_make,tokens,features
from native import native_make,frontier_make
from kernels import attention_chunkd
HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--private',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--controls',action='store_true')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    chosen=json.loads((HERE/'evidence/calibration/frontiers.json').read_text())['chosen']
    r.KERNEL=attention_chunkd;r.DEFAULT_BQ=chosen['bq'];r.WARPS=chosen['warps']
    # Only partition allocation & native planning in timed path: debug reconstruction excluded explicitly.
    def plan(blocks,mode,cap=32):
        if mode in ('frontier','uniform','locality'):
            coef=chosen
            alpha,beta,over=coef['alpha'],coef['beta'],coef['overhead']
            if mode=='uniform':beta=0
            if mode=='locality':beta=alpha*64
            ix,st,ln=frontier_make(blocks,coef['splits'],alpha,beta,over)
            # execute's statistics need sizes only, not semantic reconstruction.
            groups=[range(max(1,int(l)//16)) for s,l in zip(st,ln) if s<2048]
        elif mode in ('flat','geometry','direct','component','single'):
            import native
            b=np.array(blocks,np.int32);ix=np.empty(7228,np.int32);st=np.empty(400,np.int32);ln=np.empty(400,np.int32)
            n=native.lib.plan(b.ctypes.data,dict(flat=0,geometry=1,direct=2,component=3,single=4)[mode],cap,ix.ctypes.data,st.ctypes.data,ln.ctypes.data)
            st=st[:n];ln=ln[:n];groups=[range(int(l)//16) for s,l in zip(st,ln) if s<2048]
        else:return python_make(blocks,mode,cap)
        assert len(set(ix.tolist()))==7228
        return ix,st,ln,groups
    # Validation is outside timing; timed planner avoids Python set construction.
    def fastplan(blocks,mode,cap=32):
        ix,st,ln,g=plan(blocks,mode,cap)
        if layout=='canonical':
            ix=lookup[ix]
        return ix,st,ln,g
    r.make=fastplan
    manifest=json.loads((HERE.parent/'cat01/evidence/capture_manifest.json').read_text())['cases']
    selected=json.loads((HERE/'evidence/phase2/design.json').read_text())['chosen']
    modes=['dense','single','flat','geometry','direct','frontier','uniform','locality']
    details=[];design=[]
    with (args.out/'timings.csv').open('w',newline='') as f:
        wr=None
        for ci,cid in enumerate(selected[:1] if args.controls else selected):
            c=next(x for x in manifest if x['case_id']==cid);d=r.load(c,args.private)
            b0=c['block_ids'];t0=tokens(b0);baseK=d['k_full_post'].clone();baseV=d['v_full_post'].clone()
            source_reference=d['output_ref'];source_recent=d['recent_scores']
            topos=dict(real=b0)
            if args.controls:
                topos=dict(rectangle=list(range(128)),checker=[i for i in range(256) if (i//16+i%16)%2==0],
                           stripes=[i for i in range(256) if i%2==0],
                           random=sorted(np.random.default_rng(267).choice(256,128,replace=False).tolist()))
            for name,blocks in topos.items():
                tid=tokens(blocks)
                for layout in (['spatial','canonical'] if args.controls else ['spatial']):
                    lookup=np.arange(9276,dtype=np.int32);lookup[tid]=np.arange(2048)
                    d['k_full_post']=baseK.clone();d['v_full_post']=baseV.clone()
                    if layout=='spatial':
                        d['k_full_post'][tid]=baseK[t0];d['v_full_post'][tid]=baseV[t0]
                    else:
                        d['k_full_post'][:2048]=baseK[t0];d['v_full_post'][:2048]=baseV[t0]
                    label=f'{cid}_{name}_{layout}'
                    design.append(dict(label=label,topology=features(set(blocks)),blocks=blocks,layout=layout))
                    ref,raw,_=r.execute(d,blocks,'dense')
                    invariant=r.check(ref,raw,source_reference,source_recent)
                    checks={}
                    # Warm every mode before any timing, no outcome-dependent selection.
                    for mode in modes:
                        for warm in range(2):o,rec,_=r.execute(d,blocks,mode)
                        ck=r.check(o,rec,ref,raw);checks[mode]=ck
                        if max(ck['abs'],ck['normalized'],ck['raw_abs'])>1e-4 or ck['set_diff']:
                            r.save(args.out/(label+'_FAIL.json'),checks);raise AssertionError((label,mode,ck))
                    details.append(dict(label=label,permutation_invariant=invariant,checks=checks))
                    r.save(args.out/'diagnostics.json',details)
                    for repeat in range(8):
                        order=np.random.default_rng(991+repeat).permutation(modes)
                        if ci%2:order=order[::-1]
                        for slot,mode in enumerate(order):
                            o,rec,stat=r.execute(d,blocks,mode)
                            row=dict(label=label,case_id=cid,topology=name,layout=layout,repeat=repeat,slot=slot,mode=mode,**stat)
                            if wr is None:wr=csv.DictWriter(f,fieldnames=list(row));wr.writeheader()
                            wr.writerow(row);f.flush()
                    print('timed',label,flush=True)
    r.save(args.out/'design.json',dict(chosen=chosen,modes=modes,inputs=design,held_out=selected[1:],
           note='Controls move paired post-RoPE K/projected V values together; original positional content is preserved, not recomputed for destination addresses. No quality claim.',
           cost='all host work in execute included, including the defensive uniqueness check; excluded baseline bank construction is a controlled input preparation'))
if __name__=='__main__':
    with torch.inference_mode():main()
