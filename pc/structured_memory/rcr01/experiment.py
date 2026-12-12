"""Matched P1 one-layer tests of regular Query and recent Memory reductions."""
from collections import defaultdict
import json
import platform
import statistics
import time

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from observe import N,CELLS,FRAME,arguments,tune,load,cfa

SELF = ("q75","q50","q50_feature")
CROSS = ("q75_full_smr","q75_weighted_smr","r75","r50")
ALL = SELF+CROSS

def now():
    return time.perf_counter_ns()

def ms(a,b):
    return (b-a)/1e6

def q_map(q, variant):
    if variant=="q50_feature":
        rows=q[0,0,CELLS]
        d01=(rows[:,0]-rows[:,1]).square().sum(1)
        d02=(rows[:,0]-rows[:,2]).square().sum(1)
        d31=(rows[:,3]-rows[:,1]).square().sum(1)
        d32=(rows[:,3]-rows[:,2]).square().sum(1)
        diagonal=torch.minimum(d01,d31)+torch.minimum(d02,d32) <= torch.minimum(d01,d02)+torch.minimum(d31,d32)
        zeros=torch.zeros_like(diagonal,dtype=torch.long)
        first=torch.where(diagonal,zeros,zeros+1)
        second=torch.where(diagonal,zeros+3,zeros+2)
        selected=CELLS.gather(1,torch.stack((first,second),dim=1))
        slot=torch.stack((~diagonal & (d02<d01),diagonal & (d31<d01),
                          ~diagonal | (d32<d02),diagonal | (d32<d31)),dim=1).long()
        # Force retained coordinates to index themselves.
        slot.scatter_(1,first[:,None],0)
        slot.scatter_(1,second[:,None],1)
    elif "75" in variant:
        selected=CELLS[:,:3]
        slot=torch.tensor([0,1,2,1]).expand_as(CELLS)
    else:
        selected=CELLS[:,[0,3]]
        slot=torch.tensor([0,0,0,1]).expand_as(CELLS)
    keep=selected.flatten().contiguous()
    inverse=torch.empty(N,dtype=torch.long)
    inverse[CELLS.flatten()]=(slot+torch.arange(len(CELLS))[:,None]*selected.shape[1]).flatten()
    assert torch.equal(keep[inverse[keep]],keep)
    return keep,inverse

def recent_ids(start,end,variant,nk):
    local=CELLS[:, :3] if variant=="r75" else CELLS[:,[0,3]]
    retained=local.flatten().sort().values
    return torch.cat((torch.arange(start),retained+start,torch.arange(end,nk)))

def smr_mass(raw,weights=None):
    p=torch.softmax(raw,dim=-1)
    return p.mean(0) if weights is None else torch.mv(p.T,weights/N)

def execute(inputs,module,pointers,kind,variant):
    q,k,v,_,state=inputs
    start=now()
    nk=k.shape[2]
    end=nk-pointers
    begin=end-N
    recent_k=k[:,:,begin:end] if kind=="cross" else None
    q_eff,k_eff,v_eff=q,k,v
    inverse=None
    weights=None
    if variant.startswith("q"):
        ids,inverse=q_map(q,variant)
        q_eff=q.index_select(2,ids)
        if variant=="q75_weighted_smr":
            weights=torch.bincount(inverse,minlength=len(ids)).float()
    elif variant.startswith("r"):
        ids=recent_ids(begin,end,variant,nk)
        k_eff=k.index_select(2,ids)
        v_eff=v.index_select(2,ids)
    gathered=now()
    raw=None
    if variant=="shared":
        logits=(q_eff@k_eff.transpose(-1,-2))*cfa.SCALE
        context=torch.softmax(logits,dim=-1)@v_eff
        raw=logits[0,0,:,begin:end]
    else:
        context=sdpa(q_eff,k_eff,v_eff,dropout_p=0)
    core=now()
    update=module.out_proj(context[:,0])
    if inverse is not None:
        update=update.index_select(1,inverse)
    residual=state+update
    projected=now()
    feedback_q=0
    if kind=="cross" and variant!="shared":
        source=q_eff if weights is not None else q
        feedback_q=source.shape[2]
        raw=(source[0,0]@recent_k[0,0].T)*cfa.SCALE
    feedback_scores=now()
    mass=smr_mass(raw,weights) if raw is not None else None
    ids=torch.topk(mass,204).indices if mass is not None else None
    stop=now()
    return dict(update=update,residual=residual,raw=raw,mass=mass,ids=ids),dict(
        nq=q_eff.shape[2],nk=k_eff.shape[2],feedback_q=feedback_q,
        core_gflop=4*q_eff.shape[2]*k_eff.shape[2]*256/1e9,
        repeated_qk_gflop=2*feedback_q*N*256/1e9,
        out_proj_gflop=2*q_eff.shape[2]*256*256/1e9,padding=0,
        select_ms=ms(start,gathered),core_ms=ms(gathered,core),output_ms=ms(core,projected),
        feedback_qk_ms=ms(projected,feedback_scores),smr_ms=ms(feedback_scores,stop),
        total_ms=ms(start,stop))

def error_stats(update,expected,state,masks,identity,case_rows):
    delta=update-expected
    norms=delta[0].norm(dim=1)
    normal=(norms/state[0].norm(dim=1).clamp_min(1e-8))
    for region,mask in {"all":torch.ones(N,dtype=torch.bool),**masks}.items():
        indices=torch.where(mask)[0]
        if len(indices)==0:
            continue
        errors=normal[indices]
        worst=indices[int(errors.argmax())]
        case_rows.append(dict(**identity,region=region,positions=len(indices),
            max_abs=float(delta[0,indices].abs().max()),
            rel_l2=float(delta[0,indices].norm()/expected[0,indices].norm().clamp_min(1e-8)),
            p95_position_l2=float(torch.quantile(norms[indices],.95)),max_position_l2=float(norms[indices].max()),
            p95_state_ratio=float(torch.quantile(errors,.95)),max_state_ratio=float(errors.max()),worst_token=int(worst)))

def comparison(name,kind,reference,new,metrics):
    row=dict(variant=name,**metrics)
    if kind=="cross":
        a,b=reference["ids"],new["ids"]
        row.update(reference_ordered_ids=a.tolist(), candidate_ordered_ids=b.tolist(),
                   top204_shared=len(set(a.tolist())&set(b.tolist())),top204_rank_equal=int((a==b).sum()),
                   mass_max_abs=float((reference["mass"]-new["mass"]).abs().max()),
                   mass_rel_l2=float((reference["mass"]-new["mass"]).norm()/reference["mass"].norm()),
                   full_raw_shape=new["raw"].shape[0]==N)
        if row["full_raw_shape"]:
            raw_check=cfa.differences(new["raw"],reference["raw"])
            row.update(raw_pass=raw_check["pass"],raw_max_abs=raw_check["max_abs"],raw_bitwise=raw_check["bitwise"])
        else:
            row.update(raw_pass=None,raw_max_abs=None,raw_bitwise=None)
    return row

def bench(inputs,module,pointers,kind,baseline,variant,identity,output_rows):
    for choice in (baseline,variant):
        execute(inputs,module,pointers,kind,choice)
    for round_id in range(3):
        order=(baseline,variant,variant,baseline) if round_id!=1 else (variant,baseline,baseline,variant)
        for slot,choice in enumerate(order):
            observed,stats=execute(inputs,module,pointers,kind,choice)
            output_rows.append(dict(**identity,baseline=baseline,candidate=variant,round=round_id,slot=slot,
                                    choice=choice,observed=float(observed["residual"][0,0,0]),**stats))
            del observed

def main():
    args=arguments(experiment=True)
    tune()
    timing=[]; numeric=[]; smrs=[]; controls=[]; isolation=[]
    for video,layer,detail,modules,pointers,masks,_ in load(args):
        for kind,attr,variants in (("self","self_attn",SELF),("cross","cross_attn_image",CROSS)):
            identity=dict(video=video,frame=FRAME,layer=layer,kind=kind)
            inputs=detail[kind+"_data"]
            module=getattr(modules,attr)
            reference=execute(inputs,module,pointers,kind,"shared")[0] if kind=="cross" else dict(update=inputs[3])
            control,shape=execute(inputs,module,pointers,kind,"dense")
            check=cfa.differences(control["update"],reference["update"])
            assert check["pass"],(identity,check)
            assert control["residual"].shape==inputs[4].shape and torch.isfinite(control["residual"]).all()
            if kind=="cross":
                meta=comparison("dense",kind,reference,control,shape)
                assert meta["raw_pass"] and meta["top204_shared"]==204 and meta["top204_rank_equal"]==204,meta
                assert torch.equal(reference["ids"],detail["smr"])
                smrs.append({**identity,**meta})
            controls.append({**identity,**check, "s64_context":"all four captured IDs match before intervention", "s64_sorted_ids":detail["block"].tolist()})
            del control
            for variant in variants:
                result,shape=execute(inputs,module,pointers,kind,variant)
                assert result["residual"].shape==inputs[4].shape
                assert torch.isfinite(result["residual"]).all()
                error_stats(result["update"],reference["update"],inputs[4],masks,
                            {**identity,"variant":variant},numeric)
                if kind=="cross":
                    smrs.append({**identity,**comparison(variant,kind,reference,result,shape)})
                    if variant.startswith("r"):
                        q,k,_,_,_=inputs
                        end=k.shape[2]-pointers
                        keep=recent_ids(end-N,end,variant,k.shape[2])
                        logits=(q[0,0]@k[0,0].T)*cfa.SCALE
                        p=torch.softmax(logits,dim=-1)
                        lost=1-p.index_select(1,keep).sum(1)
                        for token,prob in enumerate(lost.tolist()):
                            isolation.append(dict(**identity,variant=variant,query=token,omitted_mass=prob))
                        del logits,p
                del result
                for baseline in (() if args.diagnostics_only else ("dense",) if kind=="self" else ("dense","shared")):
                    bench(inputs,module,pointers,kind,baseline,variant,identity,timing)
                print(video,layer,variant,"done",flush=True)
            del reference
    if not args.diagnostics_only:
        cfa.write_csv(args.out/"timing.csv",timing)
    cfa.write_csv(args.out/"numerical.csv",numeric)
    cfa.write_csv(args.out/"recent_retention.csv",isolation)
    cfa.dump(args.out/"controls.json",controls)
    cfa.dump(args.out/"smr.json",smrs)
    cfa.dump(args.out/"backend.json",dict(torch=torch.__version__,python=platform.python_version(),
        processor=platform.processor(),threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
        float32_matmul="highest",sdpa_device="cpu"))

if __name__=="__main__":
    with torch.inference_mode():
        main()
