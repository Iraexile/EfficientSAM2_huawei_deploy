"""Offline Self-Attention support maps for CFA-01."""
import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cfa00"))
import replay as cfa
from region_probe import region_map

N = 4096
MASSES = (.90, .95, .99)
SIZES = (4, 8)
TOKEN_IDS = np.arange(N)
YX = np.column_stack((TOKEN_IDS // 64, TOKEN_IDS % 64))
TILE = (YX[:, 0] // 16) * 4 + YX[:, 1] // 16
FIELDS = {
    "query": "video frame layer query region size threshold tokens blocks token_block_cover bbox_area components q_outside_bbox abs_dist_mean dist_p50 dist_p90 local_mass normalized_entropy block_mass block_ids",
    "pair": "video frame layer query other relation size support cosine jaccard weighted_jaccard common_mass_q common_mass_other union intersect",
    "tile": "video frame layer tile size threshold sampled_queries union intersection reuse union_mass_min extra_fraction union_ids intersection_ids",
    "strategy": "video frame layer query tile region size strategy source_frame mass recall precision relative_delta error_over_residual loaded_blocks",
    "cost": "video frame layer size round acquire_scores_ms block_reduce_ms update_maps_ms query_lookup_ms",
}

def visual_blocks(size):
    side = 64 // size
    return (YX[:,0] // size) * side + YX[:,1] // size

def groups(values, labels, count):
    order = np.argsort(labels, kind="stable")
    return values[:,order].reshape(len(values), count, -1).sum(axis=2)

def ranked(x):
    order = np.argsort(-x, axis=1, kind="stable")
    mass = np.take_along_axis(x, order, axis=1).cumsum(axis=1)
    return order, mass

def mask_mass(order, mass, threshold):
    active = np.column_stack((np.ones(len(mass), dtype=bool), mass[:,:-1] < threshold))
    mask = np.empty_like(active)
    np.put_along_axis(mask, order, active, axis=1)
    return mask

def mask_top(order, count):
    mask = np.zeros_like(order, dtype=bool)
    np.put_along_axis(mask, order[:,:count], True, axis=1)
    return mask

def connected(mask, side):
    pending = set(np.flatnonzero(mask).tolist())
    count = 0
    while pending:
        todo = [pending.pop()]
        count += 1
        while todo:
            i = todo.pop()
            y, x = divmod(i, side)
            for j, allowed in ((i-1,x>0),(i+1,x<side-1),
                               (i-side,y>0),(i+side,y<side-1)):
                if allowed and j in pending:
                    pending.remove(j)
                    todo.append(j)
    return count

def fit_maps(block_mass, tile_ids, count):
    scores = np.stack([block_mass[tile_ids==tile].mean(axis=0) for tile in range(16)])
    global_ids = np.argsort(-scores.mean(axis=0), kind="stable")[:count]
    region_ids = np.argsort(-scores, axis=1, kind="stable")[:,:count]
    return global_ids, region_ids, scores

def kv_value_error(p, values, weights, selector, residual):
    projected = p @ values @ weights.T
    kept = p * selector
    alpha = kept.sum(axis=1)
    approximate = ((kept/alpha[:,None]) @ values) @ weights.T
    absolute = np.linalg.norm(approximate-projected, axis=1)
    return alpha, absolute/np.maximum(1e-8,np.linalg.norm(projected,axis=1)), absolute/np.maximum(1e-8,residual)

def pair_metrics(p, support, left, right):
    a, b = support[left], support[right]
    inter = a & b
    union = a | b
    x, y = p[left], p[right]
    common_weight = np.minimum(x,y)*inter
    larger = np.maximum(x*a,y*b)
    return np.column_stack((inter.sum(1)/union.sum(1),common_weight.sum(1)/larger.sum(1),
                            (x*inter).sum(1),(y*inter).sum(1),union.sum(1),inter.sum(1)))

def attention_for_state(q,k,v,mode,pointers=None):
    # The next-frame SMR state is independently captured in every input snapshot.
    # No consumer in the current four-layer forward reads the diagnostic recent return.
    return sdpa(q,k,v,dropout_p=0), q.new_empty((0,0)) if pointers is not None else None

def sample_protocol():
    env = json.loads((HERE.parent/"cfa00/evidence/environment.json").read_text(encoding="utf-8"))
    queries = np.array(env["sampled_query_ids"])
    y,x = YX[queries].T
    left = np.r_[queries,queries,queries]
    right = np.r_[y*64+(x^1), ((y//16)*16+(y+7)%16)*64+(x//16)*16+(x+7)%16,
                  ((y+31)%64)*64+(x+29)%64]
    held = np.unique(np.r_[left,right])
    rng = np.random.default_rng(20261209)
    calibration = np.concatenate([rng.choice(np.setdiff1d(TOKEN_IDS[TILE==tile],held),16,replace=False)
                                  for tile in range(16)])
    requested = np.r_[held,calibration]
    indices = {int(query): i for i,query in enumerate(requested)}
    return queries,left,right,calibration,requested,indices

def capture_reference(data, result, layers, frame):
    check=cfa.differences(result,data["reference_ma_output"].reshape_as(result))
    assert check["pass"], check
    events=data["captured"]
    if isinstance(events,dict):
        events=events["events"]
    for layer, detail in enumerate(layers):
        event,=[e for e in events if int(e["frame"])==frame and int(e["object_id"])==1 and int(e["layer"])==layer]
        assert np.array_equal(event["block_ids"],detail["block"])
        assert cfa.differences(detail["cross"],data[f"reference_cross_output_l{layer}"].reshape_as(detail["cross"]))["pass"]
    return check["max_abs"]

def run_layer(handle, maps, previous, labels, base, data, weights, proto):
    queries,left,right,calibration,requested,index = proto
    q_ids=np.array([index[int(x)] for x in queries])
    a_ids=np.array([index[int(x)] for x in left])
    b_ids=np.array([index[int(x)] for x in right])
    cal=np.array([index[int(x)] for x in calibration])
    rel=np.repeat(("adjacent","same_tile","far"),len(queries))
    q,k,v,_,state=data
    q_sample=q[0,0,requested].contiguous()
    k=k[0,0].contiguous()
    values=v[0,0].contiguous().numpy()
    residual=state[0,queries].norm(dim=-1).numpy()

    def acquire():
        return torch.softmax((q_sample@k.T)*cfa.SCALE,dim=-1).numpy()

    p=acquire()
    p_left,p_right=p[a_ids],p[b_ids]
    cosine=(p_left*p_right).sum(1)/np.sqrt((p_left*p_left).sum(1)*(p_right*p_right).sum(1))
    token_order,token_mass=ranked(p)
    token_masks={t:mask_mass(token_order,token_mass,t) for t in MASSES}
    token_support={"top128":mask_top(token_order,128),**{str(t):mask for t,mask in token_masks.items()}}
    for name,support in token_support.items():
        values_pair=pair_metrics(p,support,a_ids,b_ids)
        for i,(jac,wjac,m1,m2,union,inter) in enumerate(values_pair):
            handle["pair"].writerow((*base,left[i],right[i],rel[i],1,name,cosine[i],jac,wjac,m1,m2,int(union),int(inter)))
    distance=np.abs(YX[queries,None]-YX[None,:]).max(2)
    distance_mass=np.stack([(p[q_ids]*(distance==d)).sum(1) for d in range(64)],axis=1)
    distance_cdf=distance_mass.cumsum(1)
    entropy=-(p[q_ids]*np.log(np.maximum(p[q_ids],1e-38))).sum(1)/np.log(N)
    for size in SIZES:
        side=64//size
        block_count=side*side
        budget=1024//(size*size)
        key_labels=visual_blocks(size)
        bmass=groups(p,key_labels,block_count)
        bo,bm=ranked(bmass)
        block_masks={t:mask_mass(bo,bm,t) for t in MASSES}
        block_support={"top_budget":mask_top(bo,budget),**{str(t):mask for t,mask in block_masks.items()}}
        for name,support in block_support.items():
            for i,(jac,wjac,m1,m2,union,inter) in enumerate(pair_metrics(bmass,support,a_ids,b_ids)):
                handle["pair"].writerow((*base,left[i],right[i],rel[i],size,name,cosine[i],jac,wjac,m1,m2,int(union),int(inter)))
        for threshold,support in block_masks.items():
            for i,(query,row) in enumerate(zip(queries,q_ids)):
                mask=support[row]
                ids=np.flatnonzero(mask)
                token_cover=len(np.unique(key_labels[token_masks[threshold][row]]))
                by,bx=ids//side,ids%side
                qy,qx=YX[query]//size
                bbox=(int(by.max()-by.min()+1)*int(bx.max()-bx.min()+1)*size*size)
                out=int(not(by.min()<=qy<=by.max() and bx.min()<=qx<=bx.max()))
                handle["query"].writerow((*base,query,labels[query],size,threshold,token_masks[threshold][row].sum(),
                    len(ids),token_cover,bbox,connected(mask,side),out,(distance_mass[i]*np.arange(64)).sum(),
                    np.searchsorted(distance_cdf[i],.50),np.searchsorted(distance_cdf[i],.90),
                    distance_mass[i,:5].sum(),entropy[i],bmass[row,mask].sum()," ".join(map(str,ids))))
            for tile in range(16):
                rows=q_ids[TILE[queries]==tile]
                sampled=support[rows]
                union=sampled.any(0)
                inter=sampled.all(0)
                used=sampled.sum()
                handle["tile"].writerow((*base,tile,size,threshold,len(rows),union.sum(),inter.sum(),
                    used/max(1,union.sum()),bmass[rows][:,union].sum(1).min(),1-used/(len(rows)*union.sum()),
                    " ".join(map(str,np.flatnonzero(union)))," ".join(map(str,np.flatnonzero(inter)))))
        glob,region,means=fit_maps(bmass[cal],TILE[calibration],budget)
        maps.append(dict(video=base[0],frame=base[1],layer=base[2],size=size,
                         global_ids=glob.tolist(),region_ids=region.tolist(),
                         tile_probability_mean=means.tolist()))
        key=(base[2],size)
        if base[1]==7:
            previous[key]=region.copy()
        candidates={"global":(base[1],np.broadcast_to(glob,(len(queries),budget))),
                    "region":(base[1],region[TILE[queries]]),
                    "query_oracle":(base[1],bo[q_ids,:budget])}
        if base[1]==8:
            candidates["temporal"]=(7,previous[key][TILE[queries]])
        for name,(source,choice) in candidates.items():
            selected=np.zeros((len(queries),block_count),dtype=bool)
            np.put_along_axis(selected,choice,True,axis=1)
            alpha,err,relative_state=kv_value_error(p[q_ids],values,weights,selected[:,key_labels],residual)
            overlap=(selected & block_masks[.95][q_ids]).sum(1)
            recall=overlap/block_masks[.95][q_ids].sum(1)
            for i,query in enumerate(queries):
                handle["strategy"].writerow((*base,query,TILE[query],labels[query],size,name,source,
                    alpha[i],recall[i],overlap[i]/budget,err[i],relative_state[i],budget))
        # Warmup is the work above. Cost samples are diagnostic, not a policy latency comparison.
        for repeat in range(3):
            start=time.perf_counter_ns()
            pcm=acquire()
            mid=time.perf_counter_ns()
            stats=groups(pcm[cal],key_labels,block_count)
            reduced=time.perf_counter_ns()
            _,r,_=fit_maps(stats,TILE[calibration],budget)
            built=time.perf_counter_ns()
            _=r[TILE[queries]]
            looked=time.perf_counter_ns()
            handle["cost"].writerow((*base,size,repeat,*((b-a)/1e6 for a,b in
                zip((start,mid,reduced,built),(mid,reduced,built,looked)))))

def main():
    parser=argparse.ArgumentParser()
    for name in ("workspace","kvr01","kvr011","gt","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    proto=sample_protocol()
    assert np.all(np.bincount(TILE[proto[0]],minlength=16)>0)
    runner=cfa.Replay(args.workspace)
    inventory=[]; manifests=[]; maps=[]
    with ExitStack() as stack:
        handle={}
        for kind,fields in FIELDS.items():
            file=stack.enter_context((args.out/(kind+".csv")).open("w",encoding="utf-8",newline=""))
            handle[kind]=csv.writer(file,lineterminator="\n")
            handle[kind].writerow(fields.split())
        stack.enter_context(patch.object(cfa,"attention",attention_for_state))
        stack.enter_context(patch.object(cfa,"smr",lambda _: torch.empty(0,dtype=torch.int64)))
        model_sha=cfa.sha(args.workspace/"pc/checkpoints/sam2.1_hiera_tiny.pt")
        source_sha={key:cfa.sha(args.workspace/"pc/structured_memory/v3_practical_u50/src"/name)
            for key,name in (("adapter","davis_runtime.py"),("sampled_runtime","sampled_runtime.py"),("sampled_o1","sampled_o1.py"))}
        for video in cfa.VIDEOS:
            root=args.kvr01 if video in ("bike-packing","drift-straight") else args.kvr011
            manifest=json.loads((root/video/"capture_manifest.json").read_text(encoding="utf-8-sig"))
            found=[f for f in manifest["online_frames"] if (root/video/f"F{f:02d}"/"curr.npy").is_file()]
            inventory.append(dict(video=video,frame_files_present=found,
                                  audited_frames=list(cfa.FRAMES),evaluated_pairs=[[7,8]]))
            previous={}
            for frame in cfa.FRAMES:
                data,manifest=cfa.load_case(root,video,frame)
                assert model_sha==manifest["source_hashes"]["checkpoint"]
                assert all(manifest["source_hashes"][k]==v for k,v in source_sha.items())
                result,detail=runner.run(data,inspect=True)
                manifest["replay_max_abs"]=capture_reference(data,result,detail,frame)
                manifests.append(manifest)
                masks,_=region_map(args.gt,video,frame)
                labels=np.full(N,"void",dtype="<U12")
                for name,mask in masks.items():
                    labels[mask.numpy()]=name
                for layer,items in enumerate(detail):
                    weights=runner.ma.layers[layer].self_attn.out_proj.weight.detach().numpy()
                    run_layer(handle,maps,previous,labels,(video,frame,layer),items["self_data"],weights,proto)
                print(video,frame,manifest["replay_max_abs"],flush=True)
    cfa.dump(args.out/"sample_manifest.json",dict(inventory=inventory,cases=manifests,queries=proto[0].tolist(),
             calibration=proto[3].tolist(),score_rows=len(proto[4]),torch=torch.__version__,threads=4))
    cfa.dump(args.out/"maps.json",maps)

if __name__=="__main__":
    with torch.inference_mode():
        main()
