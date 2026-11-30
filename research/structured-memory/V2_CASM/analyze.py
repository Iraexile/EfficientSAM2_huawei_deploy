"""Read existing P0/P1 assets, save SM3-A results only in this directory."""
import csv, hashlib, json, time
from pathlib import Path
import numpy as np
from casm import signatures, layouts, intervals, restore_ids, optimal_cycle, cycle_cost, GRAY

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
P0=ROOT/'pc/structured_memory/p0'
assets={}
def record(p):
    p=Path(p)
    key=p.relative_to(ROOT).as_posix()
    if key not in assets:
        assets[key]={'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'bytes':p.stat().st_size}
    return p
def csvout(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    union=[]; sigrows=[]; layoutrows=[]; grayrows=[]; liferows=[]; numeric=[]; cache={}
    for policy in ('topk','mtp'):
        events=[json.loads(x) for x in record(P0/policy/'events.jsonl').read_text().splitlines()]
        ma={e['frame']:e for e in events if e['event']=='ma_call'}
        gens=[e for e in events if e['event']=='mask_gen']
        for event in gens:
            g=event['frame']; obj=event['obj']; frame=g-1
            z=np.load(record(P0/policy/f'masks/gen_f{g:03d}_o{obj}.npz'))
            masks=np.stack([z[f'layer{l}'] for l in range(4)])
            s=signatures(masks); counts=masks.sum(1); n=int((s>0).sum()); m=int(counts.sum())
            present=tuple(int(x) for x in np.unique(s) if x)
            if present not in cache:
                t=time.perf_counter();cost,route=optimal_cycle(present)
                cache[present]=(cost,route,(time.perf_counter()-t)*1000)
            cost,route,oraclems=cache[present]
            row=dict(policy=policy,object=obj,memory_frame=frame,generated_at=g,
                     **{f'l{l}_tokens':int(counts[l]) for l in range(4)},union=n,
                     intersection=int(np.all(masks,axis=0).sum()),m=m,n_over_4096=n/4096,
                     m_over_n=m/n if n else 0,payload_reduction=1-n/4096,
                     dense_feature_bytes=4096*64*4,union_feature_bytes=n*64*4,
                     shared_vs_four_arrays_saved_bytes=(m-n)*64*4)
            for a in range(4):
                for b in range(a+1,4):
                    inter=int((masks[a]&masks[b]).sum()); uu=int((masks[a]|masks[b]).sum())
                    row[f'inter_{a}{b}']=inter;row[f'jaccard_{a}{b}']=inter/uu if uu else 1
            pop=np.array([int(x).bit_count() for x in s])
            for hits in range(1,5): row[f'hits{hits}_of_union']=int((pop==hits).sum())/n if n else 0
            union.append(row)
            if policy=='topk': assert np.all(counts==204) and 204<=n<=816
            for group in range(1,16):
                sigrows.append(dict(policy=policy,object=obj,memory_frame=frame,signature=group,
                                    tokens=int((s==group).sum()),present_groups=len(present)))
            gray=[x for x in GRAY if x in present]
            grayrows.append(dict(policy=policy,object=obj,memory_frame=frame,groups=len(present),
                binary_R=cycle_cost(present)//2,gray_R=cycle_cost(gray)//2,optimal_R=cost//2,
                gray_gap=(cycle_cost(gray)-cost)//2,oracle_cpu_ms=oraclems,optimal_route=str(route)))
            # A generated mask describes memory g-1, not memory g.
            reads=[];full=[];hits=[]
            for t in sorted(ma):
                ids=[0]+list(range(max(1,t-6),t))
                if frame not in ids:continue
                if t>=7 and max(1,t-6)<=frame<=t-2:
                    reads.append(t)
                    for l in range(4):
                        consumed=np.load(record(P0/policy/f'masks/consume_f{t:03d}_o{obj}_l{l}.npy')).reshape(5,4096)
                        assert np.array_equal(consumed[frame-(t-6)],masks[l])
                else: full.append(t)
            earliest=max(7,frame+2)
            liferows.append(dict(policy=policy,object=obj,memory_frame=frame,mask_generated_at=g,
                last_observed_full=max(full,default=-1),earliest_compress_before_frame=earliest,
                observed_sparse_reuses=len(reads),sparse_read_frames=str(reads),expected_evict_before=frame+7,
                right_censored=int(frame+7>max(ma)),scope='P0_FORWARD_STRIDE1_NO_REPROMPT_ONLY'))
            # Use saved actual features/positions from first sparse read, or latest full read.
            t=reads[0] if reads else (full[-1] if full else None)
            if t is None: continue
            d=np.load(record(P0/policy/f'ma_io/ma_f{t:03d}.npz'))
            ids=[0]+list(range(max(1,t-6),t)); ix=ids.index(frame)
            feat=d['memory'][ix*4096:(ix+1)*4096]
            pos=d['memory_pos'][ix*4096:(ix+1)*4096]
            for name,order in layouts(masks).items():
                packed_feature=feat[order].copy()
                packed_position=pos[order].copy()
                if name=='F_per_layer':
                    offset=0
                for l,mask in enumerate(masks):
                    if name=='F_per_layer':
                        begin=offset
                        q=order[offset:offset+int(mask.sum())];offset+=len(q)
                        lengths=np.array([len(q)]) if len(q) else np.array([],dtype=int)
                        restored=q
                        stored=m
                        restored_feature=packed_feature[begin:offset]
                        restored_position=packed_position[begin:offset]
                    else:
                        q,inv=restore_ids(order,mask);restored=q[inv]
                        _,lengths=intervals(mask[order]);stored=len(order)
                        restored_feature=packed_feature[mask[order]][inv]
                        restored_position=packed_position[mask[order]][inv]
                    expected=np.flatnonzero(mask)
                    exact=np.array_equal(restored,expected) and np.array_equal(restored_feature.view(np.uint8),feat[expected].view(np.uint8)) and np.array_equal(restored_position.view(np.uint8),pos[expected].view(np.uint8))
                    assert exact
                    layoutrows.append(dict(policy=policy,object=obj,memory_frame=frame,layout=name,layer=l,
                        stored_tokens=stored,read_tokens=len(q),ranges=len(lengths),min_range=int(lengths.min()) if len(lengths) else 0,
                        max_range=int(lengths.max()) if len(lengths) else 0,mean_range=float(lengths.mean()) if len(lengths) else 0,
                        feature_logical_read_bytes=len(q)*256,feature_position_logical_read_bytes=len(q)*512,
                        token_id_bytes=stored*4,signature_bytes=n if name in ('D_binary','E_gray') else 0,
                        descriptor_bytes=len(lengths)*8,strict_reorder_tokens=int(np.count_nonzero(q!=expected)),
                        assumed_alignment=16,range_start_misaligned=0))
                    numeric.append(dict(policy=policy,memory_frame=frame,replay_frame=t,layer=l,layout=name,
                        test='STRICT_FEATURE_POSITION_IDS',status='PASS',maxabs=0,violations=0,total=len(q)*128))
            print(policy,'memory',frame,'union',n,'gray/optimal',cycle_cost(gray)//2,cost//2,flush=True)
        # Logical live payload at each read; dense pool capacity is not reduced by this.
        for t in sorted(ma):
            ids=[0]+list(range(max(1,t-6),t));dense=len(ids)*4096*256;compact=dense
            for frame in ids[1:]:
                if t>=max(7,frame+2):
                    r=next(x for x in union if x['policy']==policy and x['memory_frame']==frame)
                    compact-=4096*256-r['union_feature_bytes']
            hits.append(dict(policy=policy,frame=t,dense_feature_bytes=dense,casm_feature_payload_bytes=compact))
        if policy=='topk':storage=hits
        else:storage+=hits
    for name,rows in [('union_statistics.csv',union),('signature_statistics.csv',sigrows),('layout_comparison.csv',layoutrows),('graycode_oracle.csv',grayrows),('lifecycle_trace.csv',liferows),('numeric_oracle.csv',numeric),('storage_curve.csv',storage)]:csvout(name,rows)
    summary={}
    for policy in ('topk','mtp'):
        subset=[r for r in union if r['policy']==policy]
        summary[policy]={k:{'mean':float(np.mean([r[k] for r in subset])), 'median':float(np.median([r[k] for r in subset])), 'min':float(min(r[k] for r in subset)),'max':float(max(r[k] for r in subset))} for k in ['union','intersection','m_over_n','n_over_4096','payload_reduction','shared_vs_four_arrays_saved_bytes']}
    summary['gray_gap_max']=max(r['gray_gap'] for r in grayrows)
    summary['full_15_gray_R']=cycle_cost(GRAY)//2
    (OUT/'analysis_summary.json').write_text(json.dumps(summary,indent=2))
    # hash source and input reports too; checksums are re-read by validate.py.
    for p in [ROOT/'pc/structured_memory/p0_smr_trace.py',ROOT/'pc/vendor/Efficient-SAM2/sam2/modeling/sam2_base.py',ROOT/'pc/vendor/Efficient-SAM2/build_model/window_bypass.py',ROOT/'pc/vendor/Efficient-SAM2/sam2/sam2_video_predictor_with_bypass.py']:
        record(p)
    (OUT/'assets_sha256.json').write_text(json.dumps(assets,indent=2))

if __name__=='__main__':main()
