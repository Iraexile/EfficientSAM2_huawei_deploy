"""Independent invariants, brute-force small TSP oracle, input SHA verification."""
import csv, hashlib, itertools, json
from pathlib import Path
import numpy as np
from casm import layouts, intervals, signatures, cycle_cost, optimal_cycle, GRAY
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def main():
    checks=0
    for groups in ([1],[1,2,3],[1,3,7,15],[2,5,6,9,12,14]):
        actual,_=optimal_cycle(groups)
        expected=min(cycle_cost(p) for p in itertools.permutations(groups))
        assert actual==expected;checks+=1
    assert cycle_cost(GRAY)==16
    assert len(GRAY)==15 and len(set(GRAY))==15
    # Lower bound: 16 nonzero-length transitions, each H>=1 => R>=8.
    assert optimal_cycle(range(1,16))[0]==16;checks+=1
    for seed in range(6):
        masks=np.random.default_rng(seed).random((4,4096))<0.12
        s=signatures(masks)
        for name,order in layouts(masks).items():
            if name=='F_per_layer':continue
            rr=0
            for mask in masks:
                rr+=len(intervals(mask[order])[0])
                assert set(order[mask[order]])==set(np.flatnonzero(mask))
            if name in ('D_binary','E_gray'):
                groups=list(dict.fromkeys(int(x) for x in s[order]))
                assert rr*2==cycle_cost(groups)
            checks+=1
    assets=json.loads((OUT/'assets_sha256.json').read_text())
    for rel,info in assets.items():
        assert hashlib.file_digest((ROOT/rel).open('rb'),'sha256').hexdigest()==info['sha256'],rel
    rows=list(csv.DictReader((OUT/'numeric_oracle.csv').open()))
    assert all(r['status']=='PASS' for r in rows)
    # Independently reconstruct physical frame IDs and verify unchanged features over time.
    comparisons=0
    for policy in ('topk','mtp'):
        prev={}
        for p in sorted((ROOT/f'pc/structured_memory/p0/{policy}/ma_io').glob('*.npz')):
            t=int(p.stem.split('f')[-1]);d=np.load(p)
            key=p.relative_to(ROOT).as_posix()
            if key not in assets:
                assets[key]={'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'bytes':p.stat().st_size}
            ids=[0]+list(range(max(1,t-6),t))
            assert len(ids)*4096+int(d['num_obj_ptr_tokens'])==len(d['memory'])
            for j,f in enumerate(ids):
                feature=d['memory'][j*4096:(j+1)*4096]
                if f in prev:assert np.array_equal(feature,prev[f]);comparisons+=1
                prev[f]=feature.copy()
    checkpoint=ROOT/'pc/checkpoints/sam2.1_hiera_tiny.pt'
    digest=hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()
    for policy in ('topk','mtp'):
        meta=ROOT/f'pc/structured_memory/p0/{policy}/run_meta.json'
        assert json.loads(meta.read_text())['ckpt_sha256']==digest
        assets[meta.relative_to(ROOT).as_posix()]={'sha256':hashlib.file_digest(meta.open('rb'),'sha256').hexdigest(),'bytes':meta.stat().st_size}
    assets[checkpoint.relative_to(ROOT).as_posix()]={'sha256':digest,'bytes':checkpoint.stat().st_size}
    (OUT/'assets_sha256.json').write_text(json.dumps(assets,indent=2))
    result=dict(status='PASS',synthetic_invariants=checks,hashed_assets=len(assets),strict_layout_checks=sum(r['test']=='STRICT_FEATURE_POSITION_IDS' for r in rows),attention_checks=sum(r['test']!='STRICT_FEATURE_POSITION_IDS' for r in rows),frame_identity_comparisons=comparisons)
    (OUT/'validation_result.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
