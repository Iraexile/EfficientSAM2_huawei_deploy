"""Independent result/allocator replay checker, source & asset hash verifier."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'sm3b_results'
def read(n):return list(csv.DictReader((OUT/n).open()))
def main():
    life=read('lifecycle_summary.csv');assert len(life)==10
    assert all(int(x['remaining_blocks'])==0 and int(x['checks'])==612 and int(x['index_builds'])==15 for x in life)
    numeric=read('numeric_validation.csv');assert len(numeric)==6120
    assert all(r['feature_bitwise']=='True' and r['position_bitwise']=='True' and float(r['maxabs'])==0 for r in numeric)
    attn=read('attention_validation.csv');assert len(attn)==960 and all(r['status']=='PASS' and int(r['mask_changes'])==0 for r in attn)
    costs=read('layout_read_cost.csv');assert all(int(r['index_full_scans'])==0 for r in costs)
    # Reconstruct allocation occupancy and reference ownership from actual allocator events.
    allocations={};refs={};recycles=0
    for r in read('allocator_trace.csv'):
        key=(r['policy'],r['layout'],r.get('pool'),r.get('block'),r.get('generation'),r.get('epoch'))
        op=r['op']
        if op=='ALLOCATE':assert key not in allocations;allocations[key]='LIVE';refs[key]=set()
        elif op in ('RETAIN','RETAIN_FULL'):assert allocations[key]=='LIVE';refs[key].add(r['ticket'])
        elif op=='RELEASE':assert r['ticket'] in refs[key];refs[key].remove(r['ticket'])
        elif op=='RETIRE':assert allocations[key]=='LIVE';allocations[key]='RETIRED'
        elif op=='RECYCLE':assert allocations[key]=='RETIRED' and not refs[key];del allocations[key];del refs[key];recycles+=1
    assert not allocations and not refs
    accounts=read('memory_accounting.csv')
    for r in accounts:
        capacity=int(r['capacity_bytes']);occupied=int(r['occupied_bytes']);payload=int(r['payload_bytes'])
        assert 0<=payload<=occupied<=capacity
        assert occupied-payload==int(r['internal_fragmentation_bytes'])
        assert occupied%4096==0 and occupied+int(r['free_bytes'])==capacity
    assets={}
    for filename in ('assets_sha256.json','attention_assets_sha256.json'):
        for rel,info in json.loads((OUT/filename).read_text()).items():
            if rel in assets:assert assets[rel]['sha256']==info['sha256']
            assets[rel]=info
    original=json.loads((HERE/'assets_sha256.json').read_text())
    for rel,info in original.items():
        if 'vendor/' in rel or 'checkpoints/' in rel:assets[rel]=info
    for rel,info in assets.items():assert hashlib.file_digest((ROOT/rel).open('rb'),'sha256').hexdigest()==info['sha256'],rel
    outputs=list((OUT/'numeric_outputs').glob('*.npz'));assert len(outputs)==48
    for p in outputs:
        d=np.load(p);a=d['out'].astype(np.float64);b=d['reference'].astype(np.float64)
        assert np.all(np.isfinite(a)) and np.all(np.abs(a-b)<=1e-4+1e-4*np.abs(b)),p
        assert len(set(d['token_ids'].tolist()))==len(d['token_ids'])
    result=dict(status='PASS',trace_configurations=10,lifecycle_reads=6120,attention_checks=960,
        allocator_recycles=recycles,remaining_allocations=0,read_time_full_scans=0,verified_assets=len(assets),independently_verified_output_files=len(outputs),
        attention_maxabs=max(float(r['maxabs']) for r in attn if r['test']=='ATTENTION'),
        sync_scope='PC simulated fences; not Vulkan validation')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
