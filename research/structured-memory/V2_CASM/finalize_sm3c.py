"""Verify original assets, divergence reproduction, and hash SM3-C delivery."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'sm3c_results'
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    original=json.loads((HERE/'assets_sha256.json').read_text());checked=0
    for rel,v in original.items():
        if '/vendor/' in rel or '/checkpoints/' in rel:
            assert digest(ROOT/rel)==v['sha256'],rel;checked+=1
    oldmeta=json.loads((ROOT/'pc/structured_memory/p0/topk/run_meta.json').read_text())
    for name,sha in oldmeta['frame_sha256'].items():assert digest(ROOT/'pc/golden/video18'/name)==sha
    changes=[]
    for layout in ('E_gray','D_binary'):
        main=OUT/f'mtp_{layout}_segment';evidence=OUT/f'evidence/mtp_{layout}_segment'
        a=np.load(main/'first_mask_divergence.npz');b=np.load(evidence/'first_mask_divergence.npz')
        assert np.array_equal(a['candidate'],b['candidate']) and np.array_equal(a['reference'],b['reference'])
        where=np.argwhere(a['candidate']!=a['reference']);assert len(where)==2
        for layer,token in where:changes.append(dict(layout=layout,frame=17,layer=int(layer),token=int(token),candidate=bool(a['candidate'][layer,token]),reference=bool(a['reference'][layer,token])))
        for l in range(4):
            d=np.load(evidence/f'evidence_ca_f17_l{l}.npz');assert np.isfinite(d['recent_scores']).all()
        assert (evidence/'evidence_pool_buffers.npz').exists()
    with (OUT/'first_mask_changes.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=changes[0]);w.writeheader();w.writerows(changes)
    (OUT/'delivery_validation.json').write_text(json.dumps(dict(status='PASS',original_vendor_weight_hashes_checked=checked,video_frames_checked=len(oldmeta['frame_sha256']),independent_divergence_reruns=2,exact_reproduced_mask_bits=4),indent=2))
    sources=['sm3c_online.py','sm3c_batch.ps1','verify_sm3c.py','summarize_sm3c.py','finalize_sm3c.py','SM3C_ACCEPTANCE_REPORT.md','SM3C_OWNERSHIP_AUDIT.md','SM4_NATIVE_VULKAN_PLAN.md','core.py']
    files=[HERE/n for n in sources]+[p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_sha256.json']+list(HERE.glob('sm3c*.log'))
    manifest={p.relative_to(ROOT).as_posix():dict(sha256=digest(p),bytes=p.stat().st_size) for p in files}
    for name in oldmeta['frame_sha256']:
        p=ROOT/'pc/golden/video18'/name;manifest[p.relative_to(ROOT).as_posix()]=dict(sha256=digest(p),bytes=p.stat().st_size)
    (OUT/'delivery_sha256.json').write_text(json.dumps(manifest,indent=2))
    print('delivery/source/input files hashed',len(manifest),'total bytes',sum(v['bytes'] for v in manifest.values()))
if __name__=='__main__':main()
