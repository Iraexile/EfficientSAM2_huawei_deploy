"""Independently compare online masks/segmentations and ownership; no inference."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'sm3c_results'
def rows(p):return list(csv.DictReader(p.open())) if p.exists() else []
def main():
    result=[]
    for directory in sorted(OUT.iterdir()):
        if not directory.is_dir() or not (directory/'summary.json').exists():continue
        meta=json.loads((directory/'summary.json').read_text());policy=meta['policy'];base=OUT/f'{policy}_baseline_strict'
        maskchanges=0;segviol=0;binarychanges=0;worst=0;ious=[]
        for t in range(18):
            a=np.load(directory/f'seg_f{t:03d}.npz')['logits'];b=np.load(base/f'seg_f{t:03d}.npz')['logits']
            assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
            diff=np.abs(a.astype(np.float64)-b.astype(np.float64));segviol+=int((diff>1e-4+1e-4*np.abs(b)).sum());worst=max(worst,float(diff.max()))
            aa=a>0;bb=b>0;binarychanges+=int((aa!=bb).sum());union=(aa|bb).sum();ious.append(float((aa&bb).sum()/union) if union else 1.)
        for t in range(2,18):
            a=np.load(directory/f'mask_g{t:03d}.npz')['masks'];b=np.load(base/f'mask_g{t:03d}.npz')['masks'];maskchanges+=int((a!=b).sum())
        assert meta['frames']==18 and maskchanges==meta['mask_changes']
        checks=rows(directory/'checks.csv');owns=rows(directory/'ownership.csv')
        if meta['layout']!='baseline':assert all(int(r['predictor_memory_bytes'])==0 for r in owns if int(r['frame'])>0)
        result.append(dict(run=directory.name,policy=policy,layout=meta['layout'],mode=meta['mode'],frames=18,mask_changes=maskchanges,
            segmentation_violations=segviol,segmentation_maxabs=worst,binary_mask_changes=binarychanges,iou_vs_online_smr_mean=float(np.mean(ious)),iou_min=min(ious),
            cross_violations=sum(int(r['violations']) for r in checks if r['test']=='cross_attention'),
            first_divergence=str(meta['first_divergence']),gpu_peak_allocated=meta['gpu_peak_allocated'],
            final_predictor_memory_bytes=int(owns[-1]['predictor_memory_bytes']),peak_pool_payload=max(int(r['pool_payload']) for r in owns),
            wall_with_validation_ms=meta['wall_with_validation_ns']/1e6))
    assert len(result)==18,'missing online configurations'
    with (OUT/'online_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
    (OUT/'verification.json').write_text(json.dumps(dict(configurations=len(result),all_frames_complete=True,runs_with_mask_divergence=sum(r['mask_changes']>0 for r in result),runs_with_numeric_violations=sum(r['cross_violations']>0 or r['segmentation_violations']>0 for r in result),scope='independent online masks, no replay mask overrides'),indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
