"""Use frozen RCR-02 quality definitions, baselines and ordered selection records."""
from pathlib import Path
import argparse,json,numpy as np
from audit_inputs import source
HERE=Path(__file__).resolve().parent
old=source('rcr02_summary',HERE.parent/'rcr02/summarize.py')
BASE=HERE.parent/'rcr02/evidence'

def control(root,private,historical):
 movie='soapbox';reference,refids=old.rows(BASE,'p1',movie);rows,ids=old.rows(root,'q100',movie)
 comparisons={}
 with np.load(historical/'p1'/movie/'control.npz') as a,np.load(private/'q100'/movie/'control.npz') as b:
  assert set(a.files)==set(b.files)
  for name in a.files:
   x,y=a[name],b[name];assert x.shape==y.shape and x.dtype==y.dtype
   delta=np.abs(x-y);comparisons[name]=dict(shape=list(x.shape),dtype=str(x.dtype),strict_bytes_equal=x.tobytes()==y.tobytes(),max_abs=float(delta.max()),outside=int((delta>1e-4+1e-4*np.abs(x)).sum()),finite=bool(np.isfinite(y).all()))
 checks=dict(numeric=all(x['finite'] and x['outside']==0 for x in comparisons.values()),ordered_s64_smr_fifo=ids=={k:v for k,v in refids.items() if k[0]<=7},all_masks=all(int(r['mask_difference_pixels'])==0 for r in rows),condition_memory=old.load(root/'q100'/movie/'run.json')['condition_memory_sha256']==old.load(BASE/'p1'/movie/'run.json')['condition_memory_sha256'],dispatch=old.load(root/'q100'/movie/'run.json')['dispatch']==old.load(BASE/'p1'/movie/'run.json')['dispatch'])
 return dict(passed=all(checks.values()),checks=checks,comparisons=comparisons)

def stage(out,movie):
 quality=out/'quality';results={m:old.summarize(quality,BASE,m,movie) for m in ('F','D','I') if (quality/m/movie/'run.json').exists()}
 if movie=='soapbox':
  assert all(m in results for m in ('F','D'))
  f,d=results['F'],results['D'];winner=None;reason=''
  if f['passed']:
   stable=all(d[k]<=f[k] for k in ('new_empty_streak','severe_drop_streak')) and len(d['new_empty'])<=len(f['new_empty'])
   if d['passed'] and d['official']['delta_pp']-f['official']['delta_pp']>=.3 and stable:winner='D';reason='D advantage >=0.3 pp and no worse stability'
   else:winner='F';reason='fixed F priority'
  elif d['passed']:winner='D';reason='only D passes'
  elif 'I' in results:
   if results['I']['passed']:winner='I';reason='F/D fail, I passes'
  next_stage='drift-straight' if winner else 'STOP' if 'I' in results else 'I'
 else:
  winner=old.load(out/'stage-B-soapbox.json')['winner'];assert set(results)=={winner};next_stage='C' if results[winner]['passed'] else 'STOP';reason='independent second-video confirmation'
 prior={m:next(v for v in old.load(BASE/f'stage-{s}.json')['videos'] if v['movie']==movie) for m,s in (('q50','A'),('q75','B'))}
 result=dict(movie=movie,results=results,reused_comparisons={m:{k:v[k] for k in ('official','active','passed','worst_frame','worst_frame_drop_pp')} for m,v in prior.items()},winner=winner,reason=reason,next=next_stage)
 old.emit(out/f'stage-B-{movie}.json',result);print(json.dumps(dict(movie=movie,scores={m:r['official'] for m,r in results.items()},winner=winner,next=next_stage)),flush=True)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--control',action='store_true');p.add_argument('--private',type=Path);p.add_argument('--historical-private',type=Path);p.add_argument('--movie',default='soapbox');a=p.parse_args()
 if a.control:
  result=control(a.out/'quality',a.private,a.historical_private);old.emit(a.out/'controls.json',result);print('Q100_CONTROL',result['passed'],flush=True)
  if not result['passed']:raise SystemExit(3)
 else:stage(a.out,a.movie)
if __name__=='__main__':main()
