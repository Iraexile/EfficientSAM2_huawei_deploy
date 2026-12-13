"""Keep historical quality gates unchanged; both R1 and R2 must finish soapbox."""
from pathlib import Path
import argparse,json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rcr05'))
from audit_inputs import source
previous=source('rcr05_control',HERE.parent/'rcr05/summarize_quality.py')
old=previous.old;BASE=previous.BASE

def stage(out,movie):
 results={m:old.summarize(out/'quality',BASE,m,movie) for m in ('R1','R2') if (out/'quality'/m/movie/'run.json').exists()}
 if movie=='soapbox':
  assert set(results)=={'R1','R2'}
  a,b=results['R1'],results['R2'];winner=None;reason='both quality gates fail'
  if a['passed']:
   stable=all(b[k]<=a[k] for k in ('new_empty_streak','severe_drop_streak')) and len(b['new_empty'])<=len(a['new_empty'])
   if b['passed'] and b['official']['delta_pp']-a['official']['delta_pp']>=.3 and stable:winner='R2';reason='R2 >=0.3 pp advantage and stability no worse'
   else:winner='R1';reason='lower recovery cost R1 priority'
  elif b['passed']:winner='R2';reason='only R2 passes'
  next_stage='drift-straight' if winner else 'STOP'
 else:
  winner=old.load(out/'stage-B-soapbox.json')['winner'];assert set(results)=={winner}
  next_stage='C' if results[winner]['passed'] else 'STOP';reason='independent second-video gate'
 prior={m:next(x for x in old.load(BASE/f'stage-{s}.json')['videos'] if x['movie']==movie) for m,s in (('q50','A'),('q75','B'))}
 for value in results.values():value['improvement_over_old_q50_pp']=value['official']['delta_pp']-prior['q50']['official']['delta_pp']
 result=dict(movie=movie,results=results,reused_comparisons={m:{k:v[k] for k in ('official','active','passed','worst_frame','worst_frame_drop_pp')} for m,v in prior.items()},winner=winner,reason=reason,next=next_stage,
             fifo_evidence='source-order indices reconstructed from actual consumed boolean masks; not an independent native gather trace')
 old.emit(out/f'stage-B-{movie}.json',result)
 print(json.dumps(dict(movie=movie,scores={m:r['official'] for m,r in results.items()},winner=winner,next=next_stage)),flush=True)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--control',action='store_true')
 p.add_argument('--private',type=Path);p.add_argument('--historical-private',type=Path);p.add_argument('--movie',default='soapbox');a=p.parse_args()
 if a.control:
  result=previous.control(a.out/'quality',a.private,a.historical_private);old.emit(a.out/'controls.json',result)
  print('Q100_CONTROL',result['passed'],flush=True)
  if not result['passed']:raise SystemExit(3)
 else:stage(a.out,a.movie)
if __name__=='__main__':main()
