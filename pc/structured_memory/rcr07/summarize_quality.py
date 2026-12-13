"""Original RCR-02 gates, hybrid fixed old/new evidence; never fabricate Q50 coverage."""
from pathlib import Path
from statistics import mean
import argparse
from common import *
scores=source('rcr07_scores',SM/'rcr02/summarize.py')

def summarize(out):
 identity=load(out/'identity.json');assert identity['passed']
 prior={movie:load(SM/'rcr06/evidence'/f'stage-B-{movie}.json')['results'] for movie in ('soapbox','drift-straight')}
 r1=[];r2=[]
 for mode,movies,destination in [('R1',VIDEOS,r1),('R2',('soapbox','drift-straight'),r2)]:
  for movie in movies:
   baseline,_=historic(movie,None,None)
   reused=(mode=='R1' and movie in ('soapbox','drift-straight')) or (mode=='R2' and movie=='soapbox')
   quality_root=SM/'rcr06/evidence/quality' if reused else out/'quality'
   result=dict(prior[movie][mode]) if reused else scores.summarize(quality_root,baseline,mode,movie)
   for arm in ('p1','q75'):
    assert scores.load(quality_root/mode/movie/'run.json')['dispatch']==scores.load(baseline/arm/movie/'run.json')['dispatch']
   q75,_=scores.rows(baseline,'q75',movie)
   q75_quality=scores.quality(q75,range(1,len(q75)-1))
   result.update(reused=reused,source_commit=COMMITS['rcr06'] if reused else None,
                 source_path=str((quality_root/mode/movie).relative_to(SM)).replace('\\','/'),q75_official=q75_quality,
                 delta_q75_pp=result['official']['JF']-q75_quality['JF'])
   if movie in ('dog','drift-straight','soapbox'):
    rows,_=scores.rows(SM/'rcr02/evidence','q50',movie)
    q50=scores.quality(rows,range(1,len(rows)-1));result.update(old_q50_official=q50,delta_old_q50_pp=result['official']['JF']-q50['JF'])
   else:result.update(old_q50_official=None,delta_old_q50_pp=None)
   destination.append(result)
 def aggregate(rows):
  return dict(passed=all(r['passed'] for r in rows),videos=rows,
    mean_J=mean(r['official']['J'] for r in rows),mean_F=mean(r['official']['F'] for r in rows),mean_JF=mean(r['official']['JF'] for r in rows),
    mean_delta_p1_pp=mean(r['official']['delta_pp'] for r in rows),worst_delta_p1_pp=min(r['official']['delta_pp'] for r in rows),mean_delta_q75_pp=mean(r['delta_q75_pp'] for r in rows),
    baseline_mean_JF=mean(r['baseline_official']['JF'] for r in rows),q75_mean_JF=mean(r['q75_official']['JF'] for r in rows),failed_videos=[r['movie'] for r in rows if not r['passed']],
    coverage='six videos object1' if len(rows)==6 else 'two videos object1; other four NOT_RUN')
 final=dict(R1=aggregate(r1),R2=aggregate(r2),next='C' if all(r['passed'] for r in r2) else 'STOP',
    aggregation='equal video weights, not pooled frames; official excludes first/last, active includes F7 through last',
    fifo_evidence='source-order indices reconstructed from actual consumed masks; not independent native gather trace')
 emit(out/'quality-summary.json',final)
 print('QUALITY_SUMMARY',json.dumps({m:{k:final[m][k] for k in ('passed','mean_delta_p1_pp','worst_delta_p1_pp','failed_videos')} for m in ('R1','R2')}),'NEXT',final['next'],flush=True)
 return final

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);summarize(p.parse_args().out)
