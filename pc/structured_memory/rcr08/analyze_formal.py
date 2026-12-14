"""Four-arm direct same-batch estimates; does not launch device jobs."""
from pathlib import Path
from statistics import mean,median
import argparse,json
import torch
from native_evidence import *
HERE=Path(__file__).resolve().parent
PAIRS=(('E','S'),('S','Q'),('Q','R'),('E','R'),('S','R'))

def main():
 p=argparse.ArgumentParser()
 for name in ('private','historical','dataset','evaluator','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();plan=json.loads((a.out/'FROZEN_PLAN.json').read_text());assert plan['orders']==['ESRQ','SQER','QRSE','REQS']
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 runs=[];frames=[];qualities=[];environments=[];evaluations={};reused=[]
 for r,order in enumerate(plan['orders'],1):
  for slot,arm in enumerate(order):
   job=f'balanced_r{r}_s{slot}_{arm}';raw=a.private/'results/raw'/job
   evaluation=evaluate(raw,'dog',18,a.dataset,a.evaluator,a.private/'analysis-cache'/job);evaluations[r,arm]=evaluation
   active=evaluation['timings'][7:]
   runs.append(dict(job=job,round=r,slot=slot,arm=arm,ma_ms=sum(float(x['ma_module_ms']) for x in active),e2e_ms=sum(float(x['frame_wall_ms']) for x in active),primary_J=evaluation['primary']['J'],primary_F=evaluation['primary']['F'],primary_JF=evaluation['primary']['JF'],active_JF=evaluation['active']['JF']))
   frames += [dict(job=job,round=r,slot=slot,arm=arm,**{k:float(v) for k,v in row.items()}) for row in evaluation['timings']]
   qualities += [dict(job=job,round=r,slot=slot,arm=arm,**row) for row in evaluation['quality']]
   environments.append(dict(job=job,native=evaluation['environment']))
   if arm in ('S','Q'):
    old_job='quality_dog_'+('A' if arm=='S' else 'B');old=a.historical/'results/raw'/old_job
    for f in range(18):
     previous=old/f'diag_F{f:02d}_mask_logits.bin';current=raw/previous.name
     equal=previous.read_bytes()==current.read_bytes()
     reused.append(dict(job=job,arm=arm,frame=f,strict_bytes_equal=equal,old_sha256=sha(previous),current_sha256=sha(current)))
 paired=[];summaries={}
 for source,target in PAIRS:
  name=source+'_to_'+target;group=[]
  for r in range(1,5):
   x=next(v for v in runs if v['round']==r and v['arm']==source);y=next(v for v in runs if v['round']==r and v['arm']==target)
   row=dict(pair=name,round=r)
   for metric in ('ma_ms','e2e_ms'):
    row[metric]=x[metric]-y[metric];row[metric+'_reduction_pct']=100*(x[metric]-y[metric])/x[metric]
   row['quality']=pair_quality(evaluations[r,source]['quality'],evaluations[r,target]['quality']);group.append(row);paired.append(row)
  summary={}
  for metric in ('ma_ms','e2e_ms','ma_ms_reduction_pct','e2e_ms_reduction_pct'):
   values=[v[metric] for v in group];summary[metric]=dict(mean=mean(values),median=median(values),positive=sum(v>0 for v in values),ci95_descriptive=interval(values),range=[min(values),max(values)])
  summary['rounds']=group;summaries[name]=summary
 distributions={arm:{metric:stats([v[metric] for v in frames if v['arm']==arm and v['frame']>=7]) for metric in ('ma_module_ms','frame_wall_ms','ma_or_prompt_predict_ms','ma_graph_load_ms','build_memory_ms')} for arm in 'ESQR'}
 q_to_r=summaries['Q_to_R'];ma=q_to_r['ma_ms_reduction_pct'];e2e=q_to_r['e2e_ms_reduction_pct']
 numerical=ma['mean']>0 and ma['median']>0 and ma['positive']>=3 and e2e['mean']>=-2 and e2e['median']>=-2
 quality_gate=all(row['quality']['quality_pass'] for key in ('Q_to_R','S_to_R') for row in summaries[key]['rounds'])
 old_reuse=all(row['strict_bytes_equal'] for row in reused)
 result=dict(branch='merged_four_arm_16',runs=16,steady_frames_per_run=11,unit='round block, not frames',paired=summaries,distributions=distributions,
             numerical_exploratory_conditions_passed=numerical,clip_quality_passed=quality_gate,strict_old_SQ_dog_prefix_reuse=old_reuse,
             net_identifiability='assistant scientific review required after reading fixed complete group; no automatic significance threshold or extra runs',
             uncertainty='n=4 descriptive t intervals use approximate independent normal round differences; balanced positions do not eliminate thermal/carryover effects; E2E interval crossing zero prevents stable E2E claim')
 write_csv(a.out/'formal-run-timings.csv',runs);write_csv(a.out/'formal-frame-timings.csv',frames);write_csv(a.out/'formal-frame-quality.csv',qualities)
 emit(a.out/'formal-summary.json',result);emit(a.out/'formal-paired.json',paired);emit(a.out/'formal-environment.json',environments)
 emit(a.out/'SQ-historical-prefix-readback.json',dict(passed=old_reuse,count=len(reused),checks=reused,limits='All ten graph lengths and source/input/host identity plus actual raw prefix equality; system library binary hash remains UNKNOWN; not a full current S/Q re-run'))
 print('FORMAL_ANALYZED',json.dumps(dict(numerical=numerical,quality=quality_gate,old_prefix=old_reuse,Q_to_R=q_to_r)),flush=True)
if __name__=='__main__':main()
