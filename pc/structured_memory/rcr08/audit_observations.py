"""Read completed formal evidence only; determinism/resources/shape coverage."""
from pathlib import Path
import argparse,hashlib,json,re

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8',newline='\n')

def main():
 p=argparse.ArgumentParser()
 for name in ('private','root'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();plan=json.loads((a.root/'evidence/FROZEN_PLAN.json').read_text());groups={arm:[] for arm in 'ESQR'};jobs=[];early=[]
 for r,order in enumerate(plan['orders'],1):
  for slot,arm in enumerate(order):
   job=f'balanced_r{r}_s{slot}_{arm}';raw=a.private/'results/raw'/job
   assert json.loads((a.private/'plans'/(job+'-launch.json')).read_text())['status']=='complete'
   text=(raw/'video_report.txt').read_text();groups[arm].append([sha(raw/f'diag_F{f:02d}_mask_logits.bin') for f in range(18)])
   hwm=[int(x) for x in re.findall(r'vmhwm_kb=(\d+)',text)]
   builds=[int(x) for x in re.findall(r'^BUILD kvr S(\d+) ms=',text,re.M)]
   assert builds==list(range(7,17))+[16],(job,builds)
   jobs.append(dict(job=job,arm=arm,max_recorded_process_HWM_kib=max(hwm),all_reported_process_samples=re.findall(r'^PROCESS .*$',text,re.M),
                    temperatures=re.findall(r'^TEMP .*$',text,re.M) or 'UNKNOWN (not returned by normal app reads)',cpu_frequency=re.findall(r'^CPU_FREQ .*$',text,re.M),
                    built_shape_sequence=builds,claim='start/end process readings, not continuous monitoring; HWM process-wide includes initialization'))
 reference=groups['S'][0]
 for arm,runs in groups.items():
  for r,hashes in enumerate(runs,1):
   early += [dict(arm=arm,round=r,frame=f,exact_logit_sha_match=hashes[f]==reference[f]) for f in range(7)]
 emit(a.root/'evidence/formal-observations.json',dict(jobs=jobs,all_early_equal=all(x['exact_logit_sha_match'] for x in early),early=early,
      each_arm_four_run_raw_logit_determinism={arm:all(x==runs[0] for x in runs) for arm,runs in groups.items()},
      resource_scope='process HWM includes whole pipeline and may include non-MA allocations; CPU start/end frequency cannot establish thermal stationarity; actual Lite system binary and build flags UNKNOWN'))
 print('FORMAL_OBSERVATIONS_COMPLETE')
if __name__=='__main__':main()
