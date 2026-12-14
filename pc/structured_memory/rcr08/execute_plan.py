"""Explicit serial frozen plan, no automatic retry of completed/partial jobs.

Formal stage mirrors the actual private driver. Full stage is conditional on
the recorded scientific gate. This is not a new timing or algorithm variant.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,time
HERE=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text(encoding='utf8'))

def emit(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8',newline='\n')

def main():
 p=argparse.ArgumentParser()
 for name in ('private','kvr','historical'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--stage',choices=('formal','full'),required=True);a=p.parse_args()
 plan=load(HERE/'evidence/FROZEN_PLAN.json');assert plan['branch']=='four_arm_merged_16'
 for name,want in load(HERE/'evidence/formal-code-identity.json').items():
  assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==want,name
 assert load(HERE/'evidence/control-R.json')['passed'] and load(HERE/'evidence/control-E.json')['passed']
 jobs=[]
 if a.stage=='formal':
  assert not list((a.private/'plans').glob('balanced_*-launch.json')),'never repeat a started formal group'
  for round_id,order in enumerate(plan['orders'],1):
   for slot,arm in enumerate(order):jobs.append(dict(job=f'balanced_r{round_id}_s{slot}_{arm}',arm=arm,video='dog',frames=18))
 else:
  gate=load(HERE/'evidence/GATE_DECISION.json');assert gate['decision']=='PASS'
  assert load(HERE/'evidence/SQ-historical-prefix-readback.json')['passed'],'otherwise resolve baseline coverage explicitly'
  for arm,videos in plan['full_quality_if_gate_pass'].items():
   for video,frames in videos.items():jobs.append(dict(job=f'quality_{video}_{arm}',arm=arm,video=video,frames=frames))
 for spec in jobs:
  assert not (a.private/'plans'/(spec['job']+'-launch.json')).exists(),'preserve existing full/partial run; no retry'
  assert not (a.private/'results/raw'/spec['job']).exists(),'preserve raw results'
 completed=[]
 for spec in jobs:
  print('BEGIN',a.stage,spec,flush=True)
  command=[sys.executable,'-u',str(HERE/'run_job.py'),'--private',str(a.private),'--kvr',str(a.kvr),'--historical',str(a.historical)]
  for name in ('job','arm','video','frames'):command+=['--'+name,str(spec[name])]
  with (a.private/(spec['job']+'.log')).open('w',encoding='utf8') as log:
   subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
  completed.append(dict(**spec,completed_at=time.time()));emit(a.private/(a.stage+'-completed.json'),completed)
  print('COMPLETE',a.stage,spec['job'],len(completed),'/',len(jobs),flush=True)
 print('PLAN_COMPLETE',a.stage,'no additional runs',flush=True)
if __name__=='__main__':main()
