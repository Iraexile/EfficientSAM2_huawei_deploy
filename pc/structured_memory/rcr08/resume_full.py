"""Continue only missing logical C jobs after documented technical interruption."""
from pathlib import Path
import argparse,csv,hashlib,json,subprocess,sys,time
HERE=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text(encoding='utf8'))

def main():
 p=argparse.ArgumentParser()
 for name in ('private','kvr','historical'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();plan=load(HERE/'evidence/FROZEN_PLAN.json');assert load(HERE/'evidence/GATE_DECISION.json')['decision']=='PASS'
 for name,want in load(HERE/'evidence/formal-code-identity.json').items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==want,name
 assert hashlib.sha256((a.private/'rcr08-signed.hap').read_bytes()).hexdigest()==load(HERE/'evidence/build-identities.json')['hap']['sha256']
 mapping=load(a.private/'execution-map.json');events=load(a.private/'interruption-records.json')
 assert mapping=={'bike-packing:R':'quality_bike-packing_R_resume1'}
 assert events['quality_bike-packing_R']['confirmed_frames']==27 and events['quality_bike-packing_R']['status']=='TECHNICAL_INCOMPLETE'
 completed=load(a.private/'full-completed.json');assert len(completed)==3 and len({x['job'] for x in completed})==3
 jobs=[]
 for arm,videos in plan['full_quality_if_gate_pass'].items():
  for video,frames in videos.items():
   job=mapping.get(video+':'+arm,f'quality_{video}_{arm}');spec=dict(job=job,arm=arm,video=video,frames=frames)
   found=[x for x in completed if x['job']==job]
   if found:
    assert all(found[0][k]==spec[k] for k in spec)
    raw=a.private/'results/raw'/job;state=load(a.private/'plans'/(job+'-launch.json'))
    assert state['status']=='complete' and 'KVR02_VIDEO_EXIT=0' in (raw/'probe.txt').read_text()
    with (raw/'samples.csv').open() as f:assert [int(x['frame']) for x in csv.DictReader(f)]==list(range(frames))
    assert all((raw/f'diag_F{f:02d}_mask_logits.bin').stat().st_size==4194304 for f in range(frames))
   else:
    assert not (a.private/'plans'/(job+'-launch.json')).exists() and not (a.private/'results/raw'/job).exists(),'never repeat a started job'
    jobs.append(spec)
 assert len(jobs)==6 and jobs[0]['job']==mapping['bike-packing:R']
 for spec in jobs:
  print('BEGIN_RESUME',spec,flush=True)
  cmd=[sys.executable,'-u',str(HERE/'run_job.py'),'--private',str(a.private),'--kvr',str(a.kvr),'--historical',str(a.historical)]
  for name in ('job','arm','video','frames'):cmd+=['--'+name,str(spec[name])]
  with (a.private/(spec['job']+'.log')).open('w',encoding='utf8') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
  completed.append(dict(**spec,completed_at=time.time()))
  (a.private/'full-completed.json').write_text(json.dumps(completed,indent=2)+'\n',encoding='utf8',newline='\n')
  print('COMPLETE_RESUME',spec['job'],len(completed),'/9',flush=True)
 print('FULL_9_COMPLETE_ONE_INTERRUPTED_PARTIAL_PRESERVED',flush=True)
if __name__=='__main__':main()
