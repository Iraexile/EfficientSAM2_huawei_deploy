import argparse,json,datetime
from pathlib import Path
H=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('stage',choices=['correct','profile','capacity']);a=p.parse_args();jobs=[]
for policy in ('topk','mtp'):
 for b in (range(4) if a.stage=='correct' else (range(3) if a.stage=='capacity' else [0])):
  for depth in ([1,2] if a.stage in ('correct','capacity') else [1]):
   mode={'correct':0,'profile':1,'capacity':2}[a.stage]
   jobs.append(dict(name=f'life_{policy}_{a.stage}_b{b}_d{depth}',kind='life',policy=policy,config=f'{mode} {b} {depth} 33554432',files=['job.txt','life_config.txt','trace.bin','compact.spv','gather.spv','position.spv']))
run='life-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+a.stage
(H/'app_jobs.json').write_text(json.dumps(dict(run=run,jobs=jobs),indent=2));print(run,len(jobs))
