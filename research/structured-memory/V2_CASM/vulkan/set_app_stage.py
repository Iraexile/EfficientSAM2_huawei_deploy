import argparse,json,csv,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('stage',choices=['caps','async','smoke','cases']);a=p.parse_args();jobs=[]
if a.stage in ('caps','async'):jobs=[dict(name=a.stage,kind=a.stage,files=['job.txt'])]
else:
 for row in csv.DictReader((HERE/'case_manifest.csv').open()):
  if a.stage=='smoke' and not(row['prediction']=='7' and row['memory_frame']=='1' and row['variant']=='real' and row['policy']=='topk'):continue
  jobs.append(dict(name=row['case'],kind='case',files=['job.txt','case.bin','compact.spv','gather.spv','position.spv']))
run='app-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+a.stage
(HERE/'app_jobs.json').write_text(json.dumps(dict(run=run,jobs=jobs),indent=2));print(run,'jobs',len(jobs))
