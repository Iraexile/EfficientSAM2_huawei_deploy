from pathlib import Path
import csv,json,datetime
H=Path(__file__).resolve().parent;jobs=[]
for row in csv.DictReader((H/'capacity_oracle.csv').open()):
 fmt=int(row['storage_bytes'])
 for depth in (1,2):
  jobs.append(dict(name=f"life_{row['policy']}_capacity_retry_b{row['baseline']}_d{depth}_s{fmt}",kind='life',policy=row['policy'],config=f"2 {row['baseline']} {depth} {row['min_bytes']} 1 {fmt}",shader_prefix='bits_' if fmt==2 else 'life_',files=['job.txt','life_config.txt','trace.bin','compact.spv','gather.spv','position.spv']))
run='life-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-capacity'
(H/'app_jobs.json').write_text(json.dumps(dict(run=run,jobs=jobs),indent=2));print(run,len(jobs))
