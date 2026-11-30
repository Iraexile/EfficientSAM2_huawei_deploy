from pathlib import Path
import json,csv,datetime
H=Path(__file__).resolve().parent;rows=list(csv.DictReader((H/'capacity_oracle.csv').open()));jobs=[]
def add(name,kind,policy=None,config=None,prefix='life_'):
 files=['job.txt']
 if policy:files+=['trace.bin','compact.spv','gather.spv','position.spv']
 if config:files+=['life_config.txt']
 jobs.append(dict(name=name,kind=kind,policy=policy,config=config,shader_prefix=prefix,files=files))
add('life_fault_injection','faults')
def capacity(fmt):
 for row in rows:
  if int(row['storage_bytes'])!=fmt:continue
  for depth in (1,2):
   add(f"life_{row['policy']}_capacity_b{row['baseline']}_d{depth}_s{fmt}",'life',row['policy'],f"2 {row['baseline']} {depth} {row['min_bytes']} 1",'bits_' if fmt==2 else 'life_')
capacity(4)
for policy in ('topk','mtp'):add(f'life_{policy}_operators','operators',policy)
for policy in ('topk','mtp'):add(f'life_{policy}_index_bits_oracle','extra',policy,prefix='extra_')
for policy in ('topk','mtp'):add(f'life_{policy}_storage_compare','life',policy,'4 0 1 33554432','bits_')
capacity(2)
run='life-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-extended'
(H/'app_jobs.json').write_text(json.dumps(dict(run=run,jobs=jobs),indent=2));print(run,len(jobs))
