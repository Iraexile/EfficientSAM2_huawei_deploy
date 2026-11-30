from pathlib import Path
import json,csv
H=Path(__file__).resolve().parent;cfg=json.loads((H/'jobs_full.json').read_text());done=[];todo=[]
for j in cfg['jobs']:
 p=H/'device_results'/cfg['run']/j['name'];ok=(p/'gpu_out0.bin').exists() and (p/'fine_dispatch.csv').exists() and (p/'fine_modes.csv').exists() and 'APP_FINE_PROBE_EXIT=0' in (p/'fine-probe.txt').read_text()
 if ok:
  r=list(csv.DictReader((p/'fine_dispatch.csv').open()));ok=len([x for x in r if x['phase']=='measured'])==60
 (done if ok else todo).append(j)
resume=dict(run=cfg['run'],jobs=todo);(H/'jobs.json').write_text(json.dumps(resume,indent=2));(H/'jobs_resume.json').write_text(json.dumps(dict(resume,completed=[x['name'] for x in done]),indent=2));print('Completed',len(done),'remaining',len(todo))
