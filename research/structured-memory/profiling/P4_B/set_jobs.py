from pathlib import Path
import json,sys,datetime
H=Path(__file__).resolve().parent;rows=json.loads((H/'asset_index.json').read_text());stage=sys.argv[1]
if stage=='smoke':rows=rows[:2]
elif stage=='real':rows=rows[2:4]
elif stage=='shapes':rows=rows[4:]
jobs=[dict(name='c2_'+r['name'],source=str(H/'assets'/r['name']),files=r['files']) for r in rows]
cfg=dict(run='c2-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+stage,jobs=jobs);(H/'jobs.json').write_text(json.dumps(cfg,indent=2));(H/f'jobs_{stage}.json').write_text(json.dumps(cfg,indent=2));print(cfg['run'],len(jobs))
