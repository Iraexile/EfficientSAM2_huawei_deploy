from pathlib import Path
import json,datetime,sys,shutil
H=Path(__file__).resolve().parent
kinds=sys.argv[1:] or ['caps','fma','repeat','memory','reduce64','reduce128','reduce256']
jobs=[]
for kind in kinds:
 local=int(kind.removeprefix('reduce')) if kind.startswith('reduce') else 64
 mode='reduce' if kind.startswith('reduce') else kind
 a=H/'assets'/('raw_'+kind);a.mkdir(exist_ok=True)
 (a/'raw.cfg').write_text(f'{mode} {local}\n')
 for src,dst in [('memory.spv','compact.spv'),('fma.spv','gather.spv'),(f'reduce{local}.spv','position.spv')]:shutil.copyfile(H/'shaders'/src,a/dst)
 jobs.append(dict(name='raw_'+kind,source=str(a),files=['raw.cfg','compact.spv','gather.spv','position.spv']))
 cfg=dict(run='c2-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-raw',jobs=jobs)
 (H/'jobs.json').write_text(json.dumps(cfg,indent=2));(H/('jobs_'+cfg['run']+'.json')).write_text(json.dumps(cfg,indent=2));print(cfg['run'])
