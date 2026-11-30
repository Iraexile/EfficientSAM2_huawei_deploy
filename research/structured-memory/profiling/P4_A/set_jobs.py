from pathlib import Path
import json,datetime,sys
H=Path(__file__).resolve().parent;R=H.parents[1];stage=sys.argv[1];D=R/'pc/structured_memory/gpu_fine_profile/dynamic_models'
names=['dynamic_topk_f007_l0','dynamic_mtp_f007_l1','memattn_k01'] if stage=='smoke' else [f'dynamic_{p}_f{t:03d}_l{l}' for p in ('topk','mtp') for t in (7,12,17) for l in range(4)]
jobs=[]
for name in names:
 src=D/name if name.startswith('dynamic') else R/'experiments/artifacts/gpu-suite'/name
 files=json.loads((src/'files.json').read_text())
 jobs.append(dict(name='p4_'+name,source=str(src),files=files))
cfg=dict(run='p4-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+stage,jobs=jobs)
(H/'jobs.json').write_text(json.dumps(cfg,indent=2));(H/f'jobs_{stage}.json').write_text(json.dumps(cfg,indent=2));print(cfg['run'])
