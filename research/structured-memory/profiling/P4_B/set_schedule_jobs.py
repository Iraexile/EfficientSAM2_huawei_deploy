from pathlib import Path
import json,sys,datetime,shutil
H=Path(__file__).resolve().parent;R=H.parents[2];jobs=[]
for name in ['dynamic_topk_f007_l0','dynamic_mtp_f007_l1']:
 source=R/'pc/structured_memory/gpu_fine_profile/dynamic_models'/name
 a=H/'assets'/('schedule_'+name);a.mkdir(exist_ok=True)
 files=['model.param','model.bin','inputs.txt','shapes.txt','refs.txt','input_0.bin','input_1.bin','input_2.bin','ref_0.bin']
 for f in files:shutil.copyfile(source/f,a/f)
 (a/'schedule.flag').write_text('same graph, per-layer/batch/two independent workers\n')
 jobs.append(dict(name='schedule_'+name,source=str(a),files=files+['schedule.flag']))
cfg=dict(run='c2-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-schedule',jobs=jobs)
(H/'jobs.json').write_text(json.dumps(cfg,indent=2));(H/('jobs_'+cfg['run']+'.json')).write_text(json.dumps(cfg,indent=2));print(cfg['run'])
