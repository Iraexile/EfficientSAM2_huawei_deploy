from pathlib import Path
import subprocess,sys,json
H=Path(__file__).resolve().parent;stage=sys.argv[1]
subprocess.run([sys.executable,str(H/('set_life_jobs.py' if stage=='correct' else 'set_final_followup.py'))]+(['correct'] if stage=='correct' else []),check=True)
p=H/'app_jobs.json';cfg=json.loads(p.read_text(encoding='utf-8-sig'));cfg['run']+='-fair'
for j in cfg['jobs']:
 j['name']='fair_'+j['name']
 if j['kind'] in ('life','operators'):j['shader_prefix']='fairbits_' if j.get('shader_prefix')=='bits_' else 'fair_'
p.write_text(json.dumps(cfg,indent=2));(H/'app_backup'/('fair_'+stage+'_jobs.json')).write_text(p.read_text())
r=H/'lifecycle_run_registry.json';reg=json.loads(r.read_text(encoding='utf-8-sig'))
if stage=='correct':reg['prefair_correct']=reg['final_correct'];reg['final_correct']=cfg['run']
else:
 reg['prefair_profile']=reg['final_profile']
 for key in ('final_profile','final_extended','final_capacity'):reg[key]=cfg['run']
r.write_text(json.dumps(reg,indent=2));print(cfg['run'])
