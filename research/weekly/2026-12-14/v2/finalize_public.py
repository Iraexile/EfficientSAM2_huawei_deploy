#!/usr/bin/env python3
from pathlib import Path
import json,hashlib,shutil
R=Path(__file__).resolve().parent
# Public media becomes repository-relative.
media=json.loads((R/'media-public.json').read_text(encoding='utf-8'))
for m in media:
 src=Path(m['path']); dst=R/'assets'/src.name
 if src.resolve()!=dst.resolve():shutil.copy2(src,dst)
 m['path']='assets/'+src.name
(R/'media-public.json').write_text(json.dumps([{k:m[k] for k in ('key','path','mime','bytes','sha256')} for m in media],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# Keep only portable build provenance.
b=json.loads((R/'PUBLIC_BUILD_MANIFEST.json').read_text(encoding='utf-8'))
(R/'PUBLIC_BUILD_MANIFEST.json').write_text(json.dumps({'schema':b['schema'],'report':b['report'],'generated_offline_self_contained':True,'report_bytes':b['report_bytes'],'report_sha256':b['report_sha256'],'embedded_assets':[{k:a[k] for k in ('key','mime','bytes','sha256')} for a in b['embedded_assets']]},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for kind in ('PUBLIC','PRIVATE'):
 p=R/f'{kind}_BROWSER_VALIDATION.json';v=json.loads(p.read_text(encoding='utf-8'))
 s={'schema':'researchgroup-report/v2-acceptance-summary-v1','status':v['status'],'slides':v['slides'],'screenshots':v['screenshots'],'report_sha256':v['report_sha256'],'report_bytes':v['report_bytes'],'external_http_requests':v['external_http_requests'],'console_errors':v['console_errors'],'runtime_errors':v['runtime_errors'],'failures':v['failures'],'checks':[{k:c[k] for k in ('name','status')} for c in v['checks']]}
 if kind=='PRIVATE':s['media']={'images':len(v['media']['images']),'videos':len(v['media']['videos']),'all_decoded':all(x['status']=='PASS' for x in v['media']['images']+v['media']['videos'])}
 (R/f'{kind}_ACCEPTANCE_SUMMARY.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 a=json.loads((R/f'{kind}_STATIC_AUDIT.json').read_text(encoding='utf-8'))
 keep=('status','report_bytes','report_sha256','slides','unique_html_ids','duplicate_html_ids','embedded_assets','image_assets','video_assets','external_resource_dependencies','external_css_dependencies','prohibited_elements','placeholders_remaining','local_absolute_resource_paths','errors')
 (R/f'{kind}_STATIC_AUDIT.json').write_text(json.dumps({k:a[k] for k in keep},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# Selected public-only screenshots.
(R/'screenshots').mkdir(exist_ok=True)
for i in (5,8,24,35):shutil.copy2(R/f'public_acceptance/screenshots/slide-{i:02d}.png',R/f'screenshots/slide-{i:02d}.png')
# Figure-to-source traceability.
figs=[
 {'pages':[5,6,7,8,9,10,11],'topic':'CAT','source':'CAT00 topology_events.csv；CAT00V representative PNG；CAT01/CAT02AR fixed reports','evidence':'EVALUATED / MEASURED / SCHEMATIC'},
 {'pages':[12,13,14,15],'topic':'KVR/TIR/B2','source':'KVR01.1；CAT-TIR01；MVP03B/04 fixed reports','evidence':'MEASURED / DERIVED'},
 {'pages':[16,17,18],'topic':'Profiling/CFA','source':'MA-PROF-01；CFA01 support_counterexamples.png；CFA02.1','evidence':'MEASURED / EVALUATED'},
 {'pages':[19,20,21],'topic':'K01/Dense','source':'K01 fixed report','evidence':'MEASURED / SCHEMATIC'},
 {'pages':[22,23,24,25,26,27,28,29,30,31],'topic':'RCR mechanisms','source':'RCR01–07 fixed reports and quality summaries','evidence':'EVALUATED / DERIVED / SCHEMATIC'},
 {'pages':[32,33,34,35,36],'topic':'RCR08 final','source':'RCR08 25c9d17c；formal timing and quality CSV；local existing MP4','evidence':'MEASURED / EVALUATED'}]
(R/'EVIDENCE_INDEX.json').write_text(json.dumps({'schema':'weekly-report-v2-evidence-v1','experiment_rerun':False,'private_media_uploaded':False,'figures':figs},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# File hashes after all public files are complete; acceptance large raw files remain ignored.
files=[]
for p in sorted(R.rglob('*')):
 if not p.is_file() or any(x in p.parts for x in ('public_acceptance','private_acceptance')) or p.name in ('PUBLIC_FILE_MANIFEST.json','PRIVATE_BUILD_MANIFEST.json','PUBLIC_BROWSER_VALIDATION.json','PRIVATE_BROWSER_VALIDATION.json','media-private.json','prepare_assets.py'):continue
 raw=p.read_bytes();files.append({'path':p.relative_to(R).as_posix(),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
(R/'PUBLIC_FILE_MANIFEST.json').write_text(json.dumps({'schema':'weekly-report-v2-files-v1','files':files},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'files':len(files),'report':b['report_sha256']},ensure_ascii=False))
