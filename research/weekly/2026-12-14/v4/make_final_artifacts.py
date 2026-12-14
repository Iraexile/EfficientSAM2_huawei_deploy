from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import shutil,json,hashlib
R=Path(__file__).resolve().parent
src=R/'public_final_acceptance/screenshots'; out=R/'public_final_screenshots'
if out.exists():shutil.rmtree(out)
shutil.copytree(src,out)
files=sorted(out.glob('slide-*.png'))
thumbs=[]
for i,p in enumerate(files,1):
    im=Image.open(p).convert('RGB').resize((320,180),Image.Resampling.LANCZOS)
    tile=Image.new('RGB',(320,202),'#111');tile.paste(im,(0,22));ImageDraw.Draw(tile).text((10,4),f'{i:02d}',fill='#E1FD09')
    thumbs.append(tile)
sheet=Image.new('RGB',(1600,202*8),'#0f0f0f')
for i,im in enumerate(thumbs):sheet.paste(im,((i%5)*320,(i//5)*202))
sheet.save(R/'FINAL_CONTACT_SHEET.jpg',quality=90)
# Compare approved calibration mechanisms with their full-report counterparts.
for name,a,b in [('CAT',3,5),('RECON',5,20),('FINAL',6,23)]:
    ia=Image.open(R/f'public_screenshots/slide-{a:02d}.png').convert('RGB').resize((800,450),Image.Resampling.LANCZOS)
    ib=Image.open(out/f'slide-{b:02d}.png').convert('RGB').resize((800,450),Image.Resampling.LANCZOS)
    im=Image.new('RGB',(1600,486),'#111');im.paste(ia,(0,36));im.paste(ib,(800,36));d=ImageDraw.Draw(im);d.text((18,10),f'CALIBRATION P{a:02d}',fill='#E1FD09');d.text((818,10),f'FINAL P{b:02d}',fill='#E1FD09');im.save(R/f'FINAL_TEMPLATE_COMPARE_{name}.jpg',quality=90)
for kind in ['PUBLIC','PRIVATE']:
    d=json.loads((R/f'{kind}_FINAL_BROWSER_VALIDATION.json').read_text(encoding='utf-8'))
    summary={k:d[k] for k in ['status','mode','report_sha256','report_bytes','slides','screenshots','external_http_requests','console_errors','runtime_errors','failures']}
    summary['checks']=[{k:x[k] for k in ['name','status']} for x in d['checks']]
    (R/f'{kind}_FINAL_ACCEPTANCE_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
for p in [R/'EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html',Path(r'C:\Users\hp\EfficientSAM2\pc\outputs\issue35-private\EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html')]:
    print(p, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
# Public manifests contain repository-relative identities only.
mp=R/'PUBLIC_FINAL_BUILD_MANIFEST.json'; manifest=json.loads(mp.read_text(encoding='utf-8'))
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,str) and (':\\' in x or 'C:/' in x):return Path(x).name
    return x
mp.write_text(json.dumps(clean(manifest),ensure_ascii=False,indent=2),encoding='utf-8')
print({'screenshots':len(files),'contact_sheet':'FINAL_CONTACT_SHEET.jpg'})
