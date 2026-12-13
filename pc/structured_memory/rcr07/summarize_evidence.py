"""Offline scalar re-read of old/new frames and the new paired samples; no inference."""
from pathlib import Path
import argparse,csv,xml.etree.ElementTree as ET
from statistics import mean,median
from common import *

def rows(path):
 with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();s=load(a.out/'quality-summary.json')
 checks=[];overview=[];cached={}
 for arm in ('R1','R2'):
  for v in s[arm]['videos']:
   movie=v['movie'];base,_=historic(movie,None,None)
   root=SM/v['source_path'];data=rows(root/'frames.csv');n=COUNTS[VIDEOS.index(movie)]
   assert len(data)==n and [int(r['frame']) for r in data]==list(range(n))
   reference=rows(base/'p1'/movie/'frames.csv');q75=rows(base/'q75'/movie/'frames.csv')
   cached[arm,movie]=data;cached['p1',movie]=reference;cached['q75',movie]=q75
   official={key:100*mean(float(r[key]) for r in data[1:-1]) for key in ('J','F')};official['JF']=(official['J']+official['F'])/2
   for key in official:assert abs(official[key]-v['official'][key])<1e-10
   d=official['JF']-100*mean((float(r['J'])+float(r['F']))/2 for r in reference[1:-1])
   assert abs(d-v['official']['delta_pp'])<1e-10
   shapes=rows(root/'self_shapes.csv');assert len(shapes)==4*(n-7)
   assert all([int(r[k]) for k in ('nq','nk','nv','output_tokens','output_projection_tokens','output_projections','sdpa_calls')]==[2048,4096,4096,4096,2048,1,1] and r['finite']=='True' for r in shapes)
   if not v['reused']:
    finite=load(root/'finite-check.json');assert finite['all_finite'] and finite['logit_frames']==finite['memory_frame_object_arrays']==n
   checks.append(dict(arm=arm,movie=movie,reused=v['reused'],frames=n,calls=len(shapes),quality_and_shapes_verified=True))
   overview.append(dict(arm=arm,movie=movie,reused=v['reused'],frames=n,**official,delta_P1_pp=d,delta_Q75_pp=v['delta_q75_pp'],active_JF=v['active']['JF'],active_delta_P1_pp=v['active']['delta_pp'],passed=v['passed'],worst_frame=v['worst_frame'],worst_frame_delta_pp=v['worst_frame_drop_pp'],new_empty_streak=v['new_empty_streak'],severe_drop_streak=v['severe_drop_streak']))
 for arm in ('R1','R2'):
  assert abs(mean(v['delta_P1_pp'] for v in overview if v['arm']==arm)-s[arm]['mean_delta_p1_pp'])<1e-10
 with (a.out/'quality-overview.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(overview[0]),lineterminator='\n');w.writeheader();w.writerows(overview)
 timing_checked=False
 if (a.out/'timing-summary.json').exists():
  t=load(a.out/'timing-summary.json');data=rows(a.out/'timing.csv');assert len(data)==24
  for v in t['videos']:
   for i,order in enumerate(('ABBA','BAAB','ABBA'),1):
    selected=[r for r in data if r['movie']==v['video'] and int(r['round'])==i];assert ''.join(r['mode'] for r in selected)==order
    delta=mean(float(r['total_ms']) for r in selected if r['mode']=='A')-mean(float(r['total_ms']) for r in selected if r['mode']=='B')
    assert abs(delta-v['paired'][i-1]['total_ms'])<1e-10
   for arm in ('A','B'):
    values=[float(r['total_ms']) for r in data if r['movie']==v['video'] and r['mode']==arm];assert len(values)==6
    for key,value in dict(mean=mean(values),p50=median(values),min=min(values),max=max(values)).items():assert abs(value-v['per_arm'][arm]['total_ms'][key])<1e-10
  timing_checked=True
 # Separate absolute-quality and delta axes; show every frame, including unscored ends.
 svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1210" viewBox="0 0 1100 1210">','<rect width="1100" height="1210" fill="white"/>',
      '<text x="20" y="23" font-family="sans-serif" font-size="16">RCR07 object1: all frames shown; official scores exclude first/last; vertical dash = F7</text>']
 colors={'p1':'#777777','q75':'#219653','R1':'#2463bb','R2':'#e17c12'}
 for j,movie in enumerate(VIDEOS):
  n=COUNTS[j];base=cached['p1',movie]
  series={arm:[50*(float(r['J'])+float(r['F'])) for r in cached[arm,movie]] for arm in ('p1','q75','R1','R2') if (arm,movie) in cached}
  deltas={arm:[a-b for a,b in zip(values,series['p1'])] for arm,values in series.items()}
  extent=max(2.,max(abs(v) for values in deltas.values() for v in values))
  for column,(plot,low,high,title) in enumerate(((series,0.,100.,'absolute J&amp;F %'),(deltas,-extent,extent,'delta to P1 pp'))):
   x=50+column*550;y=60+j*188;w=480;h=135
   svg.append(f'<text x="{x}" y="{y-10}" font-family="sans-serif" font-size="13">{movie}: {title}; [{low:.1f},{high:.1f}]</text>')
   svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#bbb"/>')
   intervention=x+7/(n-1)*w;svg.append(f'<path d="M{intervention:.2f} {y}v{h}" stroke="#aaa" stroke-dasharray="3 3"/>')
   if column==1:
    yy=y+(high+1)/(high-low)*h;svg.append(f'<path d="M{x} {yy:.2f}h{w}" stroke="#bb3366" stroke-dasharray="3 3"/>')
   for arm,values in plot.items():
    points=' '.join(f'{x+i/(n-1)*w:.2f},{y+(high-v)/(high-low)*h:.2f}' for i,v in enumerate(values))
    svg.append(f'<polyline points="{points}" fill="none" stroke="{colors[arm]}" stroke-width="1.3"/>')
   svg.append(f'<text x="{x}" y="{y+h+15}" font-family="sans-serif" font-size="11">F0 → F{n-1}; P1 grey / Q75 green / R1 blue / R2 orange (only two videos)</text>')
 svg.append('</svg>');raw='\n'.join(svg)+'\n';ET.fromstring(raw);(a.out/'quality-frame-curves.svg').write_text(raw,encoding='utf8',newline='\n')
 emit(a.out/'statistics-readback.json',dict(passed=True,quality=checks,timing_verified=timing_checked,new_experiments=0,raw_old_and_new_scores_verified=True))
 print('STATISTICS_READBACK_PASS',len(checks),'video-arm records; timing',timing_checked,flush=True)
if __name__=='__main__':main()
