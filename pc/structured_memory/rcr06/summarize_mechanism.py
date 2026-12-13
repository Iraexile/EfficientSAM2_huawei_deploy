"""Recompute scalar/coordinate evidence and export standalone maps; no model calls."""
from pathlib import Path
import argparse,csv,gzip,json
from collections import defaultdict
import numpy as np

def emit(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
def savecsv(path,rows):
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 summary=json.loads((a.out/'mechanism.json').read_text());overview=[]
 with gzip.open(a.out/'mechanism-rows.csv.gz','rt',encoding='utf8',newline='') as f:raw=list(csv.DictReader(f))
 assert len(raw)==49152
 groups=defaultdict(list)
 for row in raw:
  row.update(layer=int(row['layer']),token=int(row['token']),row=int(row['row']),col=int(row['col']),
             update_error_over_residual=float(row['update_error_over_residual']),relative_update_error=float(row['relative_update_error']))
  groups[row['video'],row['layer'],row['mode']].append(row)
 counterexamples=[];comparison=[]
 for s in summary['statistics']:
  key=s['video'],s['layer'],s['mode'];data=groups[key];values=np.array([r['update_error_over_residual'] for r in data]);m=s['regions']['missing']
  for name,q in [('mean',None),('p50',.5),('p95',.95),('p99',.99),('max',1.)]:
   observed=float(values.mean()) if q is None else float(np.quantile(values,q))
   assert abs(observed-m['metrics']['update_error_over_residual'][name])<1e-12
  overview.append(dict(video=s['video'],layer=s['layer'],mode=s['mode'],**{k:m['metrics']['update_error_over_residual'][k] for k in ('mean','p50','p95','p99','max')},
                       relative_U_p99=m['metrics']['relative_update_error']['p99'],relative_U_max=m['metrics']['relative_update_error']['max'],
                       worse_R0_fraction=m['worse_than_R0_fraction'],worst_token=m['worst_token'],edge_p99=s['regions']['missing_real_edge']['metrics']['update_error_over_residual']['p99'],internal_p99=s['regions']['missing_internal']['metrics']['update_error_over_residual']['p99'],
                       gt_boundary_p99=s['regions']['missing_gt_boundary']['metrics']['update_error_over_residual']['p99'],gt_interior_p99=s['regions']['missing_gt_interior']['metrics']['update_error_over_residual']['p99'],gt_background_p99=s['regions']['missing_gt_background']['metrics']['update_error_over_residual']['p99']))
 for video in ('soapbox','drift-straight'):
  for layer in range(4):
   maps={mode:{r['token']:r for r in groups[video,layer,mode]} for mode in ('R0','R1','R2')}
   r1=np.array([r['update_error_over_residual'] for r in maps['R1'].values()]);r2=np.array([maps['R2'][t]['update_error_over_residual'] for t in maps['R1']])
   comparison.append(dict(video=video,layer=layer,R2_worse_than_R1_fraction=float(np.mean(r2>r1))))
   for mode in ('R1','R2'):
    differences=sorted(((maps[mode][t]['update_error_over_residual']-maps['R0'][t]['update_error_over_residual'],t) for t in maps[mode]),reverse=True)
    for delta,token in differences[:5]:
     assert delta>0
     counterexamples.append(dict(video=video,layer=layer,mode=mode,token=token,row=token//64,col=token%64,gt_region=maps[mode][token]['gt_region'],real_edge=maps[mode][token]['real_edge'],
        R0_error_over_residual=maps['R0'][token]['update_error_over_residual'],candidate_error_over_residual=maps[mode][token]['update_error_over_residual'],increase=delta))
   # Same scale across the three methods in each layer, maximum included (no clipping).
  svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="1480" viewBox="0 0 1030 1480">',
       '<rect width="1030" height="1480" fill="white"/>',f'<text x="20" y="24" font-family="sans-serif" font-size="18">{video} F7: missing-query error / own residual; retained positions grey</text>']
  for layer in range(4):
   maximum=max(r['update_error_over_residual'] for mode in ('R0','R1','R2') for r in groups[video,layer,mode])
   for j,mode in enumerate(('R0','R1','R2')):
    x0=30+j*335;y0=75+layer*350
    svg.append(f'<text x="{x0}" y="{y0-12}" font-family="sans-serif" font-size="14">L{layer} {mode}; scale 0–{100*maximum:.2f}%</text>')
    svg.append(f'<rect x="{x0}" y="{y0}" width="320" height="320" fill="#e5e7eb"/>')
    palette=[(32,48,110),(28,140,145),(247,219,96),(205,42,52)]
    for row in groups[video,layer,mode]:
     z=row['update_error_over_residual']/maximum*3;i=min(2,int(z));t=z-i
     rgb=[round(palette[i][k]*(1-t)+palette[i+1][k]*t) for k in range(3)]
     color='#'+''.join(f'{v:02x}' for v in rgb)
     svg.append(f'<rect x="{x0+row["col"]*5}" y="{y0+row["row"]*5}" width="5" height="5" fill="{color}"/>')
  svg.append('</svg>');(a.out/f'mechanism-map-{video}.svg').write_text('\n'.join(svg)+'\n',encoding='utf8')
 savecsv(a.out/'mechanism-overview.csv',overview)
 emit(a.out/'mechanism-counterexamples.json',dict(strongest_worsening=counterexamples,R2_vs_R1=comparison,scope='same original states, all missing positions; no new inference or parameter selection'))
 print('MECHANISM_SCALAR_READBACK_PASS',len(overview),'summaries',len(counterexamples),'counterexamples')
if __name__=='__main__':main()
