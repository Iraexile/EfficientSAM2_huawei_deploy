from pathlib import Path
import csv,statistics as st,json
H=Path(__file__).resolve().parent
run=H/'device_results/c2-20261129-223442-raw'
allrows=[]
for f in run.glob('*/fine_micro_samples.csv'):
 groups={}
 for r in csv.DictReader(f.open()):
  key=tuple(r[k] for k in ['kind','words','stride','width','variant'])
  groups.setdefault(key,[]).append(r)
 for key,rr in groups.items():
  xs=sorted(float(r['gpu_ms']) for r in rr);med=st.median(xs)
  row=dict(zip(['kind','words','stride','width','variant'],key));row.update(job=f.parent.name,n=len(xs),p50_ms=med,p90_ms=xs[int(.9*(len(xs)-1))],min_ms=min(xs),max_ms=max(xs),mean_ms=st.mean(xs),std_ms=st.stdev(xs),logical_bytes=int(rr[0]['logical_bytes']),FLOPs=int(rr[0]['FLOPs']),logical_GBs=int(rr[0]['logical_bytes'])/med/1e6,effective_GFLOPs=int(rr[0]['FLOPs'])/med/1e6)
  allrows.append(row)
with (H/'analysis/microbenchmark_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
print('groups',len(allrows),'samples',sum(r['n'] for r in allrows))
for kind in ['fma','repeat','memory','copy','reduce']:
 rr=[r for r in allrows if r['kind']==kind]
 metric='effective_GFLOPs' if kind=='fma' else 'logical_GBs'
 print(kind,'max',metric,max(r[metric] for r in rr),'range ms',min(r['p50_ms'] for r in rr),max(r['p50_ms'] for r in rr))
