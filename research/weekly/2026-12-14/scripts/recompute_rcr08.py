#!/usr/bin/env python3
"""Recompute WR-02 RCR-08 figures from the adjacent public scalar CSV files."""
from pathlib import Path
import csv,json,statistics,math
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
runs=list(csv.DictReader((ROOT/'data/formal-run-timings.csv').open(encoding='utf-8-sig')))
frames=list(csv.DictReader((ROOT/'data/formal-frame-timings.csv').open(encoding='utf-8-sig')))
assert len(runs)==16 and len(frames)==288
assert all(sum(x['job']==r['job'] and 7<=int(float(x['frame']))<=17 for x in frames)==11 for r in runs)
byround=defaultdict(dict)
for row in runs:byround[int(row['round'])][row['arm']]=row
result=[]
for source,target in [('E','S'),('S','Q'),('Q','R'),('S','R'),('E','R')]:
 for metric in ['ma_ms','e2e_ms']:
  values=[]
  for rd in sorted(byround):
   a=float(byround[rd][source][metric]);b=float(byround[rd][target][metric])
   values.append((a-b)/a*100)
  mean=statistics.mean(values);half=3.182446305*statistics.stdev(values)/2
  result.append({'pair':f'{source}_to_{target}','metric':metric,'round_reduction_pct':values,'mean_reduction_pct':mean,'descriptive_t95_pct':[mean-half,mean+half],'positive_rounds':sum(x>0 for x in values),'n':4})
expected=json.loads((ROOT/'data/recomputed.json').read_text(encoding='utf-8'))['paired']
for actual,want in zip(result,expected):
 assert actual['pair']==want['pair'] and actual['metric']==want['metric']
 assert math.isclose(actual['mean_reduction_pct'],want['mean_reduction_pct'],rel_tol=0,abs_tol=1e-10)
print(json.dumps({'status':'PASS','jobs':len(runs),'frames':len(frames),'paired_metrics':len(result)},ensure_ascii=False))
