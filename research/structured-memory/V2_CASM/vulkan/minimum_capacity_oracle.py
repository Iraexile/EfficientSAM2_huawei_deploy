"""Exhaustive independent first-fit simulation. Not a substitute for GPU trials."""
from pathlib import Path
import csv,numpy as np
H=Path(__file__).resolve().parent
def replay(cap,b,union,fmt):
 blocks={};peak=0;overlap=0;failure=''
 def alloc(key,n):
  nonlocal peak
  n=max(1,(n*64*fmt+4095)//4096);start=0
  for a,z in sorted(blocks.values()):
   if start+n<=a:break
   start=a+z
  if start+n>cap:raise MemoryError(str(key))
  blocks[key]=(start,n);peak=max(peak,sum(z for a,z in blocks.values()))
 try:
  alloc(0,4096);compressed=set()
  for t in range(1,18):
   if b and t>=8:del blocks[t-7]
   moves=[]
   for f in sorted(k for k in blocks if isinstance(k,int)):
    if b<2 or not f or f in compressed or t<max(7,f+2) or t>=f+7:continue
    alloc(('new',f),union[f]);moves.append(f);compressed.add(f)
   overlap=max(overlap,sum(z for a,z in blocks.values()))
   for f in moves:del blocks[f];blocks[f]=blocks.pop(('new',f))
   if t<17:alloc(t,4096)
 except MemoryError as e:return False,peak,overlap,str(e)
 return True,peak,overlap,''
rows=[]
for policy in ('topk','mtp'):
 raw=(H/'lifecycle_inputs'/f'{policy}.bin').read_bytes();offset=(4096*64+7*64+17*4096*64)*4
 masks=np.frombuffer(raw,dtype=np.uint8,offset=offset).reshape(16,4,4096);u={f+1:int(m.any(0).sum()) for f,m in enumerate(masks)}
 for fmt in (4,2):
  for b in (0,1,2):
   results=[replay(cap,b,u,fmt) for cap in range(1,8193)];ok=[i+1 for i,x in enumerate(results) if x[0]];n=min(ok)
   rows.append(dict(policy=policy,baseline=b,storage_bytes=fmt,min_pages=n,min_bytes=n*4096,exhaustive_candidates=8192,feasible_monotonic=ok==list(range(n,8193)),peak_occupied=results[n-1][1]*4096,overlap_peak=results[n-1][2]*4096,previous_failure=results[n-2][3]))
with (H/'capacity_oracle.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(*rows,sep='\n')
