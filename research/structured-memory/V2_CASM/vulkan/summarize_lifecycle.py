import argparse,csv,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader(p.open()))
def write(p,r):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();rows=[];details=[]
 for job in sorted(a.run.iterdir()):
  if not job.is_dir() or not (job/'fine_samples.csv').exists():continue
  log=(job/'fine-probe.txt').read_text();assert 'APP_CASM_EXIT=0' in log
  rr=read(job/'fine_samples.csv');policy='mtp' if '_mtp_' in job.name else 'topk'
  for r in rr:r.update(policy=policy,job=job.name);details.append(r)
  for b in sorted(set(r['baseline'] for r in rr)):
   subset=[r for r in rr if r['baseline']==b];summary=dict(policy=policy,baseline=b,samples=len(subset))
   for key in ('wall_ms','index_ms','allocator_ms','upload_ms','encode_ms','submit_ms','wait_ms','compaction_gpu_ms','gather_gpu_ms','position_gpu_ms','peak_payload','peak_occupied','metadata_peak','host_backing','feature_vkbuffer','feature_allocate_request'):
    x=np.array([float(r[key]) for r in subset]);summary[key+'_p50']=float(np.median(x));summary[key+'_p90']=float(np.percentile(x,90));summary[key+'_min']=float(x.min());summary[key+'_max']=float(x.max());summary[key+'_std']=float(x.std())
   rows.append(summary)
 write(a.run/'lifecycle_summary.csv',rows);write(a.run/'raw_lifecycle_samples.csv',details)
 print(json.dumps([{k:r[k] for k in ('policy','baseline','samples','wall_ms_p50','gather_gpu_ms_p50','compaction_gpu_ms_p50','index_ms_p50','upload_ms_p50')} for r in rows],indent=2))
if __name__=='__main__':main()
