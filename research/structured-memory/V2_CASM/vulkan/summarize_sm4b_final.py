from pathlib import Path
import csv,json,re
import numpy as np
H=Path(__file__).resolve().parent;registry=json.loads((H/'lifecycle_run_registry.json').read_text(encoding='utf-8-sig'));root=H/'device_results'/registry['final_profile'];out=H/'final_results';out.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open()))
def write(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def summarize(rows,keys,metrics):
 groups={}
 for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
 result=[]
 for group,rs in sorted(groups.items()):
  x=dict(zip(keys,group));x['samples']=len(rs)
  for m in metrics:
   a=np.array([float(r[m]) for r in rs]);x.update({m+'_'+k:float(v) for k,v in dict(mean=a.mean(),p50=np.median(a),p90=np.percentile(a,90),min=a.min(),max=a.max(),std=a.std()).items()})
  result.append(x)
 return result
life=[];storage=[];single=[];index=[];caps=[];faults=[];operators=[];process=[];status=[]
for job in sorted(p for p in root.iterdir() if p.is_dir()):
 log=(job/'fine-probe.txt').read_text();error=(job/'fine-probe.txt.stderr').read_text();ok='APP_CASM_EXIT=0' in log
 policy='mtp' if '_mtp_' in job.name else 'topk'
 status.append(dict(job=job.name,status='PASS' if ok else 'FAIL',error=error.strip()));assert ok,(job,error)
 for rss in re.finditer(r'PROCESS (VmRSS|VmHWM):\s*(\d+) kB',log):process.append(dict(job=job.name,metric=rss[1],value_kib=int(rss[2]),scope='post_lifecycle_RSS_or_process_cumulative_HWM'))
 def tagged(name):return [dict(r,policy=policy,job=job.name) for r in read(job/name)]
 if job.name.endswith('_profile'):
  life+=tagged('fine_samples.csv');operators +=[dict(r,policy=policy,job=job.name) for r in read(job/'fine_operators.csv') if 101<=int(r['epoch'])<=280]
 if job.name.endswith('_storage_compare'):storage+=tagged('fine_samples.csv')
 if (job/'fine_single_operator.csv').exists():single+=tagged('fine_single_operator.csv')
 if (job/'fine_index_samples.csv').exists():index+=tagged('fine_index_samples.csv')
 if (job/'fine_faults.csv').exists():faults+=tagged('fine_faults.csv')
 if (job/'fine_capacity.csv').exists():
  m=re.search(r'_b(\d)_d(\d)_s(\d)',job.name);trials=read(job/'fine_capacity.csv');assert len(trials)==2 and [x['status'] for x in trials]==['PASS','OOM'];assert int(trials[0]['pages'])==int(trials[1]['pages'])+1
  metrics=read(job/'fine_capacity_pass_1.csv')[0];assert metrics['checks']=='392'
  for r in trials:caps.append(dict(r,policy=policy,baseline=m[1],depth=m[2],storage_bytes=m[3],job=job.name,**{k:metrics[k] for k in ('peak_payload','peak_occupied','metadata_peak','host_backing','feature_vkbuffer','feature_allocate_request')}))
metrics=['wall_ms','index_ms','allocator_ms','upload_ms','encode_ms','submit_ms','wait_ms','compaction_gpu_ms','gather_gpu_ms','position_gpu_ms','peak_payload','peak_occupied','metadata_peak','host_backing','feature_vkbuffer','feature_allocate_request']
assert len(life)==360 and len(single)==4320 and len(index)==3840 and len(storage)==96 and len(caps)==48 and len(status)==33
write('lifecycle_samples.csv',life);write('lifecycle_summary.csv',summarize(life,['policy','baseline'],metrics));write('operator_timestamp_samples.csv',operators)
write('single_operator_samples.csv',single);write('single_operator_summary.csv',summarize(single,['policy','prediction','frame','layer','baseline'],['gather_gpu_ms','position_gpu_ms','encode_ms','submit_ms','wait_ms','wall_ms']))
write('index_samples.csv',index);write('index_summary.csv',summarize(index,['policy','path'],['wall_ms','mask_readback_ms','cpu_index_ms','metadata_upload_ms','gpu_index_ms','count_readback_ms','allocator_ms']))
write('storage_samples.csv',storage);write('storage_summary.csv',summarize(storage,['policy','baseline','storage_bytes'],metrics));write('capacity_trials.csv',caps);write('faults.csv',faults);write('process_memory_observations.csv',process);write('job_status.csv',status)
summary=dict(lifecycle_samples=len(life),single_operator_samples=len(single),index_samples=len(index),storage_samples=len(storage),capacity_trials=len(caps),jobs=len(status),status='PASS')
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
