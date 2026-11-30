from pathlib import Path
import csv,json,sys,re
import numpy as np
H=Path(__file__).resolve().parent;run=Path(sys.argv[1]);out=H/'results';out.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open()))
def write(n,rs):
 if not rs:return
 with (out/n).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def stats(x):
 a=np.array(x,float);return dict(N=len(a),mean=a.mean(),P50=np.median(a),P90=np.percentile(a,90),std=a.std(),min=a.min(),max=a.max())
def ci(x):
 a=np.array(x,float).reshape(5,2);rng=np.random.default_rng(401);v=np.median(a[rng.integers(0,5,(2000,5))].reshape(2000,10),axis=1);return np.percentile(v,[2.5,97.5])
raw=[];table=[];perturb=[];checks=[];empty=[];meta=[];coverage=[]
jobs=sorted(p for p in run.iterdir() if p.is_dir())
if len(sys.argv)>2:jobs.append(Path(sys.argv[2]))
for job in jobs:
 log=(job/'fine-probe.txt').read_text();assert 'APP_FINE_PROBE_EXIT=0' in log,job
 cc=read(job/'fine_correctness.csv');assert cc and all(r['pass']=='1' and r['nonfinite']=='0' and r['violations']=='0' for r in cc);checks += [dict(r,job=job.name) for r in cc]
 modes={r['iteration']:r['instrumented'] for r in read(job/'fine_modes.csv')};samples=[r for r in read(job/'fine_samples.csv') if r['layer_type']=='SDPA' and r['phase']=='measured'];ds=read(job/'fine_dispatch.csv');assert ds
 # Recover precision from integer GPU ticks, rather than rounded ostream floats.
 for row in ds:
  row['gpu_dispatch_ms']=str((int(row['timestamp_end'])-int(row['timestamp_after_barrier']))*156.25/1e6)
  row['gpu_preparation_ms']=str((int(row['timestamp_after_barrier'])-int(row['timestamp_begin']))*156.25/1e6)
 for layer in sorted({r['layer_name'] for r in samples}):
  rr=[r for r in samples if r['layer_name']==layer];assert len(rr)==20
  ctl=[float(r['gpu_ms']) for r in rr if modes[r['iteration']]=='0'];ins=[float(r['gpu_ms']) for r in rr if modes[r['iteration']]=='1'];assert len(ctl)==len(ins)==10
  perturb.append(dict(case=job.name,layer=layer,control_P50=np.median(ctl),instrumented_P50=np.median(ins),delta_percent=(np.median(ins)/np.median(ctl)-1)*100,control_P90=np.percentile(ctl,90),instrumented_P90=np.percentile(ins,90),N_per_mode=10,mode_order='BAAB_5_blocks',**{f'control_stat_{k}':v for k,v in stats(ctl).items()}))
  group=[r for r in ds if r['layer']==layer and r['phase']=='measured'];assert len(group)==60
  totals={r['iteration']:float(r['gpu_ms']) for r in rr if modes[r['iteration']]=='1'}
  for it,total in totals.items():
   gg=[r for r in group if r['iteration']==it];covered=sum(float(r['gpu_dispatch_ms'])+float(r['gpu_preparation_ms']) for r in gg);assert covered<=total+.01
   coverage.append(dict(case=job.name,layer=layer,iteration=it,outer_gpu_ms=total,covered_dispatch_and_preparation_ms=covered,remaining_inter_query_gap_ms=total-covered))
  for i in range(6):
   g=[r for r in group if int(r['index'])==i];assert len(g)==10;d=g[0];c=[int(v) for v in d['constants'].strip(';').split(';')];name=d['name']
   if i in (0,5):M,N,K,B=c[1:5];flops=2*M*N*K*B;logical=4*(M*K+N*K+M*N)*B;shape=f'M={M};N={N};K={K};B={B}';shared='0(active slm=false)';barriers=0;loop=f'K={K};scalar loop active;4x4 outputs'
   else:
    dims,w,h,depth,ch=c[:5];elements=w*h*depth*ch;row=elements//w;flops='N/A_exp_compare_div_cost';logical=4*(elements+row) if i in (1,3) else 4*(2*elements+row);shape=f'Score={ch}x{depth}x{h}x{w}';shared='0';barriers=0;loop=f'serial reduction width={w}' if i in (1,3) else 'pointwise'
   times=[float(r['gpu_dispatch_ms']) for r in g];ss=stats(times);lo,hi=ci(times);ss['preparation_P50']=float(np.median([float(r['gpu_preparation_ms']) for r in g]));ss['preparation_P90']=float(np.percentile([float(r['gpu_preparation_ms']) for r in g],90))
   table.append(dict(case=job.name,layer=layer,dispatch=i,operation=name,shape=shape,dtype='FP32_pack1',**ss,median_CI95_low=lo,median_CI95_high=hi,FLOPs=flops,logical_min_bytes=logical,effective_GFLOPs_s=flops/(ss['P50']*1e6) if isinstance(flops,int) else 'N/A',time_share_percent=np.mean([float(r['gpu_dispatch_ms'])/totals[r['iteration']]*100 for r in g]),local=f"{d['lx']}x{d['ly']}x{d['lz']}",groups=f"{d['gx']}x{d['gy']}x{d['gz']}",shared_bytes=shared,shader_barriers=barriers,loop=loop,external_barriers=d['barriers'],bindings=d['bindings'],constants=d['constants'],scope='actual_dispatch_interval_compute_stage_not_pure_kernel'))
   meta.append(dict(case=job.name,layer=layer,dispatch=i,pipeline=name,local=f"{d['lx']}x{d['ly']}x{d['lz']}",groups=f"{d['gx']}x{d['gy']}x{d['gz']}",bindings=d['bindings'],constants=d['constants'],shared_bytes=shared,loop=loop))
  raw += [dict(r,case=job.name) for r in group]
 empty += [dict(r,case=job.name) for r in read(job/'fine_empty.csv') if r['phase']=='measured']
write('dispatch_table.csv',table);write('dispatch_samples.csv',raw);write('profiling_perturbation.csv',perturb);write('correctness.csv',checks);write('empty_query_samples.csv',empty);write('runtime_dispatch_inventory.csv',meta)
write('timestamp_coverage.csv',coverage)
(out/'summary.json').write_text(json.dumps(dict(run=str(run),cases=len(jobs),dispatch_rows=len(table),raw_dispatch_samples=len(raw),correctness_rows=len(checks),status='PASS' if len(jobs)==25 else 'PARTIAL'),indent=2))
print('Validated dispatch rows',len(table),'samples',len(raw))
