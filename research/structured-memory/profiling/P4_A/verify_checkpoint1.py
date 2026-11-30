from pathlib import Path
import csv,json,re,hashlib,sys
import numpy as np
H=Path(__file__).resolve().parent;cfg=json.loads((H/'jobs_full.json').read_text());root=H/'device_results'/cfg['run'];assert (root/'SUITE_COMPLETE.txt').exists()
def read(p):return list(csv.DictReader(p.open()))
expected=['sdpa_cross_QK','softmax_reduce_max','softmax_exp_sub_max','softmax_reduce_sum','softmax_div_sum','sdpa_cross_PV']
def verify_set(rs):
 assert len(rs)==6 and [int(r['index']) for r in rs]==list(range(6)) and [r['name'] for r in rs]==expected
 for r in rs:assert int(r['timestamp_begin'])<=int(r['timestamp_after_barrier'])<=int(r['timestamp_end']);assert float(r['gpu_dispatch_ms'])>0
# Red-capable validation: no skipped or duplicated pipeline can pass.
try:verify_set([])
except AssertionError:pass
else:raise AssertionError('validator cannot reject incomplete trace')
cases=list(cfg['jobs']);smoke=json.loads((H/'jobs_smoke.json').read_text());k01=next(j for j in smoke['jobs'] if j['name']=='p4_memattn_k01');cases.append(k01);results=[];assets={}
for j in cases:
 job=(H/'device_results'/(smoke['run'] if j is k01 else cfg['run']))/j['name'];log=(job/'fine-probe.txt').read_text();assert 'APP_FINE_PROBE_EXIT=0' in log
 if j is not k01:assert 'P4_OPTIONS slm=0' in log
 cc=read(job/'fine_correctness.csv');assert cc and {r['iteration'] for r in cc}=={'0','1'} and all(r['pass']=='1' and r['nonfinite']=='0' and r['violations']=='0' for r in cc)
 ds=read(job/'fine_dispatch.csv');groups={}
 for r in ds:groups.setdefault((r['iteration'],r['layer']),[]).append(r)
 for rs in groups.values():verify_set(rs)
 source=Path(j['source']);refs=source.joinpath('refs.txt').read_text().splitlines();assert refs
 for ref in refs:
  name,n,pc,onnx=ref.split();actual=job/('gpu_'+name+'.bin');a=np.fromfile(actual,dtype='<f4').astype(np.float64);b=np.fromfile(source/pc,dtype='<f4').astype(np.float64);assert len(a)==len(b)==int(n)
  nonfinite=int((~np.isfinite(a)|~np.isfinite(b)).sum());error=np.abs(a-b);bad=int((error>1e-4+1e-4*np.abs(b)).sum());assert nonfinite==bad==0
  results.append(dict(case=j['name'],output=name,elements=n,maxabs=float(error.max()),maxrel=float(np.max(error/np.maximum(np.abs(b),1e-12))),violations=bad,nonfinite=nonfinite,pass_strict=True,output_sha256=hashlib.file_digest(actual.open('rb'),'sha256').hexdigest(),reference_sha256=hashlib.file_digest((source/pc).open('rb'),'sha256').hexdigest()))
 for name in j['files']:
  p=source/name;assets[str(p)]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
with (H/'results'/'independent_numerical_validation.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
original=json.loads((H/'source_sha256.json').read_text());R=H.parents[1]
assert all(hashlib.file_digest((R/p).open('rb'),'sha256').hexdigest()==sha for p,sha in original.items())
(H/'all_asset_sha256.json').write_text(json.dumps(assets,indent=2));(H/'checkpoint_verification.json').write_text(json.dumps(dict(dynamic_cases=24,fixed_cases=1,independent_outputs=len(results),original_source_hashes_unchanged=True,pipeline_trace_validation='PASS',incomplete_trace_rejected=True,status='PASS'),indent=2));print('Independent PC numerical and pipeline checks PASS',len(results))
