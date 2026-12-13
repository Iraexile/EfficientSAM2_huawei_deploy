"""RCR-03 complete serial MA+SMR boundary, paired Q75 versus fixed RCR-06 winner."""
from pathlib import Path
from contextlib import contextmanager
import argparse,csv,hashlib,json,platform,sys
from statistics import mean,median
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rcr05'))
from audit_inputs import source
from reconstruction import fixed,restore
prior=source('rcr06_original_perf',HERE.parent/'rcr03/performance.py')
cfa=prior.cfa;DENSE=prior.DENSE
VIDEOS=('soapbox','drift-straight')

class Adapter:
 def __init__(self,replay,winner):
  self.modules=[layer.self_attn.out_proj for layer in replay.ma.layers]
  self.q75=prior.q_map(None,'q75');self.plan=fixed('cpu',winner);self.identity=fixed('cpu','Q100');self.winner=winner
 @contextmanager
 def use(self,mode,inspect=False,profile=False):
  original=[m.forward for m in self.modules];shapes=[];projections=[];kernels=[]
  def attention(q,k,v,backend,pointers=None):
   if pointers is not None:return DENSE(q,k,v,backend,pointers)
   keep=self.q75[0] if mode=='A' else self.plan.keep if mode=='B' else self.identity.keep if mode=='Q100' else None
   if keep is not None:q=q.index_select(2,keep)
   if inspect:shapes.append([list(x.shape) for x in (q,k,v)])
   if profile and not kernels:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:output=DENSE(q,k,v,backend)
    kernels.extend(e.key for e in profiler.key_averages() if 'scaled_dot_product' in e.key)
    assert len(kernels)>=2;return output
   return DENSE(q,k,v,backend)
  def projected(fn,x):
   out=fn(x)
   if mode=='A':out=out.index_select(1,self.q75[1])
   elif mode=='B':out=restore(out,self.plan,self.winner)
   elif mode=='Q100':out=restore(out,self.identity,'Q100')
   else:assert mode=='REF'
   if inspect:projections.append(dict(input_tokens=x.shape[1],output_tokens=out.shape[1]))
   return out
  cfa.attention=attention
  for module,fn in zip(self.modules,original):module.forward=lambda x,old=fn:projected(old,x)
  try:yield dict(shapes=shapes,projections=projections,dispatch=kernels)
  finally:
   cfa.attention=DENSE
   for module,fn in zip(self.modules,original):module.forward=fn

def inspect(replay,adapter,state,mode,profile=False):
 with adapter.use(mode,inspect=True,profile=profile) as audit:output,details=replay.run(state,modes=prior.MODES,inspect=True)
 n={'REF':4096,'Q100':4096,'A':3072,'B':2048}[mode]
 assert audit['shapes']==[[[1,1,n,256],[1,1,4096,256],[1,1,4096,256]]]*4
 assert audit['projections']==[dict(input_tokens=n,output_tokens=4096)]*4
 assert output.shape==(4096,1,256) and torch.isfinite(output).all()
 assert all(torch.isfinite(x['self_data'][3]).all() and torch.isfinite(x['cross']).all() and torch.isfinite(x['recent']).all() for x in details)
 assert all(x['recent'].shape==(4096,4096) and x['smr'].shape==(204,) for x in details)
 return output,details,audit

def summarize(out):
 with (out/'timing.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==24
 videos=[];fields=('ma_ms','feedback_ms','total_ms')
 for video in VIDEOS:
  data=[r for r in rows if r['movie']==video];rounds=[]
  for i,order in enumerate(prior.ORDERS,1):
   paired=[r for r in data if int(r['round'])==i]
   assert ''.join(r['mode'] for r in paired)==order and [int(r['slot']) for r in paired]==list(range(4))
   rounds.append(dict(round=i,order=order,**{k:mean(float(r[k]) for r in paired if r['mode']=='A')-mean(float(r[k]) for r in paired if r['mode']=='B') for k in fields}))
  def stats(values):return dict(mean=mean(values),p50=median(values),min=min(values),max=max(values))
  arms={m:{k:stats([float(r[k]) for r in data if r['mode']==m]) for k in fields} for m in ('A','B')}
  gain=arms['A']['total_ms']['mean']-arms['B']['total_ms']['mean']
  videos.append(dict(video=video,per_arm=arms,paired=rounds,mean_total_delta_ms=gain,total_reduction_pct=100*gain/arms['A']['total_ms']['mean'],positive_total_rounds=sum(x['total_ms']>0 for x in rounds),round_delta_range_ms=[min(x['total_ms'] for x in rounds),max(x['total_ms'] for x in rounds)]))
 cfa.dump(out/'timing-summary.json',dict(measured_slots=24,videos=videos,arm_A='same-path Q75',arm_B=json.loads((out/'ma-inputs.json').read_text())['winner'],
   scope='two real F7 states, CPU FP32 four threads, full serial four-layer MA plus actual SMR; no E2E or phone extrapolation',
   uncertainty='Only three paired rounds per fixed state. Report sign/range and size; do not infer general population significance or append runs to chase a positive result.'))
 print(json.dumps(dict(measured_slots=24,results=[{k:v[k] for k in ('video','mean_total_delta_ms','total_reduction_pct','positive_total_rounds','round_delta_range_ms')} for v in videos])),flush=True)

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','kvr01','kvr011','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();gate=json.loads((a.out/'stage-B-drift-straight.json').read_text());assert gate['next']=='C'
 winner=gate['winner'];assert winner in ('R1','R2')
 assert not (a.out/'timing.csv').exists() and not (a.out/'ma-controls.json').exists(),'never repeat a completed performance stage'
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 expected={(x['video'],x['frame']):x for x in json.loads((HERE.parent/'cfa00/evidence/sample_manifest.json').read_text())}
 states={};captures=[]
 for video in VIDEOS:
  data,meta=cfa.load_case(a.kvr01 if video=='drift-straight' else a.kvr011,video,7)
  for key in ('manifest_sha256','selection_events_sha256','files','source_hashes'):assert meta[key]==expected[video,7][key]
  states[video]=data;captures.append(meta)
 assert all(x['source_hashes']['checkpoint']==cfa.sha(a.workspace/'pc/checkpoints/sam2.1_hiera_tiny.pt') for x in captures)
 cfa.dump(a.out/'ma-inputs.json',dict(captures=captures,winner=winner,torch=torch.__version__,dtype='float32',threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),mkl=torch.backends.mkl.is_available(),processor=platform.processor(),system=platform.system(),python=platform.python_version(),modes=prior.MODES,
      frozen_replay_sha256=cfa.sha(HERE.parent/'cfa00/replay.py'),frozen_rcr03_performance_sha256=cfa.sha(HERE.parent/'rcr03/performance.py'),new_performance_sha256=cfa.sha(Path(__file__)),reconstruction_sha256=cfa.sha(HERE/'reconstruction.py')))
 replay=cfa.Replay(a.workspace);adapter=Adapter(replay,winner);controls=[]
 with torch.inference_mode():
  for video,state in states.items():
   ref,reference,auditref=inspect(replay,adapter,state,'REF')
   q100,control,audit100=inspect(replay,adapter,state,'Q100')
   comparisons=dict(endpoint=cfa.differences(ref,state['reference_ma_output'].reshape_as(ref)),q100_endpoint=cfa.differences(q100,ref))
   ordered=True;checks=[]
   for r,t in zip(reference,control):
    layer={key:cfa.differences(t[key],r[key]) for key in ('cross','recent','recent_v')}
    layer['self']=cfa.differences(t['self_data'][3],r['self_data'][3]);checks.append(layer)
    ordered=ordered and (t['block']==r['block']).all() and torch.equal(t['smr'],r['smr'])
   _,q75,audit75=inspect(replay,adapter,state,'A',profile=True)
   _,candidate,audit50=inspect(replay,adapter,state,'B',profile=True)
   assert audit75['dispatch']==audit50['dispatch']
   passed=all(x['pass'] for x in comparisons.values()) and bool(ordered) and all(x['pass'] for layer in checks for x in layer.values())
   controls.append(dict(video=video,passed=passed,comparisons=comparisons,q100_layers=checks,q100_ordered_s64_smr_equal=bool(ordered),q75_audit=audit75,candidate_audit=audit50))
   cfa.dump(a.out/'ma-controls.json',controls);assert passed,controls[-1]
   print('MA_CONTROL_PASS',video,flush=True)
   del ref,reference,q100,control,q75,candidate
  # Unmodified RCR03 warmup + ABBA/BAAB/ABBA timing function: two states, 24 slots.
  prior.timed(replay,adapter,states,a.out)
 summarize(a.out)
if __name__=='__main__':main()
