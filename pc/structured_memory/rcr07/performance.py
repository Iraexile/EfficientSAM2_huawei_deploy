"""Frozen complete-MA path; only arm labels map to R1/R2, both Q=2048."""
from contextlib import contextmanager
from pathlib import Path
from statistics import mean,median
import argparse,csv,platform
import torch
from common import *
frozen=source('rcr07_frozen_perf',SM/'rcr06/performance.py')
cfa=frozen.cfa
from reconstruction import fixed

class Adapter(frozen.Adapter):
 def __init__(self,replay):super().__init__(replay,'R2')
 @contextmanager
 def use(self,mode,inspect=False,profile=False):
  if mode=='Q100':
   with super().use(mode,inspect=inspect,profile=profile) as audit:yield audit
  else:
   assert mode in ('A','B')
   self.winner='R1' if mode=='A' else 'R2';self.plan=fixed('cpu',self.winner)
   with super().use('B',inspect=inspect,profile=profile) as audit:yield audit

def warmup_control(replay,adapter,state,mode):
 # This necessary shape/finite control is also the only per-arm preheat.
 with adapter.use(mode,inspect=True,profile=mode=='B') as audit:
  output,details=replay.run(state,modes=frozen.prior.MODES,inspect=True)
 feedback=[cfa.smr(x['recent']) for x in details]
 assert audit['shapes']==[[[1,1,2048,256],[1,1,4096,256],[1,1,4096,256]]]*4
 assert audit['projections']==[dict(input_tokens=2048,output_tokens=4096)]*4
 assert output.shape==(4096,1,256) and torch.isfinite(output).all()
 assert all(torch.isfinite(x['self_data'][3]).all() and torch.isfinite(x['cross']).all() and torch.isfinite(x['recent']).all() for x in details)
 assert all(x.shape==(204,) for x in feedback)
 return dict(passed=True,audit=audit,self_cross_recent_finite=True,feedback_layers=len(feedback),preheat_runs=1)

def summarize(out):
 with (out/'timing.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==24
 videos=[];fields=('ma_ms','feedback_ms','total_ms')
 for video in ('soapbox','drift-straight'):
  data=[r for r in rows if r['movie']==video];rounds=[]
  for i,order in enumerate(('ABBA','BAAB','ABBA'),1):
   group=[r for r in data if int(r['round'])==i]
   assert ''.join(r['mode'] for r in group)==order and [int(r['slot']) for r in group]==list(range(4))
   rounds.append(dict(round=i,order=order,**{k:mean(float(r[k]) for r in group if r['mode']=='A')-mean(float(r[k]) for r in group if r['mode']=='B') for k in fields}))
  def stats(v):return dict(mean=mean(v),p50=median(v),min=min(v),max=max(v))
  arms={m:{k:stats([float(r[k]) for r in data if r['mode']==m]) for k in fields} for m in ('A','B')}
  delta=arms['A']['total_ms']['mean']-arms['B']['total_ms']['mean']
  videos.append(dict(video=video,per_arm=arms,paired=rounds,mean_R1_minus_R2_ms=delta,R2_reduction_vs_R1_pct=100*delta/arms['A']['total_ms']['mean'],positive_rounds_for_R2=sum(r['total_ms']>0 for r in rounds),round_delta_range_ms=[min(r['total_ms'] for r in rounds),max(r['total_ms'] for r in rounds)]))
 emit(out/'timing-summary.json',dict(arm_A='R1',arm_B='R2',measured_slots=24,videos=videos,interpretation='Positive difference favours R2; three rounds per fixed state, sign alone is not significance. Equal Q/K/V budgets; downstream states may differ.'))
 print(json.dumps(videos),flush=True)

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','kvr01','kvr011','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();gate=load(a.out/'quality-summary.json');assert gate['R2']['passed'] and gate['next']=='C'
 assert not (a.out/'timing.csv').exists() and not (a.out/'ma-controls.json').exists(),'never repeat the formal timing stage'
 identity=load(a.out/'identity.json');assert identity['passed']
 for name,want in identity['frozen_RCR06_sources'].items():assert sha(SM/'rcr06'/name)==want
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 fixed_captures={(x['video'],x['frame']):x for x in load(SM/'cfa00/evidence/sample_manifest.json')}
 states={};captures=[]
 for video,root in [('soapbox',a.kvr011),('drift-straight',a.kvr01)]:
  data,meta=cfa.load_case(root,video,7)
  for key in ('manifest_sha256','selection_events_sha256','files','source_hashes'):assert meta[key]==fixed_captures[video,7][key]
  states[video]=data;captures.append(meta)
 old_inputs=load(SM/'rcr06/evidence/ma-inputs.json');old_controls=load(SM/'rcr06/evidence/ma-controls.json')
 assert captures==old_inputs['captures'] and torch.__version__==old_inputs['torch']
 assert old_inputs['threads']==4 and old_inputs['interop']==1 and old_inputs['dtype']=='float32'
 assert all(x['passed'] and x['comparisons']['q100_endpoint']['bitwise'] for x in old_controls)
 emit(a.out/'ma-inputs.json',dict(captures=captures,torch=torch.__version__,dtype='float32',threads=4,interop=1,mkl=torch.backends.mkl.is_available(),processor=platform.processor(),python=platform.python_version(),
    frozen_performance_sha256=sha(SM/'rcr06/performance.py'),frozen_reconstruction_sha256=sha(SM/'rcr06/reconstruction.py'),frozen_once_timed_source_sha256=sha(SM/'rcr03/performance.py'),incremental_performance_sha256=sha(Path(__file__)),
    q100_contract=dict(reused=True,new_q100_model_runs=0,commit=COMMITS['rcr06'],path='pc/structured_memory/rcr06/evidence/ma-controls.json',sha256=sha(SM/'rcr06/evidence/ma-controls.json'),same_identity_branch=True,same_inputs_threads_torch=True)))
 replay=cfa.Replay(a.workspace);adapter=Adapter(replay);controls=[];samples=[]
 with torch.inference_mode():
  for video,state in states.items():
   arms={mode:warmup_control(replay,adapter,state,mode) for mode in ('A','B')}
   old=next(x for x in old_controls if x['video']==video)
   assert arms['B']['audit']['dispatch']==old['candidate_audit']['dispatch']
   controls.append(dict(video=video,arms=arms,passed=True,q100_reused=True))
   emit(a.out/'ma-controls.json',controls)
   for i,order in enumerate(frozen.prior.ORDERS,1):
    for slot,mode in enumerate(order):
     with adapter.use(mode):measurement=frozen.prior.once(replay,state)
     samples.append(dict(movie=video,frame=7,round=i,slot=slot,order=order,mode=mode,**measurement))
    cfa.write_csv(a.out/'timing.csv',samples)
   print('PERFORMANCE_COMPLETE',video,'three paired rounds',flush=True)
 summarize(a.out)
if __name__=='__main__':main()
