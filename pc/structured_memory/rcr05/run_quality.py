"""Extend frozen RCR-02 instrumentation; original predictor/residual/feedback unchanged."""
from pathlib import Path
import argparse,json,sys
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from audit_inputs import source
from representatives import choose,restore,contracts
HERE=Path(__file__).resolve().parent
old=source('rcr02_runner',HERE.parent/'rcr02/run.py')
BaseTrace=old.Trace
TRACES=[]

class RepresentativeTrace(BaseTrace):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self.geometry=[];self.decisions=[];TRACES.append(self)
 def self_wrapper(self,module,original,layer):
  def wrapper(*args,**kwargs):
   frame=int(self.frame['frame'])
   if frame<old.FIRST:return original(*args,**kwargs)
   mode='Q100' if self.mode=='q100' else self.mode
   expected=4096 if mode=='Q100' else 2048
   original_sdpa=F.scaled_dot_product_attention;plan=None;shapes=[];projections=[]
   profile=self.kernel is None and layer==0
   def projected(_module,inputs,output):
    assert plan is not None
    projections.append(inputs[0].shape[1]);return restore(output,plan,mode)
   def rectangular(q,k,v,*rest,**kw):
    nonlocal plan
    assert q.shape==k.shape==v.shape==(1,1,4096,256) and q.dtype==k.dtype==v.dtype==torch.float32
    assert q.device.type=='cuda' and not rest and kw=={'dropout_p':0.0}
    plan=choose(q,mode)
    q=q.index_select(2,plan.keep);shapes.append([q.shape[2],k.shape[2],v.shape[2]])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else nullcontext() as profiler:
     output=original_sdpa(q,k,v,**kw)
    if profile:
     self.kernel=[e.key for e in profiler.key_averages() if 'scaled_dot_product' in e.key];assert len(self.kernel)>=2
    return output
   handle=module.out_proj.register_forward_hook(projected);F.scaled_dot_product_attention=rectangular
   try:result=original(*args,**kwargs)
   finally:F.scaled_dot_product_attention=original_sdpa;handle.remove()
   assert shapes==[[expected,4096,4096]] and projections==[expected] and result[0].shape==(1,4096,256)
   self.calls.append(dict(frame=frame,layer=layer,nq=expected,nk=4096,nv=4096,output_tokens=4096,output_projection_tokens=expected,output_projections=1,sdpa_calls=1))
   if frame==old.FIRST:
    self.geometry.append(dict(layer=layer,**contracts(plan),representatives=plan.keep.cpu().tolist(),cuts=plan.cuts.cpu().tolist()))
    if self.mode=='q100':self.control[f'self_l{layer}']=result[0].detach().cpu().numpy().copy()
   if self.mode=='D':self.decisions.append(dict(frame=frame,layer=layer,cuts=plan.cuts.cpu().tolist()))
   return result
  return wrapper

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','dataset','private','public','historical_private'):p.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
 p.add_argument('--movie',choices=('soapbox','drift-straight'),required=True);p.add_argument('--mode',choices=('q100','F','D','I'),required=True)
 a=p.parse_args();a.layer=None
 assert json.loads((a.public.parent/'identity.json').read_text())['passed']
 if a.movie=='drift-straight':assert json.loads((a.public.parent/'stage-B-soapbox.json').read_text())['winner']==a.mode
 if a.mode=='I':assert json.loads((a.public.parent/'stage-B-soapbox.json').read_text())['next']=='I'
 assert not (a.public/a.mode/a.movie).exists(),'do not overwrite or rerun any existing output'
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 adapter,metrics,qmap,sam,wb,assets,_=old.load_sources(a.workspace)
 assert assets==json.loads((a.public.parent/'identity.json').read_text())['source_assets']
 a.baseline=a.historical_private
 view=a.historical_private/'object1'
 old.Trace=RepresentativeTrace
 old.inference(a,adapter,metrics,qmap,sam,wb,view,a.public)
 trace=TRACES[-1];out=a.public/a.mode/a.movie
 old.write_json(out/'geometry-F07.json',trace.geometry)
 if trace.decisions:old.write_ids(out/'group-decisions.jsonl.gz',trace.decisions)
if __name__=='__main__':main()
