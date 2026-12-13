"""Frozen RCR-02 causal runner, new recovery hook only; no model source edits."""
from pathlib import Path
import argparse, json, sys
from contextlib import nullcontext
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rcr05'))
from audit_inputs import source
from reconstruction import fixed,restore,contracts
old=source('rcr06_old_runner',HERE.parent/'rcr02/run.py')
TRACES=[]

class RecoveryTrace(old.Trace):
 def __init__(self,*args,**kw):
  super().__init__(*args,**kw);TRACES.append(self)
 def self_wrapper(self,module,original,layer):
  def wrapper(*args,**kwargs):
   frame=int(self.frame['frame'])
   if frame<old.FIRST:return original(*args,**kwargs)
   mode='Q100' if self.mode=='q100' else self.mode
   plan=fixed('cuda',mode);n=plan.keep.numel()
   original_sdpa=F.scaled_dot_product_attention;shapes=[];projections=[]
   profile=self.kernel is None and layer==0
   def projected(_module,inputs,output):
    projections.append(inputs[0].shape[1]);return restore(output,plan,mode)
   def rectangular(q,k,v,*rest,**kw):
    assert q.shape==k.shape==v.shape==(1,1,4096,256)
    assert q.dtype==k.dtype==v.dtype==torch.float32 and q.device.type=='cuda'
    assert not rest and kw=={'dropout_p':0.0}
    q=q.index_select(2,plan.keep);shapes.append([q.shape[2],k.shape[2],v.shape[2]])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else nullcontext() as profiler:
     out=original_sdpa(q,k,v,**kw)
    if profile:
     self.kernel=[e.key for e in profiler.key_averages() if 'scaled_dot_product' in e.key];assert len(self.kernel)>=2
    return out
   handle=module.out_proj.register_forward_hook(projected);F.scaled_dot_product_attention=rectangular
   try:result=original(*args,**kwargs)
   finally:F.scaled_dot_product_attention=original_sdpa;handle.remove()
   assert shapes==[[n,4096,4096]] and projections==[n] and result[0].shape==(1,4096,256)
   assert bool(torch.isfinite(result[0]).all())
   self.calls.append(dict(frame=frame,layer=layer,nq=n,nk=4096,nv=4096,output_tokens=4096,
                          output_projection_tokens=n,output_projections=1,sdpa_calls=1,finite=True))
   if frame==old.FIRST and self.mode=='q100':self.control[f'self_l{layer}']=result[0].detach().cpu().numpy().copy()
   return result
  return wrapper

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','dataset','private','public','historical_private'):p.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
 p.add_argument('--movie',choices=('soapbox','drift-straight'),required=True)
 p.add_argument('--mode',choices=('q100','R1','R2'),required=True);a=p.parse_args();a.layer=None
 assert json.loads((a.public.parent/'identity.json').read_text())['passed']
 assert json.loads((a.public.parent/'geometry-controls.json').read_text())['passed']
 if a.mode!='q100':assert json.loads((a.public.parent/'controls.json').read_text())['passed']
 if a.movie=='drift-straight':assert json.loads((a.public.parent/'stage-B-soapbox.json').read_text())['winner']==a.mode
 assert not (a.public/a.mode/a.movie).exists(),'never overwrite or rerun completed inference'
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 adapter,metrics,qmap,sam,wb,assets,_=old.load_sources(a.workspace)
 assert assets==json.loads((a.public.parent/'identity.json').read_text())['source_assets']
 old_keep,old_inverse=qmap(None,'q50');plan=fixed('cpu','R0')
 assert torch.equal(old_keep,plan.keep) and torch.equal(old_inverse,plan.inverse)
 contracts(fixed('cuda','Q100' if a.mode=='q100' else a.mode))
 a.baseline=a.historical_private;old.Trace=RecoveryTrace
 old.inference(a,adapter,metrics,qmap,sam,wb,a.historical_private/'object1',a.public)
if __name__=='__main__':main()
