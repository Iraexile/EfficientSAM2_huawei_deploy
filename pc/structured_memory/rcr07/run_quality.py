"""Extend allowed videos only; import frozen RCR-06 RecoveryTrace without changes."""
from pathlib import Path
import argparse,sys
import numpy as np
import torch
from common import *
frozen=source('rcr07_frozen_quality',SM/'rcr06/run_quality.py');old=frozen.old

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','dataset','private','public','historical2','historical3'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--mode',choices=('R1','R2'),required=True);p.add_argument('--movie',choices=VIDEOS,required=True);a=p.parse_args();a.layer=None
 assert (a.mode=='R1' and a.movie in NEW_R1) or (a.mode=='R2' and a.movie=='drift-straight'),'only five authorized new full runs'
 identity=load(a.public.parent/'identity.json');assert identity['passed']
 for name,expected in identity['frozen_RCR06_sources'].items():assert sha(SM/'rcr06'/name)==expected
 assert not (a.public/a.mode/a.movie).exists(),'do not overwrite or repeat an existing run'
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 adapter,metrics,qmap,sam,wb,assets,_=old.load_sources(a.workspace);assert assets==identity['source_assets']
 _,a.baseline=historic(a.movie,a.historical2,a.historical3)
 old.MOVIES,old.FRAMES=VIDEOS,COUNTS;old.Trace=frozen.RecoveryTrace
 original=adapter.run_video;finite={}
 def check_outputs(*args,**kwargs):
  result=original(*args,**kwargs)
  assert np.isfinite(result['logits']).all()
  memory=[array for frame in result['memory'].values() for array in frame.values()]
  assert all(np.isfinite(array).all() for array in memory)
  finite.update(logit_frames=len(result['logits']),memory_frame_object_arrays=len(memory),memory_elements_checked=sum(x.size for x in memory),all_finite=True)
  return result
 adapter.run_video=check_outputs
 try:old.inference(a,adapter,metrics,qmap,sam,wb,a.baseline/'object1',a.public)
 finally:adapter.run_video=original
 emit(a.public/a.mode/a.movie/'finite-check.json',dict(**finite,method='direct np.isfinite on existing run return arrays; no extra inference',source='frozen RCR06 causal path'))
if __name__=='__main__':main()
