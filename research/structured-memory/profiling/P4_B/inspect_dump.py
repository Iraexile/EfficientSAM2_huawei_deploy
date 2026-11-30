from pathlib import Path
import numpy as np,json,sys
H=Path(__file__).resolve().parent
run=H/'device_results'/sys.argv[1]
for job in run.iterdir():
 if not job.is_dir():continue
 asset=H/'assets'/job.name.removeprefix('c2_')
 if not asset.exists():continue
 ref=np.concatenate([np.fromfile(p,'<f4') for p in sorted(asset.glob('ref_*.bin'))])
 for v in (0,2):
  files=sorted(job.glob(f'gpu_v{v}_*.bin'),key=lambda p:int(p.stem.rsplit('_',1)[1]))
  if not files:continue
  x=np.concatenate([np.fromfile(p,'<f4') for p in files]);n=min(x.size,ref.size)
  d=np.abs(x[:n]-ref[:n]);bad=d>1e-4+1e-4*np.abs(ref[:n]);ids=np.flatnonzero(bad)
  print(job.name,v,'count',x.size,ref.size,'bad',bad.sum(),'first',ids[:10].tolist(),'max',d.max(),'zeros',np.count_nonzero(x==0),flush=True)
  for i in ids[:5]:print(int(i),float(x[i]),float(ref[i]))
