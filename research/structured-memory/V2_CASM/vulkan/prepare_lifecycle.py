"""Prepare only fresh SM3-C input assets, not historical performance samples."""
from pathlib import Path
import numpy as np,json,hashlib
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent;out=HERE/'lifecycle_inputs';out.mkdir(exist_ok=True)
positions=np.load(PARENT/'sm3b_results/canonical_positions.npz');assets={}
for policy in ('topk','mtp'):
 root=PARENT/f'sm3c_results/{policy}_baseline_strict'
 with (out/f'{policy}.bin').open('wb') as f:
  f.write(positions['spatial'].astype('<f4').tobytes());f.write(positions['temporal'].astype('<f4').tobytes())
  for frame in range(17):
   p=root/f'memory_f{frame+1:03d}.npz';d=np.load(p);frames=[0]+list(range(max(1,frame-5),frame+1));j=frames.index(frame)
   f.write(d['memory'][j*4096:(j+1)*4096,0].astype('<f4').tobytes());assets[str(p)]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
  for frame in range(1,17):
   p=root/f'mask_g{frame+1:03d}.npz';f.write(np.load(p)['masks'].astype(np.uint8).tobytes());assets[str(p)]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
(out/'assets.json').write_text(json.dumps(assets,indent=2))
for name in ('compact','gather','position'):
 text=(HERE/f'shaders/{name}.comp').read_text()
 if name in ('compact','gather'):
  # Each operation gets immutable metadata in the same per-frame upload.
  text=text.replace('void main(){if','void main(){uint h=p.index_base_words-24u;if')
  import re
  text=re.sub(r'idx\[(\d+)\]',lambda m:'idx[h+'+m[1]+']',text)
 if name=='gather':
  text=text.replace('outdata[i]','outdata[p.dst_base_words+i]').replace('outdata[p.count*64u+r]','outdata[p.dst_base_words+p.count*64u+r]')
  text=text.replace('i>=outdata.length()','p.dst_base_words+i>=outdata.length()').replace('p.count*64u+r<outdata.length()','p.dst_base_words+p.count*64u+r<outdata.length()')
 if name=='position':
  text=text.replace('outdata[p.count*64u+r]','outdata[p.dst_base_words+p.count*64u+r]').replace('outdata[p.count*65u+i]','outdata[p.dst_base_words+p.count*65u+i]')
  text=text.replace('p.count*64u+r>=outdata.length()','p.dst_base_words+p.count*64u+r>=outdata.length()').replace('p.count*65u+i>=outdata.length()','p.dst_base_words+p.count*65u+i>=outdata.length()')
 (HERE/f'shaders/life_{name}.comp').write_text(text)
print('Prepared lifecycle inputs and shaders; frame0..16, predictions1..17')
