"""Verify existing source/data/controls and masks without rerunning a model."""
from pathlib import Path
import argparse,csv,json,subprocess,sys
import numpy as np
from PIL import Image
import torch
from common import *

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','dataset','historical2','historical3','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 assert not (a.out/'identity.json').exists(),'do not repeat completed identity audit'
 frozen=source('rcr07_frozen_quality',SM/'rcr06/run_quality.py');old=frozen.old
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 adapter,metrics,qmap,sam,wb,assets,_=old.load_sources(a.workspace)
 inputs2,inputs3=load(SM/'rcr02/evidence/inputs.json'),load(SM/'rcr03/evidence/inputs.json')
 assert inputs2['local_asset_hashes']==inputs3['local_asset_hashes']==assets
 environment=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),device_capability=list(torch.cuda.get_device_capability()))
 assert all(inputs2[k]==inputs3[k]==environment[k] for k in environment)
 assert __import__('importlib').util.find_spec('sam2._C') is None
 assert sha(SM/'rcr06/evidence/MANIFEST.json')=='c8b7ef1c1664cfdd43ec03b5e77e16cfca380c2a7eb185958222e91ddad35286'
 indices={};links=[]
 def reuse(folder,relative):
  file=SM/folder/relative
  expected=load(SM/folder/'evidence/MANIFEST.json')[relative]
  assert file.stat().st_size==expected['bytes'] and sha(file)==expected['sha256'],file
  key=(folder,relative)
  if key not in indices:
   indices[key]=True;links.append(dict(commit=COMMITS[folder],path='pc/structured_memory/'+folder+'/'+relative,**expected))
 for folder in ('rcr02','rcr03'):
  raw=subprocess.check_output(['git','show',COMMITS[folder]+':pc/structured_memory/'+folder+'/evidence/MANIFEST.json'],cwd=HERE.parents[2])
  assert raw==(SM/folder/'evidence/MANIFEST.json').read_bytes()
 for rel in ('reconstruction.py','run_quality.py','performance.py','verify_geometry.py','PROTOCOL.md','evidence/identity.json','evidence/controls.json','evidence/geometry-controls.json','evidence/ma-controls.json','evidence/ma-inputs.json','evidence/timing.csv','evidence/timing-summary.json','evidence/stage-B-soapbox.json','evidence/stage-B-drift-straight.json'):
  reuse('rcr06',rel)
 assert load(SM/'rcr06/evidence/controls.json')['passed'] and load(SM/'rcr06/evidence/geometry-controls.json')['passed']
 assert all(c['passed'] for c in load(SM/'rcr06/evidence/ma-controls.json'))
 data={};baselines={}
 for movie,n in zip(VIDEOS,COUNTS):
  root,private=historic(movie,a.historical2,a.historical3);folder=root.parent.name
  expected=(inputs3 if folder=='rcr03' else inputs2)['dataset'][movie]
  for sub,ext,key in [('JPEGImages','jpg','jpeg'),('Annotations','png','gt')]:
   files=sorted((a.dataset/sub/'480p'/movie).glob('*.'+ext));assert len(files)==n
   assert {f.name:sha(f) for f in files}==expected[key],(movie,key)
  view=private/'object1';prompt=view/'Annotations/480p'/movie/'00000.png'
  assert sha(prompt)==expected['object1_prompt_sha256'] and sorted(f.name for f in prompt.parent.glob('*.png'))==['00000.png']
  assert {f.name:sha(f) for f in (view/'JPEGImages/480p'/movie).glob('*.jpg')}==expected['jpeg']
  for mode in ('p1','q75'):
   for name in ('frames.csv','selection.jsonl.gz','run.json','self_shapes.csv'):reuse(folder,f'evidence/{mode}/{movie}/{name}')
  if movie in ('dog','drift-straight','soapbox'):
   for name in ('frames.csv','selection.jsonl.gz','run.json'):reuse('rcr02',f'evidence/q50/{movie}/{name}')
  masks_path=private/'p1'/movie/'masks.npy';masks=np.load(masks_path);assert masks.shape[0]==n and masks.dtype==np.bool_
  maximum=None
  if movie in ('soapbox','drift-straight'):
   assert sha(masks_path)==load(SM/'rcr06/evidence/identity.json')['reused_baselines'][movie]['masks_sha256']
  else:
   with (root/'p1'/movie/'frames.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
   maximum=0.
   for i,mask in enumerate(masks):
    with Image.open(a.dataset/f'Annotations/480p/{movie}/{i:05d}.png') as im:gt=np.asarray(im)==1
    assert int(mask.sum())==int(rows[i]['mask_pixels'])
    for key,value in [('J',metrics.db_eval_iou(gt,mask)),('F',metrics.db_eval_boundary(gt,mask))]:maximum=max(maximum,abs(float(value)-float(rows[i][key])))
   assert maximum<1e-10
  data[movie]=expected;baselines[movie]=dict(frames=n,masks_sha256=sha(masks_path),baseline_root=folder,private_cache_recheck='frozen RCR06 mask hash' if maximum is None else 'cached prediction reevaluation only',metric_max_difference=maximum)
 for mode,movie in [('R1','soapbox'),('R1','drift-straight'),('R2','soapbox')]:
  for name in ('frames.csv','run.json','selection.jsonl.gz','self_shapes.csv'):reuse('rcr06',f'evidence/quality/{mode}/{movie}/{name}')
 for folder,rel in [('rcr02','evidence/controls.json'),('rcr03','evidence/controls.json'),('rcr03','evidence/six-video.json')]:reuse(folder,rel)
 assert all(x['passed'] for folder in ('rcr02','rcr03') for x in load(SM/folder/'evidence/controls.json'))
 sources={name:sha(SM/'rcr06'/name) for name in ('reconstruction.py','run_quality.py','performance.py')}
 emit(a.out/'identity.json',dict(passed=True,parent_commit=COMMITS['rcr06'],source_assets=assets,frozen_RCR06_sources=sources,environment=environment,tf32=False,memory_storage='original BF16',dtype='float32',optional_cuda_extension=False,dataset=data,baselines=baselines,reused_files=links,
      controls_reused=True,no_new_model_control_runs=True,scope='source/data/old evidence integrity and cached masks, no baseline inference'))
 print('IDENTITY_PASS',list(data),'reused files',len(links),flush=True)
if __name__=='__main__':main()
