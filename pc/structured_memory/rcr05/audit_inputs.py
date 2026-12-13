"""Verify reusable RCR-02 inputs/results and PC environment without model inference."""
from pathlib import Path
import argparse,csv,hashlib,importlib.util,json,sys
import numpy as np
from PIL import Image
import torch
HERE=Path(__file__).resolve().parent

def source(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--historical-private',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 old=source('rcr02_runner',HERE.parent/'rcr02/run.py')
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 adapter,metrics,qmap,sam,wb,assets,_=old.load_sources(a.workspace)
 historical=json.loads((HERE.parent/'rcr02/evidence/inputs.json').read_text())
 assert assets==historical['local_asset_hashes'],'source/vendor/checkpoint mismatch'
 observed=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),device_capability=list(torch.cuda.get_device_capability()))
 assert all(observed[k]==historical[k] for k in observed),observed
 assert importlib.util.find_spec('sam2._C') is None,'optional extension changed'
 frozen=json.loads((HERE.parent/'rcr02/evidence/MANIFEST.json').read_text())
 links=[];data={};baselines={}
 for movie,n in [('soapbox',99),('drift-straight',50)]:
  d=historical['dataset'][movie]
  for folder,ext,key in [('JPEGImages','jpg','jpeg'),('Annotations','png','gt')]:
   files=sorted((a.dataset/folder/'480p'/movie).glob('*.'+ext));assert len(files)==n
   assert {f.name:old.sha(f) for f in files}==d[key],(movie,folder)
  view=a.historical_private/'object1';prompt=view/'Annotations/480p'/movie/'00000.png'
  assert old.sha(prompt)==d['object1_prompt_sha256']
  assert [f.name for f in prompt.parent.glob('*.png')]==['00000.png'],'future annotation in predictor view'
  for f in (a.dataset/'JPEGImages/480p'/movie).glob('*.jpg'):assert (view/'JPEGImages/480p'/movie/f.name).samefile(f) or old.sha(view/'JPEGImages/480p'/movie/f.name)==d['jpeg'][f.name]
  for mode in ('p1','q50','q75'):
   for name in ('frames.csv','run.json','selection.jsonl.gz'):
    rel=f'evidence/{mode}/{movie}/{name}';file=HERE.parent/'rcr02'/rel;raw=file.read_bytes();assert hashlib.sha256(raw).hexdigest()==frozen[rel]['sha256']
    links.append(dict(commit='7ec040c59785d986908e8a875473b65256e7f497',path='pc/structured_memory/rcr02/'+rel,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
  path=a.historical_private/'p1'/movie/'masks.npy';masks=np.load(path);assert masks.shape[0]==n and masks.dtype==np.bool_
  with (HERE.parent/f'rcr02/evidence/p1/{movie}/frames.csv').open() as f:rows=list(csv.DictReader(f))
  maximum=0.
  for i,mask in enumerate(masks):
   with Image.open(a.dataset/f'Annotations/480p/{movie}/{i:05d}.png') as im:gt=np.array(im)==1
   assert int(mask.sum())==int(rows[i]['mask_pixels'])
   for field,value in [('J',metrics.db_eval_iou(gt,mask)),('F',metrics.db_eval_boundary(gt,mask))]:maximum=max(maximum,abs(float(value)-float(rows[i][field])))
  assert maximum<1e-10,(movie,maximum)
  ctrl=a.historical_private/'p1'/movie/'control.npz';assert ctrl.is_file()
  baselines[movie]=dict(masks_sha256=old.sha(path),masks_shape=list(masks.shape),control_npz_sha256=old.sha(ctrl),old_frame_metric_max_difference=maximum)
  data[movie]=d
 result=dict(passed=True,source_commit='f90cda717d4eafdda9bf111e836a4f9cdbd51a59',source_assets=assets,environment=observed,tf32=False,dtype='float32',memory_storage='original BF16',optional_cuda_extension=False,dataset=data,reused_baselines=baselines,reused_public_files=links,scope='identity and cached-mask statistics only; no baseline inference')
 old.write_json(a.out/'identity.json',result);print('REUSE_IDENTITY_PASS',list(baselines),observed,flush=True)
if __name__=='__main__':main()
