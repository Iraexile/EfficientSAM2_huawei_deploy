"""Recover exact RCR04 native masks for reuse/rendering; no old inference or rescore."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from PIL import Image
from native_evidence import *
HERE=Path(__file__).resolve().parent
VIDEOS={'dog':60,'drift-straight':50,'soapbox':99,'bike-packing':69,'kite-surf':50,'goat':90}
def main():
 p=argparse.ArgumentParser()
 for name in ('private','historical','dataset','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1)
 old=HERE.parent/'rcr04';manifest=json.loads((old/'evidence/MANIFEST.json').read_text(encoding='utf8'))
 identity=json.loads((HERE.parent/'rcr07/evidence/identity.json').read_text(encoding='utf8'))
 result=[]
 for video,frames in VIDEOS.items():
  # Actual JPEG and GT identity, no future GT enters inference.
  expected=identity['dataset'][video]
  for folder,ext,key in [('JPEGImages','jpg','jpeg'),('Annotations','png','gt')]:
   assert {f.name:sha(f) for f in (a.dataset/folder/'480p'/video).glob('*.'+ext)}==expected[key]
  source=old/f'evidence/full-quality/{video}-frame-quality.csv';rel=source.relative_to(old).as_posix()
  assert sha(source)==manifest[rel]['sha256']
  allrows=read(source)
  for arm,label in [('S','A'),('Q','B')]:
   job='quality_'+video+'_'+label
   if video=='soapbox' and arm=='S':job='quality_soapbox_A_resume1'
   raw=a.historical/'results/raw'/job;cache=a.private/'historical-cache'/job
   assert 'KVR02_VIDEO_EXIT=0' in (raw/'probe.txt').read_text(encoding='utf8')
   rows=[r for r in allrows if r['arm']==label];assert len(rows)==frames
   if (cache/'evaluation.json').exists():
    saved=json.loads((cache/'evaluation.json').read_text(encoding='utf8'));assert saved['frames']==frames
    result.append(dict(video=video,arm=arm,job=job,frames=frames,status='existing derived cache verified',mask_cache_sha256=sha(cache/'masks.npy'),source_commit='5cc17bbae26ede2259d5deb620e86b113a910d73'));continue
   masks=[];quality_rows=[]
   for f,row in enumerate(rows):
    assert int(row['frame'])==f
    file=raw/f'diag_F{f:02d}_mask_logits.bin';assert file.stat().st_size==4194304 and sha(file)==row['mask_sha256']
    values=np.fromfile(file,dtype=np.float32);assert np.isfinite(values).all()
    with Image.open(a.dataset/f'Annotations/480p/{video}/{f:05d}.png') as im:gt=np.asarray(im)==1
    logits=torch.nn.functional.interpolate(torch.from_numpy(values.reshape(1,1,1024,1024)),size=gt.shape,mode='bilinear',align_corners=False)[0,0].numpy()
    mask=logits>0;assert int(mask.sum())==int(row['mask_pixels']) and int(gt.sum())==int(row['gt_pixels'])
    masks.append(mask);quality_rows.append(dict(frame=f,J=float(row['J']),F=float(row['F']),mask_pixels=int(row['mask_pixels']),gt_pixels=int(row['gt_pixels']),logits_sha256=row['mask_sha256']))
   cache.mkdir(parents=True,exist_ok=True);np.save(cache/'masks.npy',np.stack(masks));states,ids,env=parse_report(raw/'video_report.txt')
   saved=dict(video=video,frames=frames,quality=quality_rows,primary=quality(quality_rows),active=quality(quality_rows,True),timings=read(raw/'samples.csv'),states=states,literal_fifo=[dict(frame=f,layer=l,ids=v) for (f,l),v in ids.items()],environment=env,mask_cache_sha256=sha(cache/'masks.npy'),evaluation_contract='frozen RCR04 scores directly reused; native logits hash verified; exact original inverse resize and >0 mask pixel counts verified')
   emit(cache/'evaluation.json',saved)
   result.append(dict(video=video,arm=arm,job=job,frames=frames,status='recovered original native predictions',mask_cache_sha256=sha(cache/'masks.npy'),source_csv_sha256=sha(source),source_commit='5cc17bbae26ede2259d5deb620e86b113a910d73'))
   print('HISTORICAL_MASKS_RECOVERED',video,arm,frames,flush=True)
 emit(a.out/'historical-prediction-index.json',dict(passed=True,items=result,frames_total=836,new_inference_runs=0,old_metrics_recomputed=False,strict_current_runtime_reuse_requires_formal_prefix_check=True,mask_cache_scope='private derived booleans; not published'))
if __name__=='__main__':main()
