"""Native raw prediction evaluation and feedback parsing, no model invocation."""
from pathlib import Path
from statistics import mean,median,stdev
import csv,hashlib,json,re,sys
import numpy as np
import torch
from PIL import Image

def emit(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def read(path):
 with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stats(values):
 x=np.asarray(values,dtype=np.float64)
 return dict(n=len(x),mean=float(x.mean()),p50=float(np.quantile(x,.5)),p90=float(np.quantile(x,.9)),min=float(x.min()),max=float(x.max()))
def interval(values):
 n=len(values);t={3:4.302652729911275,4:3.182446305284263}[n];m=mean(values);r=t*stdev(values)/(n**.5)
 return [m-r,m+r]
def streak(flags):
 best=running=0
 for flag in flags:running=running+1 if flag else 0;best=max(best,running)
 return best
def jf(row):return 50*(float(row['J'])+float(row['F']))
def quality(rows,active=False):
 indices=range(7,len(rows)) if active else range(1,len(rows)-1)
 j=100*mean(float(rows[i]['J']) for i in indices);f=100*mean(float(rows[i]['F']) for i in indices)
 return dict(J=j,F=f,JF=(j+f)/2)
def pair_quality(reference,target):
 assert len(reference)==len(target)
 deltas=[jf(t)-jf(r) for r,t in zip(reference,target)]
 empty=[i for i,(r,t) in enumerate(zip(reference,target)) if int(t['gt_pixels'])>0 and int(t['mask_pixels'])==0 and int(r['mask_pixels'])>0]
 new_empty_streak=streak(i in empty for i in range(len(deltas)));severe_streak=streak(x<=-10 for x in deltas)
 delta=quality(target)['JF']-quality(reference)['JF'];worst=min(range(7,len(deltas)),key=deltas.__getitem__)
 return dict(primary_delta_pp=delta,active_delta_pp=quality(target,True)['JF']-quality(reference,True)['JF'],worst_frame=worst,worst_delta_pp=deltas[worst],new_empty=empty,new_empty_streak=new_empty_streak,severe_streak=severe_streak,
             quality_pass=delta>=-1 and new_empty_streak<2 and severe_streak<5,
             empty_nonempty_gt=[i for i,t in enumerate(target) if int(t['gt_pixels'])>0 and int(t['mask_pixels'])==0])
def parse_report(path):
 states={};ids={};environment=[]
 for line in path.read_text(encoding='utf8').splitlines():
  if line.startswith('STATE '):
   m=re.fullmatch(r'STATE F(\d+) bank_fnv64=(\d+) ptr_fnv64=(\d+)',line);assert m,line
   states[int(m[1])]=dict(bank=m[2],pointer=m[3])
  elif line.startswith('FIFO_IDS '):
   items=line.split();f=int(items[1][1:]);layer=int(items[2].split('=')[1]);values=list(map(int,items[3:]))
   assert len(values)==204 and all(0<=v<4096 for v in values) and all(x<y for x,y in zip(values,values[1:]))
   ids[f,layer]=values
  elif line.startswith(('PROCESS ','CPU_FREQ ','TEMP ','BACKEND ')):environment.append(line)
 return states,ids,environment
def evaluate(raw,video,frames,dataset,evaluator,cache):
 assert 'KVR02_VIDEO_EXIT=0' in (raw/'probe.txt').read_text(encoding='utf8')
 timings=read(raw/'samples.csv');assert [int(r['frame']) for r in timings]==list(range(frames))
 assert all(np.isfinite(float(v)) for r in timings for v in r.values())
 cache.mkdir(parents=True,exist_ok=True)
 if (cache/'evaluation.json').exists():
  saved=json.loads((cache/'evaluation.json').read_text(encoding='utf8'))
  assert saved['frames']==frames and saved['video']==video
  assert all(sha(raw/f'diag_F{f:02d}_mask_logits.bin')==saved['quality'][f]['logits_sha256'] for f in range(frames))
  return saved
 sys.path.insert(0,str(evaluator));sys.path.insert(0,str(evaluator.parent/'davis2017-evaluation-deps'))
 from davis2017.metrics import db_eval_iou,db_eval_boundary
 masks=[];rows=[]
 for f in range(frames):
  file=raw/f'diag_F{f:02d}_mask_logits.bin';blob=file.read_bytes();logits=np.frombuffer(blob,dtype=np.float32).copy();assert len(blob)==4194304 and np.isfinite(logits).all()
  with Image.open(dataset/f'Annotations/480p/{video}/{f:05d}.png') as im:gt=np.asarray(im)==1
  resized=torch.nn.functional.interpolate(torch.from_numpy(logits.reshape(1,1,1024,1024)),size=gt.shape,mode='bilinear',align_corners=False)[0,0].numpy()
  mask=resized>0;masks.append(mask)
  rows.append(dict(frame=f,J=float(db_eval_iou(gt,mask)),F=float(db_eval_boundary(gt,mask)),mask_pixels=int(mask.sum()),gt_pixels=int(gt.sum()),logits_sha256=hashlib.sha256(blob).hexdigest()))
 states,ids,env=parse_report(raw/'video_report.txt')
 assert list(states)==list(range(frames)) and len(ids)==4*(frames-2)
 np.save(cache/'masks.npy',np.stack(masks))
 result=dict(video=video,frames=frames,quality=rows,primary=quality(rows),active=quality(rows,True),timings=timings,states=states,
             literal_fifo=[dict(frame=f,layer=l,ids=values) for (f,l),values in ids.items()],environment=env,mask_cache_sha256=sha(cache/'masks.npy'),evaluation_contract='RCR04 native 1024 FP32 logits, bilinear align_corners=False to original GT dimensions, >0; GT==1; no smoothing')
 emit(cache/'evaluation.json',result);return result
