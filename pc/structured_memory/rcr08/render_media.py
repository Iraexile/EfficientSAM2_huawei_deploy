"""Offline native-only, synchronized RCR08 visualization; never runs a model.

The private plan contains explicit cache paths, coverage and provenance labels.
Public output is a sanitized relative-file identity/alignment index, never media.
"""
from pathlib import Path
import argparse, hashlib, json, re, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS=10
TW,IH,CH,FOOT=640,360,72,36
W,H=3*TW,2*(IH+CH)+FOOT
NAMES={'E':'EfficientSAM2 E0','S':'SCMA','Q':'SCMA+Q75','R':'SCMA+Q50-R1'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()

def emit(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')

def jf(row):return 50*(float(row['J'])+float(row['F']))

def overlay(rgb,mask):
 # One-pixel contour only; predictions themselves are never smoothed/modified.
 image=np.asarray(rgb).copy();mask=np.asarray(mask,dtype=bool)
 image[mask]=np.rint(.55*image[mask]+.45*np.array([255,64,64])).astype(np.uint8)
 padded=np.pad(mask,1,constant_values=False)
 inner=mask.copy()
 for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
  inner &= padded[1+dy:1+dy+mask.shape[0],1+dx:1+dx+mask.shape[1]]
 image[mask & ~inner]=[255,255,0]
 return Image.fromarray(image)

def letterbox(image):
 ratio=min(TW/image.width,IH/image.height)
 resized=image.resize((round(image.width*ratio),round(image.height*ratio)),Image.Resampling.BILINEAR)
 canvas=Image.new('RGB',(TW,IH),(18,18,18));canvas.paste(resized,((TW-resized.width)//2,(IH-resized.height)//2))
 return canvas

def load_sources(item):
 result={}
 for arm,source in item['arms'].items():
  if not source.get('cache'):continue
  cache=Path(source['cache']);evaluation=json.loads((cache/'evaluation.json').read_text(encoding='utf8'))
  assert evaluation['video']==item['video'] and evaluation['frames']==source['frames']
  assert sha(cache/'masks.npy')==evaluation['mask_cache_sha256']
  masks=np.load(cache/'masks.npy',mmap_mode='r')
  assert masks.dtype==np.bool_ and len(masks)==evaluation['frames']
  assert [int(r['frame']) for r in evaluation['quality']]==list(range(evaluation['frames']))
  result[arm]=(evaluation,masks)
 return result

def montage(item,f,sources,dataset,font,small):
 video=item['video'];rgbfile=dataset/f'JPEGImages/480p/{video}/{f:05d}.jpg';gtfile=dataset/f'Annotations/480p/{video}/{f:05d}.png'
 with Image.open(rgbfile) as im:rgb=im.convert('RGB')
 with Image.open(gtfile) as im:gt=np.asarray(im)==1
 assert gt.shape==(rgb.height,rgb.width)
 canvas=Image.new('RGB',(W,H),(12,12,12));d=ImageDraw.Draw(canvas)
 alignment=dict(video=video,frame=f,rgb_sha256=sha(rgbfile),gt_sha256=sha(gtfile),object_id=1,shape=list(gt.shape),arms={})
 tiles=[('RGB',rgb,'RGB | object 1','Original frame; GT used offline only'),('GT',overlay(rgb,gt),'GT overlay','GT==1; same threshold/void contract as scoring')]
 for arm in 'ESQR':
  source=item['arms'][arm];available=arm in sources and f<source.get('frames',0)
  title=f'{arm} {NAMES[arm]} | '+source['label']
  if available:
   ev,masks=sources[arm];mask=masks[f];assert mask.shape==gt.shape
   row=ev['quality'][f];assert int(mask.sum())==int(row['mask_pixels']) and int(gt.sum())==int(row['gt_pixels'])
   tile=overlay(rgb,mask);metrics=f'J={100*float(row["J"]):.2f} F={100*float(row["F"]):.2f} J&F={jf(row):.2f}'
   alignment['arms'][arm]=dict(status='native_prediction',source_job=source['job'],frame=f,logits_sha256=row['logits_sha256'],mask_pixels=int(mask.sum()))
  else:
   tile=Image.new('RGB',rgb.size,(30,30,30));metrics=source.get('missing','NOT_RUN')+' | no prediction substituted'
   alignment['arms'][arm]=dict(status=source.get('missing','NOT_RUN'),frame=f)
  tiles.append((arm,tile,title,metrics))
 for index,(arm,tile,title,metrics) in enumerate(tiles):
  x=(index%3)*TW;y=(index//3)*(IH+CH)
  d.rectangle((x,y,x+TW-1,y+IH+CH-1),outline=(85,85,85))
  d.text((x+8,y+4),f'{video} F{f:03d} | {title}',font=small,fill='white')
  d.text((x+8,y+32),metrics,font=font,fill=(255,220,160))
  canvas.paste(letterbox(tile),(x,y+CH))
 boundary=('BEGIN '+video+' | ') if f==0 else (('END '+video+' | ') if f==item['frames']-1 else '')
 d.text((10,H-30),boundary+f'F{f:03d} | F7 intervention: '+('ACTIVE' if f>=7 else 'not yet active')+' | 10 fps OFFLINE playback, not device FPS | native predictions only',font=font,fill='white')
 return canvas,alignment

def validate_video(ffmpeg,file,expected,log):
 command=[str(ffmpeg),'-hide_banner','-i',str(file),'-map','0:v:0','-f','null','-','-progress','pipe:1','-nostats']
 run=subprocess.run(command,capture_output=True,text=True,check=True)
 log.write_text(run.stdout+'\n'+run.stderr,encoding='utf8')
 counts=re.findall(r'^frame=(\d+)$',run.stdout,re.M)
 assert counts and int(counts[-1])==expected,(file,counts,expected)
 assert 'Video: h264' in run.stderr and 'yuv420p' in run.stderr and f'{W}x{H}' in run.stderr and '10 fps' in run.stderr,run.stderr
 return dict(frame_count=int(counts[-1]),resolution=[W,H],fps=FPS,codec='H.264',pixel_format='yuv420p',full_decode_passed=True)

def selections(item,sources):
 n=item['frames'];selected={7:['fixed intervention F7']}
 if 'S' in sources:
  ev=sources['S'][0];ids=list(range(7,min(n,ev['frames'])))
  mid=float(np.median([jf(ev['quality'][i]) for i in ids]))
  normal=min(ids,key=lambda i:(abs(jf(ev['quality'][i])-mid),i))
  selected.setdefault(normal,[]).append('S active J&F closest to median; earliest tie; ordinary frame')
 else:selected.setdefault(min(n-1,max(8,n//2)),[]).append('fixed midpoint; no quality-conditioned choice')
 for arm,(ev,_) in sources.items():
  ids=range(7,min(n,ev['frames']))
  if not ids:continue
  f=min(ids,key=lambda i:jf(ev['quality'][i]));selected.setdefault(f,[]).append(arm+' minimum active-frame absolute J&F')
 for ref,target in (('S','R'),('Q','R'),('E','S'),('S','Q')):
  if ref not in sources or target not in sources:continue
  a,b=sources[ref][0],sources[target][0];ids=range(7,min(n,a['frames'],b['frames']))
  if not ids:continue
  f=min(ids,key=lambda i:jf(b['quality'][i])-jf(a['quality'][i]));selected.setdefault(f,[]).append(target+' worst active delta vs '+ref)
 return [dict(video=item['video'],frame=f,reasons=reasons) for f,reasons in sorted(selected.items()) if f<n]

def main():
 p=argparse.ArgumentParser()
 for name in ('plan','dataset','ffmpeg','font','out','public-index'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();plan=json.loads(a.plan.read_text(encoding='utf8'));a.out.mkdir(parents=True,exist_ok=True)
 assert not (a.out/'index-private.json').exists(),'preserve completed render, do not overwrite'
 font=ImageFont.truetype(str(a.font),21);small=ImageFont.truetype(str(a.font),17)
 source_identity=json.loads((Path(__file__).resolve().parent.parent/'rcr07/evidence/identity.json').read_text(encoding='utf8'))['dataset']
 indices=[];all_alignments=[];selected=[];thumbs=[];keyframe_files=[]
 for item in plan['videos']:
  video=item['video'];sources=load_sources(item);file=a.out/(video+'.mp4')
  assert not file.exists(),file
  command=[str(a.ffmpeg),'-hide_banner','-loglevel','warning','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(file)]
  choices=selections(item,sources) if video in ('dog','soapbox','kite-surf') else [];choice_ids={x['frame'] for x in choices}
  with (a.out/(video+'-encode.log')).open('wb') as log:
   proc=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log)
   try:
    for f in range(item['frames']):
     canvas,aligned=montage(item,f,sources,a.dataset,font,small)
     assert aligned['rgb_sha256']==source_identity[video]['jpeg'][f'{f:05d}.jpg'] and aligned['gt_sha256']==source_identity[video]['gt'][f'{f:05d}.png'],'RGB/GT identity changed'
     proc.stdin.write(canvas.tobytes());all_alignments.append(aligned)
     if f in choice_ids:
      thumb=canvas.resize((960,450),Image.Resampling.LANCZOS);thumbs.append((video,f,thumb))
      png=a.out/f'keyframe_{video}_F{f:03d}.png';canvas.save(png)
      keyframe_files.append(dict(file=png.name,sha256=sha(png),bytes=png.stat().st_size,resolution=[W,H],kind='PNG full-size six-panel keyframe',video=video,frame=f,reasons=next(c['reasons'] for c in choices if c['frame']==f)))
    proc.stdin.close();assert proc.wait()==0
   except BaseException:
    proc.kill();proc.wait();raise
  meta=validate_video(a.ffmpeg,file,item['frames'],a.out/(video+'-decode.log'))
  indices.append(dict(file=file.name,sha256=sha(file),bytes=file.stat().st_size,video=video,**meta,coverage={arm:{k:v for k,v in src.items() if k!='cache'} for arm,src in item['arms'].items()}))
  selected+=choices;print('RENDERED',video,item['frames'],flush=True)
 concat=a.out/'concat.txt';concat.write_text(''.join("file '"+x['file']+"'\n" for x in indices),encoding='utf8',newline='\n')
 combined=a.out/'RCR08_native_comparison.mp4'
 subprocess.run([str(a.ffmpeg),'-hide_banner','-loglevel','warning','-f','concat','-safe','1','-i',str(concat),'-c','copy','-movflags','+faststart',str(combined)],check=True)
 meta=validate_video(a.ffmpeg,combined,sum(x['frame_count'] for x in indices),a.out/'combined-decode.log')
 segments=[];cursor=0
 for item in indices:
  segments.append(dict(video=item['video'],output_start_frame=cursor,frames=item['frame_count'],source_frames=[0,item['frame_count']-1],start_seconds=cursor/FPS))
  cursor+=item['frame_count']
 indices.append(dict(file=combined.name,sha256=sha(combined),bytes=combined.stat().st_size,video='concatenated; explicit BEGIN/END labels, video names/frame IDs always visible',segments=segments,**meta))
 # Full-width source montages are reduced equally, never selectively cropped.
 cols=2;rows=(len(thumbs)+cols-1)//cols;cw,hh=960,490
 sheet=Image.new('RGB',(cols*cw,rows*hh),(20,20,20));draw=ImageDraw.Draw(sheet)
 for i,(video,f,thumb) in enumerate(thumbs):
  x=(i%cols)*cw;y=(i//cols)*hh;sheet.paste(thumb,(x,y))
  reason=next(c['reasons'] for c in selected if c['video']==video and c['frame']==f)
  caption='; '.join(reason)
  # Full untruncated selection reasons are retained in the JSON index.
  draw.text((x+6,y+452),f'{video} F{f:03d}: '+caption[:95],font=small,fill='white')
 png=a.out/'RCR08_keyframes.png';sheet.save(png)
 indices.append(dict(file=png.name,sha256=sha(png),bytes=png.stat().st_size,resolution=list(sheet.size),kind='PNG contact sheet',selections=selected))
 indices+=keyframe_files
 emit(a.out/'alignment-private.json',all_alignments)
 # All records below are scalar relative identities, with no source pixels or
 # private paths. Independent readers can audit the synchronized frame mapping.
 aligned_public=a.public_index.parent/'visualization-alignment.json'
 emit(aligned_public,all_alignments)
 public=dict(scope=plan['scope'],offline_only=True,playback_fps_not_device_fps=FPS,layout='RGB | GT | E / S | Q | R',object_id=1,
             evaluation='native FP32 logits -> bilinear align_corners=False to original GT size -> >0; GT==1; presentation overlay only',
             color='mask RGB(255,64,64) opacity .45; one-pixel yellow inner contour; no smoothing',
             alignment=dict(frames_checked=len(all_alignments),index_file=aligned_public.name,index_sha256=sha(aligned_public),per_frame_rgb_gt_and_native_logit_hashes=True,mask_shape_and_pixels_checked=True,RGB_GT_match_frozen_RCR07=True),
             ffmpeg_sha256=sha(a.ffmpeg),outputs=indices,source_plan_sha256=sha(a.plan),private_media_not_uploaded=True)
 emit(a.public_index,public)
 emit(a.out/'index-private.json',dict(**public,absolute_paths=[str((a.out/x['file']).resolve()) for x in indices]))
 print('MEDIA_COMPLETE',len(all_alignments),'frames',flush=True)
if __name__=='__main__':main()
