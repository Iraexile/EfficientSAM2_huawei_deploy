"""One authorized independent native job; never overwrite or silently retry."""
from pathlib import Path
import argparse,hashlib,json,math,os,subprocess,time
HDC=r'D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe'
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8',newline='\n')
def main():
 p=argparse.ArgumentParser()
 for name in ('private','kvr','historical'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--job',required=True);p.add_argument('--arm',choices=('E','S','Q','R'),required=True)
 p.add_argument('--video',default='dog');p.add_argument('--frames',type=int,default=18);p.add_argument('--control',action='store_true');p.add_argument('--probe',action='store_true');a=p.parse_args()
 assert all(c.isalnum() or c in '_-' for c in a.job)
 state=a.private/'plans'/(a.job+'-launch.json');raw=a.private/'results/raw'/a.job
 assert not state.exists() and not raw.exists(),'preserve completed/partial run, never repeat'
 job=a.private/'artifacts/queue'/a.job;job.mkdir(parents=True);state.parent.mkdir(parents=True,exist_ok=True)
 models=a.kvr/'artifacts/bundles/models';bundle=a.kvr/'artifacts/bundles'/a.video
 manifest=json.loads((bundle/'manifest.json').read_text(encoding='utf-8-sig'))
 assert manifest['status']=='PASS' and manifest['sequence']==a.video and a.frames<=manifest['frame_count']
 identities=[]
 def link(source,relative,expected=None):
  assert source.is_file(),source
  h=sha(source)
  if expected:assert expected==h,(source,h,expected)
  dest=job/relative;dest.parent.mkdir(parents=True,exist_ok=True);os.link(source,dest)
  identities.append(dict(path=Path(relative).as_posix(),bytes=source.stat().st_size,sha256=h))
 for item in manifest['files']:
  rel=Path(item['path'])
  if rel.parts[0]=='inputs' and int(rel.parts[1][1:])<a.frames:
   link(bundle/rel,rel,item['sha256'])
 for source in [*models.glob('*.ms'),*models.glob('*.bin')]:link(source,Path('models')/source.name)
 mode={'E':'E','S':'R0','Q':'Q75','R':'Q50R1'}[a.arm]
 for frame in ((7,) if a.frames==8 else range(7,17)):
  shape=f'S{frame:02d}'
  if a.arm=='S':source=models/'kvr/R0/profile'/(shape+'.ms')
  elif a.arm=='Q':source=a.historical/'export/q75'/shape/'model.ms'
  else:source=a.private/'export'/('Rprobe' if a.probe else a.arm)/shape/'model.ms'
  link(source,Path('models/kvr')/mode/'profile'/(shape+'.ms'))
 meta=dict(kind='kvr02_video',threads=4,cache_tag=('rcr08-control-' if a.control else 'rcr08-v1-')+a.video,kvr_mode=mode,kvr_kind='profile',frames=a.frames,write_diagnostics=a.control,shared_cache=True)
 emit(job/'suite.json',meta);(job/'suite.txt').write_text('RCR08 '+a.job,encoding='utf8')
 emit(a.private/'plans'/(a.job+'-identities.json'),dict(arm=a.arm,video=a.video,frames=a.frames,inputs_and_models=identities,cache_policy='separate immutable arm graph paths; shared same-video readonly input cache'))
 emit(a.private/'active-job.json',dict(job=a.job))
 record=dict(job=a.job,arm=a.arm,video=a.video,frames=a.frames,phase='A0' if a.control else 'formal-or-quality',started_at=time.time(),status='launching')
 emit(state,record)
 # Load/frequency snapshots are observational outside measured native frames.
 env=subprocess.run([HDC,'shell','cat /proc/loadavg'],capture_output=True)
 (a.private/'plans'/(a.job+'-host-start-load.txt')).write_bytes(env.stdout+env.stderr)
 run=subprocess.run([HDC,'shell','aa force-stop com.example.efficientsam2; aa start -a Kvr02Ability -b com.example.efficientsam2'],capture_output=True,text=True)
 (a.private/'plans'/(a.job+'-launch.txt')).write_text(run.stdout+run.stderr,encoding='utf8')
 assert 'start ability successfully' in run.stdout,run.stdout+run.stderr
 record['status']='running';emit(state,record);print('NATIVE_STARTED',a.job,flush=True)
 started=time.monotonic();last=-1
 while time.monotonic()-started<600+45*a.frames:
  if (raw/'app_error.txt').exists():
   record['status']='app_error';emit(state,record);raise RuntimeError((raw/'app_error.txt').read_text(encoding='utf8',errors='replace'))
  if (raw/'probe.txt').exists():
   text=(raw/'probe.txt').read_text(encoding='utf8',errors='replace')
   if 'KVR02_VIDEO_EXIT=1' in text:record['status']='native_failure';emit(state,record);raise RuntimeError(text)
   expected=['video_report.txt','samples.csv']+[f'diag_F{f:02d}_mask_logits.bin' for f in range(a.frames)]
   if a.probe:expected += [f'diag_F07_{kind}_l{i}.bin' for kind in ('compact_update','restored_update') for i in range(4)]
   if 'KVR02_VIDEO_EXIT=0' in text and all((raw/n).is_file() and (raw/n).stat().st_size>0 for n in expected):
    assert all((raw/f'diag_F{f:02d}_mask_logits.bin').stat().st_size==4194304 for f in range(a.frames))
    record.update(status='complete',finished_at=time.time());emit(state,record)
    env=subprocess.run([HDC,'shell','cat /proc/loadavg'],capture_output=True);(a.private/'plans'/(a.job+'-host-end-load.txt')).write_bytes(env.stdout+env.stderr)
    print('NATIVE_COMPLETE',a.job,flush=True);return
  count=len(list(raw.glob('*'))) if raw.exists() else 0
  if count!=last:print('UPLOAD_PROGRESS',a.job,count,round(time.monotonic()-started),flush=True);last=count
  time.sleep(5)
 record['status']='timeout_unresolved_do_not_retry';emit(state,record);raise TimeoutError(a.job)
if __name__=='__main__':main()
