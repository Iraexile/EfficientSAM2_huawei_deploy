"""Archive only native scalar text/CSV identities; no private tensors/media."""
from pathlib import Path
import argparse,hashlib,json,re,shutil

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8',newline='\n')

def main():
 p=argparse.ArgumentParser()
 for name in ('private','root'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();out=a.root/'evidence/raw';out.mkdir(parents=True,exist_ok=True);index=[]
 interruptions=json.loads((a.private/'interruption-records.json').read_text()) if (a.private/'interruption-records.json').exists() else {}
 for launch in sorted((a.private/'plans').glob('*-launch.json')):
  state=json.loads(launch.read_text());job=state['job'];raw=a.private/'results/raw'/job
  partial=job in interruptions
  assert state['status']=='complete' or (partial and interruptions[job]['status']=='TECHNICAL_INCOMPLETE'),(job,state['status'])
  target=out/job;target.mkdir(exist_ok=True)
  identities=json.loads((a.private/'plans'/(job+'-identities.json')).read_text())
  emit(target/'input-model-identities.json',identities)
  public_state={k:v for k,v in state.items() if k not in ('private_path','device_serial')}
  emit(target/'launch.json',public_state)
  if partial:emit(target/'technical-interruption.json',interruptions[job])
  for name in ('samples.csv','video_report.txt','probe.txt'):
   source=raw/name;data=source.read_bytes();text=data.decode('utf8')
   assert not re.search(r'(?i)(C:[/\\]Users[/\\]|gh[pousr]_[A-Za-z0-9]|github_pat_|Authorization:|Bearer )',text),source
   shutil.copyfile(source,target/name)
   index.append(dict(job=job,path=(target/name).relative_to(a.root).as_posix(),bytes=len(data),sha256=sha(source),status='TECHNICAL_INCOMPLETE; original partial excluded from accepted cohorts' if partial else 'raw original bytes, no sanitization required'))
  for end in ('start','end'):
   source=a.private/'plans'/(job+f'-host-{end}-load.txt')
   if source.exists():
    # Original proc/loadavg has a transient PID; preserve its raw bytes as environment evidence.
    shutil.copyfile(source,target/(end+'-load.txt'))
 emit(a.root/'evidence/raw-index.json',dict(items=index,scope='only native scalar reports/timings/launch/load/hash identities; weights/tensors/media excluded'))
 print('RAW_ARCHIVED',len(index))
if __name__=='__main__':main()
