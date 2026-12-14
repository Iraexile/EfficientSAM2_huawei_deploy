"""Publication identity check: recorded dispatch assets vs fixed graphs/bytes.

No model invocation. Shared hardlinks are hashed once per file identity.
"""
from pathlib import Path
import argparse,hashlib,json

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser()
 for name in ('private','root'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();graphs=json.loads((a.root/'evidence/graph-identities.json').read_text())
 plan=json.loads((a.root/'evidence/FROZEN_PLAN.json').read_text())
 mapping=json.loads((a.private/'execution-map.json').read_text()) if (a.private/'execution-map.json').exists() else {}
 interruptions=json.loads((a.private/'interruption-records.json').read_text()) if (a.private/'interruption-records.json').exists() else {}
 expected_jobs={f'balanced_r{r}_s{s}_{arm}' for r,order in enumerate(plan['orders'],1) for s,arm in enumerate(order)}
 expected_jobs.update(mapping.get(video+':'+arm,f'quality_{video}_{arm}') for arm,videos in plan['full_quality_if_gate_pass'].items() for video in videos)
 expected_jobs.update(interruptions)
 reference=json.loads((a.private/'plans/balanced_r1_s0_E-identities.json').read_text())
 shared={x['path']:x for x in reference['inputs_and_models'] if len(Path(x['path']).parts)==2 and x['path'].startswith('models/')}
 seen={};memo={};jobs=[];total=0
 for file in sorted((a.private/'plans').glob('*-identities.json')):
  job=file.name.removesuffix('-identities.json')
  if not job.startswith(('balanced_','quality_')):continue
  record=json.loads(file.read_text());n_graphs=0;n_inputs=0
  for item in record['inputs_and_models']:
   rel=item['path'];assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
   path=a.private/'artifacts/queue'/job/rel;stat=path.stat();key=(stat.st_dev,stat.st_ino if stat.st_ino else str(path.resolve()),stat.st_size,stat.st_mtime_ns)
   if key not in memo:memo[key]=digest(path)
   assert stat.st_size==item['bytes'] and memo[key]==item['sha256'],(job,rel,'actual bytes changed')
   if rel.startswith('models/kvr/'):
    shape=Path(rel).stem;expected=graphs[shape][record['arm']]
    assert expected['sha256']==item['sha256'] and expected['bytes']==item['bytes'],(job,rel,'fixed arm graph mismatch')
    n_graphs+=1
   elif rel.startswith('models/'):
    expected=shared[rel];assert (expected['sha256'],expected['bytes'])==(item['sha256'],item['bytes']),(job,rel,'shared model/position mismatch')
   elif rel.startswith('inputs/'):
    slot=(record['video'],rel);identity=(item['sha256'],item['bytes'])
    if slot in seen:assert seen[slot]==identity,(job,rel,'overlapping video input changed')
    else:seen[slot]=identity
    n_inputs+=1
   else:raise AssertionError((job,rel))
   total+=1
  jobs.append(dict(job=job,arm=record['arm'],video=record['video'],planned_frames=record['frames'],graph_shapes=n_graphs,input_files=n_inputs,passed=True))
 assert {x['job'] for x in jobs}==expected_jobs,'dispatch coverage differs from fixed logical plan and retained interruptions'
 assert all(x['graph_shapes']==10 for x in jobs),'missing fixed shape identities'
 result=dict(passed=True,jobs=jobs,dispatch_file_entries=total,unique_physical_files_hashed=len(memo),unique_video_input_paths=len(seen),
             scope='all formal/full dispatches including preserved incomplete attempt; recorded raw bytes checked, immutable arm graph IDs and shared model/position bytes fixed, overlapping inputs equal; controls have separate A0 graph evidence',
             limits='host dispatch/source bytes, not an attestation of protected installed system Lite binary')
 (a.root/'evidence/dispatch-asset-integrity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
 print('DISPATCH_ASSET_IDENTITY_PASS',len(jobs),total,'entries',len(memo),'unique files')
if __name__=='__main__':main()
