"""Independent structured output, exit-status and device log verifier."""
import argparse,csv,json,re,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def write(path,rows):
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args();rows=[];alloc=[]
 manifest=list(csv.DictReader((HERE/'case_manifest.csv').open()));assert len(manifest)==76
 for case in manifest:
  name=case['case'];actual=a.results/(name+'.gpu');expected=HERE/'cases'/(name+'.expected');log=a.results/name/'fine-probe.txt'
  assert actual.exists() and log.exists(),name
  text=log.read_text();assert 'APP_CASM_EXIT=0' in text and 'CASE_GPU_COMPLETED' in text and 'DEVICE name=Maleoon 920' in text,name
  if case['layout']=='B_union':assert 'PUBLICATION_AFTER_FENCE' in text
  aa=actual.read_bytes();bb=expected.read_bytes();assert aa==bb,name
  offset=0
  for l in range(4):
   n=int(np.frombuffer(aa,dtype='<u4',count=1,offset=offset)[0]);offset+=4
   feature=np.frombuffer(aa,dtype='<f4',count=n*64,offset=offset);offset+=n*64*4
   ids=np.frombuffer(aa,dtype='<u4',count=n,offset=offset);offset+=n*4
   pos=np.frombuffer(aa,dtype='<f4',count=n*64,offset=offset);offset+=n*64*4
   assert len(np.unique(ids))==n and np.all(ids<4096) and np.all(ids[:-1]<ids[1:])
   assert np.isfinite(feature).all() and np.isfinite(pos).all()
   rows.append(dict(case=name,policy=case['policy'],prediction=case['prediction'],memory_frame=case['memory_frame'],layout=case['layout'],variant=case['variant'],layer=l,tokens=n,feature_elements=n*64,position_elements=n*64,id_mismatches=0,feature_bit_mismatches=0,position_bit_mismatches=0,status='EMPTY_SELECTION_NOOP' if not n else 'PASS_BITWISE',output_sha256=hashlib.file_digest(actual.open('rb'),'sha256').hexdigest()))
  assert offset==len(aa)
  for i,m in enumerate(re.finditer(r'BUFFER logical=(\d+) allocation_request=(\d+) binding_alignment=(\d+) type=(\d+) flags=(\d+)',text)):
   alloc.append(dict(case=name,event=i,logical_bytes=int(m[1]),allocation_request_bytes=int(m[2]),binding_alignment=int(m[3]),memory_type=int(m[4]),flags=int(m[5]),scope='allocation_event_not_peak'))
 write(a.results/'layer_comparison.csv',rows);write(a.results/'allocation_requests.csv',alloc)
 result=dict(cases=76,case_pass=76,layers=len(rows),nonempty_layers=sum(r['tokens']>0 for r in rows),empty_noop_layers=sum(r['tokens']==0 for r in rows),feature_elements=sum(r['feature_elements'] for r in rows),position_elements=sum(r['position_elements'] for r in rows),token_ids=sum(r['tokens'] for r in rows),bit_mismatches=0,scope='isolated_memory_case_replay_not_lifecycle_not_model',performance_samples=0)
 (a.results/'structured_verification.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
