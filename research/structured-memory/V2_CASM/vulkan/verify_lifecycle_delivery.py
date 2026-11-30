"""Independent schedule/accounting checks. GPU bitwise oracle lives in Native replay.
Does not reinterpret a process exit as proof of feature equality.
"""
from pathlib import Path
import argparse,csv,json,hashlib
H=Path(__file__).resolve().parent
def rows(p):return list(csv.DictReader(p.open()))
def verify_correct(root):
 assert (root/'SUITE_COMPLETE.txt').exists();count=0
 for job in sorted(p for p in root.iterdir() if p.is_dir()):
  log=(job/'fine-probe.txt').read_text();assert 'APP_CASM_EXIT=0' in log
  sample=rows(job/'fine_samples.csv');assert len(sample)==1 and int(sample[0]['checks'])==392
  b=int(sample[0]['baseline']);events=rows(job/'fine_lifecycle.csv');ops=rows(job/'fine_operators.csv')
  assert [int(r['frame']) for r in events if r['event']=='WRITE']==list(range(17))
  assert [int(r['frame']) for r in events if r['event'].startswith('MASK_FREEZE_AT_')]==list(range(1,17))
  assert all(int(r['event'].split('_')[-1])==int(r['frame'])+1 for r in events if r['event'].startswith('MASK_FREEZE_AT_'))
  assert [int(r['frame']) for r in events if r['event']=='RETIRE']==(list(range(1,11)) if b else [])
  published=[int(r['frame']) for r in events if r['event']=='PUBLISH_AFTER_FENCE'];assert published==(list(range(1,16)) if b>=2 else [])
  for shader in ('1','2'):assert len([r for r in ops if r['shader']==shader])==392
  assert len([r for r in ops if r['shader']=='0'])==(15 if b>=2 else 0)
  for t in range(1,18):
   actual={(int(r['frame']),int(r['layer'])) for r in ops if r['shader']=='1' and int(r['prediction'])==t};expected={(f,l) for f in [0]+list(range(max(1,t-6),t)) for l in range(4)};assert actual==expected
  count+=392
 assert len(list(root.glob('*/fine_samples.csv')))==16
 return dict(jobs=16,validated_reads=count,frame_range='write0..16 / prediction1..17',status='PASS')
def verify_profile(root):
 assert (root/'SUITE_COMPLETE.txt').exists();total=0
 for job in root.iterdir():
  if not job.is_dir() or not job.name.endswith('_profile'):continue
  assert 'APP_CASM_EXIT=0' in (job/'fine-probe.txt').read_text();r=rows(job/'fine_samples.csv');assert len(r)==180
  for b in range(3):
   s=[x for x in r if int(x['baseline'])==b];assert len(s)==60
   for rnd in range(6):assert len([x for x in s if int(x['round'])==rnd])==10
  orders=set()
  for rnd in range(6):
   expected=None
   for repeat in range(10):
    ordered=sorted((x for x in r if int(x['round'])==rnd and int(x['repeat'])==repeat),key=lambda x:int(x['slot']))
    order=tuple(int(x['baseline']) for x in ordered);assert sorted(order)==[0,1,2]
    if expected is None:expected=order
    assert order==expected
   orders.add(expected)
  assert len(orders)==6
  actual={(int(x['round']),int(x['repeat']),int(x['slot'])) for x in r};assert len(actual)==180
  total+=len(r)
 assert total==360
 return dict(samples=total,per_configuration_per_policy=60,status='PASS')
def main():
 p=argparse.ArgumentParser();p.add_argument('--correct',type=Path);p.add_argument('--profile',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result={}
 if a.correct:result['correctness']=verify_correct(a.correct)
 if a.profile:result['profile']=verify_profile(a.profile)
 a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
