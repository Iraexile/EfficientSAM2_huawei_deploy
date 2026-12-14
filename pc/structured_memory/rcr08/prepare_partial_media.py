"""If the fixed gate stops C, render only existing clearly labelled prefixes."""
from pathlib import Path
import argparse,json

def main():
 p=argparse.ArgumentParser()
 for name in ('private','root'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();gate=json.loads((a.root/'evidence/GATE_DECISION.json').read_text());assert gate['decision']!='PASS'
 media=[];first={'E':'balanced_r1_s0_E','S':'balanced_r1_s1_S','R':'balanced_r1_s2_R','Q':'balanced_r1_s3_Q'}
 for video in ('dog','drift-straight','soapbox','bike-packing','kite-surf','goat'):
  sources={}
  for arm in 'ESQR':
   if video=='dog':
    job=first[arm];cache=a.private/'analysis-cache'/job
    sources[arm]=dict(cache=str(cache),frames=18,job=job,label='native RCR08 formal r1',provenance='actual frozen balanced formal first round; only F0-F17 shown')
   elif arm in 'SQ':
    job=f'quality_{video}_'+('A' if arm=='S' else 'B')+('_resume1' if video=='soapbox' and arm=='S' else '')
    cache=a.private/'historical-cache'/job;ev=json.loads((cache/'evaluation.json').read_text())
    sources[arm]=dict(cache=str(cache),frames=ev['frames'],job=job,label='RCR04 historical reference',provenance='original native full video, only prefix shown; current task C stopped')
   else:sources[arm]=dict(frames=0,job=None,label='NOT_RUN: C stopped',missing='NOT_RUN')
  media.append(dict(video=video,frames=18,arms=sources))
 plan=dict(scope='PARTIAL: six existing F0-F17 prefixes only; current dog formal and explicit historical S/Q elsewhere; no new full R/E',videos=media)
 (a.private/'media-plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf8',newline='\n')
 print('PARTIAL_MEDIA_PLAN_NO_NEW_INFERENCE')
if __name__=='__main__':main()
