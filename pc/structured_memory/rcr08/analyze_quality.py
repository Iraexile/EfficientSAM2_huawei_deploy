"""Full native causal quality from preserved logits, with explicit history reuse."""
from pathlib import Path
from statistics import mean
import argparse,json
import torch
from native_evidence import *

COUNTS={'dog':60,'drift-straight':50,'soapbox':99,'bike-packing':69,'kite-surf':50,'goat':90}

def main():
 p=argparse.ArgumentParser()
 for name in ('private','historical','dataset','evaluator','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();gate=json.loads((a.out/'GATE_DECISION.json').read_text());assert gate['decision']=='PASS'
 assert json.loads((a.out/'SQ-historical-prefix-readback.json').read_text())['passed']
 mapping=json.loads((a.private/'execution-map.json').read_text()) if (a.private/'execution-map.json').exists() else {}
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 rows=[];scores=[];pairs=[];timings=[];feedback=[];coverage=[];early=[];media=[]
 for video,n in COUNTS.items():
  evaluations={};sources={};oldpaths={}
  for arm,suffix in (('S','A'),('Q','B')):
   job=f'quality_{video}_{suffix}'+('_resume1' if video=='soapbox' and arm=='S' else '')
   cache=a.private/'historical-cache'/job;ev=json.loads((cache/'evaluation.json').read_text());assert ev['frames']==n
   evaluations[arm]=ev;oldpaths[arm]=a.historical/'results/raw'/job
   sources[arm]=dict(cache=str(cache),frames=n,job=job,label='RCR04 historical; matched',provenance='fixed RCR04 graph/input/host plus exact current dog prefix; runtime binary hash UNKNOWN')
  for arm in 'RE':
   if arm=='E' and video not in ('dog','soapbox','kite-surf'):
    sources[arm]=dict(frames=0,label='DEFERRED',missing='DEFERRED',job=None);continue
   job=mapping.get(video+':'+arm,f'quality_{video}_{arm}');raw=a.private/'results/raw'/job;cache=a.private/'analysis-cache'/job
   ev=evaluate(raw,video,n,a.dataset,a.evaluator,cache);evaluations[arm]=ev
   sources[arm]=dict(cache=str(cache),frames=n,job=job,label='native RCR08',provenance='this task full causal native execution')
   for f in range(7):
    ref=oldpaths['S']/f'diag_F{f:02d}_mask_logits.bin';current=raw/ref.name
    early.append(dict(video=video,arm=arm,frame=f,strict_bytes_equal=ref.read_bytes()==current.read_bytes(),reference_sha256=sha(ref),current_sha256=sha(current)))
  for arm,ev in evaluations.items():
   rows += [dict(video=video,arm=arm,**r) for r in ev['quality']]
   scores.append(dict(video=video,arm=arm,frames=n,source=sources[arm]['label'],**{k:ev['primary'][k] for k in ('J','F','JF')},active_JF=ev['active']['JF'],worst_frame=min(range(7,n),key=lambda f:jf(ev['quality'][f])),min_active_JF=min(jf(r) for r in ev['quality'][7:])))
   coverage.append(dict(video=video,arm=arm,frames=n,job=sources[arm]['job'],source=sources[arm]['label'],status='complete'))
   timings += [dict(video=video,arm=arm,source=sources[arm]['label'],job=sources[arm]['job'],frame=int(r['frame']),**{k:float(v) for k,v in r.items() if k!='frame'}) for r in ev['timings']]
  if 'E' not in evaluations:coverage.append(dict(video=video,arm='E',frames=0,job=None,source='prospective amendment',status='DEFERRED'))
  for source,target in (('S','R'),('Q','R'),('E','S'),('E','Q'),('E','R')):
   if source not in evaluations or target not in evaluations:continue
   x,y=evaluations[source],evaluations[target];comparison=pair_quality(x['quality'],y['quality'])
   pairs.append(dict(video=video,pair=source+'_to_'+target,**comparison))
   a_ids={(r['frame'],r['layer']):r['ids'] for r in x['literal_fifo']};b_ids={(r['frame'],r['layer']):r['ids'] for r in y['literal_fifo']}
   assert a_ids.keys()==b_ids.keys()
   states=lambda ev:{int(f):s for f,s in ev['states'].items()}
   sx,sy=states(x),states(y)
   feedback.append(dict(video=video,pair=source+'_to_'+target,early_state_equal=all(sx[f]==sy[f] for f in range(7)),early_fifo_equal=all(a_ids[k]==b_ids[k] for k in a_ids if k[0]<7),
                        active_bank_changed_frames=[f for f in range(7,n) if sx[f]['bank']!=sy[f]['bank']],active_pointer_changed_frames=[f for f in range(7,n) if sx[f]['pointer']!=sy[f]['pointer']],
                        active_fifo_changed_layer_frames=[list(k) for k in a_ids if k[0]>=7 and a_ids[k]!=b_ids[k]],
                        interpretation='FNV feedback diagnostics are not byte-proof; literal FIFO IDs are exact; differing later causal states are expected'))
  media.append(dict(video=video,frames=n,arms=sources))
 replay=[]
 if (a.private/'interruption-records.json').exists():
  events=json.loads((a.private/'interruption-records.json').read_text())
  for original,event in events.items():
   target=event['replay_job']
   for item in event['retained_masks']:
    old=a.private/'results/raw'/original/item['file'];new=a.private/'results/raw'/target/item['file']
    assert sha(old)==item['sha256']
    replay.append(dict(original_job=original,replay_job=target,frame=item['frame'],strict_bytes_equal=old.read_bytes()==new.read_bytes(),old_sha256=sha(old),new_sha256=sha(new)))
 emit(a.out/'interruption-replay-prefix.json',dict(checks=replay,passed=all(x['strict_bytes_equal'] for x in replay),scope='retained incomplete prefix vs fresh complete causal replay; original partial excluded from primary quality/timing'))
 summary=dict(R_six_video_quality_pass=all(r['quality_pass'] for r in pairs if r['pair'] in ('S_to_R','Q_to_R')),
              recovery_continuity_pass=all(x['strict_bytes_equal'] for x in replay),
              early_native_logits_all_equal=all(r['strict_bytes_equal'] for r in early),
              six_video_unweighted={arm:{k:mean(row[k] for row in scores if row['arm']==arm) for k in ('J','F','JF')} for arm in 'SQR'},
              three_video_common={arm:{k:mean(row[k] for row in scores if row['arm']==arm and row['video'] in ('dog','soapbox','kite-surf')) for k in ('J','F','JF')} for arm in 'ESQR'},
              pairs=pairs,coverage=coverage,limits='object1 only; S/Q fixed historical native with exact current prefix plus frozen identity, system runtime binary UNKNOWN; E only three videos; natural timing descriptive only')
 assert sum(c['frames'] for c in coverage if c['arm']=='R')==418 and sum(c['frames'] for c in coverage if c['arm']=='E')==209
 write_csv(a.out/'full-frame-quality.csv',rows);write_csv(a.out/'full-video-quality.csv',scores);write_csv(a.out/'full-frame-timings-descriptive.csv',timings)
 emit(a.out/'full-quality-summary.json',summary);emit(a.out/'full-feedback.json',feedback);emit(a.out/'full-early-logit-checks.json',early)
 emit(a.private/'media-plan.json',dict(scope='full R six videos; E three; matched historical S/Q, system runtime binary UNKNOWN',videos=media))
 print('FULL_QUALITY_ANALYZED',json.dumps(summary),flush=True)
if __name__=='__main__':main()
