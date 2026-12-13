"""Incremental full native causal quality/feedback audit, never runs a model."""
from pathlib import Path
import argparse,csv,hashlib,json,re,sys,time
from statistics import mean
import numpy as np
import torch
from PIL import Image
from analyze import read,stats
VIDEOS=('dog','drift-straight','soapbox','bike-packing','kite-surf','goat')

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def streak(values):
    length=best=0
    for flag in values:
        length=length+1 if flag else 0;best=max(best,length)
    return best

def one(root,video,arm,frames,dataset,metrics):
    iou,boundary=metrics
    assert 'KVR02_VIDEO_EXIT=0' in (root/'probe.txt').read_text(encoding='utf-8')
    timings=read(root/'samples.csv')
    assert [int(row['frame']) for row in timings]==list(range(frames))
    assert all(np.isfinite(float(v)) for row in timings for v in row.values())
    quality=[];hashes={}
    for f in range(frames):
        path=root/f'diag_F{f:02d}_mask_logits.bin';raw=path.read_bytes()
        logits=np.frombuffer(raw,dtype=np.float32).copy()
        assert len(raw)==4*1024*1024 and np.isfinite(logits).all(),path
        hashes[f]=hashlib.sha256(raw).hexdigest()
        with Image.open(dataset/f'Annotations/480p/{video}/{f:05d}.png') as img:gt=np.array(img)==1
        logits=torch.nn.functional.interpolate(torch.from_numpy(logits.reshape(1,1,1024,1024)),size=gt.shape,mode='bilinear',align_corners=False)[0,0].numpy()
        mask=logits>0
        quality.append(dict(video=video,arm=arm,frame=f,J=float(iou(gt,mask)),F=float(boundary(gt,mask)),mask_pixels=int(mask.sum()),gt_pixels=int(gt.sum()),mask_sha256=hashes[f]))
    states={};ids={}
    for line in (root/'video_report.txt').read_text(encoding='utf-8').splitlines():
        if line.startswith('STATE '):
            m=re.fullmatch(r'STATE F(\d+) bank_fnv64=(\d+) ptr_fnv64=(\d+)',line)
            assert m,line
            states[int(m[1])]=(m[2],m[3])
        elif line.startswith('FIFO_IDS '):
            parts=line.split();f=int(parts[1][1:]);layer=int(parts[2].split('=')[1])
            values=[int(v) for v in parts[3:]]
            assert len(values)==204 and all(0<=x<4096 for x in values) and all(x<y for x,y in zip(values,values[1:]))
            ids[f,layer]=values
    assert list(states)==list(range(frames)),root
    assert len(ids)==4*(frames-2),root
    return dict(quality=quality,timings=[dict(video=video,arm=arm,**{k:float(v) for k,v in row.items()}) for row in timings],states=states,ids=ids)

def main():
    p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--kvr',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--evaluator',type=Path,required=True);p.add_argument('--watch',action='store_true');p.add_argument('--run-map',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    runmap=json.loads(a.run_map.read_text()) if a.run_map else {}
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    sys.path.insert(0,str(a.evaluator));sys.path.insert(0,str(a.evaluator.parent/'davis2017-evaluation-deps'))
    from davis2017.metrics import db_eval_iou,db_eval_boundary
    while True:
        for video in VIDEOS:
            target=a.out/(video+'.json')
            if target.exists():continue
            frames=json.loads((a.kvr/'artifacts/bundles'/video/'manifest.json').read_bytes())['frame_count']
            roots={arm:a.private/'results/raw'/runmap.get(video,{}).get(arm,'quality_'+video+'_'+arm) for arm in 'AB'}
            if not all((root/'probe.txt').exists() and all((root/f'diag_F{f:02d}_mask_logits.bin').exists() and (root/f'diag_F{f:02d}_mask_logits.bin').stat().st_size==4*1024*1024 for f in range(frames)) for root in roots.values()):continue
            arms={arm:one(root,video,arm,frames,a.dataset,(db_eval_iou,db_eval_boundary)) for arm,root in roots.items()}
            quality=[row for arm in 'AB' for row in arms[arm]['quality']]
            timing=[row for arm in 'AB' for row in arms[arm]['timings']]
            qsum={}
            for active in (False,True):
                scope='active' if active else 'primary';qsum[scope]={}
                for arm in 'AB':
                    rows=[row for row in arms[arm]['quality'] if (row['frame']>=7 if active else 0<row['frame']<frames-1)]
                    qsum[scope][arm]={k:100*mean(row[k] for row in rows) for k in ('J','F')}
                    qsum[scope][arm]['JF']=mean(qsum[scope][arm].values())
                qsum[scope]['delta_pp']=qsum[scope]['B']['JF']-qsum[scope]['A']['JF']
            diffs=[];feedback=[]
            for f in range(frames):
                x,y=(arms[arm]['quality'][f] for arm in 'AB')
                delta=50*(y['J']+y['F']-x['J']-x['F'])
                diffs.append(dict(video=video,frame=f,delta_J_pp=100*(y['J']-x['J']),delta_F_pp=100*(y['F']-x['F']),delta_JF_pp=delta,new_empty=y['gt_pixels']>0 and y['mask_pixels']==0 and x['mask_pixels']>0,severe=delta<=-10))
                ba,pa=arms['A']['states'][f];bb,pb=arms['B']['states'][f]
                for layer in range(4):
                    ia=arms['A']['ids'].get((f,layer),[]);ib=arms['B']['ids'].get((f,layer),[])
                    positions=[i for i,(u,v) in enumerate(zip(ia,ib)) if u!=v]
                    first=positions[0] if positions else -1
                    feedback.append(dict(video=video,frame=f,layer=layer,mask_bytes_equal=x['mask_sha256']==y['mask_sha256'],bank_A_fnv64=ba,bank_B_fnv64=bb,ptr_A_fnv64=pa,ptr_B_fnv64=pb,ids_different_count=len(positions),first_id_diff=first,A_id=ia[first] if first>=0 else -1,B_id=ib[first] if first>=0 else -1))
            early=all(row['mask_bytes_equal'] and row['bank_A_fnv64']==row['bank_B_fnv64'] and row['ptr_A_fnv64']==row['ptr_B_fnv64'] and row['ids_different_count']==0 for row in feedback if row['frame']<7)
            stable=dict(new_empty_streak=streak(row['new_empty'] for row in diffs),severe_streak=streak(row['severe'] for row in diffs),A_empty_nonempty_gt_frames=[row['frame'] for row in arms['A']['quality'] if row['gt_pixels']>0 and row['mask_pixels']==0],B_empty_nonempty_gt_frames=[row['frame'] for row in arms['B']['quality'] if row['gt_pixels']>0 and row['mask_pixels']==0])
            result=dict(video=video,frames=frames,object_id=1,quality=qsum,stability=stable,early_identity=early,worst_frame=min(diffs,key=lambda x:x['delta_JF_pp']),feedback_changed_frames={field:sorted(set(row['frame'] for row in feedback if row[field])) for field in ('ids_different_count',)},bank_changed_frames=[f for f in range(frames) if arms['A']['states'][f][0]!=arms['B']['states'][f][0]],ptr_changed_frames=[f for f in range(frames) if arms['A']['states'][f][1]!=arms['B']['states'][f][1]],timing_descriptive={arm:{key:stats([row[key] for row in arms[arm]['timings'] if row['frame']>=7]) for key in ('ma_module_ms','frame_wall_ms')} for arm in 'AB'})
            result['quality_pass']=early and qsum['primary']['delta_pp']>=-1 and stable['new_empty_streak']<2 and stable['severe_streak']<5
            for name,rows in (('frame-quality',quality),('frame-difference',diffs),('frame-timings',timing),('feedback',feedback)):write_csv(a.out/(video+'-'+name+'.csv'),rows)
            target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
            print('QUALITY',video,result['quality_pass'],qsum['primary']['delta_pp'],flush=True)
        done=[json.loads((a.out/(video+'.json')).read_text()) for video in VIDEOS if (a.out/(video+'.json')).exists()]
        summary=dict(status=('PASS' if all(v['quality_pass'] for v in done) else 'FAIL') if len(done)==6 else 'PARTIAL',complete_videos=len(done),videos=done)
        if len(done)==6:summary['six_video_equal_mean_delta_pp']=mean(v['quality']['primary']['delta_pp'] for v in done)
        (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        if not a.watch or len(done)==6:return
        time.sleep(30)
if __name__=='__main__':main()
