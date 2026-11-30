"""Complete P0 event replay against actual CASM storage; no new video inference."""
import csv,json,time,hashlib,ctypes
from pathlib import Path
import numpy as np
from core import EpochManager,PositionRebuilder,PointerStore,CapacityError
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'sm3b_results';OUT.mkdir(exist_ok=True)
ASSETS={}
def track(p):
    p=Path(p);key=p.relative_to(ROOT).as_posix()
    if key not in ASSETS:ASSETS[key]=dict(sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),bytes=p.stat().st_size)
    return p
def load(p):return np.load(track(p))
def write(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def rss():
    class Info(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(s,ctypes.c_size_t) for s in ('peak','rss','pagedpeak','paged','nonpagedpeak','nonpaged','pagefile','peakfile')]
    i=Info();i.cb=ctypes.sizeof(i)
    k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p
    fn=ctypes.windll.psapi.GetProcessMemoryInfo;fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not fn(k.GetCurrentProcess(),ctypes.byref(i),i.cb):raise OSError('GetProcessMemoryInfo failed')
    return int(i.rss),int(i.peak)
def spatial_frames(t):return [0]+list(range(max(1,t-6),t))
def ptr_frames(t):return [0]+list(range(t-1,max(0,t-16),-1))
def install_frame(m,pointers,p0,frame):
    # New memory f is first observed in saved Attention f+1, not re-generated.
    d=load(p0/f'ma_io/ma_f{frame+1:03d}.npz');ids=spatial_frames(frame+1);i=ids.index(frame)
    m.insert(frame,d['memory'][i*4096:(i+1)*4096].reshape(4096,64))
    pids=ptr_frames(frame+1);j=pids.index(frame);spatial=len(ids)*4096
    pointers.insert(frame,d['memory'][spatial+4*j:spatial+4*(j+1)].reshape(4,64))

def main():
    positions=load(OUT/'canonical_positions.npz');rebuilder=PositionRebuilder(positions['spatial'],positions['temporal'])
    events=[];account=[];indices=[];cost=[];numeric=[];allocation=[];migration=[];summaries=[];blockrows=[]
    for policy in ('topk','mtp'):
        p0=ROOT/f'pc/structured_memory/p0/{policy}'
        trace=[json.loads(line) for line in track(p0/'events.jsonl').read_text().splitlines()]
        for layout in ('A_dense','B_union','D_binary','E_gray','F_independent'):
            m=EpochManager(layout=layout,smr_policy=policy);pointers=PointerStore();install_frame(m,pointers,p0,0);t0=time.perf_counter_ns();checks=0
            events.append(dict(policy=policy,layout=layout,prediction=0,frame=0,event='NEW_FRAME_WRITE_PIN_PROMPT',status='PASS'))
            for t in range(1,18):
                m.begin(t)
                if t>=8:
                    m.retire(t-7);events.append(dict(policy=policy,layout=layout,prediction=t,frame=t-7,event='SPATIAL_RETIRE_AND_COLLECT',status='PASS'))
                # Eligibility is checked before this prediction consumes the masks.
                for frame in list(m.frames):
                    if frame and t>=max(7,frame+2) and t<frame+7:
                        if m.compact(frame):events.append(dict(policy=policy,layout=layout,prediction=t,frame=frame,event='SELECTION_PUBLISH_DENSE' if layout=='A_dense' else 'COMPACT_MIGRATE_PUBLISH_COLLECT',status='PASS'))
                for e in [e for e in trace if e['frame']==t]:
                    if e['event']=='ca_forward':
                        layer=e['layer'];full=not e['prune_active']
                        ma=load(p0/f'ma_io/ma_f{t:03d}.npz');frames=spatial_frames(t)
                        for j,frame in enumerate(frames):
                            sparse=(not full and frame!=0 and frame!=t-1)
                            expected_ids=np.arange(4096,dtype=np.uint32)
                            if sparse:
                                mask=load(p0/f'masks/consume_f{t:03d}_o0_l{layer}.npy').reshape(5,4096)[frame-(t-6)]
                                expected_ids=np.flatnonzero(mask).astype(np.uint32)
                            fence=m.submit_read(frame,full=not sparse)
                            for mode in (('strict','segment') if sparse else ('strict',)):
                                data,ids=m.read(frame,layer if sparse else None,mode)
                                ref=ma['memory'][j*4096:(j+1)*4096].reshape(4096,64)
                                assert len(ids)==len(set(ids.tolist())) and set(ids)==set(expected_ids)
                                if mode=='strict':assert np.array_equal(ids,expected_ids)
                                assert np.array_equal(data.view(np.uint8),ref[ids].view(np.uint8))
                                start=time.perf_counter_ns();pos=rebuilder.read(frame,t,ids);posns=time.perf_counter_ns()-start
                                originalpos=ma['memory_pos'][j*4096:(j+1)*4096].reshape(4096,64)[ids]
                                exact=np.array_equal(pos.view(np.uint8),originalpos.view(np.uint8))
                                numeric.append(dict(policy=policy,layout=layout,prediction=t,memory_frame=frame,layer=layer,mode=mode,test='RAW_FEATURE_AND_DYNAMIC_POSITION',feature_bitwise=True,position_bitwise=exact,position_ns=posns,maxabs=float(np.max(np.abs(pos-originalpos))),tokens=len(ids)))
                                assert exact,(policy,t,frame,'position mismatch')
                                events.append(dict(policy=policy,layout=layout,prediction=t,frame=frame,event='SPARSE_READ' if sparse else 'FULL_READ',layer=layer,mode=mode,tokens=len(ids),status='PASS'))
                                checks+=1
                            m.signal(fence)
                    elif e['event']=='ma_call':
                        data,pids=pointers.read(t);assert pids==ptr_frames(t)
                        ma=load(p0/f'ma_io/ma_f{t:03d}.npz');n=len(spatial_frames(t))*4096
                        assert np.array_equal(data,ma['memory'][n:].reshape(-1,64))
                        assert np.array_equal(positions[f'pointer_pos_{t}'],ma['memory_pos'][n:].reshape(-1,64))
                        events.append(dict(policy=policy,layout=layout,prediction=t,frame=-1,event='POINTER_READ_INDEPENDENT',tokens=len(data),status='PASS'))
                    elif e['event']=='mask_gen':
                        d=load(p0/f'masks/gen_f{t:03d}_o0.npz');m.freeze_masks(t-1,t,np.stack([d[f'layer{l}'] for l in range(4)]))
                        events.append(dict(policy=policy,layout=layout,prediction=t,frame=t-1,event='MASK_FROZEN',status='PASS'))
                if t<17:
                    install_frame(m,pointers,p0,t);events.append(dict(policy=policy,layout=layout,prediction=t,frame=t,event='NEW_FRAME_WRITE',status='PASS'))
                else:events.append(dict(policy=policy,layout=layout,prediction=t,frame=t,event='FINAL_NEW_FEATURE_NOT_IN_SAVED_TRACE',status='NOT_OBSERVED'))
                for pool,p in m.pools.items():
                    rr,peak=rss();account.append(dict(policy=policy,layout=layout,prediction=t,pool=pool,**p.accounting(),rss_bytes=rr,process_peak_rss_bytes=peak,pointer_payload_bytes=sum(x.nbytes for x in pointers.values.values()),selection_bytes=sum(v.selection.nbytes() for v in m.frames.values() if v.selection),frozen_mask_bytes=sum(a.nbytes for h,a in m.masks.values())))
                blockrows.extend(dict(policy=policy,layout=layout,prediction=t,**row) for row in m.block_table())
                for frame,v in m.frames.items():
                    if v.selection and not any(r['policy']==policy and r['layout']==layout and r['frame']==frame for r in indices):
                        s=v.selection
                        indices.append(dict(policy=policy,layout=layout,frame=frame,builds=1,signature_build_ns=s.build_ns,index_build_ns=s.index_build_ns,token_id_bytes=s.token_ids.nbytes,signature_bytes=s.signature.nbytes,strict_offset_bytes=sum(x.nbytes for x in s.strict),segment_bytes=sum(x.nbytes for x in s.segments),metadata_bytes=s.nbytes(),offset_dtype='uint32',id_dtype='uint32',full_scan_tokens_once=s.full_scan_tokens))
            for r in m.read_cost:cost.append(dict(policy=policy,layout=layout,**r))
            for r in m.migrations:migration.append(dict(policy=policy,layout=layout,**r))
            m.destroy();pointers.destroy();assert not m.fences and not pointers.values and all(not p.blocks for p in m.pools.values())
            for r in m.trace:allocation.append(dict(policy=policy,layout=layout,**r))
            summaries.append(dict(policy=policy,layout=layout,checks=checks,mask_builds=m.mask_builds,index_builds=m.index_builds,lifecycle_ns=time.perf_counter_ns()-t0,remaining_blocks=sum(len(p.blocks) for p in m.pools.values())))
            print(policy,layout,checks,'PASS',flush=True)
    for file,rows in [('allocator_trace.csv',allocation),('lifecycle_replay.csv',events),('memory_accounting.csv',account),('index_overhead.csv',indices),('layout_read_cost.csv',cost),('numeric_validation.csv',numeric),('migration_cost.csv',migration),('lifecycle_summary.csv',summaries),('block_table_trace.csv',blockrows)]:write(file,rows)
    (OUT/'assets_sha256.json').write_text(json.dumps(ASSETS,indent=2))
    (OUT/'trace_summary.json').write_text(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
