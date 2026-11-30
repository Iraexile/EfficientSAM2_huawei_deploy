"""Independent 18-frame online SMR/CASM runs, instance adapters; vendor read-only."""
import argparse,csv,json,time,sys,types,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'pc/structured_memory'))
import p0_smr_trace as p0
import torch
from sam2.modeling.sam2_utils import get_1d_sine_pe
from core import EpochManager,PositionRebuilder
from sm3b_trace import rss

def compare(a,b):
    a=np.asarray(a);b=np.asarray(b);d=np.abs(a.astype(np.float64)-b.astype(np.float64))
    return dict(maxabs=float(d.max(initial=0)),violations=int((d>1e-4+1e-4*np.abs(b)).sum()),elements=a.size)
def write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def ownership(state,clear=False):
    seen=set();storage=set();total=0;entries=0
    def walk(x):
        nonlocal total,entries
        if id(x) in seen:return
        seen.add(id(x))
        if isinstance(x,dict):
            for k,v in list(x.items()):
                if k=='maskmem_features' and isinstance(v,torch.Tensor):
                    entries+=1;key=(str(v.device),v.untyped_storage().data_ptr())
                    if key not in storage:total+=v.untyped_storage().nbytes();storage.add(key)
                    if clear:x[k]=None
                else:walk(v)
        elif isinstance(x,(list,tuple)):
            for v in x:walk(v)
    walk(state);return entries,total

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--policy',choices=['topk','mtp'],required=True);ap.add_argument('--layout',default='baseline');ap.add_argument('--mode',default='strict');ap.add_argument('--root',default=str(HERE/'sm3c_results'));ap.add_argument('--reference-root');ap.add_argument('--evidence-frame',type=int);args=ap.parse_args()
    root=Path(args.root);outdir=root/f'{args.policy}_{args.layout}_{args.mode}'
    outdir.mkdir(parents=True,exist_ok=False)  # never overwrite an earlier run
    baseline=Path(args.reference_root or root)/f'{args.policy}_baseline_strict';candidate=args.layout!='baseline'
    model=p0.build_predictor(args.policy);current={'t':0};rows=[];metrics=[];owns=[];first=None;state=None
    manager=EpochManager(layout=args.layout,smr_policy=args.policy) if candidate else None
    spatial=model.memory_encoder.position_encoding(torch.zeros((1,64,64,64),device='cuda')).flatten(2).permute(2,0,1).detach().cpu().numpy().reshape(4096,64)
    position=PositionRebuilder(spatial,model.maskmem_tpos_enc.detach().cpu().numpy())
    ptrdata=None;ptrpos=None
    def numpy(x):return x.detach().float().cpu().numpy()
    def check(test,a,b,layer=-1):
        nonlocal first
        r=compare(a,b);rows.append(dict(frame=current['t'],layer=layer,test=test,**r))
        if r['violations'] and first is None:
            first=dict(frame=current['t'],layer=layer,test=test,**r)
            np.savez(outdir/'first_divergence.npz',candidate=a,reference=b)
    original_ma=model.memory_attention.forward
    def ma(**kw):
        if not candidate:np.savez(outdir/f'memory_f{current["t"]:03d}.npz',memory=numpy(kw['memory']),position=numpy(kw['memory_pos']))
        return original_ma(**kw)
    model.memory_attention.forward=ma
    original_prepare=model._prepare_memory_conditioned_features
    def prepare(self,frame_idx,is_init_cond_frame,current_vision_feats,current_vision_pos_embeds,feat_sizes,output_dict,num_frames,track_in_reverse=False):
        nonlocal ptrdata,ptrpos
        if not candidate or is_init_cond_frame:
            return original_prepare(frame_idx,is_init_cond_frame,current_vision_feats,current_vision_pos_embeds,feat_sizes,output_dict,num_frames,track_in_reverse)
        if track_in_reverse:manager.unsupported('reverse')
        if not manager.frames:
            f=output_dict['cond_frame_outputs'][0]['maskmem_features']
            manager.insert(0,numpy(f).reshape(64,4096).T.copy())
            ownership(state,True)
        manager.begin(frame_idx)
        if frame_idx>=8:manager.retire(frame_idx-7)
        for f in list(manager.frames):
            if f and frame_idx>=max(7,f+2) and frame_idx<f+7:manager.compact(f)
        fs=[0]+list(range(frame_idx-1,max(0,frame_idx-16),-1))
        ptrs=[(output_dict['cond_frame_outputs'] if f==0 else output_dict['non_cond_frame_outputs'])[f]['obj_ptr'] for f in fs]
        ptrdata=torch.stack(ptrs).reshape(-1,1,4,64).permute(0,2,1,3).flatten(0,1)
        diff=torch.tensor([frame_idx-f for f in fs],device='cuda')
        ptrpos=model.obj_ptr_tpos_proj(get_1d_sine_pe(diff/15,dim=256)).unsqueeze(1).repeat_interleave(4,dim=0)
        dummy=torch.zeros((1,1,64),device='cuda')
        result=model.memory_attention(curr=current_vision_feats,curr_pos=current_vision_pos_embeds,memory=dummy,memory_pos=dummy,num_obj_ptr_tokens=len(ptrdata))
        return result.permute(1,2,0).view(1,256,64,64)
    model._prepare_memory_conditioned_features=types.MethodType(prepare,model)
    for l,layer in enumerate(model.memory_attention.layers):
        mod=layer.cross_attn_image;old=mod.forward
        def wrap(mod,old,l):
            def forward(*a,**kw):
                t=current['t'];q=a[0] if a else kw['q']
                if not candidate:
                    result=old(*a,**kw);np.savez(outdir/f'ca_f{t:03d}_l{l}.npz',out=numpy(result[0]));return result
                begin=time.perf_counter_ns();parts=[];pos=[];ids=[]
                active=bool(model.mem_info['mem_masks'].get(0))
                for j,f in enumerate([0]+list(range(max(1,t-6),t))):
                    sparse=active and f!=0 and f!=t-1
                    data,tokenids=manager.read(f,l if sparse else None,args.mode)
                    parts.append(data);start=time.perf_counter_ns();pos.append(position.read(f,t,tokenids));posns=time.perf_counter_ns()-start
                    metrics.append(dict(frame=t,layer=l,stage='position_cpu',ns=posns,bytes=pos[-1].nbytes))
                    ids.extend((j*4096+tokenids).tolist())
                raw=np.concatenate(parts);pe=np.concatenate(pos);spatialids=np.array(ids,dtype=np.int32);n=len(ids)
                ref=np.load(baseline/f'memory_f{t:03d}.npz')
                check('memory_feature',raw,ref['memory'][spatialids,0],l);check('dynamic_position',pe,ref['position'][spatialids,0],l)
                start=time.perf_counter_ns()
                v=torch.cat([torch.from_numpy(raw[:,None]).cuda(),ptrdata],dim=0).transpose(0,1)
                p=torch.cat([torch.from_numpy(pe[:,None]).cuda(),ptrpos],dim=0).transpose(0,1)
                torch.cuda.synchronize();metrics.append(dict(frame=t,layer=l,stage='host_to_gpu_sync',ns=time.perf_counter_ns()-start,bytes=raw.nbytes+pe.nbytes))
                qt=mod._separate_heads(mod.q_proj(q),1);kt=mod._separate_heads(mod.k_proj(v+p),1);vt=mod._separate_heads(mod.v_proj(v),1)
                freq=mod.freqs_cis.to(q.device)
                qc=torch.view_as_complex(qt.float().reshape(1,1,4096,-1,2));qt=torch.view_as_real(qc*freq).flatten(3)
                kc=torch.view_as_complex(kt[:,:,:n].float().reshape(1,1,n,-1,2))
                kt[:,:,:n]=torch.view_as_real(kc*freq[torch.from_numpy(spatialids%4096).long().cuda()]).flatten(3)
                scores=(qt@kt.transpose(-2,-1))*(1/(qt.shape[-1]**.5))
                result=mod.out_proj(mod._recombine_heads(torch.softmax(scores,dim=-1)@vt))
                if t==args.evidence_frame:
                    np.savez(outdir/f'evidence_ca_f{t}_l{l}.npz',q=numpy(q),raw_feature=raw,rebuilt_position=pe,spatial_ids=spatialids,pointer_feature=numpy(ptrdata),pointer_position=numpy(ptrpos),recent_scores=numpy(scores[0,0,:,n-4096:n]),out=numpy(result))
                check('cross_attention',numpy(result),np.load(baseline/f'ca_f{t:03d}_l{l}.npz')['out'],l)
                metrics.append(dict(frame=t,layer=l,stage='cross_adapter_with_validation',ns=time.perf_counter_ns()-begin,bytes=raw.nbytes))
                return result,(scores[0,0,:,n-4096:n],vt[:,:,n-4096:n])
            return forward
        mod.forward=wrap(mod,old,l)
    original_track=model.track_step
    def track(self,frame_idx,*a,**kw):
        nonlocal first
        current['t']=frame_idx;result=original_track(frame_idx,*a,**kw)
        mi=self.mem_info
        if frame_idx>=2 and mi['mem_masks_stack'].get(0):
            masks=np.stack([numpy(x).astype(bool) for x in mi['mem_masks_stack'][0][-1]])
            np.savez(outdir/f'mask_g{frame_idx:03d}.npz',masks=masks)
            if candidate:
                ref=np.load(baseline/f'mask_g{frame_idx:03d}.npz')['masks'];changed=int((masks!=ref).sum())
                rows.append(dict(frame=frame_idx,layer=-1,test='mask_exact',maxabs=changed,violations=changed,elements=masks.size))
                if changed and not (outdir/'first_mask_divergence.npz').exists():
                    np.savez(outdir/'first_mask_divergence.npz',candidate=masks,reference=ref,memory=numpy(result['maskmem_features']),pred=numpy(result['pred_masks']),curr=numpy(kw['current_vision_feats'][-1]))
                    (outdir/'first_mask_context.json').write_text(json.dumps(dict(frame=frame_idx,changed=changed,block_table=manager.block_table(),policy=args.policy,mode=args.mode),indent=2))
                    if frame_idx==args.evidence_frame:
                        np.savez(outdir/'evidence_pool_buffers.npz',dense=manager.pools['dense'].buffer,compact=manager.pools['compact'].buffer)
                manager.freeze_masks(frame_idx-1,frame_idx,masks)
        if candidate and frame_idx>0:
            start=time.perf_counter_ns();feature=numpy(result['maskmem_features'].to(torch.bfloat16)).reshape(64,4096).T.copy()
            manager.insert(frame_idx,feature);result['maskmem_features']=None
            metrics.append(dict(frame=frame_idx,layer=-1,stage='new_memory_gpu_to_host_insert',ns=time.perf_counter_ns()-start,bytes=feature.nbytes))
        return result
    model.track_step=types.MethodType(track,model)
    outputs=[];torch.cuda.reset_peak_memory_stats();start=time.perf_counter_ns()
    with torch.inference_mode():
        state=model.init_state(video_path=p0.FRAME_DIR)
        model.add_new_points_or_box(inference_state=state,frame_idx=0,obj_id=1,box=p0.BOX)
        for t,objects,mask in model.propagate_in_video_wj(state,max_frame_num_to_track=17):
            value=numpy(mask);np.savez(outdir/f'seg_f{t:03d}.npz',logits=value)
            if candidate:check('segmentation_logits',value,np.load(baseline/f'seg_f{t:03d}.npz')['logits'])
            entries,retained=ownership(state);rr,peak=rss()
            owns.append(dict(frame=t,predictor_memory_entries=entries,predictor_memory_bytes=retained,rss=rr,peak_rss=peak,pool_payload=sum(p.accounting()['payload_bytes'] for p in manager.pools.values()) if manager else 0))
            if manager:
                owns[-1].update(pool_occupied=sum(p.accounting()['occupied_bytes'] for p in manager.pools.values()),pool_capacity=sum(p.buffer.nbytes for p in manager.pools.values()),index_bytes=sum(v.selection.nbytes() for v in manager.frames.values() if v.selection),frozen_mask_bytes=sum(a.nbytes for h,a in manager.masks.values()))
            if candidate and t>0:assert entries==0,'Predictor still owns dense history'
            print(args.policy,args.layout,args.mode,'frame',t,'dense_predictor_bytes',retained,flush=True)
    torch.cuda.synchronize();wall=time.perf_counter_ns()-start
    write(outdir/'checks.csv',rows);write(outdir/'timing.csv',metrics);write(outdir/'ownership.csv',owns)
    if candidate:
        write(outdir/'read_cost.csv',manager.read_cost);write(outdir/'migration.csv',manager.migrations)
        write(outdir/'allocator.csv',manager.trace)
        manager.destroy();assert all(not p.blocks for p in manager.pools.values())
    summary=dict(policy=args.policy,layout=args.layout,mode=args.mode,frames=len(owns),violations=sum(r['violations'] for r in rows),mask_changes=sum(r['violations'] for r in rows if r['test']=='mask_exact'),first_divergence=first,wall_with_validation_ns=wall,gpu_peak_allocated=torch.cuda.max_memory_allocated(),torch=torch.__version__,cuda=torch.version.cuda,reference='fresh online original SMR',memory_storage='original Predictor bf16; CASM bf16-rounded feature in FP32 pages')
    (outdir/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
