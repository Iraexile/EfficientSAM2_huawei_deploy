"""Representative real P1 replay: permutation AFTER original spatial RoPE."""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'pc/structured_memory'))
import p0_smr_trace as p0
import torch
from build_model.window_bypass import apply_rotary_enc_prune
from casm import layouts

def error(a,b):
    a=a.detach().cpu().numpy().astype(np.float64);b=b.detach().cpu().numpy().astype(np.float64)
    diff=np.abs(a-b);bad=diff>1e-4+1e-4*np.abs(b)
    return dict(maxabs=float(diff.max()),maxrel=float((diff/np.maximum(np.abs(b),1e-30)).max()),violations=int(bad.sum()),total=a.size,nonfinite=int((~np.isfinite(a)|~np.isfinite(b)).sum()))

def main():
    assert torch.cuda.is_available(), 'PC CUDA unavailable; replay must be marked BLOCKED'
    predictor=p0.build_predictor('topk');rows=[];assets=json.loads((OUT/'assets_sha256.json').read_text())
    with torch.inference_mode():
        for policy in ('topk','mtp'):
            for frame in (7,17):
                for layer in range(4):
                    p=ROOT/f'pc/structured_memory/p1/layer_io/{policy}/layerio_f{frame:03d}_l{layer}.npz'
                    assets[p.relative_to(ROOT).as_posix()]={'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'bytes':p.stat().st_size}
                    d=np.load(p);mask=d['mem_mask'];num=int(d['num_k_exclude_rope']);mod=predictor.memory_attention.layers[layer].cross_attn_image
                    mod.mem_info=dict(obj_idx=0,enable_mem_prune=True,num_maskmem=7,num_frame_to_prune=0,frame_delete_indices=[],mem_masks={0:[torch.from_numpy(mask).cuda()]*4})
                    q,k,v=[torch.from_numpy(d[s]).cuda() for s in ('q','k','v')]
                    reference, _=mod(q=q,k=k,v=v,num_k_exclude_rope=num,layer_idx=layer)
                    saved=torch.from_numpy(d['out']).cuda()
                    rows.append(dict(policy=policy,frame=frame,layer=layer,layout='original',test='P1_SAVED_REPLAY',**error(reference,saved),mask_changed=0))
                    ids=np.r_[np.arange(4096),4096+np.flatnonzero(mask),np.arange(24576,k.shape[1])]
                    qt=mod._separate_heads(mod.q_proj(q),mod.num_heads)
                    kt=mod._separate_heads(mod.k_proj(k[:,ids]),mod.num_heads)
                    vt=mod._separate_heads(mod.v_proj(v[:,ids]),mod.num_heads)
                    nr=len(ids)-num
                    qt,kt[:,:,:nr]=apply_rotary_enc_prune(qt,kt[:,:,:nr],freqs_cis=mod.freqs_cis.to(q.device),N_k=k.shape[1],repeat_freqs_k=mod.rope_k_repeat,prune_mask=torch.from_numpy(mask).cuda(),MTP_id_st=4096,MTP_id_ed=24576)
                    def forward(perm):
                        scores=(qt @ kt[:,:,perm].transpose(-2,-1))*(1/(qt.shape[-1]**0.5))
                        out=mod.out_proj(mod._recombine_heads(torch.softmax(scores,dim=-1)@vt[:,:,perm]))
                        # Recent spatial frame and pointers remain in their original tail order.
                        atm=scores[0,0,:,nr-4096:nr]
                        if policy=='topk': newmask=p0.sb.get_topk_mask(torch.softmax(atm,dim=-1).mean(0),204)
                        else:newmask=p0.sb.create_cumulative_mask_optimized_PF(torch.softmax(atm,dim=-1).mean(0,keepdim=True),threshold=0.5)
                        return out,atm,newmask
                    base,score0,mask0=forward(np.arange(len(ids)))
                    rows.append(dict(policy=policy,frame=frame,layer=layer,layout='manual_identity',test='SAME_MATH_REFERENCE',**error(base,reference),mask_changed=0))
                    inverse=np.full(k.shape[1],-1,dtype=np.int32);inverse[ids]=np.arange(len(ids))
                    masks4=np.stack([np.load(ROOT/f'pc/structured_memory/p0/{policy}/masks/consume_f{frame:03d}_o0_l{l}.npy').reshape(5,4096) for l in range(4)])
                    orders={name:[] for name in ('B_union','C_window4','C_window8','C_window16','D_binary','E_gray')}
                    for f in range(5):
                        for name,order in layouts(masks4[:,f]).items():
                            if name in orders:orders[name].extend((4096+f*4096+order[masks4[layer,f,order]]).tolist())
                    for name,middle in orders.items():
                        physical=np.r_[np.arange(4096),middle,np.arange(24576,k.shape[1])].astype(np.int64)
                        perm=inverse[physical];assert np.all(perm>=0) and len(np.unique(perm))==len(ids)
                        out,score,mm=forward(perm)
                        changed=int((mm!=mask0).sum().item())
                        rows.append(dict(policy=policy,frame=frame,layer=layer,layout=name,test='PERMUTED_ATTENTION',**error(out,reference),mask_changed=changed))
                        rows.append(dict(policy=policy,frame=frame,layer=layer,layout=name,test='RECENT_SCORE',**error(score,score0),mask_changed=changed))
                        if changed or rows[-2]['violations']:
                            np.savez(OUT/f'failure_{policy}_f{frame}_l{layer}_{name}.npz',candidate=out.cpu().numpy(),reference=reference.cpu().numpy(),mask_candidate=mm.cpu().numpy(),mask_reference=mask0.cpu().numpy())
                    print(policy,frame,layer,'completed',flush=True)
    with (OUT/'attention_numeric_oracle.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'assets_sha256.json').write_text(json.dumps(assets,indent=2))
    (OUT/'replay_environment.json').write_text(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),'tf32':False,'scope':'PC FP32 isolated cross-attention, frozen masks, not closed-loop'},indent=2))

if __name__=='__main__':main()
