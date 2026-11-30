"""PC CUDA replay fed by actual CASM original 64D features and rebuilt positions."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'sm3b_results'
sys.path.insert(0,str(ROOT/'pc/structured_memory'))
import p0_smr_trace as p0
import torch
from core import EpochManager,PointerStore,PositionRebuilder
from sm3b_trace import install_frame,spatial_frames,load,ASSETS,write

def compare(a,b):
    d=(a.double()-b.double()).abs();bad=d>1e-4+1e-4*b.double().abs()
    return dict(maxabs=d.max().item(),maxrel=(d/b.double().abs().clamp_min(1e-30)).max().item(),violations=int(bad.sum().item()),elements=a.numel(),nonfinite=int((~torch.isfinite(a)|~torch.isfinite(b)).sum().item()))

def main():
    model=p0.build_predictor('topk');positions=load(OUT/'canonical_positions.npz');rebuilder=PositionRebuilder(positions['spatial'],positions['temporal'])
    rows=[];outputs=OUT/'numeric_outputs';outputs.mkdir(exist_ok=True)
    with torch.inference_mode():
        for policy in ('topk','mtp'):
            p=ROOT/f'pc/structured_memory/p0/{policy}'
            for layout in ('A_dense','B_union','D_binary','E_gray','F_independent'):
                m=EpochManager(layout=layout,smr_policy=policy);ptrs=PointerStore();install_frame(m,ptrs,p,0)
                for t in range(1,18):
                    m.begin(t)
                    if t>=8:m.retire(t-7)
                    for f in list(m.frames):
                        if f and t>=max(7,f+2) and t<f+7:m.compact(f)
                    if t in (7,12,17):
                        pointer_data,_=ptrs.read(t)
                        for l in range(4):
                            saved=load(ROOT/f'pc/structured_memory/p1/layer_io/{policy}/layerio_f{t:03d}_l{l}.npz')
                            mod=model.memory_attention.layers[l].cross_attn_image
                            masks=saved['mem_mask'];num=int(saved['num_k_exclude_rope'])
                            q=torch.from_numpy(saved['q']).cuda();oldk=torch.from_numpy(saved['k']).cuda();oldv=torch.from_numpy(saved['v']).cuda()
                            mod.mem_info=dict(obj_idx=0,enable_mem_prune=True,num_maskmem=7,num_frame_to_prune=0,frame_delete_indices=[],mem_masks={0:[torch.from_numpy(masks).cuda()]*4})
                            reference,(score_ref,_)=mod(q=q,k=oldk,v=oldv,num_k_exclude_rope=num,layer_idx=l)
                            oldids=np.r_[np.arange(4096),4096+np.flatnonzero(masks),np.arange(24576,len(saved['k'][0]))]
                            for mode in ('strict','segment'):
                                features=[];pos=[];globalids=[]
                                for j,f in enumerate(spatial_frames(t)):
                                    sparse=f!=0 and f!=t-1
                                    raw,ids=m.read(f,l if sparse else None,mode)
                                    features.append(raw);pos.append(rebuilder.read(f,t,ids));globalids.extend((ids+j*4096).tolist())
                                features.append(pointer_data);pos.append(positions[f'pointer_pos_{t}'])
                                nsp=len(globalids);globalids.extend(range(28672,28672+num))
                                raw=np.concatenate(features);position=np.concatenate(pos);kraw=np.add(raw,position,dtype=np.float32)
                                globalids=np.array(globalids,dtype=np.int32)
                                exact=bool(np.array_equal(kraw, saved['k'][0,globalids]) and np.array_equal(raw,saved['v'][0,globalids]))
                                assert exact,(policy,layout,t,l,mode,'64D input mismatch')
                                qt=mod._separate_heads(mod.q_proj(q),1)
                                kt=mod._separate_heads(mod.k_proj(torch.from_numpy(kraw[None]).cuda()),1)
                                vt=mod._separate_heads(mod.v_proj(torch.from_numpy(raw[None]).cuda()),1)
                                for test,a,b in [('K_PROJECTION',kt,mod._separate_heads(mod.k_proj(oldk[:,globalids]),1)),('V_PROJECTION',vt,mod._separate_heads(mod.v_proj(oldv[:,globalids]),1))]:
                                    r=compare(a,b);rows.append(dict(policy=policy,layout=layout,prediction=t,layer=l,mode=mode,test=test,input_feature_position_bitwise=exact,mask_changes=0,**r,status='PASS' if not r['violations'] and not r['nonfinite'] else 'FAIL'))
                                freqs=mod.freqs_cis.to(q.device)
                                qc=torch.view_as_complex(qt.float().reshape(*qt.shape[:-1],-1,2))
                                qt=torch.view_as_real(qc*freqs).flatten(3)
                                kc=torch.view_as_complex(kt[:,:,:nsp].float().reshape(1,1,nsp,-1,2))
                                freqids=torch.from_numpy(globalids[:nsp]%4096).long().cuda()
                                kt[:,:,:nsp]=torch.view_as_real(kc*freqs[freqids]).flatten(3)
                                scores=(qt@kt.transpose(-2,-1))*(1/(qt.shape[-1]**.5))
                                out=mod.out_proj(mod._recombine_heads(torch.softmax(scores,dim=-1)@vt))
                                recent=scores[0,0,:,nsp-4096:nsp]
                                def nextmask(score):
                                    norm=torch.softmax(score,dim=-1).mean(0,keepdim=True)
                                    return p0.sb.get_topk_mask(norm[0],204) if policy=='topk' else p0.sb.create_cumulative_mask_optimized_PF(norm,threshold=.5)
                                changed=int((nextmask(recent)!=nextmask(score_ref)).sum().item())
                                for test,a,b in [('ATTENTION',out,reference),('RECENT_SCORE',recent,score_ref)]:
                                    r=compare(a,b);rows.append(dict(policy=policy,layout=layout,prediction=t,layer=l,mode=mode,test=test,input_feature_position_bitwise=exact,mask_changes=changed,**r,status='PASS' if not r['violations'] and not r['nonfinite'] and changed==0 else 'FAIL'))
                                if layout=='E_gray' or rows[-2]['status']=='FAIL':
                                    np.savez(outputs/f'{policy}_{layout}_f{t:03d}_l{l}_{mode}.npz',out=out.cpu().numpy(),reference=reference.cpu().numpy(),token_ids=globalids,mask=nextmask(recent).cpu().numpy())
                                print(policy,layout,t,l,mode,rows[-2]['status'],rows[-2]['maxabs'],flush=True)
                    if t>=2:
                        d=load(p/f'masks/gen_f{t:03d}_o0.npz');m.freeze_masks(t-1,t,np.stack([d[f'layer{l}'] for l in range(4)]))
                    if t<17:install_frame(m,ptrs,p,t)
                m.destroy();ptrs.destroy()
    write('attention_validation.csv',rows)
    (OUT/'attention_assets_sha256.json').write_text(json.dumps(ASSETS,indent=2))
    print('numeric tests',len(rows),'failures',sum(r['status']!='PASS' for r in rows))
if __name__=='__main__':main()
