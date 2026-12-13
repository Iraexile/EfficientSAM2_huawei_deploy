"""Sampled full-Key probability diagnostics on authenticated real P1 F7 states."""
from pathlib import Path
import argparse,json,csv,sys,time
from statistics import mean
import numpy as np
import torch
from torch.nn import functional as F
from audit_inputs import source
from representatives import choose,restore,contracts
HERE=Path(__file__).resolve().parent
cfa=source('cfa00_replay',HERE.parent/'cfa00/replay.py')
ROWS=(0,21,42,63);UNITS=[(r,c,12) for r in ROWS for c in (0,24,48)]+[(r,60,4) for r in ROWS]

def savecsv(path,rows):
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','kvr01','kvr011','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();assert json.loads((a.out/'identity.json').read_text())['passed']
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 expected={(x['video'],x['frame']):x for x in json.loads((HERE.parent/'cfa00/evidence/sample_manifest.json').read_text())}
 replayer=cfa.Replay(a.workspace);replayer.ma.cuda();cs=tuple(v.cuda() for v in replayer.cs)
 ids=torch.tensor([r*64+c+i for r,c,g in UNITS for i in range(g)],device='cuda');assert len(ids)==len(torch.unique(ids))==160
 lookup=torch.full((4096,),-1,device='cuda',dtype=torch.long);lookup[ids]=torch.arange(160,device='cuda')
 rows=[];seams=[];groups=[];controls=[];inputs=[];summaries=[]
 with torch.inference_mode():
  for video,root in [('soapbox',a.kvr011),('drift-straight',a.kvr01)]:
   data,meta=cfa.load_case(root,video,7)
   for k in ('manifest_sha256','selection_events_sha256','files','source_hashes'):assert meta[k]==expected[video,7][k]
   inputs.append(meta)
   state=data['curr'].cuda().transpose(0,1);pos=data['curr_pos'].cuda().transpose(0,1)
   if replayer.ma.pos_enc_at_input:state=state+.1*pos
   for layer,base in enumerate(replayer.ma.layers):
    module=base.self_attn;norm=base.norm1(state);qk=norm+pos if base.pos_enc_at_attn else norm
    q=cfa.rotate(cfa.heads(module.q_proj,qk),cs);k=cfa.rotate(cfa.heads(module.k_proj,qk),cs);v=cfa.heads(module.v_proj,norm)
    # One full mature Self call is needed to recover next layer's real state.
    # Saved Cross outputs avoid repeating all Cross attention work.
    full_update=module.out_proj(F.scaled_dot_product_attention(q,k,v,dropout_p=0)[:,0])
    probabilities=torch.softmax(q[0,0,ids]@k[0,0].T/16,dim=-1)
    update=full_update[:,ids];residual_norm=state[0,ids].norm(dim=-1).clamp_min(1e-8)
    plans={mode:choose(q,mode) for mode in ('F','D','I')}
    for mode,plan in plans.items():
     contracts(plan)
     if mode=='I':
      left=lookup[plan.keep[plan.left[ids]]];right=lookup[plan.keep[plan.right[ids]]];alpha=plan.alpha[0,ids,0]
      assert bool((left>=0).all() and (right>=0).all())
      approx=torch.lerp(update[0,left],update[0,right],alpha[:,None]);pp=torch.lerp(probabilities[left],probabilities[right],alpha[:,None])
     else:
      ref=lookup[plan.keep[plan.inverse[ids]]];assert bool((ref>=0).all());approx=update[0,ref];pp=probabilities[ref]
     err=(update[0]-approx).norm(dim=-1);tv=.5*(probabilities-pp).abs().sum(-1)
     metrics=torch.stack((tv,err/residual_norm,err/update[0].norm(dim=-1).clamp_min(1e-8),update[0].norm(dim=-1)/residual_norm),dim=-1).cpu().numpy()
     for token,values in zip(ids.tolist(),metrics):rows.append(dict(video=video,frame=7,layer=layer,mode=mode,token=token,row=token//64,col=token%64,tail=token%64>=60,tv_to_representative=float(values[0]),update_error_over_residual=float(values[1]),relative_update_error=float(values[2]),update_over_residual=float(values[3])))
    for r,c,g in UNITS:
     global_ids=torch.arange(r*64+c,r*64+c+g,device='cuda');local=lookup[global_ids]
     if g==12:
      chosen=int(plans['D'].cuts[r,c//12]);qs=q[0,0,global_ids]
      for cut in (6,5,7):
       score=(qs[cut-1]-qs[cut]).square().sum().item();tv=(.5*(probabilities[local[cut-1]]-probabilities[local[cut]]).abs().sum()).item()
       seams.append(dict(video=video,frame=7,layer=layer,row=r,macro_start=c,cut=cut,proxy_squared_l2=score,actual_full_key_tv=tv,chosen_D=cut==chosen,chosen_F=cut==6))
     for mode in ('F','D'):
      cut=6 if mode=='F' else int(plans['D'].cuts[r,c//12]) if g==12 else 0
      segments=[(0,g)] if g==4 else [(0,cut),(cut,g)]
      for lo,hi in segments:
       pg=probabilities[local[lo:hi]];distance=.5*torch.cdist(pg,pg,p=1);triangle=torch.triu_indices(hi-lo,hi-lo,offset=1,device='cuda');dist=distance[triangle[0],triangle[1]]
       anchors=[r*64+c+lo,r*64+c+hi-1] if g==4 else [r*64+c+lo,r*64+c+lo+(hi-lo-1)//2,r*64+c+hi-1]
       groups.append(dict(video=video,frame=7,layer=layer,mode=mode,row=r,group_start=c+lo,group_length=hi-lo,anchors=' '.join(map(str,anchors)),mean_pair_tv=float(dist.mean()),max_pair_tv=float(dist.max())))
    state=state+base.dropout1(full_update);state=state+base.dropout2(data[f'reference_cross_output_l{layer}'].cuda().reshape_as(state))
    state=state+base.dropout3(base.linear2(base.dropout(base.activation(base.linear1(base.norm3(state))))))
   output=replayer.ma.norm(state).transpose(0,1);check=cfa.differences(output,data['reference_ma_output'].cuda().reshape_as(output));controls.append(dict(video=video,comparison=check));assert check['pass'],check
   print('MECHANISM_STATE_PASS',video,check['max_abs'],flush=True)
 for video in ('soapbox','drift-straight'):
  for layer in range(4):
   seam=[x for x in seams if x['video']==video and x['layer']==layer];hits=[]
   for r,c,g in UNITS:
    if g!=12:continue
    block=[x for x in seam if x['row']==r and x['macro_start']==c]
    best=max(block,key=lambda x:x['actual_full_key_tv'])
    picked=next(x for x in block if x['chosen_D']);hits.append(picked['cut']==best['cut'])
   metrics={}
   for mode in ('F','D','I'):
    data=[x for x in rows if x['video']==video and x['layer']==layer and x['mode']==mode]
    metrics[mode]={key:dict(mean=float(np.mean([x[key] for x in data])),p50=float(np.quantile([x[key] for x in data],.5)),p95=float(np.quantile([x[key] for x in data],.95)),max=float(max(x[key] for x in data))) for key in ('tv_to_representative','update_error_over_residual','relative_update_error')}
   summaries.append(dict(video=video,layer=layer,macro_blocks=12,tail_groups=4,sampled_query_rows=160,proxy_true_tv_pearson=float(np.corrcoef([x['proxy_squared_l2'] for x in seam],[x['actual_full_key_tv'] for x in seam])[0,1]),max_seam_tv_choice_agreement=sum(hits)/len(hits),metrics=metrics))
 for name,data in [('rows.csv',rows),('seams.csv',seams),('groups.csv',groups)]:savecsv(a.out/('mechanism-'+name),data)
 cfa.dump(a.out/'mechanism.json',dict(passed=True,scope='Fixed original P1 states; full Self needed for serial state recovery, captured Cross reused; explicit full-Key probabilities only for 160 sampled rows/layer; not causal candidate quality',sample_units=[dict(row=r,start=c,length=g) for r,c,g in UNITS],controls=controls,inputs=inputs,statistics=summaries,proxy_work_per_layer=dict(macros=320,seams_per_macro=3,channels=256,squared_differences=245760),limitations=['Squared Query L2 is a proxy, not observed Key dependence','Two fixed states, no group search','No local error gate or candidate-definition change']))
 print('MECHANISM_COMPLETE',len(rows),'rows',len(seams),'seams',flush=True)
if __name__=='__main__':main()
