"""All missing-position errors from cached full P1 updates; no Attention rerun."""
from pathlib import Path
import argparse,csv,gzip,hashlib,io,json,sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rcr05'))
sys.path.insert(0,str(HERE.parent/'cfa00'))
from audit_inputs import source
from reconstruction import fixed,restore
cfa=source('rcr06_cfa',HERE.parent/'cfa00/replay.py')
from region_probe import region_map

def stats(values):
 values=np.asarray(values,dtype=np.float64)
 return dict(count=len(values),mean=float(values.mean()),p50=float(np.quantile(values,.5)),
             p95=float(np.quantile(values,.95)),p99=float(np.quantile(values,.99)),max=float(values.max()))

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','historical-private','kvr01','kvr011','gt','out'):p.add_argument('--'+name,dest=name.replace('-','_'),type=Path,required=True)
 a=p.parse_args();assert json.loads((a.out/'identity.json').read_text())['passed']
 assert not (a.out/'mechanism.json').exists(),'never rerun completed diagnostics'
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 reference={(x['video'],x['frame']):x for x in json.loads((HERE.parent/'cfa00/evidence/sample_manifest.json').read_text())}
 replayer=cfa.Replay(a.workspace)
 rows=[];summary=[];controls=[];provenance=[];top=[]
 tokens=torch.arange(4096);edge=(tokens//64==0)|(tokens//64==63)|(tokens%64==0)|(tokens%64==63)
 missing=(tokens//64+tokens%64)%2==1
 with torch.inference_mode():
  for video,root in [('soapbox',a.kvr011),('drift-straight',a.kvr01)]:
   data,meta=cfa.load_case(root,video,7)
   for k in ('manifest_sha256','selection_events_sha256','files','source_hashes'):assert meta[k]==reference[video,7][k]
   cache=a.historical_private/'p1'/video/'control.npz'
   assert cfa.sha(cache)==json.loads((a.out/'identity.json').read_text())['reused_baselines'][video]['control_npz_sha256']
   provenance.append(dict(capture=meta,cached_full_update=dict(sha256=cfa.sha(cache),keys=[f'self_l{i}' for i in range(4)],origin='RCR02 original full P1 F7 control',dtype='float32',shape=[1,4096,256])))
   gt,_=region_map(a.gt,video,7)
   labels=np.full(4096,'void',dtype=object)
   for name,mask in gt.items():labels[mask.numpy()]=name
   state=data['curr'].transpose(0,1);pos=data['curr_pos'].transpose(0,1)
   if replayer.ma.pos_enc_at_input:state=state+.1*pos
   with np.load(cache) as saved:
    for layer,base in enumerate(replayer.ma.layers):
     U=torch.from_numpy(saved[f'self_l{layer}'].copy());assert U.shape==state.shape==(1,4096,256) and torch.isfinite(U).all()
     normx=state[0].norm(dim=-1).clamp_min(1e-8);normu=U[0].norm(dim=-1).clamp_min(1e-8)
     errors={};estimates={}
     for mode in ('R0','R1','R2'):
      plan=fixed('cpu',mode);estimated=restore(U.index_select(1,plan.keep),plan,mode)
      assert U[:,plan.keep].numpy().tobytes()==estimated[:,plan.keep].numpy().tobytes()
      estimates[mode]=estimated
      delta=(estimated-U)[0];absolute=delta.norm(dim=-1)
      errors[mode]=dict(update_error_over_residual=(absolute/normx).numpy(),relative_update_error=(absolute/normu).numpy(),absolute_update_l2=absolute.numpy())
     # Interior missing R2 rows have four retained neighbours. This is an identity,
     # not an independently discovered correlation between two empirical variables.
     ids=tokens[missing&~edge]
     lap=(U[0,ids-64]+U[0,ids+64]+U[0,ids-1]+U[0,ids+1]-4*U[0,ids])/4
     actual=(estimates['R2']-U)[0,ids]
     lapcheck=dict(max_abs=float((actual-lap).abs().max()),passed=bool(torch.allclose(actual,lap,atol=1e-6,rtol=1e-4)))
     assert lapcheck['passed'],lapcheck
     regions={'missing':missing,'missing_internal':missing&~edge,'missing_real_edge':missing&edge,'retained':~missing,'all_grid':torch.ones(4096,dtype=torch.bool)}
     for name,mask in gt.items():regions['missing_gt_'+name]=missing&mask
     for mode in ('R0','R1','R2'):
      metrics=errors[mode];ratios=metrics['update_error_over_residual'];r0=errors['R0']['update_error_over_residual']
      result=dict(video=video,frame=7,layer=layer,mode=mode,regions={})
      for region,mask in regions.items():
       selected=mask.numpy();n=int(selected.sum())
       if not n:result['regions'][region]={'count':0};continue
       indices=np.flatnonzero(selected);worst=int(indices[np.argmax(ratios[indices])])
       result['regions'][region]=dict(metrics={key:stats(value[selected]) for key,value in metrics.items()},worst_token=worst,worst_row=worst//64,worst_col=worst%64,
          better_than_R0_fraction=float(np.mean(ratios[selected]<r0[selected])),worse_than_R0_fraction=float(np.mean(ratios[selected]>r0[selected])),equal_R0_fraction=float(np.mean(ratios[selected]==r0[selected])))
      summary.append(result)
      for token in tokens[missing].tolist():
       rows.append(dict(video=video,frame=7,layer=layer,mode=mode,token=token,row=token//64,col=token%64,real_edge=bool(edge[token]),gt_region=labels[token],
                        **{key:float(value[token]) for key,value in metrics.items()},baseline_residual_ratio=float(r0[token])))
      for token in np.flatnonzero(missing.numpy())[np.argsort(ratios[missing.numpy()])[-10:][::-1]]:
       top.append(dict(video=video,layer=layer,mode=mode,token=int(token),row=int(token//64),col=int(token%64),real_edge=bool(edge[token]),gt_region=labels[token],
                       update_error_over_residual=float(ratios[token]),baseline_residual_ratio=float(r0[token])))
     controls.append(dict(video=video,layer=layer,laplacian_identity=lapcheck,retained_bytes_equal=True))
     state=state+base.dropout1(U)
     state=state+base.dropout2(data[f'reference_cross_output_l{layer}'].reshape_as(state))
     state=state+base.dropout3(base.linear2(base.dropout(base.activation(base.linear1(base.norm3(state))))))
   output=replayer.ma.norm(state).transpose(0,1)
   comparison=cfa.differences(output,data['reference_ma_output'].reshape_as(output));assert comparison['pass'],comparison
   controls.append(dict(video=video,cached_update_serial_endpoint=comparison))
   print('CACHED_U_STATE_PASS',video,comparison['max_abs'],flush=True)
 raw=io.StringIO(newline='');writer=csv.DictWriter(raw,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
 with (a.out/'mechanism-rows.csv.gz').open('wb') as f,gzip.GzipFile(fileobj=f,filename='',mtime=0,mode='wb') as g:g.write(raw.getvalue().encode('utf8'))
 cfa.dump(a.out/'mechanism.json',dict(passed=True,attention_calls=0,raw_rows=len(rows),missing_positions_per_state_layer=2048,source='cached RCR02 full projected P1 updates, captured Cross, original FFN',
     provenance=provenance,controls=controls,statistics=summary,
     gt_labels='offline CFA00 region_map: nearest resized 64x64 object1, 3x3 dilation/erosion; no online GT selection',
     limitations=['Two fixed original F7 states only; candidate later states differ','Full-U selection recovery isolates geometry, not rectangular SDPA roundoff','P1 cached U and captured Cross are reused; serial endpoint tolerance checks state compatibility','Laplacian identity is algebraic, not an independent explanatory correlation','Real edge and GT object boundary are separate regions']))
 cfa.dump(a.out/'mechanism-worst-positions.json',top)
 print('MECHANISM_COMPLETE',len(rows),'raw missing-position rows; zero Attention calls',flush=True)
if __name__=='__main__':main()
