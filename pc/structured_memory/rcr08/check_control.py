"""Actual native inputs versus frozen production R1 / original E0 references."""
from pathlib import Path
import argparse,copy,hashlib,json,re,sys
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','kvr','device','historical','out'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--arm',choices=('R','E'),required=True);a=p.parse_args()
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 for d in (a.workspace/'pc/structured_memory',HERE.parent/'v3_practical_u50/src',a.workspace/'pc/vendor/Efficient-SAM2',a.kvr/'src',HERE.parent/'rcr06',HERE):sys.path.insert(0,str(d))
 import p0_smr_trace as p0
 from kvr_graph import KvrOnlineGraph,kvr_input_names,kvr_output_names
 from reconstruction import fixed,restore
 from self_r1 import R1Self
 from original_e import OriginalE
 ma=copy.deepcopy(p0.build_predictor('topk').memory_attention).cpu().eval()
 graph=(KvrOnlineGraph if a.arm=='R' else OriginalE)(ma,'R0',28,diagnostic=False).eval()
 rows=[];selfchecks=[]
 def compare(name,x,y,integer=False,strict=False):
  assert x.shape==y.shape,(name,x.shape,y.shape)
  bad=x!=y if integer else (~np.isfinite(x)|~np.isfinite(y)|(np.abs(x-y)>1e-4+1e-4*np.abs(y)))
  changed=np.flatnonzero(bad.reshape(-1))
  r=dict(name=name,shape=list(x.shape),strict_bytes_equal=x.tobytes()==y.tobytes(),outside=int(bad.sum()),first_outside=int(changed[0]) if changed.size else None,max_abs=float(np.abs(x-y).max()),passed=bool(not bad.any()))
  if strict:r['passed']=r['strict_bytes_equal']
  rows.append(r);return r['passed']
 if a.arm=='R':
  plan=fixed('cpu','R1')
  wrappers=[R1Self(b,graph.self_query_cos,graph.self_query_sin,plan.keep,plan.inverse,plan.missing,plan.neighbors[:,0]//2) for b in graph.ma.layers]
  def checked(base,state,pos):
   i=list(graph.ma.layers).index(base);actual=wrappers[i](state,pos);att=base.self_attn;norm=base.norm1(state);qk=norm+pos if base.pos_enc_at_attn else norm
   sdpa=F.scaled_dot_product_attention;proj=att.out_proj.forward
   F.scaled_dot_product_attention=lambda q,k,v,**kw:sdpa(q.index_select(2,plan.keep),k,v,**kw)
   att.out_proj.forward=lambda x:restore(proj(x),plan,'R1')
   try:updated,_=att(qk,qk,v=norm)
   finally:F.scaled_dot_product_attention=sdpa;att.out_proj.forward=proj
   expected=state+base.dropout1(updated);selfchecks.append(dict(layer=i,passed=bool(torch.allclose(actual,expected,atol=1e-4,rtol=1e-4)),max_abs=float((actual-expected).abs().max())))
   return actual
  graph.self_attention=checked
 def f(name,channels):return torch.from_numpy(np.fromfile(a.device/name,dtype=np.float32).reshape(-1,1,channels))
 inputs={'curr':f('diag_F07_curr.bin',256),'curr_pos':f('diag_F07_curr_pos.bin',256)}
 for i in range(4):
  for role in ('cond_raw','cond_pos'):inputs[f'{role}{i}']=f(f'diag_F07_{role}.bin',64)
  for role in ('tail_raw','tail_pos'):inputs[f'{role}{i}']=f(f'diag_F07_{role}{i}.bin',64)
  inputs[f'tail_pos_ids{i}']=torch.from_numpy(np.fromfile(a.device/f'diag_F07_tail_pos_ids{i}.bin',dtype=np.int64))
 with torch.inference_mode():output=graph(*[inputs[n] for n in kvr_input_names('R0')])
 native=np.fromfile(a.device/'diag_F07_ma_output.bin',dtype=np.float32).reshape(output[0].shape)
 compare('complete_MA',native,output[0].numpy())
 for i in range(4):
  compare('SMR_order_l'+str(i),np.fromfile(a.device/f'diag_F07_smr_token_ids{i}.bin',dtype=np.int64),output[5+i].numpy(),integer=True)
  if a.arm=='R':
   compare('S64_order_l'+str(i),np.fromfile(a.device/f'diag_F07_block_ids{i}.bin',dtype=np.int64),output[1+i].numpy(),integer=True)
   compact=np.fromfile(a.device/f'diag_F07_compact_update_l{i}.bin',dtype=np.float32).reshape(1,2048,256)
   restored=np.fromfile(a.device/f'diag_F07_restored_update_l{i}.bin',dtype=np.float32).reshape(1,4096,256)
   compare('compact_PC_l'+str(i),compact,wrappers[i].compact_update.numpy())
   compare('restored_PC_l'+str(i),restored,wrappers[i].restored_update.numpy())
   compare('retained_bits_l'+str(i),restored[:,plan.keep],compact,strict=True)
   expected=(compact[:,0::2]+compact[:,1::2])*.5
   compare('missing_B_mean_l'+str(i),restored.reshape(1,32,2,32,2,256)[:,:,0,:,1].reshape(1,1024,256),expected,strict=True)
   compare('missing_C_mean_l'+str(i),restored.reshape(1,32,2,32,2,256)[:,:,1,:,0].reshape(1,1024,256),expected,strict=True)
 # Common unmodified early path, not a rerun of the old 106 checks.
 old=a.historical/'results/raw/control_A_f07';early=[]
 for f0 in range(7):
  for path in sorted(old.glob(f'diag_F{f0:02d}_*.bin')):
   current=a.device/path.name
   assert current.is_file(),path.name
   early.append(dict(name=path.name,bytes=path.stat().st_size,strict_bytes_equal=path.read_bytes()==current.read_bytes()))
 assert len(early)==63,len(early)
 passed=all(r['passed'] for r in rows) and all(r['passed'] for r in selfchecks) and all(r['strict_bytes_equal'] for r in early)
 result=dict(passed=passed,arm=a.arm,comparisons=rows,production_RCR06_self_checks=selfchecks,early_f0_f6=early,
    q100_reused='RCR04 fixed source/graphs and same original shared runner; no new old-control experiment',actual_compact_shape=[1,2048,256] if a.arm=='R' else None,
    limitations=['S07 actual intermediate probe retains downstream outputs; other lengths require static conversion plus execution coverage','Control timings excluded from formal samples'])
 a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
 print('NATIVE_CONTROL',a.arm,passed,'early',len(early),'maxMA',rows[0]['max_abs'],flush=True)
 if not passed:raise SystemExit(3)
if __name__=='__main__':main()
