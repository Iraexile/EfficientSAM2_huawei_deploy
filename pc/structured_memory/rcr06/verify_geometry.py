"""Independent coordinate oracle and constant/affine controls; no model inference."""
from pathlib import Path
import argparse,json,sys,hashlib
import torch
from reconstruction import fixed,restore,contracts
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rcr05'))
sys.path.insert(0,str(HERE.parent/'rcr01'))
from audit_inputs import source

def main():
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(4)
 old=source('original_qmap',HERE.parent/'rcr01/experiment.py')
 old_keep,old_inverse=old.q_map(None,'q50')
 keep=[r*64+c for br in range(32) for bc in range(32) for r,c in ((2*br,2*bc),(2*br+1,2*bc+1))]
 missing=[t for t in range(4096) if (t//64+t%64)%2]
 generator=torch.Generator().manual_seed(32);arbitrary=torch.randn((1,4096,256),generator=generator)
 rr=torch.arange(64,dtype=torch.float32)[:,None].expand(64,64).reshape(1,4096,1)
 cc=torch.arange(64,dtype=torch.float32)[None,:].expand(64,64).reshape(1,4096,1)
 fields={'constant':torch.full((1,4096,256),7.),'affine':(2*rr+3*cc+5).expand(1,4096,256),'arbitrary':arbitrary}
 results=[];index_contract={};corner_counts={}
 for mode in ('R0','R1','R2','Q100'):
  plan=fixed('cpu',mode);contracts(plan)
  if mode!='Q100':
   assert plan.keep.tolist()==keep and torch.equal(plan.keep,old_keep)
   assert torch.equal(plan.inverse,old_inverse)
   index_contract[mode]=dict(keep=plan.keep.tolist(),missing=plan.missing.tolist(),neighbors=plan.neighbors.tolist(),weights=plan.weights.tolist())
  for field,full in fields.items():
   retained=full.index_select(1,plan.keep);actual=restore(retained,plan,mode);expected=full.clone()
   if mode!='Q100':
    for token in missing:
     r,c=divmod(token,64)
     if mode=='R2':
      neighbors=[nr*64+nc for nr,nc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)) if 0<=nr<64 and 0<=nc<64]
      values=full[:,neighbors];expected[:,token]=values.sum(1)/len(neighbors)
      if field=='constant':corner_counts[len(neighbors)]=corner_counts.get(len(neighbors),0)+1
     else:
      A=(r//2*2)*64+c//2*2;D=A+65
      expected[:,token]=full[:,A] if mode=='R0' else (full[:,A]+full[:,D])*.5
   delta=(actual-expected).abs();assert torch.allclose(actual,expected,atol=5e-7,rtol=1e-6),(mode,field,float(delta.max()))
   assert actual[:,plan.keep].numpy().tobytes()==retained.numpy().tobytes()
   if field=='constant':assert torch.equal(actual,full)
   interior=((rr.flatten()>0)&(rr.flatten()<63)&(cc.flatten()>0)&(cc.flatten()<63))
   if mode=='R2' and field=='affine':assert torch.equal(actual[:,interior],full[:,interior])
   results.append(dict(mode=mode,field=field,oracle_max_abs=float(delta.max()),retained_bytes_equal=True,passed=True))
 # A/D corner parity means missing corners are only top-right and bottom-left.
 assert corner_counts=={2:2,3:124,4:1922},corner_counts
 a.out.mkdir(parents=True,exist_ok=True)
 def write(name,value):(a.out/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
 write('index-contract.json',index_contract)
 write('geometry-controls.json',dict(passed=True,tests=results,missing_neighbor_counts=corner_counts,
       q50_coordinate_and_order_equal=True,q50_original_inverse_equal=True,
       notes=['R2 interior affine exact; no affine claim at real boundaries','All retained updates compare raw bytes','R0 is the original asymmetric A-copy, not a nearest rule']))
 print('GEOMETRY_PASS',len(results),corner_counts,flush=True)
if __name__=='__main__':main()
