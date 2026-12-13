"""Independent literal task-geometry oracle; never executes a learned model."""
from pathlib import Path
import json,torch
from representatives import choose,from_cuts,fixed,restore
HERE=Path(__file__).resolve().parent

def literal(cuts):
 keep=[];inverse=[];left=[];right=[];alpha=[]
 for row in range(64):
  intervals=[]
  for macro,cut in enumerate(cuts[row]):intervals.extend([(12*macro,cut),(12*macro+cut,12-cut)])
  intervals.append((60,4))
  for start,length in intervals:
   anchors=[start,start+length-1] if length==4 else [start,start+(length-1)//2,start+length-1]
   ranks=list(range(len(keep),len(keep)+len(anchors)));keep.extend(row*64+x for x in anchors)
   for position in range(start,start+length):
    nearest=min(range(len(anchors)),key=lambda i:(abs(anchors[i]-position),anchors[i]));inverse.append(ranks[nearest])
    lower=max(i for i,x in enumerate(anchors) if x<=position);upper=min(i for i,x in enumerate(anchors) if x>=position)
    left.append(ranks[lower]);right.append(ranks[upper]);alpha.append(0. if lower==upper else (position-anchors[lower])/(anchors[upper]-anchors[lower]))
 return keep,inverse,left,right,alpha

def main():
 cases={}
 for cut in (5,6,7):
  cuts=[[cut]*5 for _ in range(64)];plan=from_cuts(torch.tensor(cuts));ref=literal(cuts)
  assert plan.keep.tolist()==ref[0] and plan.inverse.tolist()==ref[1];cases['constant_'+str(cut)]=True
 cuts=[[5+(row+macro)%3 for macro in range(5)] for row in range(64)];plan=from_cuts(torch.tensor(cuts));ref=literal(cuts)
 assert plan.keep.tolist()==ref[0] and plan.inverse.tolist()==ref[1];cases['mixed_rows_and_macros']=True
 geometry=json.loads((HERE/'evidence/quality/D/soapbox/geometry-F07.json').read_text())
 for row in geometry:
  ref=literal(row['cuts']);assert row['representatives']==ref[0];cases['actual_D_F07_L'+str(row['layer'])]=True
 ref=literal([[6]*5 for _ in range(64)]);plan=fixed(torch.device('cpu'),'I')
 assert plan.keep.tolist()==ref[0] and plan.left.tolist()==ref[2] and plan.right.tolist()==ref[3]
 torch.manual_seed(31);updates=torch.randn(1,2048,3);actual=restore(updates,plan,'I')
 expected=torch.stack([(1-a)*updates[0,l]+a*updates[0,r] for l,r,a in zip(ref[2],ref[3],ref[4])])[None]
 assert torch.allclose(actual,expected,atol=5e-7,rtol=1e-6) and torch.equal(actual[:,plan.keep],updates)
 cases['I_literal_piecewise_and_anchor_preservation']=True
 assert torch.equal(choose(torch.zeros(1,1,4096,256),'D').cuts,torch.full((64,5),6));cases['D_ties_6_first']=True
 for seam in (5,7):
  q=(torch.arange(64)%12>=seam).float()[None,:,None].expand(64,64,256).reshape(1,1,4096,256).contiguous()
  assert torch.equal(choose(q,'D').cuts,torch.full((64,5),seam));cases['D_seam_'+str(seam)]=True
 (HERE/'evidence/geometry-audit.json').write_text(json.dumps(dict(passed=True,independent_reference='literal row/group intervals from Issue #31',cases=cases,scope='index/geometry audit of existing code and logs; no inference or tuning'),indent=2)+'\n',encoding='utf-8')
 print('INDEPENDENT_GEOMETRY_PASS',len(cases))
if __name__=='__main__':main()
