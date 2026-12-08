import runtime; import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'.runtime'))
os.environ['TRITON_CACHE_DIR']=str(ROOT/'.runtime/cache')
import torch,triton
from kernels import attention,merge
from plans import make
torch.backends.cuda.matmul.allow_tf32=False
q=torch.randn(64,256,device='cuda');k=torch.randn(9276,256,device='cuda');v=torch.randn_like(k)
ix,st,ln,g=make(range(128),'direct')
ix,st,ln=[torch.tensor(a,device='cuda') for a in (ix,st,ln)]
p=torch.empty(len(ln),64,256,device='cuda');ls=torch.empty(len(ln),64,device='cuda')
rec=torch.empty(64,4096,device='cuda');out=torch.empty(64,256,device='cuda')
ker=attention[(2,len(ln))](q,k,v,ix,st,ln,p,ls,rec,64,len(ln),32,32,'tf32x3',num_warps=4,num_stages=1)
merge[(64,)](p,ls,out,64,len(ln),triton.next_power_of_2(len(ln)))
ref=(q@k[ix.long()].T/16).softmax(-1)@v[ix.long()]
torch.cuda.synchronize()
print(dict(torch=torch.__version__,triton=triton.__version__,error=(out-ref).abs().max().item(),
           recent=(rec-q@k[5116:9212].T/16).abs().max().item(),registers=ker.n_regs,shared=ker.metadata.shared),flush=True)
