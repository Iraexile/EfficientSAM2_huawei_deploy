"""Distinct geometric and address-resource partitions. No payload or selection changes."""
import math
import numpy as np

def tokens(blocks):
    return sorted((b//16*4+y)*64+b%16*4+x for b in blocks for y in range(4) for x in range(4))

def components(blocks):
    left=set(blocks); out=[]
    while left:
        todo=[min(left)]; left.remove(todo[0]); c=[]
        while todo:
            b=todo.pop();c.append(b)
            for a in (b-16,b+16,b-1 if b%16 else -1,b+1 if b%16<15 else -1):
                if a in left: left.remove(a);todo.append(a)
        out.append(sorted(c))
    return sorted(out,key=lambda c:(-len(c),c))

def features(blocks):
    c=components(blocks); ts=tokens(blocks)
    return dict(components=len(c),largest=len(c[0]),runs=sum(b%16==0 or b-1 not in blocks for b in blocks),
                pages4k=len(set(t//4 for t in ts)),regions64k=len(set(t//64 for t in ts)),
                extent=max(ts)-min(ts)+1)

def morton(b):
    x,y=b%16,b//16
    return sum(((x>>i)&1)<<(2*i) | ((y>>i)&1)<<(2*i+1) for i in range(4))

def geometric(blocks,cap=16):
    # Recursive coordinate bisection splits big regions; best-fit geometric
    # agglomeration joins underfilled leaves, including disconnected ones.
    leaves=[]
    def split(a):
        if len(a)<=cap: leaves.append(sorted(a));return
        xs=[b%16 for b in a];ys=[b//16 for b in a]
        xaxis=max(xs)-min(xs)>=max(ys)-min(ys)
        a=sorted(a,key=lambda b:((b%16,b//16) if xaxis else (b//16,b%16)))
        cut=len(a)//2
        split(a[:cut]);split(a[cut:])
    for c in components(blocks):split(c)
    def area(a):
        return (max(b%16 for b in a)-min(b%16 for b in a)+1)*(max(b//16 for b in a)-min(b//16 for b in a)+1)
    while True:
        pairs=[(area(a+b)-area(a)-area(b),-(len(a)+len(b)),i,j)
               for i,a in enumerate(leaves) for j,b in enumerate(leaves[:i]) if len(a)+len(b)<=cap]
        if not pairs:break
        _,_,i,j=min(pairs);leaves[j]=sorted(leaves[j]+leaves.pop(i))
    return sorted(leaves,key=lambda a:min(a))

def direct(blocks,cap=16,page_weight=1.0):
    # Ordered shortest path. Cuts are selected by actual 64KiB address-region
    # footprints plus launch/partial overhead, not 4-neighbour cuts.
    order=sorted(blocks)
    n=len(order);dp=[float("inf")]*(n+1);prev=[0]*(n+1);dp[0]=0
    for j in range(1,n+1):
        for i in range(max(0,j-cap),j):
            a=order[i:j]; nblocks=j-i
            # Capacity constrained panel: fixed work + address-window cost.
            # Equal-work term omitted from additive objective (constant).
            windows=len(set(b//16 for b in a))*4
            cost=dp[i]+8+page_weight*windows+0.05*(cap-nblocks)
            if cost<dp[j]:dp[j]=cost;prev[j]=i
    out=[];j=n
    while j:
        i=prev[j];out.append(order[i:j]);j=i
    return out[::-1]

def make(blocks,mode,cap=16):
    blocks=list(map(int,blocks))
    if mode=="flat": groups=[sorted(blocks)[i:i+cap] for i in range(0,128,cap)]
    elif mode=="morton":groups=[sorted(blocks,key=morton)[i:i+cap] for i in range(0,128,cap)]
    elif mode=="geometry":groups=geometric(blocks,cap)
    elif mode=="direct":groups=direct(blocks,cap)
    elif mode=="component":groups=components(blocks)
    elif mode=="single":groups=[sorted(blocks)]
    elif mode=="shuffle":
        order=np.random.default_rng(491).permutation(blocks).tolist()
        groups=[order[i:i+cap] for i in range(0,128,cap)]
    else:raise ValueError(mode)
    parts=[tokens(g) for g in groups]
    # Other memory retains original identities; balance into same token capacity.
    step=16*cap if mode!="single" else 5180
    parts += [list(range(i,min(i+step,9276))) for i in range(4096,9276,step)]
    flat=[x for p in parts for x in p]
    assert len(flat)==len(set(flat))==7228
    assert sorted(flat)==tokens(blocks)+list(range(4096,9276))
    starts=np.cumsum([0]+[len(p) for p in parts[:-1]]).astype(np.int32)
    lens=np.array([len(p) for p in parts],dtype=np.int32)
    return np.array(flat,np.int32),starts,lens,groups
