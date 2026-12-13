"""Frozen RCR-05 representative plans; one rectangular attention for all groups."""
from __future__ import annotations
from dataclasses import dataclass
import torch

@dataclass
class Plan:
    keep: torch.Tensor
    inverse: torch.Tensor
    cuts: torch.Tensor
    left: torch.Tensor | None = None
    right: torch.Tensor | None = None
    alpha: torch.Tensor | None = None

_STATIC = {}

def from_cuts(cuts):
    """Vectorized 64 rows x 5 twelve-token macros; no per-group attention."""
    device=cuts.device
    row=torch.arange(64,device=device)[:,None]
    macro=torch.arange(5,device=device)[None,:]*12
    zero=torch.zeros_like(cuts)
    anchors=torch.stack((zero,(cuts-1)//2,cuts-1,cuts,cuts+(11-cuts)//2,torch.full_like(cuts,11)),dim=-1)
    kept=(row[:,:,None]*64+macro[:,:,None]+anchors).reshape(64,30)
    keep=torch.cat((kept,row*64+torch.tensor([60,63],device=device)),dim=1).flatten()
    col=torch.arange(12,device=device)[None,None,:]
    second=col>=cuts[:,:,None]
    start=torch.where(second,cuts[:,:,None],0)
    length=torch.where(second,12-cuts[:,:,None],cuts[:,:,None])
    reps=torch.stack((start,start+(length-1)//2,start+length-1),dim=-1)
    nearest=(col[:,:,:,None]-reps).abs().argmin(-1)
    slot=torch.arange(5,device=device)[None,:,None]*6+second.long()*3+nearest
    inv=(torch.arange(64,device=device)[:,None,None]*32+slot).reshape(64,60)
    tail=torch.arange(64,device=device)[:,None]*32+torch.tensor([30,30,31,31],device=device)
    return Plan(keep,torch.cat((inv,tail),dim=1).flatten(),cuts)

def fixed(device, mode='F'):
    key=(str(device),mode)
    if key not in _STATIC:
        if mode=='Q100':
            ids=torch.arange(4096,device=device)
            _STATIC[key]=Plan(ids,ids,torch.full((64,5),6,device=device,dtype=torch.long))
        else:
            plan=from_cuts(torch.full((64,5),6,device=device,dtype=torch.long))
            if mode=='I':
                # Geometry is fixed. Interpolate solely inside each original group.
                left=[];right=[];alpha=[]
                for r in range(64):
                    for g in range(10):
                        for t in range(6):
                            a,b=(0,0) if t==0 else (0,1) if t<2 else (1,1) if t==2 else (1,2) if t<5 else (2,2)
                            positions=(0,2,5)
                            left.append(r*32+g*3+a);right.append(r*32+g*3+b)
                            alpha.append(0. if a==b else (t-positions[a])/(positions[b]-positions[a]))
                    for t in range(4):
                        left.append(r*32+30 if t<3 else r*32+31)
                        right.append(r*32+30 if t==0 else r*32+31)
                        alpha.append(t/3 if 0<t<3 else 0.)
                plan.left=torch.tensor(left,device=device);plan.right=torch.tensor(right,device=device)
                plan.alpha=torch.tensor(alpha,device=device,dtype=torch.float32)[None,:,None]
            _STATIC[key]=plan
    return _STATIC[key]

def choose(q, mode):
    if mode!='D':return fixed(q.device,mode)
    assert q.shape==(1,1,4096,256)
    rows=q[0,0].reshape(64,64,256)
    # Tie priority: 6+6, then 5+7, then 7+5.
    priority=torch.tensor([6,5,7],device=q.device)
    seam=torch.arange(5,device=q.device)[:,None]*12+priority[None,:]
    distance=(rows[:,seam-1,:]-rows[:,seam,:]).square().sum(-1)
    cuts=priority[distance.argmax(-1)]
    return from_cuts(cuts)

def restore(projected,plan,mode):
    if mode=='I':
        return torch.lerp(projected.index_select(1,plan.left),projected.index_select(1,plan.right),plan.alpha.to(projected.dtype))
    return projected.index_select(1,plan.inverse)

def contracts(plan):
    n=plan.keep.numel()
    assert n in (2048,4096) and plan.inverse.shape==(4096,)
    assert bool((plan.keep[1:]>plan.keep[:-1]).all())
    assert torch.equal(plan.inverse[plan.keep],torch.arange(n,device=plan.keep.device))
    selected=plan.keep[plan.inverse]
    assert torch.equal(selected//64,torch.arange(4096,device=selected.device)//64)
    return dict(query_rows=n,key_rows=4096,value_rows=4096,ordered_unique=True,row_boundaries_preserved=True)
