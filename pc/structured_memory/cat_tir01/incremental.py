"""Fixed-slot 128-block condition K/V cache; no Attention result reuse."""
from __future__ import annotations
import numpy as np
import time
import torch

GRID=np.arange(4096,dtype=np.int64).reshape(64,64)
BLOCK_TOKENS=GRID.reshape(16,4,16,4).transpose(0,2,1,3).reshape(256,16).copy()
TOKENS=torch.from_numpy(BLOCK_TOKENS)
class InvalidSelection(ValueError):pass
def bitset(ids):
    ids=[int(x) for x in ids]
    if len(ids)!=128 or len(set(ids))!=128 or any(x<0 or x>=256 for x in ids):
        raise InvalidSelection("expected 128 unique Block IDs in [0,255]")
    b=[0,0,0,0]
    for x in ids:b[x//64]|=1<<(x%64)
    return b
def popcount(a):return sum(x.bit_count() for x in a)
class SlotCache:
    def __init__(self,threshold=32):
        self.threshold=threshold
        self.block_to_slot=[-1]*256
        self.slot_to_block=[-1]*128
        self.bits=[0]*4
        self.version=None
        self.valid=False
        self.k=torch.empty((7228,256),dtype=torch.float32)
        self.v=torch.empty((7228,256),dtype=torch.float32)
    def _copy(self,blocks,slots,kbank,vbank):
        if not blocks:return
        source=TOKENS[torch.tensor(blocks,dtype=torch.long)].reshape(-1)
        target=(torch.tensor(slots,dtype=torch.long)[:,None]*16+torch.arange(16)).reshape(-1)
        self.k.index_copy_(0,target,kbank.index_select(0,source))
        self.v.index_copy_(0,target,vbank.index_select(0,source))
    def update(self,ids,kbank,vbank,version,force_full=False,copy_all=False):
        started=time.perf_counter_ns()
        current=bitset(ids)
        if kbank.shape!=(4096,256) or vbank.shape!=(4096,256):
            raise ValueError("condition Bank shape")
        if kbank.dtype!=torch.float32 or vbank.dtype!=torch.float32:
            raise ValueError("FP32 condition Bank required")
        stale=not self.valid or self.version!=version
        added=[i for i in range(256) if current[i//64]&(1<<(i%64)) and not self.bits[i//64]&(1<<(i%64))]
        removed=[i for i in range(256) if self.bits[i//64]&(1<<(i%64)) and not current[i//64]&(1<<(i%64))]
        full=force_full or stale or len(added)>self.threshold
        if full:
            blocks=sorted(int(x) for x in ids)
            slots=list(range(128))
            b2s=[-1]*256
            for s,b in enumerate(blocks):b2s[b]=s
            s2b=blocks[:]
        else:
            b2s=self.block_to_slot[:];s2b=self.slot_to_block[:]
            free=sorted(b2s[b] for b in removed)
            if len(free)!=len(added):raise AssertionError("128-slot conservation")
            for b in removed:b2s[b]=-1
            for b,s in zip(added,free):b2s[b]=s;s2b[s]=b
            blocks=s2b[:] if copy_all else added;slots=list(range(128)) if copy_all else free
        metadata_ns=time.perf_counter_ns()-started
        self.valid=False
        copied_at=time.perf_counter_ns()
        try:self._copy(blocks,slots,kbank,vbank)
        except BaseException:
            self.version=None
            raise
        payload_ns=time.perf_counter_ns()-copied_at
        self.block_to_slot=b2s;self.slot_to_block=s2b
        self.bits=current;self.version=version;self.valid=True
        self.check()
        return {"added":len(added),"removed":len(removed),"written":len(blocks),"full":full,"metadata_ms":metadata_ns/1e6,"payload_ms":payload_ns/1e6,"reason":"stale" if stale else ("threshold" if len(added)>self.threshold else ("forced" if force_full else ("copy_all" if copy_all else "delta")))}
    def check(self):
        if not self.valid or sorted(self.slot_to_block)!=sorted(i for i in range(256) if self.bits[i//64]&(1<<(i%64))):
            raise AssertionError("coverage")
        if len(set(self.slot_to_block))!=128:raise AssertionError("duplicate")
        for s,b in enumerate(self.slot_to_block):
            if self.block_to_slot[b]!=s:raise AssertionError("inverse mapping")
        for b in range(256):
            if self.block_to_slot[b]>=0 and self.slot_to_block[self.block_to_slot[b]]!=b:raise AssertionError("inverse")
    def refresh_dynamic(self,k_dynamic,v_dynamic):
        if not self.valid:raise RuntimeError("invalid cache")
        if k_dynamic.ndim!=2 or k_dynamic.shape[1]!=256 or v_dynamic.shape!=k_dynamic.shape or k_dynamic.shape[0]>5180:
            raise ValueError("dynamic tail shape")
        self.active_tokens=2048+k_dynamic.shape[0];self.k[2048:self.active_tokens].copy_(k_dynamic);self.v[2048:self.active_tokens].copy_(v_dynamic)
    def strict_condition(self):
        ids=torch.from_numpy(BLOCK_TOKENS[np.asarray(self.slot_to_block)].reshape(-1))
        order=torch.argsort(ids)
        return self.k[:2048].index_select(0,order),self.v[:2048].index_select(0,order)
def full_same_order(slot_to_block,kbank,vbank,k_dynamic,v_dynamic):
    k=torch.empty((7228,256));v=torch.empty((7228,256))
    source=TOKENS[torch.tensor(slot_to_block,dtype=torch.long)].reshape(-1)
    k[:2048].copy_(kbank.index_select(0,source))
    v[:2048].copy_(vbank.index_select(0,source))
    k[2048:].copy_(k_dynamic);v[2048:].copy_(v_dynamic)
    return k,v
def direct_sorted(ids,kbank,vbank,k_dynamic,v_dynamic):
    source=TOKENS[torch.tensor(sorted(int(x) for x in ids),dtype=torch.long)].reshape(-1).sort().values
    return (torch.cat((kbank.index_select(0,source),k_dynamic)),
            torch.cat((vbank.index_select(0,source),v_dynamic)))
