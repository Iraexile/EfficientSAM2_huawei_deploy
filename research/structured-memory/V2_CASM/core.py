"""SM3-B portable data contracts with real preallocated NumPy byte buffers.

Offsets/capacities are bytes. Selection offsets are uint32 token rows. Fences
are PC simulations, not a Vulkan synchronization implementation. Single writer.
"""
from dataclasses import dataclass, field
import time
import numpy as np
from casm import signatures, counting_layout, intervals, GRAY

class ContractError(RuntimeError): pass
class CapacityError(ContractError): pass
class StaleHandle(ContractError): pass

@dataclass(frozen=True)
class Handle:
    epoch: int
    pool: str
    block: int
    generation: int

@dataclass
class Block:
    handle: Handle
    object_id: int
    frame_id: int
    base_bytes: int
    capacity_bytes: int
    payload_bytes: int
    valid_tokens: int
    refs: set = field(default_factory=set)
    full_refs: set = field(default_factory=set)
    pins: int = 0
    state: str = 'LIVE'
    @property
    def reference_count(self):return len(self.refs)

@dataclass(frozen=True)
class EpochContract:
    smr_policy: str = 'topk'
    set_drop_ratio: float = 0.95
    mtp_theta: float = 0.5
    objects: int = 1
    prompts: int = 1
    stride: int = 1
    reverse: bool = False
    frame_prune: bool = False
    memory_filter: bool = False

class PagePool:
    def __init__(self, name, capacity_bytes, page_bytes=4096, trace=None):
        if capacity_bytes % page_bytes: raise ValueError('capacity must be page aligned')
        self.name=name; self.page=page_bytes
        self.buffer=np.zeros(capacity_bytes,dtype=np.uint8)  # actual owned allocation
        self.used=np.zeros(capacity_bytes//page_bytes,dtype=bool)
        self.blocks={};self.generations={};self.serial=0;self.peak_payload=0;self.peak_occupied=0
        self.trace=trace if trace is not None else []
    def log(self,op,b=None,**extra):
        self.trace.append(dict(seq=len(self.trace),pool=self.name,op=op,block=b.handle.block if b else -1,
            generation=b.handle.generation if b else -1,epoch=b.handle.epoch if b else -1,
            frame=b.frame_id if b else -1,**extra))
    def allocate(self,epoch,obj,frame,tokens):
        begin=time.perf_counter_ns()
        if tokens<0:raise ContractError('negative tokens')
        need=max(1,(tokens*256+self.page-1)//self.page)
        start=None;run=0
        for i,busy in enumerate(self.used):
            run=0 if busy else run+1
            if run==need:start=i-need+1;break
        if start is None:
            self.log('CAPACITY_EXHAUSTED',requested_pages=need);raise CapacityError(self.name)
        self.used[start:start+need]=True
        generation=self.generations.get(start,0)+1;self.generations[start]=generation
        h=Handle(epoch,self.name,start,generation)
        b=Block(h,obj,frame,start*self.page,need*self.page,tokens*256,tokens)
        self.blocks[start]=b;self.log('ALLOCATE',b,allocator_ns=time.perf_counter_ns()-begin)
        metrics=self.accounting();self.peak_payload=max(self.peak_payload,metrics['payload_bytes']);self.peak_occupied=max(self.peak_occupied,metrics['occupied_bytes'])
        return h
    def resolve(self,h,epoch=None,retired=False):
        b=self.blocks.get(h.block)
        if h.pool!=self.name or b is None or b.handle!=h or (epoch is not None and h.epoch!=epoch):raise StaleHandle(str(h))
        if b.state!='LIVE' and not retired:raise StaleHandle('retired block')
        return b
    def rows(self,h,epoch=None):
        b=self.resolve(h,epoch)
        return self.buffer[b.base_bytes:b.base_bytes+b.payload_bytes].view(np.float32).reshape(b.valid_tokens,64)
    def pin(self,h):self.resolve(h).pins+=1;self.log('PIN',self.resolve(h))
    def unpin(self,h):
        b=self.resolve(h,retired=True)
        if not b.pins:raise ContractError('duplicate unpin')
        b.pins-=1;self.log('UNPIN',b)
    def retain(self,h,full=False):
        b=self.resolve(h);self.serial+=1;ticket=self.serial;b.refs.add(ticket)
        if full:b.full_refs.add(ticket)
        self.log('RETAIN_FULL' if full else 'RETAIN',b,ticket=ticket);return ticket
    def release(self,h,ticket):
        b=self.resolve(h,retired=True)
        if ticket not in b.refs:raise ContractError('duplicate or wrong release')
        b.refs.remove(ticket);b.full_refs.discard(ticket);self.log('RELEASE',b,ticket=ticket)
    def retire(self,h):
        b=self.resolve(h)
        if b.pins:raise ContractError('pinned block')
        b.state='RETIRED';self.log('RETIRE',b)
    def collect(self):
        for start,b in list(self.blocks.items()):
            if b.state=='RETIRED' and not b.refs and not b.pins:
                self.used[start:start+b.capacity_bytes//self.page]=False
                self.buffer[b.base_bytes:b.base_bytes+b.capacity_bytes]=0xDD  # poison reclaimed bytes
                self.log('RECYCLE',b);del self.blocks[start]
    def accounting(self):
        lengths=[];run=0
        for u in np.r_[self.used,True]:
            if not u:run+=1
            elif run:lengths.append(run);run=0
        payload=sum(b.payload_bytes for b in self.blocks.values());occupied=int(self.used.sum())*self.page
        free=self.buffer.nbytes-occupied;largest=max(lengths,default=0)*self.page
        return dict(payload_bytes=payload,occupied_bytes=occupied,capacity_bytes=self.buffer.nbytes,
            internal_fragmentation_bytes=occupied-payload,free_bytes=free,largest_free_bytes=largest,
            external_fragmentation_bytes=free-largest,live_blocks=len(self.blocks),peak_payload_bytes=self.peak_payload,
            peak_occupied_bytes=self.peak_occupied)

@dataclass(frozen=True)
class Selection:
    handle: Handle
    token_ids: np.ndarray
    signature: np.ndarray
    strict: tuple
    segments: tuple
    build_ns: int
    index_build_ns: int
    full_scan_tokens: int
    def nbytes(self):
        return self.token_ids.nbytes+self.signature.nbytes+sum(x.nbytes for x in self.strict)+sum(x.nbytes for x in self.segments)

def make_selection(h,masks,layout):
    start=time.perf_counter_ns();masks=np.asarray(masks,dtype=bool)
    if masks.shape!=(4,4096):raise ContractError('four 4096-token masks required')
    sig=signatures(masks)
    if layout=='A_dense':order=np.arange(4096,dtype=np.uint32)
    elif layout=='B_union':order=np.flatnonzero(sig).astype(np.uint32)
    elif layout in ('D_binary','E_gray'):
        allids,off=counting_layout(sig,16)
        groups=range(1,16) if layout=='D_binary' else GRAY
        order=np.concatenate([allids[off[g]:off[g+1]] for g in groups]).astype(np.uint32)
    elif layout=='F_independent':order=np.concatenate([np.flatnonzero(x) for x in masks]).astype(np.uint32)
    else:raise ContractError('unknown layout')
    signature_ns=time.perf_counter_ns()-start;start=time.perf_counter_ns()
    strict=[];segments=[];inverse=np.full(4096,-1,dtype=np.int32)
    if layout!='F_independent':inverse[order]=np.arange(len(order))
    cursor=0
    for l in range(4):
        ids=np.flatnonzero(masks[l])
        if layout=='F_independent':
            slots=np.arange(cursor,cursor+len(ids),dtype=np.uint32);cursor+=len(ids)
            seg=np.array([[int(slots[0]),len(slots)]],dtype=np.uint32) if len(ids) else np.empty((0,2),np.uint32)
        else:
            slots=inverse[ids].astype(np.uint32)
            starts,lens=intervals(masks[l,order]);seg=np.array(list(zip(starts,lens)),dtype=np.uint32).reshape(-1,2)
        if not np.array_equal(order[slots],ids):raise ContractError('invalid strict mapping')
        strict.append(slots);segments.append(seg)
    index_ns=time.perf_counter_ns()-start
    arrays=[order,sig[order],*strict,*segments]
    for a in arrays:a.flags.writeable=False
    return Selection(h,arrays[0],arrays[1],tuple(strict),tuple(segments),signature_ns,index_ns,4096)

@dataclass(frozen=True)
class FrameView:
    handle: Handle
    selection: object = None

class EpochManager:
    def __init__(self,layout='E_gray',dense_bytes=8*2**20,compact_bytes=8*2**20,smr_policy='topk',**contract):
        supported=dict(objects=1,prompts=1,stride=1,reverse=False,frame_prune=False,memory_filter=False)
        if any(k not in supported or v!=supported[k] for k,v in contract.items()):raise ContractError('unsupported epoch contract')
        if layout not in ('A_dense','B_union','D_binary','E_gray','F_independent'):raise ContractError('layout')
        if smr_policy not in ('topk','mtp'):raise ContractError('original SMR policy')
        self._contract=EpochContract(smr_policy=smr_policy,**contract)
        self.layout=layout;self.epoch=1;self.current=0;self.closed=False;self.trace=[]
        self.pools={'dense':PagePool('dense',dense_bytes,trace=self.trace),'compact':PagePool('compact',compact_bytes,trace=self.trace)}
        self.frames={};self.masks={};self.read_cost=[];self.migrations=[];self.mask_builds=0;self.index_builds=0;self.retired_frames=set()
        self.fences={};self.next_fence=0
    @property
    def contract(self):return self._contract
    def validate_parameters(self,contract):
        if contract!=self._contract:raise ContractError('SMR parameters changed inside epoch')
    def guard(self):
        if self.closed:raise ContractError('epoch closed')
    def begin(self,t):
        self.guard()
        if t!=self.current+1:raise ContractError('continuous forward only')
        self.current=t
    def unsupported(self,operation):raise ContractError('unsupported in epoch: '+operation)
    def insert(self,frame,feature):
        self.guard()
        if frame!=self.current or frame in self.frames or frame in self.retired_frames:raise ContractError('new current frame only')
        a=np.asarray(feature)
        if a.shape!=(4096,64) or a.dtype!=np.float32:raise ContractError('feature ABI float32 [4096,64]')
        pool=self.pools['dense'];h=pool.allocate(self.epoch,0,frame,4096)
        pool.rows(h,self.epoch)[:]=a
        if frame==0:pool.pin(h)
        self.frames[frame]=FrameView(h)
    def resolve(self,frame,selection=None):
        self.guard()
        if frame not in self.frames:raise StaleHandle('missing/retired frame')
        view=self.frames[frame];self.pools[view.handle.pool].resolve(view.handle,self.epoch)
        if selection is not None and (selection is not view.selection or selection.handle!=view.handle):raise StaleHandle('stale Selection Table')
        return view
    def freeze_masks(self,frame,generated_at,masks,source_handle=None):
        if generated_at!=self.current or generated_at!=frame+1:raise ContractError('mask frame mismatch')
        view=self.resolve(frame)
        if source_handle is not None and source_handle!=view.handle:raise StaleHandle('mask source epoch/generation')
        if frame==0 or frame in self.masks:raise ContractError('immutable masks / prompt')
        a=np.array(masks,dtype=bool,copy=True)
        if a.shape!=(4,4096):raise ContractError('mask shape')
        a.flags.writeable=False;self.masks[frame]=(view.handle,a)
    def block_table(self):
        rows=[]
        for frame,v in self.frames.items():
            b=self.pools[v.handle.pool].resolve(v.handle,self.epoch)
            rows.append(dict(epoch_id=b.handle.epoch,object_id=b.object_id,frame_id=frame,block_id=b.handle.block,
                pool_id=b.handle.pool,base_offset_bytes=b.base_bytes,capacity_bytes=b.capacity_bytes,
                valid_tokens=b.valid_tokens,generation=b.handle.generation,reference_count=b.reference_count,
                state=b.state,pin_count=b.pins,selection_present=v.selection is not None))
        return rows
    def submit_read(self,frame,full=False):
        view=self.resolve(frame);pool=self.pools[view.handle.pool]
        if full and view.handle.pool!='dense':raise ContractError('cannot restore Dense from Compact')
        ticket=pool.retain(view.handle,full);self.next_fence+=1;fence=self.next_fence
        self.fences[fence]=(view.handle,ticket);return fence
    def signal(self,fence):
        if fence not in self.fences:raise ContractError('duplicate/unknown fence')
        h,ticket=self.fences.pop(fence);self.pools[h.pool].release(h,ticket)
        for p in self.pools.values():p.collect()
    def compact(self,frame,fail_at=None):
        self.guard();v=self.resolve(frame)
        if frame==0 or self.current<max(7,frame+2) or self.current>=frame+7:raise ContractError('unsafe compression boundary')
        if v.selection is not None:return False
        if frame not in self.masks or self.masks[frame][0]!=v.handle:raise StaleHandle('mask generation mismatch')
        oldpool=self.pools[v.handle.pool];old=oldpool.resolve(v.handle,self.epoch)
        if old.full_refs:raise ContractError('full reads not complete')
        if old.pins:raise ContractError('pinned')
        t=time.perf_counter_ns();masks=self.masks[frame][1]
        if self.layout=='A_dense':
            sel=make_selection(v.handle,masks,self.layout)
            self.frames[frame]=FrameView(v.handle,sel);self.mask_builds+=1;self.index_builds+=1;return True
        sizing_start=time.perf_counter_ns()
        tokens=int(masks.sum()) if self.layout=='F_independent' else int(np.any(masks,axis=0).sum())
        sizing_ns=time.perf_counter_ns()-sizing_start
        pool=self.pools['compact'];new=None
        try:
            new=pool.allocate(self.epoch,0,frame,tokens)
            if fail_at=='allocated':raise ContractError('injected allocation-stage failure')
            sel=make_selection(new,masks,self.layout)
            if fail_at=='indexed':raise ContractError('injected index-stage failure')
            moved=time.perf_counter_ns();source=oldpool.rows(v.handle,self.epoch)
            payload=source[sel.token_ids]  # explicit temporary migration payload
            pool.rows(new,self.epoch)[:]=payload
            move_ns=time.perf_counter_ns()-moved
            if not np.array_equal(pool.rows(new),payload):raise ContractError('copy validation')
            self.trace.append(dict(seq=len(self.trace),op='MIGRATION_READY',frame=frame,
                live_payload_bytes=sum(p.accounting()['payload_bytes'] for p in self.pools.values()),
                occupied_bytes=sum(p.accounting()['occupied_bytes'] for p in self.pools.values()),
                temporary_payload_bytes=payload.nbytes))
            if fail_at in ('copied','publish'):raise ContractError('injected pre-publication failure')
            final=Selection(new,sel.token_ids,sel.signature,sel.strict,sel.segments,sel.build_ns,sel.index_build_ns,sel.full_scan_tokens)
            self.frames[frame]=FrameView(new,final)  # one publication of block+selection
            oldpool.retire(v.handle);oldpool.collect()
            self.mask_builds+=1;self.index_builds+=1
            self.migrations.append(dict(frame=frame,sizing_ns=sizing_ns,signature_ns=sel.build_ns,index_ns=sel.index_build_ns,
                migration_ns=move_ns,total_ns=time.perf_counter_ns()-t,migrated_bytes=payload.nbytes,
                temporary_copy_bytes=payload.nbytes,old_dense_bytes=old.payload_bytes,new_compact_bytes=payload.nbytes,
                combined_page_occupancy_upper_bytes=old.capacity_bytes+pool.resolve(new).capacity_bytes))
            return True
        except Exception:
            if new is not None:pool.retire(new);pool.collect()
            self.trace.append(dict(seq=len(self.trace),op='MIGRATION_ROLLBACK',frame=frame))
            raise
    def read(self,frame,layer=None,mode='strict',selection=None):
        v=self.resolve(frame,selection);pool=self.pools[v.handle.pool];source=pool.rows(v.handle,self.epoch)
        start=time.perf_counter_ns()
        if layer is None:
            if v.handle.pool!='dense' or source.shape!=(4096,64):raise ContractError('full read of Compact')
            data=source.copy();ids=np.arange(4096,dtype=np.uint32);ops=1;kind='full'
        else:
            sel=v.selection
            if sel is None:raise ContractError('sparse view not built')
            if layer not in range(4):raise ContractError('layer')
            if mode=='strict':
                slots=sel.strict[layer];data=source[slots];ids=sel.token_ids[slots].copy();ops=1;kind='strict'
            elif mode=='segment':
                seg=sel.segments[layer];n=len(sel.strict[layer]);data=np.empty((n,64),np.float32);ids=np.empty(n,np.uint32);cursor=0
                for offset,count in seg:
                    offset,count=int(offset),int(count)
                    np.copyto(data[cursor:cursor+count],source[offset:offset+count])
                    np.copyto(ids[cursor:cursor+count],sel.token_ids[offset:offset+count]);cursor+=count
                ops=len(seg);kind='segment'
            else:raise ContractError('read mode')
        self.read_cost.append(dict(frame=frame,layer=-1 if layer is None else layer,mode=kind,tokens=len(ids),feature_copy_calls=ops,
            feature_read_bytes=data.nbytes,feature_write_bytes=data.nbytes,read_ns=time.perf_counter_ns()-start,index_full_scans=0))
        return data,ids
    def retire(self,frame):
        v=self.resolve(frame)
        if self.current<frame+7:raise ContractError('premature retirement')
        self.pools[v.handle.pool].retire(v.handle);del self.frames[frame];self.masks.pop(frame,None);self.retired_frames.add(frame)
        for p in self.pools.values():p.collect()
    def destroy(self):
        for frame,v in list(self.frames.items()):
            pool=self.pools[v.handle.pool];b=pool.resolve(v.handle)
            while b.pins:pool.unpin(v.handle)
            pool.retire(v.handle)
        self.frames.clear();self.masks.clear();self.closed=True
        for p in self.pools.values():p.collect()
    def rebuild(self):
        if not self.closed or self.fences or any(p.blocks for p in self.pools.values()):raise ContractError('old epoch not drained')
        self.epoch+=1;self.current=0;self.closed=False;self.retired_frames.clear()

class PointerStore:
    """Separate bounded pointer lifecycle; frame0 pinned, newest 15 others."""
    def __init__(self,epoch=1):self.values={};self.epoch=epoch;self.active=True
    def validate(self,epoch=None):
        if not self.active or (epoch is not None and epoch!=self.epoch):raise StaleHandle('pointer epoch')
    def insert(self,frame,tokens):
        self.validate()
        a=np.array(tokens,dtype=np.float32,copy=True)
        if a.shape!=(4,64) or frame in self.values:raise ContractError('pointer ABI/duplicate')
        self.values[frame]=a
        for f in list(self.values):
            if f and f<frame-14:del self.values[f]
    def read(self,t,epoch=None):
        self.validate(epoch)
        ids=[0]+list(range(t-1,max(0,t-16),-1))
        return np.concatenate([self.values[f] for f in ids]),ids
    def destroy(self):self.values.clear();self.active=False

class PositionRebuilder:
    """Store one canonical spatial table and seven trained temporal vectors."""
    def __init__(self,spatial,temporal):
        self.spatial=np.array(spatial,dtype=np.float32,copy=True).reshape(4096,64)
        self.temporal=np.array(temporal,dtype=np.float32,copy=True).reshape(7,64)
    def read(self,frame,prediction,token_ids):
        index=6 if frame==0 else prediction-frame-1
        if frame and not 0<=index<=5:raise ContractError('age outside memory window')
        return np.add(self.spatial[token_ids],self.temporal[index],dtype=np.float32)
