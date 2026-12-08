"""FP32 indexed full attention; stable disjoint-KV partials and raw recent logits."""
import triton
import triton.language as tl

@triton.jit
def attention(Q,K,V,IDs,Starts,Lens,Part,Lse,Recent,
              NQ:tl.constexpr,NP:tl.constexpr,BQ:tl.constexpr,BN:tl.constexpr,
              PREC:tl.constexpr):
    qi=tl.program_id(0)*BQ+tl.arange(0,BQ)
    part=tl.program_id(1)
    d=tl.arange(0,256)
    q=tl.load(Q+qi[:,None]*256+d[None,:],qi[:,None]<NQ,0)
    start=tl.load(Starts+part)
    length=tl.load(Lens+part)
    m=tl.full((BQ,),float("-inf"),tl.float32)
    l=tl.zeros((BQ,),tl.float32)
    acc=tl.zeros((BQ,256),tl.float32)
    for off in range(0,tl.cdiv(length,BN)):
        j=off*BN+tl.arange(0,BN)
        ix=tl.load(IDs+start+j,j<length,0)
        k=tl.load(K+ix[None,:]*256+d[:,None],j[None,:]<length,0)
        s=tl.dot(q,k,input_precision=PREC)*(1.0/16)
        s=tl.where(j[None,:]<length,s,float("-inf"))
        ri=ix-5116
        tl.store(Recent+qi[:,None]*4096+ri[None,:],s,
                 (qi[:,None]<NQ)&(j[None,:]<length)&(ri[None,:]>=0)&(ri[None,:]<4096))
        nm=tl.maximum(m,tl.max(s,1))
        a=tl.exp(m-nm)
        p=tl.exp(s-nm[:,None])
        v=tl.load(V+ix[:,None]*256+d[None,:],j[:,None]<length,0)
        acc=acc*a[:,None]+tl.dot(p,v,input_precision=PREC)
        l=l*a+tl.sum(p,1)
        m=nm
    tl.store(Part+(part*NQ+qi[:,None])*256+d[None,:],acc/l[:,None],qi[:,None]<NQ)
    tl.store(Lse+part*NQ+qi,m+tl.log(l),qi<NQ)

@triton.jit
def merge(Part,Lse,Out,NQ:tl.constexpr,NP:tl.constexpr,P2:tl.constexpr):
    qi=tl.program_id(0)
    p=tl.arange(0,P2)
    d=tl.arange(0,256)
    ls=tl.load(Lse+p*NQ+qi,p<NP,float("-inf"))
    m=tl.max(ls,0)
    w=tl.exp(ls-m)
    a=tl.load(Part+(p[:,None]*NQ+qi)*256+d[None,:],p[:,None]<NP,0)
    v=tl.sum(a*w[:,None],0)/tl.sum(w,0)
    tl.store(Out+qi*256+d,v)

@triton.jit
def attention_chunkd(Q,K,V,IDs,Starts,Lens,Part,Lse,Recent,
              NQ:tl.constexpr,NP:tl.constexpr,BQ:tl.constexpr,BN:tl.constexpr,
              PREC:tl.constexpr):
    qi=tl.program_id(0)*BQ+tl.arange(0,BQ)
    part=tl.program_id(1)
    d=tl.arange(0,256)
    dc=tl.arange(0,64)
    start=tl.load(Starts+part)
    length=tl.load(Lens+part)
    m=tl.full((BQ,),float("-inf"),tl.float32)
    l=tl.zeros((BQ,),tl.float32)
    acc=tl.zeros((BQ,256),tl.float32)
    for off in range(0,tl.cdiv(length,BN)):
        j=off*BN+tl.arange(0,BN)
        ix=tl.load(IDs+start+j,j<length,0)
        s=tl.zeros((BQ,BN),tl.float32)
        for dd in tl.static_range(4):
            q=tl.load(Q+qi[:,None]*256+dd*64+dc[None,:],qi[:,None]<NQ,0)
            k=tl.load(K+ix[None,:]*256+dd*64+dc[:,None],j[None,:]<length,0)
            s+=tl.dot(q,k,input_precision=PREC)
        s=s*(1.0/16)
        s=tl.where(j[None,:]<length,s,float("-inf"))
        ri=ix-5116
        tl.store(Recent+qi[:,None]*4096+ri[None,:],s,
                 (qi[:,None]<NQ)&(j[None,:]<length)&(ri[None,:]>=0)&(ri[None,:]<4096))
        nm=tl.maximum(m,tl.max(s,1))
        a=tl.exp(m-nm)
        p=tl.exp(s-nm[:,None])
        v=tl.load(V+ix[:,None]*256+d[None,:],j[:,None]<length,0)
        acc=acc*a[:,None]+tl.dot(p,v,input_precision=PREC)
        l=l*a+tl.sum(p,1)
        m=nm
    tl.store(Part+(part*NQ+qi[:,None])*256+d[None,:],acc/l[:,None],qi[:,None]<NQ)
    tl.store(Lse+part*NQ+qi,m+tl.log(l),qi<NQ)
