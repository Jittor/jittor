"""Compile-only gfx928 FlashAttention training kernels (FP32 row state)."""
import triton
import triton.language as tl


@triton.jit
def _rows(X, b, h, r, d, bs, hs, rs, length):
    return tl.load(X + b*bs + h*hs + r[:, None]*rs + d[None, :],
                   r[:, None] < length, other=0)


@triton.jit
def flash_attn_fwd_train(Q,K,V,O,L,M,N,H,G,QBS,QHS,QRS,KBS,KHS,KRS,VBS,VHS,VRS,SCALE,
                         D:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,CAUSAL:tl.constexpr):
    block = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh//H, bh%H
    m = block*BM + tl.arange(0,BM)
    d = tl.arange(0,D)
    q = _rows(Q,b,h,m,d,QBS,QHS,QRS,M)
    mx = tl.full((BM,),float('-inf'),tl.float32)
    total = tl.full((BM,),0,tl.float32)
    acc = tl.full((BM,D),0,tl.float32)
    end = N
    if CAUSAL:
        end = tl.minimum(N,(block+1)*BM)
    for start in range(0,end,BN):
        n = start + tl.arange(0,BN)
        k = _rows(K,b,h//G,n,d,KBS,KHS,KRS,N)
        v = _rows(V,b,h//G,n,d,VBS,VHS,VRS,N)
        s = tl.dot(q,tl.trans(k)) * (SCALE*1.4426950408889634)
        valid = n[None,:] < N
        if CAUSAL:
            valid = valid & (m[:,None]>=n[None,:])
        s = tl.where(valid,s,float('-inf'))
        new = tl.maximum(mx,tl.max(s,1))
        norm_max = new
        if BN == 32:
            # Preserve normalization over the first logical 64-key tile
            # when the first half has only -Inf scores.
            split_first = (start == 0) & (end > BN)
            norm_max = tl.where(split_first & (new == float('-inf')), 0., new)
        alpha = tl.math.exp2(mx-norm_max)
        p = tl.math.exp2(s-norm_max[:,None])
        acc = acc*alpha[:,None] + tl.dot(p.to(v.dtype),v)
        total = total*alpha + tl.sum(p,1)
        mx = new
    # Output in token-major layout to keep the following projection a view.
    tl.store(O+((b*M+m[:,None])*H+h)*D+d[None,:],acc/total[:,None],m[:,None]<M)
    tl.store(L+bh*M+m,mx+tl.math.log2(total),m<M)


@triton.jit
def flash_attn_bwd_preprocess(O,DO,DELTA,M,H,OBS,OHS,ORS,DBS,DHS,DRS,
                              D:tl.constexpr,BM:tl.constexpr):
    bh=tl.program_id(1)
    b,h=bh//H,bh%H
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    d=tl.arange(0,D)
    o=_rows(O,b,h,m,d,OBS,OHS,ORS,M).to(tl.float32)
    dy=_rows(DO,b,h,m,d,DBS,DHS,DRS,M).to(tl.float32)
    tl.store(DELTA+bh*M+m,tl.sum(o*dy,1),m<M)


@triton.jit
def _prob(q,k,l,m,n,M,N,SCALE,CAUSAL:tl.constexpr):
    s=tl.dot(q,tl.trans(k))*(SCALE*1.4426950408889634)
    valid=(m[:,None]<M)&(n[None,:]<N)
    if CAUSAL:
        valid=valid & (m[:,None]>=n[None,:])
    return tl.math.exp2(tl.where(valid,s-l[:,None],float('-inf')))


@triton.jit
def flash_attn_bwd_dq(Q,K,V,DO,L,DELTA,DQ,M,N,H,G,QBS,QHS,QRS,KBS,KHS,KRS,VBS,VHS,VRS,DBS,DHS,DRS,SCALE,
                      D:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,CAUSAL:tl.constexpr):
    block=tl.program_id(0)
    bh=tl.program_id(1)
    b,h=bh//H,bh%H
    m=block*BM+tl.arange(0,BM)
    d=tl.arange(0,D)
    q=_rows(Q,b,h,m,d,QBS,QHS,QRS,M)
    dy=_rows(DO,b,h,m,d,DBS,DHS,DRS,M)
    l=tl.load(L+bh*M+m,m<M,other=0)
    delta=tl.load(DELTA+bh*M+m,m<M,other=0)
    acc=tl.full((BM,D),0,tl.float32)
    end=N
    if CAUSAL:
        end=tl.minimum(N,(block+1)*BM)
    for start in range(0,end,BN):
        n=start+tl.arange(0,BN)
        k=_rows(K,b,h//G,n,d,KBS,KHS,KRS,N)
        v=_rows(V,b,h//G,n,d,VBS,VHS,VRS,N)
        p=_prob(q,k,l,m,n,M,N,SCALE,CAUSAL)
        dp=tl.dot(dy,tl.trans(v))
        ds=p*(dp-delta[:,None])
        acc+=tl.dot(ds.to(k.dtype),k)
    tl.store(DQ+(bh*M+m[:,None])*D+d[None,:],acc*SCALE,m[:,None]<M)


@triton.jit
def flash_attn_bwd_dkdv(Q,K,V,DO,L,DELTA,DK,DV,M,N,H,G,QBS,QHS,QRS,KBS,KHS,KRS,VBS,VHS,VRS,DBS,DHS,DRS,SCALE,
                        D:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,CAUSAL:tl.constexpr):
    block=tl.program_id(0)
    bkh=tl.program_id(1)
    HK=H//G
    b,hk=bkh//HK,bkh%HK
    n=block*BN+tl.arange(0,BN)
    d=tl.arange(0,D)
    k=_rows(K,b,hk,n,d,KBS,KHS,KRS,N)
    v=_rows(V,b,hk,n,d,VBS,VHS,VRS,N)
    dk=tl.full((BN,D),0,tl.float32)
    dv=tl.full((BN,D),0,tl.float32)
    begin=0
    if CAUSAL:
        # Keep the original 64-key tile's causal query traversal even
        # when two independent owners now compute its dK/dV rows. A
        # masked probability times nonfinite Q or dO can be observable.
        begin=block*BN//64*64
    for g in range(G):
        h=hk*G+g
        bh=b*H+h
        for start in range(begin,M,BM):
            m=start+tl.arange(0,BM)
            q=_rows(Q,b,h,m,d,QBS,QHS,QRS,M)
            dy=_rows(DO,b,h,m,d,DBS,DHS,DRS,M)
            l=tl.load(L+bh*M+m,m<M,other=0)
            delta=tl.load(DELTA+bh*M+m,m<M,other=0)
            p=_prob(q,k,l,m,n,M,N,SCALE,CAUSAL)
            dp=tl.dot(dy,tl.trans(v))
            ds=p*(dp-delta[:,None])
            dk+=tl.dot(tl.trans(ds.to(q.dtype)),q)
            dv+=tl.dot(tl.trans(p.to(dy.dtype)),dy)
    tl.store(DK+(bkh*N+n[:,None])*D+d[None,:],dk*SCALE,n[:,None]<N)
    tl.store(DV+(bkh*N+n[:,None])*D+d[None,:],dv,n[:,None]<N)
