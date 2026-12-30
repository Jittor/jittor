"""Compile-only gfx928 FlashAttention training kernels (FP32 row state)."""
import triton
import triton.language as tl


@triton.jit
def _rows(X, b, h, r, d, bs, hs, rs, length, FULL:tl.constexpr=False):
    off = (b.to(tl.int64)*bs + h.to(tl.int64)*hs
           + r.to(tl.int64)[:, None]*rs + d[None, :])
    ptr = X + off
    if FULL:
        return tl.load(ptr)
    return tl.load(ptr, r[:, None] < length, other=0)


@triton.jit
def _fwd_step(q,K,V,b,hk,m,d,N,KBS,KHS,KRS,VBS,VHS,VRS,SCALE,start,end,mx,total,acc,BN:tl.constexpr,CAUSAL:tl.constexpr,FULL:tl.constexpr):
    n = start + tl.arange(0,BN)
    k = _rows(K,b,hk,n,d,KBS,KHS,KRS,N,FULL)
    v = _rows(V,b,hk,n,d,VBS,VHS,VRS,N,FULL)
    s = tl.dot(q,tl.trans(k)) * (SCALE*1.4426950408889634)
    if not FULL:
        valid = n[None,:] < N
        if CAUSAL:
            valid = valid & (m[:,None]>=n[None,:])
        s = tl.where(valid,s,float('-inf'))
    new = tl.maximum(mx,tl.max(s,1))
    norm_max = new
    if BN < 64:
        # Preserve normalization over the first logical 64-key tile
        # when its leading subtiles have only -Inf scores.
        split_first = (start + BN < 64) & (end > start + BN)
        norm_max = tl.where(split_first & (new == float('-inf')), 0., new)
    alpha = tl.math.exp2(mx-norm_max)
    p = tl.math.exp2(s-norm_max[:,None])
    acc = acc*alpha[:,None] + tl.dot(p.to(v.dtype),v)
    total = total*alpha + tl.sum(p,1)
    mx = new
    return mx,total,acc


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
        end = tl.minimum(N,(block*BM//64+1)*64)
    interior = N//BN*BN
    if CAUSAL:
        interior = tl.minimum(interior,block*BM//BN*BN)
    for start in range(0,interior,BN):
        mx,total,acc = _fwd_step(q,K,V,b,h//G,m,d,N,KBS,KHS,KRS,VBS,VHS,VRS,SCALE,start,end,mx,total,acc,BN,CAUSAL,True)
    for start in range(interior,end,BN):
        mx,total,acc = _fwd_step(q,K,V,b,h//G,m,d,N,KBS,KHS,KRS,VBS,VHS,VRS,SCALE,start,end,mx,total,acc,BN,CAUSAL,False)
    # Output in token-major layout to keep the following projection a view.
    o_off = ((b.to(tl.int64)*M+m[:,None])*H+h)*D+d[None,:]
    row_off = bh.to(tl.int64)*M+m
    tl.store(O+o_off,acc/total[:,None],m[:,None]<M)
    tl.store(L+row_off,mx+tl.math.log2(total),m<M)


@triton.jit
def flash_attn_bwd_preprocess(O,DO,DELTA,M,H,OBS,OHS,ORS,DBS,DHS,DRS,
                              D:tl.constexpr,BM:tl.constexpr):
    bh=tl.program_id(1)
    b,h=bh//H,bh%H
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    d=tl.arange(0,D)
    o=_rows(O,b,h,m,d,OBS,OHS,ORS,M).to(tl.float32)
    dy=_rows(DO,b,h,m,d,DBS,DHS,DRS,M).to(tl.float32)
    tl.store(DELTA+(bh.to(tl.int64)*M+m),tl.sum(o*dy,1),m<M)


@triton.jit
def _row_stats(q,K,b,hk,m,d,M,N,KBS,KHS,KRS,SCALE,k_end,BM:tl.constexpr,BN:tl.constexpr,CAUSAL:tl.constexpr):
    rmx=tl.full((BM,),float('-inf'),tl.float32)
    rtotal=tl.full((BM,),0.0,tl.float32)
    for k_start in range(0,k_end,BN):
        kn=k_start+tl.arange(0,BN)
        kk=_rows(K,b,hk,kn,d,KBS,KHS,KRS,N,False)
        s=tl.dot(q,tl.trans(kk))*(SCALE*1.4426950408889634)
        valid=(m[:,None]<M)&(kn[None,:]<N)
        if CAUSAL:
            valid=valid&(m[:,None]>=kn[None,:])
        s=tl.where(valid,s,float('-inf'))
        new_mx=tl.maximum(rmx,tl.max(s,1))
        norm_mx=new_mx
        if BN < 64:
            split_first=(k_start+BN<64)&(k_end>k_start+BN)
            norm_mx=tl.where(split_first&(new_mx==float('-inf')),0.,new_mx)
        alpha=tl.math.exp2(rmx-norm_mx)
        p=tl.math.exp2(s-norm_mx[:,None])
        rtotal=rtotal*alpha+tl.sum(p,1)
        rmx=new_mx
    return rmx,tl.math.log2(rtotal)


@triton.jit
def _prob(q,k,mx,log_total,m,n,M,N,SCALE,CAUSAL:tl.constexpr,FULL:tl.constexpr=False):
    s=tl.dot(q,tl.trans(k))*(SCALE*1.4426950408889634)
    s=(s-mx[:,None])-log_total[:,None]
    if not FULL:
        valid=(m[:,None]<M)&(n[None,:]<N)
        if CAUSAL:
            valid=valid & (m[:,None]>=n[None,:])
        s=tl.where(valid,s,float('-inf'))
    return tl.math.exp2(s)


@triton.jit
def _dq_step(q,dy,K,V,b,hk,m,d,mx,log_total,delta,M,N,KBS,KHS,KRS,VBS,VHS,VRS,SCALE,ds_scale,start,acc,BN:tl.constexpr,CAUSAL:tl.constexpr,FULL:tl.constexpr):
    n=start+tl.arange(0,BN)
    k=_rows(K,b,hk,n,d,KBS,KHS,KRS,N,FULL)
    v=_rows(V,b,hk,n,d,VBS,VHS,VRS,N,FULL)
    p=_prob(q,k,mx,log_total,m,n,M,N,SCALE,CAUSAL,FULL)
    dp=tl.dot(dy,tl.trans(v))
    ds=(p*(dp-delta[:,None]))*ds_scale
    acc+=tl.dot(ds.to(k.dtype),k)
    return acc


@triton.jit
def flash_attn_bwd_dq(Q,K,V,DO,L,DELTA,DQ,M,N,H,G,QBS,QHS,QRS,KBS,KHS,KRS,VBS,VHS,VRS,DBS,DHS,DRS,SCALE,
                      D:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,CAUSAL:tl.constexpr):
    block=tl.program_id(0)
    bh=tl.program_id(1)
    b,h=bh//H,bh%H
    m=block*BM+tl.arange(0,BM)
    d=tl.arange(0,D)
    q=_rows(Q,b,h,m,d,QBS,QHS,QRS,M)
    row_off=bh.to(tl.int64)*M+m
    l=tl.load(L+row_off,m<M,other=0)
    end=N
    if CAUSAL:
        end=tl.minimum(N,(block*BM//64+1)*64)
    mx=l
    log_total=tl.full((BM,),0.0,tl.float32)
    need=(m<M)&(tl.abs(l)>=4096.0)&(tl.abs(l)!=float('inf'))
    if tl.max(need.to(tl.int32),0)!=0:
        rmx,rlog=_row_stats(q,K,b,h//G,m,d,M,N,KBS,KHS,KRS,SCALE,end,BM,BN,CAUSAL)
        mx=tl.where(need,rmx,mx)
        log_total=tl.where(need,rlog,log_total)
    dy=_rows(DO,b,h,m,d,DBS,DHS,DRS,M)
    delta=tl.load(DELTA+row_off,m<M,other=0)
    acc=tl.full((BM,D),0,tl.float32)
    ds_scale=tl.minimum(tl.maximum(SCALE,0.015625),1.0)
    post_scale=SCALE/ds_scale
    interior=N//BN*BN
    if CAUSAL:
        interior=tl.minimum(interior,block*BM//BN*BN)
    for start in range(0,interior,BN):
        acc = _dq_step(q,dy,K,V,b,h//G,m,d,mx,log_total,delta,M,N,KBS,KHS,KRS,VBS,VHS,VRS,SCALE,ds_scale,start,acc,BN,CAUSAL,True)
    for start in range(interior,end,BN):
        acc = _dq_step(q,dy,K,V,b,h//G,m,d,mx,log_total,delta,M,N,KBS,KHS,KRS,VBS,VHS,VRS,SCALE,ds_scale,start,acc,BN,CAUSAL,False)
    dq_off=(bh.to(tl.int64)*M+m[:,None])*D+d[None,:]
    tl.store(DQ+dq_off,acc*post_scale,m[:,None]<M)


@triton.jit
def _dkdv_step(Q,K,DO,L,DELTA,k,v,b,h,hk,bh,n,d,M,N,QBS,QHS,QRS,KBS,KHS,KRS,DBS,DHS,DRS,SCALE,ds_scale,start,dk,dv,BM:tl.constexpr,BN:tl.constexpr,CAUSAL:tl.constexpr,FULL:tl.constexpr):
    m=start+tl.arange(0,BM)
    q=_rows(Q,b,h,m,d,QBS,QHS,QRS,M,FULL)
    row_off=bh.to(tl.int64)*M+m
    if FULL:
        l=tl.load(L+row_off)
    else:
        l=tl.load(L+row_off,m<M,other=0)
    mx=l
    log_total=tl.full((BM,),0.0,tl.float32)
    need=(m<M)&(tl.abs(l)>=4096.0)&(tl.abs(l)!=float('inf'))
    if tl.max(need.to(tl.int32),0)!=0:
        k_end=tl.minimum(N,((start+BM-1)//64+1)*64) if CAUSAL else N
        rmx,rlog=_row_stats(q,K,b,hk,m,d,M,N,KBS,KHS,KRS,SCALE,k_end,BM,BN,CAUSAL)
        mx=tl.where(need,rmx,mx)
        log_total=tl.where(need,rlog,log_total)
    dy=_rows(DO,b,h,m,d,DBS,DHS,DRS,M,FULL)
    if FULL:
        delta=tl.load(DELTA+row_off)
    else:
        delta=tl.load(DELTA+row_off,m<M,other=0)
    p=_prob(q,k,mx,log_total,m,n,M,N,SCALE,CAUSAL,FULL)
    dp=tl.dot(dy,tl.trans(v))
    ds=(p*(dp-delta[:,None]))*ds_scale
    dk+=tl.dot(tl.trans(ds.to(q.dtype)),q)
    dv+=tl.dot(tl.trans(p.to(dy.dtype)),dy)
    return dk,dv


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
    ds_scale=tl.minimum(tl.maximum(SCALE,0.015625),1.0)
    post_scale=SCALE/ds_scale
    begin=0
    if CAUSAL:
        # Keep the original 64-key tile's causal query traversal even
        # when two independent owners now compute its dK/dV rows. A
        # masked probability times nonfinite Q or dO can be observable.
        begin=block*BN//64*64
    for g in range(G):
        h=hk*G+g
        bh=b.to(tl.int64)*H+h
        interior_begin=begin
        if CAUSAL:
            interior_begin=tl.minimum(M,tl.cdiv((block+1)*BN,BM)*BM)
        interior_end=M//BM*BM
        for start in range(begin,interior_begin,BM):
            dk,dv = _dkdv_step(Q,K,DO,L,DELTA,k,v,b,h,hk,bh,n,d,M,N,QBS,QHS,QRS,KBS,KHS,KRS,DBS,DHS,DRS,SCALE,ds_scale,start,dk,dv,BM,BN,CAUSAL,False)
        for start in range(interior_begin,interior_end,BM):
            dk,dv = _dkdv_step(Q,K,DO,L,DELTA,k,v,b,h,hk,bh,n,d,M,N,QBS,QHS,QRS,KBS,KHS,KRS,DBS,DHS,DRS,SCALE,ds_scale,start,dk,dv,BM,BN,CAUSAL,True)
        for start in range(tl.maximum(interior_begin,interior_end),M,BM):
            dk,dv = _dkdv_step(Q,K,DO,L,DELTA,k,v,b,h,hk,bh,n,d,M,N,QBS,QHS,QRS,KBS,KHS,KRS,DBS,DHS,DRS,SCALE,ds_scale,start,dk,dv,BM,BN,CAUSAL,False)
    kv_off=(bkh.to(tl.int64)*N+n[:,None])*D+d[None,:]
    tl.store(DK+kv_off,dk*post_scale,n[:,None]<N)
    tl.store(DV+kv_off,dv,n[:,None]<N)
