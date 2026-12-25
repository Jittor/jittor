"""Source-owned online-softmax fused narrow inference kernel for HCU Triton.

This module is deliberately imported only after the optional real HCU
compiler has been discovered. Compilation is via ASTSource, not JIT launch.
No Torch or external FlashAttention package is imported or linked.
"""
import triton
import triton.language as tl


@triton.jit
def fused_attention(Q, K, V, O, length, dim, group, log2_scale,
                    BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    VISIT: tl.constexpr, CAUSAL: tl.constexpr,
                    ALIGNED_LENGTH: tl.constexpr, EXACT_DIM: tl.constexpr,
                    STATIC_GROUP: tl.constexpr, STATIC_SCALE: tl.constexpr,
                    STATIC_DIM: tl.constexpr, TOKEN_HEADS: tl.constexpr,
                    TOKEN_OUTPUT: tl.constexpr, KEY_LENGTH: tl.constexpr):
    # Aligned tiles retain constant addressing and loop bounds. Odd tails
    # still reuse a runtime-geometry artifact instead of compiling for each L.
    if ALIGNED_LENGTH:
        length = ALIGNED_LENGTH
        group = STATIC_GROUP
    if STATIC_DIM:
        dim = STATIC_DIM
        log2_scale = STATIC_SCALE
    elif EXACT_DIM:
        dim = BD
        log2_scale = STATIC_SCALE
    qm = tl.program_id(0)
    bh = tl.program_id(1)
    m = qm * BM + tl.arange(0, BM)
    # Use a 64-channel dot and a 16- or 32-channel tail instead of a
    # 128-channel padded dot. Both output fragments share one softmax.
    SPLIT: tl.constexpr = not CAUSAL and BD == 128 and 64 < STATIC_DIM <= 96
    MAIN: tl.constexpr = 64 if SPLIT else BD
    REST: tl.constexpr = 16 if STATIC_DIM <= 80 else 32
    dd = tl.arange(0, MAIN)
    key_length = KEY_LENGTH if KEY_LENGTH else length
    base = bh * length * dim
    # Divisibility of Hq by group makes this flattened index correct across
    # both batch and head boundaries (including GQA ratios other than two).
    kv_base = (bh // group) * key_length * dim
    row_stride = dim
    q_base = base
    if TOKEN_HEADS:
        row_stride = TOKEN_HEADS * dim
        batch = bh // TOKEN_HEADS
        head = bh % TOKEN_HEADS
        q_base = batch * length * row_stride + head * dim
        kv_base = batch * key_length * row_stride + head * dim
    q = tl.load(Q + q_base + m[:, None] * row_stride + dd[None, :],
                mask=(m[:, None] < length) & (dd[None, :] < dim), other=0)
    if SPLIT:
        tail_d = MAIN + tl.arange(0, REST)
        qt = tl.load(Q + q_base + m[:, None] * row_stride + tail_d[None, :],
                     mask=(m[:, None] < length) & (tail_d[None, :] < dim), other=0)
        tail = tl.full((BM, REST), 0.0, tl.float32)
    row_max = tl.full((BM,), float("-inf"), tl.float32)
    row_sum = tl.full((BM,), 0.0, tl.float32)
    accum = tl.full((BM, MAIN), 0.0, tl.float32)
    # Masked probabilities multiplying nonfinite V are observable. Visit
    # exactly the vendor fused kernel's logical tile, then mask the triangle.
    if CAUSAL:
        end = tl.minimum(length, tl.cdiv((qm + 1) * BM, VISIT) * VISIT)
    else:
        end = key_length
    for start_n in range(0, end, BN):
        n = start_n + tl.arange(0, BN)
        k = tl.load(K + kv_base + dd[:, None] + n[None, :] * row_stride,
                    mask=(n[None, :] < key_length) & (dd[:, None] < dim), other=0)
        score = tl.dot(q, k)
        if SPLIT:
            kt = tl.load(K + kv_base + tail_d[:, None] + n[None, :] * row_stride,
                         mask=(n[None, :] < key_length) & (tail_d[:, None] < dim), other=0)
            score = tl.dot(qt, kt, score)
        score *= log2_scale
        valid = n[None, :] < key_length
        if CAUSAL:
            valid = valid & (m[:, None] >= n[None, :])
        score = tl.where(valid, score, float("-inf"))
        new_max = tl.maximum(row_max, tl.max(score, 1))
        norm_max = new_max
        if KEY_LENGTH:
            norm_max = tl.where(new_max == float('-inf'), 0., new_max)
        elif BN == 32:
            # Splitting the first logical 64-key tile must not introduce
            # -Inf - -Inf if only its first half lacks a finite score.
            # Keep the running max at -Inf: an entirely -Inf logical tile
            # still produces NaN when the second half is processed.
            norm_max = tl.where((start_n == 0) & (new_max == float('-inf')), 0., new_max)
        alpha = tl.math.exp2(row_max - norm_max)
        prob = tl.math.exp2(score - norm_max[:, None])
        v = tl.load(V + kv_base + n[:, None] * row_stride + dd[None, :],
                    mask=(n[:, None] < key_length) & (dd[None, :] < dim), other=0)
        accum = accum * alpha[:, None] + tl.dot(prob.to(v.dtype), v)
        if SPLIT:
            vt = tl.load(V + kv_base + n[:, None] * row_stride + tail_d[None, :],
                         mask=(n[:, None] < key_length) & (tail_d[None, :] < dim), other=0)
            tail = tail * alpha[:, None] + tl.dot(prob.to(vt.dtype), vt)
        row_sum = row_sum * alpha + tl.sum(prob, 1)
        row_max = new_max
    output_base = q_base if TOKEN_OUTPUT else base
    output_row_stride = row_stride if TOKEN_OUTPUT else dim
    tl.store(O + output_base + m[:, None] * output_row_stride + dd[None, :], accum / row_sum[:, None],
             mask=(m[:, None] < length) & (dd[None, :] < dim))
    if SPLIT:
        tl.store(O + output_base + m[:, None] * output_row_stride + tail_d[None, :],
                 tail / row_sum[:, None], mask=(m[:, None] < length) & (tail_d[None, :] < dim))


# Fully resident key tile for short, noncausal narrow inputs. Keep both
# products and the softmax reduction in FP32; narrow unnormalized weights
# match the existing fused inference policy. Independent outer strides
# admit packed token-major Q/K/V and return token-major output.
@triton.jit
def fused_short_attention(Q,K,V,O,L,H,QBS,QHS,QLS,KBS,KHS,KLS,VBS,VHS,VLS,
                    D:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BD:tl.constexpr,SCALE:tl.constexpr):
    qm = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    rows = qm*BM + tl.arange(0,BM)
    cols = tl.arange(0,BN)
    dd = tl.arange(0,BD)
    q = tl.load(Q+b*QBS+h*QHS+rows[:,None]*QLS+dd[None,:],(rows[:,None]<L)&(dd[None,:]<D),other=0)
    k = tl.load(K+b*KBS+h*KHS+dd[:,None]+cols[None,:]*KLS,(cols[None,:]<L)&(dd[:,None]<D),other=0)
    score = tl.dot(q,k)*SCALE
    score = tl.where(cols[None,:]<L,score,float('-inf'))
    prob = tl.math.exp2(score-tl.max(score,1)[:,None])
    value = tl.load(V+b*VBS+h*VHS+cols[:,None]*VLS+dd[None,:],(cols[:,None]<L)&(dd[None,:]<D),other=0)
    out = tl.dot(prob.to(value.dtype),value) / tl.sum(prob,1)[:,None]
    tl.store(O+((b*L+rows[:,None])*H+h)*D+dd[None,:],out,(rows[:,None]<L)&(dd[None,:]<D))
