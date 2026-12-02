"""Flash-attention as a CUDA kernel for `nn.scaled_dot_product_attention`.

`python/jittor/nn/functional/attention.py` has always asked
`try_dispatch("nn.scaled_dot_product_attention", ...)`. Nothing answered on
CUDA: `backends/acl/kernels/install.py:53` registers that name for Ascend and
only for Ascend, so every native call fell through to the math lowering, which
materialises an N x N score matrix. Measured on this tree, fp16, interleaved
medians: `0.0081s` against `0.0030s` on the MiniMax-H3 video VAE's attention
shape (`2x32x1797x1797x64`), i.e. **2.72x**; `1.14x` at 1024 tokens and `1.23x`
at 2048. The gap grows with sequence length, which is what O(N^2) memory
against O(N) predicts.

This registers the bridge that already builds the official flash-attention
kernels (`jittor.compat.shim.backends.flash_attention`) under that name, so
`jt.nn.scaled_dot_product_attention` gets it too rather than only code that
goes through the torch shim.

**It cannot activate unless flash-attention is already installed.**
`load_backend_for` needs a discoverable source checkout -- in practice
`JITTOR_FLASH_ATTN_JITTOR_SRC`. Without one it returns no backend, this kernel
returns None, `try_dispatch` reports None and the caller takes the same math
path it always did, bit for bit. So the numerics change only for someone who
went and installed flash, which is the same bargain torch's own SDPA makes.

Every unsupported case returns None rather than raising, because returning None
is how a kernel declines: `try_dispatch` passes it straight back and the caller
falls through. The declines here are masks, dropout, non-4-D inputs, unequal
q/k/v head counts, and head dimensions flash has no template for.

The import is deferred to first use. The bridge pulls in the torch shim's
C++ extension builder, and core jittor must not pay for that at import time --
or need it at all when nobody asks for attention.
"""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad
from jittor._runtime.dispatch import register_kernel

#: Head dimensions the official kernels are instantiated for.
_TEMPLATE_DIMS = (32, 64, 96, 128, 160, 192, 224, 256)

#: dtype names flash accepts, mapped to the bridge's spelling.
_DTYPES = {"float16": "fp16", "bfloat16": "bf16"}


def _bridge():
    """The flash-attention loader, or None when it cannot be imported."""
    from jittor.compat.shim.backends import flash_attention
    return flash_attention


def _template_dim(head_dim):
    for candidate in _TEMPLATE_DIMS:
        if head_dim <= candidate:
            return candidate
    return None


def _flash_scaled_dot_product_attention(query, key, value, attn_mask=None,
                                        dropout_p=0.0, is_causal=False,
                                        scale=None, enable_gqa=False):
    # `enable_gqa` is part of the `nn.scaled_dot_product_attention` capability
    # signature: the ACL implementation takes it, and a caller dispatching the
    # op may pass it. It needs no handling of its own: the head-count check
    # below already declines the grouped case, and with equal head counts it
    # changes nothing.
    if attn_mask is not None or float(dropout_p or 0.0) != 0.0:
        return None
    if _output_requires_grad(query, key, value) and jt.core.backend_deterministic_algorithms_enabled():
        return None
    q_shape, k_shape, v_shape = (tuple(query.shape), tuple(key.shape),
                                 tuple(value.shape))
    if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
        return None
    # Grouped-query attention would need the head-count broadcast the bridge's
    # caller does; declining is cheaper than getting it subtly wrong.
    if not (q_shape[1] == k_shape[1] == v_shape[1]):
        return None
    if q_shape[0] != k_shape[0] or q_shape[0] != v_shape[0]:
        return None
    if k_shape[2] != v_shape[2] or q_shape[3] != k_shape[3] \
            or q_shape[3] != v_shape[3]:
        return None
    # flash aligns a causal mask to the bottom right when the two lengths
    # differ; `attention.py`'s lowering builds `triu(..., diagonal=1)`, which
    # is top-left. They agree only for a square score matrix, so anything else
    # would quietly return a different answer than the path it replaces.
    if is_causal and q_shape[2] != k_shape[2]:
        return None

    dtype = _DTYPES.get(_jittor_dtype_name(query.dtype))
    if dtype is None or _jittor_dtype_name(key.dtype) != _jittor_dtype_name(query.dtype) \
            or _jittor_dtype_name(value.dtype) != _jittor_dtype_name(query.dtype):
        return None
    head_dim = int(q_shape[3])
    template = _template_dim(head_dim)
    if template is None:
        return None

    bridge = _bridge()
    if not bridge.enabled():
        return None
    # Known to have nothing to load: decline as the loader would have, without
    # the environment reads on the way to it.
    known_unavailable = getattr(bridge, "known_unavailable", None)
    if known_unavailable is not None and known_unavailable(template, dtype) \
            and not bridge.required():
        return None
    # A short attention trains faster on the math path. The Torch frontend
    # declines those calls itself, and its math fallback dispatches here, so
    # without the same check they reached flash anyway.
    if not bridge.required() and _output_requires_grad(query, key, value):
        min_scores = bridge.training_min_scores()
        scores = int(q_shape[0]) * int(q_shape[1]) * int(q_shape[2]) * int(k_shape[2])
        if min_scores and scores < min_scores:
            return None
    backend, capability_miss = bridge.load_backend_for(template, dtype)
    if backend is None or capability_miss is not None:
        # `required()` is the caller's request to hear about a flash that was
        # asked for and could not be built, rather than silently getting the
        # slow path and wondering later.
        if bridge.required():
            raise RuntimeError(
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED is set, but the native "
                "flash-attn backend is unavailable for head_dim=%d %s: %s"
                % (template, dtype,
                   capability_miss or bridge.last_error() or "unknown error"))
        return None
    call = getattr(backend, "flash_attn_func", None)
    if not callable(call):
        return None

    batch, heads, q_len, _ = (int(size) for size in q_shape)
    kv_len = int(k_shape[2])
    softmax_scale = (1.0 / (head_dim ** 0.5)) if scale is None else float(scale)
    # flash wants (batch, seq, heads, dim). `clone` materialises a row-major
    # tensor: the extension reads the buffer directly, and handing it a lazy
    # permute expression leaves it holding transient metadata.
    axes = (0, 2, 1, 3)
    q_dense = query.permute(*axes).reshape((batch, q_len, heads, head_dim)).clone()
    k_dense = key.permute(*axes).reshape((batch, kv_len, heads, head_dim)).clone()
    v_dense = value.permute(*axes).reshape((batch, kv_len, heads, head_dim)).clone()

    out = call(q_dense, k_dense, v_dense, 0.0, softmax_scale, bool(is_causal))
    if out is None:
        return None
    # `clone`, for the same reason the inputs are cloned: `out` is owned by the
    # extension, and handing the graph a lazy reshape/permute of that buffer
    # leaves a view onto memory the bridge may reclaim. Without this, a math
    # attention later in the same process died inside `matmul` with a
    # NanoVector whose packed shape was garbage.
    return out.reshape((batch, q_len, heads, head_dim)).permute(*axes).clone()


# The Torch frontend loads this same flash library itself, behind gates of its
# own, and reads this to take its own path rather than the dispatch hook.
_flash_scaled_dot_product_attention.torch_frontend_loads_directly = True

register_kernel("nn.scaled_dot_product_attention", "cuda",
                _flash_scaled_dot_product_attention,
                dtypes=("float16", "bfloat16"))

def _lazy_fast_encoder_attention_supports(*args, **kwargs):
    from .short_attention_cuda import _fast_encoder_attention_supports
    return _fast_encoder_attention_supports(*args, **kwargs)


def _lazy_fast_encoder_attention_cuda(*args, **kwargs):
    from .short_attention_cuda import _fast_encoder_attention_cuda
    return _fast_encoder_attention_cuda(*args, **kwargs)


# Priority 10 sits below explicit CUTLASS efficient_attention (priority 20)
# and above default cuDNN / fused_attention_f32 (priority 0).
register_kernel("nn.fused_attention", "cuda",
                _lazy_fast_encoder_attention_cuda,
                supports=_lazy_fast_encoder_attention_supports,
                priority=10)


# ---------------------------------------------------------------------------
# High-throughput BF16 TensorCore FlashAttention-2 (head_dim=64, SM80+).
# Double-buffered cp.async sK, swizzled ldmatrix, mma.sync.m16n8k16.f32.bf16,
# wave-aware Split-KV for low-block-count / tail-heavy shapes, zero-copy 4D
# strided & PackedLinears QKV views, and direct sequence-major (B, Lq, H, D)
# output layout so downstream transpose(1, 2).reshape(...) is zero-copy.
# ---------------------------------------------------------------------------

def _bf16_cuda_min_arch():
    archs = tuple(int(a) for a in getattr(jt.flags, "cuda_archs", ()) or ())
    return min(archs) if archs else 0


def _dense_storage_layout_4d_bf16(tensor):
    """Resolve a (possibly pending) 4D view or PackedLinears slice to dense storage."""
    if not isinstance(tensor, jt.Var) or tensor.ndim != 4:
        return None
    while (isinstance(tensor, jt.Var) and not tensor.is_finished
           and tensor._is_pending_contiguous()):
        ins = tensor._inputs()
        if not ins:
            break
        src = ins[0]
        if (isinstance(src, jt.Var) and src.ndim == 4
                and tuple(int(n) for n in src.shape) == tuple(int(n) for n in tensor.shape)
                and _jittor_dtype_name(src.dtype) == _jittor_dtype_name(tensor.dtype)
                and int(src.placement_backend) == int(tensor.placement_backend)):
            tensor = src
        else:
            break
    shape = tuple(int(n) for n in tensor.shape)
    strides = tuple(int(s) for s in tensor._storage_strides())
    if any(n <= 0 for n in shape) or strides[-1] != 1 or any(s < 0 for s in strides):
        return None
    root = tensor
    seen = set()
    while not root._storage_is_contiguous():
        rvp = int(root.var_ptr)
        if rvp in seen:
            return None
        seen.add(rvp)
        parent = root._view_base_object()
        if not isinstance(parent, jt.Var):
            if root.is_finished or not root._producer_is_view():
                return None
            ins = root._inputs()
            if not ins:
                return None
            parent = ins[0]
        if not isinstance(parent, jt.Var) or parent.var_ptr == root.var_ptr:
            return None
        root = parent
    if (_jittor_dtype_name(root.dtype) != _jittor_dtype_name(tensor.dtype)
            or int(root.placement_backend) != int(tensor.placement_backend)):
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((n - 1) * s for n, s in zip(shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    from jittor.nn.functional._parallel_linear import lookup_packed_slice
    packed_root = root
    packed_info = lookup_packed_slice(packed_root)
    pseen = set()
    while packed_info is None and int(packed_root.var_ptr) not in pseen:
        pseen.add(int(packed_root.var_ptr))
        parent = packed_root._view_base_object()
        if not isinstance(parent, jt.Var):
            if packed_root.is_finished or not packed_root._producer_is_view():
                break
            ins = packed_root._inputs()
            if not ins:
                break
            parent = ins[0]
        if (not isinstance(parent, jt.Var) or parent.var_ptr == packed_root.var_ptr
                or not parent._storage_is_contiguous()
                or int(parent._storage_offset()) != int(packed_root._storage_offset())):
            break
        packed_root = parent
        packed_info = lookup_packed_slice(packed_root)
    if packed_info is not None:
        packed, start, stop = packed_info
        slice_cout = int(stop) - int(start)
        if (isinstance(packed, jt.Var) and packed._storage_is_contiguous()
                and _jittor_dtype_name(packed.dtype) == _jittor_dtype_name(packed_root.dtype)
                and int(packed.placement_backend) == int(packed_root.placement_backend)
                and (packed.device_id < 0 or packed_root.device_id < 0
                     or packed.device_id == packed_root.device_id)
                and packed.ndim == packed_root.ndim and packed.ndim >= 2
                and tuple(int(d) for d in packed_root.shape[:-1])
                    == tuple(int(d) for d in packed.shape[:-1])
                and int(packed_root.shape[-1]) == slice_cout and slice_cout > 0
                and int(start) >= 0 and int(stop) <= int(packed.shape[-1])):
            total_cout = int(packed.shape[-1])
            in_row_span = offset % slice_cout
            ok = True
            new_strides = []
            for n, s in zip(shape, strides):
                if n <= 1:
                    new_strides.append(s)
                elif s < slice_cout:
                    in_row_span += (n - 1) * s
                    new_strides.append(s)
                elif s % slice_cout == 0:
                    new_strides.append((s // slice_cout) * total_cout)
                else:
                    ok = False
                    break
            if ok and in_row_span < slice_cout:
                new_offset = (offset // slice_cout) * total_cout + (offset % slice_cout) + int(start)
                new_end = new_offset + sum((n - 1) * s for n, s in zip(shape, new_strides))
                if new_offset >= 0 and new_end < int(packed.numel()):
                    return (packed.detach() if packed.requires_grad else packed), tuple(new_strides), new_offset
    return (root.detach() if root.requires_grad else root), strides, offset


def _peel_concat_dim2_bf16(tensor):
    """If ``tensor`` is a pending 2-input concat along axis 2 of 4D bf16 tensors
    whose inputs both resolve to dense 4D strided views, return
    ``(l0, lay0, lay1)`` where each ``lay`` is ``(root, strides, offset)``."""
    if not isinstance(tensor, jt.Var) or tensor.is_finished:
        return None
    if tensor._producer_name() not in ("mapped_concat", "concat"):
        return None
    ins = tensor._inputs()
    if len(ins) != 2:
        return None
    a, b = ins[0], ins[1]
    if (not isinstance(a, jt.Var) or not isinstance(b, jt.Var)
            or a.ndim != 4 or b.ndim != 4
            or _jittor_dtype_name(a.dtype) != "bfloat16"
            or _jittor_dtype_name(b.dtype) != "bfloat16"):
        return None
    ta = tuple(int(s) for s in a.shape)
    tb = tuple(int(s) for s in b.shape)
    tt = tuple(int(s) for s in tensor.shape)
    if (ta[0] != tt[0] or tb[0] != tt[0]
            or ta[1] != tt[1] or tb[1] != tt[1]
            or ta[3] != tt[3] or tb[3] != tt[3]
            or ta[2] <= 0 or tb[2] <= 0 or ta[2] + tb[2] != tt[2]):
        return None
    lay0 = _dense_storage_layout_4d_bf16(a)
    lay1 = _dense_storage_layout_4d_bf16(b)
    if lay0 is None or lay1 is None:
        return None
    return ta[2], lay0, lay1


@lru_cache(maxsize=64)
def _bf16_mma_fa2_d64_header(bn, sk, is_causal, seq_major_out, aligned_qkv=True, two_stream=False):
    bm = 64
    nt_half = bn // 16
    n_sreg = bn // 8
    q_iters = (bm * 8) // 128
    kv_iters = (bn * 8) // 128
    stype = "int" if aligned_qkv else "long long"
    out_off_r0 = (
        "((long long)b * Lq + r0) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + r0) * 64LL"
    )
    out_off_r1 = (
        "((long long)b * Lq + r1) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + r1) * 64LL"
    )
    comb_out_off = (
        "((long long)b * Lq + r) * (long long)H * 64LL + (long long)h * 64LL"
        if seq_major_out else
        "((long long)bh * Lq + r) * 64LL"
    )
    if two_stream:
        assert aligned_qkv
        ld8_helper = ""
        align_decls = ""
        qkv_params = (
            "const __nv_bfloat16* __restrict__ Q0, int q0sb, int q0sh, int q0ss,\n"
            "        const __nv_bfloat16* __restrict__ Q1, int q1sb, int q1sh, int q1ss, int Lq0,\n"
            "        const __nv_bfloat16* __restrict__ K0, int k0sb, int k0sh, int k0ss,\n"
            "        const __nv_bfloat16* __restrict__ K1, int k1sb, int k1sh, int k1ss, int Lk0,\n"
            "        const __nv_bfloat16* __restrict__ V0, int v0sb, int v0sh, int v0ss,\n"
            "        const __nv_bfloat16* __restrict__ V1, int v1sb, int v1sh, int v1ss, int Lv0,"
        )
        base_ptr_decls = (
            "const __nv_bfloat16* q0b = Q0 + b * q0sb + h * q0sh;\n"
            "    const __nv_bfloat16* q1b = Q1 + b * q1sb + h * q1sh;"
        )
        load_q_body = (
            "const __nv_bfloat16* gp = (qr < Lq0) ? (q0b + qr * q0ss + c * 8) : (q1b + (qr - Lq0) * q1ss + c * 8);\n"
            "            jt_bf16_fa2_cp16(dst, gp);"
        )
        load_tile_def = f"""    auto load_tile = [&](int k0,
                         const __nv_bfloat16* S0, int s0sb, int s0sh, int s0ss,
                         const __nv_bfloat16* S1, int s1sb, int s1sh, int s1ss,
                         int L0, __nv_bfloat16* dst) {{
        const __nv_bfloat16* s0 = S0 + b * s0sb + h * s0sh;
        const __nv_bfloat16* s1 = S1 + b * s1sb + h * s1sh;
        if (k0 + BN <= L0) {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * 128;
                int r = idx >> 3;
                int c = idx & 7;
                jt_bf16_fa2_cp16(dst + r * 64 + jt_bf16_fa2_swz(r, c),
                                 s0 + (k0 + r) * s0ss + c * 8);
            }}
        }} else if (k0 >= L0) {{
            int base = k0 - L0;
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * 128;
                int r = idx >> 3;
                int c = idx & 7;
                int kr = k0 + r;
                __nv_bfloat16* dp = dst + r * 64 + jt_bf16_fa2_swz(r, c);
                if (kr < Lk) {{
                    jt_bf16_fa2_cp16(dp, s1 + (base + r) * s1ss + c * 8);
                }} else {{
                    *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
                }}
            }}
        }} else {{
            #pragma unroll
            for (int i = 0; i < {kv_iters}; ++i) {{
                int idx = tid + i * 128;
                int r = idx >> 3;
                int c = idx & 7;
                int kr = k0 + r;
                __nv_bfloat16* dp = dst + r * 64 + jt_bf16_fa2_swz(r, c);
                if (kr < L0) {{
                    jt_bf16_fa2_cp16(dp, s0 + kr * s0ss + c * 8);
                }} else if (kr < Lk) {{
                    jt_bf16_fa2_cp16(dp, s1 + (kr - L0) * s1ss + c * 8);
                }} else {{
                    *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
                }}
            }}
        }}
        asm volatile("cp.async.commit_group;\\n");
    }};"""
        call_k_init = "load_tile(t_start * BN, K0, k0sb, k0sh, k0ss, K1, k1sb, k1sh, k1ss, Lk0, smem);"
        call_v = "load_tile(k0, V0, v0sb, v0sh, v0ss, V1, v1sb, v1sh, v1ss, Lv0, sV);"
        call_k_next = "load_tile((t + 1) * BN, K0, k0sb, k0sh, k0ss, K1, k1sb, k1sh, k1ss, Lk0, sk_nxt);"
    elif aligned_qkv:
        ld8_helper = ""
        align_decls = ""
        qkv_params = (
            f"const __nv_bfloat16* __restrict__ Q, {stype} qsb, {stype} qsh, {stype} qss,\n"
            f"        const __nv_bfloat16* __restrict__ K, {stype} ksb, {stype} ksh, {stype} kss,\n"
            f"        const __nv_bfloat16* __restrict__ V, {stype} vsb, {stype} vsh, {stype} vss,"
        )
        base_ptr_decls = (
            f"const __nv_bfloat16* qb = Q + ({stype})b * qsb + ({stype})h * qsh;\n"
            f"    const __nv_bfloat16* kb = K + ({stype})b * ksb + ({stype})h * ksh;\n"
            f"    const __nv_bfloat16* vb = V + ({stype})b * vsb + ({stype})h * vsh;"
        )
        load_q_body = "jt_bf16_fa2_cp16(dst, qb + qr * qss + c * 8);"
        load_tile_def = f"""    auto load_tile = [&](int k0, const __nv_bfloat16* src, int ss, __nv_bfloat16* dst) {{
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            __nv_bfloat16* dp = dst + r * 64 + jt_bf16_fa2_swz(r, c);
            if (kr < Lk) {{
                jt_bf16_fa2_cp16(dp, src + kr * ss + c * 8);
            }} else {{
                *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
        }}
        asm volatile("cp.async.commit_group;\\n");
    }};"""
        call_k_init = "load_tile(t_start * BN, kb, kss, smem);"
        call_v = "load_tile(k0, vb, vss, sV);"
        call_k_next = "load_tile((t + 1) * BN, kb, kss, sk_nxt);"
    else:
        ld8_helper = """
__device__ __forceinline__ uint4 jt_bf16_fa2_ld8(const __nv_bfloat16* ptr) {
    uint4 out;
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = ptr[i];
    return out;
}"""
        align_decls = """
    const bool q_aligned = ((reinterpret_cast<uintptr_t>(qb) & 15u) == 0) && ((qss & 7LL) == 0);
    const bool k_aligned = ((reinterpret_cast<uintptr_t>(kb) & 15u) == 0) && ((kss & 7LL) == 0);
    const bool v_aligned = ((reinterpret_cast<uintptr_t>(vb) & 15u) == 0) && ((vss & 7LL) == 0);"""
        qkv_params = (
            f"const __nv_bfloat16* __restrict__ Q, {stype} qsb, {stype} qsh, {stype} qss,\n"
            f"        const __nv_bfloat16* __restrict__ K, {stype} ksb, {stype} ksh, {stype} kss,\n"
            f"        const __nv_bfloat16* __restrict__ V, {stype} vsb, {stype} vsh, {stype} vss,"
        )
        base_ptr_decls = (
            f"const __nv_bfloat16* qb = Q + ({stype})b * qsb + ({stype})h * qsh;\n"
            f"    const __nv_bfloat16* kb = K + ({stype})b * ksb + ({stype})h * ksh;\n"
            f"    const __nv_bfloat16* vb = V + ({stype})b * vsb + ({stype})h * vsh;"
        )
        load_q_body = (
            "const __nv_bfloat16* gp = qb + (long long)qr * qss + c * 8; "
            "if (q_aligned) jt_bf16_fa2_cp16(dst, gp); "
            "else *reinterpret_cast<uint4*>(dst) = jt_bf16_fa2_ld8(gp);"
        )
        load_tile_def = f"""    auto load_tile = [&](int k0, const __nv_bfloat16* src, long long ss, bool aligned, __nv_bfloat16* dst) {{
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            __nv_bfloat16* dp = dst + r * 64 + jt_bf16_fa2_swz(r, c);
            if (kr < Lk) {{
                const __nv_bfloat16* gp = src + (long long)kr * ss + c * 8;
                if (aligned) jt_bf16_fa2_cp16(dp, gp);
                else *reinterpret_cast<uint4*>(dp) = jt_bf16_fa2_ld8(gp);
            }} else {{
                *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
        }}
        asm volatile("cp.async.commit_group;\\n");
    }};"""
        call_k_init = "load_tile(t_start * BN, kb, kss, k_aligned, smem);"
        call_v = "load_tile(k0, vb, vss, v_aligned, sV);"
        call_k_next = "load_tile((t + 1) * BN, kb, kss, k_aligned, sk_nxt);"

    if is_causal:
        tile_bounds = f"""
    const int total_tiles = (min(Lk, q_block + {bm}) + {bn} - 1) / {bn};
    const int t_start = 0;
    const int t_end = total_tiles;
    const int t_full_end = min(t_end, min(Lk, q_block) / {bn});"""
        rmax_guard_r0 = "c0 < Lk && c0 <= r0"
        rmax_guard_r0p = "c0 + 1 < Lk && c0 + 1 <= r0"
        rmax_guard_r1 = "c0 < Lk && c0 <= r1"
        rmax_guard_r1p = "c0 + 1 < Lk && c0 + 1 <= r1"
        p_guard_a0 = "ca < Lk && ca <= r0"
        p_guard_a0p = "ca + 1 < Lk && ca + 1 <= r0"
        p_guard_a1 = "ca < Lk && ca <= r1"
        p_guard_a1p = "ca + 1 < Lk && ca + 1 <= r1"
        p_guard_b0 = "cb < Lk && cb <= r0"
        p_guard_b0p = "cb + 1 < Lk && cb + 1 <= r0"
        p_guard_b1 = "cb < Lk && cb <= r1"
        p_guard_b1p = "cb + 1 < Lk && cb + 1 <= r1"
    else:
        if sk == 1:
            tile_bounds = f"""
    const int t_start = 0;
    const int t_end = (Lk + {bn} - 1) / {bn};
    const int t_full_end = min(t_end, Lk / {bn});"""
        else:
            tile_bounds = f"""
    const int total_tiles = (Lk + {bn} - 1) / {bn};
    const int tiles_per_split = (total_tiles + {sk} - 1) / {sk};
    const int t_start = sk * tiles_per_split;
    const int t_end = min(total_tiles, t_start + tiles_per_split);
    const int t_full_end = max(t_start, min(t_end, Lk / {bn}));"""
        rmax_guard_r0 = "c0 < Lk"
        rmax_guard_r0p = "c0 + 1 < Lk"
        rmax_guard_r1 = "c0 < Lk"
        rmax_guard_r1p = "c0 + 1 < Lk"
        p_guard_a0 = "ca < Lk"
        p_guard_a0p = "ca + 1 < Lk"
        p_guard_a1 = "ca < Lk"
        p_guard_a1p = "ca + 1 < Lk"
        p_guard_b0 = "cb < Lk"
        p_guard_b0p = "cb + 1 < Lk"
        p_guard_b1 = "cb < Lk"
        p_guard_b1p = "cb + 1 < Lk"

    if sk == 1:
        extra_params = ""
        bh_sk_decls = "const int bh = blockIdx.y;"
        epilogue = f"""
    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
        if (r0 < Lq) {{
            __nv_bfloat162 h2 = __floats2bfloat162_rn(o_reg[j][0] * inv0, o_reg[j][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(O + {out_off_r0} + j * 8 + col_in_tile) = h2;
        }}
        if (r1 < Lq) {{
            __nv_bfloat162 h2 = __floats2bfloat162_rn(o_reg[j][2] * inv1, o_reg[j][3] * inv1);
            *reinterpret_cast<__nv_bfloat162*>(O + {out_off_r1} + j * 8 + col_in_tile) = h2;
        }}
    }}"""
        combine_kernel = ""
    else:
        extra_params = ", float* __restrict__ O_part, float* __restrict__ LSE_part"
        bh_sk_decls = f"const int bh = (int)(blockIdx.y / {sk}); const int sk = (int)(blockIdx.y - bh * {sk});"
        epilogue = f"""
    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    const float lse0 = (l_sum[0] > 0.0f) ? (m_scaled[0] + __log2f(l_sum[0])) : -INFINITY;
    const float lse1 = (l_sum[1] > 0.0f) ? (m_scaled[1] + __log2f(l_sum[1])) : -INFINITY;
    long long base_lse = ((long long)bh * {sk} + sk) * Lq;
    if ((lane & 3) == 0) {{
        if (r0 < Lq) LSE_part[base_lse + r0] = lse0;
        if (r1 < Lq) LSE_part[base_lse + r1] = lse1;
    }}
    #pragma unroll
    for (int j = 0; j < 8; ++j) {{
        if (r0 < Lq) {{
            *reinterpret_cast<float2*>(O_part + (base_lse + r0) * 64LL + j * 8 + col_in_tile) =
                make_float2(o_reg[j][0] * inv0, o_reg[j][1] * inv0);
        }}
        if (r1 < Lq) {{
            *reinterpret_cast<float2*>(O_part + (base_lse + r1) * 64LL + j * 8 + col_in_tile) =
                make_float2(o_reg[j][2] * inv1, o_reg[j][3] * inv1);
        }}
    }}"""
        combine_kernel = f"""
__global__ __launch_bounds__(128)
static void jt_bf16_fa2_combine_d64(
        const float* __restrict__ O_part, const float* __restrict__ LSE_part,
        __nv_bfloat16* __restrict__ O, int BH, int H, int Lq) {{
    int row_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row_idx >= BH * Lq) return;
    int bh = row_idx / Lq;
    int r = row_idx - bh * Lq;
    int b = bh / H;
    int h = bh - b * H;
    float lse[{sk}];
    float mmax = -INFINITY;
    #pragma unroll
    for (int s = 0; s < {sk}; ++s) {{
        lse[s] = LSE_part[((long long)bh * {sk} + s) * Lq + r];
        mmax = fmaxf(mmax, lse[s]);
    }}
    float wsum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (mmax > -INFINITY) {{
        #pragma unroll
        for (int s = 0; s < {sk}; ++s) {{
            float w = (lse[s] > -INFINITY) ? jt_bf16_fa2_exp2f(lse[s] - mmax) : 0.0f;
            wsum += w;
            float2 v = *reinterpret_cast<const float2*>(
                O_part + (((long long)bh * {sk} + s) * Lq + r) * 64LL + lane * 2);
            acc0 = fmaf(w, v.x, acc0);
            acc1 = fmaf(w, v.y, acc1);
        }}
    }}
    float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    *reinterpret_cast<__nv_bfloat162*>(O + {comb_out_off} + lane * 2) =
        __floats2bfloat162_rn(acc0 * inv, acc1 * inv);
}}"""

    smem_elems = max(bm * 64, bn * 64 * 3)
    return f"""
#include <cuda_bf16.h>
namespace jittor {{
__device__ __forceinline__ float jt_bf16_fa2_exp2f(float x) {{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}}
__device__ __forceinline__ void jt_bf16_fa2_cp16(void* smem_ptr, const void* gmem_ptr) {{
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(gmem_ptr));
}}
__device__ __forceinline__ void jt_bf16_fa2_mma(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}}
__device__ __forceinline__ void jt_bf16_fa2_ldm4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {{
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}}
__device__ __forceinline__ void jt_bf16_fa2_ldm4_t(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {{
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}}
__device__ __forceinline__ int jt_bf16_fa2_swz(int row, int col_chunk) {{
    return (col_chunk ^ (row & 7)) * 8;
}}
{ld8_helper}

__global__ __launch_bounds__(128, 4)
static void jt_bf16_mma_fa2_d64(
        {qkv_params}
        __nv_bfloat16* __restrict__ O{extra_params},
        int H, int Lq, int Lk, float scale_log2e) {{
    constexpr int BN = {bn};
    constexpr int NT_HALF = {nt_half};
    constexpr int N_SREG = {n_sreg};
    const int q_block = blockIdx.x * {bm};
    {bh_sk_decls}
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    {base_ptr_decls}
    {align_decls}

    __shared__ __align__(16) __nv_bfloat16 smem[{smem_elems}];
    __nv_bfloat16* sV = smem + 2 * BN * 64;

    #pragma unroll
    for (int i = 0; i < {q_iters}; ++i) {{
        int idx = tid + i * 128;
        int r = idx >> 3;
        int c = idx & 7;
        int qr = q_block + r;
        __nv_bfloat16* dst = smem + r * 64 + jt_bf16_fa2_swz(r, c);
        if (qr < Lq) {{
            {load_q_body}
        }} else {{
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }}
    }}
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\\n");
    __syncthreads();

    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {{
        int r = warp * 16 + (lane & 15);
        int c = kt * 2 + ((lane >> 4) & 1);
        jt_bf16_fa2_ldm4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                         smem + r * 64 + jt_bf16_fa2_swz(r, c));
    }}
    __syncthreads();

{load_tile_def}

    float o_reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_reg[j][0] = o_reg[j][1] = o_reg[j][2] = o_reg[j][3] = 0.0f;
    float m_scaled[2] = {{-INFINITY, -INFINITY}};
    float l_sum[2] = {{0.0f, 0.0f}};

    {tile_bounds}
    const int r0 = q_block + warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int col_in_tile = (lane & 3) * 2;

    if (t_start < t_end) {{
        {call_k_init}
        asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
    }}

    // Hot loop: unmasked full tiles, 2 barriers/tile, fused Softmax+PV
    for (int t = t_start; t < t_full_end; ++t) {{
        const int k0 = t * BN;
        const int cur = (t - t_start) & 1;
        __nv_bfloat16* sk_cur = smem + (cur ? BN * 64 : 0);
        __nv_bfloat16* sk_nxt = smem + (cur ? 0 : BN * 64);

        {call_v}

        float s_reg[N_SREG][4];
        #pragma unroll
        for (int j = 0; j < N_SREG; ++j) s_reg[j][0] = s_reg[j][1] = s_reg[j][2] = s_reg[j][3] = 0.0f;
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {{
            int c = kt * 2 + ((lane >> 4) & 1);
            int row0 = (lane & 15);
            jt_bf16_fa2_ldm4(b0, b2, b1, b3, sk_cur + row0 * 64 + jt_bf16_fa2_swz(row0, c));
            #pragma unroll
            for (int nt = 0; nt < NT_HALF; ++nt) {{
                if (nt + 1 < NT_HALF) {{
                    int rn = (nt + 1) * 16 + (lane & 15);
                    jt_bf16_fa2_ldm4(nb0, nb2, nb1, nb3, sk_cur + rn * 64 + jt_bf16_fa2_swz(rn, c));
                }}
                jt_bf16_fa2_mma(s_reg[nt*2+0][0], s_reg[nt*2+0][1], s_reg[nt*2+0][2], s_reg[nt*2+0][3],
                                q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
                jt_bf16_fa2_mma(s_reg[nt*2+1][0], s_reg[nt*2+1][1], s_reg[nt*2+1][2], s_reg[nt*2+1][3],
                                q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }}
        }}

        asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
        if (t + 1 < t_end) {{ {call_k_next} }}

        float rmax[2] = {{-INFINITY, -INFINITY}};
        #pragma unroll
        for (int j = 0; j < N_SREG; ++j) {{
            rmax[0] = fmaxf(rmax[0], fmaxf(s_reg[j][0], s_reg[j][1]));
            rmax[1] = fmaxf(rmax[1], fmaxf(s_reg[j][2], s_reg[j][3]));
        }}
        rmax[0] *= scale_log2e;
        rmax[1] *= scale_log2e;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
            if (rmax[r] > m_scaled[r]) {{
                if (m_scaled[r] > -INFINITY) {{
                    float a = jt_bf16_fa2_exp2f(m_scaled[r] - rmax[r]);
                    l_sum[r] *= a;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {{
                        o_reg[j][r * 2 + 0] *= a;
                        o_reg[j][r * 2 + 1] *= a;
                    }}
                }}
                m_scaled[r] = rmax[r];
            }}
        }}

        const float neg_m0 = (m_scaled[0] > -INFINITY) ? -m_scaled[0] : 0.0f;
        const float neg_m1 = (m_scaled[1] > -INFINITY) ? -m_scaled[1] : 0.0f;
        float psum[2] = {{0.0f, 0.0f}};
        #pragma unroll
        for (int kt = 0; kt < NT_HALF; ++kt) {{
            int r = kt * 16 + (lane & 15);
            int c0 = ((lane >> 4) & 1);
            jt_bf16_fa2_ldm4_t(b0, b1, b2, b3, sV + r * 64 + jt_bf16_fa2_swz(r, c0));

            float p00 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][0], scale_log2e, neg_m0));
            float p01 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][1], scale_log2e, neg_m0));
            float p10 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][2], scale_log2e, neg_m1));
            float p11 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][3], scale_log2e, neg_m1));
            float p02 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][0], scale_log2e, neg_m0));
            float p03 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][1], scale_log2e, neg_m0));
            float p12 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][2], scale_log2e, neg_m1));
            float p13 = jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][3], scale_log2e, neg_m1));
            psum[0] += (p00 + p01) + (p02 + p03);
            psum[1] += (p10 + p11) + (p12 + p13);
            __nv_bfloat162 h0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(p10, p11);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(p02, p03);
            __nv_bfloat162 h3 = __floats2bfloat162_rn(p12, p13);
            uint32_t pr0 = *reinterpret_cast<uint32_t*>(&h0);
            uint32_t pr1 = *reinterpret_cast<uint32_t*>(&h1);
            uint32_t pr2 = *reinterpret_cast<uint32_t*>(&h2);
            uint32_t pr3 = *reinterpret_cast<uint32_t*>(&h3);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {{
                if (nt + 1 < 4) {{
                    int cn = (nt + 1) * 2 + ((lane >> 4) & 1);
                    jt_bf16_fa2_ldm4_t(nb0, nb1, nb2, nb3, sV + r * 64 + jt_bf16_fa2_swz(r, cn));
                }}
                jt_bf16_fa2_mma(o_reg[nt*2+0][0], o_reg[nt*2+0][1], o_reg[nt*2+0][2], o_reg[nt*2+0][3],
                                pr0, pr1, pr2, pr3, b0, b1);
                jt_bf16_fa2_mma(o_reg[nt*2+1][0], o_reg[nt*2+1][1], o_reg[nt*2+1][2], o_reg[nt*2+1][3],
                                pr0, pr1, pr2, pr3, b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }}
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            l_sum[r] += psum[r];
        }}

        if (t + 1 < t_end) {{
            asm volatile("cp.async.wait_group 0;\\n");
            __syncthreads();
        }}
    }}

    // Masked tail / causal diagonal tiles
    for (int t = t_full_end; t < t_end; ++t) {{
        const int k0 = t * BN;
        const int cur = (t - t_start) & 1;
        __nv_bfloat16* sk_cur = smem + (cur ? BN * 64 : 0);
        __nv_bfloat16* sk_nxt = smem + (cur ? 0 : BN * 64);

        {call_v}

        float s_reg[N_SREG][4];
        #pragma unroll
        for (int j = 0; j < N_SREG; ++j) s_reg[j][0] = s_reg[j][1] = s_reg[j][2] = s_reg[j][3] = 0.0f;
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {{
            int c = kt * 2 + ((lane >> 4) & 1);
            int row0 = (lane & 15);
            jt_bf16_fa2_ldm4(b0, b2, b1, b3, sk_cur + row0 * 64 + jt_bf16_fa2_swz(row0, c));
            #pragma unroll
            for (int nt = 0; nt < NT_HALF; ++nt) {{
                if (nt + 1 < NT_HALF) {{
                    int rn = (nt + 1) * 16 + (lane & 15);
                    jt_bf16_fa2_ldm4(nb0, nb2, nb1, nb3, sk_cur + rn * 64 + jt_bf16_fa2_swz(rn, c));
                }}
                jt_bf16_fa2_mma(s_reg[nt*2+0][0], s_reg[nt*2+0][1], s_reg[nt*2+0][2], s_reg[nt*2+0][3],
                                q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
                jt_bf16_fa2_mma(s_reg[nt*2+1][0], s_reg[nt*2+1][1], s_reg[nt*2+1][2], s_reg[nt*2+1][3],
                                q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }}
        }}

        asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
        if (t + 1 < t_end) {{ {call_k_next} }}

        float rmax[2] = {{-INFINITY, -INFINITY}};
        #pragma unroll
        for (int j = 0; j < N_SREG; ++j) {{
            int c0 = k0 + j * 8 + col_in_tile;
            if ({rmax_guard_r0})  rmax[0] = fmaxf(rmax[0], s_reg[j][0] * scale_log2e);
            if ({rmax_guard_r0p}) rmax[0] = fmaxf(rmax[0], s_reg[j][1] * scale_log2e);
            if ({rmax_guard_r1})  rmax[1] = fmaxf(rmax[1], s_reg[j][2] * scale_log2e);
            if ({rmax_guard_r1p}) rmax[1] = fmaxf(rmax[1], s_reg[j][3] * scale_log2e);
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
            if (rmax[r] > m_scaled[r]) {{
                if (m_scaled[r] > -INFINITY) {{
                    float a = jt_bf16_fa2_exp2f(m_scaled[r] - rmax[r]);
                    l_sum[r] *= a;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {{
                        o_reg[j][r * 2 + 0] *= a;
                        o_reg[j][r * 2 + 1] *= a;
                    }}
                }}
                m_scaled[r] = rmax[r];
            }}
        }}

        const float neg_m0 = (m_scaled[0] > -INFINITY) ? -m_scaled[0] : 0.0f;
        const float neg_m1 = (m_scaled[1] > -INFINITY) ? -m_scaled[1] : 0.0f;
        float psum[2] = {{0.0f, 0.0f}};
        #pragma unroll
        for (int kt = 0; kt < NT_HALF; ++kt) {{
            int ca = k0 + (kt * 2) * 8 + col_in_tile;
            int cb = ca + 8;
            float p00 = ({p_guard_a0})  ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][0], scale_log2e, neg_m0)) : 0.0f;
            float p01 = ({p_guard_a0p}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][1], scale_log2e, neg_m0)) : 0.0f;
            float p10 = ({p_guard_a1})  ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][2], scale_log2e, neg_m1)) : 0.0f;
            float p11 = ({p_guard_a1p}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+0][3], scale_log2e, neg_m1)) : 0.0f;
            float p02 = ({p_guard_b0})  ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][0], scale_log2e, neg_m0)) : 0.0f;
            float p03 = ({p_guard_b0p}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][1], scale_log2e, neg_m0)) : 0.0f;
            float p12 = ({p_guard_b1})  ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][2], scale_log2e, neg_m1)) : 0.0f;
            float p13 = ({p_guard_b1p}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[kt*2+1][3], scale_log2e, neg_m1)) : 0.0f;
            psum[0] += (p00 + p01) + (p02 + p03);
            psum[1] += (p10 + p11) + (p12 + p13);
            __nv_bfloat162 h0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(p10, p11);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(p02, p03);
            __nv_bfloat162 h3 = __floats2bfloat162_rn(p12, p13);
            uint32_t pr0 = *reinterpret_cast<uint32_t*>(&h0);
            uint32_t pr1 = *reinterpret_cast<uint32_t*>(&h1);
            uint32_t pr2 = *reinterpret_cast<uint32_t*>(&h2);
            uint32_t pr3 = *reinterpret_cast<uint32_t*>(&h3);

            int r = kt * 16 + (lane & 15);
            int c0 = ((lane >> 4) & 1);
            jt_bf16_fa2_ldm4_t(b0, b1, b2, b3, sV + r * 64 + jt_bf16_fa2_swz(r, c0));
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {{
                if (nt + 1 < 4) {{
                    int cn = (nt + 1) * 2 + ((lane >> 4) & 1);
                    jt_bf16_fa2_ldm4_t(nb0, nb1, nb2, nb3, sV + r * 64 + jt_bf16_fa2_swz(r, cn));
                }}
                jt_bf16_fa2_mma(o_reg[nt*2+0][0], o_reg[nt*2+0][1], o_reg[nt*2+0][2], o_reg[nt*2+0][3],
                                pr0, pr1, pr2, pr3, b0, b1);
                jt_bf16_fa2_mma(o_reg[nt*2+1][0], o_reg[nt*2+1][1], o_reg[nt*2+1][2], o_reg[nt*2+1][3],
                                pr0, pr1, pr2, pr3, b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }}
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            l_sum[r] += psum[r];
        }}

        if (t + 1 < t_end) {{
            asm volatile("cp.async.wait_group 0;\\n");
            __syncthreads();
        }}
    }}
    {epilogue}
}}
{combine_kernel}
}} // namespace jittor
"""


def _bf16_mma_fa2_d64_supports(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=False, **kwargs):
    del scale, kwargs
    if attn_mask is not None or float(dropout_p or 0.0) != 0.0 or enable_gqa:
        return False
    if not all(isinstance(x, jt.Var) and x.ndim == 4 for x in (query, key, value)):
        return False
    if _output_requires_grad(query, key, value):
        return False
    if (_jittor_dtype_name(query.dtype) != "bfloat16"
            or _jittor_dtype_name(key.dtype) != "bfloat16"
            or _jittor_dtype_name(value.dtype) != "bfloat16"):
        return False
    b, h, lq, d = (int(s) for s in query.shape)
    kb, kh, lk, kd = (int(s) for s in key.shape)
    vb, vh, lv, vd = (int(s) for s in value.shape)
    if d != 64 or kd != 64 or vd != 64 or kb != b or vb != b or kh != h or vh != h or lv != lk:
        return False
    if b <= 0 or h <= 0 or lq < 128 or lk < 128:
        return False
    if _bf16_cuda_min_arch() < 80:
        return False
    return True


def _bf16_mma_fa2_d64_cuda(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=False, **kwargs):
    if not _bf16_mma_fa2_d64_supports(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs):
        return None
    b, h, lq, d = (int(s) for s in query.shape)
    lk = int(key.shape[2])
    scale_val = (1.0 / (d ** 0.5)) if scale is None else float(scale)
    scale_log2e = scale_val * 1.4426950408889634

    # Always emit sequence-major (B, Lq, H, D) when H > 1 and Lq > 1 so the
    # standard downstream `.transpose(1, 2).reshape(B, Lq, H * D)` cancels to
    # a zero-copy identity without materializing a 4D contiguous transpose.
    seq_major_out = (h > 1 and lq > 1)
    out_shape = (b, lq, h, d) if seq_major_out else (b, h, lq, d)

    q_blocks = (lq + 63) // 64
    total_blocks = b * h * q_blocks
    n_tiles_64 = (lk + 63) // 64
    bn = 64
    if not is_causal and lk >= 512:
        if total_blocks <= 192 and n_tiles_64 >= 6:
            sk = 3
        elif (total_blocks <= 512 and (total_blocks % 128) != 0
              and (total_blocks % 128) <= 64 and n_tiles_64 >= 4):
            sk = 2
        else:
            sk = 1
    else:
        sk = 1

    def _layouts_aligned(items):
        return (
            max(int(root.numel()) for root, _, _ in items) < (1 << 30)
            and all(
                (int(root._storage_offset()) % 8 == 0
                 and off % 8 == 0 and st[0] % 8 == 0 and st[1] % 8 == 0 and st[2] % 8 == 0)
                for root, st, off in items
            )
        )

    q_cat = _peel_concat_dim2_bf16(query)
    k_cat = _peel_concat_dim2_bf16(key)
    v_cat = _peel_concat_dim2_bf16(value)
    if q_cat is not None and k_cat is not None and v_cat is not None:
        lq0, ql0, ql1 = q_cat
        lk0, kl0, kl1 = k_cat
        lv0, vl0, vl1 = v_cat
        all_six = (ql0, ql1, kl0, kl1, vl0, vl1)
        if _layouts_aligned(all_six):
            (qr0, qs0, qo0), (qr1, qs1, qo1) = ql0, ql1
            (kr0, ks0, ko0), (kr1, ks1, ko1) = kl0, kl1
            (vr0, vs0, vo0), (vr1, vs1, vo1) = vl0, vl1
            header = _bf16_mma_fa2_d64_header(
                bn, sk, bool(is_causal), seq_major_out, aligned_qkv=True, two_stream=True)
            args_str = (
                f"in0_p + {qo0}, {qs0[0]}, {qs0[1]}, {qs0[2]}, "
                f"in1_p + {qo1}, {qs1[0]}, {qs1[1]}, {qs1[2]}, {lq0}, "
                f"in2_p + {ko0}, {ks0[0]}, {ks0[1]}, {ks0[2]}, "
                f"in3_p + {ko1}, {ks1[0]}, {ks1[1]}, {ks1[2]}, {lk0}, "
                f"in4_p + {vo0}, {vs0[0]}, {vs0[1]}, {vs0[2]}, "
                f"in5_p + {vo1}, {vs1[0]}, {vs1[1]}, {vs1[2]}, {lv0}, "
            )
            inputs_six = [qr0, qr1, kr0, kr1, vr0, vr1]
            if sk == 1:
                src = (
                    f"jittor::jt_bf16_mma_fa2_d64<<<dim3({q_blocks}, {b * h}), 128>>>("
                    f"{args_str}out0_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
                    f"CHECK(cudaGetLastError() == cudaSuccess);\n"
                )
                out = jt.code(out_shape, "bfloat16", inputs_six, cuda_header=header, cuda_src=src).stop_grad()
            else:
                bh = b * h
                comb_blocks = (bh * lq + 3) // 4
                src = (
                    f"jittor::jt_bf16_mma_fa2_d64<<<dim3({q_blocks}, {bh * sk}), 128>>>("
                    f"{args_str}out0_p, out1_p, out2_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
                    f"jittor::jt_bf16_fa2_combine_d64<<<{comb_blocks}, 128>>>("
                    f"out1_p, out2_p, out0_p, {bh}, {h}, {lq});\n"
                    f"CHECK(cudaGetLastError() == cudaSuccess);\n"
                )
                out, _, _ = jt.code(
                    [out_shape, (bh, sk, lq, d), (bh, sk, lq)],
                    ["bfloat16", "float32", "float32"],
                    inputs_six,
                    cuda_header=header,
                    cuda_src=src,
                )
                out = out.stop_grad()
            return out.transpose((0, 2, 1, 3)) if seq_major_out else out

    layouts = []
    for t in (query, key, value):
        lay = _dense_storage_layout_4d_bf16(t)
        if lay is None:
            tc = t.contiguous().stop_grad()
            lay = (tc, tuple(int(s) for s in tc._storage_strides()), 0)
        layouts.append(lay)
    (qr, qs, qo), (kr, ks, ko), (vr, vs, vo) = layouts
    for r in (qr, kr, vr):
        r.__dict__.pop("_jt_packed_4d_views", None)

    aligned_qkv = _layouts_aligned(layouts)
    suffix = "" if aligned_qkv else "LL"

    header = _bf16_mma_fa2_d64_header(bn, sk, bool(is_causal), seq_major_out, aligned_qkv=aligned_qkv)
    if sk == 1:
        src = (
            f"jittor::jt_bf16_mma_fa2_d64<<<dim3({q_blocks}, {b * h}), 128>>>("
            f"in0_p + {qo}, {qs[0]}{suffix}, {qs[1]}{suffix}, {qs[2]}{suffix}, "
            f"in1_p + {ko}, {ks[0]}{suffix}, {ks[1]}{suffix}, {ks[2]}{suffix}, "
            f"in2_p + {vo}, {vs[0]}{suffix}, {vs[1]}{suffix}, {vs[2]}{suffix}, "
            f"out0_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
            f"CHECK(cudaGetLastError() == cudaSuccess);\n"
        )
        out = jt.code(out_shape, "bfloat16", [qr, kr, vr], cuda_header=header, cuda_src=src).stop_grad()
    else:
        bh = b * h
        comb_blocks = (bh * lq + 3) // 4
        src = (
            f"jittor::jt_bf16_mma_fa2_d64<<<dim3({q_blocks}, {bh * sk}), 128>>>("
            f"in0_p + {qo}, {qs[0]}{suffix}, {qs[1]}{suffix}, {qs[2]}{suffix}, "
            f"in1_p + {ko}, {ks[0]}{suffix}, {ks[1]}{suffix}, {ks[2]}{suffix}, "
            f"in2_p + {vo}, {vs[0]}{suffix}, {vs[1]}{suffix}, {vs[2]}{suffix}, "
            f"out0_p, out1_p, out2_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
            f"jittor::jt_bf16_fa2_combine_d64<<<{comb_blocks}, 128>>>("
            f"out1_p, out2_p, out0_p, {bh}, {h}, {lq});\n"
            f"CHECK(cudaGetLastError() == cudaSuccess);\n"
        )
        out, _, _ = jt.code(
            [out_shape, (bh, sk, lq, d), (bh, sk, lq)],
            ["bfloat16", "float32", "float32"],
            [qr, kr, vr],
            cuda_header=header,
            cuda_src=src,
        )
        out = out.stop_grad()
    return out.transpose((0, 2, 1, 3)) if seq_major_out else out


register_kernel("nn.fused_attention", "cuda",
                _bf16_mma_fa2_d64_cuda,
                supports=_bf16_mma_fa2_d64_supports,
                priority=11)
