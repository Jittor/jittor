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

_INFERENCE_CODE = getattr(jt.core, "_cuda_inference_code", None)
_PACKED_SLICE_MOD = [None, None]  # [_PLANNER, lookup_packed_slice]
_BF16_ARCH_CACHE = [None, 0]
_BF16_NANO = jt.NanoString("bfloat16")
_F32_NANO = jt.NanoString("float32")
_TRANSPOSE_0213 = jt.NanoVector((0, 2, 1, 3))
_JT_VAR_TYPE = jt.Var
_WIDE_CODE_CACHE = {}
_WIDE_FWD_STATS_CACHE = {}


def _bf16_cuda_min_arch():
    raw = getattr(jt.flags, "cuda_archs", None)
    if not raw:
        return 0
    key = tuple(raw)
    if _BF16_ARCH_CACHE[0] == key:
        return _BF16_ARCH_CACHE[1]
    val = min(int(a) for a in key)
    _BF16_ARCH_CACHE[0] = key
    _BF16_ARCH_CACHE[1] = val
    return val


def _get_packed_slice_helpers():
    planner = _PACKED_SLICE_MOD[0]
    if planner is None:
        from jittor.nn.functional._parallel_linear import _PLANNER, lookup_packed_slice
        _PACKED_SLICE_MOD[0] = planner = _PLANNER
        _PACKED_SLICE_MOD[1] = lookup_packed_slice
    return planner, _PACKED_SLICE_MOD[1]


def _dense_storage_layout_4d_bf16_fast(tensor, no_grad, shape=None, finished=False):
    """Ultra-fast resolver for contiguous or 1-hop transpose views when no PackedLinears planner is active.

    Returns ``(root, strides, offset, aligned8)`` or None (caller falls back to full resolver).
    """
    if not finished and not tensor.is_finished and tensor._is_pending_contiguous():
        return None
    if shape is None:
        shape = tensor.shape
    s0, s1, s2, s3 = shape
    if s0 <= 0 or s1 <= 0 or s2 <= 0 or s3 <= 0:
        return None
    # Fast path 1: zero-allocation direct base storage view for (B, S, H, D) -> transpose(1, 2).
    base = tensor._storage_view_base_object()
    if base is not None and base._storage_is_contiguous():
        bs = base.shape
        if len(bs) == 4 and bs[0] == s0 and bs[1] == s2 and bs[2] == s1 and bs[3] == s3:
            st2 = s1 * s3
            st0 = s2 * st2
            ts = tensor._storage_strides()
            if ts[0] == st0 and ts[1] == s3 and ts[2] == st2 and ts[3] == 1:
                b_off = base._storage_offset()
                if (tensor._storage_offset() == b_off
                        and (base.dtype is tensor.dtype or base.dtype == tensor.dtype)
                        and base.placement_backend == tensor.placement_backend
                        and (base.device_id < 0 or tensor.device_id < 0 or base.device_id == tensor.device_id)):
                    out_r = base if (no_grad or not base.requires_grad) else base.detach()
                    al = ((s0 * st0) < (1 << 30) and ((b_off | s3) & 7) == 0)
                    return out_r, (st0, s3, st2, 1), 0, al
    # Fast path 2: already dense contiguous (B, H, S, D).
    if tensor._storage_is_contiguous():
        st1 = s2 * s3
        st0 = s1 * st1
        out_r = tensor if (no_grad or not tensor.requires_grad) else tensor.detach()
        al = ((s0 * st0) < (1 << 30) and ((tensor._storage_offset() | s3) & 7) == 0)
        return out_r, (st0, st1, s3, 1), 0, al
    # Fast path 3: general multi-step/sliced transpose view via `_transpose_view_source()`.
    axes = tensor._transpose_view_axes()
    if len(axes):
        src = tensor._transpose_view_source()
        if src is not None and src._storage_is_contiguous():
            src_off = src._storage_offset()
            t_off = tensor._storage_offset()
            if t_off == src_off and axes == _TRANSPOSE_0213:
                ss = src.shape
                if len(ss) == 4 and ss[0] == s0 and ss[1] == s2 and ss[2] == s1 and ss[3] == s3:
                    st2 = s1 * s3
                    st0 = s2 * st2
                    out_r = src if (no_grad or not src.requires_grad) else src.detach()
                    al = ((s0 * st0) < (1 << 30) and ((src_off | s3) & 7) == 0)
                    return out_r, (st0, s3, st2, 1), 0, al
            st0, st1, st2, st3 = tensor._storage_strides()
            if st3 != 1 or st0 < 0 or st1 < 0 or st2 < 0:
                return None
            offset = t_off - src_off
            end = offset + (s0 - 1) * st0 + (s1 - 1) * st1 + (s2 - 1) * st2 + (s3 - 1)
            src_numel = src.numel()
            if offset >= 0 and end < src_numel:
                out_r = src if (no_grad or not src.requires_grad) else src.detach()
                al = (src_numel < (1 << 30)
                      and ((src_off | offset | st0 | st1 | st2) & 7) == 0)
                return out_r, (st0, st1, st2, st3), offset, al
    return None


def _dense_storage_layout_4d_bf16(tensor):
    """Resolve a (possibly pending) 4D view or PackedLinears slice to dense storage."""
    _Var = jt.Var
    if not isinstance(tensor, _Var) or tensor.ndim != 4:
        return None
    planner, lookup_packed_slice = _get_packed_slice_helpers()
    no_planner = planner.get() is None
    if no_planner:
        fast = _dense_storage_layout_4d_bf16_fast(tensor, bool(jt.flags.no_grad))
        if fast is not None:
            return fast[0], fast[1], fast[2]
    while (isinstance(tensor, _Var) and not tensor.is_finished
           and tensor._is_pending_contiguous()):
        ins = tensor._inputs()
        if not ins:
            break
        src = ins[0]
        if (isinstance(src, _Var) and src.ndim == 4
                and tuple(src.shape) == tuple(tensor.shape)
                and src.dtype == tensor.dtype
                and src.placement_backend == tensor.placement_backend):
            tensor = src
        else:
            break
    s0, s1, s2, s3 = tensor.shape
    st0, st1, st2, st3 = tensor._storage_strides()
    if s0 <= 0 or s1 <= 0 or s2 <= 0 or s3 <= 0 or st3 != 1 or st0 < 0 or st1 < 0 or st2 < 0:
        return None
    shape = (s0, s1, s2, s3)
    strides = (st0, st1, st2, st3)
    root = tensor
    if not root._storage_is_contiguous():
        seen = set()
        while not root._storage_is_contiguous():
            rvp = int(root.var_ptr)
            if rvp in seen:
                return None
            seen.add(rvp)
            parent = root._storage_view_base_object()
            if not isinstance(parent, _Var):
                if root.is_finished or not root._producer_is_view():
                    return None
                ins = root._inputs()
                if not ins:
                    return None
                parent = ins[0]
            if not isinstance(parent, _Var) or parent.var_ptr == root.var_ptr:
                return None
            root = parent
    if (root.dtype != tensor.dtype
            and _jittor_dtype_name(root.dtype) != _jittor_dtype_name(tensor.dtype)):
        return None
    if root.placement_backend != tensor.placement_backend:
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + (s0 - 1) * st0 + (s1 - 1) * st1 + (s2 - 1) * st2 + (s3 - 1)
    if offset < 0 or end >= int(root.numel()):
        return None
    if not no_planner:
        packed_root = root
        packed_info = lookup_packed_slice(packed_root)
        pseen = set()
        while packed_info is None and int(packed_root.var_ptr) not in pseen:
            pseen.add(int(packed_root.var_ptr))
            parent = packed_root._view_base_object()
            if not isinstance(parent, _Var):
                if packed_root.is_finished or not packed_root._producer_is_view():
                    break
                ins = packed_root._inputs()
                if not ins:
                    break
                parent = ins[0]
            if (not isinstance(parent, _Var) or parent.var_ptr == packed_root.var_ptr
                    or not parent._storage_is_contiguous()
                    or int(parent._storage_offset()) != int(packed_root._storage_offset())):
                break
            packed_root = parent
            packed_info = lookup_packed_slice(packed_root)
        if packed_info is not None:
            packed, start, stop = packed_info
            slice_cout = int(stop) - int(start)
            if (isinstance(packed, _Var) and packed._storage_is_contiguous()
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
                        out_p = packed if (jt.flags.no_grad or not packed.requires_grad) else packed.detach()
                        return out_p, tuple(new_strides), new_offset
    out_r = root if (jt.flags.no_grad or not root.requires_grad) else root.detach()
    return out_r, strides, offset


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


_SLIDING_WINDOW_CACHE = [None, 0]


def _detect_sliding_window_causal(attn_mask, q_len, k_len, batch):
    """Return window size W (1 <= W < q_len) iff attn_mask is an exact 4D
    causal sliding-window mask `(1|B, 1, L, L)` (bool or 0/-inf float), else 0."""
    if attn_mask is None or not isinstance(attn_mask, jt.Var):
        return 0
    if q_len != k_len or q_len < 128 or attn_mask.ndim != 4:
        return 0
    blocks = int(attn_mask.shape[0])
    if int(attn_mask.shape[1]) != 1 or blocks not in (1, int(batch)):
        return 0
    if int(attn_mask.shape[2]) != q_len or int(attn_mask.shape[3]) != k_len:
        return 0
    m_dtype = _jittor_dtype_name(attn_mask.dtype)
    if m_dtype not in ("bool", "float32", "bfloat16", "float16"):
        return 0
    from jittor._runtime import graph_replay, step_capture
    if bool(graph_replay._TRACING[0]):
        return 0

    def _build_valid_mask_2d(m2d):
        if m_dtype == "bool":
            return m2d, None
        # Match only -inf or exact dtype finfo.min hard-mask sentinels used by
        # HuggingFace sliding-window attention (finfo(bf16).min ~= -3.3895e38,
        # finfo(fp32).min ~= -3.4028e38, finfo(fp16).min == -65504.0), so
        # ordinary finite additive biases are never dropped as hard masks.
        thresh = -3.3895313892515355e38 if m_dtype in ("float32", "bfloat16") else -65504.0
        is_zero = (m2d == 0.0)
        is_masked = (m2d <= thresh)
        return is_zero, is_masked

    if step_capture.tracing():
        cap = step_capture._ACTIVE
        if cap is None:
            return 0
        ckey = ("sliding_causal", int(attn_mask.var_ptr), q_len, k_len, int(batch))
        cached = cap.mask_terms.get(ckey)
        if cached is not None:
            return cached
        pure_const = cap.scalar_epoch is None
        with jt.no_grad():
            blocks_val = attn_mask.reshape((blocks, q_len, k_len))
            valid_blocks, masked_blocks = _build_valid_mask_2d(blocks_val)

        def _guarded_pred(expr):
            if pure_const:
                res = expr._step_guarded_predicate(-1)
                return bool(res[0]) if (res is not None and len(res[1]) == 0) else None
            return step_capture.guarded_predicate(expr)

        def _verify_window(w_cand):
            with jt.no_grad():
                q_idx = jt.arange(q_len).reshape((q_len, 1))
                k_idx = jt.arange(k_len).reshape((1, k_len))
                expected = (k_idx <= q_idx).logical_and(k_idx > (q_idx - w_cand))
                exp_b = expected.reshape((1, q_len, k_len)).broadcast(valid_blocks.shape) if blocks > 1 else expected
                vb = valid_blocks.reshape((q_len, k_len)) if blocks == 1 else valid_blocks
                if masked_blocks is None:
                    eq_expr = (vb == exp_b).all()
                else:
                    mb = masked_blocks.reshape((q_len, k_len)) if blocks == 1 else masked_blocks
                    eq_expr = (vb == exp_b).logical_and(mb == exp_b.logical_not()).all()
            return _guarded_pred(eq_expr)

        # Fast path: re-verify the last observed sliding window in a single guarded predicate
        # (step_guarded_predicate supports up to 4M elements, whereas step_guarded_scalar caps at 4K).
        hint = _SLIDING_WINDOW_CACHE[1]
        if 1 <= hint < q_len:
            ok = _verify_window(hint)
            if ok is True:
                cap.mask_terms[ckey] = hint
                return hint
            if ok is None:
                cap.mask_terms[ckey] = 0
                return 0

        # General fallback: binary search W on the last query row using guarded_predicate only.
        lo, hi = 1, q_len
        while lo < hi:
            mid = (lo + hi) // 2
            with jt.no_grad():
                probe = valid_blocks[0, q_len - 1, q_len - 1 - mid]
            val = _guarded_pred(probe)
            if val is None:
                cap.mask_terms[ckey] = 0
                return 0
            if val:
                lo = mid + 1
            else:
                hi = mid
        ans = lo if (1 <= lo < q_len and _verify_window(lo) is True) else 0
        cap.mask_terms[ckey] = ans
        return ans

    try:
        base = attn_mask._view_base_id() if attn_mask._is_view() else -1
        ckey = (
            base, int(attn_mask.var_ptr) if base < 0 else 0,
            attn_mask._saved_storage_version(),
            tuple(int(s) for s in attn_mask.shape),
            int(attn_mask._storage_offset()),
            tuple(int(s) for s in attn_mask._storage_strides()),
        )
    except Exception:
        ckey = None
    if ckey is not None and _SLIDING_WINDOW_CACHE[0] == ckey:
        return _SLIDING_WINDOW_CACHE[1]
    with jt.no_grad():
        blocks_val = attn_mask.reshape((blocks, q_len, k_len))
        valid_blocks, masked_blocks = _build_valid_mask_2d(blocks_val)
        w_val = int(valid_blocks[0, q_len - 1, :].int32().sum().item())
        if not (1 <= w_val < q_len):
            ans = 0
        else:
            q_idx = jt.arange(q_len).reshape((q_len, 1))
            k_idx = jt.arange(k_len).reshape((1, k_len))
            expected = (k_idx <= q_idx).logical_and(k_idx > (q_idx - w_val))
            exp_b = expected.reshape((1, q_len, k_len)).broadcast(valid_blocks.shape) if blocks > 1 else expected
            vb = valid_blocks.reshape((q_len, k_len)) if blocks == 1 else valid_blocks
            if masked_blocks is None:
                ok = bool((vb == exp_b).all().item())
            else:
                mb = masked_blocks.reshape((q_len, k_len)) if blocks == 1 else masked_blocks
                ok = bool((vb == exp_b).logical_and(mb == exp_b.logical_not()).all().item())
            ans = w_val if ok else 0
    if ckey is not None:
        _SLIDING_WINDOW_CACHE[0], _SLIDING_WINDOW_CACHE[1] = ckey, ans
    return ans


def _peel_neox_rope_4d_bf16(tensor, batch, length, head_dim):
    """If ``tensor`` is a pending 4D BF16 NeoX RoPE output whose input resolves
    to a dense 4D strided/PackedLinears view, return
    ``((x_root, x_strides, x_offset), cos_root, cos_sb, sin_root, sin_sb)``."""
    from .rms_norm_cuda import _lookup_neox_rope_bf16_src, _resolve_neox_freq_layout
    entry = _lookup_neox_rope_bf16_src(tensor)
    if entry is None:
        return None
    x, cosine, sine, versions = entry
    if (not isinstance(x, jt.Var) or not isinstance(cosine, jt.Var) or not isinstance(sine, jt.Var)
            or (x._saved_storage_version(), cosine._saved_storage_version(),
                sine._saved_storage_version()) != versions):
        return None
    if (_jittor_dtype_name(x.dtype) != "bfloat16"
            or _jittor_dtype_name(cosine.dtype) != "bfloat16"
            or _jittor_dtype_name(sine.dtype) != "bfloat16"):
        return None
    tshape = tuple(int(s) for s in tensor.shape)
    if tuple(int(s) for s in x.shape) != tshape:
        return None
    freq_roots = []
    freq_sbs = []
    for f in (cosine, sine):
        flay = _resolve_neox_freq_layout(f, tshape)
        if flay is None:
            return None
        froot, fstrides = flay
        # Unwrap zero-copy contiguous views (e.g. unsqueeze(1)) to the shared base tensor.
        seen = set()
        while int(froot.var_ptr) not in seen:
            seen.add(int(froot.var_ptr))
            parent = froot._view_base_object()
            if not isinstance(parent, jt.Var):
                if froot.is_finished or not froot._producer_is_view():
                    break
                ins = froot._inputs()
                if not ins:
                    break
                parent = ins[0]
            if (not isinstance(parent, jt.Var) or parent.var_ptr == froot.var_ptr
                    or not parent._storage_is_contiguous()
                    or int(parent._storage_offset()) != int(froot._storage_offset())
                    or int(parent.numel()) != int(froot.numel())
                    or _jittor_dtype_name(parent.dtype) != "bfloat16"):
                break
            froot = parent
        if (not froot._storage_is_contiguous()
                or int(froot._storage_offset()) != 0
                or fstrides[1] != 0 or fstrides[2] != head_dim or fstrides[3] != 1):
            return None
        freq_roots.append(froot)
        freq_sbs.append(int(fstrides[0]))
    lay = _dense_storage_layout_4d_bf16(x)
    if lay is None:
        return None
    return lay, freq_roots[0], freq_sbs[0], freq_roots[1], freq_sbs[1]


@lru_cache(maxsize=128)
def _bf16_mma_fa2_d64_header(bn, sk, is_causal, seq_major_out, aligned_qkv=True,
                             two_stream=False, group_size=1, window_size=0,
                             fuse_neox_rope=False):
    bm = 64
    nt_half = bn // 16
    n_sreg = bn // 8
    q_iters = (bm * 8) // 128
    kv_iters = (bn * 8) // 128
    stype = "int" if aligned_qkv else "long long"
    h_kv_expr = "h" if group_size == 1 else f"(h / {group_size})"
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
    rope_params = (
        "\n        const __nv_bfloat16* __restrict__ COS, int cos_sb,\n"
        "        const __nv_bfloat16* __restrict__ SIN, int sin_sb,"
    ) if fuse_neox_rope else ""
    rope_helper = """
    auto apply_neox_rope_smem = [&](__nv_bfloat16* buf, int row_base, int limit) {
        const __nv_bfloat16* cb = COS + b * cos_sb;
        const __nv_bfloat16* sb = SIN + b * sin_sb;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            int r = idx >> 2;
            int c = idx & 3;
            int gr = row_base + r;
            if (gr < limit) {
                __nv_bfloat16* p_lo = buf + r * 64 + jt_bf16_fa2_swz(r, c);
                __nv_bfloat16* p_hi = buf + r * 64 + jt_bf16_fa2_swz(r, c + 4);
                uint4 lo_raw = *reinterpret_cast<const uint4*>(p_lo);
                uint4 hi_raw = *reinterpret_cast<const uint4*>(p_hi);
                uint4 clo_raw = *reinterpret_cast<const uint4*>(cb + gr * 64 + c * 8);
                uint4 chi_raw = *reinterpret_cast<const uint4*>(cb + gr * 64 + 32 + c * 8);
                uint4 slo_raw = *reinterpret_cast<const uint4*>(sb + gr * 64 + c * 8);
                uint4 shi_raw = *reinterpret_cast<const uint4*>(sb + gr * 64 + 32 + c * 8);
                const __nv_bfloat16* lp = reinterpret_cast<const __nv_bfloat16*>(&lo_raw);
                const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hi_raw);
                const __nv_bfloat16* cl = reinterpret_cast<const __nv_bfloat16*>(&clo_raw);
                const __nv_bfloat16* ch = reinterpret_cast<const __nv_bfloat16*>(&chi_raw);
                const __nv_bfloat16* sl = reinterpret_cast<const __nv_bfloat16*>(&slo_raw);
                const __nv_bfloat16* sh = reinterpret_cast<const __nv_bfloat16*>(&shi_raw);
                uint4 olo_raw, ohi_raw;
                __nv_bfloat16* ol = reinterpret_cast<__nv_bfloat16*>(&olo_raw);
                __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ohi_raw);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float x0 = __bfloat162float(lp[k]);
                    float x1 = __bfloat162float(hp[k]);
                    float c0 = __bfloat162float(cl[k]);
                    float c1 = __bfloat162float(ch[k]);
                    float s0 = __bfloat162float(sl[k]);
                    float s1 = __bfloat162float(sh[k]);
                    ol[k] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x0, c0), __fmul_rn(-x1, s0)));
                    oh[k] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c1), __fmul_rn(x0, s1)));
                }
                *reinterpret_cast<uint4*>(p_lo) = olo_raw;
                *reinterpret_cast<uint4*>(p_hi) = ohi_raw;
            }
        }
        __syncthreads();
    };""" if fuse_neox_rope else ""
    rotate_q_call = "apply_neox_rope_smem(smem, q_block, Lq);" if fuse_neox_rope else ""
    rotate_k_init_call = ""
    rotate_k_next_call = ""

    if two_stream:
        assert aligned_qkv and not fuse_neox_rope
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
            f"const int h_kv = {h_kv_expr};\n"
            "    const __nv_bfloat16* q0b = Q0 + b * q0sb + h * q0sh;\n"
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
        const __nv_bfloat16* s0 = S0 + b * s0sb + h_kv * s0sh;
        const __nv_bfloat16* s1 = S1 + b * s1sb + h_kv * s1sh;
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
            f"        const __nv_bfloat16* __restrict__ V, {stype} vsb, {stype} vsh, {stype} vss,{rope_params}"
        )
        base_ptr_decls = (
            f"const int h_kv = {h_kv_expr};\n"
            f"    const __nv_bfloat16* qb = Q + ({stype})b * qsb + ({stype})h * qsh;\n"
            f"    const __nv_bfloat16* kb = K + ({stype})b * ksb + ({stype})h_kv * ksh;\n"
            f"    const __nv_bfloat16* vb = V + ({stype})b * vsb + ({stype})h_kv * vsh;"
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
        assert not fuse_neox_rope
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
            f"const int h_kv = {h_kv_expr};\n"
            f"    const __nv_bfloat16* qb = Q + ({stype})b * qsb + ({stype})h * qsh;\n"
            f"    const __nv_bfloat16* kb = K + ({stype})b * ksb + ({stype})h_kv * ksh;\n"
            f"    const __nv_bfloat16* vb = V + ({stype})b * vsb + ({stype})h_kv * vsh;"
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

    if is_causal and window_size > 0:
        w = int(window_size)
        tile_bounds = f"""
    const int win_min_k = max(0, q_block - {w - 1});
    const int t_start = win_min_k / {bn};
    const int t_end = (min(Lk, q_block + {bm}) + {bn} - 1) / {bn};
    const int t_full_start = max(t_start, min(t_end, (max(0, q_block + {bm} - {w}) + {bn} - 1) / {bn}));
    const int t_full_end = max(t_full_start, min(t_end, min(Lk, q_block) / {bn}));"""
        rmax_guard_r0 = f"c0 < Lk && c0 <= r0 && c0 > r0 - {w}"
        rmax_guard_r0p = f"c0 + 1 < Lk && c0 + 1 <= r0 && c0 + 1 > r0 - {w}"
        rmax_guard_r1 = f"c0 < Lk && c0 <= r1 && c0 > r1 - {w}"
        rmax_guard_r1p = f"c0 + 1 < Lk && c0 + 1 <= r1 && c0 + 1 > r1 - {w}"
        p_guard_a0 = f"ca < Lk && ca <= r0 && ca > r0 - {w}"
        p_guard_a0p = f"ca + 1 < Lk && ca + 1 <= r0 && ca + 1 > r0 - {w}"
        p_guard_a1 = f"ca < Lk && ca <= r1 && ca > r1 - {w}"
        p_guard_a1p = f"ca + 1 < Lk && ca + 1 <= r1 && ca + 1 > r1 - {w}"
        p_guard_b0 = f"cb < Lk && cb <= r0 && cb > r0 - {w}"
        p_guard_b0p = f"cb + 1 < Lk && cb + 1 <= r0 && cb + 1 > r0 - {w}"
        p_guard_b1 = f"cb < Lk && cb <= r1 && cb > r1 - {w}"
        p_guard_b1p = f"cb + 1 < Lk && cb + 1 <= r1 && cb + 1 > r1 - {w}"
    elif is_causal:
        tile_bounds = f"""
    const int total_tiles = (min(Lk, q_block + {bm}) + {bn} - 1) / {bn};
    const int t_start = 0;
    const int t_end = total_tiles;
    const int t_full_start = 0;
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
    const int t_full_start = 0;
    const int t_full_end = min(t_end, Lk / {bn});"""
        else:
            tile_bounds = f"""
    const int total_tiles = (Lk + {bn} - 1) / {bn};
    const int tiles_per_split = (total_tiles + {sk} - 1) / {sk};
    const int t_start = sk * tiles_per_split;
    const int t_end = min(total_tiles, t_start + tiles_per_split);
    const int t_full_start = t_start;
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
        bh_sk_decls = "const int bh = bh_sk;"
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
        bh_sk_decls = f"const int bh = (int)(bh_sk / {sk}); const int sk = (int)(bh_sk - bh * {sk});"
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

__global__ __launch_bounds__(128, {2 if bn == 64 else 4})
static void jt_bf16_mma_fa2_d64(
        {qkv_params}
        __nv_bfloat16* __restrict__ O{extra_params},
        int H, int Lq, int Lk, float scale_log2e) {{
    constexpr int BN = {bn};
    constexpr int NT_HALF = {nt_half};
    constexpr int N_SREG = {n_sreg};
    const int q_tiles = (Lq + {bm - 1}) / {bm};
    const int bh_sk_count = (int)(gridDim.x / (unsigned)q_tiles);
    const int q_tile_raw = (int)(blockIdx.x / (unsigned)bh_sk_count);
    const int bh_sk = (int)(blockIdx.x - (unsigned)q_tile_raw * (unsigned)bh_sk_count);
    const int q_block = ({'q_tiles - 1 - q_tile_raw' if (is_causal and sk == 1) else 'q_tile_raw'}) * {bm};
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
{rope_helper}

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
    {rotate_q_call}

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
        {rotate_k_init_call}
    }}

    for (int t = t_start; t < t_end; ++t) {{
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

        if (t >= t_full_start && t < t_full_end) {{
            float rmax[2] = {{-INFINITY, -INFINITY}};
            if (scale_log2e >= 0.0f) {{
                #pragma unroll
                for (int j = 0; j < N_SREG; ++j) {{
                    rmax[0] = fmaxf(rmax[0], fmaxf(s_reg[j][0], s_reg[j][1]));
                    rmax[1] = fmaxf(rmax[1], fmaxf(s_reg[j][2], s_reg[j][3]));
                }}
                rmax[0] *= scale_log2e;
                rmax[1] *= scale_log2e;
            }} else {{
                #pragma unroll
                for (int j = 0; j < N_SREG; ++j) {{
                    rmax[0] = fmaxf(rmax[0], fmaxf(s_reg[j][0] * scale_log2e, s_reg[j][1] * scale_log2e));
                    rmax[1] = fmaxf(rmax[1], fmaxf(s_reg[j][2] * scale_log2e, s_reg[j][3] * scale_log2e));
                }}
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
        }} else {{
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
        }}

        if (t + 1 < t_end) {{
            asm volatile("cp.async.wait_group 0;\\n");
            __syncthreads();
            {rotate_k_next_call}
        }}
    }}
    {epilogue}
}}
{combine_kernel}
}} // namespace jittor
"""


@lru_cache(maxsize=128)
def _bf16_mma_fa2_wide_header(head_dim, sk, is_causal, seq_major_out, aligned_qkv=True,
                              group_size=1, window_size=0, return_stats=False):
    """High-throughput SM80+ BF16 TensorCore FA2 for wide head_dim (128, 256, 512).

    BM=32, BN=64, 2D warp grid (2 warps on M=16 x WD warps on D/N):
      - D=128/256: WD=2 (4 warps = 128 threads, 32/64 FP32 o_reg per thread, 0 spills)
      - D=512:     WD=4 (8 warps = 256 threads, 64 FP32 o_reg per thread, 0 spills)
      - Dynamic SMEM holds sQ (32xD) + double-buffered sKV (2x64x64) + sP (32x64).
      - Supports optional Split-KV (sk=2) for low-CTA causal/full attention + GQA + sliding window.
    """
    assert head_dim in (128, 256, 512)
    wd = 4 if head_dim == 512 else 2
    threads = 64 * wd
    d_chunks = head_dim // 64
    d_vec8 = head_dim // 8
    q_iters = (32 * d_vec8) // threads
    kv_iters = (64 * 8) // threads
    s_nt_half = 4 // wd
    s_cols_per_warp = 64 // wd
    n_sreg = s_cols_per_warp // 8
    v_nt_per_warp = 4 // wd
    o_reg_cnt = (d_chunks // wd) * 8
    min_blocks = 3 if head_dim == 128 else (2 if head_dim == 256 else 1)
    stype = "int" if aligned_qkv else "long long"
    h_kv_expr = "h" if group_size == 1 else f"(h / {group_size})"
    out_off_r0 = (
        f"((long long)b * Lq + r0) * (long long)H * {head_dim}LL + (long long)h * {head_dim}LL"
        if seq_major_out else
        f"((long long)bh * Lq + r0) * {head_dim}LL"
    )
    out_off_r1 = (
        f"((long long)b * Lq + r1) * (long long)H * {head_dim}LL + (long long)h * {head_dim}LL"
        if seq_major_out else
        f"((long long)bh * Lq + r1) * {head_dim}LL"
    )
    comb_out_off = (
        f"((long long)b * Lq + r) * (long long)H * {head_dim}LL + (long long)h * {head_dim}LL"
        if seq_major_out else
        f"((long long)bh * Lq + r) * {head_dim}LL"
    )

    if aligned_qkv:
        ld8_helper = ""
        align_decls = ""
        load_q_body = "jt_bf16_fa2_cp16(dst, qb + qr * qss + col_chunk * 8);"
        load_kv_body = "jt_bf16_fa2_cp16(dp, src + kr * ss + dc * 64 + c * 8);"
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
        load_q_body = (
            "const __nv_bfloat16* gp = qb + (long long)qr * qss + col_chunk * 8; "
            "if (q_aligned) jt_bf16_fa2_cp16(dst, gp); "
            "else *reinterpret_cast<uint4*>(dst) = jt_bf16_fa2_ld8(gp);"
        )
        load_kv_body = (
            "const __nv_bfloat16* gp = src + (long long)kr * ss + dc * 64 + c * 8; "
            "if (aligned) jt_bf16_fa2_cp16(dp, gp); "
            "else *reinterpret_cast<uint4*>(dp) = jt_bf16_fa2_ld8(gp);"
        )

    if is_causal and window_size > 0:
        w = int(window_size)
        base_bounds = f"""
    const int base_t_start = max(0, q_block - {w - 1}) / 64;
    const int base_t_end = (min(Lk, q_block + 32) + 63) / 64;
    const int full_lo = (max(0, q_block + 32 - {w}) + 63) / 64;
    const int full_hi = min(Lk, q_block) / 64;"""
        g_r0 = f"c0 < Lk && c0 <= r0 && c0 > r0 - {w}"
        g_r0p = f"c0 + 1 < Lk && c0 + 1 <= r0 && c0 + 1 > r0 - {w}"
        g_r1 = f"c0 < Lk && c0 <= r1 && c0 > r1 - {w}"
        g_r1p = f"c0 + 1 < Lk && c0 + 1 <= r1 && c0 + 1 > r1 - {w}"
        pg_00 = f"cg < Lk && cg <= r0 && cg > r0 - {w}"
        pg_01 = f"cg + 1 < Lk && cg + 1 <= r0 && cg + 1 > r0 - {w}"
        pg_10 = f"cg < Lk && cg <= r1 && cg > r1 - {w}"
        pg_11 = f"cg + 1 < Lk && cg + 1 <= r1 && cg + 1 > r1 - {w}"
    elif is_causal:
        base_bounds = """
    const int base_t_start = 0;
    const int base_t_end = (min(Lk, q_block + 32) + 63) / 64;
    const int full_lo = 0;
    const int full_hi = min(Lk, q_block) / 64;"""
        g_r0 = "c0 < Lk && c0 <= r0"
        g_r0p = "c0 + 1 < Lk && c0 + 1 <= r0"
        g_r1 = "c0 < Lk && c0 <= r1"
        g_r1p = "c0 + 1 < Lk && c0 + 1 <= r1"
        pg_00 = "cg < Lk && cg <= r0"
        pg_01 = "cg + 1 < Lk && cg + 1 <= r0"
        pg_10 = "cg < Lk && cg <= r1"
        pg_11 = "cg + 1 < Lk && cg + 1 <= r1"
    else:
        base_bounds = """
    const int base_t_start = 0;
    const int base_t_end = (Lk + 63) / 64;
    const int full_lo = 0;
    const int full_hi = Lk / 64;"""
        g_r0 = "c0 < Lk"
        g_r0p = "c0 + 1 < Lk"
        g_r1 = "c0 < Lk"
        g_r1p = "c0 + 1 < Lk"
        pg_00 = "cg < Lk"
        pg_01 = "cg + 1 < Lk"
        pg_10 = "cg < Lk"
        pg_11 = "cg + 1 < Lk"

    if sk == 1:
        extra_params = ", float* __restrict__ LSE" if return_stats else ""
        bh_sk_decls = "const int bh = bh_sk;"
        split_bounds = """
    const int t_start = base_t_start;
    const int t_end = base_t_end;
    const int t_full_start = max(t_start, min(t_end, full_lo));
    const int t_full_end = max(t_full_start, min(t_end, full_hi));"""
        empty_split_exit = ""
        stats_store = """
    if (wd == 0 && (lane & 3) == 0) {
        const float lse0 = (l_sum[0] > 0.0f) ? (m_scaled[0] * 0.6931471805599453f + logf(l_sum[0])) : -INFINITY;
        const float lse1 = (l_sum[1] > 0.0f) ? (m_scaled[1] * 0.6931471805599453f + logf(l_sum[1])) : -INFINITY;
        const long long base_lse = (long long)bh * Lq;
        if (r0 < Lq) LSE[base_lse + r0] = lse0;
        if (r1 < Lq) LSE[base_lse + r1] = lse1;
    }""" if return_stats else ""
        epilogue = f"""
    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;{stats_store}
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {{
        int o_base = dc * ({v_nt_per_warp} * 2);
        #pragma unroll
        for (int nt = 0; nt < {v_nt_per_warp}; ++nt) {{
            int col0 = dc * 64 + (wd * {v_nt_per_warp} + nt) * 16 + col_in_tile;
            int col1 = col0 + 8;
            if (r0 < Lq) {{
                *reinterpret_cast<__nv_bfloat162*>(O + {out_off_r0} + col0) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 0][0] * inv0, o_reg[o_base + nt*2 + 0][1] * inv0);
                *reinterpret_cast<__nv_bfloat162*>(O + {out_off_r0} + col1) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 1][0] * inv0, o_reg[o_base + nt*2 + 1][1] * inv0);
            }}
            if (r1 < Lq) {{
                *reinterpret_cast<__nv_bfloat162*>(O + {out_off_r1} + col0) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 0][2] * inv1, o_reg[o_base + nt*2 + 0][3] * inv1);
                *reinterpret_cast<__nv_bfloat162*>(O + {out_off_r1} + col1) =
                    __floats2bfloat162_rn(o_reg[o_base + nt*2 + 1][2] * inv1, o_reg[o_base + nt*2 + 1][3] * inv1);
            }}
        }}
    }}"""
        combine_kernel = ""
    else:
        extra_params = ", float* __restrict__ O_part, float* __restrict__ LSE_part"
        bh_sk_decls = f"const int bh = (int)(bh_sk / {sk}); const int sk_idx = (int)(bh_sk - bh * {sk});"
        split_bounds = f"""
    const int span_tiles = max(0, base_t_end - base_t_start);
    const int tiles_per_split = (span_tiles + {sk} - 1) / {sk};
    const int t_start = base_t_start + sk_idx * tiles_per_split;
    const int t_end = min(base_t_end, t_start + tiles_per_split);
    const int t_full_start = max(t_start, min(t_end, full_lo));
    const int t_full_end = max(t_full_start, min(t_end, full_hi));"""
        empty_split_exit = f"""
    if (t_start >= t_end) {{
        if (wd == 0 && (lane & 3) == 0) {{
            long long base_lse = ((long long)bh * {sk} + sk_idx) * Lq;
            if (r0 < Lq) LSE_part[base_lse + r0] = -INFINITY;
            if (r1 < Lq) LSE_part[base_lse + r1] = -INFINITY;
        }}
        return;
    }}"""
        epilogue = f"""
    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    const float lse0 = (l_sum[0] > 0.0f) ? (m_scaled[0] + __log2f(l_sum[0])) : -INFINITY;
    const float lse1 = (l_sum[1] > 0.0f) ? (m_scaled[1] + __log2f(l_sum[1])) : -INFINITY;
    long long base_lse = ((long long)bh * {sk} + sk_idx) * Lq;
    if (wd == 0 && (lane & 3) == 0) {{
        if (r0 < Lq) LSE_part[base_lse + r0] = lse0;
        if (r1 < Lq) LSE_part[base_lse + r1] = lse1;
    }}
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {{
        int o_base = dc * ({v_nt_per_warp} * 2);
        #pragma unroll
        for (int nt = 0; nt < {v_nt_per_warp}; ++nt) {{
            int col0 = dc * 64 + (wd * {v_nt_per_warp} + nt) * 16 + col_in_tile;
            int col1 = col0 + 8;
            if (r0 < Lq) {{
                *reinterpret_cast<float2*>(O_part + (base_lse + r0) * {head_dim}LL + col0) =
                    make_float2(o_reg[o_base + nt*2 + 0][0] * inv0, o_reg[o_base + nt*2 + 0][1] * inv0);
                *reinterpret_cast<float2*>(O_part + (base_lse + r0) * {head_dim}LL + col1) =
                    make_float2(o_reg[o_base + nt*2 + 1][0] * inv0, o_reg[o_base + nt*2 + 1][1] * inv0);
            }}
            if (r1 < Lq) {{
                *reinterpret_cast<float2*>(O_part + (base_lse + r1) * {head_dim}LL + col0) =
                    make_float2(o_reg[o_base + nt*2 + 0][2] * inv1, o_reg[o_base + nt*2 + 0][3] * inv1);
                *reinterpret_cast<float2*>(O_part + (base_lse + r1) * {head_dim}LL + col1) =
                    make_float2(o_reg[o_base + nt*2 + 1][2] * inv1, o_reg[o_base + nt*2 + 1][3] * inv1);
            }}
        }}
    }}"""
        combine_kernel = f"""
__global__ __launch_bounds__(128)
static void jt_bf16_fa2_combine_d{head_dim}(
        const float* __restrict__ O_part, const float* __restrict__ LSE_part,
        __nv_bfloat16* __restrict__ O, int BH, int H, int Lq) {{
    int row_idx = blockIdx.x;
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
    float w[{sk}];
    float wsum = 0.0f;
    #pragma unroll
    for (int s = 0; s < {sk}; ++s) {{
        w[s] = (lse[s] > -INFINITY) ? jt_bf16_fa2_exp2f(lse[s] - mmax) : 0.0f;
        wsum += w[s];
    }}
    float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    #pragma unroll
    for (int c = threadIdx.x * 2; c < {head_dim}; c += 256) {{
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < {sk}; ++s) {{
            if (w[s] > 0.0f) {{
                float2 v = *reinterpret_cast<const float2*>(
                    O_part + (((long long)bh * {sk} + s) * Lq + r) * {head_dim}LL + c);
                a0 = fmaf(w[s], v.x, a0);
                a1 = fmaf(w[s], v.y, a1);
            }}
        }}
        *reinterpret_cast<__nv_bfloat162*>(O + {comb_out_off} + c) =
            __floats2bfloat162_rn(a0 * inv, a1 * inv);
    }}
}}"""

    aligned_param = "" if aligned_qkv else ", bool aligned"
    k_aligned_arg = "" if aligned_qkv else ", k_aligned"
    v_aligned_arg = "" if aligned_qkv else ", v_aligned"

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

__global__ __launch_bounds__({threads}, {min_blocks})
static void jt_bf16_mma_fa2_d{head_dim}(
        const __nv_bfloat16* __restrict__ Q, {stype} qsb, {stype} qsh, {stype} qss,
        const __nv_bfloat16* __restrict__ K, {stype} ksb, {stype} ksh, {stype} kss,
        const __nv_bfloat16* __restrict__ V, {stype} vsb, {stype} vsh, {stype} vss,
        __nv_bfloat16* __restrict__ O{extra_params},
        int H, int Lq, int Lk, float scale_log2e) {{
    constexpr int D_CHUNKS = {d_chunks};
    constexpr int WD = {wd};
    const int q_tiles = (Lq + 31) / 32;
    const int bh_sk_count = (int)(gridDim.x / (unsigned)q_tiles);
    const int q_tile_raw = (int)(blockIdx.x / (unsigned)bh_sk_count);
    const int bh_sk = (int)(blockIdx.x - (unsigned)q_tile_raw * (unsigned)bh_sk_count);
    const int q_block = ({'q_tiles - 1 - q_tile_raw' if is_causal else 'q_tile_raw'}) * 32;
    {bh_sk_decls}
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_kv = {h_kv_expr};
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WD;
    const int wd = warp - wm * WD;
    const int r0_local = lane >> 2;
    const int r1_local = r0_local + 8;
    const int r0 = q_block + wm * 16 + r0_local;
    const int r1 = r0 + 8;
    const int col_in_tile = (lane & 3) * 2;
    const int q_row_off = wm * 16;

    {base_bounds}
    {split_bounds}
    {empty_split_exit}

    const __nv_bfloat16* qb = Q + ({stype})b * qsb + ({stype})h * qsh;
    const __nv_bfloat16* kb = K + ({stype})b * ksb + ({stype})h_kv * ksh;
    const __nv_bfloat16* vb = V + ({stype})b * vsb + ({stype})h_kv * vsh;
    {align_decls}

    extern __shared__ __align__(16) __nv_bfloat16 smem_dyn[];
    __nv_bfloat16* sQ = smem_dyn;
    __nv_bfloat16* sKV = sQ + 32 * {head_dim};
    __nv_bfloat16* sP = sKV + 2 * 64 * 64;
    __shared__ float smem_max[2][WD][16];
    __shared__ float smem_sum[2][WD][16];

    #pragma unroll
    for (int i = 0; i < {q_iters}; ++i) {{
        int idx = tid + i * {threads};
        int r = idx / {d_vec8};
        int col_chunk = idx - r * {d_vec8};
        int dc = col_chunk >> 3;
        int c = col_chunk & 7;
        int qr = q_block + r;
        __nv_bfloat16* dst = sQ + dc * (32 * 64) + r * 64 + jt_bf16_fa2_swz(r, c);
        if (qr < Lq) {{
            {load_q_body}
        }} else {{
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }}
    }}
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\\n");
    __syncthreads();

    auto load_kv = [&](int k0, int dc, const __nv_bfloat16* src, {stype} ss{aligned_param}, __nv_bfloat16* dst) {{
        #pragma unroll
        for (int i = 0; i < {kv_iters}; ++i) {{
            int idx = tid + i * {threads};
            int r = idx >> 3;
            int c = idx & 7;
            int kr = k0 + r;
            __nv_bfloat16* dp = dst + r * 64 + jt_bf16_fa2_swz(r, c);
            if (kr < Lk) {{
                {load_kv_body}
            }} else {{
                *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }}
        }}
        asm volatile("cp.async.commit_group;\\n");
    }};

    float o_reg[{o_reg_cnt}][4];
    #pragma unroll
    for (int j = 0; j < {o_reg_cnt}; ++j) o_reg[j][0] = o_reg[j][1] = o_reg[j][2] = o_reg[j][3] = 0.0f;
    float m_scaled[2] = {{-INFINITY, -INFINITY}};
    float l_sum[2] = {{0.0f, 0.0f}};

    if (t_start < t_end) {{
        load_kv(t_start * 64, 0, kb, kss{k_aligned_arg}, sKV);
        asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
    }}

    for (int t = t_start; t < t_end; ++t) {{
        const int k0 = t * 64;
        float s_reg[{n_sreg}][4];
        #pragma unroll
        for (int j = 0; j < {n_sreg}; ++j) s_reg[j][0] = s_reg[j][1] = s_reg[j][2] = s_reg[j][3] = 0.0f;

        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {{
            __nv_bfloat16* sk_cur = sKV + (dc & 1) * (64 * 64);
            __nv_bfloat16* sk_nxt = sKV + ((dc + 1) & 1) * (64 * 64);
            if (dc + 1 < D_CHUNKS) {{
                load_kv(k0, dc + 1, kb, kss{k_aligned_arg}, sk_nxt);
            }} else {{
                load_kv(k0, 0, vb, vss{v_aligned_arg}, sk_nxt);
            }}
            const __nv_bfloat16* sQc = sQ + dc * (32 * 64);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {{
                int qr = q_row_off + (lane & 15);
                int qc = kt * 2 + ((lane >> 4) & 1);
                uint32_t q0, q1, q2, q3;
                jt_bf16_fa2_ldm4(q0, q1, q2, q3, sQc + qr * 64 + jt_bf16_fa2_swz(qr, qc));
                #pragma unroll
                for (int nt = 0; nt < {s_nt_half}; ++nt) {{
                    int kr = (wd * {s_nt_half} + nt) * 16 + (lane & 15);
                    uint32_t b0, b1, b2, b3;
                    jt_bf16_fa2_ldm4(b0, b2, b1, b3, sk_cur + kr * 64 + jt_bf16_fa2_swz(kr, qc));
                    jt_bf16_fa2_mma(s_reg[nt*2+0][0], s_reg[nt*2+0][1], s_reg[nt*2+0][2], s_reg[nt*2+0][3],
                                    q0, q1, q2, q3, b0, b1);
                    jt_bf16_fa2_mma(s_reg[nt*2+1][0], s_reg[nt*2+1][1], s_reg[nt*2+1][2], s_reg[nt*2+1][3],
                                    q0, q1, q2, q3, b2, b3);
                }}
            }}
            asm volatile("cp.async.wait_group 0;\\n");
            __syncthreads();
        }}

        float wmax[2] = {{-INFINITY, -INFINITY}};
        if (t >= t_full_start && t < t_full_end) {{
            if (scale_log2e >= 0.0f) {{
                #pragma unroll
                for (int j = 0; j < {n_sreg}; ++j) {{
                    wmax[0] = fmaxf(wmax[0], fmaxf(s_reg[j][0], s_reg[j][1]));
                    wmax[1] = fmaxf(wmax[1], fmaxf(s_reg[j][2], s_reg[j][3]));
                }}
                wmax[0] *= scale_log2e;
                wmax[1] *= scale_log2e;
            }} else {{
                #pragma unroll
                for (int j = 0; j < {n_sreg}; ++j) {{
                    wmax[0] = fmaxf(wmax[0], fmaxf(s_reg[j][0] * scale_log2e, s_reg[j][1] * scale_log2e));
                    wmax[1] = fmaxf(wmax[1], fmaxf(s_reg[j][2] * scale_log2e, s_reg[j][3] * scale_log2e));
                }}
            }}
        }} else {{
            #pragma unroll
            for (int j = 0; j < {n_sreg}; ++j) {{
                int c0 = k0 + wd * {s_cols_per_warp} + j * 8 + col_in_tile;
                if ({g_r0})  wmax[0] = fmaxf(wmax[0], s_reg[j][0] * scale_log2e);
                if ({g_r0p}) wmax[0] = fmaxf(wmax[0], s_reg[j][1] * scale_log2e);
                if ({g_r1})  wmax[1] = fmaxf(wmax[1], s_reg[j][2] * scale_log2e);
                if ({g_r1p}) wmax[1] = fmaxf(wmax[1], s_reg[j][3] * scale_log2e);
            }}
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            wmax[r] = fmaxf(wmax[r], __shfl_xor_sync(0xffffffffu, wmax[r], 2));
            wmax[r] = fmaxf(wmax[r], __shfl_xor_sync(0xffffffffu, wmax[r], 1));
        }}
        if ((lane & 3) == 0) {{
            smem_max[wm][wd][r0_local] = wmax[0];
            smem_max[wm][wd][r1_local] = wmax[1];
        }}
        __syncthreads();

        float rmax[2] = {{-INFINITY, -INFINITY}};
        #pragma unroll
        for (int w = 0; w < WD; ++w) {{
            rmax[0] = fmaxf(rmax[0], smem_max[wm][w][r0_local]);
            rmax[1] = fmaxf(rmax[1], smem_max[wm][w][r1_local]);
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            if (rmax[r] > m_scaled[r]) {{
                if (m_scaled[r] > -INFINITY) {{
                    float a = jt_bf16_fa2_exp2f(m_scaled[r] - rmax[r]);
                    l_sum[r] *= a;
                    #pragma unroll
                    for (int j = 0; j < {o_reg_cnt}; ++j) {{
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
        if (t >= t_full_start && t < t_full_end) {{
            #pragma unroll
            for (int j = 0; j < {n_sreg}; ++j) {{
                int col_local = wd * {s_cols_per_warp} + j * 8 + col_in_tile;
                float p00 = jt_bf16_fa2_exp2f(fmaf(s_reg[j][0], scale_log2e, neg_m0));
                float p01 = jt_bf16_fa2_exp2f(fmaf(s_reg[j][1], scale_log2e, neg_m0));
                float p10 = jt_bf16_fa2_exp2f(fmaf(s_reg[j][2], scale_log2e, neg_m1));
                float p11 = jt_bf16_fa2_exp2f(fmaf(s_reg[j][3], scale_log2e, neg_m1));
                psum[0] += p00 + p01;
                psum[1] += p10 + p11;
                int cc = col_local >> 3;
                int off = col_local & 7;
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r0_local) * 64 + jt_bf16_fa2_swz(q_row_off + r0_local, cc) + off) =
                    __floats2bfloat162_rn(p00, p01);
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r1_local) * 64 + jt_bf16_fa2_swz(q_row_off + r1_local, cc) + off) =
                    __floats2bfloat162_rn(p10, p11);
            }}
        }} else {{
            #pragma unroll
            for (int j = 0; j < {n_sreg}; ++j) {{
                int col_local = wd * {s_cols_per_warp} + j * 8 + col_in_tile;
                int cg = k0 + col_local;
                float p00 = ({pg_00}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[j][0], scale_log2e, neg_m0)) : 0.0f;
                float p01 = ({pg_01}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[j][1], scale_log2e, neg_m0)) : 0.0f;
                float p10 = ({pg_10}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[j][2], scale_log2e, neg_m1)) : 0.0f;
                float p11 = ({pg_11}) ? jt_bf16_fa2_exp2f(fmaf(s_reg[j][3], scale_log2e, neg_m1)) : 0.0f;
                psum[0] += p00 + p01;
                psum[1] += p10 + p11;
                int cc = col_local >> 3;
                int off = col_local & 7;
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r0_local) * 64 + jt_bf16_fa2_swz(q_row_off + r0_local, cc) + off) =
                    __floats2bfloat162_rn(p00, p01);
                *reinterpret_cast<__nv_bfloat162*>(
                    sP + (q_row_off + r1_local) * 64 + jt_bf16_fa2_swz(q_row_off + r1_local, cc) + off) =
                    __floats2bfloat162_rn(p10, p11);
            }}
        }}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {{
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
        }}
        if ((lane & 3) == 0) {{
            smem_sum[wm][wd][r0_local] = psum[0];
            smem_sum[wm][wd][r1_local] = psum[1];
        }}
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < WD; ++w) {{
            l_sum[0] += smem_sum[wm][w][r0_local];
            l_sum[1] += smem_sum[wm][w][r1_local];
        }}

        uint32_t p_reg[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {{
            int pr = q_row_off + (lane & 15);
            int pc = kt * 2 + ((lane >> 4) & 1);
            jt_bf16_fa2_ldm4(p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                             sP + pr * 64 + jt_bf16_fa2_swz(pr, pc));
        }}

        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {{
            __nv_bfloat16* sv_cur = sKV + ((D_CHUNKS + dc) & 1) * (64 * 64);
            __nv_bfloat16* sv_nxt = sKV + ((D_CHUNKS + dc + 1) & 1) * (64 * 64);
            if (dc + 1 < D_CHUNKS) {{
                load_kv(k0, dc + 1, vb, vss{v_aligned_arg}, sv_nxt);
            }} else if (t + 1 < t_end) {{
                load_kv((t + 1) * 64, 0, kb, kss{k_aligned_arg}, sv_nxt);
            }}
            int o_base = dc * ({v_nt_per_warp} * 2);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {{
                int vr = kt * 16 + (lane & 15);
                #pragma unroll
                for (int nt = 0; nt < {v_nt_per_warp}; ++nt) {{
                    int vc = (wd * {v_nt_per_warp} + nt) * 2 + ((lane >> 4) & 1);
                    uint32_t b0, b1, b2, b3;
                    jt_bf16_fa2_ldm4_t(b0, b1, b2, b3, sv_cur + vr * 64 + jt_bf16_fa2_swz(vr, vc));
                    jt_bf16_fa2_mma(o_reg[o_base + nt*2 + 0][0], o_reg[o_base + nt*2 + 0][1],
                                    o_reg[o_base + nt*2 + 0][2], o_reg[o_base + nt*2 + 0][3],
                                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
                    jt_bf16_fa2_mma(o_reg[o_base + nt*2 + 1][0], o_reg[o_base + nt*2 + 1][1],
                                    o_reg[o_base + nt*2 + 1][2], o_reg[o_base + nt*2 + 1][3],
                                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b2, b3);
                }}
            }}
            if (dc + 1 < D_CHUNKS || t + 1 < t_end) {{
                asm volatile("cp.async.wait_group 0;\\n");
                __syncthreads();
            }}
        }}
    }}

    {epilogue}
}}
{combine_kernel}
}} // namespace jittor
"""


def _bf16_mma_fa2_supports(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=False, **kwargs):
    del scale, kwargs
    if float(dropout_p or 0.0) != 0.0:
        return False
    if not all(isinstance(x, jt.Var) and x.ndim == 4 for x in (query, key, value)):
        return False
    if _output_requires_grad(query, key, value, attn_mask):
        return False
    if (_jittor_dtype_name(query.dtype) != "bfloat16"
            or _jittor_dtype_name(key.dtype) != "bfloat16"
            or _jittor_dtype_name(value.dtype) != "bfloat16"):
        return False
    b, h, lq, d = (int(s) for s in query.shape)
    kb, kh, lk, kd = (int(s) for s in key.shape)
    vb, vh, lv, vd = (int(s) for s in value.shape)
    if d not in (64, 128, 256, 512) or kd != d or vd != d:
        return False
    if kb != b or vb != b or kh <= 0 or vh != kh or lv != lk:
        return False
    if kh != h and not (enable_gqa and (h % kh) == 0):
        return False
    if b <= 0 or h <= 0 or lq < 128 or lk < 128:
        return False
    q_blocks = (lq + (63 if d == 64 else 31)) // (64 if d == 64 else 32)
    max_sk = 3 if d == 64 else 2
    if b * h * max_sk * q_blocks > 0x7fffffff or b * h * lq > 0x7fffffff:
        return False
    if _bf16_cuda_min_arch() < 80:
        return False
    if attn_mask is not None:
        if is_causal:
            return False
        if _detect_sliding_window_causal(attn_mask, lq, lk, b) <= 0:
            return False
    return True


_bf16_mma_fa2_d64_supports = _bf16_mma_fa2_supports


@lru_cache(maxsize=256)
def _bf16_mma_fa2_wide_src(
        d, bh, q_blocks, sk_wide, threads, smem_bytes, aligned_qkv,
        qo, qs0, qs1, qs2, ko, ks0, ks1, ks2, vo, vs0, vs1, vs2,
        h, lq, lk, scale_log2e, return_stats=False):
    suffix = "" if aligned_qkv else "LL"
    smem_cfg = (
        f"static bool jt_fa2_smem_cfg = false;\n"
        f"if (!jt_fa2_smem_cfg) {{\n"
        f"    cudaFuncSetAttribute(jittor::jt_bf16_mma_fa2_d{d}, "
        f"cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_bytes});\n"
        f"    jt_fa2_smem_cfg = true;\n"
        f"}}\n"
    ) if smem_bytes > 49152 else ""
    if sk_wide == 1:
        extra_out = ", out1_p" if return_stats else ""
        return (
            f"{smem_cfg}"
            f"jittor::jt_bf16_mma_fa2_d{d}<<<{bh * q_blocks}u, {threads}, {smem_bytes}>>>("
            f"in0_p + {qo}, {qs0}{suffix}, {qs1}{suffix}, {qs2}{suffix}, "
            f"in1_p + {ko}, {ks0}{suffix}, {ks1}{suffix}, {ks2}{suffix}, "
            f"in2_p + {vo}, {vs0}{suffix}, {vs1}{suffix}, {vs2}{suffix}, "
            f"out0_p{extra_out}, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
            f"CHECK(cudaGetLastError() == cudaSuccess);\n"
        )
    return (
        f"{smem_cfg}"
        f"jittor::jt_bf16_mma_fa2_d{d}<<<{bh * sk_wide * q_blocks}u, {threads}, {smem_bytes}>>>("
        f"in0_p + {qo}, {qs0}{suffix}, {qs1}{suffix}, {qs2}{suffix}, "
        f"in1_p + {ko}, {ks0}{suffix}, {ks1}{suffix}, {ks2}{suffix}, "
        f"in2_p + {vo}, {vs0}{suffix}, {vs1}{suffix}, {vs2}{suffix}, "
        f"out0_p, out1_p, out2_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
        f"jittor::jt_bf16_fa2_combine_d{d}<<<{bh * lq}u, 128>>>("
        f"out1_p, out2_p, out0_p, {bh}, {h}, {lq});\n"
        f"CHECK(cudaGetLastError() == cudaSuccess);\n"
    )


@lru_cache(maxsize=256)
def _bf16_mma_fa2_d64_src(
        bh, q_blocks, sk, aligned_qkv,
        qo, qs0, qs1, qs2, ko, ks0, ks1, ks2, vo, vs0, vs1, vs2,
        h, lq, lk, scale_log2e):
    suffix = "" if aligned_qkv else "LL"
    if sk == 1:
        return (
            f"jittor::jt_bf16_mma_fa2_d64<<<{bh * q_blocks}u, 128>>>("
            f"in0_p + {qo}, {qs0}{suffix}, {qs1}{suffix}, {qs2}{suffix}, "
            f"in1_p + {ko}, {ks0}{suffix}, {ks1}{suffix}, {ks2}{suffix}, "
            f"in2_p + {vo}, {vs0}{suffix}, {vs1}{suffix}, {vs2}{suffix}, "
            f"out0_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
            f"CHECK(cudaGetLastError() == cudaSuccess);\n"
        )
    comb_blocks = (bh * lq + 3) // 4
    return (
        f"jittor::jt_bf16_mma_fa2_d64<<<{bh * sk * q_blocks}u, 128>>>("
        f"in0_p + {qo}, {qs0}{suffix}, {qs1}{suffix}, {qs2}{suffix}, "
        f"in1_p + {ko}, {ks0}{suffix}, {ks1}{suffix}, {ks2}{suffix}, "
        f"in2_p + {vo}, {vs0}{suffix}, {vs1}{suffix}, {vs2}{suffix}, "
        f"out0_p, out1_p, out2_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
        f"jittor::jt_bf16_fa2_combine_d64<<<{comb_blocks}u, 128>>>("
        f"out1_p, out2_p, out0_p, {bh}, {h}, {lq});\n"
        f"CHECK(cudaGetLastError() == cudaSuccess);\n"
    )


def _bf16_mma_fa2_wide_forward_with_stats(
        query, key, value, scale, is_causal, q_seq, k_seq, v_seq):
    """Fast SM80/SM89 BF16 wide-D FA2 forward returning (out, natural_log_lse) for training.

    ``query, key, value`` are already 16-byte aligned physical tensors:
    ``[b, s, h, d]`` when the corresponding ``*_seq`` flag is True, else ``[b, h, s, d]``.
    ``out`` matches ``query.shape`` and ``stats`` is dense FP32 ``[b, h, lq, 1]``.
    """
    q_shape = query.shape
    k_shape = key.shape
    if q_seq:
        b, lq, h, d = q_shape
    else:
        b, h, lq, d = q_shape
    if k_seq:
        _, lk, kh, _ = k_shape
    else:
        _, kh, lk, _ = k_shape
    scale_f = float(scale)
    ckey = (d, b, h, kh, lq, lk, scale_f, bool(is_causal), bool(q_seq), bool(k_seq), bool(v_seq))
    cached = _WIDE_FWD_STATS_CACHE.get(ckey)
    if cached is not None:
        header, src, stats_shape = cached
    else:
        qs0, qs1, qs2 = (lq * h * d, d, h * d) if q_seq else (h * lq * d, lq * d, d)
        ks0, ks1, ks2 = (lk * kh * d, d, kh * d) if k_seq else (kh * lk * d, lk * d, d)
        vs0, vs1, vs2 = (lk * kh * d, d, kh * d) if v_seq else (kh * lk * d, lk * d, d)
        q_blocks = (lq + 31) // 32
        bh = b * h
        threads = 256 if d == 512 else 128
        smem_bytes = (32 * d + 2 * 64 * 64 + 32 * 64) * 2
        scale_log2e = scale_f * 1.4426950408889634
        header = _bf16_mma_fa2_wide_header(
            d, 1, bool(is_causal), bool(q_seq), aligned_qkv=True,
            group_size=h // kh, window_size=0, return_stats=True)
        src = _bf16_mma_fa2_wide_src(
            d, bh, q_blocks, 1, threads, smem_bytes, True,
            0, qs0, qs1, qs2, 0, ks0, ks1, ks2, 0, vs0, vs1, vs2,
            h, lq, lk, scale_log2e, return_stats=True)
        stats_shape = (b, h, lq, 1)
        if len(_WIDE_FWD_STATS_CACHE) < 256:
            _WIDE_FWD_STATS_CACHE[ckey] = (header, src, stats_shape)
    out, stats = jt.code(
        [q_shape, stats_shape],
        [_BF16_NANO, _F32_NANO],
        [query, key, value],
        cuda_header=header,
        cuda_src=src,
    )
    return out, stats


def _layouts_aligned(items):
    for root, st, off in items:
        if (root.numel() >= (1 << 30)
                or (root._storage_offset() & 7)
                or (off & 7) or (st[0] & 7) or (st[1] & 7) or (st[2] & 7)):
            return False
    return True


def _bf16_mma_fa2_cuda(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=False, _verified=False, **kwargs):
    if not _verified and not _bf16_mma_fa2_supports(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs):
        return None
    b, h, lq, d = query.shape
    kh = key.shape[1]
    lk = key.shape[2]
    group_size = h // kh
    window_size = 0
    if attn_mask is not None:
        window_size = _detect_sliding_window_causal(attn_mask, lq, lk, b)
        if window_size <= 0:
            return None
        is_causal = True
    scale_val = (1.0 / (d ** 0.5)) if scale is None else float(scale)
    scale_log2e = scale_val * 1.4426950408889634

    # Always emit sequence-major (B, Lq, H, D) when H > 1 and Lq > 1 so the
    # standard downstream `.transpose(1, 2).reshape(B, Lq, H * D)` cancels to
    # a zero-copy identity without materializing a 4D contiguous transpose.
    seq_major_out = (h > 1 and lq > 1)
    out_shape = (b, lq, h, d) if seq_major_out else (b, h, lq, d)

    if d in (128, 256, 512):
        planner = _PACKED_SLICE_MOD[0]
        if planner is None:
            planner, _ = _get_packed_slice_helpers()
        no_planner = planner.get() is None
        no_grad_now = bool(jt.flags.no_grad)
        aligned_qkv = None
        if no_planner:
            fq = _dense_storage_layout_4d_bf16_fast(query, no_grad_now, (b, h, lq, d))
            fk = _dense_storage_layout_4d_bf16_fast(key, no_grad_now, (b, kh, lk, d))
            fv = _dense_storage_layout_4d_bf16_fast(value, no_grad_now, (b, kh, lk, d))
            if fq is not None and fk is not None and fv is not None:
                qr, qs, qo, aq = fq
                kr, ks, ko, ak = fk
                vr, vs, vo, av = fv
                aligned_qkv = aq and ak and av
        if aligned_qkv is None:
            lay_q = _dense_storage_layout_4d_bf16(query)
            if lay_q is None:
                tc = query.contiguous().stop_grad()
                lay_q = (tc, tuple(tc._storage_strides()), 0)
            lay_k = _dense_storage_layout_4d_bf16(key)
            if lay_k is None:
                tc = key.contiguous().stop_grad()
                lay_k = (tc, tuple(tc._storage_strides()), 0)
            lay_v = _dense_storage_layout_4d_bf16(value)
            if lay_v is None:
                tc = value.contiguous().stop_grad()
                lay_v = (tc, tuple(tc._storage_strides()), 0)
            (qr, qs, qo), (kr, ks, ko), (vr, vs, vo) = lay_q, lay_k, lay_v
            aligned_qkv = (
                qr.numel() < (1 << 30) and kr.numel() < (1 << 30) and vr.numel() < (1 << 30)
                and ((qr._storage_offset() | qo | qs[0] | qs[1] | qs[2]
                      | kr._storage_offset() | ko | ks[0] | ks[1] | ks[2]
                      | vr._storage_offset() | vo | vs[0] | vs[1] | vs[2]) & 7) == 0
            )
        for r in (qr, kr, vr):
            rd = r.__dict__
            if rd and "_jt_packed_4d_views" in rd:
                del rd["_jt_packed_4d_views"]
        ckey = (d, b, h, kh, lq, lk, bool(is_causal), seq_major_out, window_size,
                scale_val, aligned_qkv, qo, qs, ko, ks, vo, vs)
        cached = _WIDE_CODE_CACHE.get(ckey)
        if cached is not None:
            sk_wide, header, src = cached
        else:
            q_blocks = (lq + 31) // 32
            bh = b * h
            sk_wide = 2 if (bh * q_blocks < 96 and lk >= 256) else 1
            threads = 256 if d == 512 else 128
            smem_bytes = (32 * d + 2 * 64 * 64 + 32 * 64) * 2
            header = _bf16_mma_fa2_wide_header(
                d, sk_wide, bool(is_causal), seq_major_out, aligned_qkv=aligned_qkv,
                group_size=group_size, window_size=window_size)
            src = _bf16_mma_fa2_wide_src(
                d, bh, q_blocks, sk_wide, threads, smem_bytes, aligned_qkv,
                qo, qs[0], qs[1], qs[2], ko, ks[0], ks[1], ks[2], vo, vs[0], vs[1], vs[2],
                h, lq, lk, scale_log2e)
            if len(_WIDE_CODE_CACHE) < 256:
                _WIDE_CODE_CACHE[ckey] = (sk_wide, header, src)
        if sk_wide == 1:
            if _INFERENCE_CODE is not None and no_grad_now:
                out = _INFERENCE_CODE(out_shape, _BF16_NANO, [qr, kr, vr], src, header)
            else:
                out = jt.code(out_shape, _BF16_NANO, [qr, kr, vr], cuda_header=header, cuda_src=src).stop_grad()
        else:
            bh = b * h
            out, _, _ = jt.code(
                [out_shape, (bh, sk_wide, lq, d), (bh, sk_wide, lq)],
                [_BF16_NANO, _F32_NANO, _F32_NANO],
                [qr, kr, vr],
                cuda_header=header,
                cuda_src=src,
            )
            out = out.stop_grad()
        return out.transpose((0, 2, 1, 3)) if seq_major_out else out

    # d == 64 path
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

    if window_size == 0 and group_size == 1:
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
                        f"jittor::jt_bf16_mma_fa2_d64<<<{b * h * q_blocks}u, 128>>>("
                        f"{args_str}out0_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
                        f"CHECK(cudaGetLastError() == cudaSuccess);\n"
                    )
                    out = jt.code(out_shape, "bfloat16", inputs_six, cuda_header=header, cuda_src=src).stop_grad()
                else:
                    bh = b * h
                    comb_blocks = (bh * lq + 3) // 4
                    src = (
                        f"jittor::jt_bf16_mma_fa2_d64<<<{bh * sk * q_blocks}u, 128>>>("
                        f"{args_str}out0_p, out1_p, out2_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
                        f"jittor::jt_bf16_fa2_combine_d64<<<{comb_blocks}u, 128>>>("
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

    # Try peeling pending BF16 NeoX RoPE from Q (rotated once in SMEM before the
    # K-tile loop, avoiding inner-loop barriers and redundant K recomputation).
    # Keep sliding-window kernels on the minimal-register path where packed-slice
    # NeoX RoPE already avoids slice copies without adding FA2 register pressure.
    if sk == 1 and window_size == 0:
        q_rope = _peel_neox_rope_4d_bf16(query, b, lq, d)
        if q_rope is not None:
            kv_layouts = []
            for t in (key, value):
                lay = _dense_storage_layout_4d_bf16(t)
                if lay is None:
                    tc = t.contiguous().stop_grad()
                    lay = (tc, tuple(int(s) for s in tc._storage_strides()), 0)
                kv_layouts.append(lay)
            rope_layouts = (q_rope[0], kv_layouts[0], kv_layouts[1])
            if _layouts_aligned(rope_layouts):
                (qr, qs, qo), (kr, ks, ko), (vr, vs, vo) = rope_layouts
                cos_var, cos_sb, sin_var, sin_sb = q_rope[1], q_rope[2], q_rope[3], q_rope[4]
                for r in (qr, kr, vr):
                    r.__dict__.pop("_jt_packed_4d_views", None)
                header = _bf16_mma_fa2_d64_header(
                    bn, 1, bool(is_causal), seq_major_out, aligned_qkv=True,
                    group_size=group_size, window_size=window_size, fuse_neox_rope=True)
                src = (
                    f"jittor::jt_bf16_mma_fa2_d64<<<{b * h * q_blocks}u, 128>>>("
                    f"in0_p + {qo}, {qs[0]}, {qs[1]}, {qs[2]}, "
                    f"in1_p + {ko}, {ks[0]}, {ks[1]}, {ks[2]}, "
                    f"in2_p + {vo}, {vs[0]}, {vs[1]}, {vs[2]}, "
                    f"in3_p, {cos_sb}, in4_p, {sin_sb}, "
                    f"out0_p, {h}, {lq}, {lk}, {scale_log2e!r}f);\n"
                    f"CHECK(cudaGetLastError() == cudaSuccess);\n"
                )
                out = jt.code(
                    out_shape, "bfloat16", [qr, kr, vr, cos_var, sin_var],
                    cuda_header=header, cuda_src=src,
                ).stop_grad()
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
    bh = b * h
    header = _bf16_mma_fa2_d64_header(
        bn, sk, bool(is_causal), seq_major_out, aligned_qkv=aligned_qkv,
        group_size=group_size, window_size=window_size)
    src = _bf16_mma_fa2_d64_src(
        bh, q_blocks, sk, aligned_qkv,
        qo, qs[0], qs[1], qs[2], ko, ks[0], ks[1], ks[2], vo, vs[0], vs[1], vs[2],
        h, lq, lk, scale_log2e)
    if sk == 1:
        if _INFERENCE_CODE is not None and jt.flags.no_grad:
            out = _INFERENCE_CODE(out_shape, "bfloat16", [qr, kr, vr], src, header)
        else:
            out = jt.code(out_shape, "bfloat16", [qr, kr, vr], cuda_header=header, cuda_src=src).stop_grad()
    else:
        out, _, _ = jt.code(
            [out_shape, (bh, sk, lq, d), (bh, sk, lq)],
            ["bfloat16", "float32", "float32"],
            [qr, kr, vr],
            cuda_header=header,
            cuda_src=src,
        )
        out = out.stop_grad()
    return jt.ops.transpose(out, (0, 2, 1, 3)) if seq_major_out else out


_WIDE_FAST_CACHE = {}
_FA2_EAGER_FWD_INF = [None]
_FA2_PLAIN_TYPE_INF = [None]
_JT_FLAGS_FA = jt.flags


def _fast_bf16_base_or_contig(tensor, s0, s1, s2, s3, dt, pb, dev, finished):
    """Zero-allocation layout resolver returning ``(root, seq_major, aligned8)`` or ``None``.

    Caller guarantees ``tensor`` is 4D with shape ``(s0, s1, s2, s3)``, dtype ``dt``,
    placement_backend ``pb``, device_id ``dev``, and ``no_grad=True``.
    """
    if not finished and not tensor.is_finished and tensor._is_pending_contiguous():
        return None
    if s0 <= 0 or s1 <= 0 or s2 <= 0 or s3 <= 0:
        return None
    base = tensor._storage_view_base_object()
    if base is not None and base._storage_is_contiguous():
        bs = base.shape
        if len(bs) == 4 and bs[0] == s0 and bs[1] == s2 and bs[2] == s1 and bs[3] == s3:
            st2 = s1 * s3
            st0 = s2 * st2
            ts = tensor._storage_strides()
            if ts[0] == st0 and ts[1] == s3 and ts[2] == st2 and ts[3] == 1:
                b_off = base._storage_offset()
                if tensor._storage_offset() == b_off and base.dtype == dt:
                    al = ((s0 * st0) < (1 << 30) and ((b_off | s3) & 7) == 0)
                    return base, True, al
    if tensor._storage_is_contiguous():
        al = ((s0 * s1 * s2 * s3) < (1 << 30) and ((tensor._storage_offset() | s3) & 7) == 0)
        return tensor, False, al
    return None


def _bf16_mma_fa2_cuda_verified(query, key, value, is_causal=False, scale=None,
                                enable_gqa=False, q_shape=None, k_shape=None,
                                finished=False, q_dt=None, pb=None, dev=None):
    if q_shape is None:
        q_shape = query.shape
    b, h, lq, d = q_shape
    if (d == 128 or d == 256 or d == 512) and _INFERENCE_CODE is not None and _JT_FLAGS_FA.no_grad:
        planner = _PACKED_SLICE_MOD[0]
        if planner is None:
            planner, _ = _get_packed_slice_helpers()
        if planner.get() is None:
            if k_shape is None:
                k_shape = key.shape
            kh, lk = k_shape[1], k_shape[2]
            if q_dt is None:
                q_dt = query.dtype
                pb = query.placement_backend
                dev = query.device_id
            rq = _fast_bf16_base_or_contig(query, b, h, lq, d, q_dt, pb, dev, finished)
            if rq is not None:
                rk = _fast_bf16_base_or_contig(key, b, kh, lk, d, q_dt, pb, dev, finished)
                if rk is not None:
                    rv = _fast_bf16_base_or_contig(value, b, kh, lk, d, q_dt, pb, dev, finished)
                    if rv is not None:
                        qr, q_seq, aq = rq
                        kr, k_seq, ak = rk
                        vr, v_seq, av = rv
                        al = aq and ak and av
                        fkey = (d, b, h, kh, lq, lk, bool(is_causal), scale, q_seq, k_seq, v_seq, al)
                        cached = _WIDE_FAST_CACHE.get(fkey)
                        if cached is not None:
                            sk_wide, header, src, out_shape, seq_major_out = cached
                        else:
                            seq_major_out = (h > 1 and lq > 1)
                            q_blocks = (lq + 31) // 32
                            bh = b * h
                            sk_wide = 2 if (bh * q_blocks < 96 and lk >= 256) else 1
                            scale_val = (1.0 / (d ** 0.5)) if scale is None else float(scale)
                            qs0, qs1, qs2 = (lq * h * d, d, h * d) if q_seq else (h * lq * d, lq * d, d)
                            ks0, ks1, ks2 = (lk * kh * d, d, kh * d) if k_seq else (kh * lk * d, lk * d, d)
                            vs0, vs1, vs2 = (lk * kh * d, d, kh * d) if v_seq else (kh * lk * d, lk * d, d)
                            threads = 256 if d == 512 else 128
                            smem_bytes = (32 * d + 2 * 64 * 64 + 32 * 64) * 2
                            header = _bf16_mma_fa2_wide_header(
                                d, sk_wide, bool(is_causal), seq_major_out, aligned_qkv=al,
                                group_size=h // kh, window_size=0)
                            src = _bf16_mma_fa2_wide_src(
                                d, bh, q_blocks, sk_wide, threads, smem_bytes, al,
                                0, qs0, qs1, qs2, 0, ks0, ks1, ks2, 0, vs0, vs1, vs2,
                                h, lq, lk, scale_val * 1.4426950408889634)
                            out_shape = (b, lq, h, d) if seq_major_out else q_shape
                            if len(_WIDE_FAST_CACHE) < 256:
                                _WIDE_FAST_CACHE[fkey] = (sk_wide, header, src, out_shape, seq_major_out)
                        if sk_wide == 1:
                            if d == 128 and al:
                                efn = _FA2_EAGER_FWD_INF[0]
                                if efn is None:
                                    from .fa2_bwd_cuda import (
                                        fa2_d128_eager_fwd_bf16 as efn,
                                        _plain_tensor_type as ptfn,
                                    )
                                    _FA2_EAGER_FWD_INF[0] = efn
                                    _FA2_PLAIN_TYPE_INF[0] = ptfn
                                scale_v = (1.0 / (d ** 0.5)) if scale is None else float(scale)
                                eager_res = efn(
                                    qr, kr, vr, scale_v, bool(is_causal),
                                    q_seq, k_seq, v_seq, seq_major_out, False,
                                    _FA2_PLAIN_TYPE_INF[0](query), (b, h, lq, kh, lk),
                                )
                                if eager_res is not None:
                                    out = eager_res[0]
                                    return out.transpose((0, 2, 1, 3)) if seq_major_out else out
                            out = _INFERENCE_CODE(out_shape, _BF16_NANO, [qr, kr, vr], src, header)
                            return out.transpose((0, 2, 1, 3)) if seq_major_out else out
    return _bf16_mma_fa2_cuda(
        query, key, value, attn_mask=None, dropout_p=0.0,
        is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, _verified=True)


def _bf16_mma_fa2_gqa_cuda_verified(query, key, value, is_causal=False, scale=None,
                                    enable_gqa=True, q_shape=None, k_shape=None,
                                    finished=False, q_dt=None, pb=None, dev=None):
    return _bf16_mma_fa2_cuda_verified(
        query, key, value, is_causal, scale, True, q_shape, k_shape, finished, q_dt, pb, dev)


_bf16_mma_fa2_cuda._jt_fast_verified = _bf16_mma_fa2_cuda_verified
_bf16_mma_fa2_d64_cuda = _bf16_mma_fa2_cuda

def _bf16_mma_fa2_gqa_supports(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=True, **kwargs):
    return _bf16_mma_fa2_supports(
        query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
        is_causal=is_causal, scale=scale, enable_gqa=True, **kwargs)


def _bf16_mma_fa2_gqa_cuda(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
        scale=None, enable_gqa=True, **kwargs):
    return _bf16_mma_fa2_cuda(
        query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
        is_causal=is_causal, scale=scale, enable_gqa=True, **kwargs)


_bf16_mma_fa2_gqa_cuda._jt_fast_verified = _bf16_mma_fa2_gqa_cuda_verified


register_kernel("nn.fused_attention", "cuda",
                _bf16_mma_fa2_cuda,
                supports=_bf16_mma_fa2_supports,
                priority=11)
register_kernel("nn.fused_attention_gqa", "cuda",
                _bf16_mma_fa2_gqa_cuda,
                supports=_bf16_mma_fa2_gqa_supports,
                priority=11)
