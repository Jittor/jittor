"""Public fused primitives for inference serving.

Serving stacks express a transformer layer through a handful of fused shapes
rather than the elementwise ops they decompose into: a gated activation, a
residual-and-normalise step, and rotary position embedding applied in place to
packed query/key. Each already exists here as an inference CUDA kernel; this
module is where they are named, so a serving stack can reach them without
reaching into private modules.

Entry points with a portable implementation use ordinary ops when no fused
kernel is eligible. The ``try_`` entry point delegates unsupported inputs to
its caller by returning ``None``.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from jittor._core.flags import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import (
    _query_backend, dispatch_context, optional_kernel, try_dispatch,
)

from .backends import hooks as _backend_hooks
from jittor.backends.cuda.kernels.nn.rms_norm_cuda import (
    _fused_add_rms_norm_cuda, _fused_add_rms_norm_single_round_cuda,
)
from jittor.backends.cuda.kernels.nn.rope_cuda import _rotary_embedding_cuda
from jittor.backends.cuda.kernels.nn.swiglu_cuda import _silu_and_mul_cuda

__all__ = [
    "silu_and_mul", "rms_norm", "rms_norm_gated", "dual_rms_norm",
    "fused_add_rms_norm", "rotary_embedding", "rotary_emb",
    "has_qk_rms_norm_rotary", "qk_rms_norm_rotary", "try_causal_conv1d_decode",
    "try_gated_delta_decode",
]


def try_causal_conv1d_decode(x, state, weight, bias=None, activation=None):
    """Return a convolved token and shifted history on a supported backend.

    Inputs are a single token shaped ``[batch, channels, 1]``, the history
    ``[batch, channels, taps]``, and weights ``[channels, taps]``. The history
    is returned as a new tensor. Return ``None`` for an unsupported call.
    """
    return try_dispatch("nn.causal_conv1d.decode", x, state, weight, bias, activation)


def try_gated_delta_decode(query, key, value, g, beta, initial_state=None, *,
                           output_final_state=True, use_qk_l2norm_in_kernel=False):
    """Try fused single-token gated delta recurrence on the input device.

    Query, key and value have shape ``[B, 1, H, K or V]``, and ``g``
    (log-decay) and ``beta`` (update scale) have shape ``[B, 1, H]``.
    The optional state is FP32 ``[B, H, K, V]``. Returns output in query
    dtype and a fresh FP32 state, or ``(output, None)`` when state output
    is disabled. The kernel uses fixed-order FP32 reductions and accepts
    FP32, FP16 and BF16 inputs, with ``K`` and ``V`` up to 256 on HIP.

    Higher-level callers retain ownership of unsupported inputs. A call
    without an eligible kernel (including autograd) returns ``None``.
    """
    return try_dispatch("nn.gated_delta.decode.inference", query, key, value, g,
                        beta, initial_state, output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


def rotary_emb(xq, xk, freqs_cis=None, freq_sin=None, freq_cos=None):
    """Apply split-half rotary embedding to query/key with broadcast tables."""
    if freqs_cis is not None:
        freq_cos = freqs_cis[..., 0]
        freq_sin = freqs_cis[..., 1]
    if freq_cos is None or freq_sin is None:
        raise ValueError("rotary_emb requires freqs_cis or both freq_cos and freq_sin")
    fast = try_dispatch("nn.rotary_emb", xq, xk, None, freq_sin, freq_cos)
    if fast is not None:
        return fast

    def rotate_half(x):
        half = x.shape[-1] // 2
        return jt.concat([-x[..., half:], x[..., :half]], dim=-1)

    return (
        xq * freq_cos + rotate_half(xq) * freq_sin,
        xk * freq_cos + rotate_half(xk) * freq_sin,
    )


def silu_and_mul(x):
    """Return ``silu(x[..., :d]) * x[..., d:]`` where ``d`` is half the width.

    The gate and the value arrive interleaved in one tensor because the two
    projections behind them are fused into a single matmul.
    """
    acl_backend = _backend_hooks.acl_silu_and_mul
    if acl_backend is not None:
        fused = acl_backend(x)
        if fused is not None:
            return fused
    fused = _silu_and_mul_cuda(x)
    if fused is not None:
        return fused
    d = int(x.shape[-1]) // 2
    return jt.nn.silu(x[..., :d]) * x[..., d:]


def rms_norm(x, weight, eps=1e-6, *, round_before_weight=True, weight_offset=0.0):
    """Normalize the last axis and scale.

    By default the normalized input is rounded before applying the weight.
    With ``round_before_weight=False`` both operations use the accumulation
    dtype and the completed result is cast to the input dtype. In this mode
    ``weight_offset`` is added to the weight in the accumulation dtype.
    """
    offset = float(weight_offset)
    if offset and round_before_weight:
        raise ValueError("weight_offset requires round_before_weight=False")
    backend_weight = weight
    if (
        round_before_weight and _query_backend(dispatch_context, x, weight) == "acl"
        and not _output_requires_grad(x, weight)
        and _jittor_dtype_name(x.dtype) == "float32"
        and _jittor_dtype_name(weight.dtype) in ("float16", "bfloat16")
    ):
        backend_weight = weight.__dict__.get("_serving_float32_weight")
        if backend_weight is None:
            backend_weight = weight.float32()
            weight.__dict__["_serving_float32_weight"] = backend_weight
    # The legacy hook facade resolves the ambient backend before calling this
    # same registry. Select once from the actual operands; live overrides and
    # eligibility predicates remain owned by the canonical dispatcher.
    if round_before_weight and _output_requires_grad(x, backend_weight):
        fused = try_dispatch("nn.rms_norm.training", x, backend_weight, eps)
        if fused is not None:
            return fused
    operation = ("nn.rms_norm.inference" if round_before_weight
                 else "nn.rms_norm.single_round.inference")
    fused = None
    if not offset:
        fused = try_dispatch(operation, x, backend_weight, eps)
    elif _query_backend(dispatch_context, x, weight) == "rocm":
        fused = try_dispatch(operation, x, backend_weight, eps, offset)
    if fused is not None:
        return fused
    # A dense permutation of complete rows only changes their traversal
    # order. Reduce in physical order to keep CPU vectorization (and hence
    # FP32 summation order) identical to that of the underlying dense input.
    layout = None
    if (not x._storage_is_contiguous() and len(x.shape) >= 3
            and isinstance(weight, jt.Var) and tuple(weight.shape) == (x.shape[-1],)
            and not _output_requires_grad(x, weight)
            and _query_backend(dispatch_context, x, weight) == "cpu"):
        from .functional._layout import physical_row_order
        layout = physical_row_order(x)
        if layout is not None:
            x = layout[0]
    dtype = x.dtype
    # The upcast protects a *narrow* input: fp16/bf16 accumulate the sum of
    # squares badly, so the normalisation is computed in float32 and cast back.
    # It must not be applied to a wider one -- `x.float32()` on a float64 input
    # threw away the precision the caller asked for, and the op came back 7.6e-8
    # from the closed form where real torch is 1.1e-16. It also made a float64
    # gradcheck meaningless: the forward is a step function at float32
    # resolution, so a 1e-6 finite difference measures rounding, and the
    # numerical Jacobian disagreed with the analytical one by 1.8x on an op
    # whose backward is correct.
    value = x if _jittor_dtype_name(dtype) in ("float32", "float64") else x.float32()
    scale = jt.rsqrt((value * value).mean(-1, keepdims=True) + eps)
    normalized = value * scale
    if round_before_weight:
        result = normalized.cast(dtype) * weight
    else:
        scale_weight = weight.cast(value.dtype)
        if offset:
            scale_weight = offset + scale_weight
        result = (normalized * scale_weight).cast(dtype)
    return result if layout is None else result._storage_permute(layout[1])


def rms_norm_gated(x, weight, gate, eps=1e-6, *, round_before_weight=True):
    """Apply RMSNorm and multiply by the FP32 SiLU of ``gate``.

    Normalize in FP32, optionally cast to the input dtype before applying the
    affine weight (when ``round_before_weight=True``), and multiply by the
    gate. The gated result uses the input dtype.
    """
    fused = None
    if round_before_weight:
        fused = try_dispatch("nn.rms_norm.gated.inference", x, weight, gate, eps)
    elif _query_backend(dispatch_context, x, weight, gate) == "rocm":
        fused = try_dispatch("nn.rms_norm.gated.inference", x, weight, gate, eps, single_round=True)
    if fused is not None:
        return fused
    value = x.float32()
    inv = jt.rsqrt((value * value).mean(-1, keepdims=True) + eps)
    if round_before_weight:
        scaled = weight * (value * inv).cast(x.dtype)
    else:
        scaled = (value * inv) * weight.float32()
    return (scaled * jt.nn.silu(gate.float32())).cast(x.dtype)


def dual_rms_norm(first, second, first_weight, second_weight, eps=1e-6):
    """Apply independent last-axis RMSNorm operations to two tensors."""
    acl_backend = _backend_hooks.acl_grouped_dual_bfloat16_rms_norm
    if acl_backend is not None:
        grouped = acl_backend(
            first, second, first_weight, second_weight, eps)
        if grouped is not None:
            return grouped
    return (
        rms_norm(first, first_weight, eps),
        rms_norm(second, second_weight, eps),
    )


def fused_add_rms_norm(x, residual, weight, eps=1e-6, *, round_before_weight=True,
                       fp32_residual=False, weight_offset=0.0):
    """Add the residual, then normalise -- returning ``(normalised, residual)``.

    The updated residual is the sum, which the next layer adds onto in turn;
    returning both is what lets the two steps share one pass over the data.
    ``round_before_weight`` has the same meaning as in ``rms_norm``.
    With ``fp32_residual=True``, normalize and scale the unrounded sum in
    the accumulation dtype, regardless of ``round_before_weight``. Both
    results are cast to the input dtype. ``weight_offset`` is added to the
    scale before multiplication.
    """
    offset = float(weight_offset)
    if fp32_residual:
        fused = try_dispatch("nn.add_rms_norm.fp32_residual.inference",
                             x, residual, weight, eps, offset)
        if fused is not None:
            return fused
        dtype = x.dtype
        accumulation = "float64" if _jittor_dtype_name(dtype) == "float64" else "float32"
        total = x.cast(accumulation) + residual.cast(accumulation)
        scale = jt.rsqrt((total * total).mean(-1, keepdims=True) + eps)
        weight = weight.cast(accumulation)
        if offset:
            weight = weight + offset
        return (total * scale * weight).cast(dtype), total.cast(dtype)
    if not _output_requires_grad(x, residual, weight) and _query_backend(dispatch_context, x, residual, weight) == "rocm":
        operation = ("nn.add_rms_norm.inference" if round_before_weight
                     else "nn.add_rms_norm.single_round.inference")
        fused = try_dispatch(operation, x, residual, weight, eps, offset)
        if fused is not None:
            return fused
    if offset:
        weight = weight + offset
    if round_before_weight and _output_requires_grad(x, residual, weight):
        fused = try_dispatch("nn.add_rms_norm.training", x, residual, weight, eps)
        if fused is not None:
            return fused
    acl_backend = _backend_hooks.acl_grouped_add_rms_norm
    if round_before_weight and acl_backend is not None:
        fused = acl_backend(x, residual, weight, eps)
        if fused is not None:
            return fused
    kernel = (_fused_add_rms_norm_cuda if round_before_weight
              else _fused_add_rms_norm_single_round_cuda)
    fused = kernel(x, residual, weight, eps)
    if fused is not None:
        return fused
    total = x + residual
    return rms_norm(total, weight, eps, round_before_weight=round_before_weight), total


def has_qk_rms_norm_rotary():
    """Whether a backend offers the fused query/key norm-and-rotate pass.

    Separate from the call because the fused form needs an input the unfused
    path does not -- a position-indexed cosine/sine cache in a matching dtype --
    and preparing one costs a cast the caller should not pay to find out the
    answer is no.
    """
    return _backend_hooks.acl_grouped_qk_rms_norm_rotary is not None


def qk_rms_norm_rotary(positions, query, key, query_weight, key_weight,
                       cos_sin_cache, head_size, rotary_dim, is_neox, eps):
    """Normalise the query and key heads and rotate them in one backend pass.

    A decoder layer runs these two steps back to back over the same data, so a
    backend that fuses them saves a round trip per layer.

    Returns the rotated ``(query, key)``, or ``None`` when no backend offers the
    fused form or declines these inputs. ``None`` rather than a local fallback
    on purpose: unpacking ``[..., heads * head_size]`` into heads and applying
    the caller's own rotary module is the caller's layout, not this layer's, so
    those steps belong to whoever owns that layout -- via ``dual_rms_norm`` and
    ``rotary_embedding``.
    """
    acl_backend = _backend_hooks.acl_grouped_qk_rms_norm_rotary
    if acl_backend is None:
        return None
    return acl_backend(positions, query, key, query_weight, key_weight,
                       cos_sin_cache, head_size, rotary_dim, is_neox, eps)


def rotary_embedding(positions, query, key, cos_sin_cache, head_size=None,
                     is_neox=True, rotary_dim=None):
    """Apply rotary position embedding to packed ``query`` and ``key``.

    ``cos_sin_cache`` is indexed by position and holds the cosines in its first
    half and the sines in its second -- the form a serving stack builds once at
    start-up. ``query`` and ``key`` are packed as ``[..., heads * head_size]``;
    only the leading ``rotary_dim`` of each head is rotated, the rest passes
    through, which is what lets a partially-rotary model use the same call.

    Returns the rotated ``(query, key)``. ``key`` may be None.

    """
    if head_size is None:
        head_size = int(cos_sin_cache.shape[-1])
    head_size = int(head_size)
    if rotary_dim is None:
        rotary_dim = int(cos_sin_cache.shape[-1])
    rotary_dim = int(rotary_dim)
    acl_rotated = _rotary_embedding_acl(
        positions, query, key, cos_sin_cache,
        head_size, is_neox, rotary_dim)
    if acl_rotated is not None:
        return acl_rotated
    if key is not None:
        fused = _rotary_embedding_cuda(
            positions, query, key, cos_sin_cache,
            head_size=head_size, rotary_dim=rotary_dim, is_neox_style=is_neox)
        if fused is not None:
            return fused
    half = rotary_dim // 2
    flat = positions.reshape((-1,))
    cache = cos_sin_cache[flat]
    cos = cache[:, :half]
    sin = cache[:, half:rotary_dim]

    def rotate(packed):
        if packed is None:
            return None
        shape = tuple(int(size) for size in packed.shape)
        heads = shape[-1] // head_size
        view = packed.reshape((-1, heads, head_size))
        span = view[:, :, :rotary_dim]
        tail = view[:, :, rotary_dim:]
        # One cos/sin row per token, shared by every head of that token.
        c = cos.reshape((-1, 1, half))
        s = sin.reshape((-1, 1, half))
        if is_neox:
            first = span[:, :, :half]
            second = span[:, :, half:]
            rotated = jt.concat([first * c - second * s,
                                 second * c + first * s], dim=-1)
        else:
            # GPT-J interleaves the pairs instead of splitting them in half.
            pairs = span.reshape((-1, heads, half, 2))
            first = pairs[:, :, :, 0]
            second = pairs[:, :, :, 1]
            rotated = jt.stack([first * c - second * s,
                                second * c + first * s], dim=-1)
            rotated = rotated.reshape((-1, heads, rotary_dim))
        out = rotated if tail.shape[-1] == 0 else jt.concat([rotated, tail], dim=-1)
        return out.reshape(shape)

    return rotate(query), rotate(key)


def _supports_rotary_embedding_acl(
        positions, query, key, cos_sin_cache,
        head_size, is_neox, rotary_dim):
    if not (
        not _output_requires_grad(positions, query, key, cos_sin_cache)
        and key is not None
        and is_neox
        and rotary_dim == head_size
        and head_size % 64 == 0
        and _jittor_dtype_name(positions.dtype) in ("int32", "int64")
        and cos_sin_cache.ndim == 2
        and int(cos_sin_cache.shape[-1]) >= rotary_dim
        and _jittor_dtype_name(query.dtype) == _jittor_dtype_name(key.dtype) == _jittor_dtype_name(cos_sin_cache.dtype)
        and _jittor_dtype_name(query.dtype) in ("float16", "bfloat16", "float32")
    ):
        return False
    return True


_ACL_ROPE_CS_CACHE = [None]


@optional_kernel("nn.rotary_embedding.packed_acl", "acl",
                 supports=_supports_rotary_embedding_acl)
def _rotary_embedding_acl(
        positions, query, key, cos_sin_cache,
        head_size, is_neox, rotary_dim):

    token_count = int(positions.numel())
    pos_ver = positions._autograd_version() if hasattr(positions, "_autograd_version") else -1
    csc_ver = cos_sin_cache._autograd_version() if hasattr(cos_sin_cache, "_autograd_version") else -1
    hit = _ACL_ROPE_CS_CACHE[0]
    if (hit is not None and hit[0] is positions and hit[1] is cos_sin_cache
            and hit[2] == pos_ver and hit[3] == csc_ver
            and hit[4] == (token_count, rotary_dim)):
        cos_bsnd, sin_bsnd = hit[5], hit[6]
    else:
        flat_positions = positions.reshape((token_count,))
        cache_width = int(cos_sin_cache.shape[-1])
        cache = None
        acl_embedding = _backend_hooks.acl_embedding
        if acl_embedding is not None:
            cache = acl_embedding(flat_positions, cos_sin_cache)
        if cache is None:
            cache_index = flat_positions.reshape((token_count, 1)).broadcast(
                (token_count, cache_width))
            cache = jt.gather(cos_sin_cache, 0, cache_index)
        half = rotary_dim // 2
        expanded = None
        expand_backend = _backend_hooks.acl_expand_rotary_cache
        if expand_backend is not None:
            expanded = expand_backend(cache, rotary_dim)
        if expanded is None:
            split_sizes = [half, rotary_dim - half]
            if cache_width > rotary_dim:
                split_sizes.append(cache_width - rotary_dim)
            cos_half, sin_half = cache.split(split_sizes, dim=-1)[:2]
            cos = jt.concat((cos_half, cos_half), dim=-1)
            sin = jt.concat((sin_half, sin_half), dim=-1)
        else:
            cos, sin = expanded
        cos_bsnd = cos.reshape((1, token_count, 1, rotary_dim))
        sin_bsnd = sin.reshape((1, token_count, 1, rotary_dim))
        _ACL_ROPE_CS_CACHE[0] = (positions, cos_sin_cache, pos_ver, csc_ver,
                                 (token_count, rotary_dim), cos_bsnd, sin_bsnd)

    from jittor.backends.acl.kernels.ops.rope_op import RotaryPositionEmbeddingACL
    q_heads = int(query.shape[-1]) // head_size
    k_heads = int(key.shape[-1]) // head_size
    q_bsnd = query.reshape((1, token_count, q_heads, head_size))
    k_bsnd = key.reshape((1, token_count, k_heads, head_size))
    rope = RotaryPositionEmbeddingACL(mode=0)
    if rotary_dim == head_size:
        q_out = rope(q_bsnd, cos_bsnd, sin_bsnd).reshape(query.shape)
        k_out = rope(k_bsnd, cos_bsnd, sin_bsnd).reshape(key.shape)
    else:
        q_rot = rope(q_bsnd[..., :rotary_dim].contiguous(), cos_bsnd, sin_bsnd)
        k_rot = rope(k_bsnd[..., :rotary_dim].contiguous(), cos_bsnd, sin_bsnd)
        q_out = jt.concat((q_rot, q_bsnd[..., rotary_dim:]), dim=-1).reshape(query.shape)
        k_out = jt.concat((k_rot, k_bsnd[..., rotary_dim:]), dim=-1).reshape(key.shape)

    return _stop_grad_outputs((q_out, k_out))
