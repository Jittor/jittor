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
import math

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from jittor._core.flags import _output_requires_grad, _stop_grad_outputs
from jittor._core.var import device_scope_like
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
    "silu_and_mul", "silu_and_mul_with_clamp", "swiglu_oai",
    "rms_norm", "rms_norm_gated", "dual_rms_norm",
    "fused_add_rms_norm", "rotary_embedding", "rotary_emb",
    "has_qk_rms_norm_rotary", "qk_rms_norm_rotary",
    "qkv_split_qk_rms_norm_rotary",
    "try_causal_conv1d_decode", "try_gated_delta_decode",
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


def _require_finite_scalar(value, name, *, non_negative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or (non_negative and out < 0.0):
        raise ValueError(
            f"{name} must be finite" + (" and non-negative" if non_negative else "")
        )
    return out


def silu_and_mul_with_clamp(x, limit, alpha=1.0, beta=0.0):
    """Return clamped split-half SwiGLU ``silu_alpha(min(gate, limit)) * (clamp(up, -limit, limit) + beta)``.

    Matches the low-dtype intermediate rounding boundaries used by inference
    serving kernels while providing a differentiable portable fallback.
    """
    if not isinstance(x, jt.Var) or x.ndim < 1 or int(x.shape[-1]) % 2 != 0:
        raise ValueError("silu_and_mul_with_clamp requires a tensor with even last dimension")
    limit_f = _require_finite_scalar(limit, "limit", non_negative=True)
    alpha_f = _require_finite_scalar(alpha, "alpha")
    beta_f = _require_finite_scalar(beta, "beta")
    fused = try_dispatch("nn.silu_and_mul_with_clamp.inference", x, limit_f, alpha_f, beta_f)
    if fused is not None:
        return fused
    dtype = x.dtype
    d = int(x.shape[-1]) // 2
    accum = "float64" if _jittor_dtype_name(dtype) == "float64" else "float32"
    amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)
    with jt.flag_scope(amp_reg=amp_off):
        g = x[..., :d].cast(accum)
        u = x[..., d:].cast(accum)
        lim = jt.array(limit_f, dtype=accum)
        neg_lim = jt.array(-limit_f, dtype=accum)
        # Preserve NaNs explicitly across both gate and up branches.
        g = jt.ternary(g != g, g, jt.minimum(g, lim))
        g = g.cast(dtype).cast(accum)
        u = jt.ternary(u != u, u, jt.maximum(jt.minimum(u, lim), neg_lim))
        activated = (g / (1.0 + jt.exp(-g * alpha_f))).cast(dtype).cast(accum)
        return (activated * (u + beta_f)).cast(dtype)


def swiglu_oai(x, alpha=1.702, limit=7.0):
    """Return interleaved clamped SwiGLU-OAI over ``[..., 2 * d]`` inputs.

    Even entries hold the gate and odd entries hold the value:
    ``((clamp(up, -limit, limit) + 1) * min(gate, limit)) / (1 + exp(-alpha * min(gate, limit)))``.
    """
    if not isinstance(x, jt.Var) or x.ndim < 1 or int(x.shape[-1]) % 2 != 0:
        raise ValueError("swiglu_oai requires a tensor with even last dimension")
    alpha_f = _require_finite_scalar(alpha, "alpha")
    limit_f = _require_finite_scalar(limit, "limit", non_negative=True)
    fused = try_dispatch("nn.swiglu_oai.inference", x, alpha_f, limit_f)
    if fused is not None:
        return fused
    dtype = x.dtype
    shape = tuple(int(s) for s in x.shape)
    d = shape[-1] // 2
    accum = "float64" if _jittor_dtype_name(dtype) == "float64" else "float32"
    amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)
    with jt.flag_scope(amp_reg=amp_off):
        pairs = x.reshape(shape[:-1] + (d, 2))
        g = pairs[..., 0].cast(accum)
        u = pairs[..., 1].cast(accum)
        lim = jt.array(limit_f, dtype=accum)
        neg_lim = jt.array(-limit_f, dtype=accum)
        g = jt.ternary(g != g, g, jt.minimum(g, lim))
        u = jt.ternary(u != u, u, jt.maximum(jt.minimum(u, lim), neg_lim))
        return (((u + 1.0) * g) / (1.0 + jt.exp(-g * alpha_f))).cast(dtype)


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
    elif _query_backend(dispatch_context, x, weight) in ("cuda", "rocm"):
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
    amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)
    with jt.flag_scope(amp_reg=amp_off):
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
    the accumulation dtype, regardless of ``round_before_weight``, and cast
    both results to ``x.dtype``. For ``fp32_residual=False``, both outputs
    share the promoted residual dtype ``(x + residual).dtype`` (matching
    ``weight_offset=0.0``), while ``weight_offset`` is always added to the
    weight in the accumulation dtype before casting to that output dtype.
    """
    offset = float(weight_offset)
    amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)
    if fp32_residual:
        fused = try_dispatch("nn.add_rms_norm.fp32_residual.inference",
                             x, residual, weight, eps, offset)
        if fused is not None:
            return fused
        dtype = x.dtype
        accumulation = "float64" if _jittor_dtype_name(dtype) == "float64" else "float32"
        with jt.flag_scope(amp_reg=amp_off):
            total = x.cast(accumulation) + residual.cast(accumulation)
            scale = jt.rsqrt((total * total).mean(-1, keepdims=True) + eps)
            weight_acc = weight.cast(accumulation)
            if offset:
                weight_acc = weight_acc + offset
            return (total * scale * weight_acc).cast(dtype), total.cast(dtype)
    needs_grad = _output_requires_grad(x, residual, weight)
    if not offset and round_before_weight and needs_grad:
        fused = try_dispatch("nn.add_rms_norm.training", x, residual, weight, eps)
        if fused is not None:
            return fused
    if not needs_grad:
        if not offset and round_before_weight:
            acl_backend = _backend_hooks.acl_grouped_add_rms_norm
            if acl_backend is not None:
                fused = acl_backend(x, residual, weight, eps)
                if fused is not None:
                    return fused
        operation = ("nn.add_rms_norm.inference" if round_before_weight
                     else "nn.add_rms_norm.single_round.inference")
        fused = (try_dispatch(operation, x, residual, weight, eps, offset)
                 if offset else try_dispatch(operation, x, residual, weight, eps))
        if fused is not None:
            return fused
    with jt.flag_scope(amp_reg=amp_off):
        total = x + residual
        if offset and round_before_weight:
            dtype = total.dtype
            value = total if _jittor_dtype_name(dtype) in ("float32", "float64") else total.float32()
            scale = jt.rsqrt((value * value).mean(-1, keepdims=True) + eps)
            normalized = (value * scale).cast(dtype).cast(value.dtype)
            scale_weight = weight.cast(value.dtype) + offset
            return (normalized * scale_weight).cast(dtype), total
        return rms_norm(
            total, weight, eps, round_before_weight=round_before_weight,
            weight_offset=offset,
        ).cast(total.dtype), total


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


class _EmptyQkvSplitOutput(jt.Function):
    """Return empty (q, k, v) tensors while preserving connected zero gradients."""

    def __init__(self, q_shape, k_shape, v_shape, dtype):
        super().__init__()
        self._shapes = (tuple(q_shape), tuple(k_shape), tuple(v_shape))
        self._dtype = dtype

    def execute(self, *inputs):
        self._inputs = inputs
        with device_scope_like(inputs[0], prefer_reference=True):
            return tuple(jt.zeros(s, dtype=self._dtype) for s in self._shapes)

    def grad(self, *grad_outputs):
        return tuple(
            jt.zeros_like(v) if (isinstance(v, jt.Var) and not v.is_stop_grad()) else None
            for v in self._inputs
        )


def qkv_split_qk_rms_norm_rotary(
    qkv,
    query_weight,
    key_weight,
    positions,
    cos_sin_cache,
    head_size,
    num_q_heads,
    num_kv_heads,
    rotary_dim=None,
    is_neox=True,
    eps=1e-6,
    *,
    round_before_weight=False,
):
    """Split packed ``qkv``, apply per-head Q/K RMSNorm, and rotate Q/K in one pass.

    ``qkv`` has shape ``[..., (num_q_heads + 2 * num_kv_heads) * head_size]``.
    Returns ``(query, key, value)`` with packed head last dimensions. Uses a
    fused CUDA inference kernel when eligible and falls back to portable
    ``rms_norm`` + ``rotary_embedding`` otherwise (including autograd).
    """
    if not isinstance(qkv, jt.Var) or qkv.ndim < 2:
        raise ValueError("qkv_split_qk_rms_norm_rotary requires a >=2D qkv tensor")
    for name, val in (
        ("head_size", head_size),
        ("num_q_heads", num_q_heads),
        ("num_kv_heads", num_kv_heads),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if rotary_dim is None:
        rotary_dim = head_size
    if isinstance(rotary_dim, bool) or not isinstance(rotary_dim, int) or rotary_dim <= 0 or rotary_dim > head_size or rotary_dim % 2 != 0:
        raise ValueError("rotary_dim must be a positive even integer <= head_size")
    eps_f = _require_finite_scalar(eps, "eps")
    if eps_f <= 0.0:
        raise ValueError("eps must be positive")
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    if int(qkv.shape[-1]) != q_size + 2 * kv_size:
        raise ValueError(
            f"qkv last dim {int(qkv.shape[-1])} does not match "
            f"(num_q_heads + 2 * num_kv_heads) * head_size = {q_size + 2 * kv_size}"
        )
    leading = tuple(int(s) for s in qkv.shape[:-1])
    num_tokens = math.prod(leading)
    if not isinstance(query_weight, jt.Var) or tuple(int(s) for s in query_weight.shape) != (head_size,):
        raise ValueError(f"query_weight must have shape ({head_size},)")
    if not isinstance(key_weight, jt.Var) or tuple(int(s) for s in key_weight.shape) != (head_size,):
        raise ValueError(f"key_weight must have shape ({head_size},)")
    if not isinstance(positions, jt.Var) or _jittor_dtype_name(positions.dtype) not in ("int32", "int64"):
        raise ValueError("positions must be an int32 or int64 tensor")
    if int(positions.numel()) != num_tokens:
        raise ValueError(
            f"positions count {int(positions.numel())} does not match qkv tokens {num_tokens}"
        )
    if (not isinstance(cos_sin_cache, jt.Var) or cos_sin_cache.ndim != 2
            or int(cos_sin_cache.shape[0]) <= 0 or int(cos_sin_cache.shape[1]) < rotary_dim):
        raise ValueError(
            f"cos_sin_cache must be 2D with positive rows and width >= rotary_dim ({rotary_dim})"
        )
    fused = try_dispatch(
        "nn.qkv_split_qk_rms_norm_rotary.inference",
        qkv, query_weight, key_weight, positions, cos_sin_cache,
        head_size, num_q_heads, num_kv_heads, rotary_dim, bool(is_neox), eps_f,
        round_before_weight=bool(round_before_weight),
    )
    if fused is not None:
        return fused
    q_shape = leading + (q_size,)
    k_shape = leading + (kv_size,)
    v_shape = leading + (kv_size,)
    if num_tokens == 0:
        if _output_requires_grad(qkv, query_weight, key_weight, cos_sin_cache):
            return _EmptyQkvSplitOutput(q_shape, k_shape, v_shape, qkv.dtype)(
                qkv, query_weight, key_weight, cos_sin_cache
            )
        with device_scope_like(qkv, prefer_reference=True):
            return _stop_grad_outputs((
                jt.zeros(q_shape, dtype=qkv.dtype),
                jt.zeros(k_shape, dtype=qkv.dtype),
                jt.zeros(v_shape, dtype=qkv.dtype),
            ))
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q_heads_view = q.reshape(leading + (num_q_heads, head_size))
    k_heads_view = k.reshape(leading + (num_kv_heads, head_size))
    q = rms_norm(q_heads_view, query_weight, eps_f, round_before_weight=bool(round_before_weight)).cast(qkv.dtype).reshape(q_shape)
    k = rms_norm(k_heads_view, key_weight, eps_f, round_before_weight=bool(round_before_weight)).cast(qkv.dtype).reshape(k_shape)
    q, k = rotary_embedding(
        positions, q, k, cos_sin_cache,
        head_size=head_size, is_neox=bool(is_neox), rotary_dim=rotary_dim,
    )
    return q.cast(qkv.dtype), k.cast(qkv.dtype), v.clone()


def rotary_embedding(positions, query, key, cos_sin_cache, head_size=None,
                     is_neox=True, rotary_dim=None):
    """Apply rotary position embedding to ``query`` and ``key``.

    ``cos_sin_cache`` is indexed by position and holds the cosines in its first
    half and the sines in its second -- the form a serving stack builds once at
    start-up. Use packed ``[..., heads * head_size]`` or explicit
    ``[tokens, heads, head_size]`` tensors, independently for query and key.
    Only the leading ``rotary_dim`` of each head is rotated. The tail passes
    through unchanged for partially rotary models.

    Returns the rotated ``(query, key)``. ``key`` may be None.

    """
    if head_size is None:
        head_size = int(cos_sin_cache.shape[-1])
    head_size = int(head_size)
    if rotary_dim is None:
        rotary_dim = int(cos_sin_cache.shape[-1])
    rotary_dim = int(rotary_dim)
    if positions.numel() == 0 and query.numel() == 0 and (key is None or key.numel() == 0):
        return query.clone(), None if key is None else key.clone()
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
        heads = _rotary_heads(packed, flat.shape[0], head_size)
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


def _rotary_heads(value, tokens, head_size):
    # [batch, sequence, head_size] is also a valid packed one-head input.
    # The position count distinguishes it from [tokens, heads, head_size].
    shape = value.shape
    if (value.ndim >= 3 and shape[-1] == head_size
            and value.numel() == tokens * shape[-2] * head_size):
        return int(shape[-2])
    return int(shape[-1]) // head_size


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
    q_heads = _rotary_heads(query, token_count, head_size)
    k_heads = _rotary_heads(key, token_count, head_size)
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
