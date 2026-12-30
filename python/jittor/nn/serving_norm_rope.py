"""Public serving normalization and rotary position embedding primitives.

Provides general-purpose ops with portable differentiable CPU implementations
and native CUDA inference kernels:

- ``rotary_inv_freq``: exact single-precision inverse rotary frequencies
  ``1.0 / (base ** (arange(0, rotary_dim, 2) / rotary_dim))``.
- ``qk_rms_norm_rotary_separate``: fused per-head RMSNorm + full or partial
  RoPE (NeoX half-split or GPT-J interleaved) on separate ``query`` and ``key``.
- ``rms_norm_exact``: RMSNorm with optional ``weight=None``, 1D or per-row
  batched affine weight, optional ``weight_offset``, optional ``residual``
  (either rounded-before-norm or unrounded FP32 residual norm), and
  deterministic batch-invariant reduction.
"""

import math
import numpy as np

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import select_kernel

_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_INT_DTYPES = ("int32", "int64")
_MAX_ROTARY_HALF_DIM = ((1 << 63) - 1) // 4


def _jt():
    import jittor as jt
    return jt


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_var(value, name, jt):
    if not isinstance(value, jt.Var):
        raise TypeError("%s must be a jittor.Var" % name)


def _maybe_load_cuda_kernels(jt):
    if jt.flags.use_cuda:
        import jittor.backends.cuda.kernels.nn.serving_norm_rope_cuda  # noqa: F401


def _empty_grad_zero(sources, shape, dtype, needs_grad, ref, jt):
    with _device_scope_like(ref, prefer_reference=True), jt.flag_scope(amp_reg=0):
        out = jt.zeros(shape, dtype=dtype)
        if needs_grad:
            for src in sources:
                if src is not None and bool(src.requires_grad):
                    ez = src.reshape((-1,))[:0].sum().cast(dtype)
                    out = out + ez.reshape((1,) * len(shape)).broadcast(shape)
        else:
            out = out.stop_grad()
        return out


def rotary_inv_freq(rotary_dim, base=10000.0):
    """Compute single-precision rotary inverse frequencies ``[rotary_dim // 2]``.

    Evaluates ``1.0f / powf(float(base), float(2 * i) / float(rotary_dim))`` in
    ``float32`` on both CUDA and CPU so RoPE tables avoid FP64-to-FP32 rounding
    drift. Always returns a non-differentiable ``float32`` tensor.
    """
    jt = _jt()
    if not _is_int(rotary_dim) or rotary_dim < 0 or (rotary_dim % 2) != 0:
        raise ValueError("rotary_dim must be a non-negative even int, got %r" % (rotary_dim,))
    half = rotary_dim // 2
    if half > _MAX_ROTARY_HALF_DIM:
        raise ValueError("rotary_dim %d exceeds maximum addressable float32 output size" % rotary_dim)
    if isinstance(base, bool) or not isinstance(base, (int, float)):
        raise TypeError("base must be a positive finite float")
    base_f = float(base)
    if not math.isfinite(base_f) or base_f <= 0.0:
        raise ValueError("base must be a positive finite float, got %r" % (base,))
    with np.errstate(over="ignore", under="ignore"):
        base_f32 = float(np.float32(base_f))
    if not math.isfinite(base_f32) or base_f32 <= 0.0:
        raise ValueError("base must be positive and finite in float32, got %r" % (base,))

    if half == 0:
        with jt.flag_scope(amp_reg=0):
            return jt.empty((0,), dtype="float32").stop_grad()

    _maybe_load_cuda_kernels(jt)
    if jt.flags.use_cuda:
        with jt.flag_scope(amp_reg=0):
            probe = jt.empty((1,), dtype="float32").stop_grad()
        kernel = select_kernel("nn.rotary_inv_freq_cuda", probe)
        if kernel is not None:
            res = kernel(rotary_dim, base_f32)
            if res is not None:
                return res

    exponents = (np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)).astype(np.float32)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        inv = (np.float32(1.0) / np.power(np.float32(base_f32), exponents, dtype=np.float32)).astype(np.float32)
    with jt.flag_scope(amp_reg=0):
        return jt.array(inv, dtype="float32").stop_grad()


def _validate_acc_scalars(eps_f, offset_f, dtype):
    """Validate and canonicalize eps and weight_offset to the accumulation dtype."""
    if dtype != "float64":
        with np.errstate(over="ignore", under="ignore"):
            eps_f32 = float(np.float32(eps_f))
            off_f32 = float(np.float32(offset_f))
        if eps_f > 0.0 and (not math.isfinite(eps_f32) or eps_f32 <= 0.0):
            raise ValueError("eps must be representable without underflow/overflow in float32, got %r" % (eps_f,))
        if not math.isfinite(off_f32):
            raise ValueError("weight_offset must be finite in float32, got %r" % (offset_f,))
        return eps_f32, off_f32
    return float(eps_f), float(offset_f)


def _fixed_tree_sum_last(v, jt):
    """Row-independent pairwise tree sum along the last dimension (keeps dims)."""
    n = int(v.shape[-1])
    while n > 1:
        half = n // 2
        folded = v[..., :half] + v[..., half : 2 * half]
        if n & 1:
            folded = jt.concat([folded, v[..., -1:]], dim=-1)
        v = folded
        n = int(v.shape[-1])
    return v


def _rms_normalize_portable(norm_in, eps_f, acc_dtype, batch_invariant, jt):
    """Overflow- and underflow-safe differentiable RMS normalization along the last dimension."""
    amax = jt.abs(norm_in).max(dim=-1, keepdims=True).stop_grad()
    if float(eps_f) > 0.0:
        sqrt_eps = (
            float(np.sqrt(np.float32(eps_f)))
            if acc_dtype != "float64"
            else math.sqrt(float(eps_f))
        )
    else:
        sqrt_eps = 0.0
    scale_raw = (jt.maximum(amax, sqrt_eps) if sqrt_eps > 0.0 else amax).stop_grad()
    # Always rescale finite positive rows by max(amax, sqrt_eps) so var + eps_scaled
    # stays in [1/D, 2] and rsqrt^3 in CUDA backward can never overflow FP32.
    need_scale = (jt.isfinite(amax) & (scale_raw > 0.0)).stop_grad()
    ones = jt.ones_like(amax).stop_grad()
    scale = jt.where(need_scale, scale_raw, ones).stop_grad()
    scaled_in = norm_in / scale
    sq = scaled_in * scaled_in
    width = float(int(norm_in.shape[-1]))
    if batch_invariant:
        var = _fixed_tree_sum_last(sq, jt) / width
    else:
        var = sq.mean(dim=-1, keepdims=True)
    eps_ratio = (sqrt_eps / scale) if sqrt_eps > 0.0 else 0.0
    eps_scaled = (eps_ratio * eps_ratio) if sqrt_eps > 0.0 else 0.0
    inv_rms = jt.rsqrt(var + eps_scaled)
    return scaled_in * inv_rms


def _apply_one_qk_norm_rope_portable(
    x, weight, cos_sin_cache, positions, *,
    head_dim, rotary_dim, is_neox_style, eps, weight_offset, jt,
):
    orig_shape = tuple(int(s) for s in x.shape)
    dtype = _dtype_name(x.dtype)
    acc_dtype = "float64" if dtype == "float64" else "float32"
    tokens = orig_shape[0]
    heads = orig_shape[1] if len(orig_shape) == 3 else (orig_shape[1] // head_dim)

    x3 = x.reshape((tokens, heads, head_dim)).cast(acc_dtype)
    normed_unit = _rms_normalize_portable(x3, eps, acc_dtype, False, jt)
    w_acc = weight.cast(acc_dtype).reshape((1, 1, head_dim))
    if weight_offset != 0.0:
        w_acc = w_acc + float(weight_offset)
    normed = normed_unit * w_acc

    if rotary_dim == 0:
        return normed.cast(dtype).reshape(orig_shape)

    half = rotary_dim // 2
    max_pos = int(cos_sin_cache.shape[0])
    pos64 = positions.detach().int64()
    valid_pos = ((pos64 >= 0) & (pos64 < max_pos)).stop_grad()
    safe_pos = jt.where(valid_pos, pos64, jt.zeros_like(pos64).stop_grad()).stop_grad()
    cs_row = cos_sin_cache.cast(acc_dtype)[safe_pos]  # [tokens, rotary_dim]
    cos = cs_row[:, :half].reshape((tokens, 1, half))
    sin = cs_row[:, half:rotary_dim].reshape((tokens, 1, half))
    v_mask = valid_pos.reshape((tokens, 1, 1))
    cos_safe = jt.where(v_mask, cos, jt.ones_like(cos).stop_grad())
    sin_safe = jt.where(v_mask, sin, jt.zeros_like(sin).stop_grad())

    rot_part = normed[:, :, :rotary_dim]
    if is_neox_style:
        x1 = rot_part[:, :, :half]
        x2 = rot_part[:, :, half:]
        # Bypass rotation completely on out-of-range positions so non-finite channels
        # and signed zeros are preserved without 0 * Inf contamination.
        z = jt.zeros_like(x1).stop_grad()
        x1_s = jt.where(v_mask, x1, z)
        x2_s = jt.where(v_mask, x2, z)
        r1 = jt.where(v_mask, x1_s * cos_safe - x2_s * sin_safe, x1)
        r2 = jt.where(v_mask, x2_s * cos_safe + x1_s * sin_safe, x2)
        rotated = jt.concat([r1, r2], dim=-1)
    else:
        pairs = rot_part.reshape((tokens, heads, half, 2))
        x1 = pairs[:, :, :, 0]
        x2 = pairs[:, :, :, 1]
        z = jt.zeros_like(x1).stop_grad()
        x1_s = jt.where(v_mask, x1, z)
        x2_s = jt.where(v_mask, x2, z)
        r1 = jt.where(v_mask, x1_s * cos_safe - x2_s * sin_safe, x1)
        r2 = jt.where(v_mask, x2_s * cos_safe + x1_s * sin_safe, x2)
        rotated = jt.stack([r1, r2], dim=-1).reshape((tokens, heads, rotary_dim))

    if rotary_dim < head_dim:
        out = jt.concat([rotated, normed[:, :, rotary_dim:]], dim=-1)
    else:
        out = rotated
    return out.cast(dtype).reshape(orig_shape)


def qk_rms_norm_rotary_separate(
    query,
    key,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    *,
    eps=1e-6,
    rotary_dim=None,
    is_neox_style=True,
    weight_offset=0.0,
):
    """Fused per-head RMSNorm + full or partial RoPE on separate ``query`` and ``key``.

    Parameters
    ----------
    query, key : jt.Var
        Either 3D ``[tokens, heads, head_dim]`` or 2D packed
        ``[tokens, heads * head_dim]`` float tensors of matching dtype.
    q_weight, k_weight : jt.Var
        1D ``[head_dim]`` RMSNorm weights.
    cos_sin_cache : jt.Var
        2D ``[max_pos, rotary_dim]`` cosine/sine cache (first ``rotary_dim // 2``
        columns are ``cos``, remaining ``rotary_dim // 2`` columns are ``sin``).
    positions : jt.Var
        1D ``[tokens]`` integer position indices (out-of-range positions apply
        identity rotation ``cos=1, sin=0``).
    eps : float, default 1e-6
        Positive finite RMSNorm epsilon.
    rotary_dim : int, optional
        Even number of leading head dimensions to rotate; defaults to
        ``cos_sin_cache.shape[1]`` (``0`` disables rotation).
    is_neox_style : bool, default True
        If True, rotate halves ``(d, d + rotary_dim // 2)``; otherwise rotate
        interleaved pairs ``(2*d, 2*d + 1)``.
    weight_offset : float, default 0.0
        Additive offset applied to ``q_weight`` and ``k_weight`` (e.g. ``1.0``
        for Gemma/Qwen3.5 RMSNorm).
    """
    jt = _jt()
    _check_var(query, "query", jt)
    _check_var(key, "key", jt)
    _check_var(q_weight, "q_weight", jt)
    _check_var(k_weight, "k_weight", jt)
    _check_var(cos_sin_cache, "cos_sin_cache", jt)
    _check_var(positions, "positions", jt)

    if not isinstance(is_neox_style, bool):
        raise TypeError("is_neox_style must be a bool")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be a finite float")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError("eps must be a non-negative finite float")
    if isinstance(weight_offset, bool) or not isinstance(weight_offset, (int, float)):
        raise TypeError("weight_offset must be a finite float")
    offset_f = float(weight_offset)
    if not math.isfinite(offset_f):
        raise ValueError("weight_offset must be finite")

    dtype = _dtype_name(query.dtype)
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("query dtype must be one of %r, got %s" % (_FLOAT_DTYPES, dtype))
    eps_f, offset_f = _validate_acc_scalars(eps_f, offset_f, dtype)
    if _dtype_name(key.dtype) != dtype:
        raise ValueError("query and key must have matching dtypes")
    if _dtype_name(q_weight.dtype) not in _FLOAT_DTYPES or _dtype_name(k_weight.dtype) not in _FLOAT_DTYPES:
        raise ValueError("q_weight and k_weight must be floating-point tensors")
    if _dtype_name(cos_sin_cache.dtype) not in _FLOAT_DTYPES:
        raise ValueError("cos_sin_cache must be a floating-point tensor")
    if _dtype_name(positions.dtype) not in _INT_DTYPES:
        raise ValueError("positions must be int32 or int64")

    qw_shape = tuple(int(s) for s in q_weight.shape)
    kw_shape = tuple(int(s) for s in k_weight.shape)
    if len(qw_shape) != 1 or qw_shape != kw_shape or qw_shape[0] <= 0:
        raise ValueError("q_weight and k_weight must be matching non-empty 1D [head_dim]")
    head_dim = qw_shape[0]

    q_shape = tuple(int(s) for s in query.shape)
    k_shape = tuple(int(s) for s in key.shape)
    if len(q_shape) not in (2, 3) or len(k_shape) not in (2, 3):
        raise ValueError("query and key must be 2D or 3D tensors")
    if q_shape[0] != k_shape[0]:
        raise ValueError("query and key must have the same leading token count")
    tokens = q_shape[0]
    for name, shp in (("query", q_shape), ("key", k_shape)):
        if len(shp) == 3:
            if shp[1] <= 0 or shp[2] != head_dim:
                raise ValueError("%s 3D shape %r incompatible with head_dim %d" % (name, shp, head_dim))
        else:
            if shp[1] <= 0 or (shp[1] % head_dim) != 0:
                raise ValueError("%s 2D width %d must be a positive multiple of head_dim %d" % (name, shp[1], head_dim))

    cs_shape = tuple(int(s) for s in cos_sin_cache.shape)
    pos_shape = tuple(int(s) for s in positions.shape)
    if len(pos_shape) != 1 or pos_shape[0] != tokens:
        raise ValueError("positions must be 1D [%d], got %r" % (tokens, pos_shape))
    if len(cs_shape) != 2:
        raise ValueError("cos_sin_cache must be 2D [max_pos, rotary_dim], got %r" % (cs_shape,))

    if rotary_dim is None:
        rdim = cs_shape[1]
    else:
        if not _is_int(rotary_dim):
            raise TypeError("rotary_dim must be an int or None")
        rdim = int(rotary_dim)
    if rdim < 0 or rdim > head_dim or (rdim % 2) != 0:
        raise ValueError("rotary_dim must be an even int in [0, %d], got %d" % (head_dim, rdim))
    if rdim > 0 and (cs_shape[0] <= 0 or cs_shape[1] != rdim):
        raise ValueError(
            "cos_sin_cache must have shape [max_pos, %d] for rotary_dim %d, got %r"
            % (rdim, rdim, cs_shape)
        )

    q_sources = (query, q_weight, cos_sin_cache) if rdim > 0 else (query, q_weight)
    k_sources = (key, k_weight, cos_sin_cache) if rdim > 0 else (key, k_weight)
    q_needs_grad = (not jt.flags.no_grad) and any(bool(t.requires_grad) for t in q_sources)
    k_needs_grad = (not jt.flags.no_grad) and any(bool(t.requires_grad) for t in k_sources)
    needs_grad = q_needs_grad or k_needs_grad
    if tokens == 0:
        q_out = _empty_grad_zero(q_sources, q_shape, dtype, q_needs_grad, query, jt)
        k_out = _empty_grad_zero(k_sources, k_shape, dtype, k_needs_grad, key, jt)
        return q_out, k_out

    if not needs_grad:
        _maybe_load_cuda_kernels(jt)
        kernel = select_kernel(
            "nn.qk_rms_norm_rotary_separate_cuda",
            query,
            key,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
        )
        if kernel is not None:
            res = kernel(
                query,
                key,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                eps=eps_f,
                rotary_dim=rdim,
                is_neox_style=is_neox_style,
                weight_offset=offset_f,
            )
            if res is not None:
                return res

    with _device_scope_like(query, prefer_reference=True), jt.flag_scope(amp_reg=0):
        q_res = _apply_one_qk_norm_rope_portable(
            query, q_weight, cos_sin_cache, positions,
            head_dim=head_dim, rotary_dim=rdim, is_neox_style=is_neox_style,
            eps=eps_f, weight_offset=offset_f, jt=jt,
        )
        k_res = _apply_one_qk_norm_rope_portable(
            key, k_weight, cos_sin_cache, positions,
            head_dim=head_dim, rotary_dim=rdim, is_neox_style=is_neox_style,
            eps=eps_f, weight_offset=offset_f, jt=jt,
        )
        if not q_needs_grad:
            q_res = q_res.stop_grad()
        if not k_needs_grad:
            k_res = k_res.stop_grad()
        return q_res, k_res


def rms_norm_exact(
    x,
    weight=None,
    eps=1e-6,
    *,
    residual=None,
    weight_offset=0.0,
    fp32_residual=False,
    batch_invariant=False,
):
    """Exact RMSNorm with optional weight, batched affine, residual, and deterministic reduction.

    Parameters
    ----------
    x : jt.Var
        Input tensor ``[..., hidden]`` with floating-point dtype.
    weight : jt.Var, optional
        Affine weight of shape ``[hidden]`` (shared across rows), ``[x.shape[0], hidden]``
        (batched per-row affine when ``x`` has matching leading batch dimension), or
        ``None`` (no affine scaling).
    eps : float, default 1e-6
        Non-negative finite RMSNorm epsilon.
    residual : jt.Var, optional
        Residual tensor matching ``x.shape`` and ``x.dtype``. When provided,
        returns ``(normalized, updated_residual)``.
    weight_offset : float, default 0.0
        Additive offset applied to ``weight`` when ``weight is not None``.
    fp32_residual : bool, default False
        When ``residual`` is provided:
        - ``False``: round ``x + residual`` to ``x.dtype`` before RMSNorm
          (matching vLLM ``fused_add_rms_norm``).
        - ``True``: normalize the unrounded FP32 sum while returning the
          ``x.dtype`` rounded sum as ``updated_residual`` (matching Gemma/Qwen3.5).
    batch_invariant : bool, default False
        Request deterministic row-independent tree reduction order.
    """
    jt = _jt()
    _check_var(x, "x", jt)
    if weight is not None:
        _check_var(weight, "weight", jt)
    if residual is not None:
        _check_var(residual, "residual", jt)

    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be a non-negative finite float")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError("eps must be a non-negative finite float")
    if isinstance(weight_offset, bool) or not isinstance(weight_offset, (int, float)):
        raise TypeError("weight_offset must be a finite float")
    offset_f = float(weight_offset)
    if not math.isfinite(offset_f):
        raise ValueError("weight_offset must be finite")
    if not isinstance(fp32_residual, bool):
        raise TypeError("fp32_residual must be a bool")
    if not isinstance(batch_invariant, bool):
        raise TypeError("batch_invariant must be a bool")

    dtype = _dtype_name(x.dtype)
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("x dtype must be one of %r, got %s" % (_FLOAT_DTYPES, dtype))
    eps_f, offset_f = _validate_acc_scalars(eps_f, offset_f, dtype)
    x_shape = tuple(int(s) for s in x.shape)
    if len(x_shape) < 1 or x_shape[-1] <= 0:
        raise ValueError("x must have at least 1 dimension and positive trailing width")
    hidden = x_shape[-1]
    rows = 1
    for dim in x_shape[:-1]:
        rows *= dim

    batched_weight = False
    if weight is not None:
        if _dtype_name(weight.dtype) not in _FLOAT_DTYPES:
            raise ValueError("weight must be a floating-point tensor")
        w_shape = tuple(int(s) for s in weight.shape)
        if w_shape == (hidden,):
            batched_weight = False
        elif len(x_shape) >= 2 and w_shape == (x_shape[0], hidden):
            batched_weight = True
        else:
            raise ValueError(
                "weight must have shape (%d,) or (%d, %d), got %r"
                % (hidden, x_shape[0] if x_shape else 0, hidden, w_shape)
            )

    if residual is not None:
        if tuple(int(s) for s in residual.shape) != x_shape or _dtype_name(residual.dtype) != dtype:
            raise ValueError("residual must match x shape %r and dtype %s" % (x_shape, dtype))

    y_needs_grad = (not jt.flags.no_grad) and any(
        t is not None and bool(t.requires_grad) for t in (x, weight, residual)
    )
    r_needs_grad = (not jt.flags.no_grad) and any(
        t is not None and bool(t.requires_grad) for t in (x, residual)
    )
    needs_grad = y_needs_grad or r_needs_grad
    if rows == 0:
        y_empty = _empty_grad_zero((x, weight, residual), x_shape, dtype, y_needs_grad, x, jt)
        if residual is not None:
            r_empty = _empty_grad_zero((x, residual), x_shape, dtype, r_needs_grad, x, jt)
            return y_empty, r_empty
        return y_empty

    if not needs_grad:
        _maybe_load_cuda_kernels(jt)
        dispatch_args = [x]
        if weight is not None:
            dispatch_args.append(weight)
        if residual is not None:
            dispatch_args.append(residual)
        kernel = select_kernel("nn.rms_norm_exact_cuda", *dispatch_args)
        if kernel is not None:
            res = kernel(
                x,
                weight=weight,
                eps=eps_f,
                residual=residual,
                weight_offset=offset_f,
                fp32_residual=fp32_residual,
                batch_invariant=batch_invariant,
                batched_weight=batched_weight,
            )
            if res is not None:
                return res

    acc_dtype = "float64" if dtype == "float64" else "float32"
    with _device_scope_like(x, prefer_reference=True), jt.flag_scope(amp_reg=0):
        x_acc = x.cast(acc_dtype)
        if residual is not None:
            sum_acc = x_acc + residual.cast(acc_dtype)
            res_out = sum_acc.cast(dtype)
            norm_in = sum_acc if fp32_residual else res_out.cast(acc_dtype)
        else:
            res_out = None
            norm_in = x_acc

        out_acc = _rms_normalize_portable(norm_in, eps_f, acc_dtype, batch_invariant, jt)
        if weight is not None:
            w_acc = weight.cast(acc_dtype)
            if offset_f != 0.0:
                w_acc = w_acc + offset_f
            if batched_weight:
                w_shape_b = (x_shape[0],) + (1,) * (len(x_shape) - 2) + (hidden,)
                w_acc = w_acc.reshape(w_shape_b)
            out_acc = out_acc * w_acc
        out = out_acc.cast(dtype)
        if not y_needs_grad:
            out = out.stop_grad()
        if res_out is not None and not r_needs_grad:
            res_out = res_out.stop_grad()
        if residual is not None:
            return out, res_out
        return out


__all__ = ["rotary_inv_freq", "qk_rms_norm_rotary_separate", "rms_norm_exact"]
