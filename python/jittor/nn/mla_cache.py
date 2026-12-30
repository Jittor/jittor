"""Public MLA concatenation, paged cache scatter/gather, and FP8 cache ops.

Provides general-purpose Multi-head Latent Attention (MLA) and quantized paged
indexer cache primitives with portable CPU and native CUDA backends:

- ``mla_concat``: concatenate non-positional and positional query/key
  components along the last axis with optional shared-PE head broadcast and
  optional FP32/FP64 rotary position embedding (interleaved GPT-J or split-half
  NeoX style), preserving raw bit patterns of unrotated elements.
- ``mla_concat_and_cache``: concatenate latent and positional vectors (with
  optional RoPE on ``key_pe``) and scatter into a 3D paged MLA KV cache,
  skipping negative or out-of-range slots.
- ``paged_cache_gather``: gather rows from a 3D paged cache into a dense 2D
  buffer via ``block_table``, ``cu_seqlens``, and optional ``seq_starts``,
  preserving raw element bit patterns.
- ``quantize_and_cache_mla``: per-group FP8 E4M3FN quantization of latent
  vectors packed alongside FP32 group scales and raw positional bytes into a
  3D ``uint8`` paged cache.
- ``quantize_and_cache_indexer``: per-group FP8 E4M3FN quantization of indexer
  keys into a split-per-block 3D ``uint8`` paged cache supporting ``"ue8m0"``
  (power-of-two ceiling) and ``"fp32"`` scale modes.
- ``paged_indexer_gather``: gather ``(keys_u8, scales_u8)`` from a
  split-per-block quantized paged indexer cache.
"""

import numpy as np

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import select_kernel

_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_QUANT_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_INT_DTYPES = ("int32", "int64")
_GATHER_DTYPES = (
    "uint8", "int8", "int16", "uint16", "int32", "uint32",
    "int64", "uint64", "float16", "bfloat16", "float32", "float64",
)
_ELEM_BYTES = {
    "uint8": 1, "int8": 1,
    "int16": 2, "uint16": 2, "float16": 2, "bfloat16": 2,
    "int32": 4, "uint32": 4, "float32": 4,
    "int64": 8, "uint64": 8, "float64": 8,
}
_FP32_MIN_NORMAL = np.float32(1.1754943508222875e-38)
_FP8_E4M3_MAX = np.float32(448.0)
_INDEXER_AMAX_FLOOR = np.float32(1.0e-4)
_INT64_MAX = (1 << 63) - 1


def _jt():
    import jittor as jt
    return jt


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_var(value, name, jt):
    if not isinstance(value, jt.Var):
        raise TypeError("%s must be a jittor.Var" % name)


def _check_alloc_bytes(numel, elem_bytes, name):
    if numel < 0 or numel * elem_bytes > _INT64_MAX:
        raise ValueError("%s allocation size exceeds int64 addressable byte range" % name)


def _write_storage_preserving(target, source, jt):
    """Write ``source`` into ``target``'s physical storage without rebinding aliases."""
    with jt.no_grad():
        if not target._copy_view_into(source):
            target._copy_into(source)


def _maybe_load_cuda_kernels(jt):
    if jt.flags.use_cuda:
        import jittor.backends.cuda.kernels.nn.mla_cache_cuda  # noqa: F401


def _to_int64_numpy(var):
    return np.ascontiguousarray(var.detach().int64().numpy(), dtype=np.int64)


def _to_fp32_numpy(var):
    return np.ascontiguousarray(var.detach().float32().numpy(), dtype=np.float32)


def _raw_bytes_2d(var, dtype):
    """Return contiguous uint8 array of shape [rows, cols * elem_bytes]."""
    rows, cols = int(var.shape[0]), int(var.shape[1])
    elem_bytes = _ELEM_BYTES[dtype]
    if rows == 0 or cols == 0:
        return np.empty((rows, cols * elem_bytes), dtype=np.uint8)
    arr = var.detach().numpy()
    if dtype == "bfloat16":
        # Var.numpy() widens bfloat16 by pure left-shift (uint32(bits) << 16).
        u16 = (np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype(
            np.dtype("<u2")
        )
        return np.ascontiguousarray(u16).view(np.uint8).reshape((rows, cols * 2))
    if dtype == "float16":
        raw = np.ascontiguousarray(arr, dtype=np.dtype("<f2"))
        return raw.view(np.uint8).reshape((rows, cols * 2))
    if dtype == "float32":
        raw = np.ascontiguousarray(arr, dtype=np.dtype("<f4"))
        return raw.view(np.uint8).reshape((rows, cols * 4))
    raise ValueError("unsupported raw byte dtype: %s" % dtype)


def _encode_fp8_e4m3fn_numpy(vals_f32):
    """Exact IEEE-754 round-to-nearest-even FP32 -> FP8 E4M3FN (satfinite).

    Matches CUDA ``cvt.rn.satfinite.e4m3x2.f32`` on all finite and infinite
    values, and emits canonical quiet NaN ``0x7F`` for all NaN inputs.
    """
    arr = np.ascontiguousarray(vals_f32, dtype=np.float32)
    u = arr.view(np.uint32)
    sign = ((u >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_u = u & np.uint32(0x7FFFFFFF)
    exp32 = (abs_u >> np.uint32(23)).astype(np.int32)
    mant23 = abs_u & np.uint32(0x7FFFFF)

    out = np.zeros(arr.shape, dtype=np.uint8)

    # Normal E4M3FN range: 2^-6 <= |x| < 448.0 (121 <= exp32 and abs_u < 0x43E00000)
    is_nan = abs_u > np.uint32(0x7F800000)
    is_sat = (~is_nan) & (abs_u >= np.uint32(0x43E00000))
    is_norm = (~is_nan) & (~is_sat) & (exp32 >= 121)
    is_sub = (~is_nan) & (~is_sat) & (exp32 >= 117) & (exp32 < 121)

    if np.any(is_norm):
        e8 = (exp32[is_norm] - 120).astype(np.uint32)
        m23 = mant23[is_norm]
        m3 = m23 >> np.uint32(20)
        rem = m23 & np.uint32(0xFFFFF)
        round_up = (rem > np.uint32(0x80000)) | (
            (rem == np.uint32(0x80000)) & ((m3 & np.uint32(1)) != 0)
        )
        res = ((e8 << np.uint32(3)) | m3) + round_up.astype(np.uint32)
        res = np.minimum(res, np.uint32(0x7E))
        out[is_norm] = sign[is_norm] | res.astype(np.uint8)

    if np.any(is_sub):
        e_sub = exp32[is_sub]
        full_mant = np.uint32(0x800000) | mant23[is_sub]
        shift = (141 - e_sub).astype(np.uint32)
        m = full_mant >> shift
        half_bit = np.uint32(1) << (shift - np.uint32(1))
        mask = (np.uint32(1) << shift) - np.uint32(1)
        rem = full_mant & mask
        round_up = (rem > half_bit) | ((rem == half_bit) & ((m & np.uint32(1)) != 0))
        res = m + round_up.astype(np.uint32)
        out[is_sub] = sign[is_sub] | res.astype(np.uint8)

    # Underflow to signed zero (exp32 < 117)
    is_zero = (~is_nan) & (~is_sat) & (~is_norm) & (~is_sub)
    if np.any(is_zero):
        out[is_zero] = sign[is_zero]

    if np.any(is_sat):
        out[is_sat] = sign[is_sat] | np.uint8(0x7E)

    if np.any(is_nan):
        out[is_nan] = np.uint8(0x7F)

    return out


def _ceil_pow2_f32_numpy(vals_f32):
    """Exact bit-level power-of-two ceiling for all positive finite FP32 values."""
    arr = np.ascontiguousarray(vals_f32, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    finite_pos = np.isfinite(arr) & (arr > np.float32(0.0))
    exp_bits = u & np.uint32(0x7F800000)
    mant = u & np.uint32(0x7FFFFF)

    # Normal positive values: if mantissa != 0, bump exponent by 1 and clear mantissa.
    is_norm_bump = finite_pos & (exp_bits != 0) & (mant != 0)
    u[is_norm_bump] = exp_bits[is_norm_bump] + np.uint32(0x00800000)

    # Subnormal positive values: if mantissa is not a power of 2, round up to next bit
    # (0x800000 naturally encodes the smallest normal 2^-126).
    is_sub_bump = finite_pos & (exp_bits == 0) & ((mant & (mant - np.uint32(1))) != 0)
    if np.any(is_sub_bump):
        m = mant[is_sub_bump]
        m = m - np.uint32(1)
        m |= m >> np.uint32(1)
        m |= m >> np.uint32(2)
        m |= m >> np.uint32(4)
        m |= m >> np.uint32(8)
        m |= m >> np.uint32(16)
        u[is_sub_bump] = m + np.uint32(1)
    return u.view(np.float32)


def _validate_rope_args(positions, cos_sin_cache, tokens, dim_pe, jt):
    if (positions is None) != (cos_sin_cache is None):
        raise ValueError("positions and cos_sin_cache must be provided together")
    if positions is None:
        return False
    _check_var(positions, "positions", jt)
    _check_var(cos_sin_cache, "cos_sin_cache", jt)
    if _dtype_name(positions.dtype) not in _INT_DTYPES:
        raise ValueError(
            "positions must have int32 or int64 dtype, got %s"
            % _dtype_name(positions.dtype)
        )
    if _dtype_name(cos_sin_cache.dtype) not in _FLOAT_DTYPES:
        raise ValueError(
            "cos_sin_cache must have float16/bfloat16/float32/float64 dtype, got %s"
            % _dtype_name(cos_sin_cache.dtype)
        )
    pos_shape = tuple(int(s) for s in positions.shape)
    cs_shape = tuple(int(s) for s in cos_sin_cache.shape)
    if len(pos_shape) != 1 or pos_shape[0] != tokens:
        raise ValueError(
            "positions must have 1D shape [%d], got %r" % (tokens, pos_shape)
        )
    if dim_pe <= 0 or (dim_pe % 2) != 0:
        raise ValueError("rotary pe dimension must be positive and even, got %d" % dim_pe)
    if len(cs_shape) != 2 or cs_shape[0] <= 0 or cs_shape[1] != dim_pe:
        raise ValueError(
            "cos_sin_cache must have 2D shape [max_pos, %d] with max_pos > 0, got %r"
            % (dim_pe, cs_shape)
        )
    return True


def _apply_rope_portable(pe, positions, cos_sin_cache, rotary_interleaved, out_dtype, jt):
    """Apply rotary position embedding to ``pe`` of shape ``[..., D_pe]``."""
    dim_pe = int(pe.shape[-1])
    half = dim_pe // 2
    max_pos = int(cos_sin_cache.shape[0])
    compute_dtype = "float64" if out_dtype == "float64" else "float32"

    pos_i64 = positions.int64()
    in_bounds = (pos_i64 >= 0) & (pos_i64 < max_pos)
    safe_pos = jt.where(in_bounds, pos_i64, jt.zeros_like(pos_i64))

    cs_rows = cos_sin_cache[safe_pos].cast(compute_dtype)
    cos = cs_rows[:, :half]
    sin = cs_rows[:, half:]
    if pe.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        valid_mask = in_bounds.unsqueeze(1).unsqueeze(2)
    else:
        valid_mask = in_bounds.unsqueeze(1)

    cos = jt.where(valid_mask, cos, jt.zeros_like(cos))
    sin = jt.where(valid_mask, sin, jt.zeros_like(sin))
    pe_raw = pe.cast(compute_dtype)
    pe_c = jt.where(valid_mask, pe_raw, jt.zeros_like(pe_raw))
    if rotary_interleaved:
        pair_shape = tuple(int(s) for s in pe.shape[:-1]) + (half, 2)
        pairs = pe_c.reshape(pair_shape)
        x = pairs[..., 0]
        y = pairs[..., 1]
        out_even = x * cos - y * sin
        out_odd = x * sin + y * cos
        rotated = jt.stack([out_even, out_odd], dim=-1).reshape(pe.shape)
    else:
        x = pe_c[..., :half]
        y = pe_c[..., half:]
        out_first = x * cos - y * sin
        out_second = x * sin + y * cos
        rotated = jt.concat([out_first, out_second], dim=-1)

    rotated = rotated.cast(out_dtype)
    zeros = jt.zeros_like(rotated)
    return jt.where(valid_mask, rotated, zeros)


def _needs_grad(jt, *tensors):
    return _output_requires_grad(*tensors)


def mla_concat(
    nope,
    pe,
    *,
    broadcast_pe=False,
    positions=None,
    cos_sin_cache=None,
    rotary_interleaved=True,
):
    """Concatenate MLA non-positional and positional tensors along the last axis.

    Args:
        nope: 3D ``[tokens, heads, dim_nope]`` tensor.
        pe: 3D ``[tokens, heads, dim_pe]`` tensor (when ``broadcast_pe=False``)
            or 2D ``[tokens, dim_pe]`` tensor broadcast across heads (when
            ``broadcast_pe=True``).
        broadcast_pe: whether ``pe`` is 2D and shared across all heads.
        positions: optional 1D ``[tokens]`` integer positions for RoPE on ``pe``.
        cos_sin_cache: optional 2D ``[max_pos, dim_pe]`` ``[cos, sin]`` table.
        rotary_interleaved: ``True`` for interleaved GPT-J pairs ``(2i, 2i+1)``,
            ``False`` for NeoX split-half ``(i, i + dim_pe // 2)``.

    Returns:
        3D tensor of shape ``[tokens, heads, dim_nope + dim_pe]`` with
        ``nope.dtype``. Unrotated components preserve raw bit patterns.
    """
    jt = _jt()
    _check_var(nope, "nope", jt)
    _check_var(pe, "pe", jt)
    if not isinstance(broadcast_pe, bool):
        raise TypeError("broadcast_pe must be a bool")
    if not isinstance(rotary_interleaved, bool):
        raise TypeError("rotary_interleaved must be a bool")

    dtype = _dtype_name(nope.dtype)
    if dtype not in _FLOAT_DTYPES:
        raise ValueError(
            "mla_concat supports float16/bfloat16/float32/float64, got %s" % dtype
        )
    if _dtype_name(pe.dtype) != dtype:
        raise ValueError(
            "nope and pe dtypes must match, got %s and %s"
            % (dtype, _dtype_name(pe.dtype))
        )

    nope_shape = tuple(int(s) for s in nope.shape)
    pe_shape = tuple(int(s) for s in pe.shape)
    if len(nope_shape) != 3:
        raise ValueError("nope must be 3D [tokens, heads, dim_nope], got %r" % (nope_shape,))
    tokens, heads, dim_nope = nope_shape
    if broadcast_pe:
        if len(pe_shape) != 2 or pe_shape[0] != tokens:
            raise ValueError(
                "pe must be 2D [tokens, dim_pe] when broadcast_pe=True, got %r"
                % (pe_shape,)
            )
        dim_pe = pe_shape[1]
    else:
        if len(pe_shape) != 3 or pe_shape[0] != tokens or pe_shape[1] != heads:
            raise ValueError(
                "pe must be 3D [tokens, heads, dim_pe] matching nope, got %r"
                % (pe_shape,)
            )
        dim_pe = pe_shape[2]

    has_rope = _validate_rope_args(positions, cos_sin_cache, tokens, dim_pe, jt)
    out_shape = (tokens, heads, dim_nope + dim_pe)
    _check_alloc_bytes(tokens * heads * (dim_nope + dim_pe), _ELEM_BYTES[dtype], "mla_concat output")

    grad_inputs = (nope, pe, cos_sin_cache) if has_rope else (nope, pe)
    if tokens == 0 or heads == 0 or (dim_nope == 0 and dim_pe == 0):
        with _device_scope_like(nope, prefer_reference=True), jt.flag_scope(amp_reg=0):
            out = jt.zeros(out_shape, dtype=dtype)
            if _needs_grad(jt, *grad_inputs):
                zero = (
                    nope.reshape((-1,))[:0].sum().float32()
                    + pe.reshape((-1,))[:0].sum().float32()
                )
                if has_rope:
                    zero = zero + cos_sin_cache.reshape((-1,))[:0].sum().float32()
                return out + zero.cast(dtype).reshape((1, 1, 1)).broadcast(out_shape)
            return out.stop_grad()

    if not _needs_grad(jt, *grad_inputs):
        _maybe_load_cuda_kernels(jt)
        dispatch_tensors = (nope, pe, positions, cos_sin_cache) if has_rope else (nope, pe)
        kernel = select_kernel("nn.mla_concat_cuda", *dispatch_tensors)
        if kernel is not None:
            res = kernel(
                nope,
                pe,
                broadcast_pe=broadcast_pe,
                positions=positions,
                cos_sin_cache=cos_sin_cache,
                rotary_interleaved=rotary_interleaved,
            )
            if res is not None:
                return res

    with _device_scope_like(nope, prefer_reference=True), jt.flag_scope(amp_reg=0):
        pe_work = (
            _apply_rope_portable(pe, positions, cos_sin_cache, rotary_interleaved, dtype, jt)
            if has_rope
            else pe
        )
        if broadcast_pe:
            pe_work = pe_work.unsqueeze(1).broadcast((tokens, heads, dim_pe))
        if dim_nope == 0:
            res = pe_work.clone() if not broadcast_pe else pe_work.contiguous()
        elif dim_pe == 0:
            res = nope.clone()
        else:
            res = jt.concat([nope, pe_work], dim=-1)
        return res if _needs_grad(jt, *grad_inputs) else res.stop_grad()


def mla_concat_and_cache(
    latent,
    key_pe,
    kv_cache,
    slot_mapping,
    *,
    positions=None,
    cos_sin_cache=None,
    rotary_interleaved=True,
    inplace=True,
):
    """Concatenate ``[latent, maybe_rot(key_pe)]`` and scatter into a 3D paged cache.

    Args:
        latent: 2D ``[tokens, dim_latent]`` float tensor.
        key_pe: 2D ``[tokens, dim_pe]`` float tensor matching ``latent.dtype``.
        kv_cache: 3D ``[num_blocks, block_size, dim_latent + dim_pe]`` cache.
        slot_mapping: 1D ``[tokens]`` integer slot indices; slots ``< 0`` or
            ``>= num_blocks * block_size`` are skipped. When multiple tokens
            map to the same valid slot, deterministic last-token-wins
            semantics apply.
        positions: optional 1D ``[tokens]`` integer positions for RoPE on ``key_pe``.
        cos_sin_cache: optional 2D ``[max_pos, dim_pe]`` ``[cos, sin]`` table.
        rotary_interleaved: ``True`` for GPT-J interleaved pairs, ``False`` for NeoX.
        inplace: mutate ``kv_cache`` in place when ``True``; return a new
            updated cache tensor when ``False``.

    Returns:
        Updated paged cache tensor (non-differentiable).
    """
    jt = _jt()
    _check_var(latent, "latent", jt)
    _check_var(key_pe, "key_pe", jt)
    _check_var(kv_cache, "kv_cache", jt)
    _check_var(slot_mapping, "slot_mapping", jt)
    if not isinstance(rotary_interleaved, bool):
        raise TypeError("rotary_interleaved must be a bool")
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool")

    dtype = _dtype_name(latent.dtype)
    if dtype not in _FLOAT_DTYPES:
        raise ValueError(
            "mla_concat_and_cache supports float16/bfloat16/float32/float64, got %s"
            % dtype
        )
    if _dtype_name(key_pe.dtype) != dtype or _dtype_name(kv_cache.dtype) != dtype:
        raise ValueError(
            "latent, key_pe, and kv_cache dtypes must match, got %s, %s, %s"
            % (dtype, _dtype_name(key_pe.dtype), _dtype_name(kv_cache.dtype))
        )
    if _dtype_name(slot_mapping.dtype) not in _INT_DTYPES:
        raise ValueError(
            "slot_mapping must have int32 or int64 dtype, got %s"
            % _dtype_name(slot_mapping.dtype)
        )

    l_shape = tuple(int(s) for s in latent.shape)
    p_shape = tuple(int(s) for s in key_pe.shape)
    c_shape = tuple(int(s) for s in kv_cache.shape)
    s_shape = tuple(int(s) for s in slot_mapping.shape)
    if len(l_shape) != 2 or len(p_shape) != 2 or l_shape[0] != p_shape[0]:
        raise ValueError(
            "latent and key_pe must be 2D with matching token count, got %r and %r"
            % (l_shape, p_shape)
        )
    tokens, dim_latent = l_shape
    dim_pe = p_shape[1]
    width = dim_latent + dim_pe
    if len(c_shape) != 3 or c_shape[1] <= 0 or c_shape[2] != width:
        raise ValueError(
            "kv_cache must be 3D [num_blocks, block_size, %d] with block_size > 0, got %r"
            % (width, c_shape)
        )
    if len(s_shape) != 1 or s_shape[0] != tokens:
        raise ValueError(
            "slot_mapping must be 1D [%d], got %r" % (tokens, s_shape)
        )
    has_rope = _validate_rope_args(positions, cos_sin_cache, tokens, dim_pe, jt)
    num_blocks, block_size, _ = c_shape

    if inplace and (not jt.flags.no_grad) and bool(kv_cache.requires_grad):
        raise RuntimeError(
            "in-place mla_concat_and_cache does not support a trainable kv_cache outside jt.no_grad()"
        )

    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        target = kv_cache if inplace else kv_cache.clone().stop_grad()
    if tokens == 0 or num_blocks == 0 or width == 0:
        return target if inplace else target.stop_grad()

    _maybe_load_cuda_kernels(jt)
    dispatch_tensors = (
        (latent, key_pe, target, slot_mapping, positions, cos_sin_cache)
        if has_rope
        else (latent, key_pe, target, slot_mapping)
    )
    kernel = select_kernel("nn.mla_concat_and_cache_cuda", *dispatch_tensors)
    if kernel is not None:
        res = kernel(
            latent,
            key_pe,
            target,
            slot_mapping,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            rotary_interleaved=rotary_interleaved,
        )
        if res is not None:
            return res if inplace else res.stop_grad()

    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0), jt.no_grad():
        pe_work = (
            _apply_rope_portable(key_pe, positions, cos_sin_cache, rotary_interleaved, dtype, jt)
            if has_rope
            else key_pe
        )
        if dim_latent == 0:
            combined = pe_work.clone()
        elif dim_pe == 0:
            combined = latent.clone()
        else:
            combined = jt.concat([latent, pe_work], dim=-1)
        # Materialize combined before scattering so inputs aliasing target
        # cannot be overwritten before all rows are read.
        combined.sync(False, False)

        slots = _to_int64_numpy(slot_mapping)
        slot_capacity = num_blocks * block_size
        updated = target.clone()
        for token in range(tokens):
            slot = int(slots[token])
            if slot < 0 or slot >= slot_capacity:
                continue
            block = slot // block_size
            offset = slot % block_size
            updated[block, offset] = combined[token]
    if inplace:
        _write_storage_preserving(target, updated, jt)
        return target
    return updated.stop_grad()


def paged_cache_gather(
    src_cache,
    block_table,
    cu_seqlens,
    *,
    num_tokens=None,
    seq_starts=None,
):
    """Gather rows from a 3D paged cache ``[num_blocks, block_size, width]``.

    Args:
        src_cache: 3D ``[num_blocks, block_size, width]`` paged cache.
        block_table: 2D ``[num_reqs, max_blocks]`` integer block table.
        cu_seqlens: 1D ``[num_reqs + 1]`` non-decreasing cumulative token counts.
        num_tokens: optional non-negative Python ``int``. When omitted, read
            from ``cu_seqlens[-1]``.
        seq_starts: optional 1D ``[num_reqs]`` non-negative per-request source
            token offsets.

    Returns:
        2D ``[num_tokens, width]`` tensor with ``src_cache.dtype`` (raw
        bit-exact copy; out-of-range tokens or blocks are zero-filled).
    """
    jt = _jt()
    _check_var(src_cache, "src_cache", jt)
    _check_var(block_table, "block_table", jt)
    _check_var(cu_seqlens, "cu_seqlens", jt)
    if seq_starts is not None:
        _check_var(seq_starts, "seq_starts", jt)

    dtype = _dtype_name(src_cache.dtype)
    if dtype not in _GATHER_DTYPES:
        raise ValueError("paged_cache_gather unsupported dtype: %s" % dtype)
    if _dtype_name(block_table.dtype) not in _INT_DTYPES:
        raise ValueError(
            "block_table must have int32 or int64 dtype, got %s"
            % _dtype_name(block_table.dtype)
        )
    if _dtype_name(cu_seqlens.dtype) not in _INT_DTYPES:
        raise ValueError(
            "cu_seqlens must have int32 or int64 dtype, got %s"
            % _dtype_name(cu_seqlens.dtype)
        )
    if seq_starts is not None and _dtype_name(seq_starts.dtype) not in _INT_DTYPES:
        raise ValueError(
            "seq_starts must have int32 or int64 dtype, got %s"
            % _dtype_name(seq_starts.dtype)
        )

    c_shape = tuple(int(s) for s in src_cache.shape)
    t_shape = tuple(int(s) for s in block_table.shape)
    cu_shape = tuple(int(s) for s in cu_seqlens.shape)
    if len(c_shape) != 3 or c_shape[1] <= 0:
        raise ValueError(
            "src_cache must be 3D [num_blocks, block_size, width] with block_size > 0, got %r"
            % (c_shape,)
        )
    if len(t_shape) != 2:
        raise ValueError(
            "block_table must be 2D [num_reqs, max_blocks], got %r" % (t_shape,)
        )
    num_blocks, block_size, width = c_shape
    num_reqs, max_blocks = t_shape
    if len(cu_shape) != 1 or cu_shape[0] != num_reqs + 1:
        raise ValueError(
            "cu_seqlens must be 1D [%d], got %r" % (num_reqs + 1, cu_shape)
        )
    if seq_starts is not None:
        st_shape = tuple(int(s) for s in seq_starts.shape)
        if len(st_shape) != 1 or st_shape[0] != num_reqs:
            raise ValueError(
                "seq_starts must be 1D [%d], got %r" % (num_reqs, st_shape)
            )
    if num_tokens is None:
        num_tokens = int(cu_seqlens[-1].detach().item())
    elif not _is_int(num_tokens):
        raise TypeError("num_tokens must be a Python int or None")
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative, got %d" % num_tokens)
    _check_alloc_bytes(num_tokens * width, _ELEM_BYTES[dtype], "paged_cache_gather output")

    if num_tokens == 0 or width == 0 or num_reqs == 0 or max_blocks == 0 or num_blocks == 0:
        with _device_scope_like(src_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
            return jt.zeros((num_tokens, width), dtype=dtype).stop_grad()

    _maybe_load_cuda_kernels(jt)
    dispatch_tensors = (
        (src_cache, block_table, cu_seqlens, seq_starts)
        if seq_starts is not None
        else (src_cache, block_table, cu_seqlens)
    )
    kernel = select_kernel("nn.paged_cache_gather_cuda", *dispatch_tensors)
    if kernel is not None:
        res = kernel(
            src_cache,
            block_table,
            cu_seqlens,
            num_tokens=num_tokens,
            seq_starts=seq_starts,
        )
        if res is not None:
            return res

    cu_np = _to_int64_numpy(cu_seqlens)
    table_np = _to_int64_numpy(block_table)
    starts_np = _to_int64_numpy(seq_starts) if seq_starts is not None else None

    flat_slots = np.zeros((num_tokens,), dtype=np.int64)
    valid_mask = np.zeros((num_tokens,), dtype=np.bool_)
    for tok in range(num_tokens):
        lo = 0
        hi = num_reqs
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if tok >= int(cu_np[mid + 1]):
                lo = mid + 1
            else:
                hi = mid
        if lo >= num_reqs:
            continue
        begin = int(cu_np[lo])
        if begin < 0 or tok < begin:
            continue
        local = tok - begin
        if starts_np is not None:
            st = int(starts_np[lo])
            if st < 0 or st > _INT64_MAX - local:
                continue
            src_tok = local + st
        else:
            src_tok = local
        logical = src_tok // block_size
        if logical < 0 or logical >= max_blocks:
            continue
        phys = int(table_np[lo, logical])
        if phys < 0 or phys >= num_blocks:
            continue
        flat_slots[tok] = phys * block_size + (src_tok % block_size)
        valid_mask[tok] = True

    with _device_scope_like(src_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        flat_cache = src_cache.reshape((num_blocks * block_size, width))
        gathered = flat_cache[jt.array(flat_slots, dtype="int64")]
        if not np.all(valid_mask):
            mask_var = jt.array(valid_mask, dtype="bool").unsqueeze(1)
            gathered = jt.where(mask_var, gathered, jt.zeros_like(gathered))
        return gathered.stop_grad()


def quantize_and_cache_mla(
    latent,
    key_pe,
    kv_cache,
    slot_mapping,
    *,
    quant_block_size=128,
    inplace=True,
):
    """FP8 E4M3FN group-quantize ``latent`` and pack with ``key_pe`` into paged uint8 cache.

    Each cache row has byte layout:
    ``[dim_latent E4M3FN bytes | (dim_latent // quant_block_size) * 4 FP32 scale bytes | dim_pe * elem_bytes raw key_pe bytes]``.
    For ``dim_latent=512``, ``quant_block_size=128``, ``dim_pe=64`` (BF16),
    each row is 656 bytes.

    Slots ``< 0`` or ``>= num_blocks * block_size`` are skipped. When multiple
    tokens map to the same valid slot, deterministic last-token-wins semantics
    apply.
    """
    jt = _jt()
    _check_var(latent, "latent", jt)
    _check_var(key_pe, "key_pe", jt)
    _check_var(kv_cache, "kv_cache", jt)
    _check_var(slot_mapping, "slot_mapping", jt)
    if not _is_int(quant_block_size) or quant_block_size <= 0:
        raise ValueError(
            "quant_block_size must be a positive int, got %r" % (quant_block_size,)
        )
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool")

    dtype = _dtype_name(latent.dtype)
    if dtype not in _QUANT_FLOAT_DTYPES:
        raise ValueError(
            "quantize_and_cache_mla supports float16/bfloat16/float32, got %s" % dtype
        )
    if _dtype_name(key_pe.dtype) != dtype:
        raise ValueError(
            "latent and key_pe dtypes must match, got %s and %s"
            % (dtype, _dtype_name(key_pe.dtype))
        )
    if _dtype_name(kv_cache.dtype) != "uint8":
        raise ValueError(
            "kv_cache must have uint8 dtype, got %s" % _dtype_name(kv_cache.dtype)
        )
    if _dtype_name(slot_mapping.dtype) not in _INT_DTYPES:
        raise ValueError(
            "slot_mapping must have int32 or int64 dtype, got %s"
            % _dtype_name(slot_mapping.dtype)
        )

    l_shape = tuple(int(s) for s in latent.shape)
    p_shape = tuple(int(s) for s in key_pe.shape)
    c_shape = tuple(int(s) for s in kv_cache.shape)
    s_shape = tuple(int(s) for s in slot_mapping.shape)
    if len(l_shape) != 2 or len(p_shape) != 2 or l_shape[0] != p_shape[0]:
        raise ValueError(
            "latent and key_pe must be 2D with matching token count, got %r and %r"
            % (l_shape, p_shape)
        )
    tokens, dim_latent = l_shape
    dim_pe = p_shape[1]
    if dim_latent <= 0 or (dim_latent % quant_block_size) != 0:
        raise ValueError(
            "dim_latent (%d) must be positive and divisible by quant_block_size (%d)"
            % (dim_latent, quant_block_size)
        )
    num_groups = dim_latent // quant_block_size
    pe_bytes = dim_pe * _ELEM_BYTES[dtype]
    row_bytes = dim_latent + num_groups * 4 + pe_bytes
    if len(c_shape) != 3 or c_shape[1] <= 0 or c_shape[2] != row_bytes:
        raise ValueError(
            "kv_cache must be 3D [num_blocks, block_size, %d] with block_size > 0, got %r"
            % (row_bytes, c_shape)
        )
    if len(s_shape) != 1 or s_shape[0] != tokens:
        raise ValueError(
            "slot_mapping must be 1D [%d], got %r" % (tokens, s_shape)
        )
    num_blocks, block_size, _ = c_shape

    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        target = kv_cache if inplace else kv_cache.clone().stop_grad()
    if tokens == 0 or num_blocks == 0:
        return target if inplace else target.stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.quantize_and_cache_mla_cuda", latent, key_pe, target, slot_mapping
    )
    if kernel is not None:
        res = kernel(
            latent,
            key_pe,
            target,
            slot_mapping,
            quant_block_size=quant_block_size,
        )
        if res is not None:
            return res if inplace else res.stop_grad()

    lat_f32 = _to_fp32_numpy(latent).reshape((tokens, num_groups, quant_block_size))
    pe_raw = _raw_bytes_2d(key_pe, dtype)
    slots = _to_int64_numpy(slot_mapping)
    cache_np = np.ascontiguousarray(target.detach().numpy(), dtype=np.uint8).copy()

    # Propagate NaN explicitly across each quantization group.
    has_nan = np.isnan(lat_f32).any(axis=2)
    amax = np.max(np.abs(lat_f32), axis=2).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw_scale = (amax / _FP8_E4M3_MAX).astype(np.float32)
        scale = np.maximum(raw_scale, _FP32_MIN_NORMAL).astype(np.float32)
        scale = np.where(has_nan, np.float32(np.nan), scale).astype(np.float32)
        scaled = (lat_f32 / scale[:, :, None]).astype(np.float32)
        scaled = np.where(has_nan[:, :, None], np.float32(np.nan), scaled).astype(
            np.float32
        )
    q_bytes = _encode_fp8_e4m3fn_numpy(scaled).reshape((tokens, dim_latent))
    scale_bytes = np.ascontiguousarray(scale, dtype=np.dtype("<f4")).view(np.uint8).reshape(
        (tokens, num_groups * 4)
    )

    slot_capacity = num_blocks * block_size
    scale_off = dim_latent
    pe_off = dim_latent + num_groups * 4
    for tok in range(tokens):
        slot = int(slots[tok])
        if slot < 0 or slot >= slot_capacity:
            continue
        block = slot // block_size
        offset = slot % block_size
        row = cache_np[block, offset]
        row[:scale_off] = q_bytes[tok]
        row[scale_off:pe_off] = scale_bytes[tok]
        if pe_bytes:
            row[pe_off:] = pe_raw[tok]

    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        updated = jt.array(cache_np, dtype="uint8")
    if inplace:
        _write_storage_preserving(target, updated, jt)
        return target
    return updated.stop_grad()


def quantize_and_cache_indexer(
    keys,
    kv_cache,
    slot_mapping,
    *,
    quant_block_size=128,
    scale_mode="ue8m0",
    inplace=True,
):
    """FP8 E4M3FN quantize ``keys`` into a split-per-block 3D ``uint8`` indexer cache.

    Within each block ``b`` of ``kv_cache`` (shape ``[num_blocks, block_size,
    dim + 4 * (dim // quant_block_size)]``), all ``block_size * dim`` quantized
    key bytes precede all ``block_size * num_groups * 4`` FP32 scale bytes.

    Slots ``< 0`` or ``>= num_blocks * block_size`` are skipped. When multiple
    tokens map to the same valid slot, deterministic last-token-wins semantics
    apply.
    """
    jt = _jt()
    _check_var(keys, "keys", jt)
    _check_var(kv_cache, "kv_cache", jt)
    _check_var(slot_mapping, "slot_mapping", jt)
    if not _is_int(quant_block_size) or quant_block_size <= 0:
        raise ValueError(
            "quant_block_size must be a positive int, got %r" % (quant_block_size,)
        )
    if scale_mode not in ("ue8m0", "fp32"):
        raise ValueError(
            "scale_mode must be 'ue8m0' or 'fp32', got %r" % (scale_mode,)
        )
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool")

    dtype = _dtype_name(keys.dtype)
    if dtype not in _QUANT_FLOAT_DTYPES:
        raise ValueError(
            "quantize_and_cache_indexer supports float16/bfloat16/float32, got %s"
            % dtype
        )
    if _dtype_name(kv_cache.dtype) != "uint8":
        raise ValueError(
            "kv_cache must have uint8 dtype, got %s" % _dtype_name(kv_cache.dtype)
        )
    if _dtype_name(slot_mapping.dtype) not in _INT_DTYPES:
        raise ValueError(
            "slot_mapping must have int32 or int64 dtype, got %s"
            % _dtype_name(slot_mapping.dtype)
        )

    k_shape = tuple(int(s) for s in keys.shape)
    c_shape = tuple(int(s) for s in kv_cache.shape)
    s_shape = tuple(int(s) for s in slot_mapping.shape)
    if len(k_shape) != 2:
        raise ValueError("keys must be 2D [tokens, dim], got %r" % (k_shape,))
    tokens, dim = k_shape
    if dim <= 0 or (dim % quant_block_size) != 0:
        raise ValueError(
            "dim (%d) must be positive and divisible by quant_block_size (%d)"
            % (dim, quant_block_size)
        )
    num_groups = dim // quant_block_size
    scale_row_bytes = num_groups * 4
    row_bytes = dim + scale_row_bytes
    if len(c_shape) != 3 or c_shape[1] <= 0 or c_shape[2] != row_bytes:
        raise ValueError(
            "kv_cache must be 3D [num_blocks, block_size, %d] with block_size > 0, got %r"
            % (row_bytes, c_shape)
        )
    if len(s_shape) != 1 or s_shape[0] != tokens:
        raise ValueError(
            "slot_mapping must be 1D [%d], got %r" % (tokens, s_shape)
        )
    num_blocks, block_size, _ = c_shape

    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        target = kv_cache if inplace else kv_cache.clone().stop_grad()
    if tokens == 0 or num_blocks == 0:
        return target if inplace else target.stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.quantize_and_cache_indexer_cuda", keys, target, slot_mapping
    )
    if kernel is not None:
        res = kernel(
            keys,
            target,
            slot_mapping,
            quant_block_size=quant_block_size,
            scale_mode=scale_mode,
        )
        if res is not None:
            return res if inplace else res.stop_grad()

    k_f32 = _to_fp32_numpy(keys).reshape((tokens, num_groups, quant_block_size))
    slots = _to_int64_numpy(slot_mapping)
    cache_np = np.ascontiguousarray(target.detach().numpy(), dtype=np.uint8).copy()
    flat_blocks = cache_np.reshape((num_blocks, block_size * row_bytes))

    has_nan = np.isnan(k_f32).any(axis=2)
    amax = np.max(np.abs(k_f32), axis=2).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if scale_mode == "ue8m0":
            s0 = (np.maximum(amax, _INDEXER_AMAX_FLOOR) / _FP8_E4M3_MAX).astype(
                np.float32
            )
            scale = _ceil_pow2_f32_numpy(s0)
        else:
            scale = np.maximum(
                (amax / _FP8_E4M3_MAX).astype(np.float32), _FP32_MIN_NORMAL
            ).astype(np.float32)
        scale = np.where(has_nan, np.float32(np.nan), scale).astype(np.float32)
        scaled = (k_f32 / scale[:, :, None]).astype(np.float32)
        scaled = np.where(has_nan[:, :, None], np.float32(np.nan), scaled).astype(
            np.float32
        )

    q_bytes = _encode_fp8_e4m3fn_numpy(scaled).reshape((tokens, dim))
    scale_bytes = np.ascontiguousarray(scale, dtype=np.dtype("<f4")).view(np.uint8).reshape(
        (tokens, scale_row_bytes)
    )

    slot_capacity = num_blocks * block_size
    scales_base = block_size * dim
    for tok in range(tokens):
        slot = int(slots[tok])
        if slot < 0 or slot >= slot_capacity:
            continue
        block = slot // block_size
        offset = slot % block_size
        k_off = offset * dim
        s_off = scales_base + offset * scale_row_bytes
        flat_blocks[block, k_off : k_off + dim] = q_bytes[tok]
        flat_blocks[block, s_off : s_off + scale_row_bytes] = scale_bytes[tok]

    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        updated = jt.array(cache_np, dtype="uint8")
    if inplace:
        _write_storage_preserving(target, updated, jt)
        return target
    return updated.stop_grad()


def paged_indexer_gather(
    kv_cache,
    block_table,
    cu_seqlens,
    *,
    num_tokens=None,
    quant_block_size=128,
):
    """Gather ``(keys_u8, scales_u8)`` from a split-per-block quantized indexer cache.

    Args:
        kv_cache: 3D ``uint8`` ``[num_blocks, block_size, dim + 4 * num_groups]``.
        block_table: 2D ``[num_reqs, max_blocks]`` integer block table.
        cu_seqlens: 1D ``[num_reqs + 1]`` cumulative token counts.
        num_tokens: optional non-negative Python ``int``. Defaults to
            ``int(cu_seqlens[-1].item())``.
        quant_block_size: positive quantization group size dividing ``dim``.

    Returns:
        Tuple ``(dst_keys, dst_scales)`` of ``uint8`` tensors with shapes
        ``[num_tokens, dim]`` and ``[num_tokens, num_groups * 4]``.
    """
    jt = _jt()
    _check_var(kv_cache, "kv_cache", jt)
    _check_var(block_table, "block_table", jt)
    _check_var(cu_seqlens, "cu_seqlens", jt)
    if not _is_int(quant_block_size) or quant_block_size <= 0:
        raise ValueError(
            "quant_block_size must be a positive int, got %r" % (quant_block_size,)
        )
    if _dtype_name(kv_cache.dtype) != "uint8":
        raise ValueError(
            "kv_cache must have uint8 dtype, got %s" % _dtype_name(kv_cache.dtype)
        )
    if _dtype_name(block_table.dtype) not in _INT_DTYPES:
        raise ValueError(
            "block_table must have int32 or int64 dtype, got %s"
            % _dtype_name(block_table.dtype)
        )
    if _dtype_name(cu_seqlens.dtype) not in _INT_DTYPES:
        raise ValueError(
            "cu_seqlens must have int32 or int64 dtype, got %s"
            % _dtype_name(cu_seqlens.dtype)
        )

    c_shape = tuple(int(s) for s in kv_cache.shape)
    t_shape = tuple(int(s) for s in block_table.shape)
    cu_shape = tuple(int(s) for s in cu_seqlens.shape)
    group_unit = quant_block_size + 4
    if (
        len(c_shape) != 3
        or c_shape[1] <= 0
        or c_shape[2] <= 0
        or (c_shape[2] % group_unit) != 0
    ):
        raise ValueError(
            "kv_cache must be 3D [num_blocks, block_size, num_groups * %d], got %r"
            % (group_unit, c_shape)
        )
    if len(t_shape) != 2:
        raise ValueError(
            "block_table must be 2D [num_reqs, max_blocks], got %r" % (t_shape,)
        )
    num_blocks, block_size, row_bytes = c_shape
    num_reqs, max_blocks = t_shape
    num_groups = row_bytes // group_unit
    dim = num_groups * quant_block_size
    scale_row_bytes = num_groups * 4

    if len(cu_shape) != 1 or cu_shape[0] != num_reqs + 1:
        raise ValueError(
            "cu_seqlens must be 1D [%d], got %r" % (num_reqs + 1, cu_shape)
        )
    if num_tokens is None:
        num_tokens = int(cu_seqlens[-1].detach().item())
    elif not _is_int(num_tokens):
        raise TypeError("num_tokens must be a Python int or None")
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative, got %d" % num_tokens)
    _check_alloc_bytes(num_tokens * dim, 1, "paged_indexer_gather dst_keys")
    _check_alloc_bytes(num_tokens * scale_row_bytes, 1, "paged_indexer_gather dst_scales")

    if num_tokens == 0 or num_reqs == 0 or max_blocks == 0 or num_blocks == 0:
        with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
            return (
                jt.zeros((num_tokens, dim), dtype="uint8").stop_grad(),
                jt.zeros((num_tokens, scale_row_bytes), dtype="uint8").stop_grad(),
            )

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.paged_indexer_gather_cuda", kv_cache, block_table, cu_seqlens
    )
    if kernel is not None:
        res = kernel(
            kv_cache,
            block_table,
            cu_seqlens,
            num_tokens=num_tokens,
            quant_block_size=quant_block_size,
        )
        if res is not None:
            return res

    cu_np = _to_int64_numpy(cu_seqlens)
    table_np = _to_int64_numpy(block_table)
    cache_np = np.ascontiguousarray(kv_cache.detach().numpy(), dtype=np.uint8)
    flat_blocks = cache_np.reshape((num_blocks, block_size * row_bytes))
    scales_base = block_size * dim

    dst_keys = np.zeros((num_tokens, dim), dtype=np.uint8)
    dst_scales = np.zeros((num_tokens, scale_row_bytes), dtype=np.uint8)
    for tok in range(num_tokens):
        lo = 0
        hi = num_reqs
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if tok >= int(cu_np[mid + 1]):
                lo = mid + 1
            else:
                hi = mid
        if lo >= num_reqs:
            continue
        begin = int(cu_np[lo])
        if begin < 0 or tok < begin:
            continue
        local = tok - begin
        logical = local // block_size
        if logical < 0 or logical >= max_blocks:
            continue
        phys = int(table_np[lo, logical])
        if phys < 0 or phys >= num_blocks:
            continue
        offset = local % block_size
        k_off = offset * dim
        s_off = scales_base + offset * scale_row_bytes
        dst_keys[tok] = flat_blocks[phys, k_off : k_off + dim]
        dst_scales[tok] = flat_blocks[phys, s_off : s_off + scale_row_bytes]

    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        return (
            jt.array(dst_keys, dtype="uint8").stop_grad(),
            jt.array(dst_scales, dtype="uint8").stop_grad(),
        )


__all__ = [
    "mla_concat",
    "mla_concat_and_cache",
    "paged_cache_gather",
    "quantize_and_cache_mla",
    "quantize_and_cache_indexer",
    "paged_indexer_gather",
]
