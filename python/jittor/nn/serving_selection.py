"""Public serving selection, sharded embedding, group quantization, and activation ops.

Provides general-purpose building blocks for inference and training:

- ``ragged_topk_indices``: exact per-row ragged Top-K index selection over
  variable-length prefixes or intervals ``[start, end)`` with deterministic
  tie-breaking and short-row padding.
- ``vocab_parallel_embedding``: dual-range sharded vocabulary lookup with
  exact bit-pattern copy for in-shard tokens and zero output for out-of-shard IDs.
- ``per_token_group_quant_int8``: symmetric per-token group INT8 quantization
  producing non-differentiable ``int8`` values and ``float32`` scales.
- ``gelu_and_mul``: gated GELU activation (exact or tanh approximation)
  evaluated in FP32 and cast back to the input dtype.
- ``apply_repetition_penalty``: per-row repetition penalty applied over a
  boolean seen-token mask (dividing positive logits, multiplying non-positive logits).
"""

import math
import numpy as np

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import select_kernel

_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_INT_DTYPES = ("int32", "int64")
_MASK_DTYPES = ("bool", "uint8", "int8", "int32", "int64")
_FP32_MAX = 3.4028234663852886e38
_FP32_MIN_NORMAL = 1.1754943508222875e-38
_INT32_MAX = 2147483647
_INT64_MAX = (1 << 63) - 1
_INV_SQRT2 = 0.70710678118654752440
_INV_SQRT_2PI = 0.39894228040143267794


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
        import jittor.backends.cuda.kernels.nn.serving_selection_cuda  # noqa: F401


def _to_fp32_numpy(var):
    return var.detach().float32().numpy().astype(np.float32, copy=False)


def _to_int64_numpy(var):
    v = var.detach().int64()
    # Sync only the metadata var itself so unrelated lazy tensors (e.g. scores
    # on all-short Top-K rows) are not weakly materialized.
    v.sync(False, False)
    return v.numpy().astype(np.int64, copy=False)


def _ordered_fp32_key(vals_f32):
    """Order-preserving uint32 encoding of FP32 values with -0.0 canonicalized to +0.0.

    Note: when ``check_bounds=False``, non-finite values follow IEEE-754 bit
    ordering (quiet positive NaNs > +Inf > finite > -Inf > negative NaNs).
    """
    bits = vals_f32.view(np.uint32)
    bits = np.where((bits & np.uint32(0x7FFFFFFF)) == 0, np.uint32(0), bits)
    return np.where((bits & np.uint32(0x80000000)) != 0, ~bits, bits ^ np.uint32(0x80000000))


def ragged_topk_indices(
    scores,
    k,
    *,
    lengths=None,
    starts=None,
    ends=None,
    next_n=1,
    pad_value=-1,
    relative_indices=True,
    check_bounds=False,
):
    """Select exact Top-``k`` column indices per row over ragged prefixes or intervals.

    Specify either ``lengths`` (1-D ``[batch]`` with ``next_n``, or 2-D ``[batch, next_n]``)
    for prefix intervals ``[0, max(length, 0))`` (negative lengths explicitly represent
    empty rows even when ``check_bounds=True``), OR both ``starts`` and ``ends`` (1-D
    ``[rows]``) for arbitrary intervals ``[start, end)`` (where ``check_bounds=True``
    validates ``0 <= start <= end <= cols``).

    Rows with effective length ``<= k`` return ``[0, 1, ..., length - 1]`` (or
    ``[start, ..., end - 1]`` if ``relative_indices=False``) padded with ``pad_value``
    without reading ``scores`` memory (on CUDA, ``scores`` remains a graph input
    dependency even when all rows are short). Longer rows return exact Top-``k``
    indices sorted by descending FP32 score and ascending index on ties
    (canonicalizing ``-0.0`` and ``+0.0``). When ``check_bounds=False``, non-finite
    scores follow IEEE-754 bit order and out-of-range intervals are clamped safely to
    ``[0, cols]``.
    """
    jt = _jt()
    _check_var(scores, "scores", jt)
    if scores.ndim != 2:
        raise ValueError("ragged_topk_indices requires 2-D scores [rows, cols]")
    if _dtype_name(scores.dtype) != "float32":
        raise ValueError("ragged_topk_indices requires float32 scores")
    rows, cols = int(scores.shape[0]), int(scores.shape[1])
    if cols > _INT32_MAX:
        raise ValueError("ragged_topk_indices cols must fit in int32")
    if not _is_int(k) or k < 1 or k > _INT32_MAX:
        raise ValueError("ragged_topk_indices requires 1 <= k <= INT32_MAX")
    if not _is_int(next_n) or next_n < 1 or next_n > _INT32_MAX:
        raise ValueError("ragged_topk_indices requires 1 <= next_n <= INT32_MAX")
    if not _is_int(pad_value) or not -2147483648 <= pad_value <= _INT32_MAX:
        raise ValueError("ragged_topk_indices pad_value must fit in int32")
    if not isinstance(relative_indices, bool):
        raise TypeError("ragged_topk_indices relative_indices must be bool")
    if not isinstance(check_bounds, bool):
        raise TypeError("ragged_topk_indices check_bounds must be bool")

    use_lengths = lengths is not None
    use_intervals = (starts is not None) or (ends is not None)
    if use_lengths == use_intervals:
        raise ValueError("ragged_topk_indices requires either lengths or both starts and ends")

    if use_lengths:
        _check_var(lengths, "lengths", jt)
        if _dtype_name(lengths.dtype) not in _INT_DTYPES:
            raise ValueError("ragged_topk_indices lengths must be int32 or int64")
        if rows % next_n != 0:
            raise ValueError("ragged_topk_indices rows must be divisible by next_n")
        batch = rows // next_n
        if tuple(lengths.shape) not in ((batch,), (batch, next_n)):
            raise ValueError("ragged_topk_indices lengths must have shape [batch] or [batch, next_n]")
    else:
        if starts is None or ends is None:
            raise ValueError("ragged_topk_indices requires both starts and ends")
        _check_var(starts, "starts", jt)
        _check_var(ends, "ends", jt)
        if _dtype_name(starts.dtype) not in _INT_DTYPES or _dtype_name(ends.dtype) not in _INT_DTYPES:
            raise ValueError("ragged_topk_indices starts and ends must be int32 or int64")
        if tuple(starts.shape) != (rows,) or tuple(ends.shape) != (rows,):
            raise ValueError("ragged_topk_indices starts and ends must have shape [rows]")

    if rows == 0:
        with _device_scope_like(scores, prefer_reference=True), jt.flag_scope(amp_reg=0):
            return jt.empty((0, k), dtype="int32").stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.ragged_topk_indices.inference",
        scores,
        lengths,
        starts,
        ends,
    )
    if kernel is not None:
        out = kernel(
            scores,
            k,
            lengths=lengths,
            starts=starts,
            ends=ends,
            next_n=next_n,
            pad_value=pad_value,
            relative_indices=relative_indices,
            check_bounds=check_bounds,
        )
        if out is not None:
            return out

    if use_lengths:
        len_np = _to_int64_numpy(lengths)
        two_d = (lengths.ndim == 2)
        begins = np.zeros((rows,), dtype=np.int64)
        ends_arr = np.empty((rows,), dtype=np.int64)
        if two_d:
            ends_arr[:] = np.maximum(len_np.reshape(-1), 0)
        else:
            for r in range(rows):
                raw_len = int(len_np[r // next_n])
                if raw_len <= 0:
                    ends_arr[r] = 0
                else:
                    eff = raw_len - next_n + (r % next_n) + 1
                    ends_arr[r] = eff if eff > 0 else 0
    else:
        begins = _to_int64_numpy(starts)
        ends_arr = _to_int64_numpy(ends)

    scores_np = None
    out_np = np.full((rows, k), pad_value, dtype=np.int32)
    for r in range(rows):
        b = int(begins[r])
        e = int(ends_arr[r])
        if check_bounds and (b < 0 or e < b or e > cols):
            raise ValueError("ragged_topk_indices invalid interval [%d, %d) for cols=%d" % (b, e, cols))
        b_clamped = max(0, min(b, cols))
        e_clamped = max(b_clamped, min(e, cols))
        length = e_clamped - b_clamped
        if length <= k:
            if length > 0:
                base_idx = 0 if relative_indices else b_clamped
                out_np[r, :length] = np.arange(base_idx, base_idx + length, dtype=np.int32)
            continue
        if scores_np is None:
            scores_np = _to_fp32_numpy(scores)
        row_slice = np.ascontiguousarray(scores_np[r, b_clamped:e_clamped], dtype=np.float32)
        if check_bounds and not bool(np.all(np.isfinite(row_slice))):
            raise ValueError("ragged_topk_indices requires finite scores in active interval")
        ord_u32 = _ordered_fp32_key(row_slice)
        rel = np.arange(length, dtype=np.uint32)
        keys = (ord_u32.astype(np.uint64) << np.uint64(32)) | (np.uint32(0xFFFFFFFF) - rel).astype(np.uint64)
        top_part = np.argpartition(keys, length - k)[length - k:]
        top_sorted = top_part[np.argsort(keys[top_part])[::-1]]
        chosen = top_sorted.astype(np.int32)
        if not relative_indices:
            chosen = chosen + np.int32(b_clamped)
        out_np[r, :] = chosen

    with _device_scope_like(scores, prefer_reference=True), jt.flag_scope(amp_reg=0):
        return jt.array(out_np, dtype="int32").stop_grad()


def vocab_parallel_embedding(ids, weight, *, vocab_range, added_range=None, padding=0):
    """Sharded vocabulary embedding lookup with optional added-vocabulary range.

    Parameters
    ----------
    ids : jt.Var
        1-D integer token IDs ``[tokens]`` (int32 or int64).
    weight : jt.Var
        2-D embedding table ``[local_vocab, hidden]`` (float16, bfloat16, or float32).
    vocab_range : tuple of (int, int)
        Half-open interval ``(org_start, org_end)`` owned by this shard for base vocabulary.
        Takes priority over ``added_range`` when ranges overlap.
    added_range : tuple of (int, int), optional
        Half-open interval ``(added_start, added_end)`` mapped after
        ``(org_end - org_start) + padding``.
    padding : int, default 0
        Number of padding rows separating base vocabulary and added vocabulary in ``weight``.
    """
    jt = _jt()
    _check_var(ids, "ids", jt)
    _check_var(weight, "weight", jt)
    if ids.ndim != 1:
        raise ValueError("vocab_parallel_embedding ids must be 1-D [tokens]")
    if _dtype_name(ids.dtype) not in _INT_DTYPES:
        raise ValueError("vocab_parallel_embedding ids must be int32 or int64")
    if weight.ndim != 2:
        raise ValueError("vocab_parallel_embedding weight must be 2-D [local_vocab, hidden]")
    if _dtype_name(weight.dtype) not in _FLOAT_DTYPES:
        raise ValueError("vocab_parallel_embedding weight must be float16, bfloat16, or float32")
    if not isinstance(vocab_range, (tuple, list)) or len(vocab_range) != 2:
        raise ValueError("vocab_parallel_embedding vocab_range must be a 2-tuple (start, end)")
    org_start, org_end = vocab_range[0], vocab_range[1]
    if added_range is None:
        added_start, added_end = 0, 0
    else:
        if not isinstance(added_range, (tuple, list)) or len(added_range) != 2:
            raise ValueError("vocab_parallel_embedding added_range must be a 2-tuple (start, end)")
        added_start, added_end = added_range[0], added_range[1]
    if any(not _is_int(v) or not 0 <= v <= _INT64_MAX for v in (org_start, org_end, padding, added_start, added_end)):
        raise ValueError("vocab_parallel_embedding range and padding values must be nonnegative int64")
    org_rows = org_end - org_start
    added_rows = added_end - added_start
    local_vocab, hidden = int(weight.shape[0]), int(weight.shape[1])
    if (org_rows < 0 or added_rows < 0 or org_rows > local_vocab
            or (added_rows > 0 and org_rows + padding + added_rows > local_vocab)
            or org_rows + padding > _INT64_MAX):
        raise ValueError("vocab_parallel_embedding ranges exceed weight row capacity")

    tokens = int(ids.shape[0])
    needs_grad = (not jt.flags.no_grad) and bool(weight.requires_grad)
    if tokens == 0 or hidden == 0 or local_vocab == 0 or (org_rows == 0 and added_rows == 0):
        with _device_scope_like(weight, prefer_reference=True), jt.flag_scope(amp_reg=0):
            zeros = jt.zeros((tokens, hidden), dtype=weight.dtype)
            if needs_grad:
                # Empty slice preserves graph connectivity back to weight even when
                # weight has zero elements or contains NaN/Inf/FP32_MAX values.
                empty_zero = weight.reshape((-1,))[:0].sum().cast(weight.dtype)
                zeros = zeros + empty_zero.reshape((1, 1)).broadcast((tokens, hidden))
            else:
                zeros = zeros.stop_grad()
            return zeros

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.vocab_parallel_embedding.inference",
        ids,
        weight,
    )
    if kernel is not None:
        out = kernel(
            ids,
            weight,
            org_start=org_start,
            org_end=org_end,
            padding=padding,
            added_start=added_start,
            added_end=added_end,
        )
        if out is not None:
            return out

    with _device_scope_like(weight, prefer_reference=True), jt.flag_scope(amp_reg=0):
        idx64 = ids.detach().int64()
        zero_i64 = jt.zeros_like(idx64).stop_grad()
        in_org = ((idx64 >= org_start) & (idx64 < org_end)).stop_grad()
        # Mask before subtraction so out-of-range INT64_MIN/INT64_MAX IDs never overflow.
        safe_org_id = jt.where(in_org, idx64, jt.full_like(idx64, org_start).stop_grad()).stop_grad()
        safe_org = jt.where(in_org, safe_org_id - org_start, zero_i64).stop_grad()
        if added_rows > 0:
            added_base = org_rows + padding
            in_added = ((idx64 >= added_start) & (idx64 < added_end)).stop_grad()
            valid = (in_org | in_added).stop_grad()
            safe_added_id = jt.where(in_added, idx64, jt.full_like(idx64, added_start).stop_grad()).stop_grad()
            safe_added = jt.where(in_added, (safe_added_id - added_start) + added_base, zero_i64).stop_grad()
            local_idx = jt.where(in_org, safe_org, safe_added).stop_grad()
        else:
            valid = in_org
            local_idx = safe_org
        gathered = weight[local_idx]
        zero_out = jt.zeros_like(gathered).stop_grad()
        out = jt.where(valid.unsqueeze(1), gathered, zero_out)
        return out if needs_grad else out.stop_grad()


def per_token_group_quant_int8(x, group_size, *, eps=1e-10):
    """Symmetric per-token group INT8 quantization (non-differentiable inference op).

    Parameters
    ----------
    x : jt.Var
        2-D tensor ``[tokens, hidden]`` (float16, bfloat16, or float32) where
        ``hidden % group_size == 0``.
    group_size : int
        Positive group width dividing ``hidden``.
    eps : float, default 1e-10
        Positive FP32 floor applied to group absmax before dividing by ``127.0``.

    Returns
    -------
    tuple of jt.Var
        ``(q [tokens, hidden] int8, scales [tokens, hidden // group_size] float32)``.
        Groups containing NaN propagate ``NaN`` into ``scales`` and emit ``0`` in ``q``.
        Groups containing ``+/-Inf`` (and no NaN) emit ``+Inf`` in ``scales`` and ``0`` in ``q``.
    """
    jt = _jt()
    _check_var(x, "x", jt)
    if x.ndim != 2:
        raise ValueError("per_token_group_quant_int8 requires 2-D input [tokens, hidden]")
    if _dtype_name(x.dtype) not in _FLOAT_DTYPES:
        raise ValueError("per_token_group_quant_int8 requires float16, bfloat16, or float32 input")
    if not _is_int(group_size) or group_size < 1:
        raise ValueError("per_token_group_quant_int8 requires group_size >= 1")
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    if hidden == 0 or hidden % group_size != 0:
        raise ValueError("per_token_group_quant_int8 requires positive hidden divisible by group_size")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("per_token_group_quant_int8 eps must be a positive float")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or not (_FP32_MIN_NORMAL * 127.0 <= eps_f <= _FP32_MAX):
        raise ValueError("per_token_group_quant_int8 requires normal positive float32 eps")

    num_groups = hidden // group_size
    if rows == 0:
        with _device_scope_like(x, prefer_reference=True), jt.flag_scope(amp_reg=0):
            return (
                jt.empty((0, hidden), dtype="int8").stop_grad(),
                jt.empty((0, num_groups), dtype="float32").stop_grad(),
            )

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel("nn.per_token_group_quant_int8.inference", x)
    if kernel is not None:
        out = kernel(x, group_size, eps=eps_f)
        if out is not None:
            return out

    x_np = _to_fp32_numpy(x).reshape(rows, num_groups, group_size)
    abs_x = np.abs(x_np)
    has_nan = np.any(np.isnan(abs_x), axis=-1)
    absmax = np.max(abs_x, axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        scales = (np.maximum(absmax, np.float32(eps_f)) / np.float32(127.0)).astype(np.float32)
        scales = np.where(has_nan, np.float32(np.nan), scales)
        scaled = x_np / scales[:, :, None]
        clipped = np.clip(scaled, np.float32(-128.0), np.float32(127.0))
        rounded = np.rint(clipped)
        q = np.where(np.isnan(rounded), np.int8(0), rounded.astype(np.int8)).reshape(rows, hidden)
    with _device_scope_like(x, prefer_reference=True), jt.flag_scope(amp_reg=0):
        return (
            jt.array(q, dtype="int8").stop_grad(),
            jt.array(scales, dtype="float32").stop_grad(),
        )


def _exact_gelu_f32_stable(gate_f32, jt):
    """Exact GELU in FP32 without 1 + erf(-x) cancellation on the negative tail."""
    g = gate_f32.float64()
    zero = jt.zeros_like(g).stop_grad()
    main_mask = (g >= -6.5).stop_grad()
    g_main = jt.where(main_mask, g, zero)
    val_main = 0.5 * g_main * (1.0 + jt.erf(g_main * _INV_SQRT2))
    tail_mask = (jt.logical_not(main_mask) & (g > -39.0)).stop_grad()
    g_tail = jt.where(tail_mask, g, jt.full_like(g, -6.5).stop_grad())
    inv_g2 = 1.0 / (g_tail * g_tail)
    asym = 1.0 + inv_g2 * (-1.0 + inv_g2 * (3.0 + inv_g2 * (-15.0 + inv_g2 * 105.0)))
    val_tail = (-_INV_SQRT_2PI) * asym * jt.exp(-0.5 * (g_tail * g_tail))
    val_neg = jt.where(tail_mask, val_tail, jt.where(g == g, zero, g))
    return jt.where(main_mask, val_main, val_neg).float32()


def gelu_and_mul(x, approximate="none"):
    """Gated GELU activation: ``gelu(x[..., :d], approximate) * x[..., d:]`` in FP32."""
    jt = _jt()
    _check_var(x, "x", jt)
    if x.ndim < 1 or int(x.shape[-1]) % 2 != 0:
        raise ValueError("gelu_and_mul requires tensor with even trailing dimension")
    if _dtype_name(x.dtype) not in _FLOAT_DTYPES:
        raise ValueError("gelu_and_mul requires float16, bfloat16, or float32 input")
    if approximate not in ("none", "tanh"):
        raise ValueError("gelu_and_mul approximate must be 'none' or 'tanh'")

    d = int(x.shape[-1]) // 2
    out_shape = tuple(int(s) for s in x.shape[:-1]) + (d,)
    needs_grad = (not jt.flags.no_grad) and bool(x.requires_grad)
    if 0 in out_shape:
        # Slice preserves autograd connectivity back to x on empty inputs.
        with _device_scope_like(x, prefer_reference=True), jt.flag_scope(amp_reg=0):
            out = (x[..., :d] * 0).cast(x.dtype)
            return out if needs_grad else out.stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel("nn.packed_gelu_and_mul.inference", x)
    if kernel is not None:
        out = kernel(x, approximate=approximate)
        if out is not None:
            return out

    with _device_scope_like(x, prefer_reference=True), jt.flag_scope(amp_reg=0):
        gate = x[..., :d].float32()
        up = x[..., d:].float32()
        if approximate == "none":
            act = _exact_gelu_f32_stable(gate, jt)
        else:
            zero = jt.zeros_like(gate).stop_grad()
            # For |gate| >= 20, tanh(sqrt(2/pi) * (x + 0.044715 * x^3)) saturates
            # to exact +-1 in FP32/FP64 with zero sech^2 derivative; routing those
            # gates around the cubic kernel prevents v^2 -> inf and 0 * inf = NaN
            # in CUDA tanh-GELU backward while preserving exact identity/zero/NaN.
            is_mid = (jt.isfinite(gate) & (gate > -20.0) & (gate < 20.0)).stop_grad()
            g_mid = jt.where(is_mid, gate, zero)
            act_mid = jt.nn.gelu(g_mid, approximate=approximate)
            act_sat = jt.where(gate <= -20.0, zero, gate)
            act = jt.where(is_mid, act_mid, act_sat)
        out = (act * up).cast(x.dtype)
        return out if needs_grad else out.stop_grad()


def apply_repetition_penalty(logits, seen_mask, penalties):
    """Apply per-row repetition penalties where ``seen_mask`` is True.

    Positive logits are divided by ``penalties`` and non-positive logits are
    multiplied by ``penalties`` (preserving exact division rather than
    reciprocal multiplication). Returns a new tensor with ``logits.dtype``.
    """
    jt = _jt()
    _check_var(logits, "logits", jt)
    _check_var(seen_mask, "seen_mask", jt)
    _check_var(penalties, "penalties", jt)
    if logits.ndim != 2:
        raise ValueError("apply_repetition_penalty requires 2-D logits [rows, vocab]")
    if _dtype_name(logits.dtype) not in _FLOAT_DTYPES:
        raise ValueError("apply_repetition_penalty requires float16, bfloat16, or float32 logits")
    if tuple(seen_mask.shape) != tuple(logits.shape):
        raise ValueError("apply_repetition_penalty seen_mask must match logits shape")
    if _dtype_name(seen_mask.dtype) not in _MASK_DTYPES:
        raise ValueError("apply_repetition_penalty seen_mask must be bool or integer")
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if penalties.ndim != 1 or int(penalties.shape[0]) != rows:
        raise ValueError("apply_repetition_penalty penalties must have shape [rows]")
    if _dtype_name(penalties.dtype) not in _FLOAT_DTYPES:
        raise ValueError("apply_repetition_penalty penalties must be float16, bfloat16, or float32")

    needs_grad = (not jt.flags.no_grad) and (bool(logits.requires_grad) or bool(penalties.requires_grad))
    if rows == 0 or vocab == 0:
        # Preserve autograd connectivity for empty shapes.
        with _device_scope_like(logits, prefer_reference=True), jt.flag_scope(amp_reg=0):
            out = (logits.float32() * penalties.float32().reshape((-1, 1)) * 0).cast(logits.dtype)
            return out if needs_grad else out.stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.apply_repetition_penalty.inference",
        logits,
        seen_mask,
        penalties,
    )
    if kernel is not None:
        out = kernel(logits, seen_mask, penalties)
        if out is not None:
            return out

    with _device_scope_like(logits, prefer_reference=True), jt.flag_scope(amp_reg=0):
        x32 = logits.float32()
        p32 = penalties.float32().reshape((-1, 1))
        seen_b = seen_mask.detach().bool()
        pos_mask = (x32 > 0.0).stop_grad()
        div_mask = (seen_b & pos_mask).stop_grad()
        mul_mask = (seen_b & jt.logical_not(pos_mask)).stop_grad()
        # Guard both division and multiplication unselected lanes so zero or
        # non-finite penalties on unused entries never contaminate autograd.
        ones = jt.ones_like(x32).stop_grad()
        safe_div_p = jt.where(div_mask, p32, ones)
        safe_mul_p = jt.where(mul_mask, p32, ones)
        divided = x32 / safe_div_p
        multiplied = x32 * safe_mul_p
        out32 = jt.where(div_mask, divided, jt.where(mul_mask, multiplied, x32))
        out = out32.cast(logits.dtype)
        return out if needs_grad else out.stop_grad()


__all__ = [
    "ragged_topk_indices",
    "vocab_parallel_embedding",
    "per_token_group_quant_int8",
    "gelu_and_mul",
    "apply_repetition_penalty",
]
