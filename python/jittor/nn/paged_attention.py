"""Attention over a paged key/value cache.

A serving stack keeps the keys and values of every in-flight request in fixed
size blocks and hands attention a table of block ids per request. Three cache
layouts are supported:

- ``"5d"``: ``[num_blocks, 2, block_size, num_kv_heads, head_dim]``
- ``"bhsd"``: ``[num_blocks, num_kv_heads, block_size, 2 * head_dim]``
- ``"bshd"``: ``[num_blocks, block_size, num_kv_heads, 2 * head_dim]``

One attention function covers prefill, decode and chunked prefill across all
three layouts, routing to fused CUDA decode/prefill kernels when available and
falling back to batched or per-request portable implementations otherwise.
"""

import math
import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like


_VALID_LAYOUTS = ("auto", "5d", "bhsd", "bshd")
_INDEX_DTYPES = ("int32", "int64")


def _validate_int_1d(var, name, expected_len=None, min_len=None):
    if not isinstance(var, jt.Var):
        raise TypeError("%s must be a jittor.Var" % name)
    if var.ndim != 1:
        raise ValueError("%s must be 1D, got shape %r" % (name, tuple(int(s) for s in var.shape)))
    if _dtype_name(var.dtype) not in _INDEX_DTYPES:
        raise ValueError("%s must be int32 or int64, got %s" % (name, _dtype_name(var.dtype)))
    length = int(var.shape[0])
    if expected_len is not None and length != expected_len:
        raise ValueError("%s must have length %d, got %d" % (name, expected_len, length))
    if min_len is not None and length < min_len:
        raise ValueError("%s must have length >= %d, got %d" % (name, min_len, length))
    return length


def _validate_cu_seqlens_host(starts, total_tokens, num_lengths, table_rows):
    if len(starts) < 1:
        raise ValueError("cu_seqlens_q must have at least 1 element")
    if int(starts[0]) != 0 or int(starts[-1]) != total_tokens:
        raise ValueError(
            "cu_seqlens_q must start at 0 and end at total_tokens (%d), got [%s .. %s]"
            % (total_tokens, starts[0], starts[-1])
        )
    reqs = len(starts) - 1
    for i in range(reqs):
        if int(starts[i + 1]) < int(starts[i]):
            raise ValueError("cu_seqlens_q must be non-decreasing")
    if num_lengths < reqs:
        raise ValueError("seq_lens length (%d) is smaller than request count (%d)" % (num_lengths, reqs))
    if table_rows < reqs:
        raise ValueError("block_table rows (%d) is smaller than request count (%d)" % (table_rows, reqs))
    return reqs


def _masked_weighted_v(weights, values, allow):
    """Compute ``weights @ values`` masking disallowed ``(q, k)`` values before multiplication.

    Prevents ``0 * NaN`` from masked future or invalid-block ``values`` entries
    while chunking over the query axis to keep temporary memory bounded.
    """
    # weights: [..., span_q, span_k], values: [..., span_k, head_dim], allow: [..., span_q, span_k]
    span_q = int(weights.shape[-2])
    zero = jt.zeros((1,) * (values.ndim + 1), dtype="float32").stop_grad()
    v_exp = values.unsqueeze(-3)  # [..., 1, span_k, head_dim]
    q_chunk = 32
    parts = []
    for qb0 in range(0, span_q, q_chunk):
        qb1 = min(span_q, qb0 + q_chunk)
        w_sub = weights[..., qb0:qb1, :].unsqueeze(-1)
        a_sub = allow[..., qb0:qb1, :].unsqueeze(-1)
        v_safe = jt.where(a_sub, v_exp, zero)
        parts.append((w_sub * v_safe).sum(dim=-2))
    return parts[0] if len(parts) == 1 else jt.concat(parts, dim=-2)


def _masked_qk_scores(queries, keys, allow, scale):
    """Compute ``(queries @ keys^T) * scale`` masking disallowed ``(q, k)`` keys before multiply.

    Prevents ``0 * NaN`` / ``0 * Inf`` from causal-masked future or invalid-block
    keys from poisoning ``dQ`` during portable autograd while chunking over the
    query axis to keep temporary memory bounded.
    """
    span_q = int(queries.shape[-2])
    zero = jt.zeros((1,) * (keys.ndim + 1), dtype="float32").stop_grad()
    k_exp = keys.unsqueeze(-3)  # [..., 1, span_k, head_dim]
    q_chunk = 32
    parts = []
    for qb0 in range(0, span_q, q_chunk):
        qb1 = min(span_q, qb0 + q_chunk)
        q_sub = queries[..., qb0:qb1, :].unsqueeze(-2)
        a_sub = allow[..., qb0:qb1, :].unsqueeze(-1)
        k_safe = jt.where(a_sub, k_exp, zero)
        parts.append((q_sub * k_safe).sum(dim=-1) * scale)
    return parts[0] if len(parts) == 1 else jt.concat(parts, dim=-2)


def _strict_int(v, name="metadata"):
    """Convert an exact integer scalar to Python int; reject bool and non-integral floats."""
    if isinstance(v, (bool, np.bool_)):
        raise TypeError("%s entries must be integers, not bool" % name)
    if isinstance(v, (int, np.integer)):
        return int(v)
    raise TypeError("%s entries must be integers, got %s (%r)" % (name, type(v).__name__, v))


def _host_lengths(value, name="lengths"):
    """Materialize a 1D integer tensor or host iterable into a validated list[int]."""
    if isinstance(value, jt.Var):
        _validate_int_1d(value, name)
        return [int(v) for v in value.numpy().tolist()]
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or not np.issubdtype(value.dtype, np.integer):
            raise ValueError("%s must be a 1D integer array" % name)
        return [int(v) for v in value.tolist()]
    return [_strict_int(v, name) for v in value]


def _resolve_kv_layout(kv_cache, layout, *, num_kv_heads=None,
                       num_heads=None, head_dim=None):
    """Resolve and validate ``(layout_name, num_blocks, block_size, num_kv_heads, head_dim)``."""
    if layout not in _VALID_LAYOUTS:
        raise ValueError(
            "layout must be one of %r, got %r" % (_VALID_LAYOUTS, layout)
        )
    shape = tuple(int(s) for s in kv_cache.shape)
    ndim = len(shape)
    if ndim == 5:
        if layout not in ("auto", "5d"):
            raise ValueError(
                "5D kv_cache is incompatible with layout=%r" % (layout,)
            )
        num_blocks, kv_pair, block_size, kv_heads, dim = shape
        if kv_pair != 2 or block_size <= 0 or kv_heads <= 0 or dim <= 0:
            raise ValueError("Invalid 5D kv_cache shape %r" % (shape,))
        if num_kv_heads is not None and kv_heads != num_kv_heads:
            raise ValueError(
                "kv_cache num_kv_heads (%d) does not match input (%d)"
                % (kv_heads, num_kv_heads)
            )
        if head_dim is not None and dim != head_dim:
            raise ValueError(
                "kv_cache head_dim (%d) does not match input (%d)"
                % (dim, head_dim)
            )
        if num_heads is not None and (num_heads <= 0 or num_heads % kv_heads != 0):
            raise ValueError(
                "num_heads (%d) must be a positive multiple of num_kv_heads (%d)"
                % (num_heads, kv_heads)
            )
        return ("5d", num_blocks, block_size, kv_heads, dim)
    if ndim == 4:
        if layout == "5d":
            raise ValueError("4D kv_cache is incompatible with layout='5d'")
        num_blocks, d1, d2, width = shape
        if d1 <= 0 or d2 <= 0 or width <= 0 or (width % 2) != 0:
            raise ValueError("Invalid 4D kv_cache shape %r" % (shape,))
        dim = width // 2
        if head_dim is not None and dim != head_dim:
            raise ValueError(
                "kv_cache head_dim (%d) does not match input (%d)"
                % (dim, head_dim)
            )
        if layout == "auto":
            if num_kv_heads is not None:
                can_bhsd = (d1 == num_kv_heads)
                can_bshd = (d2 == num_kv_heads)
            elif num_heads is not None:
                if num_heads <= 0:
                    raise ValueError("num_heads must be positive, got %d" % num_heads)
                can_bhsd = (num_heads % d1 == 0)
                can_bshd = (num_heads % d2 == 0)
            else:
                raise ValueError(
                    "Cannot infer 4D kv_cache layout without num_kv_heads or num_heads; "
                    "pass explicit layout='bhsd' or 'bshd'"
                )
            if can_bhsd and can_bshd:
                raise ValueError(
                    "Ambiguous 4D kv_cache layout for shape %r; pass explicit "
                    "layout='bhsd' or 'bshd'" % (shape,)
                )
            if can_bhsd:
                resolved = "bhsd"
            elif can_bshd:
                resolved = "bshd"
            else:
                raise ValueError(
                    "Cannot infer 4D kv_cache layout from shape %r" % (shape,)
                )
        else:
            resolved = layout
        if resolved == "bhsd":
            kv_heads, block_size = d1, d2
        else:
            block_size, kv_heads = d1, d2
        if num_kv_heads is not None and kv_heads != num_kv_heads:
            raise ValueError(
                "kv_cache num_kv_heads (%d) does not match input (%d)"
                % (kv_heads, num_kv_heads)
            )
        if num_heads is not None and (num_heads <= 0 or num_heads % kv_heads != 0):
            raise ValueError(
                "num_heads (%d) must be a positive multiple of num_kv_heads (%d)"
                % (num_heads, kv_heads)
            )
        return (resolved, num_blocks, block_size, kv_heads, dim)
    raise ValueError(
        "kv_cache must be 4D or 5D, got %dD shape %r" % (ndim, shape)
    )


def reshape_and_cache(key, value, kv_cache, slot_mapping, slots=None, layout="auto"):
    """Write this step's key/value into a paged KV cache.

    Supports 5D ``[num_blocks, 2, block_size, num_kv_heads, head_dim]`` as well
    as 4D interleaved ``"bhsd"`` (``[num_blocks, num_kv_heads, block_size,
    2 * head_dim]``) and ``"bshd"`` (``[num_blocks, block_size, num_kv_heads,
    2 * head_dim]``) layouts. Negative or out-of-range slots in
    ``slot_mapping`` are ignored. ``slots`` may carry a matching host sequence;
    in eager mode tensor-vs-host agreement is validated via host readback, while
    under ``keep_graph=2`` a ``jt.Var`` ``slot_mapping`` is authoritative across
    all backends (CUDA, ACL, and portable) and host hints are discarded.
    """
    from jittor.backends.cuda.kernels.nn.kv_cache_cuda import _reshape_and_cache_cuda
    from jittor.backends.acl.kernels.kv_cache import _reshape_and_cache_acl

    key_shape = tuple(int(s) for s in key.shape)
    value_shape = tuple(int(s) for s in value.shape)
    if len(key_shape) != 3 or value_shape != key_shape:
        raise ValueError(
            "key and value must have matching 3D shape [tokens, kv_heads, head_dim], "
            "got %r and %r" % (key_shape, value_shape)
        )
    num_tokens, num_kv_heads, head_dim = key_shape
    resolved, num_blocks, block_size, _kh, _dim = _resolve_kv_layout(
        kv_cache, layout, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    if (not jt.flags.no_grad) and bool(kv_cache.requires_grad):
        raise RuntimeError(
            "reshape_and_cache does not support a trainable kv_cache outside jt.no_grad()"
        )
    keep_graph_mode = int(getattr(jt.flags, "keep_graph", 0))
    if slots is not None:
        slots = _host_lengths(slots, "slots")
        if len(slots) != num_tokens:
            raise ValueError("slots length (%d) must match num_tokens (%d)" % (len(slots), num_tokens))
    if slot_mapping is not None:
        if isinstance(slot_mapping, jt.Var):
            _validate_int_1d(slot_mapping, "slot_mapping", expected_len=num_tokens)
            if slots is not None and keep_graph_mode != 2:
                if _host_lengths(slot_mapping, "slot_mapping") != slots:
                    raise ValueError("slot_mapping tensor and slots disagree")
        else:
            sm_list = _host_lengths(slot_mapping, "slot_mapping")
            if len(sm_list) != num_tokens:
                raise ValueError("slot_mapping length (%d) must match num_tokens (%d)" % (len(sm_list), num_tokens))
            if slots is None:
                slots = sm_list
            elif sm_list != slots:
                raise ValueError("slot_mapping and slots disagree")
    elif slots is None:
        raise ValueError("either slot_mapping or slots must be provided")
    if num_tokens == 0 or num_blocks == 0:
        return kv_cache

    cache_trainable = bool(kv_cache.requires_grad)
    if isinstance(slot_mapping, jt.Var):
        if resolved == "5d":
            if _reshape_and_cache_cuda(key, value, kv_cache, slot_mapping) is not None:
                if cache_trainable and kv_cache.is_stop_grad():
                    kv_cache.start_grad()
                return kv_cache
            acl_slots = None if keep_graph_mode == 2 else slots
            if _reshape_and_cache_acl(
                    key, value, kv_cache, slot_mapping, slots=acl_slots) is not None:
                if cache_trainable and kv_cache.is_stop_grad():
                    kv_cache.start_grad()
                return kv_cache
        else:
            if _reshape_and_cache_cuda(
                    key, value, kv_cache, slot_mapping, resolved) is not None:
                if cache_trainable and kv_cache.is_stop_grad():
                    kv_cache.start_grad()
                return kv_cache

    slot_capacity = num_blocks * block_size
    if slots is None or (keep_graph_mode == 2 and isinstance(slot_mapping, jt.Var)):
        slots = _host_lengths(slot_mapping, "slot_mapping")
    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0), jt.no_grad():
        # Snapshot inputs before mutating kv_cache so slot swaps within the
        # same cache storage cannot overwrite unread source slots.
        key_src = key.detach().clone()
        val_src = value.detach().clone()
        key_src.sync(False, False)
        val_src.sync(False, False)
        for token in range(num_tokens):
            slot = int(slots[token])
            if slot < 0 or slot >= slot_capacity:
                continue
            block, offset = slot // block_size, slot % block_size
            if resolved == "5d":
                kv_cache[block, 0, offset] = key_src[token]
                kv_cache[block, 1, offset] = val_src[token]
            elif resolved == "bhsd":
                kv_cache[block, :, offset, :head_dim] = key_src[token]
                kv_cache[block, :, offset, head_dim:] = val_src[token]
            else:
                kv_cache[block, offset, :, :head_dim] = key_src[token]
                kv_cache[block, offset, :, head_dim:] = val_src[token]
    if cache_trainable and not kv_cache.requires_grad:
        kv_cache.start_grad()
    return kv_cache


def _extract_batched_kv(cache, resolved, requests, used, block_size,
                        num_kv_heads, head_dim, span_k):
    """Extract ``(keys, values)`` of shape ``[requests, span_k, num_kv_heads, head_dim]``."""
    if resolved == "5d":
        cache = cache.reshape(
            (requests, used, 2, block_size, num_kv_heads, head_dim)
        )
        keys, values = _split_cache_kv(cache, 2)
        keys = _slice_dim(
            keys.reshape((requests, used * block_size, num_kv_heads, head_dim)),
            1, 0, span_k,
        )
        values = _slice_dim(
            values.reshape((requests, used * block_size, num_kv_heads, head_dim)),
            1, 0, span_k,
        )
        return keys, values
    if resolved == "bhsd":
        cache = cache.reshape(
            (requests, used, num_kv_heads, block_size, 2 * head_dim)
        ).transpose(2, 3)
    else:
        cache = cache.reshape(
            (requests, used, block_size, num_kv_heads, 2 * head_dim)
        )
    flat = cache.reshape((requests, used * block_size, num_kv_heads, 2 * head_dim))
    flat = flat[:, :span_k, :, :]
    return flat[:, :, :, :head_dim], flat[:, :, :, head_dim:]


def _extract_single_kv(cache, resolved, block_size, num_kv_heads, head_dim, span_k):
    """Extract ``(keys, values)`` of shape ``[span_k, num_kv_heads, head_dim]``."""
    if resolved == "5d":
        keys, values = _split_cache_kv(cache, 1)
        keys = _slice_dim(
            keys.reshape((-1, num_kv_heads, head_dim)), 0, 0, span_k
        )
        values = _slice_dim(
            values.reshape((-1, num_kv_heads, head_dim)), 0, 0, span_k
        )
        return keys, values
    if resolved == "bhsd":
        cache = cache.transpose(1, 2)
    flat = cache.reshape((-1, num_kv_heads, 2 * head_dim))[:span_k]
    return flat[:, :, :head_dim], flat[:, :, head_dim:]


def _acl_enabled():
    return bool(getattr(jt.flags, "use_acl", 0))


def paged_attention(query, kv_cache, cu_seqlens_q, seq_lens, block_table,
                    scale=None, causal=True, query_lengths=None,
                    key_lengths=None, layout="auto"):
    """Attention of packed queries against a paged KV cache.

    ``query`` is ``[total_tokens, num_heads, head_dim]``; ``kv_cache`` may use
    5D (``[num_blocks, 2, block_size, num_kv_heads, head_dim]``), 4D BHSD
    (``[num_blocks, num_kv_heads, block_size, 2 * head_dim]``), or 4D BSHD
    (``[num_blocks, block_size, num_kv_heads, 2 * head_dim]``) layout. Each
    request's keys live in the blocks named by its ``block_table`` row. A
    request's ``Lq`` query tokens are the LAST ``Lq`` positions of its
    ``Lk = seq_lens[i]`` keys (bottom-right causal alignment), so prefill
    (``Lq == Lk``), decode (``Lq == 1``) and chunked prefill (``Lq < Lk``) all
    read the same way.

    Passing ``cu_seqlens_q=None`` denotes pure single-token decode (one query
    token per request). ``query_lengths``/``key_lengths`` may carry host lists
    matching ``cu_seqlens_q``/``seq_lens``; in eager mode tensor-vs-host
    agreement is checked via host readback, while under ``keep_graph=2`` device
    ``cu_seqlens_q`` tensors are always forwarded directly to device-indexed
    kernels. Scores are accumulated in float32 and cast back to ``query.dtype``.
    """
    from jittor.backends.cuda.kernels.nn.kv_cache_cuda import (
        _paged_attention_decode_cuda,
        _paged_attention_prefill_cuda,
    )

    if query.ndim != 3:
        raise ValueError(
            "query must be 3D [total_tokens, num_heads, head_dim], got %r"
            % (tuple(int(s) for s in query.shape),)
        )
    total_tokens, num_heads, head_dim = (int(s) for s in query.shape)
    resolved, num_blocks, block_size, num_kv_heads, _dim = _resolve_kv_layout(
        kv_cache, layout, num_heads=num_heads, head_dim=head_dim
    )
    repeats = num_heads // num_kv_heads
    if scale is None:
        scale = head_dim ** -0.5
    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    causal = causal is not False and causal is not None
    out_dtype = query.dtype

    if not isinstance(block_table, jt.Var) or block_table.ndim != 2 or _dtype_name(block_table.dtype) not in _INDEX_DTYPES:
        raise ValueError("block_table must be a 2D int32/int64 tensor")
    table_rows, max_blocks = int(block_table.shape[0]), int(block_table.shape[1])

    keep_graph_mode = int(getattr(jt.flags, "keep_graph", 0))
    if key_lengths is not None:
        host_key_lengths = _host_lengths(key_lengths, "key_lengths")
        seq_len_count = len(host_key_lengths)
        if isinstance(seq_lens, jt.Var):
            _validate_int_1d(seq_lens, "seq_lens", expected_len=seq_len_count)
            if keep_graph_mode != 2 and _host_lengths(seq_lens, "seq_lens") != host_key_lengths:
                raise ValueError("seq_lens tensor and key_lengths disagree")
    else:
        host_key_lengths = None
        if isinstance(seq_lens, jt.Var):
            seq_len_count = _validate_int_1d(seq_lens, "seq_lens")
        else:
            host_key_lengths = _host_lengths(seq_lens, "seq_lens")
            seq_len_count = len(host_key_lengths)

    if query_lengths is not None:
        host_starts = _host_lengths(query_lengths, "query_lengths")
        _validate_cu_seqlens_host(host_starts, total_tokens, seq_len_count, table_rows)
        if isinstance(cu_seqlens_q, jt.Var):
            _validate_int_1d(cu_seqlens_q, "cu_seqlens_q", expected_len=len(host_starts))
            if keep_graph_mode != 2 and _host_lengths(cu_seqlens_q, "cu_seqlens_q") != host_starts:
                raise ValueError("cu_seqlens_q tensor and query_lengths disagree")
    elif cu_seqlens_q is None:
        host_starts = list(range(total_tokens + 1))
        if seq_len_count < total_tokens or table_rows < total_tokens:
            raise ValueError(
                "single-token decode requires seq_lens and block_table with >= %d rows" % total_tokens
            )
    else:
        host_starts = None
        if isinstance(cu_seqlens_q, jt.Var):
            cu_n = _validate_int_1d(cu_seqlens_q, "cu_seqlens_q", min_len=1)
            if seq_len_count < cu_n - 1 or table_rows < cu_n - 1:
                raise ValueError(
                    "seq_lens and block_table must have >= %d rows for cu_seqlens_q" % (cu_n - 1)
                )
            if total_tokens == 0 and keep_graph_mode != 2:
                host_starts = _host_lengths(cu_seqlens_q, "cu_seqlens_q")
                _validate_cu_seqlens_host(host_starts, total_tokens, seq_len_count, table_rows)
        else:
            host_starts = _host_lengths(cu_seqlens_q, "cu_seqlens_q")
            _validate_cu_seqlens_host(host_starts, total_tokens, seq_len_count, table_rows)

    if total_tokens == 0:
        with _device_scope_like(query, prefer_reference=True), jt.flag_scope(amp_reg=0):
            return jt.zeros((0, num_heads, head_dim), dtype=out_dtype)

    if causal:
        requests_hint = table_rows
        confirmed_decode = (cu_seqlens_q is None)
        if not confirmed_decode and host_starts is not None and not (
            keep_graph_mode == 2 and isinstance(cu_seqlens_q, jt.Var)
        ):
            confirmed_decode = (
                len(host_starts) == requests_hint + 1
                and host_starts[0] == 0
                and all(host_starts[i + 1] - host_starts[i] == 1 for i in range(requests_hint))
            )

        if confirmed_decode:
            if resolved == "5d":
                decoded = _paged_attention_decode_cuda(
                    query, kv_cache, seq_lens, block_table, scale
                )
            else:
                decoded = _paged_attention_decode_cuda(
                    query, kv_cache, seq_lens, block_table, scale, resolved
                )
            if decoded is not None:
                return decoded
            if resolved == "5d":
                from jittor.backends.acl.kernels.kv_cache import _paged_attention_decode_acl
                acl_key_lengths = None if (keep_graph_mode == 2 and isinstance(seq_lens, jt.Var)) else host_key_lengths
                decoded = _paged_attention_decode_acl(
                    query, kv_cache, block_table, scale, key_lengths=acl_key_lengths
                )
                if decoded is not None:
                    return decoded
        elif (resolved == "5d" and query_lengths is None
              and total_tokens == requests_hint
              and isinstance(cu_seqlens_q, jt.Var)):
            # Preserve _paged_attention_decode_cuda entry point for 5D callers
            # passing cu_seqlens_q, forwarding cu_seqlens_q to the GPU prefill
            # kernel so ragged offsets stay exact. Eager calls validate
            # cu_seqlens_q via err_flag (host sync); keep_graph=2 skips host
            # sync and guards against OOB reads directly inside the kernel.
            decoded = _paged_attention_decode_cuda(
                query, kv_cache, seq_lens, block_table, scale, resolved, cu_seqlens_q
            )
            if decoded is not None:
                return decoded
        elif cu_seqlens_q is not None and isinstance(cu_seqlens_q, jt.Var):
            prefilled = _paged_attention_prefill_cuda(
                query, kv_cache, cu_seqlens_q, seq_lens, block_table, scale, resolved
            )
            if prefilled is not None:
                return prefilled

    lengths = (
        _host_lengths(seq_lens, "seq_lens")
        if (keep_graph_mode == 2 and isinstance(seq_lens, jt.Var))
        else (host_key_lengths if host_key_lengths is not None else _host_lengths(seq_lens, "seq_lens"))
    )
    starts = (
        _host_lengths(cu_seqlens_q, "cu_seqlens_q")
        if (keep_graph_mode == 2 and isinstance(cu_seqlens_q, jt.Var))
        else (host_starts if host_starts is not None else _host_lengths(cu_seqlens_q, "cu_seqlens_q"))
    )
    requests = _validate_cu_seqlens_host(starts, total_tokens, len(lengths), table_rows)
    max_cap = max_blocks * block_size
    allow_acl = (resolved == "5d")
    acl_on = allow_acl and _acl_enabled()

    if causal and allow_acl and not confirmed_decode and requests == total_tokens:
        if all(starts[i + 1] - starts[i] == 1 for i in range(requests)):
            from jittor.backends.acl.kernels.kv_cache import _paged_attention_decode_acl
            decoded = _paged_attention_decode_acl(
                query, kv_cache, block_table, scale, key_lengths=lengths
            )
            if decoded is not None:
                return decoded

    with _device_scope_like(query, prefer_reference=True), jt.flag_scope(
        amp_reg=jt.amp_flags.disabled
    ):
        q = query.float32()

        # Uniform batched path (zero host sync on block_table; device-side block guard).
        uniform = (
            requests > 1
            and num_blocks > 0
            and len({starts[i + 1] - starts[i] for i in range(requests)}) == 1
            and len(set(lengths[:requests])) == 1
            and (starts[1] - starts[0]) > 0
            and 0 < lengths[0] <= max_cap
            and (not causal or (starts[1] - starts[0]) <= lengths[0])
        )
        if uniform:
            span_q = starts[1] - starts[0]
            span_k = lengths[0]
            used = -(-span_k // block_size)
            rows = _gather_block_table(block_table, requests, used, allow_acl=allow_acl)
            if acl_on:
                safe_rows = rows
                valid_pos = None
            else:
                valid_blk = jt.logical_and(rows >= 0, rows < num_blocks)
                safe_rows = jt.where(valid_blk, rows, jt.zeros_like(rows))
                valid_pos = (
                    valid_blk.reshape((requests, used, 1))
                    .broadcast((requests, used, block_size))
                    .reshape((requests, used * block_size))[:, :span_k]
                )
            cache = _gather_cache_blocks(kv_cache, safe_rows.reshape(-1), allow_acl=allow_acl)
            keys, values = _extract_batched_kv(
                cache, resolved, requests, used, block_size, num_kv_heads, head_dim, span_k
            )
            keys, values = keys.float32(), values.float32()
            if valid_pos is not None:
                vp_mask = valid_pos.reshape((requests, span_k, 1, 1))
                keys = jt.where(vp_mask, keys, jt.zeros_like(keys))
                values = jt.where(vp_mask, values, jt.zeros_like(values))
            if repeats > 1:
                keys = _repeat_interleave_dim(keys, 2, repeats, allow_acl=allow_acl)
                values = _repeat_interleave_dim(values, 2, repeats, allow_acl=allow_acl)
            queries = _slice_dim(q, 0, 0, requests * span_q, allow_acl=allow_acl).reshape(
                (requests, span_q, num_heads, head_dim)
            ).transpose(1, 2)
            keys = keys.transpose(1, 2)
            values = values.transpose(1, 2)
            allow = None
            if valid_pos is None:
                if causal:
                    allow = (_causal_mask(span_q, span_k) == 0).reshape((1, 1, span_q, span_k))
            else:
                allow = valid_pos.reshape((requests, 1, 1, span_k))
                if causal:
                    allow = jt.logical_and(allow, _causal_mask(span_q, span_k) == 0)
                else:
                    allow = allow.broadcast((requests, 1, span_q, span_k))
            if allow is not None and not jt.flags.no_grad:
                scores = _masked_qk_scores(queries, keys, allow, scale)
            else:
                scores = jt.matmul(queries, keys.transpose(2, 3)) * scale
            if valid_pos is None:
                if causal:
                    scores = jt.where(allow, scores, jt.full_like(scores, -float("inf")))
                    weights = jt.nn.softmax(scores, dim=-1)
                    packed = _masked_weighted_v(weights, values, allow)
                else:
                    weights = jt.nn.softmax(scores, dim=-1)
                    packed = jt.matmul(weights, values)
            else:
                has_any = allow.cast("float32").sum(dim=-1, keepdims=True) > 0
                masked_scores = jt.where(allow, scores, jt.full_like(scores, -float("inf")))
                safe_scores = jt.where(has_any, masked_scores, jt.zeros_like(scores))
                weights = jt.nn.softmax(safe_scores, dim=-1)
                weights = jt.where(allow, weights, jt.zeros_like(weights))
                packed = _masked_weighted_v(weights, values, allow)
            return packed.transpose(1, 2).reshape(
                (requests * span_q, num_heads, head_dim)
            ).cast(out_dtype)

        outputs = []
        for i in range(requests):
            span_q = starts[i + 1] - starts[i]
            if span_q <= 0:
                continue
            raw_k = lengths[i]
            span_k = min(raw_k, max_cap)
            if span_k <= 0 or num_blocks == 0:
                outputs.append(jt.zeros((span_q, num_heads, head_dim), dtype=out_dtype))
                continue
            used = -(-span_k // block_size)
            blocks = _gather_block_table(block_table, 1, used, request=i, allow_acl=allow_acl)
            if acl_on:
                safe_blocks = blocks
                valid_pos = None
            else:
                valid_blk = jt.logical_and(blocks >= 0, blocks < num_blocks)
                safe_blocks = jt.where(valid_blk, blocks, jt.zeros_like(blocks))
                valid_pos = (
                    valid_blk.reshape((used, 1))
                    .broadcast((used, block_size))
                    .reshape((used * block_size,))[:span_k]
                )
            cache = _gather_cache_blocks(kv_cache, safe_blocks.reshape(-1), allow_acl=allow_acl)
            keys, values = _extract_single_kv(
                cache, resolved, block_size, num_kv_heads, head_dim, span_k
            )
            query_tokens = _slice_dim(q, 0, starts[i], span_q, allow_acl=allow_acl)
            if acl_on and raw_k == span_k:
                decoded = _decode_attention(query_tokens, keys, values, scale)
                if decoded is not None:
                    outputs.append(decoded.cast(out_dtype))
                    continue
            keys, values = keys.float32(), values.float32()
            if valid_pos is not None:
                # Zero invalid block keys and values before matmul so NaN in substituted
                # block 0 can never leak through 0 * NaN in forward or backward.
                vp_mask = valid_pos.reshape((span_k, 1, 1))
                keys = jt.where(vp_mask, keys, jt.zeros_like(keys))
                values = jt.where(vp_mask, values, jt.zeros_like(values))
            if repeats > 1:
                keys = _repeat_interleave_dim(keys, 1, repeats, allow_acl=allow_acl)
                values = _repeat_interleave_dim(values, 1, repeats, allow_acl=allow_acl)
            queries = query_tokens.transpose(0, 1)
            keys_h = keys.transpose(0, 1)
            allow = None
            if valid_pos is None:
                if causal:
                    offset = raw_k - span_q
                    rows_idx = jt.arange(span_q).reshape((1, span_q, 1))
                    cols_idx = jt.arange(span_k).reshape((1, 1, span_k))
                    allow = cols_idx <= (rows_idx + offset)
            else:
                valid_col = valid_pos.reshape((1, 1, span_k))
                if causal:
                    offset = raw_k - span_q
                    rows_idx = jt.arange(span_q).reshape((1, span_q, 1))
                    cols_idx = jt.arange(span_k).reshape((1, 1, span_k))
                    allow = jt.logical_and(valid_col, cols_idx <= (rows_idx + offset))
                else:
                    allow = valid_col.broadcast((1, span_q, span_k))
            if allow is not None and not jt.flags.no_grad:
                scores = _masked_qk_scores(queries, keys_h, allow, scale)
            else:
                scores = jt.matmul(queries, keys_h.transpose(1, 2)) * scale
            if allow is not None:
                has_any = allow.cast("float32").sum(dim=-1, keepdims=True) > 0
                masked_scores = jt.where(allow, scores, jt.full_like(scores, -float("inf")))
                safe_scores = jt.where(has_any, masked_scores, jt.zeros_like(scores))
                weights = jt.nn.softmax(safe_scores, dim=-1)
                weights = jt.where(allow, weights, jt.zeros_like(weights))
            else:
                weights = jt.nn.softmax(scores, dim=-1)
            values_h = values.transpose(0, 1)
            if allow is not None:
                packed = _masked_weighted_v(weights, values_h, allow)
            else:
                packed = jt.matmul(weights, values_h)
            outputs.append(packed.transpose(0, 1).cast(out_dtype))
        if not outputs:
            return jt.zeros((0, num_heads, head_dim), dtype=out_dtype)
        if len(outputs) == 1:
            return outputs[0]
        return jt.concat(outputs, dim=0)


def paged_attention_with_kv_update(query, key, value, kv_cache, block_table,
                                   seq_lens, slot_mapping, scale=None,
                                   layout="auto", num_segments=8):
    """Append single-token ``(key, value)`` into ``kv_cache`` and run paged decode attention.

    Strictly equivalent to ``reshape_and_cache(key, value, kv_cache, slot_mapping,
    layout=layout)`` followed by single-token causal ``paged_attention(query,
    kv_cache, None, seq_lens, block_table, scale=scale, causal=True,
    layout=layout)``, including when requests share physical blocks. On CUDA the
    vectorized scatter and GQA split-K / 8-warp decode run stream-ordered with
    zero host synchronization.
    """
    from jittor.backends.cuda.kernels.nn.kv_cache_cuda import (
        _paged_attention_with_kv_update_cuda,
    )

    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("query, key, and value must be 3D tensors")
    requests, num_heads, head_dim = (int(s) for s in query.shape)
    if tuple(int(s) for s in key.shape) != tuple(int(s) for s in value.shape):
        raise ValueError("key and value must have identical shapes")
    if int(key.shape[0]) != requests or int(key.shape[2]) != head_dim:
        raise ValueError(
            "key shape %r is incompatible with query shape %r"
            % (tuple(int(s) for s in key.shape), (requests, num_heads, head_dim))
        )
    num_kv_heads = int(key.shape[1])
    resolved, _num_blocks, _block_size, _kh, _dim = _resolve_kv_layout(
        kv_cache, layout, num_kv_heads=num_kv_heads, num_heads=num_heads, head_dim=head_dim
    )
    if (not jt.flags.no_grad) and bool(kv_cache.requires_grad):
        raise RuntimeError(
            "paged_attention_with_kv_update does not support a trainable kv_cache outside jt.no_grad()"
        )
    if scale is None:
        scale = head_dim ** -0.5
    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")

    # Validate all metadata upfront BEFORE any KV cache write.
    if not isinstance(block_table, jt.Var) or block_table.ndim != 2 or _dtype_name(block_table.dtype) not in _INDEX_DTYPES:
        raise ValueError("block_table must be a 2D int32/int64 tensor")
    if int(block_table.shape[0]) != requests:
        raise ValueError("block_table rows (%d) must match requests (%d)" % (int(block_table.shape[0]), requests))
    if isinstance(seq_lens, jt.Var):
        _validate_int_1d(seq_lens, "seq_lens", min_len=requests)
    else:
        seq_lens = _host_lengths(seq_lens, "seq_lens")
        if len(seq_lens) < requests:
            raise ValueError("seq_lens length must be >= requests (%d)" % requests)
    if isinstance(slot_mapping, jt.Var):
        _validate_int_1d(slot_mapping, "slot_mapping", expected_len=requests)
    else:
        slot_mapping = _host_lengths(slot_mapping, "slot_mapping")
        if len(slot_mapping) != requests:
            raise ValueError("slot_mapping length must match requests (%d)" % requests)

    if requests == 0:
        with _device_scope_like(query, prefer_reference=True), jt.flag_scope(amp_reg=0):
            return jt.zeros((0, num_heads, head_dim), dtype=query.dtype)

    fused = _paged_attention_with_kv_update_cuda(
        query, key, value, kv_cache, block_table, seq_lens, slot_mapping,
        scale, resolved, num_segments,
    )
    if fused is not None:
        return fused

    reshape_and_cache(key, value, kv_cache, slot_mapping, layout=resolved)
    return paged_attention(
        query, kv_cache, None, seq_lens, block_table,
        scale=scale, causal=True, layout=resolved,
    )


def _causal_mask(span_q, span_k):
    """1.0 where a query position may not see a key position.

    The queries are the last ``span_q`` of ``span_k`` keys, so query ``j`` sees
    keys up to ``j + span_k - span_q``.
    """
    offset = span_k - span_q
    rows = jt.arange(span_q).reshape(span_q, 1)
    cols = jt.arange(span_k).reshape(1, span_k)
    return (cols > (rows + offset)).float32()


def _gather_cache_blocks(kv_cache, block_ids, allow_acl=True):
    if allow_acl:
        from jittor.backends.acl.kernels.kv_cache import _gather_cache_blocks_acl

        selected = _gather_cache_blocks_acl(kv_cache, block_ids)
        if selected is not None:
            return selected
    return kv_cache[block_ids]


def _gather_block_table(block_table, request_count, block_count, request=None, allow_acl=True):
    if allow_acl:
        from jittor.backends.acl.kernels.kv_cache import _gather_block_table_acl

        selected = _gather_block_table_acl(
            block_table, request_count, block_count, request=request
        )
        if selected is not None:
            return selected
    if request is None:
        return block_table[:request_count, :block_count]
    return block_table[request, :block_count].reshape((1, block_count))


def _split_cache_kv(cache, dim):
    from jittor.backends.acl.kernels.kv_cache import _split_cache_kv_acl

    selected = _split_cache_kv_acl(cache, dim)
    if selected is not None:
        return selected
    key_slices = [slice(None)] * cache.ndim
    value_slices = list(key_slices)
    key_slices[dim] = 0
    value_slices[dim] = 1
    return cache[tuple(key_slices)], cache[tuple(value_slices)]


def _slice_dim(value, dim, start, length, allow_acl=True):
    if allow_acl:
        from jittor.backends.acl.kernels.kv_cache import _slice_dim_acl

        selected = _slice_dim_acl(value, dim, start, length)
        if selected is not None:
            return selected
    slices = [slice(None)] * value.ndim
    slices[dim] = slice(start, start + length)
    return value[tuple(slices)]


def _repeat_interleave_dim(value, dim, repeats, allow_acl=True):
    if allow_acl:
        from jittor.backends.acl.kernels.kv_cache import _repeat_interleave_dim_acl

        expanded = _repeat_interleave_dim_acl(value, dim, repeats)
        if expanded is not None:
            return expanded
    return value.repeat_interleave(repeats, dim=dim)


def _decode_attention(query, key, value, scale):
    from jittor.backends.acl.kernels.kv_cache import _decode_attention_acl

    return _decode_attention_acl(query, key, value, scale)



def merge_attn_states(
    prefix_output,
    prefix_lse,
    suffix_output,
    suffix_lse,
    *,
    return_lse=False,
    prefill_tokens_with_context=None,
):
    """Merge prefix and suffix attention states by log-sum-exp weighting.

    Combines partial attention outputs ``prefix_output`` and ``suffix_output``
    of shape ``[num_tokens, num_heads, head_size]`` (FP16, BF16, or FP32) using
    their FP32 log-sum-exp statistics ``prefix_lse`` and ``suffix_lse`` of
    shape ``[num_heads, num_tokens]``.

    Semantics match FlashAttention / split-KV attention merging:

    * Tokens with ``token_idx >= prefill_tokens_with_context`` copy
      ``suffix_output`` and ``suffix_lse`` unchanged.
    * ``+inf`` LSE sentinels (FlashAttention-2 empty-KV convention) are
      normalized to ``-inf`` before merging.
    * When both prefix and suffix are empty (``max_lse == -inf``), the merged
      output selects ``prefix_output`` and the merged LSE is ``-inf`` (rather
      than ``0/0 = NaN``).

    On CUDA inference, dispatches to a single fused kernel supporting arbitrary
    non-negative input strides (including padded head dimensions and transposed
    LSE views). Falls back to a differentiable portable implementation on CPU,
    non-CUDA backends, zero-sized inputs, or when gradients are enabled.
    """
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from jittor._core.var import device_scope_like
    from jittor._runtime.dispatch import try_dispatch
    from jittor.backends.cuda.kernels.nn import merge_attn_states_cuda as _merge_cuda  # noqa: F401

    tensors = (prefix_output, prefix_lse, suffix_output, suffix_lse)
    if not all(isinstance(t, jt.Var) for t in tensors):
        raise TypeError("merge_attn_states expects jittor.Var tensor arguments")
    po_shape = tuple(int(d) for d in prefix_output.shape)
    so_shape = tuple(int(d) for d in suffix_output.shape)
    if len(po_shape) != 3 or so_shape != po_shape:
        raise ValueError(
            "merge_attn_states outputs must share 3-D [tokens, heads, head_size] "
            "shape, got %r and %r" % (po_shape, so_shape)
        )
    tokens, heads, head_size = po_shape
    pl_shape = tuple(int(d) for d in prefix_lse.shape)
    sl_shape = tuple(int(d) for d in suffix_lse.shape)
    if pl_shape != (heads, tokens) or sl_shape != (heads, tokens):
        raise ValueError(
            "merge_attn_states LSE tensors must have shape (%d, %d), got %r and %r"
            % (heads, tokens, pl_shape, sl_shape)
        )
    out_dtype = _jittor_dtype_name(prefix_output.dtype)
    if out_dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError(
            "merge_attn_states supports float16, bfloat16, or float32 outputs, got %r"
            % (out_dtype,)
        )
    if _jittor_dtype_name(suffix_output.dtype) != out_dtype:
        raise ValueError(
            "merge_attn_states prefix_output and suffix_output dtypes must match, "
            "got %r and %r" % (out_dtype, _jittor_dtype_name(suffix_output.dtype))
        )
    if (_jittor_dtype_name(prefix_lse.dtype) != "float32"
            or _jittor_dtype_name(suffix_lse.dtype) != "float32"):
        raise ValueError(
            "merge_attn_states LSE tensors must have float32 dtype, got %r and %r"
            % (_jittor_dtype_name(prefix_lse.dtype), _jittor_dtype_name(suffix_lse.dtype))
        )
    if prefill_tokens_with_context is None:
        cutoff = tokens
    elif isinstance(prefill_tokens_with_context, bool) or not isinstance(prefill_tokens_with_context, int):
        raise TypeError("prefill_tokens_with_context must be an int or None")
    else:
        cutoff = max(0, min(tokens, prefill_tokens_with_context))

    backends = {int(t.placement_backend) for t in tensors if int(t.placement_backend) >= 0}
    if len(backends) > 1:
        raise ValueError("merge_attn_states tensors must reside on the same backend")
    dev_ids = {int(t.device_id) for t in tensors if int(t.device_id) >= 0}
    if len(dev_ids) > 1:
        raise ValueError("merge_attn_states tensors must reside on the same device")

    return_lse = bool(return_lse)
    fast = try_dispatch(
        "nn.merge_attn_states.inference",
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        return_lse=return_lse,
        prefill_tokens_with_context=cutoff,
    )
    if fast is not None:
        return fast

    amp_off = getattr(getattr(jt, "amp_flags", None), "disabled", 0)
    with jt.flag_scope(amp_reg=amp_off), device_scope_like(prefix_output, prefer_reference=True):
        if tokens == 0 or heads == 0:
            empty_out = (prefix_output.float32() + suffix_output.float32()).cast(out_dtype)
            if return_lse:
                empty_lse = prefix_lse + suffix_lse
                return empty_out, empty_lse
            return empty_out

        neg_inf = jt.full_like(prefix_lse, float("-inf"))
        nan_lse = jt.full_like(prefix_lse, float("nan"))
        zeros_lse = jt.zeros_like(prefix_lse)

        p_f32 = prefix_output.float32()
        s_f32 = suffix_output.float32()
        zeros_3d = jt.zeros_like(p_f32)

        if cutoff < tokens:
            tok_idx = jt.arange(tokens, dtype="int32")
            has_ctx_lse = (tok_idx < cutoff).reshape((1, tokens))
            has_ctx_3d = (tok_idx < cutoff).reshape((tokens, 1, 1))
            active_p_lse = jt.ternary(has_ctx_lse, prefix_lse, zeros_lse)
            active_s_lse = jt.ternary(has_ctx_lse, suffix_lse, zeros_lse)
            active_p_out = jt.ternary(has_ctx_3d, p_f32, zeros_3d)
            active_s_out = jt.ternary(has_ctx_3d, s_f32, zeros_3d)
        else:
            has_ctx_lse = None
            has_ctx_3d = None
            active_p_lse = prefix_lse
            active_s_lse = suffix_lse
            active_p_out = p_f32
            active_s_out = s_f32

        p_norm = jt.ternary(active_p_lse == float("inf"), neg_inf, active_p_lse)
        s_norm = jt.ternary(active_s_lse == float("inf"), neg_inf, active_s_lse)
        has_nan = jt.isnan(p_norm) | jt.isnan(s_norm)
        max_raw = jt.ternary(p_norm >= s_norm, p_norm, s_norm)
        max_lse = jt.ternary(has_nan, nan_lse, max_raw)
        not_nan = jt.logical_not(has_nan)
        both_empty = not_nan & (max_lse == float("-inf"))
        p_only_empty = not_nan & jt.logical_not(both_empty) & (p_norm == float("-inf"))
        s_only_empty = not_nan & jt.logical_not(both_empty) & (s_norm == float("-inf"))
        skip_merge = both_empty | p_only_empty | s_only_empty

        safe_max = jt.ternary(skip_merge, zeros_lse, max_lse)
        safe_p = jt.ternary(skip_merge, zeros_lse, p_norm)
        safe_s = jt.ternary(skip_merge, zeros_lse, s_norm)

        p_se = jt.exp(safe_p - safe_max)
        s_se = jt.exp(safe_s - safe_max)
        out_se = p_se + s_se

        p_scale = (p_se / out_se).transpose(0, 1).unsqueeze(-1)
        s_scale = (s_se / out_se).transpose(0, 1).unsqueeze(-1)
        both_empty_3d = both_empty.transpose(0, 1).unsqueeze(-1)
        p_only_empty_3d = p_only_empty.transpose(0, 1).unsqueeze(-1)
        s_only_empty_3d = s_only_empty.transpose(0, 1).unsqueeze(-1)
        skip_merge_3d = skip_merge.transpose(0, 1).unsqueeze(-1)
        safe_p_out = jt.ternary(skip_merge_3d, zeros_3d, active_p_out)
        safe_s_out = jt.ternary(skip_merge_3d, zeros_3d, active_s_out)
        merged_f32 = safe_p_out * p_scale + safe_s_out * s_scale
        selected_out = jt.ternary(
            both_empty_3d | s_only_empty_3d,
            active_p_out,
            jt.ternary(p_only_empty_3d, active_s_out, merged_f32),
        )
        merged_out = selected_out.cast(out_dtype)
        merged_lse = jt.ternary(
            both_empty,
            neg_inf,
            jt.ternary(
                p_only_empty,
                s_norm,
                jt.ternary(s_only_empty, p_norm, jt.log(out_se) + safe_max),
            ),
        )

        if has_ctx_3d is not None:
            merged_out = jt.ternary(has_ctx_3d, merged_out, suffix_output)
            merged_lse = jt.ternary(has_ctx_lse, merged_lse, suffix_lse)

        if return_lse:
            return merged_out, merged_lse
        return merged_out


__all__ = [
    "merge_attn_states",
    "paged_attention",
    "paged_attention_with_kv_update",
    "reshape_and_cache",
]
