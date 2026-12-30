"""Public ragged sequence and paged block-table metadata primitives.

Provides general-purpose integer indexing and metadata preparation ops with
portable CPU and native CUDA implementations:

- ``ragged_positions``: compute packed per-token positions and updated sequence
  lengths across a ragged batch mapped into state rows.
- ``ragged_gather_rows``: gather ragged token slices from a 2D state table into
  a packed 1D token buffer with optional lookahead token extraction.
- ``ragged_scatter_suffix``: build ragged suffix token indices and scatter
  optional first/draft suffix tokens into a packed 1D token buffer.
- ``paged_slot_mapping``: compute paged KV slot indices for a single block
  table with safe padding for tail and out-of-range positions.
- ``paged_block_metadata``: fused multi-group (1..8) block-table row gather
  and per-group paged slot mapping.
"""

from contextlib import nullcontext

import numpy as np

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import select_kernel

_INT_DTYPES = ("int32", "int64")
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)
_INT64_MAX = (1 << 63) - 1
_INT64_MIN = -(1 << 63)


def _check_int32_val(val, name):
    if not _INT32_MIN <= val <= _INT32_MAX:
        raise OverflowError("%s value %d overflows int32 destination" % (name, val))


def _output_storage_info(tensor):
    tokens = set()
    vkeys = set()
    spans = []
    queue = [tensor]
    seen = set()
    while queue:
        cur = queue.pop()
        if cur is None:
            continue
        vid = getattr(cur, "id", None)
        vptr = getattr(cur, "var_ptr", None)
        vkey = (int(vid) if vid is not None else -1, int(vptr) if vptr is not None else -1) if (vid is not None or vptr is not None) else ("py", id(cur))
        if vkey in seen:
            continue
        seen.add(vkey)
        vkeys.add(vkey)
        try:
            info = cur._saved_storage_version()
            if len(info) >= 2:
                tokens.add(int(info[1]))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
        if cur is tensor:
            ptr = int(getattr(cur, "_mem_ptr_now", 0) or 0)
            if ptr > 0:
                try:
                    numel = int(cur.numel())
                    nbytes = int(cur.nbytes)
                    if numel > 0 and nbytes > 0:
                        dsize = nbytes // numel
                        shape = tuple(int(s) for s in cur.shape)
                        strides = tuple(int(s) for s in cur._storage_strides())
                        if len(shape) == len(strides) and dsize > 0:
                            lo_d = sum((d - 1) * s * dsize for d, s in zip(shape, strides) if d > 1 and s < 0)
                            hi_d = sum((d - 1) * s * dsize for d, s in zip(shape, strides) if d > 1 and s > 0)
                            spans.append((ptr + lo_d, ptr + hi_d + dsize))
                        else:
                            spans.append((ptr, ptr + nbytes))
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
        base = getattr(cur, "_base", None)
        if base is not None:
            queue.append(base)
        for meth in ("_storage_view_base_object", "_view_base_object"):
            fn = getattr(cur, meth, None)
            if fn is not None:
                try:
                    cand = fn()
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    cand = None
                if cand is not None:
                    queue.append(cand)
        if not bool(getattr(cur, "is_finished", False)):
            try:
                if cur._producer_is_view():
                    inp0 = cur._input(0)
                    if inp0 is not None:
                        queue.append(inp0)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
    return tokens, vkeys, spans


def _check_disjoint_outputs(outputs):
    """Reject overlapping writable output buffers upfront before any mutation."""
    active = [o for o in outputs if o is not None]
    if len(active) <= 1:
        return
    prev_entries = []
    for o in active:
        toks, vkeys, spans = _output_storage_info(o)
        for p_toks, p_vkeys, p_spans in prev_entries:
            if spans and p_spans:
                for a0, a1 in spans:
                    for b0, b1 in p_spans:
                        if a0 < b1 and b0 < a1:
                            raise ValueError("writable output buffers must not overlap")
            elif (toks & p_toks) or (vkeys & p_vkeys):
                raise ValueError("writable output buffers must not overlap")
        prev_entries.append((toks, vkeys, spans))


def _jt():
    import jittor as jt
    return jt


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_int_var(value, name, jt):
    if not isinstance(value, jt.Var):
        raise TypeError("%s must be a jittor.Var" % name)
    if _dtype_name(value.dtype) not in _INT_DTYPES:
        raise ValueError(
            "%s must have int32 or int64 dtype, got %s"
            % (name, _dtype_name(value.dtype))
        )


def _maybe_load_cuda_kernels(jt):
    if jt.flags.use_cuda:
        import jittor.backends.cuda.kernels.nn.sequence_metadata_cuda  # noqa: F401


def _to_int64_numpy(var):
    return np.ascontiguousarray(var.detach().int64().numpy(), dtype=np.int64)


def _wrap_int64(val):
    """Wrap arbitrary Python integer to signed 64-bit two's-complement int."""
    masked = val & 0xFFFFFFFFFFFFFFFF
    return masked - 0x10000000000000000 if masked >= 0x8000000000000000 else masked


def _assign_int_buffer(target, arr_i64, dtype_str, jt, ref=None):
    np_dt = np.int32 if dtype_str == "int32" else np.int64
    scope_ref = target if target is not None else ref
    dev_ctx = (
        _device_scope_like(scope_ref, prefer_reference=True)
        if scope_ref is not None
        else nullcontext()
    )
    with dev_ctx, jt.flag_scope(amp_reg=0):
        updated = jt.array(np.ascontiguousarray(arr_i64, dtype=np_dt), dtype=dtype_str)
    if target is not None:
        target.assign(updated)
        return target.stop_grad()
    return updated.stop_grad()


def ragged_positions(
    request_indices,
    cu_query_lens,
    base_offsets,
    *,
    out_positions=None,
    out_seq_lens=None,
    max_tokens=None,
    max_requests=None,
):
    """Compute packed token positions and updated sequence lengths for a ragged batch.

    For each request ``r`` in ``[0, num_reqs)`` with state row
    ``s = request_indices[r]``, query span ``[cu_query_lens[r], cu_query_lens[r + 1])``,
    and prior length ``base = base_offsets[s]``:

    - ``positions[start + i] = base + i`` for ``0 <= i < end - start``
    - ``seq_lens[r] = base + max(end - start, 0)``
    - ``seq_lens[r] = 0`` for ``num_reqs <= r < max_requests``
    """
    jt = _jt()
    _check_int_var(request_indices, "request_indices", jt)
    _check_int_var(cu_query_lens, "cu_query_lens", jt)
    _check_int_var(base_offsets, "base_offsets", jt)
    if out_positions is not None:
        _check_int_var(out_positions, "out_positions", jt)
    if out_seq_lens is not None:
        _check_int_var(out_seq_lens, "out_seq_lens", jt)

    r_shape = tuple(int(s) for s in request_indices.shape)
    cu_shape = tuple(int(s) for s in cu_query_lens.shape)
    b_shape = tuple(int(s) for s in base_offsets.shape)
    if len(r_shape) != 1:
        raise ValueError("request_indices must be 1D, got %r" % (r_shape,))
    num_reqs = r_shape[0]
    if len(cu_shape) != 1 or cu_shape[0] != num_reqs + 1:
        raise ValueError(
            "cu_query_lens must be 1D [%d], got %r" % (num_reqs + 1, cu_shape)
        )
    if len(b_shape) != 1:
        raise ValueError("base_offsets must be 1D, got %r" % (b_shape,))
    num_states = b_shape[0]

    if out_positions is not None:
        if len(out_positions.shape) != 1:
            raise ValueError("out_positions must be 1D")
        pos_cap = int(out_positions.shape[0])
        if max_tokens is not None:
            if not _is_int(max_tokens) or max_tokens < 0 or max_tokens > pos_cap:
                raise ValueError("max_tokens must satisfy 0 <= max_tokens <= len(out_positions)")
            pos_cap = max_tokens
        pos_dtype = _dtype_name(out_positions.dtype)
    else:
        if max_tokens is None:
            pos_cap = int(cu_query_lens[-1].detach().item())
        elif not _is_int(max_tokens):
            raise TypeError("max_tokens must be a Python int or None")
        else:
            pos_cap = max_tokens
        if pos_cap < 0:
            raise ValueError("max_tokens must be non-negative, got %d" % pos_cap)
        pos_dtype = "int64"

    if out_seq_lens is not None:
        if len(out_seq_lens.shape) != 1:
            raise ValueError("out_seq_lens must be 1D")
        seq_cap = int(out_seq_lens.shape[0])
        if seq_cap < num_reqs:
            raise ValueError("out_seq_lens length must be >= num_reqs")
        if max_requests is not None:
            if not _is_int(max_requests) or max_requests < num_reqs or max_requests > seq_cap:
                raise ValueError("max_requests must satisfy num_reqs <= max_requests <= len(out_seq_lens)")
            seq_cap = max_requests
        seq_dtype = _dtype_name(out_seq_lens.dtype)
    else:
        if max_requests is None:
            seq_cap = num_reqs
        elif not _is_int(max_requests):
            raise TypeError("max_requests must be a Python int or None")
        else:
            seq_cap = max_requests
        if seq_cap < num_reqs:
            raise ValueError("max_requests must be >= num_reqs, got %d < %d" % (seq_cap, num_reqs))
        seq_dtype = (
            "int64"
            if (_dtype_name(base_offsets.dtype) == "int64" or _dtype_name(cu_query_lens.dtype) == "int64")
            else "int32"
        )

    _check_disjoint_outputs((out_positions, out_seq_lens))

    with _device_scope_like(request_indices, prefer_reference=True), jt.flag_scope(amp_reg=0):
        pos_buf = out_positions if out_positions is not None else jt.zeros((pos_cap,), dtype=pos_dtype)
        seq_buf = out_seq_lens if out_seq_lens is not None else jt.zeros((seq_cap,), dtype=seq_dtype)

    if num_reqs == 0 and seq_cap == 0:
        return pos_buf.stop_grad(), seq_buf.stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.ragged_positions_cuda",
        request_indices,
        cu_query_lens,
        base_offsets,
        pos_buf,
        seq_buf,
    )
    if kernel is not None:
        res = kernel(
            request_indices,
            cu_query_lens,
            base_offsets,
            pos_buf,
            seq_buf,
            pos_cap=pos_cap,
            seq_cap=seq_cap,
        )
        if res is not None:
            return res

    req_np = _to_int64_numpy(request_indices)
    cu_np = _to_int64_numpy(cu_query_lens)
    base_np = _to_int64_numpy(base_offsets)
    pos_arr = _to_int64_numpy(pos_buf).copy()
    seq_arr = _to_int64_numpy(seq_buf).copy()

    for r in range(num_reqs):
        state = int(req_np[r])
        base = int(base_np[state]) if 0 <= state < num_states else 0
        start = int(cu_np[r])
        end = int(cu_np[r + 1])
        q_len = end - start if end > start else 0
        seq_val_py = base + q_len
        if seq_dtype == "int32":
            _check_int32_val(seq_val_py, "seq_lens")
        seq_arr[r] = _wrap_int64(seq_val_py)
        if end > start:
            lo = max(start, 0)
            hi = min(end, pos_cap)
            if lo < hi:
                if pos_dtype == "int32":
                    _check_int32_val(base + (lo - start), "positions")
                    _check_int32_val(base + (hi - 1 - start), "positions")
                base_u = np.uint64(base & 0xFFFFFFFFFFFFFFFF)
                start_u = np.uint64(start & 0xFFFFFFFFFFFFFFFF)
                idxs_u = np.arange(lo, hi, dtype=np.uint64)
                pos_arr[lo:hi] = (base_u + (idxs_u - start_u)).view(np.int64)
    if num_reqs < seq_cap:
        seq_arr[num_reqs:seq_cap] = 0

    return (
        _assign_int_buffer(out_positions, pos_arr, pos_dtype, jt, ref=request_indices),
        _assign_int_buffer(out_seq_lens, seq_arr, seq_dtype, jt, ref=request_indices),
    )


def ragged_gather_rows(
    request_indices,
    cu_query_lens,
    source_table,
    row_limits,
    base_offsets,
    *,
    out_tokens=None,
    out_lookahead=None,
    max_tokens=None,
    num_lookahead=0,
):
    """Gather ragged slices from ``source_table`` into a packed 1D token buffer.

    Optionally extracts ``num_lookahead`` trailing tokens per active state row
    into ``out_lookahead`` of shape ``[num_lookahead, num_states]`` (0-padded
    past ``row_limits[state]``).
    """
    jt = _jt()
    _check_int_var(request_indices, "request_indices", jt)
    _check_int_var(cu_query_lens, "cu_query_lens", jt)
    _check_int_var(source_table, "source_table", jt)
    _check_int_var(row_limits, "row_limits", jt)
    _check_int_var(base_offsets, "base_offsets", jt)
    if out_tokens is not None:
        _check_int_var(out_tokens, "out_tokens", jt)
    if out_lookahead is not None:
        _check_int_var(out_lookahead, "out_lookahead", jt)

    r_shape = tuple(int(s) for s in request_indices.shape)
    cu_shape = tuple(int(s) for s in cu_query_lens.shape)
    s_shape = tuple(int(s) for s in source_table.shape)
    l_shape = tuple(int(s) for s in row_limits.shape)
    b_shape = tuple(int(s) for s in base_offsets.shape)
    if len(r_shape) != 1:
        raise ValueError("request_indices must be 1D, got %r" % (r_shape,))
    num_reqs = r_shape[0]
    if len(cu_shape) != 1 or cu_shape[0] != num_reqs + 1:
        raise ValueError(
            "cu_query_lens must be 1D [%d], got %r" % (num_reqs + 1, cu_shape)
        )
    if len(s_shape) != 2:
        raise ValueError("source_table must be 2D [num_states, max_seq_len], got %r" % (s_shape,))
    num_states, max_seq_len = s_shape
    if len(l_shape) != 1 or l_shape[0] != num_states:
        raise ValueError("row_limits must be 1D [%d], got %r" % (num_states, l_shape))
    if len(b_shape) != 1 or b_shape[0] != num_states:
        raise ValueError("base_offsets must be 1D [%d], got %r" % (num_states, b_shape))

    src_dtype = _dtype_name(source_table.dtype)
    if out_tokens is not None:
        if len(out_tokens.shape) != 1:
            raise ValueError("out_tokens must be 1D")
        tok_cap = int(out_tokens.shape[0])
        if max_tokens is not None:
            if not _is_int(max_tokens) or max_tokens < 0 or max_tokens > tok_cap:
                raise ValueError("max_tokens must satisfy 0 <= max_tokens <= len(out_tokens)")
            tok_cap = max_tokens
        tok_dtype = _dtype_name(out_tokens.dtype)
    else:
        if max_tokens is None:
            tok_cap = int(cu_query_lens[-1].detach().item())
        elif not _is_int(max_tokens):
            raise TypeError("max_tokens must be a Python int or None")
        else:
            tok_cap = max_tokens
        if tok_cap < 0:
            raise ValueError("max_tokens must be non-negative, got %d" % tok_cap)
        tok_dtype = src_dtype

    if out_lookahead is not None:
        la_shape = tuple(int(s) for s in out_lookahead.shape)
        if len(la_shape) != 2 or la_shape[1] != num_states:
            raise ValueError(
                "out_lookahead must be 2D [num_lookahead, %d], got %r"
                % (num_states, la_shape)
            )
        la_count = la_shape[0]
        la_dtype = _dtype_name(out_lookahead.dtype)
    else:
        if not _is_int(num_lookahead) or num_lookahead < 0:
            raise ValueError("num_lookahead must be a non-negative int")
        la_count = num_lookahead
        la_dtype = tok_dtype

    _check_disjoint_outputs((out_tokens, out_lookahead))

    with _device_scope_like(source_table, prefer_reference=True), jt.flag_scope(amp_reg=0):
        tok_buf = out_tokens if out_tokens is not None else jt.zeros((tok_cap,), dtype=tok_dtype)
        la_buf = (
            out_lookahead
            if out_lookahead is not None
            else (jt.zeros((la_count, num_states), dtype=la_dtype) if la_count > 0 else None)
        )

    if num_reqs == 0:
        if out_lookahead is not None or la_count > 0:
            return tok_buf.stop_grad(), la_buf.stop_grad()
        return tok_buf.stop_grad()

    _maybe_load_cuda_kernels(jt)
    dispatch_tensors = (
        (request_indices, cu_query_lens, source_table, row_limits, base_offsets, tok_buf, la_buf)
        if la_buf is not None
        else (request_indices, cu_query_lens, source_table, row_limits, base_offsets, tok_buf)
    )
    kernel = select_kernel("nn.ragged_gather_rows_cuda", *dispatch_tensors)
    if kernel is not None:
        res = kernel(
            request_indices,
            cu_query_lens,
            source_table,
            row_limits,
            base_offsets,
            tok_buf,
            la_buf,
            tok_cap=tok_cap,
        )
        if res is not None:
            if out_lookahead is not None or la_count > 0:
                return res
            return res[0]

    req_np = _to_int64_numpy(request_indices)
    cu_np = _to_int64_numpy(cu_query_lens)
    src_np = _to_int64_numpy(source_table)
    lim_np = _to_int64_numpy(row_limits)
    base_np = _to_int64_numpy(base_offsets)
    tok_arr = _to_int64_numpy(tok_buf).copy()
    la_arr = _to_int64_numpy(la_buf).copy() if la_buf is not None else None

    for r in range(num_reqs):
        state = int(req_np[r])
        if state < 0 or state >= num_states:
            continue
        limit = int(lim_np[state])
        base = int(base_np[state])
        if base < 0 or base >= limit:
            continue
        start = int(cu_np[r])
        end = int(cu_np[r + 1])
        q_len = end - start if end > start else 0
        eff_limit = min(limit, max_seq_len)
        if end > start and base < eff_limit:
            lo = max(start, 0)
            hi = min(end, tok_cap)
            if lo < hi:
                avail = eff_limit - base
                lo_off = lo - start
                if lo_off < avail:
                    eff_hi = lo + min(hi - lo, avail - lo_off)
                    for dst_idx in range(lo, eff_hi):
                        val = int(src_np[state, base + (dst_idx - start)])
                        if tok_dtype == "int32" and src_dtype == "int64":
                            _check_int32_val(val, "out_tokens")
                        tok_arr[dst_idx] = val
        if la_arr is not None:
            for la in range(la_count):
                pos = base + q_len + la
                val = int(src_np[state, pos]) if 0 <= pos < eff_limit else 0
                if la_dtype == "int32" and src_dtype == "int64":
                    _check_int32_val(val, "out_lookahead")
                la_arr[la, state] = val

    tok_res = _assign_int_buffer(out_tokens, tok_arr, tok_dtype, jt, ref=source_table)
    if out_lookahead is not None or la_count > 0:
        la_res = _assign_int_buffer(out_lookahead, la_arr, la_dtype, jt, ref=source_table)
        return tok_res, la_res
    return tok_res


def ragged_scatter_suffix(
    request_indices,
    cu_query_lens,
    cu_suffix_lens,
    seq_lens,
    threshold_lens,
    first_values,
    suffix_table,
    *,
    out_tokens=None,
    out_suffix_indices=None,
    num_suffix_tokens=None,
    include_first=True,
):
    """Compute ragged suffix token positions and scatter suffix tokens into ``out_tokens``.

    For each request ``r`` with state ``s = request_indices[r]``, suffix count
    ``c = cu_suffix_lens[r + 1] - cu_suffix_lens[r]``, and query end
    ``q_end = cu_query_lens[r + 1]``:

    - Writes ``out_suffix_indices[cu_suffix_lens[r] + i] = (q_end - c) + i``.
    - When ``seq_lens[r] > threshold_lens[s]`` and ``c > 0``:
      - If ``include_first``, writes ``first_values[s]`` to ``out_tokens[q_end - c]``.
      - Writes ``c - int(include_first)`` values from ``suffix_table[s, :]`` to
        the trailing positions ending at ``q_end``.

    Returns ``(out_tokens, out_suffix_indices)``.
    """
    jt = _jt()
    _check_int_var(request_indices, "request_indices", jt)
    _check_int_var(cu_query_lens, "cu_query_lens", jt)
    _check_int_var(cu_suffix_lens, "cu_suffix_lens", jt)
    _check_int_var(seq_lens, "seq_lens", jt)
    _check_int_var(threshold_lens, "threshold_lens", jt)
    _check_int_var(first_values, "first_values", jt)
    _check_int_var(suffix_table, "suffix_table", jt)
    if out_tokens is not None:
        _check_int_var(out_tokens, "out_tokens", jt)
    if out_suffix_indices is not None:
        _check_int_var(out_suffix_indices, "out_suffix_indices", jt)
    if not isinstance(include_first, bool):
        raise TypeError("include_first must be a bool")

    r_shape = tuple(int(s) for s in request_indices.shape)
    cu_q_shape = tuple(int(s) for s in cu_query_lens.shape)
    cu_s_shape = tuple(int(s) for s in cu_suffix_lens.shape)
    sl_shape = tuple(int(s) for s in seq_lens.shape)
    th_shape = tuple(int(s) for s in threshold_lens.shape)
    fv_shape = tuple(int(s) for s in first_values.shape)
    st_shape = tuple(int(s) for s in suffix_table.shape)

    if len(r_shape) != 1:
        raise ValueError("request_indices must be 1D")
    num_reqs = r_shape[0]
    if len(cu_q_shape) != 1 or cu_q_shape[0] != num_reqs + 1:
        raise ValueError("cu_query_lens must be 1D [num_reqs + 1]")
    if len(cu_s_shape) != 1 or cu_s_shape[0] != num_reqs + 1:
        raise ValueError("cu_suffix_lens must be 1D [num_reqs + 1]")
    if len(sl_shape) != 1 or sl_shape[0] < num_reqs:
        raise ValueError("seq_lens must be 1D with length >= num_reqs")
    if len(th_shape) != 1:
        raise ValueError("threshold_lens must be 1D [num_states]")
    num_states = th_shape[0]
    if len(fv_shape) == 1:
        if fv_shape[0] != num_states:
            raise ValueError("first_values 1D length must match num_states")
        first_stride = 1
    elif len(fv_shape) == 2:
        if fv_shape[0] != num_states or fv_shape[1] < 1:
            raise ValueError("first_values 2D must have shape [num_states, >=1]")
        first_stride = fv_shape[1]
    else:
        raise ValueError("first_values must be 1D or 2D")
    if len(st_shape) != 2 or st_shape[0] != num_states:
        raise ValueError("suffix_table must be 2D [num_states, max_draft]")
    max_draft = st_shape[1]

    if out_tokens is not None:
        if len(out_tokens.shape) != 1:
            raise ValueError("out_tokens must be 1D")
        tok_cap = int(out_tokens.shape[0])
        tok_dtype = _dtype_name(out_tokens.dtype)
    else:
        tok_cap = int(cu_query_lens[-1].detach().item())
        if tok_cap < 0:
            raise ValueError("cu_query_lens[-1] must be non-negative")
        tok_dtype = _dtype_name(suffix_table.dtype)

    if out_suffix_indices is not None:
        if len(out_suffix_indices.shape) != 1:
            raise ValueError("out_suffix_indices must be 1D")
        suf_cap = int(out_suffix_indices.shape[0])
        if num_suffix_tokens is not None:
            if not _is_int(num_suffix_tokens) or num_suffix_tokens < 0 or num_suffix_tokens > suf_cap:
                raise ValueError("num_suffix_tokens out of range for out_suffix_indices")
            suf_cap = num_suffix_tokens
        suf_dtype = _dtype_name(out_suffix_indices.dtype)
    else:
        if num_suffix_tokens is None:
            suf_cap = int(cu_suffix_lens[-1].detach().item())
        elif not _is_int(num_suffix_tokens):
            raise TypeError("num_suffix_tokens must be a Python int or None")
        else:
            suf_cap = num_suffix_tokens
        if suf_cap < 0:
            raise ValueError("num_suffix_tokens must be non-negative")
        suf_dtype = "int64"

    _check_disjoint_outputs((out_tokens, out_suffix_indices))

    with _device_scope_like(suffix_table, prefer_reference=True), jt.flag_scope(amp_reg=0):
        tok_buf = out_tokens if out_tokens is not None else jt.zeros((tok_cap,), dtype=tok_dtype)
        suf_buf = (
            out_suffix_indices
            if out_suffix_indices is not None
            else jt.zeros((suf_cap,), dtype=suf_dtype)
        )

    if num_reqs == 0:
        return tok_buf.stop_grad(), suf_buf.stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.ragged_scatter_suffix_cuda",
        request_indices,
        cu_query_lens,
        cu_suffix_lens,
        seq_lens,
        threshold_lens,
        first_values,
        suffix_table,
        tok_buf,
        suf_buf,
    )
    if kernel is not None:
        res = kernel(
            request_indices,
            cu_query_lens,
            cu_suffix_lens,
            seq_lens,
            threshold_lens,
            first_values,
            suffix_table,
            tok_buf,
            suf_buf,
            tok_cap=tok_cap,
            suf_cap=suf_cap,
            first_stride=first_stride,
            include_first=include_first,
        )
        if res is not None:
            return res

    req_np = _to_int64_numpy(request_indices)
    cu_q_np = _to_int64_numpy(cu_query_lens)
    cu_s_np = _to_int64_numpy(cu_suffix_lens)
    sl_np = _to_int64_numpy(seq_lens)
    th_np = _to_int64_numpy(threshold_lens)
    fv_np = _to_int64_numpy(first_values).reshape((num_states, first_stride))
    st_np = _to_int64_numpy(suffix_table)
    tok_arr = _to_int64_numpy(tok_buf).copy()
    suf_arr = _to_int64_numpy(suf_buf).copy()

    num_first = 1 if include_first else 0
    for r in range(num_reqs):
        l_start = int(cu_s_np[r])
        l_end = int(cu_s_np[r + 1])
        count = l_end - l_start if l_end > l_start else 0
        q_end = int(cu_q_np[r + 1])
        beg = q_end - count
        if l_end > l_start:
            s_lo = max(l_start, 0)
            s_hi = min(l_end, suf_cap)
            if s_lo < s_hi:
                for idx_pos in range(s_lo, s_hi):
                    val_py = beg + (idx_pos - l_start)
                    if suf_dtype == "int32":
                        _check_int32_val(val_py, "out_suffix_indices")
                    suf_arr[idx_pos] = _wrap_int64(val_py)
        state = int(req_np[r])
        if state < 0 or state >= num_states or count <= 0:
            continue
        if int(sl_np[r]) <= int(th_np[state]):
            continue
        if num_first and 0 <= beg < tok_cap:
            v_tok = int(fv_np[state, 0])
            if tok_dtype == "int32":
                _check_int32_val(v_tok, "out_tokens")
            tok_arr[beg] = v_tok
        draft_count = count - num_first
        if draft_count > 0 and max_draft > 0:
            i_hi = min(draft_count, max_draft)
            for i in range(i_hi):
                dst_idx = q_end - draft_count + i
                if 0 <= dst_idx < tok_cap:
                    v_tok = int(st_np[state, i])
                    if tok_dtype == "int32":
                        _check_int32_val(v_tok, "out_tokens")
                    tok_arr[dst_idx] = v_tok

    return (
        _assign_int_buffer(out_tokens, tok_arr, tok_dtype, jt, ref=suffix_table),
        _assign_int_buffer(out_suffix_indices, suf_arr, suf_dtype, jt, ref=suffix_table),
    )


def paged_slot_mapping(
    cu_query_lens,
    positions,
    block_table,
    block_size,
    *,
    request_indices=None,
    pad_value=-1,
    max_tokens=None,
    out=None,
):
    """Compute paged KV slot indices for a ragged batch from one block table.

    Out-of-range positions, negative block IDs, and tail positions beyond
    ``cu_query_lens[-1]`` receive ``pad_value``.
    """
    jt = _jt()
    _check_int_var(cu_query_lens, "cu_query_lens", jt)
    _check_int_var(positions, "positions", jt)
    _check_int_var(block_table, "block_table", jt)
    if request_indices is not None:
        _check_int_var(request_indices, "request_indices", jt)
    if out is not None:
        _check_int_var(out, "out", jt)
    if not _is_int(block_size) or block_size <= 0:
        raise ValueError("block_size must be a positive int, got %r" % (block_size,))
    if not _is_int(pad_value) or not _INT64_MIN <= pad_value <= _INT64_MAX:
        raise ValueError("pad_value must fit in int64")

    cu_shape = tuple(int(s) for s in cu_query_lens.shape)
    p_shape = tuple(int(s) for s in positions.shape)
    bt_shape = tuple(int(s) for s in block_table.shape)
    if len(cu_shape) != 1 or cu_shape[0] < 1:
        raise ValueError("cu_query_lens must be non-empty 1D [num_reqs + 1]")
    num_reqs = cu_shape[0] - 1
    if len(p_shape) != 1:
        raise ValueError("positions must be 1D")
    pos_len = p_shape[0]
    if len(bt_shape) != 2:
        raise ValueError("block_table must be 2D [num_rows, max_blocks]")
    bt_rows, max_blocks = bt_shape
    if request_indices is not None:
        if len(request_indices.shape) != 1 or int(request_indices.shape[0]) != num_reqs:
            raise ValueError("request_indices must be 1D [%d]" % num_reqs)
    elif bt_rows < num_reqs:
        raise ValueError("block_table has fewer rows than num_reqs")

    if out is not None:
        if len(out.shape) != 1:
            raise ValueError("out must be 1D")
        slot_cap = int(out.shape[0])
        if max_tokens is not None:
            if not _is_int(max_tokens) or max_tokens < 0 or max_tokens > slot_cap:
                raise ValueError("max_tokens must satisfy 0 <= max_tokens <= len(out)")
            slot_cap = max_tokens
        out_dtype = _dtype_name(out.dtype)
    else:
        if max_tokens is None:
            slot_cap = int(cu_query_lens[-1].detach().item())
        elif not _is_int(max_tokens):
            raise TypeError("max_tokens must be a Python int or None")
        else:
            slot_cap = max_tokens
        if slot_cap < 0:
            raise ValueError("max_tokens must be non-negative")
        out_dtype = "int64"

    if out_dtype == "int32":
        _check_int32_val(pad_value, "pad_value")

    with _device_scope_like(block_table, prefer_reference=True), jt.flag_scope(amp_reg=0):
        out_buf = out if out is not None else jt.full((slot_cap,), pad_value, dtype=out_dtype)

    if slot_cap == 0:
        return out_buf.stop_grad()

    _maybe_load_cuda_kernels(jt)
    dispatch_tensors = (
        (cu_query_lens, positions, block_table, request_indices, out_buf)
        if request_indices is not None
        else (cu_query_lens, positions, block_table, out_buf)
    )
    kernel = select_kernel("nn.paged_slot_mapping_cuda", *dispatch_tensors)
    if kernel is not None:
        res = kernel(
            cu_query_lens,
            positions,
            block_table,
            out_buf,
            block_size=block_size,
            request_indices=request_indices,
            pad_value=pad_value,
            slot_cap=slot_cap,
        )
        if res is not None:
            return res

    cu_np = _to_int64_numpy(cu_query_lens)
    pos_np = _to_int64_numpy(positions)
    bt_np = _to_int64_numpy(block_table)
    req_np = _to_int64_numpy(request_indices) if request_indices is not None else None
    out_arr = _to_int64_numpy(out_buf).copy()

    actual_tokens = max(0, min(int(cu_np[num_reqs]), slot_cap))
    for r in range(num_reqs):
        src_row = int(req_np[r]) if req_np is not None else r
        start = int(cu_np[r])
        end = int(cu_np[r + 1])
        if end <= start:
            continue
        for tok in range(max(start, 0), min(end, actual_tokens)):
            if tok >= pos_len or src_row < 0 or src_row >= bt_rows:
                out_arr[tok] = pad_value
                continue
            pos = int(pos_np[tok])
            if pos < 0:
                out_arr[tok] = pad_value
                continue
            blk_idx, blk_off = divmod(pos, block_size)
            if blk_idx >= max_blocks:
                out_arr[tok] = pad_value
                continue
            blk_id = int(bt_np[src_row, blk_idx])
            if blk_id < 0 or blk_id > (_INT64_MAX - blk_off) // block_size:
                out_arr[tok] = pad_value
                continue
            slot_val = blk_id * block_size + blk_off
            if out_dtype == "int32":
                _check_int32_val(slot_val, "slot_id")
            out_arr[tok] = slot_val

    actual_tokens = max(int(cu_np[num_reqs]), 0)
    if actual_tokens < slot_cap:
        out_arr[actual_tokens:slot_cap] = pad_value

    return _assign_int_buffer(out, out_arr, out_dtype, jt, ref=block_table)


def paged_block_metadata(
    request_indices,
    cu_query_lens,
    positions,
    src_block_tables,
    num_blocks,
    block_sizes,
    *,
    dst_block_tables=None,
    out_slot_mappings=None,
    slot_enabled=None,
    reuse_rows=False,
    pad_value=-1,
    max_tokens=None,
):
    """Fused multi-group block-table row gather and per-group paged slot mapping.

    Args:
        request_indices: 1D ``[num_reqs]`` state row indices.
        cu_query_lens: 1D ``[num_reqs + 1]`` cumulative query lengths.
        positions: 1D ``[>= actual_tokens]`` token positions.
        src_block_tables: sequence of ``G`` 2D ``[num_states, src_cols_g]`` tables.
        num_blocks: 1D ``[num_states]`` (when ``G == 1``) or 2D ``[G, num_states]``
            active block counts per state row.
        block_sizes: sequence of ``G`` positive integer block sizes.
        dst_block_tables: optional sequence of ``G`` pre-allocated 2D destination
            tables ``[>= num_reqs, dst_cols_g]``.
        out_slot_mappings: optional pre-allocated 2D ``[G, >= max_tokens]`` slot table.
        slot_enabled: optional sequence of ``G`` booleans (default all ``True``).
        reuse_rows: when ``True``, skip copying block-table rows.
        pad_value: integer sentinel for tail/disabled/invalid slot entries.
        max_tokens: optional token capacity when ``out_slot_mappings`` is omitted.

    Returns:
        Tuple ``(tuple(dst_block_tables), out_slot_mappings)``.
    """
    jt = _jt()
    _check_int_var(request_indices, "request_indices", jt)
    _check_int_var(cu_query_lens, "cu_query_lens", jt)
    _check_int_var(positions, "positions", jt)
    _check_int_var(num_blocks, "num_blocks", jt)
    if not isinstance(reuse_rows, bool):
        raise TypeError("reuse_rows must be a bool")
    if not _is_int(pad_value) or not _INT64_MIN <= pad_value <= _INT64_MAX:
        raise ValueError("pad_value must fit in int64")

    if not isinstance(src_block_tables, (tuple, list)) or len(src_block_tables) == 0:
        raise ValueError("src_block_tables must be a non-empty sequence of 2D tensors")
    num_groups = len(src_block_tables)
    if not isinstance(block_sizes, (tuple, list)) or len(block_sizes) != num_groups:
        raise ValueError("block_sizes must match length of src_block_tables")
    block_sizes_t = tuple(block_sizes)
    for bs in block_sizes_t:
        if not _is_int(bs) or bs <= 0:
            raise ValueError("all block_sizes must be positive ints, got %r" % (bs,))

    if slot_enabled is None:
        slot_enabled_t = (True,) * num_groups
    else:
        if not isinstance(slot_enabled, (tuple, list)) or len(slot_enabled) != num_groups:
            raise ValueError("slot_enabled must match length of src_block_tables")
        if any(not isinstance(flag, bool) for flag in slot_enabled):
            raise TypeError("slot_enabled entries must be bool")
        slot_enabled_t = tuple(slot_enabled)

    r_shape = tuple(int(s) for s in request_indices.shape)
    cu_shape = tuple(int(s) for s in cu_query_lens.shape)
    p_shape = tuple(int(s) for s in positions.shape)
    if len(r_shape) != 1:
        raise ValueError("request_indices must be 1D")
    num_reqs = r_shape[0]
    if len(cu_shape) != 1 or cu_shape[0] != num_reqs + 1:
        raise ValueError("cu_query_lens must be 1D [num_reqs + 1]")
    if len(p_shape) != 1:
        raise ValueError("positions must be 1D")
    pos_len = p_shape[0]

    nb_shape = tuple(int(s) for s in num_blocks.shape)
    if len(nb_shape) == 1:
        if num_groups != 1:
            raise ValueError("1D num_blocks is only valid for a single group")
        num_states = nb_shape[0]
        nb_2d = num_blocks.reshape((1, num_states))
    elif len(nb_shape) == 2:
        if nb_shape[0] != num_groups:
            raise ValueError("2D num_blocks axis 0 must match num_groups")
        num_states = nb_shape[1]
        nb_2d = num_blocks
    else:
        raise ValueError("num_blocks must be 1D or 2D")

    src_tables = tuple(src_block_tables)
    for g, st in enumerate(src_tables):
        _check_int_var(st, "src_block_tables[%d]" % g, jt)
        if len(st.shape) != 2 or int(st.shape[0]) != num_states:
            raise ValueError(
                "src_block_tables[%d] must be 2D [%d, cols], got %r"
                % (g, num_states, tuple(int(x) for x in st.shape))
            )

    if dst_block_tables is not None:
        if not isinstance(dst_block_tables, (tuple, list)) or len(dst_block_tables) != num_groups:
            raise ValueError("dst_block_tables must match length of src_block_tables")
        dst_tables = tuple(dst_block_tables)
        for g, dt in enumerate(dst_tables):
            _check_int_var(dt, "dst_block_tables[%d]" % g, jt)
            if len(dt.shape) != 2 or int(dt.shape[0]) < num_reqs:
                raise ValueError("dst_block_tables[%d] must be 2D with rows >= num_reqs" % g)
        dst_was_provided = True
    else:
        with _device_scope_like(src_tables[0], prefer_reference=True), jt.flag_scope(amp_reg=0):
            dst_tables = tuple(
                jt.zeros((num_reqs, int(st.shape[1])), dtype=_dtype_name(st.dtype))
                for st in src_tables
            )
        dst_was_provided = False

    if out_slot_mappings is not None:
        _check_int_var(out_slot_mappings, "out_slot_mappings", jt)
        om_shape = tuple(int(s) for s in out_slot_mappings.shape)
        if len(om_shape) != 2 or om_shape[0] != num_groups:
            raise ValueError(
                "out_slot_mappings must be 2D [%d, max_tokens], got %r"
                % (num_groups, om_shape)
            )
        slot_cap = om_shape[1]
        if max_tokens is not None:
            if not _is_int(max_tokens) or max_tokens < 0 or max_tokens > slot_cap:
                raise ValueError("max_tokens must satisfy 0 <= max_tokens <= out_slot_mappings.shape[1]")
            slot_cap = max_tokens
        slot_dtype = _dtype_name(out_slot_mappings.dtype)
        slots_buf = out_slot_mappings
    else:
        if max_tokens is None:
            slot_cap = int(cu_query_lens[-1].detach().item())
        elif not _is_int(max_tokens):
            raise TypeError("max_tokens must be a Python int or None")
        else:
            slot_cap = max_tokens
        if slot_cap < 0:
            raise ValueError("max_tokens must be non-negative")
        slot_dtype = "int64"
        with _device_scope_like(src_tables[0], prefer_reference=True), jt.flag_scope(amp_reg=0):
            slots_buf = jt.full((num_groups, slot_cap), pad_value, dtype=slot_dtype)

    if slot_dtype == "int32":
        _check_int32_val(pad_value, "pad_value")
    if reuse_rows:
        # Read-only destination tables may alias one another, but out_slot_mappings
        # must never overlap any reused destination table.
        if out_slot_mappings is not None:
            for dst_tbl in dst_tables:
                _check_disjoint_outputs((out_slot_mappings, dst_tbl))
    else:
        writable_outputs = (dst_tables if dst_was_provided else ()) + (out_slot_mappings,)
        _check_disjoint_outputs(writable_outputs)

    if num_reqs == 0 and slot_cap == 0:
        return tuple(d.stop_grad() for d in dst_tables), slots_buf.stop_grad()

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.paged_block_metadata_cuda",
        request_indices,
        cu_query_lens,
        positions,
        nb_2d,
        slots_buf,
        *(src_tables + dst_tables),
    )
    if kernel is not None:
        res = kernel(
            request_indices,
            cu_query_lens,
            positions,
            src_tables,
            nb_2d,
            dst_tables,
            slots_buf,
            block_sizes=block_sizes_t,
            slot_enabled=slot_enabled_t,
            reuse_rows=reuse_rows,
            pad_value=pad_value,
            slot_cap=slot_cap,
        )
        if res is not None:
            return res

    req_np = _to_int64_numpy(request_indices)
    cu_np = _to_int64_numpy(cu_query_lens)
    pos_np = _to_int64_numpy(positions)
    nb_np = _to_int64_numpy(nb_2d)
    slots_arr = _to_int64_numpy(slots_buf).copy()
    actual_tokens = max(0, min(int(cu_np[num_reqs]), slot_cap))

    # Snapshot all source (and writable destination) tables before mutating any
    # destination so shared/aliased tables across groups observe original values.
    src_nps = [_to_int64_numpy(st).copy() for st in src_tables]
    dst_nps = None if reuse_rows else [_to_int64_numpy(dt).copy() for dt in dst_tables]

    # Compute all updates into host snapshots first so any int32 overflow error
    # raises cleanly before mutating any caller-provided output buffer.
    for g in range(num_groups):
        src_np = src_nps[g]
        src_cols = src_np.shape[1]
        bs = block_sizes_t[g]
        enabled = slot_enabled_t[g]
        src_is_i64 = _dtype_name(src_tables[g].dtype) == "int64"
        dst_is_i32 = (not reuse_rows) and (_dtype_name(dst_tables[g].dtype) == "int32")
        if not reuse_rows:
            dst_np = dst_nps[g]
            dst_cols = dst_np.shape[1]

        for r in range(num_reqs):
            state = int(req_np[r])
            valid_state = 0 <= state < num_states
            active_blocks = (
                min(max(int(nb_np[g, state]), 0), src_cols)
                if valid_state
                else 0
            )
            if not reuse_rows and active_blocks > 0:
                cols = min(active_blocks, dst_cols)
                if cols > 0:
                    if dst_is_i32 and src_is_i64:
                        for c in range(cols):
                            _check_int32_val(int(src_np[state, c]), "dst_block_tables")
                    dst_np[r, :cols] = src_np[state, :cols]
            start = int(cu_np[r])
            end = int(cu_np[r + 1])
            if end > start:
                for tok in range(max(start, 0), min(end, actual_tokens)):
                    if not enabled or not valid_state or tok >= pos_len:
                        slots_arr[g, tok] = pad_value
                        continue
                    pos = int(pos_np[tok])
                    if pos < 0:
                        slots_arr[g, tok] = pad_value
                        continue
                    blk_idx, blk_off = divmod(pos, bs)
                    if blk_idx >= active_blocks:
                        slots_arr[g, tok] = pad_value
                        continue
                    blk_id = int(src_np[state, blk_idx])
                    if blk_id < 0 or blk_id > (_INT64_MAX - blk_off) // bs:
                        slots_arr[g, tok] = pad_value
                        continue
                    slot_val = blk_id * bs + blk_off
                    if slot_dtype == "int32":
                        _check_int32_val(slot_val, "slot_id")
                    slots_arr[g, tok] = slot_val

        if actual_tokens < slot_cap:
            slots_arr[g, actual_tokens:slot_cap] = pad_value

    out_dsts = []
    for g in range(num_groups):
        if reuse_rows:
            out_dsts.append(dst_tables[g].stop_grad())
        else:
            dt_str = _dtype_name(dst_tables[g].dtype)
            out_dsts.append(
                _assign_int_buffer(
                    dst_tables[g] if dst_was_provided else None,
                    dst_nps[g],
                    dt_str,
                    jt,
                    ref=src_tables[g],
                )
            )

    out_slots = _assign_int_buffer(out_slot_mappings, slots_arr, slot_dtype, jt, ref=src_tables[0])
    return tuple(out_dsts), out_slots


__all__ = [
    "ragged_positions",
    "ragged_gather_rows",
    "ragged_scatter_suffix",
    "paged_slot_mapping",
    "paged_block_metadata",
]
