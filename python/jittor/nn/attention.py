"""Packed variable-length attention utilities."""

from collections import OrderedDict
import math
from threading import RLock
import weakref

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import dispatch_context, try_dispatch


_CU_SEQLENS_CACHE = OrderedDict()
_CU_SEQLENS_CACHE_LOCK = RLock()
_CU_SEQLENS_CACHE_LIMIT = 128
_VARLEN_META_CACHE = OrderedDict()
_VARLEN_META_CACHE_LOCK = RLock()
_VARLEN_META_CACHE_LIMIT = 64
_VARLEN_META_CACHE_TOKEN = 0
_VARLEN_DERIVED_VALUE_CACHE = OrderedDict()
_VARLEN_DERIVED_VALUE_CACHE_LIMIT = 64
_LEGACY_PUBLIC_NAMES = frozenset(
    (
        "MultiheadAttention",
        "baddbmm",
        "multi_head_attention_forward",
        "pad",
        "scaled_dot_product_attention",
    )
)


def __getattr__(name):
    if name in _LEGACY_PUBLIC_NAMES:
        return getattr(jt.nn, name)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))


class _FactoryIdentity:
    __slots__ = ("factory",)

    def __init__(self, factory):
        self.factory = factory

    def __hash__(self):
        return id(self.factory)

    def __eq__(self, other):
        return isinstance(other, _FactoryIdentity) and self.factory is other.factory


def sequence_lengths(layout):
    """Convert a sequence of slices or ``(start, stop)`` pairs to lengths."""
    lengths = []
    for item in layout:
        if isinstance(item, slice):
            if item.step not in (None, 1) or item.stop is None:
                raise ValueError("layout slices must be contiguous with a stop")
            start = 0 if item.start is None else int(item.start)
            stop = int(item.stop)
        else:
            try:
                start, stop = item
                start, stop = int(start), int(stop)
            except Exception:
                raise TypeError("layout entries must be slices or (start, stop) pairs")
        if start < 0 or stop < start:
            raise ValueError("layout entries must have 0 <= start <= stop")
        lengths.append(stop - start)
    return tuple(lengths)


def cumulative_sequence_lengths(lengths, device=None, tensor_factory=None):
    """Return a bounded-cache int32 cumulative-length tensor.

    ``tensor_factory`` can be supplied by a compatibility layer whose tensor
    constructor accepts an explicit device. The default creates a native Jittor
    tensor under the active device flag.
    """
    normalized = tuple(int(length) for length in lengths)
    if any(length < 0 for length in normalized):
        raise ValueError("sequence lengths must be non-negative")
    device_key = (_active_device_key() if tensor_factory is None else
                  (str(device), _active_device_key() if device is None else None))
    factory_key = None if tensor_factory is None else _FactoryIdentity(tensor_factory)
    key = (device_key, normalized, factory_key)
    with _CU_SEQLENS_CACHE_LOCK:
        cached = _CU_SEQLENS_CACHE.get(key)
        if cached is not None:
            _CU_SEQLENS_CACHE.move_to_end(key)
            return cached

    values = [0]
    for length in normalized:
        values.append(values[-1] + length)
    if tensor_factory is None:
        result = jt.array(values, dtype="int32")
    else:
        result = tensor_factory(values, dtype="int32", device=device)
    with _CU_SEQLENS_CACHE_LOCK:
        existing = _CU_SEQLENS_CACHE.get(key)
        if existing is not None:
            _CU_SEQLENS_CACHE.move_to_end(key)
            return existing
        _CU_SEQLENS_CACHE[key] = result
        while len(_CU_SEQLENS_CACHE) > _CU_SEQLENS_CACHE_LIMIT:
            _CU_SEQLENS_CACHE.popitem(last=False)
    return result


def _active_device_key():
    context = dispatch_context()
    return context.backend, context.device_id


def _tensor_device(value):
    device = getattr(value, "device", None)
    if device is not None:
        return device
    if isinstance(value, jt.Var):
        context = dispatch_context(value)
        if context.backend == "cpu":
            return "cpu"
        family = "npu" if context.backend == "acl" else "cuda"
        return "{}:{}".format(family, context.device_id)
    raise TypeError("attention tensor must expose its device")


def _prepare_varlen(value, lengths, tail_rank, tensor_factory):
    shape = tuple(int(size) for size in value.shape)
    if lengths is None:
        if len(shape) != tail_rank + 2:
            raise ValueError("dense attention inputs must include batch and sequence axes")
        batch, sequence = shape[:2]
        normalized = (sequence,) * batch
        flat = value.reshape((batch * sequence,) + shape[2:])
        restore_shape = (batch, sequence)
    else:
        normalized = tuple(int(length) for length in lengths)
        if len(shape) != tail_rank + 1:
            raise ValueError("packed attention inputs must have one leading token axis")
        if sum(normalized) != shape[0]:
            raise ValueError("packed token count does not match sequence lengths")
        flat = value
        restore_shape = None
    maximum = max(normalized) if normalized else 0
    if tensor_factory is None:
        context = dispatch_context(value)
        with jt.flag_scope(use_cuda=int(context.backend != "cpu"),
                           device_id=context.device_id):
            cu = cumulative_sequence_lengths(normalized)
    else:
        cu = cumulative_sequence_lengths(
            normalized, device=_tensor_device(value), tensor_factory=tensor_factory
        )
    return flat, normalized, maximum, cu, restore_shape


def _restore_dense(value, shape):
    if shape is None:
        return value
    return value.reshape(shape + tuple(int(size) for size in value.shape[1:]))


def _evict_varlen_cache_entry(cache, cache_key, token):
    lock = _VARLEN_META_CACHE_LOCK
    if lock is None or cache is None:
        return
    old_entry = None
    with lock:
        entry = cache.get(cache_key)
        if entry is not None and entry[0] == token:
            old_entry = cache.pop(cache_key, None)
    if old_entry is not None:
        for fin in old_entry[2]:
            fin.detach()


def _varlen_cache_allowed(ctx, is_tracing):
    if is_tracing or jt.flags.keep_graph:
        return False
    core = jt.core
    gc_active = getattr(core, "graph_capture_active", None)
    if gc_active is not None and gc_active():
        return False
    sc_active = getattr(core, "_state_capture_active", None)
    if sc_active is not None and sc_active():
        return False
    if ctx.backend in ("cuda", "rocm"):
        get_stream = getattr(core, "_cuda_user_stream_get_current", None)
        if get_stream is not None:
            dev = int(ctx.device_id) if int(ctx.device_id) >= 0 else 0
            if get_stream(dev) != 0:
                return False
            ambient_dev = int(jt.flags.device_id)
            if ambient_dev >= 0 and ambient_dev != dev and get_stream(ambient_dev) != 0:
                return False
    return True


def _varlen_var_snapshot(t):
    if t is None:
        return None, True
    dtype_name = _jittor_dtype_name(t.dtype)
    get_ver = getattr(t, "_step_guarded_storage_version", None)
    ver = tuple(get_ver()) if get_ver is not None else ()
    if ver:
        return (
            id(t),
            t.var_ptr,
            dtype_name,
            ver,
            int(t._storage_offset()),
            tuple(int(s) for s in t._storage_strides()),
            tuple(int(s) for s in t.shape),
            int(t.device_id),
            int(t.placement_backend),
        ), True
    saved_fn = getattr(t, "_saved_storage_version", None)
    saved_ver = tuple(saved_fn()) if saved_fn is not None else ()
    if t.is_finished:
        layout = (
            int(t._storage_offset()),
            tuple(int(s) for s in t._storage_strides()),
            tuple(int(s) for s in t.shape),
        )
    else:
        layout = None
    return (
        id(t),
        t.var_ptr,
        dtype_name,
        None,
        saved_ver,
        layout,
        int(t.device_id),
        int(t.placement_backend),
    ), False


def _build_varlen_meta_snapshot(ctx, orig_args, has_kv_meta, batch, max_q_i, max_kv_i,
                                q_tok, kv_tok, h, hk, d):
    sigs = []
    guarded_flags = []
    all_guarded = True
    for t in orig_args:
        sig, guarded = _varlen_var_snapshot(t)
        sigs.append(sig)
        guarded_flags.append(guarded)
        if not guarded:
            all_guarded = False
    snapshot = (
        ctx.backend,
        int(ctx.device_id),
        _active_device_key(),
        tuple(sigs),
        bool(has_kv_meta),
        batch, max_q_i, max_kv_i, q_tok, kv_tok, h, hk, d,
    )
    return snapshot, all_guarded, tuple(guarded_flags)


def _lookup_varlen_cache(cache, cache_key, orig_args):
    stale_entry = None
    with _VARLEN_META_CACHE_LOCK:
        entry = cache.get(cache_key)
        if entry is None:
            return None
        payload = entry[1]
        resolved = []
        valid = True
        for item in payload:
            if item[0] == 0:
                resolved.append(orig_args[item[1]])
            else:
                _, dvar, dptr, dver = item
                get_ver = getattr(dvar, "_step_guarded_storage_version", None)
                if (get_ver is None
                        or dvar.var_ptr != dptr
                        or tuple(get_ver()) != dver
                        or not dvar._storage_is_contiguous()):
                    valid = False
                    break
                resolved.append(dvar)
        if valid:
            cache.move_to_end(cache_key)
            return tuple(resolved)
        stale_entry = cache.pop(cache_key, None)
    if stale_entry is not None:
        for fin in stale_entry[2]:
            fin.detach()
    return None


def _store_varlen_cache(cache, limit, cache_key, orig_args, resolved_vars, supplied_vars):
    global _VARLEN_META_CACHE_TOKEN
    orig_idx_by_id = {}
    for idx, t in enumerate(orig_args):
        if t is not None and id(t) not in orig_idx_by_id:
            orig_idx_by_id[id(t)] = idx
    payload = []
    for v in resolved_vars:
        src_idx = orig_idx_by_id.get(id(v))
        if src_idx is not None:
            payload.append((0, src_idx))
        else:
            get_ver = getattr(v, "_step_guarded_storage_version", None)
            if get_ver is None:
                return
            ver = get_ver()
            if not ver or not v._storage_is_contiguous():
                return
            payload.append((1, v, v.var_ptr, tuple(ver)))
    payload = tuple(payload)

    unique_supplied = []
    seen_ids = set()
    for t in supplied_vars:
        tid = id(t)
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_supplied.append(t)

    evicted = []
    with _VARLEN_META_CACHE_LOCK:
        _VARLEN_META_CACHE_TOKEN += 1
        token = _VARLEN_META_CACHE_TOKEN
        finalizers = []
        try:
            for t in unique_supplied:
                fin = weakref.finalize(t, _evict_varlen_cache_entry, cache, cache_key, token)
                fin.atexit = False
                finalizers.append(fin)
        except TypeError:
            for fin in finalizers:
                fin.detach()
            return
        old = cache.pop(cache_key, None)
        if old is not None:
            evicted.append(old)
        cache[cache_key] = (token, payload, tuple(finalizers))
        while len(cache) > limit:
            _, old_val = cache.popitem(last=False)
            evicted.append(old_val)
    for old_entry in evicted:
        for fin in old_entry[2]:
            fin.detach()


def varlen_scaled_dot_product_attention(
    q,
    k=None,
    v=None,
    *,
    q_lengths=None,
    kv_lengths=None,
    varlen_func=None,
    qkvpacked_func=None,
    kvpacked_func=None,
    tensor_factory=None,
    seq_lens_q=None,
    seq_lens_kv=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    ragged_q=None,
    ragged_kv=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    scale=None,
    is_causal=False,
):
    """Dispatch packed or dense inputs through FlashAttention or native varlen SDPA.

    One input is QKV-packed, two inputs are Q plus KV-packed, and three inputs
    are separate Q/K/V. Packed inputs provide explicit sequence lengths; dense
    inputs omit them and are flattened/restored around the backend call.
    When ``varlen_func`` is omitted and tensor metadata (``seq_lens_q`` or
    ``cu_seqlens_q`` with ``max_seqlen_q``) is supplied for separate Q/K/V,
    dispatches to the registered native backend kernel (e.g. cuDNN 9 varlen SDPA).
    """
    if k is None and v is not None:
        raise ValueError("v cannot be provided without k")
    has_native_meta = any(
        x is not None
        for x in (seq_lens_q, seq_lens_kv, cu_seqlens_q, cu_seqlens_kv,
                  ragged_q, ragged_kv, max_seqlen_q, max_seqlen_kv)
    )
    has_legacy_callable = (
        varlen_func is not None or qkvpacked_func is not None or kvpacked_func is not None
    )
    if has_native_meta and (q_lengths is not None or kv_lengths is not None):
        raise ValueError(
            "cannot mix sequence-length tuples (q_lengths/kv_lengths) with tensor varlen metadata"
        )
    if has_legacy_callable and (has_native_meta or scale is not None or bool(is_causal)):
        raise ValueError(
            "cannot combine varlen_func/qkvpacked_func/kvpacked_func with native tensor metadata, scale, or is_causal"
        )
    if (not has_legacy_callable
            and k is not None and v is not None
            and (seq_lens_q is not None or cu_seqlens_q is not None)):
        import jittor.nn.backends  # ensure backend kernels are registered
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("native varlen SDPA requires 3D [total_tokens, heads, head_dim] Q/K/V")
        h, d = int(q.shape[1]), int(q.shape[2])
        hk = int(k.shape[1])
        if max_seqlen_q is None:
            raise ValueError("max_seqlen_q is required for native varlen SDPA")

        def _require_int32_1d(name, tensor, min_len=1):
            if not isinstance(tensor, jt.Var):
                raise ValueError(f"{name} must be a Jittor Var")
            if _jittor_dtype_name(tensor.dtype) != "int32":
                raise ValueError(f"{name} must have dtype int32, got {tensor.dtype}")
            if tensor.ndim != 1 or int(tensor.shape[0]) < min_len:
                raise ValueError(f"{name} must be 1D with length >= {min_len}, got shape {tuple(tensor.shape)}")
            return tensor

        from jittor._runtime import step_capture
        is_tracing = step_capture.tracing()
        q_tok = int(q.shape[0])
        kv_tok = int(k.shape[0])
        q_row = h * d
        kv_row = hk * d

        orig_sq = seq_lens_q
        orig_skv = seq_lens_kv
        orig_cuq = cu_seqlens_q
        orig_cukv = cu_seqlens_kv
        orig_rq = ragged_q
        orig_rkv = ragged_kv

        def _validate_native_meta_structure():
            if orig_sq is not None:
                _require_int32_1d("seq_lens_q", orig_sq, 1)
            if orig_cuq is not None:
                _require_int32_1d("cu_seqlens_q", orig_cuq, 2)
            if orig_skv is not None:
                _require_int32_1d("seq_lens_kv", orig_skv, 1)
            if orig_cukv is not None:
                _require_int32_1d("cu_seqlens_kv", orig_cukv, 2)
            if orig_rq is not None:
                _require_int32_1d("ragged_q", orig_rq, 2)
            if orig_rkv is not None:
                _require_int32_1d("ragged_kv", orig_rkv, 2)

            b = int(orig_sq.shape[0]) if orig_sq is not None else int(orig_cuq.shape[0]) - 1
            if b <= 0:
                raise ValueError(f"native varlen SDPA requires positive batch size, got {b}")
            if orig_cuq is not None and int(orig_cuq.shape[0]) != b + 1:
                raise ValueError(f"cu_seqlens_q must have shape ({b + 1},), got {tuple(orig_cuq.shape)}")
            if orig_rq is not None and int(orig_rq.shape[0]) != b + 1:
                raise ValueError(f"ragged_q must have shape ({b + 1},), got {tuple(orig_rq.shape)}")
            if orig_skv is not None and int(orig_skv.shape[0]) != b:
                raise ValueError(f"seq_lens_kv must have shape ({b},), got {tuple(orig_skv.shape)}")
            if orig_cukv is not None and int(orig_cukv.shape[0]) != b + 1:
                raise ValueError(f"cu_seqlens_kv must have shape ({b + 1},), got {tuple(orig_cukv.shape)}")
            if orig_rkv is not None and int(orig_rkv.shape[0]) != b + 1:
                raise ValueError(f"ragged_kv must have shape ({b + 1},), got {tuple(orig_rkv.shape)}")
            return b

        # Pure argument semantics (independent of Python tensor object identity):
        # omitting all KV metadata selects the self-attention shorthand mirroring Q;
        # supplying any KV metadata selects explicit KV layout semantics.
        has_kv_meta = (
            orig_skv is not None
            or orig_cukv is not None
            or orig_rkv is not None
        )
        if max_seqlen_kv is None:
            if has_kv_meta:
                raise ValueError("max_seqlen_kv is required when KV sequence metadata is provided")
            max_seqlen_kv = max_seqlen_q
        max_q_i = int(max_seqlen_q)
        max_kv_i = int(max_seqlen_kv)
        if max_q_i <= 0 or max_kv_i <= 0:
            raise ValueError(f"max_seqlen_q/kv must be positive, got {max_q_i}, {max_kv_i}")

        # Scalar conversions can themselves synchronize or invoke caller code.
        eff_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
        causal = bool(is_causal)
        batch = _validate_native_meta_structure()
        if orig_skv is None and orig_cukv is None and has_kv_meta:
            raise ValueError("seq_lens_kv or cu_seqlens_kv is required when ragged_kv is provided")
        if has_kv_meta and orig_rkv is None and orig_cukv is None and orig_rq is not None:
            raise ValueError(
                "ragged_kv or cu_seqlens_kv is required when both ragged_q and seq_lens_kv are provided"
            )

        if orig_rq is None and q_tok * q_row >= (1 << 31) - 1:
            raise ValueError("packed Q element count exceeds cuDNN INT32 ragged offset range")
        if orig_rkv is None and kv_tok * kv_row >= (1 << 31) - 1:
            raise ValueError("packed KV element count exceeds cuDNN INT32 ragged offset range")

        orig_args = (orig_sq, orig_cuq, orig_rq, orig_skv, orig_cukv, orig_rkv)
        supplied_vars = list({id(t): t for t in orig_args if t is not None}.values())

        def _fetch_native_meta():
            fetched = jt.fetch_sync(supplied_vars)
            return {id(t): arr.reshape(-1).tolist() for t, arr in zip(supplied_vars, fetched)}

        def _validate_native_meta_bundle(host_values=None):
            if host_values is None:
                host_values = _fetch_native_meta()

            def _vals(t):
                return host_values[id(t)] if t is not None else None

            def _check_cu(name, vals, max_tok):
                if vals[0] < 0 or vals[-1] > max_tok:
                    raise ValueError(
                        f"{name} out of token bounds [0, {max_tok}]: start={vals[0]}, end={vals[-1]}"
                    )
                for i in range(batch):
                    if vals[i] < 0 or vals[i + 1] < vals[i] or vals[i + 1] > max_tok:
                        raise ValueError(
                            f"{name} must be monotonic within [0, {max_tok}], got {vals[i]}..{vals[i + 1]}"
                        )

            def _cumsum_checked(name, lens, max_len, max_tok):
                offsets = [0]
                total = 0
                for i, length in enumerate(lens):
                    li = int(length)
                    if li < 0 or li > max_len:
                        raise ValueError(f"{name}[{i}]={li} exceeds [0, {max_len}]")
                    total += li
                    offsets.append(total)
                if total > max_tok:
                    raise ValueError(f"sum({name})={total} exceeds allocated tokens {max_tok}")
                return offsets

            def _check_axis(name, lens, offsets, max_len, row_elems, total_elems):
                if offsets[0] < 0:
                    raise ValueError(f"cuDNN varlen SDPA requires non-negative {name} offsets, got {offsets[0]}")
                for i in range(batch):
                    length = int(lens[i])
                    start = int(offsets[i])
                    end = int(offsets[i + 1])
                    if length < 0 or length > max_len:
                        raise ValueError(
                            f"cuDNN varlen SDPA {name} seq_len[{i}]={length} exceeds [0, {max_len}]"
                        )
                    if start < 0 or end < start or end > total_elems:
                        raise ValueError(
                            f"cuDNN varlen SDPA {name} ragged_offset[{i}:{i + 2}]=({start}, {end}) "
                            f"out of bounds for {total_elems} elements"
                        )
                    if (start % row_elems) != 0 or (end % row_elems) != 0:
                        raise ValueError(
                            f"cuDNN varlen SDPA {name} ragged_offset[{i}:{i + 2}]=({start}, {end}) "
                            f"must align to token stride {row_elems}"
                        )
                    if start + length * row_elems > end:
                        raise ValueError(
                            f"cuDNN varlen SDPA {name} seq_len[{i}]={length} overflows segment "
                            f"({start}, {end}) with token stride {row_elems}"
                        )

            cuq_vals = _vals(orig_cuq)
            cukv_vals = _vals(orig_cukv)
            if cuq_vals is not None:
                _check_cu("cu_seqlens_q", cuq_vals, q_tok)
            if cukv_vals is not None:
                _check_cu("cu_seqlens_kv", cukv_vals, kv_tok)

            sq_vals = _vals(orig_sq)
            if sq_vals is None:
                sq_vals = [int(cuq_vals[i + 1]) - int(cuq_vals[i]) for i in range(batch)]
            rq_vals = _vals(orig_rq)
            if rq_vals is None:
                cu_q_src = cuq_vals if cuq_vals is not None else _cumsum_checked("seq_lens_q", sq_vals, max_q_i, q_tok)
                rq_vals = [int(c) * q_row for c in cu_q_src]

            skv_vals = _vals(orig_skv)
            if skv_vals is None:
                if cukv_vals is not None:
                    skv_vals = [int(cukv_vals[i + 1]) - int(cukv_vals[i]) for i in range(batch)]
                else:
                    skv_vals = sq_vals
            rkv_vals = _vals(orig_rkv)
            if rkv_vals is None:
                if cukv_vals is not None:
                    rkv_vals = [int(c) * kv_row for c in cukv_vals]
                elif not has_kv_meta:
                    if hk == h:
                        rkv_vals = rq_vals
                    else:
                        rkv_vals = []
                        for rv in rq_vals:
                            rvi = int(rv)
                            if rvi < 0 or (rvi % q_row) != 0 or (rvi // q_row) > kv_tok:
                                raise ValueError(
                                    f"cannot derive KV offsets from misaligned/out-of-range ragged_q={rvi}"
                                )
                            rkv_vals.append((rvi // q_row) * kv_row)
                else:
                    cu_kv_src = _cumsum_checked("seq_lens_kv", skv_vals, max_kv_i, kv_tok)
                    rkv_vals = [int(c) * kv_row for c in cu_kv_src]

            _check_axis("query", sq_vals, rq_vals, max_q_i, q_row, q_tok * q_row)
            _check_axis("kv", skv_vals, rkv_vals, max_kv_i, kv_row, kv_tok * kv_row)
            return sq_vals, skv_vals, rq_vals, rkv_vals

        ctx = dispatch_context(q)

        def _snapshot():
            return _build_varlen_meta_snapshot(
                ctx, orig_args, has_kv_meta, batch, max_q_i, max_kv_i,
                q_tok, kv_tok, h, hk, d,
            )

        cache_eligible = _varlen_cache_allowed(ctx, is_tracing)
        resolved = False
        store_spec = None
        if cache_eligible:
            before = _snapshot()
            lookup_key, all_guarded, _ = before
            if all_guarded:
                cached_meta = _lookup_varlen_cache(_VARLEN_META_CACHE, lookup_key, orig_args)
                if cached_meta is not None:
                    if _snapshot() == before:
                        seq_lens_q, seq_lens_kv, ragged_q, ragged_kv = cached_meta
                        resolved = True
                    else:
                        batch = _validate_native_meta_structure()
                        before = _snapshot()

        if cache_eligible and not resolved:
            # A lookup, host read or derived tensor sync can release the GIL.
            # Retry once from the live inputs, without caching a raced call.
            for attempt in range(2):
                if attempt:
                    seq_lens_q, seq_lens_kv, ragged_q, ragged_kv = orig_sq, orig_skv, orig_rq, orig_rkv
                pending = [t for t in supplied_vars if not t.is_finished]
                if pending:
                    jt.sync(pending)
                if pending or attempt:
                    batch = _validate_native_meta_structure()
                    before = _snapshot()

                host_values = _fetch_native_meta()
                # Check before indexing by batch. A rebind can shorten the arrays.
                if _snapshot() != before:
                    continue
                sq_vals, skv_vals, rq_vals, rkv_vals = _validate_native_meta_bundle(host_values)
                meta_key, all_guarded, guarded_flags = before
                val_cache_hit = False
                q_src = orig_cuq if orig_cuq is not None else (orig_sq if orig_sq is not None else orig_rq)
                kv_src = (
                    orig_cukv if orig_cukv is not None else
                    (orig_skv if orig_skv is not None else
                     (orig_rkv if orig_rkv is not None else
                      (orig_rq if (not has_kv_meta and orig_rq is not None) else q_src)))
                )
                need_sq = (orig_sq is None)
                need_rq = (orig_rq is None)
                need_skv = (orig_skv is None and orig_cukv is not None)
                share_rkv_with_rq = (orig_rkv is None and orig_cukv is None and not has_kv_meta and hk == h)
                need_rkv = (orig_rkv is None and not share_rkv_with_rq)
                has_missing_derived = (need_sq or need_rq or need_skv or need_rkv)

                if not all_guarded and not has_missing_derived:
                    # All dispatched values are already supplied. Keep the eager path.
                    break

                # For unguarded / externally-visible inputs (which can be mutated
                # via raw pointers or retained writable `.data` views without
                # bumping `_saved_storage_version()`), never mix live unguarded
                # dispatched tensors with host-derived offsets: materialize coherent
                # private immutable copies of unguarded dispatched slots too and
                # reuse them via `_VARLEN_DERIVED_VALUE_CACHE` on warm Tier 2 hits.
                sq_unguarded = (orig_sq is not None and not guarded_flags[0])
                rq_unguarded = (orig_rq is not None and not guarded_flags[2])
                skv_unguarded = (orig_skv is not None and not guarded_flags[3])
                rkv_unguarded = (orig_rkv is not None and not guarded_flags[5])

                mat_sq = need_sq or sq_unguarded
                mat_rq = need_rq or rq_unguarded
                share_skv_with_sq = (
                    (orig_skv is None and orig_cukv is None)
                    or (skv_unguarded and orig_skv is orig_sq)
                )
                mat_skv = need_skv or (skv_unguarded and not share_skv_with_sq)
                share_rkv_with_rq_eff = (
                    share_rkv_with_rq
                    or (rkv_unguarded and orig_rkv is orig_rq)
                )
                mat_rkv = need_rkv or (rkv_unguarded and not share_rkv_with_rq_eff)

                sq_src = orig_sq if orig_sq is not None else q_src
                rq_src = orig_rq if orig_rq is not None else q_src
                skv_src = orig_skv if orig_skv is not None else kv_src
                rkv_src = orig_rkv if orig_rkv is not None else kv_src

                if not all_guarded:
                    val_key = (
                        ctx.backend,
                        int(ctx.device_id),
                        _active_device_key(),
                        tuple(
                            None if t is None else (id(t), int(t.device_id), int(t.placement_backend))
                            for t in orig_args
                        ),
                        (id(sq_src), int(sq_src.device_id), int(sq_src.placement_backend)),
                        (id(rq_src), int(rq_src.device_id), int(rq_src.placement_backend)),
                        (id(skv_src), int(skv_src.device_id), int(skv_src.placement_backend)),
                        (id(rkv_src), int(rkv_src.device_id), int(rkv_src.placement_backend)),
                        mat_sq, mat_rq, mat_skv, mat_rkv,
                        share_skv_with_sq, share_rkv_with_rq_eff,
                        tuple(sq_vals) if mat_sq else (),
                        tuple(rq_vals) if mat_rq else (),
                        tuple(skv_vals) if mat_skv else (),
                        tuple(rkv_vals) if mat_rkv else (),
                    )
                    cached_val_meta = _lookup_varlen_cache(
                        _VARLEN_DERIVED_VALUE_CACHE, val_key, orig_args
                    )
                    if cached_val_meta is not None:
                        seq_lens_q, seq_lens_kv, ragged_q, ragged_kv = cached_val_meta
                        val_cache_hit = True
                if not val_cache_hit:
                    newly_derived = []
                    if mat_sq:
                        with _device_scope_like(sq_src, prefer_reference=True):
                            seq_lens_q = jt.array(sq_vals, dtype="int32")
                        newly_derived.append((sq_src, seq_lens_q))
                    if mat_rq:
                        with _device_scope_like(rq_src, prefer_reference=True):
                            ragged_q = jt.array(rq_vals, dtype="int32")
                        newly_derived.append((rq_src, ragged_q))
                    if share_skv_with_sq:
                        seq_lens_kv = seq_lens_q
                    elif mat_skv:
                        with _device_scope_like(skv_src, prefer_reference=True):
                            seq_lens_kv = jt.array(skv_vals, dtype="int32")
                        newly_derived.append((skv_src, seq_lens_kv))
                    if share_rkv_with_rq_eff:
                        ragged_kv = ragged_q
                    elif mat_rkv:
                        with _device_scope_like(rkv_src, prefer_reference=True):
                            ragged_kv = jt.array(rkv_vals, dtype="int32")
                        newly_derived.append((rkv_src, ragged_kv))
                    if newly_derived:
                        # Materialize tiny derived metadata buffers now so downstream
                        # backend metadata caches see finished guarded versions on call 1.
                        if all(src is newly_derived[0][0] for src, _ in newly_derived):
                            with _device_scope_like(newly_derived[0][0], prefer_reference=True):
                                jt.sync([v for _, v in newly_derived])
                        else:
                            for src, dvar in newly_derived:
                                with _device_scope_like(src, prefer_reference=True):
                                    jt.sync([dvar])
                if _snapshot() != before:
                    continue
                resolved = True
                if not attempt and all_guarded:
                    store_spec = (_VARLEN_META_CACHE, _VARLEN_META_CACHE_LIMIT, meta_key)
                elif not attempt and not val_cache_hit:
                    store_spec = (_VARLEN_DERIVED_VALUE_CACHE, _VARLEN_DERIVED_VALUE_CACHE_LIMIT, val_key)
                break
            else:
                raise ValueError("native varlen SDPA metadata changed repeatedly during validation")

        if not cache_eligible:
            if not is_tracing:
                _validate_native_meta_bundle()
            elif all(t.is_finished for t in supplied_vars):
                def _sig(t):
                    if t is None:
                        return None
                    ver = (
                        tuple(t._step_guarded_storage_version())
                        if hasattr(t, "_step_guarded_storage_version") else ()
                    )
                    return (id(t), t.var_ptr, ver, int(t._storage_offset()), tuple(int(s) for s in t._storage_strides()))

                native_key = (
                    "native_varlen_meta",
                    tuple(_sig(t) for t in orig_args),
                    batch, max_q_i, max_kv_i, q_tok, kv_tok, h, hk, d,
                )
                step_capture.validate_capture_leaves(
                    native_key, _validate_native_meta_bundle, watched_vars=supplied_vars
                )
            else:
                step_capture.validate_refused_now(
                    "dynamic varlen attention metadata requires eager validation",
                    _validate_native_meta_bundle,
                )

        if not resolved:
            def _cumsum_offsets(lens):
                cs64 = lens.int64().cumsum(0)
                return jt.concat([jt.zeros((1,), dtype="int32"), cs64.int32()], dim=0)

            if seq_lens_q is None:
                seq_lens_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).int32()
            if ragged_q is None:
                cu_q = cu_seqlens_q if cu_seqlens_q is not None else _cumsum_offsets(seq_lens_q)
                ragged_q = (cu_q.int64() * q_row).int32()

            if seq_lens_kv is None:
                if cu_seqlens_kv is not None:
                    seq_lens_kv = (cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]).int32()
                else:
                    seq_lens_kv = seq_lens_q
            if ragged_kv is None:
                if cu_seqlens_kv is not None:
                    ragged_kv = (cu_seqlens_kv.int64() * kv_row).int32()
                elif not has_kv_meta:
                    if hk == h:
                        ragged_kv = ragged_q
                    else:
                        ragged_kv = ((ragged_q.int64() // q_row) * kv_row).int32()
                else:
                    cu_kv = _cumsum_offsets(seq_lens_kv)
                    ragged_kv = (cu_kv.int64() * kv_row).int32()

        if is_tracing:
            derived_key = (
                "cudnn_varlen_meta",
                id(seq_lens_q), seq_lens_q.var_ptr,
                id(seq_lens_kv), seq_lens_kv.var_ptr,
                id(ragged_q), ragged_q.var_ptr,
                id(ragged_kv), ragged_kv.var_ptr,
                batch, max_q_i, max_kv_i, q_tok, kv_tok, h, hk, d,
            )
            step_capture.mark_replay_validated(derived_key)

        out = try_dispatch(
            "nn.varlen_scaled_dot_product_attention",
            q, k, v,
            seq_lens_q=seq_lens_q,
            seq_lens_kv=seq_lens_kv,
            ragged_q=ragged_q,
            ragged_kv=ragged_kv,
            max_seqlen_q=max_q_i,
            max_seqlen_kv=max_kv_i,
            scale=eff_scale,
            is_causal=causal,
        )
        if out is None:
            raise NotImplementedError(
                "native varlen_scaled_dot_product_attention is not supported for this device/input"
            )
        if store_spec is not None and _varlen_cache_allowed(ctx, is_tracing) and _snapshot() == before:
            _store_varlen_cache(
                *store_spec, orig_args,
                (seq_lens_q, seq_lens_kv, ragged_q, ragged_kv),
                supplied_vars,
            )
        return out
    if k is None:
        if qkvpacked_func is None:
            raise ValueError("qkvpacked_func is required for packed QKV")
        q_flat, _, max_q, cu_q, restore = _prepare_varlen(q, q_lengths, 3, tensor_factory)
        out = qkvpacked_func(q_flat, cu_q, max_q)
        return _restore_dense(out, restore)

    q_flat, q_normalized, max_q, cu_q, restore = _prepare_varlen(q, q_lengths, 2, tensor_factory)
    if v is None:
        if kvpacked_func is None:
            raise ValueError("kvpacked_func is required for packed KV")
        k_flat, kv_normalized, max_kv, cu_kv, _ = _prepare_varlen(k, kv_lengths, 3, tensor_factory)
        if len(q_normalized) != len(kv_normalized):
            raise ValueError("q_lengths and kv_lengths must describe the same number of sequences")
        if q_normalized == kv_normalized:
            cu_kv = cu_q
        out = kvpacked_func(q_flat, k_flat, cu_q, cu_kv, max_q, max_kv)
        return _restore_dense(out, restore)

    if varlen_func is None:
        raise ValueError("varlen_func is required for separate Q/K/V")
    k_flat, kv_normalized, max_kv, cu_kv, _ = _prepare_varlen(k, kv_lengths, 2, tensor_factory)
    if len(q_normalized) != len(kv_normalized):
        raise ValueError("q_lengths and kv_lengths must describe the same number of sequences")
    v_flat, v_normalized, _, _, _ = _prepare_varlen(v, kv_lengths, 2, tensor_factory)
    if kv_normalized != v_normalized:
        raise ValueError("k and v sequence lengths must match")
    if q_normalized == kv_normalized:
        cu_kv = cu_q
    out = varlen_func(q_flat, k_flat, v_flat, cu_q, cu_kv, max_q, max_kv)
    return _restore_dense(out, restore)


__all__ = [
    "MultiheadAttention",
    "baddbmm",
    "cumulative_sequence_lengths",
    "multi_head_attention_forward",
    "pad",
    "scaled_dot_product_attention",
    "sequence_lengths",
    "varlen_scaled_dot_product_attention",
]
