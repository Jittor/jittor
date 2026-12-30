"""Paged attention with natural-log LSE, sliding window, softcap, and separate KV caches.

Provides two general-purpose public primitives with portable CPU (including
differentiable autograd) and native CUDA implementations:

- ``reshape_and_cache_separate``: write ``[tokens, kv_heads, head_dim]`` key
  and value tensors into two separate 4D paged caches (``"nhd"`` or ``"hnd"``).
- ``paged_attention_lse``: paged GQA/MQA attention over separate 4D
  ``(key_cache, value_cache)`` tensors supporting bottom-right causal alignment,
  per-request ``dynamic_causal``, symmetric/asymmetric ``window_size``, stable
  FP32 ``tanh`` ``softcap``, natural-log ``float32`` LSE ``[num_heads, total_tokens]``,
  and optional preallocated ``out``.
"""

import math
import numpy as np

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import select_kernel

_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_INT_DTYPES = ("int32", "int64")
_MASK_DTYPES = ("bool", "uint8", "int8", "int32", "int64")
_VALID_LAYOUTS = ("auto", "nhd", "hnd")
_PROVABLY_FRESH_PRODUCERS = frozenset((
    "array",
    "empty",
    "copy",
    "contiguous",
    "device_copy",
    "concat",
    "matmul",
    "reduce",
    "random",
    "index",
    "reindex",
    "reindex_reduce",
    "where",
))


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
        import jittor.backends.cuda.kernels.nn.paged_attention_lse_cuda  # noqa: F401


def _to_int64_numpy(var):
    v = var.detach().int64()
    v.sync(False, False)
    return np.ascontiguousarray(v.numpy(), dtype=np.int64)


def _to_bool_numpy(var):
    v = var.detach().bool()
    v.sync(False, False)
    return np.ascontiguousarray(v.numpy(), dtype=np.bool_)


def _storage_token_identity(tensor):
    try:
        info = tensor._saved_storage_version()
        if len(info) >= 2:
            return int(info[1])
    except Exception:
        pass
    return None


def _is_pending_shared_storage(tensor):
    """Return True when an unmaterialized tensor may alias existing storage via share_with."""
    if bool(getattr(tensor, "is_finished", False)):
        return False
    if int(getattr(tensor, "_mem_ptr_now", 0) or 0) != 0:
        return False
    try:
        prod = tensor._producer_name()
    except Exception:
        return True
    if prod in _PROVABLY_FRESH_PRODUCERS:
        return False
    if prod == "broadcast_to":
        try:
            return bool(tensor._producer_is_view())
        except Exception:
            return True
    return True


def _var_identity_key(tensor):
    vid = getattr(tensor, "id", None)
    vptr = getattr(tensor, "var_ptr", None)
    if vid is not None or vptr is not None:
        return (int(vid) if vid is not None else -1, int(vptr) if vptr is not None else -1)
    return ("py", id(tensor))


def _physical_layout(tensor):
    """Return ``(ptr, shape, byte_strides, dsize)`` for a materialized tensor, or None."""
    ptr = int(getattr(tensor, "_mem_ptr_now", 0) or 0)
    if ptr <= 0:
        return None
    try:
        numel = int(tensor.numel())
        nbytes = int(tensor.nbytes)
    except Exception:
        return None
    if numel <= 0 or nbytes <= 0:
        return None
    dsize = nbytes // numel
    if dsize <= 0:
        return None
    try:
        shape = tuple(int(s) for s in tensor.shape)
        strides = tuple(int(s) for s in tensor._storage_strides())
    except Exception:
        return None
    if len(shape) != len(strides):
        return None
    byte_strides = tuple(s * dsize for s in strides)
    return (ptr, shape, byte_strides, dsize)


def _layout_bounding_span(layout):
    ptr, shape, bstrides, dsize = layout
    lo_d = 0
    hi_d = 0
    for dim, bs in zip(shape, bstrides):
        if dim > 1:
            delta = (dim - 1) * bs
            if delta < 0:
                lo_d += delta
            else:
                hi_d += delta
    return (ptr + lo_d, ptr + hi_d + dsize)


def _physical_byte_span(tensor):
    """Return ``(span_or_none, unknown_span)`` covering all physical bytes touched by ``tensor``."""
    ptr = int(getattr(tensor, "_mem_ptr_now", 0) or 0)
    if ptr <= 0:
        return None, False
    layout = _physical_layout(tensor)
    if layout is not None:
        return _layout_bounding_span(layout), False
    try:
        numel = int(tensor.numel())
        nbytes = int(tensor.nbytes)
    except Exception:
        return None, True
    if numel <= 0 or nbytes <= 0:
        return None, False
    try:
        is_contig = bool(tensor._storage_is_contiguous())
    except Exception:
        return None, True
    return ((ptr, ptr + nbytes), False) if is_contig else (None, True)


def _collect_storage_info(tensor):
    """Collect storage tokens, native var keys, physical spans, and pending-shared flag."""
    tokens = set()
    var_keys = set()
    spans = []
    pending_shared = False
    queue = [tensor]
    seen = set()
    while queue:
        cur = queue.pop()
        if cur is None:
            continue
        vkey = _var_identity_key(cur)
        if vkey in seen:
            continue
        seen.add(vkey)
        var_keys.add(vkey)
        tok = _storage_token_identity(cur)
        if tok is not None:
            tokens.add(tok)
        ptr = int(getattr(cur, "_mem_ptr_now", 0) or 0)
        if ptr > 0:
            span, unknown_span = _physical_byte_span(cur)
            if span is not None:
                spans.append(span)
            if unknown_span:
                pending_shared = True
        else:
            is_view_prod = False
            if not bool(getattr(cur, "is_finished", False)):
                try:
                    is_view_prod = bool(cur._producer_is_view())
                except Exception:
                    is_view_prod = False
            if not is_view_prod and _is_pending_shared_storage(cur):
                pending_shared = True

        base = getattr(cur, "_base", None)
        if base is not None:
            queue.append(base)
        for meth in ("_storage_view_base_object", "_view_base_object"):
            fn = getattr(cur, meth, None)
            if fn is not None:
                try:
                    cand = fn()
                except Exception:
                    cand = None
                if cand is not None:
                    queue.append(cand)
        if not bool(getattr(cur, "is_finished", False)):
            try:
                if cur._producer_is_view():
                    inp0 = cur._input(0)
                    if inp0 is not None:
                        queue.append(inp0)
            except Exception:
                pass
    return tokens, var_keys, spans, pending_shared


def _spans_overlap(spans_a, spans_b):
    for a0, a1 in spans_a:
        for b0, b1 in spans_b:
            if a0 < b1 and b0 < a1:
                return True
    return False


def _strided_layouts_disjoint(la, lb):
    """Return True only when two physical strided layouts are mathematically disjoint."""
    a0, a1 = _layout_bounding_span(la)
    b0, b1 = _layout_bounding_span(lb)
    if a1 <= b0 or b1 <= a0:
        return True
    ptr_a, shape_a, bs_a, ds_a = la
    ptr_b, shape_b, bs_b, ds_b = lb
    for dim, bs in zip(shape_a, bs_a):
        if dim > 1 and bs <= 0:
            return False
    for dim, bs in zip(shape_b, bs_b):
        if dim > 1 and bs <= 0:
            return False

    # 1. Common stride GCD residue proof (interleaved elements)
    g = 0
    for dim, bs in list(zip(shape_a, bs_a)) + list(zip(shape_b, bs_b)):
        if dim > 1:
            g = math.gcd(g, bs)
    if g > 0 and ds_a < g and ds_b < g:
        ra = ptr_a % g
        rb = ptr_b % g
        if ((rb - ra) % g) >= ds_a and ((ra - rb) % g) >= ds_b:
            return True

    # 2. Periodic outer stride residue-arc proof (e.g. pool[:, 0] vs pool[:, 1])
    periods = sorted(
        {bs for dim, bs in list(zip(shape_a, bs_a)) + list(zip(shape_b, bs_b)) if dim > 1},
        reverse=True,
    )
    for period in periods:
        inner_a = ds_a
        ok = True
        for dim, bs in zip(shape_a, bs_a):
            if dim > 1 and (bs % period) != 0:
                inner_a += (dim - 1) * bs
                if inner_a >= period:
                    ok = False
                    break
        if not ok or inner_a >= period:
            continue
        inner_b = ds_b
        for dim, bs in zip(shape_b, bs_b):
            if dim > 1 and (bs % period) != 0:
                inner_b += (dim - 1) * bs
                if inner_b >= period:
                    ok = False
                    break
        if not ok or inner_b >= period:
            continue
        ra = ptr_a % period
        rb = ptr_b % period
        if ((rb - ra) % period) >= inner_a and ((ra - rb) % period) >= inner_b:
            return True
    return False


def _is_physical_view_or_root(tensor):
    """Return True if ``tensor`` is a root allocation or a physical storage view."""
    try:
        if tensor._is_view() and not tensor._storage_view_is_physical():
            return False
    except Exception:
        return False
    return True


def _tensors_may_overlap(a, b, jt=None):
    """Return True when two Vars may share overlapping physical storage."""
    if a is b:
        return True
    ta, ka, sa, pa = _collect_storage_info(a)
    tb, kb, sb, pb = _collect_storage_info(b)

    keep_graph = int(getattr(jt.flags, "keep_graph", 0)) if jt is not None else 0
    if (pa or pb) and keep_graph != 2:
        if pa:
            a.sync(False, False)
            ta, ka, sa, pa = _collect_storage_info(a)
        if pb:
            b.sync(False, False)
            tb, kb, sb, pb = _collect_storage_info(b)

    may_share = (
        bool(ka & kb)
        or bool(ta & tb)
        or _spans_overlap(sa, sb)
        or (pa and (bool(sb) or pb))
        or (pb and bool(sa))
    )
    if not may_share:
        return False
    if pa or pb:
        return True

    # Both tensors may share a parent allocation (e.g. pool[:, 0] vs pool[:, 1]).
    # Materialize lazy views when permitted so exact physical pointers/strides
    # can prove element-level disjointness without false positives or false negatives.
    la = _physical_layout(a)
    lb = _physical_layout(b)
    if (la is None or lb is None) and keep_graph != 2:
        if la is None:
            a.sync(False, False)
            la = _physical_layout(a)
        if lb is None:
            b.sync(False, False)
            lb = _physical_layout(b)
    if la is not None and lb is not None:
        if _is_physical_view_or_root(a) and _is_physical_view_or_root(b):
            if _strided_layouts_disjoint(la, lb):
                return False
    return True


def _strides_are_non_overlapping(shape, strides):
    """Exact overlap check matching ``src/ops/composite/strided_view_op.cc``."""
    dims = []
    for d, s in zip(shape, strides):
        if d == 0:
            return True
        if d > 1:
            if s == 0:
                return False
            dims.append((abs(s), d))
    dims.sort()
    span = 1
    non_overlapping = True
    for st, sz in dims:
        if st < span:
            non_overlapping = False
        span += (sz - 1) * st
    if non_overlapping:
        return True
    # Exact modular-residue peeling for 3-D+ layouts
    while len(dims) >= 3:
        st_last = dims[-1][0]
        inner_span = 1
        small_numel = 1
        small_fits = True
        for st, sz in dims[:-1]:
            inner_span += (sz - 1) * st
            if small_numel > 65536 // sz:
                small_fits = False
            else:
                small_numel *= sz
        if st_last >= inner_span:
            dims.pop()
            continue
        if not small_fits:
            break
        exact_offs = set()
        residues = set()
        residues_distinct = True
        for i in range(small_numel):
            rem = i
            off = 0
            for st, sz in dims[:-1]:
                off += (rem % sz) * st
                rem //= sz
            if off in exact_offs:
                return False
            exact_offs.add(off)
            res = off % st_last
            if res in residues:
                residues_distinct = False
            else:
                residues.add(res)
        if residues_distinct:
            return True
        break
    if len(dims) == 2:
        (st0, sz0), (st1, sz1) = dims
        g = math.gcd(st0, st1)
        return not (st1 // g < sz0 and st0 // g < sz1)
    if len(dims) <= 1:
        return True
    active_span = 1
    active_numel = 1
    for st, sz in dims:
        active_span += (sz - 1) * st
        active_numel *= sz
    if active_numel > active_span:
        return False
    # Exact uniqueness check for remaining small 3-D+ layouts; fail-closed if too large.
    if active_numel > (1 << 20):
        return False
    seen = set()
    for i in range(active_numel):
        rem = i
        off = 0
        for st, sz in dims:
            off += (rem % sz) * st
            rem //= sz
        if off in seen:
            return False
        seen.add(off)
    return True


def _validate_writable_destination(target, name):
    """Validate upfront that ``target`` is a non-overlapping writable view or root."""
    try:
        if target._is_view() and not target._storage_view_is_physical():
            raise ValueError("%s is not a writable physical storage view" % name)
        if not bool(getattr(target, "is_finished", False)) and target._producer_is_view():
            prod = target._producer_name()
            if prod == "broadcast_to":
                raise ValueError("%s has internal storage overlap (expanded view)" % name)
    except ValueError:
        raise
    except (AttributeError, RuntimeError, TypeError) as exc:
        raise ValueError("%s storage view metadata could not be verified: %s" % (name, exc)) from exc
    try:
        shape = tuple(int(s) for s in target.shape)
        strides = tuple(int(s) for s in target._storage_strides())
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("%s storage strides could not be inspected: %s" % (name, exc)) from exc
    if 0 in shape:
        return
    if len(shape) != len(strides):
        raise ValueError("%s storage stride rank mismatch" % name)
    if not _strides_are_non_overlapping(shape, strides):
        raise ValueError("%s has overlapping storage strides" % name)


def _write_storage_preserving(target, source, jt):
    """Write ``source`` into ``target``'s existing physical storage preserving lazy readers."""
    with jt.no_grad():
        if not target._copy_view_into(source):
            target._copy_into(source)


def _resolve_separate_layout(cache_shape, layout, *, num_kv_heads=None,
                             num_heads=None, head_dim=None):
    """Resolve ``(resolved_layout, num_blocks, block_size, kv_heads, head_dim)``."""
    if layout not in _VALID_LAYOUTS:
        raise ValueError("layout must be one of %r, got %r" % (_VALID_LAYOUTS, layout))
    if len(cache_shape) != 4:
        raise ValueError("separate KV cache must be 4D, got %r" % (cache_shape,))
    num_blocks, d1, d2, dim = cache_shape
    if num_blocks < 0 or d1 <= 0 or d2 <= 0 or dim <= 0:
        raise ValueError("invalid 4D KV cache shape %r" % (cache_shape,))
    if head_dim is not None and dim != head_dim:
        raise ValueError(
            "cache head_dim %d does not match expected head_dim %d" % (dim, head_dim)
        )
    if layout == "auto":
        if num_kv_heads is not None:
            can_nhd = (d2 == num_kv_heads)
            can_hnd = (d1 == num_kv_heads)
        elif num_heads is not None:
            if num_heads <= 0:
                raise ValueError("num_heads must be positive")
            can_nhd = (num_heads % d2 == 0)
            can_hnd = (num_heads % d1 == 0)
        else:
            raise ValueError("cannot infer cache layout without head count")
        if can_nhd and can_hnd:
            raise ValueError(
                "ambiguous 4D cache layout for shape %r; pass layout='nhd' or layout='hnd'"
                % (cache_shape,)
            )
        if can_nhd:
            resolved = "nhd"
        elif can_hnd:
            resolved = "hnd"
        else:
            raise ValueError("cache shape %r does not match head count" % (cache_shape,))
    else:
        resolved = layout

    if resolved == "nhd":
        block_size, kv_heads = d1, d2
    else:
        kv_heads, block_size = d1, d2

    if num_kv_heads is not None and kv_heads != num_kv_heads:
        raise ValueError(
            "cache kv_heads %d does not match input kv_heads %d" % (kv_heads, num_kv_heads)
        )
    if num_heads is not None and (num_heads <= 0 or num_heads % kv_heads != 0):
        raise ValueError(
            "num_heads %d must be a positive multiple of kv_heads %d" % (num_heads, kv_heads)
        )
    return resolved, num_blocks, block_size, kv_heads, dim


def _empty_grad_zero(sources, shape, dtype, needs_grad, ref, jt):
    with _device_scope_like(ref, prefer_reference=True), jt.flag_scope(amp_reg=0):
        out = jt.zeros(shape, dtype=dtype)
        if needs_grad:
            for src in sources:
                if bool(src.requires_grad):
                    ez = src.reshape((-1,))[:0].sum().cast(dtype)
                    out = out + ez.reshape((1,) * len(shape)).broadcast(shape)
        else:
            out = out.stop_grad()
        return out


def reshape_and_cache_separate(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    *,
    layout="auto",
    inplace=True,
):
    """Write ``key`` and ``value`` into two separate 4D paged KV caches.

    Supported layouts:
    - ``"nhd"``: ``[num_blocks, block_size, num_kv_heads, head_dim]``
    - ``"hnd"``: ``[num_blocks, num_kv_heads, block_size, head_dim]``
    - ``"auto"``: inferred when unambiguous from ``key.shape[1]``

    Negative or out-of-range entries in ``slot_mapping`` are ignored. Duplicate
    valid slots within one call follow deterministic last-token-wins order on
    both CPU and CUDA.

    When ``inplace=False``, leaves ``key_cache`` and ``value_cache`` unmodified
    and returns fresh updated copies.
    """
    jt = _jt()
    _check_var(key, "key", jt)
    _check_var(value, "value", jt)
    _check_var(key_cache, "key_cache", jt)
    _check_var(value_cache, "value_cache", jt)
    _check_var(slot_mapping, "slot_mapping", jt)
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool")

    dtype = _dtype_name(key.dtype)
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("key dtype must be one of %r, got %s" % (_FLOAT_DTYPES, dtype))
    if any(_dtype_name(t.dtype) != dtype for t in (value, key_cache, value_cache)):
        raise ValueError("key, value, key_cache, and value_cache must have matching dtypes")
    if _dtype_name(slot_mapping.dtype) not in _INT_DTYPES:
        raise ValueError("slot_mapping must be int32 or int64")

    k_shape = tuple(int(s) for s in key.shape)
    v_shape = tuple(int(s) for s in value.shape)
    kc_shape = tuple(int(s) for s in key_cache.shape)
    vc_shape = tuple(int(s) for s in value_cache.shape)
    s_shape = tuple(int(s) for s in slot_mapping.shape)
    if len(k_shape) != 3 or v_shape != k_shape:
        raise ValueError(
            "key and value must have matching 3D shape [tokens, kv_heads, head_dim], "
            "got %r and %r" % (k_shape, v_shape)
        )
    if kc_shape != vc_shape:
        raise ValueError(
            "key_cache and value_cache must have identical shapes, got %r and %r"
            % (kc_shape, vc_shape)
        )
    num_tokens, kv_heads, head_dim = k_shape
    if kv_heads <= 0 or head_dim <= 0:
        raise ValueError("kv_heads and head_dim must be positive")
    resolved, num_blocks, block_size, _kh, _dim = _resolve_separate_layout(
        kc_shape, layout, num_kv_heads=kv_heads, head_dim=head_dim
    )
    if len(s_shape) != 1 or s_shape[0] != num_tokens:
        raise ValueError(
            "slot_mapping must be 1D [%d], got %r" % (num_tokens, s_shape)
        )

    if inplace:
        if (not jt.flags.no_grad) and (bool(key_cache.requires_grad) or bool(value_cache.requires_grad)):
            raise RuntimeError(
                "in-place reshape_and_cache_separate does not support trainable caches outside jt.no_grad()"
            )
        _validate_writable_destination(key_cache, "key_cache")
        _validate_writable_destination(value_cache, "value_cache")
        if _tensors_may_overlap(key_cache, value_cache, jt):
            raise ValueError("key_cache and value_cache must not overlap in storage")
        k_target, v_target = key_cache, value_cache
    else:
        with _device_scope_like(key_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
            k_target = key_cache.clone().stop_grad()
            v_target = value_cache.clone().stop_grad()

    if num_tokens == 0 or num_blocks == 0:
        return (k_target, v_target) if inplace else (k_target.stop_grad(), v_target.stop_grad())

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel(
        "nn.reshape_and_cache_separate_cuda",
        key,
        value,
        k_target,
        v_target,
        slot_mapping,
    )
    if kernel is not None:
        res = kernel(
            key,
            value,
            k_target,
            v_target,
            slot_mapping,
            layout=resolved,
        )
        if res is not None:
            return res if inplace else (res[0].stop_grad(), res[1].stop_grad())

    # Snapshot key, value, and caches before per-row updates so inputs aliasing
    # either cache cannot race, and commit back via storage-preserving copy when
    # inplace=True so external DLPack / strided pool buffers keep their pointers.
    with _device_scope_like(k_target, prefer_reference=True), jt.flag_scope(amp_reg=0), jt.no_grad():
        key_src = key.detach().clone()
        val_src = value.detach().clone()
        k_buf = k_target.detach().clone() if inplace else k_target
        v_buf = v_target.detach().clone() if inplace else v_target
        key_src.sync(False, False)
        val_src.sync(False, False)
        slots = _to_int64_numpy(slot_mapping)
        slot_capacity = num_blocks * block_size
        for tok in range(num_tokens):
            slot = int(slots[tok])
            if slot < 0 or slot >= slot_capacity:
                continue
            block, offset = divmod(slot, block_size)
            if resolved == "nhd":
                k_buf[block, offset] = key_src[tok]
                v_buf[block, offset] = val_src[tok]
            else:
                k_buf[block, :, offset, :] = key_src[tok]
                v_buf[block, :, offset, :] = val_src[tok]
        if inplace:
            _write_storage_preserving(k_target, k_buf, jt)
            _write_storage_preserving(v_target, v_buf, jt)
    return (k_target, v_target) if inplace else (k_target.stop_grad(), v_target.stop_grad())


def paged_attention_lse(
    query,
    key_cache,
    value_cache,
    cu_seqlens_q,
    seq_lens,
    block_table,
    *,
    scale=None,
    causal=True,
    window_size=(-1, -1),
    softcap=0.0,
    return_lse=False,
    layout="nhd",
    dynamic_causal=None,
    out=None,
    check_bounds=False,
):
    """Paged GQA/MQA attention over separate 4D ``(key_cache, value_cache)``.

    Parameters
    ----------
    query : jt.Var
        Packed query tensor ``[total_tokens, num_heads, head_dim]``.
    key_cache, value_cache : jt.Var
        Separate 4D paged caches of matching shape and dtype:
        - ``layout="nhd"``: ``[num_blocks, block_size, num_kv_heads, head_dim]``
        - ``layout="hnd"``: ``[num_blocks, num_kv_heads, block_size, head_dim]``
    cu_seqlens_q : jt.Var
        1D ``[num_reqs + 1]`` cumulative query token offsets (int32 or int64).
    seq_lens : jt.Var
        1D ``[num_reqs]`` key/value context lengths per request (int32 or int64).
    block_table : jt.Var
        2D ``[num_reqs, max_blocks]`` physical page IDs per request (int32 or int64).
    scale : float, optional
        Attention logit scale; defaults to ``head_dim ** -0.5``.
    causal : bool, default True
        Use bottom-right causal alignment (``k_pos <= q_pos + seq_len - q_len``).
    window_size : tuple of (int, int), default (-1, -1)
        Local sliding window ``(left, right)`` where ``-1`` means unbounded.
    softcap : float, default 0.0
        Non-negative logit soft-cap: ``softcap * tanh(score / softcap)`` in FP32.
    return_lse : bool, default False
        When True, return ``(output, lse)`` where ``lse`` has shape
        ``[num_heads, total_tokens]`` and detached ``float32`` natural-log values.
        Rows with no visible keys emit ``+inf`` in ``lse`` (the standard
        FlashAttention/FlashInfer empty-context sentinel; callers combining
        with ``merge_attn_states`` should map empty-context ``+inf`` to ``-inf``
        where required). ``lse`` is always detached even when ``output``
        requires gradients.
    layout : str, default "nhd"
        Cache layout: ``"nhd"``, ``"hnd"``, or ``"auto"``.
    dynamic_causal : jt.Var, optional
        1D ``[num_reqs]`` boolean/integer mask overriding ``causal`` per request.
    out : jt.Var, optional
        Preallocated output buffer matching ``query.shape`` and ``query.dtype``.
        Must not overlap any input tensor.
    check_bounds : bool, default False
        When True, validate host metadata ranges (``cu_seqlens_q`` monotonicity
        and endpoints, non-negative ``seq_lens``, and active page IDs in
        ``[0, num_blocks)``) before modifying ``out``.
    """
    jt = _jt()
    _check_var(query, "query", jt)
    _check_var(key_cache, "key_cache", jt)
    _check_var(value_cache, "value_cache", jt)
    _check_var(cu_seqlens_q, "cu_seqlens_q", jt)
    _check_var(seq_lens, "seq_lens", jt)
    _check_var(block_table, "block_table", jt)
    if dynamic_causal is not None:
        _check_var(dynamic_causal, "dynamic_causal", jt)
    if out is not None:
        _check_var(out, "out", jt)

    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    if not isinstance(return_lse, bool):
        raise TypeError("return_lse must be a bool")
    if not isinstance(check_bounds, bool):
        raise TypeError("check_bounds must be a bool")

    if window_size is None:
        win_left, win_right = -1, -1
    else:
        if not isinstance(window_size, (tuple, list)) or len(window_size) != 2:
            raise ValueError("window_size must be a 2-tuple of ints (left, right)")
        if not _is_int(window_size[0]) or not _is_int(window_size[1]):
            raise ValueError("window_size entries must be ints")
        win_left, win_right = int(window_size[0]), int(window_size[1])
        if win_left < -1 or win_right < -1:
            raise ValueError("window_size entries must be >= -1")

    if isinstance(softcap, bool) or not isinstance(softcap, (int, float)):
        raise TypeError("softcap must be a non-negative finite float")
    softcap_f = float(softcap)
    if not math.isfinite(softcap_f) or softcap_f < 0.0:
        raise ValueError("softcap must be a non-negative finite float")

    q_dtype = _dtype_name(query.dtype)
    if q_dtype not in _FLOAT_DTYPES:
        raise ValueError("query dtype must be one of %r, got %s" % (_FLOAT_DTYPES, q_dtype))
    if _dtype_name(key_cache.dtype) != q_dtype or _dtype_name(value_cache.dtype) != q_dtype:
        raise ValueError("query, key_cache, and value_cache must have matching dtypes")
    if any(_dtype_name(t.dtype) not in _INT_DTYPES for t in (cu_seqlens_q, seq_lens, block_table)):
        raise ValueError("cu_seqlens_q, seq_lens, and block_table must be int32 or int64")
    if dynamic_causal is not None and _dtype_name(dynamic_causal.dtype) not in _MASK_DTYPES:
        raise ValueError("dynamic_causal must be bool or integer dtype")

    q_shape = tuple(int(s) for s in query.shape)
    kc_shape = tuple(int(s) for s in key_cache.shape)
    vc_shape = tuple(int(s) for s in value_cache.shape)
    if len(q_shape) != 3:
        raise ValueError("query must be 3D [total_tokens, num_heads, head_dim], got %r" % (q_shape,))
    total_tokens, num_heads, head_dim = q_shape
    if num_heads <= 0 or head_dim <= 0:
        raise ValueError("num_heads and head_dim must be positive")
    if kc_shape != vc_shape:
        raise ValueError("key_cache and value_cache must have identical shapes")
    resolved, num_blocks, block_size, kv_heads, _dim = _resolve_separate_layout(
        kc_shape, layout, num_heads=num_heads, head_dim=head_dim
    )

    if scale is None:
        scale_f = float(head_dim ** -0.5)
    else:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise TypeError("scale must be a finite float or None")
        scale_f = float(scale)
        if not math.isfinite(scale_f):
            raise ValueError("scale must be finite")

    cu_shape = tuple(int(s) for s in cu_seqlens_q.shape)
    sl_shape = tuple(int(s) for s in seq_lens.shape)
    bt_shape = tuple(int(s) for s in block_table.shape)
    if len(cu_shape) != 1 or cu_shape[0] < 1:
        raise ValueError("cu_seqlens_q must be non-empty 1D [num_reqs + 1]")
    num_reqs = cu_shape[0] - 1
    if len(sl_shape) != 1 or sl_shape[0] != num_reqs:
        raise ValueError("seq_lens must be 1D [%d], got %r" % (num_reqs, sl_shape))
    if len(bt_shape) != 2 or bt_shape[0] != num_reqs:
        raise ValueError("block_table must be 2D [%d, max_blocks], got %r" % (num_reqs, bt_shape))
    max_blocks = bt_shape[1]
    if dynamic_causal is not None:
        dc_shape = tuple(int(s) for s in dynamic_causal.shape)
        if len(dc_shape) != 1 or dc_shape[0] != num_reqs:
            raise ValueError("dynamic_causal must be 1D [%d], got %r" % (num_reqs, dc_shape))

    if out is not None:
        if tuple(int(s) for s in out.shape) != q_shape or _dtype_name(out.dtype) != q_dtype:
            raise ValueError("out must match query shape %r and dtype %s" % (q_shape, q_dtype))
        if (not jt.flags.no_grad) and bool(out.requires_grad):
            raise ValueError("paged_attention_lse does not support trainable preallocated out outside jt.no_grad()")
        _validate_writable_destination(out, "out")
        all_inputs = (query, key_cache, value_cache, cu_seqlens_q, seq_lens, block_table)
        if dynamic_causal is not None:
            all_inputs = all_inputs + (dynamic_causal,)
        for inp in all_inputs:
            if _tensors_may_overlap(out, inp, jt):
                raise ValueError("paged_attention_lse out must not overlap any input tensor")

    needs_grad = (not jt.flags.no_grad) and any(
        bool(t.requires_grad) for t in (query, key_cache, value_cache)
    )
    if out is not None and needs_grad:
        raise ValueError("paged_attention_lse does not support preallocated out with autograd")

    host_cu = None
    host_sl = None
    host_bt = None
    if check_bounds:
        host_cu = _to_int64_numpy(cu_seqlens_q)
        host_sl = _to_int64_numpy(seq_lens)
        host_bt = _to_int64_numpy(block_table)
        if (
            int(host_cu[0]) != 0
            or int(host_cu[-1]) != total_tokens
            or (num_reqs > 0 and bool(np.any(host_cu[1:] < host_cu[:-1])))
            or (num_reqs > 0 and bool(np.any(host_sl < 0)))
        ):
            raise ValueError("invalid paged_attention_lse cu_seqlens_q or seq_lens metadata")
        for r in range(num_reqs):
            q_len = int(host_cu[r + 1]) - int(host_cu[r])
            k_len = int(host_sl[r])
            if q_len == 0 or k_len == 0:
                continue
            needed_blocks = (k_len + block_size - 1) // block_size
            if needed_blocks > max_blocks:
                raise ValueError(
                    "request %d requires %d blocks but block_table has %d columns"
                    % (r, needed_blocks, max_blocks)
                )
            active_pages = host_bt[r, :needed_blocks]
            if bool(np.any(active_pages < 0)) or bool(np.any(active_pages >= num_blocks)):
                raise ValueError("invalid page index in block_table for request %d" % r)

    if total_tokens == 0:
        if out is not None:
            empty_out = out
        else:
            empty_out = _empty_grad_zero(
                (query, key_cache, value_cache), q_shape, q_dtype, needs_grad, query, jt
            )
        if return_lse:
            with _device_scope_like(query, prefer_reference=True), jt.flag_scope(amp_reg=0):
                empty_lse = jt.empty((num_heads, 0), dtype="float32").stop_grad()
            return empty_out, empty_lse
        return empty_out

    if not needs_grad:
        _maybe_load_cuda_kernels(jt)
        dispatch_args = (
            query, key_cache, value_cache, cu_seqlens_q, seq_lens, block_table,
            dynamic_causal, out,
        )
        kernel = select_kernel(
            "nn.paged_attention_lse_cuda",
            *[t for t in dispatch_args if t is not None],
        )
        if kernel is not None:
            res = kernel(
                query,
                key_cache,
                value_cache,
                cu_seqlens_q,
                seq_lens,
                block_table,
                scale=scale_f,
                causal=causal,
                window_left=win_left,
                window_right=win_right,
                softcap=softcap_f,
                return_lse=return_lse,
                layout=resolved,
                dynamic_causal=dynamic_causal,
                out=out,
            )
            if res is not None:
                return res

    # Portable CPU / differentiable autograd implementation (FP32 accumulation,
    # exact bottom-right causal alignment, sliding window, FP32 tanh softcap,
    # and +inf LSE / zero output on rows with no visible keys).
    cu_np = host_cu if host_cu is not None else _to_int64_numpy(cu_seqlens_q)
    sl_np = host_sl if host_sl is not None else _to_int64_numpy(seq_lens)
    bt_np = host_bt if host_bt is not None else _to_int64_numpy(block_table)
    dc_np = _to_bool_numpy(dynamic_causal) if dynamic_causal is not None else None

    repeats = num_heads // kv_heads
    acc_dtype = "float64" if q_dtype == "float64" else "float32"

    with _device_scope_like(query, prefer_reference=True), jt.flag_scope(amp_reg=0):
        q_acc = query.cast(acc_dtype)
        k_acc = key_cache.cast(acc_dtype)
        v_acc = value_cache.cast(acc_dtype)

        out_chunks = []
        lse_chunks = [] if return_lse else None
        covered_tokens = 0

        for r in range(num_reqs):
            q_start = int(cu_np[r])
            q_end = int(cu_np[r + 1])
            q_len = q_end - q_start
            if q_len <= 0:
                continue
            q_lo = max(0, min(q_start, total_tokens))
            q_hi = max(q_lo, min(q_end, total_tokens))
            span_q = q_hi - q_lo
            if span_q <= 0:
                continue
            covered_tokens += span_q

            k_len = max(0, int(sl_np[r]))
            req_causal = bool(dc_np[r]) if dc_np is not None else causal
            q_slice = q_acc[q_lo:q_hi]  # [span_q, num_heads, head_dim]

            if k_len == 0 or max_blocks == 0 or num_blocks == 0:
                zero_chunk = _empty_grad_zero(
                    (q_slice, k_acc, v_acc),
                    (span_q, num_heads, head_dim),
                    q_dtype,
                    needs_grad,
                    query,
                    jt,
                )
                out_chunks.append((q_lo, q_hi, zero_chunk))
                if return_lse:
                    lse_chunks.append(
                        (q_lo, q_hi, jt.full((num_heads, span_q), float("inf"), dtype="float32").stop_grad())
                    )
                continue

            needed_blocks = (k_len + block_size - 1) // block_size
            eff_blocks = min(needed_blocks, max_blocks)
            eff_k_len = min(k_len, eff_blocks * block_size)
            raw_pages = bt_np[r, :eff_blocks]
            valid_pages = (raw_pages >= 0) & (raw_pages < num_blocks)
            safe_pages = np.where(valid_pages, raw_pages, 0).astype(np.int64)
            page_ids = jt.array(safe_pages, dtype="int64").stop_grad()

            k_pages = k_acc[page_ids]
            v_pages = v_acc[page_ids]
            if resolved == "hnd":
                # [eff_blocks, kv_heads, block_size, head_dim] -> [eff_blocks, block_size, kv_heads, head_dim]
                k_pages = k_pages.transpose(0, 2, 1, 3)
                v_pages = v_pages.transpose(0, 2, 1, 3)
            k_flat = k_pages.reshape((eff_blocks * block_size, kv_heads, head_dim))[:eff_k_len]
            v_flat = v_pages.reshape((eff_blocks * block_size, kv_heads, head_dim))[:eff_k_len]

            # Build [span_q, eff_k_len] boolean visibility mask on host using exact
            # arbitrary-precision Python ints so extreme window sizes never overflow.
            vis = np.zeros((span_q, eff_k_len), dtype=np.bool_)
            k_page_valid = valid_pages[np.arange(eff_k_len, dtype=np.int64) // block_size]
            for qi in range(span_q):
                q_pos = (q_lo - q_start) + qi
                q_abs = (k_len - q_len) + q_pos
                k_lo = 0
                k_hi = eff_k_len
                if req_causal:
                    c_hi = (q_abs + 1) if q_abs >= 0 else 0
                    if c_hi < k_hi:
                        k_hi = c_hi
                if win_left >= 0:
                    w_lo = q_abs - win_left
                    if w_lo > k_lo:
                        k_lo = w_lo
                if win_right >= 0:
                    w_hi = q_abs + win_right + 1
                    if w_hi < k_hi:
                        k_hi = w_hi
                if k_lo < k_hi:
                    vis[qi, k_lo:k_hi] = k_page_valid[k_lo:k_hi]

            row_has_keys = np.any(vis, axis=1)  # [span_q]

            if repeats > 1:
                k_exp = k_flat.repeat_interleave(repeats, dim=1)
                v_exp = v_flat.repeat_interleave(repeats, dim=1)
            else:
                k_exp = k_flat
                v_exp = v_flat

            # [num_heads, span_q, head_dim] & [num_heads, eff_k_len, head_dim]
            q_h = q_slice.transpose(1, 0, 2)
            k_h_row = k_exp.transpose(1, 0, 2)
            v_h = v_exp.transpose(1, 0, 2)
            vis_jt = jt.array(vis, dtype="bool").stop_grad().unsqueeze(0)  # [1, span_q, eff_k_len]
            has_keys_jt = jt.array(row_has_keys, dtype="bool").stop_grad()  # [span_q]
            has_keys_3d = has_keys_jt.reshape((1, span_q, 1))

            # Mask K per (q, k) BEFORE multiplying by Q so masked non-finite K
            # entries cannot leak 0 * NaN into dQ during autograd backward.
            q_chunk_size = 32
            zero_scalar = jt.zeros((1, 1, 1, 1), dtype=acc_dtype).stop_grad()

            def _compute_raw_scores(mask_3d, q_in, k_in):
                parts = []
                for qb0 in range(0, span_q, q_chunk_size):
                    qb1 = min(span_q, qb0 + q_chunk_size)
                    m4 = mask_3d[:, qb0:qb1, :].unsqueeze(-1)
                    k_safe = jt.where(m4, k_in.unsqueeze(1), zero_scalar)
                    s_sub = (q_in[:, qb0:qb1, :].unsqueeze(2) * k_safe).sum(dim=-1) * scale_f
                    parts.append(s_sub)
                return parts[0] if len(parts) == 1 else jt.concat(parts, dim=1)

            def _compute_scores(mask_3d, q_in, k_in):
                sc = _compute_raw_scores(mask_3d, q_in, k_in)
                if softcap_f > 0.0:
                    sc = softcap_f * jt.tanh(sc / softcap_f)
                return sc

            if needs_grad:
                with jt.no_grad():
                    raw_probe = _compute_raw_scores(vis_jt, q_h.detach(), k_h_row.detach())
                    raw_is_fin = jt.isfinite(raw_probe).stop_grad()
                    scores_probe = (
                        softcap_f * jt.tanh(raw_probe / softcap_f) if softcap_f > 0.0 else raw_probe
                    )
                    scores_is_nan = jt.isnan(scores_probe).stop_grad()
                    scores_is_posinf = jt.isposinf(scores_probe).stop_grad()
                    scores_is_fin = jt.isfinite(scores_probe).stop_grad()
                    has_nan_3d = (vis_jt & scores_is_nan).any(dim=-1, keepdims=True).stop_grad()
                    has_posinf_3d = (vis_jt & scores_is_posinf).any(dim=-1, keepdims=True).stop_grad()
                    has_fin_3d = (vis_jt & scores_is_fin).any(dim=-1, keepdims=True).stop_grad()
                    normal_3d = (
                        has_keys_3d & has_fin_3d & jt.logical_not(has_nan_3d) & jt.logical_not(has_posinf_3d)
                    ).stop_grad()
                    fin_vis = (vis_jt & scores_is_fin).stop_grad()
                # Exclude non-finite raw dot products from differentiable Q*K (including
                # +-inf keys saturated by softcap) while keeping their saturated forward scores.
                diff_scores = _compute_scores(fin_vis & raw_is_fin & normal_3d, q_h, k_h_row)
                if softcap_f > 0.0:
                    scores = jt.where(raw_is_fin, diff_scores, scores_probe.stop_grad())
                else:
                    scores = diff_scores
            else:
                scores = _compute_scores(vis_jt, q_h, k_h_row)
                scores_is_nan = jt.isnan(scores)
                scores_is_posinf = jt.isposinf(scores)
                scores_is_fin = jt.isfinite(scores)
                has_nan_3d = (vis_jt & scores_is_nan).any(dim=-1, keepdims=True)
                has_posinf_3d = (vis_jt & scores_is_posinf).any(dim=-1, keepdims=True)
                has_fin_3d = (vis_jt & scores_is_fin).any(dim=-1, keepdims=True)
                normal_3d = has_keys_3d & has_fin_3d & jt.logical_not(has_nan_3d) & jt.logical_not(has_posinf_3d)
                fin_vis = vis_jt & scores_is_fin

            neg_inf = jt.full_like(scores, float("-inf")).stop_grad()
            safe_for_max = jt.where(normal_3d, jt.where(fin_vis, scores, neg_inf), jt.zeros_like(scores).stop_grad())
            row_max = safe_for_max.max(dim=-1, keepdims=True).stop_grad()
            shifted = jt.where(fin_vis & normal_3d, scores - row_max, jt.zeros_like(scores).stop_grad())
            exps = jt.where(fin_vis & normal_3d, jt.exp(shifted), jt.zeros_like(scores).stop_grad())
            denom = exps.sum(dim=-1, keepdims=True)
            safe_denom = jt.where(normal_3d & (denom > 0.0), denom, jt.ones_like(denom).stop_grad())
            probs = jt.where(normal_3d, exps / safe_denom, jt.zeros_like(exps).stop_grad())

            # Mask V BEFORE multiplying by probs so masked (or invalid-page)
            # NaN/Inf values in V cannot leak 0 * NaN into forward OR backward dQ/dK.
            att_parts = []
            for qb0 in range(0, span_q, q_chunk_size):
                qb1 = min(span_q, qb0 + q_chunk_size)
                p_sub = probs[:, qb0:qb1, :].unsqueeze(-1)
                m_sub = (fin_vis[:, qb0:qb1, :] & normal_3d[:, qb0:qb1, :]).unsqueeze(-1)
                v_safe = jt.where(m_sub, v_h.unsqueeze(1), zero_scalar)
                att_parts.append((p_sub * v_safe).sum(dim=2))
            attended_h = att_parts[0] if len(att_parts) == 1 else jt.concat(att_parts, dim=1)

            nan_out = jt.full_like(attended_h, float("nan"))
            zero_out = jt.zeros_like(attended_h)
            attended_h = jt.where(normal_3d, attended_h, jt.where(has_keys_3d, nan_out, zero_out))
            chunk_out = attended_h.transpose(1, 0, 2).cast(q_dtype)
            out_chunks.append((q_lo, q_hi, chunk_out))

            if return_lse:
                lse_norm = (row_max.squeeze(-1) + jt.log(safe_denom.squeeze(-1))).float32()
                has_keys_2d = has_keys_jt.reshape((1, span_q))
                has_nan_2d = has_nan_3d.squeeze(-1)
                has_posinf_2d = has_posinf_3d.squeeze(-1)
                normal_2d = normal_3d.squeeze(-1)
                inf_lse = jt.full((num_heads, span_q), float("inf"), dtype="float32")
                ninf_lse = jt.full((num_heads, span_q), float("-inf"), dtype="float32")
                nan_lse = jt.full((num_heads, span_q), float("nan"), dtype="float32")
                bad_lse = jt.where(has_nan_2d, nan_lse, jt.where(has_posinf_2d, inf_lse, ninf_lse))
                chunk_lse = jt.where(
                    has_keys_2d,
                    jt.where(normal_2d, lse_norm, bad_lse),
                    inf_lse,
                ).stop_grad()
                lse_chunks.append((q_lo, q_hi, chunk_lse))

        # Assemble packed [total_tokens, num_heads, head_dim] output cleanly
        contiguous_full = (
            len(out_chunks) > 0
            and covered_tokens == total_tokens
            and out_chunks[0][0] == 0
            and out_chunks[-1][1] == total_tokens
            and all(out_chunks[i][1] == out_chunks[i + 1][0] for i in range(len(out_chunks) - 1))
        )
        if contiguous_full:
            result = out_chunks[0][2] if len(out_chunks) == 1 else jt.concat(
                [c[2] for c in out_chunks], dim=0
            )
            if return_lse:
                lse_res = lse_chunks[0][2] if len(lse_chunks) == 1 else jt.concat(
                    [c[2] for c in lse_chunks], dim=1
                )
        else:
            result = _empty_grad_zero(
                (query, key_cache, value_cache), q_shape, q_dtype, needs_grad, query, jt
            )
            for q_lo, q_hi, chunk in out_chunks:
                result[q_lo:q_hi] = chunk
            if return_lse:
                lse_res = jt.full((num_heads, total_tokens), float("inf"), dtype="float32").stop_grad()
                for q_lo, q_hi, chunk in lse_chunks:
                    lse_res[:, q_lo:q_hi] = chunk

        if not needs_grad:
            result = result.stop_grad()
        if out is not None:
            _write_storage_preserving(out, result, jt)
            result = out

        if return_lse:
            return result, lse_res.stop_grad()
        return result


__all__ = ["reshape_and_cache_separate", "paged_attention_lse"]
