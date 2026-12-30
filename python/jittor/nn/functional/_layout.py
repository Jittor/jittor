"""Metadata-only layouts for neural network operations.

Channels-last activations use an NCHW view of dense NHWC storage.

A half-precision convolution that records no gradient hands its result out
this way (see ``jittor.nn.backends.cudnn``), and the elementwise operators
keep it (``propagate_storage_layout``). An operator with a kernel of its own
serves such an input from the NHWC storage directly and hands its result back
the same way, instead of having it copied dense -- which would cost the copy
and undo the layout for the next convolution too.
"""
import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from ._parallel_linear import lookup_packed_slice, packed_linear_slices


def physical_row_order(x):
    """A dense permutation of the row axes, plus its inverse, if one exists."""
    strides = tuple(x._storage_strides())
    last = len(strides) - 1
    if last < 2 or strides[last] != 1 or any(s <= 0 for s in strides):
        return None
    axes = tuple(sorted(range(last), key=strides.__getitem__, reverse=True)) + (last,)
    if axes == tuple(range(last + 1)):
        return None
    matrix = x._storage_permute(jt.NanoVector(axes))
    if not matrix._storage_is_contiguous():
        return None
    inverse = jt.NanoVector(tuple(axes.index(axis) for axis in range(last + 1)))
    return matrix, inverse


def channels_last_source(x):
    """The dense NHWC tensor `x` is an NCHW view of, or None."""
    if len(x.shape) != 4 or x._storage_is_contiguous() or x._storage_offset():
        return None
    n, c, h, w = (int(size) for size in x.shape)
    expected = (h * w * c, 1, w * c, c)
    if min(n, c, h, w) <= 0 or any(
            size > 1 and stride != dense_stride
            for size, stride, dense_stride in zip(x.shape, x._storage_strides(), expected)):
        return None
    return x._storage_permute((0, 2, 3, 1))


def channels_last_view(y):
    """`y`, dense [N, H, W, C], as the NCHW view of its storage."""
    return y._storage_permute((0, 3, 1, 2))


def records_no_grad(*values):
    return jt.flags.no_grad or all(
        v.is_stop_grad() for v in values if isinstance(v, jt.Var))


def offer_channels_last(y, build):
    """Say that ``build()`` computes ``y`` as a channels-last view instead.

    A convolution that records a gradient hands out NCHW: whether NHWC pays
    depends on what reads it -- a batch norm with NHWC kernels keeps the whole
    chain NHWC, a group norm or a reshape would convert it straight back. So
    the reader decides (`take_channels_last`); `y` itself stays a graph node
    nobody runs unless something else reads it.
    """
    y.__dict__["_channels_last_offer"] = (y.id, build)


def take_channels_last(x):
    """``x`` as a channels-last view, if the pass that makes it offered one."""
    entry = getattr(x, "__dict__", {}).get("_channels_last_offer")
    if entry is not None and entry[0] == x.id and not x.is_finished:
        return entry[1]()
    return None


def _unwrap_clone(var):
    while isinstance(var, jt.Var) and not var.is_finished and var._producer_name() == "clone":
        inputs = var._inputs()
        if not inputs:
            break
        var = inputs[0]
    return var


def _materialized_packed_base(src, dtype, bases):
    """Recover the packed parent of a ready trailing slice without copying."""
    # Ready views can outlive both their getitem node and its Python holder.
    # Require the full dense row layout, a slice contained in one row, and
    # an allocation exactly covering those rows before rebuilding the view.
    rows, length, width = tuple(src.shape)
    strides = tuple(src._storage_strides())
    outer, pitch, inner = strides
    offset = src._storage_offset()
    if (inner != 1 or pitch <= width or outer != length * pitch
            or offset < 0 or offset + width > pitch or not src._mem_ptr_now):
        return None
    capacity = src._physical_storage_numel()
    if capacity != rows * outer:
        return None

    shape = (rows, length, pitch)
    if bases is not None:
        # Only share roots within this QKV call. Equal layouts on independent
        # projections must never become aliases.
        address = src._mem_ptr_now - offset * (src.nbytes // src.numel())
        key = (src.placement_backend, src.device_id, dtype, shape, address,
               src._saved_storage_version()[1])
        if key in bases:
            return bases[key]
    base = src._strided_view_in_allocation(shape, strides, 0, strides, offset, capacity)
    if bases is not None:
        bases[key] = base
    return base


def _same_storage_type(a, b):
    return (_dtype_name(a.dtype) == _dtype_name(b.dtype)
            and a.placement_backend == b.placement_backend
            and (a.device_id < 0 or b.device_id < 0 or a.device_id == b.device_id))


def _dtype_itemsize(dtype):
    dsize = getattr(dtype, "dsize", None)
    if callable(dsize):
        return int(dsize())
    itemsize = getattr(dtype, "itemsize", None)
    if itemsize is not None:
        return int(itemsize)
    return int(jt.core.NanoString(_dtype_name(dtype)).dsize())


def _view_parent(view):
    # Always walk the true storage carrier so .data rebinding on an earlier
    # Python provenance owner never redirects inference readers to new storage.
    parent = view._storage_view_base_object()
    if not isinstance(parent, jt.Var):
        if view.is_finished or not view._producer_is_view():
            return None
        inputs = view._inputs()
        parent = inputs[0] if inputs else None
    if isinstance(parent, jt.Var) and parent.var_ptr != view.var_ptr:
        return parent
    return None


def _packed_strides(shape, strides, offset, start, width, pitch):
    """Map a slice's dense row pitch to its packed pitch without crossing a row."""
    row, column = divmod(offset, width)
    last = column
    mapped = []
    for n, stride in zip(shape, strides):
        if n > 1:
            if stride < width:
                last += (n - 1) * stride
            elif stride % width:
                return None
            else:
                stride = stride // width * pitch
        mapped.append(stride)
    if last >= width:
        return None
    return tuple(mapped), row * pitch + column + start


def _packed_layout(root, shape, strides, offset, slices):
    # Reshapes between the first dense root and its packed projection can
    # change rank. Only cross views that preserve the start and storage type.
    seen = set()
    while root.id not in slices:
        if root.var_ptr in seen:
            return None
        seen.add(root.var_ptr)
        parent = _view_parent(root)
        if (parent is None or not parent._storage_is_contiguous()
                or parent._storage_offset() != root._storage_offset()
                or not _same_storage_type(parent, root)):
            return None
        root = parent
    packed, start, stop = slices[root.id]
    if (not isinstance(packed, jt.Var) or not packed._storage_is_contiguous()
            or not _same_storage_type(packed, root)
            or packed.ndim < 2 or packed.ndim != root.ndim
            or tuple(packed.shape[:-1]) != tuple(root.shape[:-1])
            or not 0 <= start < stop <= packed.shape[-1]
            or root.shape[-1] != stop - start):
        return None
    mapped = _packed_strides(shape, strides, offset, start, stop - start, packed.shape[-1])
    if mapped is None:
        return None
    strides, offset = mapped
    if offset + sum((n - 1) * s for n, s in zip(shape, strides)) >= packed.numel():
        return None
    return packed, strides, offset


def resolve_dense_view_layout(tensor, *, allow_packed=True):
    """Return (detached root, strides, relative offset, packed) for an inference reader.

    Reject invalid geometry before consulting the current projection scope.
    No tensor is materialized and the original gradient edge stays untouched.
    """
    if not isinstance(tensor, jt.Var) or tensor.ndim < 1:
        return None
    shape = tuple(tensor.shape)
    strides = tuple(tensor._storage_strides())
    if (len(strides) != len(shape) or any(n <= 0 for n in shape)
            or strides[-1] != 1 or any(s < 0 for s in strides)):
        return None
    root = tensor
    seen = set()
    while not root._storage_is_contiguous():
        if root.var_ptr in seen:
            return None
        seen.add(root.var_ptr)
        root = _view_parent(root)
        if root is None or not _same_storage_type(root, tensor):
            return None
    offset = tensor._storage_offset() - root._storage_offset()
    if offset < 0 or offset + sum((n - 1) * s for n, s in zip(shape, strides)) >= root.numel():
        return None
    if tensor.is_finished:
        if not root.is_finished:
            return None
        root_addr = int(root._mem_ptr_now)
        t_addr = int(tensor._mem_ptr_now)
        elem_bytes = _dtype_itemsize(root.dtype)
        if not root_addr or not t_addr or t_addr != root_addr + offset * elem_bytes:
            return None
    elif root.is_finished and tensor is not root and tensor._storage_view_base_object() is None:
        return None
    slices = packed_linear_slices() if allow_packed else None
    packed = _packed_layout(root, shape, strides, offset, slices) if slices else None
    if packed is not None:
        root, strides, offset = packed
    if root.requires_grad:
        # Native detach cuts history but leaves a trainable leaf. Only the
        # private reader alias is inference-only, never the projection itself.
        root = root.detach().stop_grad()
    return root, strides, offset, packed is not None


def _packed_slice_source(contig, bases):
    """Return ``(base, start, stop)`` for a pending contiguous of a trailing-dim slice."""

    contig_dtype = _dtype_name(contig.dtype)
    hit = lookup_packed_slice(contig)
    if hit is not None:
        base, start, stop = hit
        if (isinstance(base, jt.Var) and base._storage_is_contiguous()
                and base.ndim == 3 and tuple(base.shape[:-1]) == tuple(contig.shape[:-1])
                and _dtype_name(base.dtype) == contig_dtype):
            return base, int(start), int(stop)
    src = _unwrap_clone(contig._input(0))
    if (not isinstance(src, jt.Var) or src._storage_is_contiguous()
            or src.ndim != 3 or tuple(src.shape) != tuple(contig.shape)):
        return None
    base = src._storage_view_base_object()
    if base is None and src.is_finished and _dtype_name(src.dtype) == contig_dtype:
        base = _materialized_packed_base(src, contig_dtype, bases)
    if base is None and not src.is_finished and src._producer_name() in ("getitem", "slice"):
        s_inputs = src._inputs()
        if s_inputs:
            base = _unwrap_clone(s_inputs[0])
    if (not isinstance(base, jt.Var) or not base._storage_is_contiguous()
            or base.ndim != 3 or tuple(base.shape[:-1]) != tuple(src.shape[:-1])
            or _dtype_name(base.dtype) != contig_dtype):
        return None
    src_strides = tuple(int(s) for s in src._storage_strides())
    base_strides = tuple(int(s) for s in base._storage_strides())
    if src_strides[-1] != 1 or any(
        int(n) > 1 and ss != bs
        for n, ss, bs in zip(src.shape, src_strides, base_strides)
    ):
        return None
    start = int(src._storage_offset()) - int(base._storage_offset())
    stop = start + int(src.shape[-1])
    if start < 0 or stop > int(base.shape[-1]):
        return None
    return base, start, stop


def _shared_packed_4d_view(base, view_shape):
    """Return a shared contiguous 4-D view of ``base`` so Q/K/V share one root ``var_ptr``."""
    cache = base.__dict__.setdefault("_jt_packed_4d_views", {})
    key = (base.id, view_shape)
    reshaped = cache.get(key)
    if reshaped is None:
        reshaped = base.reshape(view_shape)
        cache[key] = reshaped
    return reshaped


def _peel_slice_view_with_meta(tensor, bases=None):
    """Return ``(peeled, base, total_width)`` if ``tensor`` peels a packed slice, else ``(tensor, None, 0)``."""
    if (not jt.flags.no_grad or (jt.flags.amp_reg & ~jt.amp_flags.keep_reduce)
            or not isinstance(tensor, jt.Var) or tensor.is_finished
            or len(tensor.shape) != 4):
        return tensor, None, 0
    b, h, length, dh = (int(size) for size in tensor.shape)
    if min(b, h, length, dh) <= 0:
        return tensor, None, 0
    cur = _unwrap_clone(tensor)
    if not cur.is_finished and cur._is_pending_contiguous():
        cur = _unwrap_clone(cur._input(0))
    if cur.is_finished:
        return tensor, None, 0
    axes = tuple(int(a) for a in cur._producer_transpose_axes())
    if axes not in ((0, 2, 1, 3), (1, 2, 0, 3)):
        tv_axes = tuple(int(a) for a in cur._transpose_view_axes())
        if tv_axes in ((0, 2, 1, 3), (1, 2, 0, 3)):
            axes = tv_axes
            src_view = cur._transpose_view_source()
            if src_view is None:
                return tensor, None, 0
            cur = _unwrap_clone(src_view)
        else:
            return tensor, None, 0
    else:
        inputs = cur._inputs()
        if not inputs:
            return tensor, None, 0
        cur = _unwrap_clone(inputs[0])
    sub_off = 0
    if not cur.is_finished and cur._producer_name() == "getitem":
        g = cur
        g_inputs = g._inputs()
        if not g_inputs:
            return tensor, None, 0
        r = _unwrap_clone(g_inputs[0])
        if (r.is_finished or r._producer_name() != "reshape"
                or r.ndim != 5 or g.ndim != 4):
            return tensor, None, 0
        # Only trust getitem offset when g is a strided view of r (e.g. kv[:, :, idx])
        # whose head stride still equals dh (contiguous along heads and head_dim).
        if g._storage_is_contiguous() and int(r.shape[2]) > 1:
            return tensor, None, 0
        sub_off = int(g._storage_offset()) - int(r._storage_offset())
        if sub_off < 0 or sub_off % (h * dh) != 0:
            return tensor, None, 0
        g_strides = tuple(int(st) for st in g._storage_strides())
        if len(g_strides) != 4 or g_strides[3] != 1 or (h > 1 and g_strides[2] != dh):
            return tensor, None, 0
        cur = r
    if cur.is_finished or cur._producer_name() != "reshape":
        return tensor, None, 0
    r_inputs = cur._inputs()
    if not r_inputs:
        return tensor, None, 0
    contig = _unwrap_clone(r_inputs[0])
    if not contig._is_pending_contiguous() or contig.ndim != 3:
        return tensor, None, 0
    info = _packed_slice_source(contig, bases)
    if info is None:
        return tensor, None, 0
    base, start, stop = info
    if int(base.placement_backend) != int(tensor.placement_backend):
        return tensor, None, 0
    width = stop - start
    total = int(base.shape[-1])
    if total % dh != 0 or sub_off + h * dh > width or (start + sub_off) % dh != 0:
        return tensor, None, 0
    blk0 = (start + sub_off) // dh
    c0, c1 = int(contig.shape[0]), int(contig.shape[1])
    if axes == (0, 2, 1, 3) and c0 == b and c1 == length:
        reshaped = _shared_packed_4d_view(base, (b, length, total // dh, dh))
        view = reshaped[:, :, blk0 : blk0 + h, :]
        out = view._storage_permute((0, 2, 1, 3))
        out._set_transpose_view_of(view, (0, 2, 1, 3))
        out.__dict__["_jt_view_root_keepalive"] = (base, reshaped, view)
        return out, base, total
    if axes == (1, 2, 0, 3) and c0 == length and c1 == b:
        reshaped = _shared_packed_4d_view(base, (length, b, total // dh, dh))
        view = reshaped[:, :, blk0 : blk0 + h, :]
        out = view._storage_permute((1, 2, 0, 3))
        out._set_transpose_view_of(view, (1, 2, 0, 3))
        out.__dict__["_jt_view_root_keepalive"] = (base, reshaped, view)
        return out, base, total
    return tensor, None, 0


def peel_pending_contiguous_slice_view(tensor):
    """Bypass a pending ``contiguous`` on a trailing-dim slice feeding 4-D attention.

    When a packed projection returns ``result[..., start:stop].contiguous()`` and
    a consumer reshapes and permutes it into ``(B, H, L, Dh)`` for a strided
    attention or batched-matmul kernel, reconstruct the exact zero-copy strided
    view over ``result`` so the intermediate copy never runs.
    """
    return _peel_slice_view_with_meta(tensor)[0]


def _read_constant_scalar(var):
    """Read a 1-element constant ArrayOp scalar safely without forcing unsafe sync."""
    if not isinstance(var, jt.Var):
        return None
    cur = var
    cast_dtypes = []
    while not cur.is_finished and cur._producer_name() in ("broadcast_to", "reshape", "clone", "unary"):
        if cur._producer_name() == "unary":
            if cur._producer_op() != "unary.cast":
                return None
            cast_dtypes.append(str(cur.dtype))
        inputs = cur._inputs()
        if not inputs:
            return None
        cur = inputs[0]
    if cur.numel() != 1 or cur._producer_name() != "array":
        return None
    from jittor._runtime import graph_replay, step_capture
    if bool(graph_replay._TRACING[0]):
        return None
    if step_capture.tracing():
        val = step_capture.guarded_scalar(cur)
        if val is None:
            return None
    else:
        val = cur.item()
    if cast_dtypes:
        import numpy as np
        arr = np.asarray(val)
        for dt_name in reversed(cast_dtypes):
            if dt_name == "bfloat16":
                arr = arr.astype(np.float32)
            elif dt_name == "bool":
                arr = arr.astype(np.bool_)
            elif hasattr(np, dt_name):
                arr = arr.astype(getattr(np, dt_name))
            else:
                return None
        val = arr.item()
    return float(val)


def peel_query_scalar_scale(query, scale):
    """Fold a pending ``query * const_scalar`` before SDPA into the attention ``scale``.

    Models such as Whisper pre-multiply ``query_states = q_proj(x) * scaling``
    and pass ``scale=1.0`` to SDPA. Folding a positive finite scalar into
    ``scale`` removes the elementwise scaling kernel and exposes the underlying
    projection directly for packed-QKV zero-copy attention.
    """
    import math

    if (not jt.flags.no_grad or jt.flags.amp_reg
            or not isinstance(query, jt.Var) or query.is_finished
            or len(query.shape) != 4):
        return query, scale
    if scale is not None and not isinstance(scale, (int, float)):
        return query, scale
    b, h, length, dh = (int(size) for size in query.shape)
    if min(b, h, length, dh) <= 0:
        return query, scale
    # Match [contiguous(]transpose(reshape(scale_op))[)] feeding (B, H, L, Dh).
    cur = _unwrap_clone(query)
    if not cur.is_finished and cur._is_pending_contiguous():
        cur = _unwrap_clone(cur._input(0))
    if cur.is_finished:
        return query, scale
    axes = tuple(int(a) for a in cur._producer_transpose_axes())
    if axes not in ((0, 2, 1, 3), (1, 2, 0, 3)):
        return query, scale
    r = _unwrap_clone(cur._input(0))
    if r.is_finished or r._producer_name() != "reshape":
        return query, scale
    r_shape = tuple(int(s) for s in r.shape)
    node = _unwrap_clone(r._input(0))
    if node.is_finished:
        return query, scale
    # Pattern 1: half/bf16 cast(mul(cast(raw), scalar))
    # Pattern 2: same-dtype mul(raw, scalar)
    raw = None
    scalar_var = None
    op = node._producer_op()
    if op == "unary.cast":
        mul = _unwrap_clone(node._input(0))
        if not mul.is_finished and mul._producer_op() == "binary.multiply":
            m_inputs = mul._inputs()
            if len(m_inputs) == 2:
                a, c = m_inputs
                for cand_t, cand_s in ((a, c), (c, a)):
                    cand_t = _unwrap_clone(cand_t)
                    if (not cand_t.is_finished and cand_t._producer_op() == "unary.cast"
                            and tuple(cand_t.shape) == tuple(node.shape)):
                        inner = _unwrap_clone(cand_t._input(0))
                        if inner.dtype == query.dtype and tuple(inner.shape) == tuple(node.shape):
                            raw = inner
                            scalar_var = cand_s
                            break
    elif op == "binary.multiply":
        m_inputs = node._inputs()
        if len(m_inputs) == 2:
            a, c = m_inputs
            for cand_t, cand_s in ((a, c), (c, a)):
                cand_t = _unwrap_clone(cand_t)
                if cand_t.dtype == query.dtype and tuple(cand_t.shape) == tuple(node.shape):
                    raw = cand_t
                    scalar_var = cand_s
                    break
    if raw is None or scalar_var is None:
        return query, scale
    factor = _read_constant_scalar(scalar_var)
    if factor is None or not math.isfinite(factor) or not (0.0 < factor <= 1.0):
        return query, scale
    base_scale = (1.0 / math.sqrt(dh)) if scale is None else float(scale)
    new_scale = base_scale * factor
    reshaped = raw.reshape(r_shape)
    new_q = reshaped._storage_permute(axes)
    new_q._set_transpose_view_of(reshaped, axes)
    new_q.__dict__["_jt_view_root_keepalive"] = (raw, reshaped)
    return new_q, new_scale


def peel_attention_qkv_views(query, key, value, scale):
    """Peel query pre-scaling and packed QKV/KV slice copies before fused SDPA.

    For float32 fused attention, any strided view over a packed projection is
    accepted directly by the kernel. For float16/bfloat16 cuDNN SDPA, only
    exact packed QKV (``3*H*D``) and packed KV (``2*H*D``) share a zero-copy
    kernel layout; peeling wider packed projections would force cuDNN to copy
    ``k`` and ``v`` separately instead of sharing one contiguous ``kv`` slice.
    """

    query, scale = peel_query_scalar_scale(query, scale)
    bases = {}
    pq, qb, qt = _peel_slice_view_with_meta(query, bases)
    pk, kb, kt = _peel_slice_view_with_meta(key, bases)
    pv, vb, vt = _peel_slice_view_with_meta(value, bases)
    if _dtype_name(query.dtype) == "float32":
        return pq, pk, pv, scale
    if (len(query.shape) == 4 and len(key.shape) == 4 and len(value.shape) == 4):
        hd = int(query.shape[1]) * int(query.shape[3])
        k_hd = int(key.shape[1]) * int(key.shape[3])
        if (qb is not None and kb is not None and vb is not None
                and qb.id == kb.id == vb.id and qt == 3 * hd):
            return pq, pk, pv, scale
        if (kb is not None and vb is not None
                and kb.id == vb.id and kt == 2 * k_hd):
            return query, pk, pv, scale
    return query, key, value, scale
