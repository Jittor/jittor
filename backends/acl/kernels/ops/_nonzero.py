"""Shape discovery for ACL nonzero and unary where."""

from functools import lru_cache

from jittor_core import Var
from jittor._core.dtypes import dtype_name


# Keep host counts only. Neither the source storage nor mutable coordinates
# can outlive their callers through this cache.
_MAX_BUCKETS = 4096
_MAX_ELEMENTS = 4 << 20


class _Counts:
    __slots__ = ("seen", "values")

    def __init__(self):
        self.seen = False
        self.values = None


@lru_cache(maxsize=8)
def _count_entry(version, device, shape, strides, offset, axis):
    return _Counts()


def _slice_axis(parent, view):
    """Prove one fixed axis of a dense parent, including transposed slices."""
    shape = tuple(parent.shape)
    strides = tuple(parent._storage_strides())
    if len(shape) != 3 or min(shape) < 2 or not parent._storage_is_contiguous():
        return None
    axes = set(zip(shape, strides))
    tail = set(zip(view.shape, view._storage_strides()))
    if len(axes) != 3 or len(tail) != 2 or not tail < axes:
        return None
    (size, stride), = axes - tail
    delta = view._storage_offset() - parent._storage_offset()
    if not 4 <= size <= _MAX_BUCKETS or stride <= 0 or delta < 0:
        return None
    bucket, remainder = divmod(delta, stride)
    if remainder or bucket >= size:
        return None
    return strides.index(stride), bucket


def _condition(x):
    return x if dtype_name(x.dtype) == "bool" else x != 0


def _slice_count(x):
    """Batch the size readback on the second slice of a versioned integer mask."""
    import jittor as jt

    if (x.ndim != 2 or not x._is_view() or jt.flags.keep_graph
            or jt.core.graph_capture_active() or jt.core._state_capture_active()):
        return None
    parent = x._storage_view_base_object()
    if (not isinstance(parent, Var) or parent.ndim != 3 or parent.numel() > _MAX_ELEMENTS
            or dtype_name(x.dtype) not in ("bool", "int32", "int64")
            or parent.dtype != x.dtype):
        return None
    # An automatically placed Var can retain placement_backend == -1 even
    # after allocation. Use the same resolved placement as kernel selection.
    backend, device = jt.core.dispatch_context([x, parent])
    if backend not in ("acl", "acl_legacy") or device < 0 or parent.device_id != device:
        return None
    version = tuple(parent._step_guarded_storage_version())
    if not version or tuple(x._host_cache_version())[1:] != version[1:]:
        return None
    match = _slice_axis(parent, x)
    if match is None:
        return None
    axis, bucket = match
    entry = _count_entry(version, device, tuple(parent.shape),
                         tuple(parent._storage_strides()), parent._storage_offset(), axis)
    if not entry.seen:
        entry.seen = True
        return None
    if entry.values is None:
        dims = tuple(i for i in range(3) if i != axis)
        counts = jt.sum(_condition(parent).int32(), dims=dims).numpy()
        if tuple(parent._step_guarded_storage_version()) != version:
            return None
        entry.values = tuple(counts.tolist())
    return entry.values[bucket]


@lru_cache(maxsize=1)
def _nonzero_program():
    from ._code import acl_program
    return acl_program("Nonzero", 1, 1, attr_code='op.jt_name = "nonzero";')


def nonzero_coordinates(x):
    """Emit fresh, non-differentiable coordinates on the source device."""
    import jittor as jt

    from jittor._core.var import device_scope_like
    from ._code import acl_emit

    with device_scope_like(x, prefer_reference=True), jt.no_grad():
        count = _slice_count(x) if x.numel() else 0
        if count is None:
            count = int(_condition(x).int32().sum().item())
        if not count or not x.ndim:
            return jt.empty((count, x.ndim), dtype="int64").stop_grad()
        return acl_emit(_nonzero_program(), [x.contiguous()], ["int64"], [(count, x.ndim)])[0].stop_grad()
