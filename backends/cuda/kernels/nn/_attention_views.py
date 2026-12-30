"""Storage and autograd checks shared by CUDA attention implementations."""

from jittor_core import NanoString, Var
from jittor._core.flags import flags
from jittor._core.dtypes import dtype_name as _jittor_dtype_name


_VIEW_PRODUCERS = frozenset(("getitem", "reshape", "transpose", "fuse_transpose"))


def _has_gradient_observer(t):
    # Native hooks live on the holder. Torch's retains_grad property reads
    # that same dict (via _torch_object_state). Subclasses can use descriptors.
    if type(t) is Var and not t.__dict__:
        return False
    return (getattr(t, "_jittor_gradient_hooks", None)
            or getattr(t, "_backward_hooks", None)
            or getattr(t, "_retains_grad", False)
            or getattr(t, "retains_grad", False))


def _dtype_itemsize(dtype):
    dsize = getattr(dtype, "dsize", None)
    if callable(dsize):
        return int(dsize())
    itemsize = getattr(dtype, "itemsize", None)
    if itemsize is not None:
        return int(itemsize)
    return int(NanoString(_jittor_dtype_name(dtype)).dsize())


def _view_root(tensor, training, *, allow_producer=True):
    """Walk storage views, including pending producers without a Python base."""
    root = tensor
    depth = 0
    while not root._storage_is_contiguous():
        # Short chains need no allocation. A cycle also repeats after hop 4.
        if depth >= 4:
            if depth == 4:
                seen = set()
            ptr = root.var_ptr
            if ptr in seen:
                return None
            seen.add(ptr)
        depth += 1
        if training:
            if root.is_stop_grad() or _has_gradient_observer(root):
                return None
            # Walk one differentiable storage-view edge at a time via C++
            # backward_grad_fn so C++ grad_hooks, ambiguous sibling wrappers,
            # and intermediate observers are terminal and can never be bypassed
            # by a flattened _view_base_object() or raw _inputs()[0] fallback.
            parent = root._grad_storage_view_input(tensor)
            if not isinstance(parent, Var):
                return None
        else:
            # The live storage carrier may change after a .data assignment.
            parent = root._storage_view_base_object()
            if not isinstance(parent, Var):
                if not allow_producer or root._producer_name() not in _VIEW_PRODUCERS:
                    return None
                inputs = root._inputs()
                if not inputs or not isinstance(inputs[0], Var):
                    return None
                parent = inputs[0]
        root = parent
    if training and not root.requires_grad:
        return None
    a, b = root.dtype, tensor.dtype
    if a != b and _jittor_dtype_name(a) != _jittor_dtype_name(b):
        return None
    if root.placement_backend != tensor.placement_backend:
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    return root


def packed_view(tensors, *, training):
    """Prove that logical [B,H,S,D] tensors tile one dense [B,S,2|3,H,D].

    Only the training caller may unwrap a pending copy, before this check.
    Inference never reconnects an explicitly detached view to its parent.
    """
    width = len(tensors)
    if width not in (2, 3) or (training and flags.no_grad):
        return None
    if all(t._storage_is_contiguous() for t in tensors):
        return None
    shape = tuple(tensors[0].shape)
    if len(shape) != 4 or min(shape) <= 0 or any(tuple(t.shape) != shape for t in tensors[1:]):
        return None
    b, h, s, d = shape
    row = h * d
    expected = (width * s * row, d, width * row, 1)
    root = None
    for index, t in enumerate(tensors):
        if training and not t.requires_grad:
            return None
        st = tuple(t._storage_strides())
        if st != expected:
            if len(st) != 4 or st[-1] != 1 or min(st) < 0:
                return None
            for size, stride, exp in zip(shape, st, expected):
                if size > 1 and stride != exp:
                    return None
        cur = _view_root(t, training, allow_producer=False)
        if cur is None:
            return None
        if root is None:
            root = cur
            if root.numel() != b * s * width * row:
                return None
            root_off = root._storage_offset()
        elif cur.var_ptr != root.var_ptr:
            return None
        rel_off = int(t._storage_offset()) - int(root_off)
        if rel_off != index * row:
            return None
    if root.is_finished:
        root_addr = int(root._mem_ptr_now)
        if not root_addr:
            return None
        elem_bytes = _dtype_itemsize(root.dtype)
        for index, t in enumerate(tensors):
            if not t.is_finished:
                continue
            t_addr = int(t._mem_ptr_now)
            if not t_addr or t_addr != root_addr + index * row * elem_bytes:
                return None
    elif any(t.is_finished for t in tensors):
        return None
    target_shape = (b, s, width, h, d)
    if not training:
        return root.detach().reshape(target_shape).stop_grad()
    # Always return a fresh unscheduled reshape holder pinning the original
    # Var* so rebinding the caller's packed holder (e.g. packed.swap(other))
    # after forward can never corrupt saved backward inputs.
    return root._reshape_view_no_schedule(target_shape)


def unpack_gradients(dqkv):
    """Return views of packed dQKV in the three logical inputs' layout."""
    # Permute [B,S,3,H,D] once. Each logical derivative then costs a
    # single leading-axis selection even when generic transposes copy.
    planes = dqkv._storage_permute((2, 0, 3, 1, 4))
    return planes[0], planes[1], planes[2]
