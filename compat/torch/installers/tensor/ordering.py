"""Torch tensor ordering ownership."""
from jittor._runtime.dispatch import backend_op


def _try_backend_order(jt, x, dim, k, largest, mode, keepdim):
    if not isinstance(x, jt.Var) or x.ndim == 0 or x.numel() <= 0:
        return None
    axis = dim if dim >= 0 else dim + x.ndim
    if axis != x.ndim - 1:
        return None
    return backend_op("order")(x, int(k), bool(largest), int(mode), bool(keepdim))


def sort(input, dim=-1, descending=False, **kwargs):
    """Return Torch's ``(values, indices)`` pair for a sort along ``dim``."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    axis = int(dim) if input.ndim == 0 else (int(dim) if int(dim) >= 0 else int(dim) + input.ndim)
    if input.ndim > 0 and (axis < 0 or axis >= input.ndim):
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[-{input.ndim}, {input.ndim - 1}], but got {dim})"
        )
    if int(input.numel()) == 0:
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        target = compatibility_owner(_owner.jt)
        with tensor_frontend(target.Var, like=input):
            idx = _owner.jt.empty(tuple(input.shape), dtype="int64")
        return _owner._Sort(input.clone(), idx)
    if not kwargs.get("stable", False):
        fast = _try_backend_order(_owner.jt, input, axis, 0, descending, 3, False)
        if fast is not None:
            return _owner._Sort(fast[0], fast[1])
    indices, values = _owner._NATIVE_ARGSORT(input, dim=axis, descending=descending)
    return _owner._Sort(values, indices.int64())


def argsort(input, dim=-1, descending=False, **kwargs):
    """Return only the sorting indices, as Torch's ``argsort`` does."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    axis = int(dim) if input.ndim == 0 else (int(dim) if int(dim) >= 0 else int(dim) + input.ndim)
    if input.ndim > 0 and (axis < 0 or axis >= input.ndim):
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[-{input.ndim}, {input.ndim - 1}], but got {dim})"
        )
    if int(input.numel()) == 0:
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        target = compatibility_owner(_owner.jt)
        with tensor_frontend(target.Var, like=input):
            return _owner.jt.empty(tuple(input.shape), dtype="int64")
    if not kwargs.get("stable", False):
        fast = _try_backend_order(_owner.jt, input, axis, 0, descending, 4, False)
        if fast is not None:
            return fast[1]
    return _owner._NATIVE_ARGSORT(input, dim=axis, descending=descending)[0].int64()


def topk(input, k, dim=-1, largest=True, sorted=True):
    """Return the ``k`` largest (or smallest) values and their indices.

    Backend selection is shared with native topk. The portable fallback keeps
    the existing argsort/gather path because native ACL slicing is restricted.
    """
    from importlib import import_module as _import_module
    from jittor.ops.sorting import _select_topk_kernel
    _owner = _import_module(__package__)
    if k > 0 and isinstance(input, _owner.jt.Var) and input.ndim > 0:
        axis = dim if dim >= 0 else dim + input.ndim
        if 0 <= axis < input.ndim and k <= int(input.shape[axis]):
            fast = _try_backend_order(_owner.jt, input, axis, k, largest, 0, False)
            if fast is not None:
                return _owner._TopK(fast[0], fast[1])
    kernel = _select_topk_kernel(input, k, dim, largest, sorted)
    if kernel is not None:
        return _owner._TopK(*kernel(input, k, dim, largest, sorted))
    indices, _ = _owner._NATIVE_ARGSORT(input, dim=dim, descending=largest)
    rank = input.ndim
    axis = dim if dim >= 0 else dim + rank
    window = [slice(None)] * rank
    window[axis] = slice(0, k)
    indices = indices[tuple(window)]
    return _owner._TopK(_owner._NATIVE_GATHER(input, axis, indices), indices.int64())


def median(input, dim=None, keepdim=False, *, keepdims=None, out=None):
    """Return Torch's lower median, with indices when ``dim`` is given."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if keepdims is not None:
        keepdim = bool(keepdims)
    if dim is None:
        res = _owner._NATIVE_MEDIAN(input, keepdim=keepdim)
        if out is not None:
            if tuple(out.shape) != tuple(res.shape):
                out.resize_(res.shape)
            return out.copy_(res)
        return res
    axis = dim if dim >= 0 else dim + input.ndim
    if axis < 0 or axis >= input.ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[-{input.ndim}, {input.ndim - 1}], but got {dim})")
    fast = _try_backend_order(_owner.jt, input, axis, 0, False, 2, keepdim)
    if fast is not None:
        v, idx = fast
        if input.ndim == 1 and not keepdim:
            v, idx = v.reshape(()), idx.reshape(())
    else:
        indices, values = _owner._NATIVE_ARGSORT(input, dim=axis)
        lower = (input.shape[axis] - 1) // 2
        window = [slice(None)] * input.ndim
        window[axis] = slice(lower, lower + 1) if keepdim else lower
        window = tuple(window)
        v, idx = values[window], indices[window].int64()
    if out is not None:
        out_v, out_i = out
        if tuple(out_v.shape) != tuple(v.shape):
            out_v.resize_(v.shape)
        out_v.copy_(v)
        if tuple(out_i.shape) != tuple(idx.shape):
            out_i.resize_(idx.shape)
        out_i.copy_(idx)
        return _owner._Median(out_v, out_i)
    return _owner._Median(v, idx)
