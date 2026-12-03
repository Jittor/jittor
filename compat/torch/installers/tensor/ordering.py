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


def topk(input, k, dim=-1, largest=True, sorted=True, *, out=None):
    """Return the ``k`` largest (or smallest) values and their indices.

    Backend selection is shared with native topk. The portable fallback keeps
    the existing argsort/gather path because native ACL slicing is restricted.
    """
    from importlib import import_module as _import_module
    from jittor.ops.sorting import _select_topk_kernel
    _owner = _import_module(__package__)
    rank = input.ndim
    if rank == 0:
        if k == 0:
            vals = _owner.jt.empty((0,), dtype=input.dtype)
            idxs = _owner.jt.empty((0,), dtype="int64")
            return _owner._TopK(vals, idxs)
        vals = input
        idxs = _owner.jt.zeros((), dtype="int64")
        return _owner._TopK(vals, idxs)
    axis = dim if dim >= 0 else dim + rank
    if axis < 0 or axis >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    if k == 0 or input.numel() == 0:
        out_shape = list(input.shape)
        out_shape[axis] = int(k)
        from jittor._core.var import device_scope_like
        with device_scope_like(input):
            vals = _owner.jt.empty(tuple(out_shape), dtype=input.dtype)
            idxs = _owner.jt.empty(tuple(out_shape), dtype="int64")
        res = _owner._TopK(vals, idxs)
    elif k > 0 and isinstance(input, _owner.jt.Var) and k <= int(input.shape[axis]):
        fast = _try_backend_order(_owner.jt, input, axis, k, largest, 0, False)
        if fast is not None:
            res = _owner._TopK(fast[0], fast[1])
        else:
            kernel = _select_topk_kernel(input, k, axis, largest, sorted)
            if kernel is not None:
                res = _owner._TopK(*kernel(input, k, axis, largest, sorted))
            else:
                indices, _ = _owner._NATIVE_ARGSORT(input, dim=axis, descending=largest)
                window = [slice(None)] * rank
                window[axis] = slice(0, k)
                indices = indices[tuple(window)]
                res = _owner._TopK(_owner._NATIVE_GATHER(input, axis, indices), indices.int64())
    else:
        kernel = _select_topk_kernel(input, k, axis, largest, sorted)
        if kernel is not None:
            res = _owner._TopK(*kernel(input, k, axis, largest, sorted))
        else:
            indices, _ = _owner._NATIVE_ARGSORT(input, dim=axis, descending=largest)
            window = [slice(None)] * rank
            window[axis] = slice(0, k)
            indices = indices[tuple(window)]
            res = _owner._TopK(_owner._NATIVE_GATHER(input, axis, indices), indices.int64())
    if out is not None:
        out_v, out_i = out
        if tuple(out_v.shape) != tuple(res.values.shape):
            out_v.resize_(res.values.shape)
        if tuple(out_i.shape) != tuple(res.indices.shape):
            out_i.resize_(res.indices.shape)
        out_v.copy_(res.values)
        out_i.copy_(res.indices)
        return _owner._TopK(out_v, out_i)
    return res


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


def nanmedian(input, dim=None, keepdim=False, *, keepdims=None, out=None):
    """Return Torch's lower median ignoring NaN values."""
    from importlib import import_module as _import_module
    import numpy as np
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    _owner = _import_module(__package__)
    if keepdims is not None:
        keepdim = bool(keepdims)
    dt = dtype_name(input.dtype)
    arr = np.asarray(input.numpy())
    if dim is None:
        flat = arr.reshape(-1)
        valid = flat[~np.isnan(flat)] if np.issubdtype(flat.dtype, np.floating) else flat
        if valid.size == 0:
            val = np.array(np.nan, dtype=flat.dtype)
        else:
            sorted_v = np.sort(valid)
            val = np.array(sorted_v[(sorted_v.size - 1) // 2], dtype=flat.dtype)
        with device_scope_like(input):
            res = _owner.jt.array(val).cast(dt)
        if out is not None:
            if tuple(out.shape) != tuple(res.shape):
                out.resize_(res.shape)
            return out.copy_(res)
        return res
    rank = input.ndim
    axis = dim if dim >= 0 else dim + rank
    if axis < 0 or axis >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    moved = np.moveaxis(arr, axis, -1)
    lead_shape = moved.shape[:-1]
    n = moved.shape[-1]
    flat_rows = moved.reshape(-1, n)
    out_vals = np.empty(flat_rows.shape[0], dtype=arr.dtype)
    out_idxs = np.empty(flat_rows.shape[0], dtype=np.int64)
    is_float = np.issubdtype(arr.dtype, np.floating)
    for r in range(flat_rows.shape[0]):
        row = flat_rows[r]
        if is_float:
            valid_idx = np.flatnonzero(~np.isnan(row))
        else:
            valid_idx = np.arange(n, dtype=np.int64)
        if valid_idx.size == 0:
            out_vals[r] = np.nan
            out_idxs[r] = 0
        else:
            order = np.argsort(row[valid_idx], kind="mergesort")
            pick = valid_idx[order[(valid_idx.size - 1) // 2]]
            out_vals[r] = row[pick]
            out_idxs[r] = int(pick)
    v_np = out_vals.reshape(lead_shape)
    i_np = out_idxs.reshape(lead_shape)
    if keepdim:
        v_np = np.expand_dims(v_np, axis=axis)
        i_np = np.expand_dims(i_np, axis=axis)
    with device_scope_like(input):
        v = _owner.jt.array(v_np).cast(dt)
        idx = _owner.jt.array(i_np).int64()
    if out is not None:
        out_v, out_i = out
        if tuple(out_v.shape) != tuple(v.shape):
            out_v.resize_(v.shape)
        out_v.copy_(v)
        if tuple(out_i.shape) != tuple(idx.shape):
            out_i.resize_(idx.shape)
        out_i.copy_(idx)
        return _owner._NanMedian(out_v, out_i)
    return _owner._NanMedian(v, idx)
