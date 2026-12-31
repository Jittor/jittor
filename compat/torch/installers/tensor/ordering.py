"""Torch tensor ordering ownership."""
from jittor._runtime import dispatch as _dispatch
from jittor._runtime.dispatch import backend_op

_ORIG_SELECT_KERNEL = _dispatch.select_kernel
_ORIG_DISPATCH_CONTEXT = _dispatch.dispatch_context
_ORIG_BACKEND_OF = _dispatch.dispatch_context._backend_of


def _try_backend_order(jt, x, dim, k, largest, mode, keepdim):
    if not isinstance(x, jt.Var) or x.ndim == 0 or x.numel() <= 0:
        return None
    axis = dim if dim >= 0 else dim + x.ndim
    if axis != x.ndim - 1:
        return None
    return backend_op("order")(x, int(k), bool(largest), int(mode), bool(keepdim))


_ORIG_TRY_BACKEND_ORDER = _try_backend_order


def _scalar_zero_index(jt, x):
    from jittor._core.var import _zeros_with_frontend
    return _zeros_with_frontend(x, (), "int64")


def _write_ordering_out(out, vals, idxs, wrapper_cls, op_name):
    from jittor._core.dtypes import dtype_name as _dtype_name
    out_v, out_i = out
    if _dtype_name(out_v.dtype) != _dtype_name(vals.dtype):
        raise RuntimeError(
            f"{op_name}(): expected out values dtype {vals.dtype}, got {out_v.dtype}"
        )
    if _dtype_name(out_i.dtype) != "int64":
        raise RuntimeError(
            f"{op_name}(): expected out indices dtype int64, got {out_i.dtype}"
        )
    v_dev = getattr(vals, "device", None)
    if v_dev is not None:
        if getattr(out_v, "device", None) != v_dev:
            raise RuntimeError(
                f"{op_name}(): expected out values on device {v_dev}, got {getattr(out_v, 'device', None)}"
            )
        if getattr(out_i, "device", None) != v_dev:
            raise RuntimeError(
                f"{op_name}(): expected out indices on device {v_dev}, got {getattr(out_i, 'device', None)}"
            )
    if tuple(out_v.shape) != tuple(vals.shape):
        out_v.resize_(vals.shape)
    if tuple(out_i.shape) != tuple(idxs.shape):
        out_i.resize_(idxs.shape)
    out_v.copy_(vals)
    out_i.copy_(idxs)
    return wrapper_cls(out_v, out_i)


def sort(input, dim=-1, descending=False, **kwargs):
    """Return Torch's ``(values, indices)`` pair for a sort along ``dim``."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    out = kwargs.get("out")
    if isinstance(input, _owner.jt.Var) and input.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[-1, 0], but got {dim})"
            )
        res = _owner._Sort(input.clone(), _scalar_zero_index(_owner.jt, input))
    else:
        axis = int(dim) if int(dim) >= 0 else int(dim) + input.ndim
        if axis < 0 or axis >= input.ndim:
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
            res = _owner._Sort(input.clone(), idx)
        else:
            stable = bool(kwargs.get("stable", False))
            acl_sort = getattr(_owner.jt.core, "_acl_eager_sort", None)
            acl_res = (
                acl_sort(input, axis, bool(descending), stable)
                if (acl_sort is not None
                    and _dispatch.select_kernel is _ORIG_SELECT_KERNEL
                    and _dispatch.dispatch_context is _ORIG_DISPATCH_CONTEXT
                    and _dispatch.dispatch_context._backend_of is _ORIG_BACKEND_OF
                    and _try_backend_order is _ORIG_TRY_BACKEND_ORDER)
                else None
            )
            if acl_res is not None:
                res = _owner._Sort(acl_res[0], acl_res[1])
            elif not stable:
                fast = _try_backend_order(_owner.jt, input, axis, 0, descending, 3, False)
                if fast is not None:
                    res = _owner._Sort(fast[0], fast[1])
                else:
                    indices, values = _owner._NATIVE_ARGSORT(
                        input, dim=axis, descending=descending, dtype="int64"
                    )
                    res = _owner._Sort(values, indices)
            else:
                indices, values = _owner._NATIVE_ARGSORT(
                    input, dim=axis, descending=descending, stable=True
                )
                res = _owner._Sort(values, indices.int64())
    if out is not None:
        return _write_ordering_out(out, res.values, res.indices, _owner._Sort, "sort")
    vals, idxs = res.values, res.indices
    changed = False
    if isinstance(vals, _owner.jt.Var) and not vals._storage_is_contiguous():
        vals = vals.contiguous()
        changed = True
    if isinstance(idxs, _owner.jt.Var) and not idxs._storage_is_contiguous():
        idxs = idxs.contiguous()
        changed = True
    return _owner._Sort(vals, idxs) if changed else res


def argsort(input, dim=-1, descending=False, **kwargs):
    """Return only the sorting indices, as Torch's ``argsort`` does."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if isinstance(input, _owner.jt.Var) and input.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[-1, 0], but got {dim})"
            )
        return _scalar_zero_index(_owner.jt, input)
    axis = int(dim) if int(dim) >= 0 else int(dim) + input.ndim
    if axis < 0 or axis >= input.ndim:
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
        from jittor._runtime.dispatch import try_dispatch
        fast_idx = try_dispatch("tensor.argsort_indices", input, axis, bool(descending))
        if fast_idx is not None:
            return fast_idx
        fast = _try_backend_order(_owner.jt, input, axis, 0, descending, 4, False)
        if fast is not None:
            return fast[1]
    res = _owner._NATIVE_ARGSORT(
        input, dim=axis, descending=descending, stable=bool(kwargs.get("stable", False))
    )[0].int64()
    if isinstance(res, _owner.jt.Var) and not res._storage_is_contiguous():
        res = res.contiguous()
    return res



def topk(input, k, dim=-1, largest=True, sorted=True, *, out=None):
    """Return the ``k`` largest (or smallest) values and their indices.

    Backend selection is shared with native topk. The portable fallback keeps
    the existing argsort/gather path because native ACL slicing is restricted.
    """
    from importlib import import_module as _import_module
    from jittor.ops.sorting import _select_topk_kernel, _validate_int_arg
    _owner = _import_module(__package__)
    k = _validate_int_arg(k, "k")
    dim = _validate_int_arg(dim, "dim")
    rank = input.ndim
    if rank == 0:
        if dim not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[-1, 0], but got {dim})"
            )
        if k < 0 or k > 1:
            raise RuntimeError(f"selected index k out of range (k={k} for scalar input)")
        res = _owner._TopK(input.clone(), _scalar_zero_index(_owner.jt, input))
    else:
        axis = dim if dim >= 0 else dim + rank
        if axis < 0 or axis >= rank:
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[{-rank}, {rank - 1}], but got {dim})"
            )
        dim_size = int(input.shape[axis])
        if k < 0 or k > dim_size:
            raise RuntimeError(
                f"selected index k out of range (k={k}, dim size={dim_size})"
            )
        if k == 0 or input.numel() == 0:
            out_shape = list(input.shape)
            out_shape[axis] = k
            window = (slice(None),) * axis + (slice(0, k),)
            vals = input[window]
            from jittor._core.var import device_scope_like
            with device_scope_like(input, prefer_reference=True):
                idxs = _owner.jt.empty(tuple(out_shape), dtype="int64")
            res = _owner._TopK(vals, idxs)
        elif k > 0 and isinstance(input, _owner.jt.Var) and k <= int(input.shape[axis]):
            acl_topk = getattr(_owner.jt.core, "_acl_eager_topk", None)
            fast = (
                acl_topk(input, int(k), axis, bool(largest), bool(sorted))
                if (acl_topk is not None
                    and isinstance(k, int) and not isinstance(k, bool)
                    and getattr(_select_topk_kernel, "__module__", None) == "jittor.ops.sorting"
                    and getattr(_select_topk_kernel, "__name__", None) == "_select_topk_kernel"
                    and getattr(_select_topk_kernel, "__wrapped__", None) is None
                    and _try_backend_order is _ORIG_TRY_BACKEND_ORDER
                    and _dispatch.select_kernel is _ORIG_SELECT_KERNEL
                    and _dispatch.dispatch_context is _ORIG_DISPATCH_CONTEXT
                    and _dispatch.dispatch_context._backend_of is _ORIG_BACKEND_OF)
                else None
            )
            if fast is None:
                fast = _try_backend_order(_owner.jt, input, axis, k, largest, 0, False)
            if fast is not None:
                res = _owner._TopK(fast[0], fast[1])
            else:
                kernel = _select_topk_kernel(input, k, dim, largest, sorted)
                if kernel is not None:
                    res = _owner._TopK(*kernel(input, k, dim, largest, sorted))
                else:
                    indices, _ = _owner._NATIVE_ARGSORT(input, dim=axis, descending=largest)
                    window = [slice(None)] * rank
                    window[axis] = slice(0, k)
                    indices = indices[tuple(window)]
                    res = _owner._TopK(_owner._NATIVE_GATHER(input, axis, indices), indices.int64())
        else:
            kernel = _select_topk_kernel(input, k, dim, largest, sorted)
            if kernel is not None:
                res = _owner._TopK(*kernel(input, k, dim, largest, sorted))
            else:
                indices, _ = _owner._NATIVE_ARGSORT(input, dim=axis, descending=largest)
                window = [slice(None)] * rank
                window[axis] = slice(0, k)
                indices = indices[tuple(window)]
                res = _owner._TopK(_owner._NATIVE_GATHER(input, axis, indices), indices.int64())
    vals, idxs = res.values, res.indices
    if isinstance(vals, _owner.jt.Var) and not vals._storage_is_contiguous():
        vals = vals.contiguous()
    if isinstance(idxs, _owner.jt.Var) and not idxs._storage_is_contiguous():
        idxs = idxs.contiguous()
    if out is not None:
        return _write_ordering_out(out, vals, idxs, _owner._TopK, "topk")
    return _owner._TopK(vals, idxs)


def median(input, dim=None, keepdim=False, *, keepdims=None, out=None):
    """Return Torch's lower median, with indices when ``dim`` is given."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if keepdims is not None:
        keepdim = bool(keepdims)
    if dim is None:
        res = _owner._NATIVE_MEDIAN(input, keepdim=keepdim)
        if out is not None:
            from jittor._core.dtypes import dtype_name as _dtype_name
            if _dtype_name(out.dtype) != _dtype_name(res.dtype):
                raise RuntimeError(f"median(): expected out dtype {res.dtype}, got {out.dtype}")
            r_dev = getattr(res, "device", None)
            if r_dev is not None and getattr(out, "device", None) != r_dev:
                raise RuntimeError(
                    f"median(): expected out on device {r_dev}, got {getattr(out, 'device', None)}"
                )
            if tuple(out.shape) != tuple(res.shape):
                out.resize_(res.shape)
            return out.copy_(res)
        return res
    if isinstance(input, _owner.jt.Var) and input.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[-1, 0], but got {dim})"
            )
        v, idx = input.clone(), _scalar_zero_index(_owner.jt, input)
    else:
        axis = dim if dim >= 0 else dim + input.ndim
        if axis < 0 or axis >= input.ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[-{input.ndim}, {input.ndim - 1}], but got {dim})")
        from jittor._runtime.dispatch import try_dispatch
        fast = try_dispatch("tensor.median", input, axis, bool(keepdim))
        if fast is None:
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
    if isinstance(v, _owner.jt.Var) and not v._storage_is_contiguous():
        v = v.contiguous()
    if isinstance(idx, _owner.jt.Var) and not idx._storage_is_contiguous():
        idx = idx.contiguous()
    if out is not None:
        return _write_ordering_out(out, v, idx, _owner._Median, "median")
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
