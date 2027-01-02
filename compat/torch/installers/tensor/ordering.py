"""Torch tensor ordering ownership."""
from functools import wraps
from importlib import import_module

from jittor._runtime import dispatch as _dispatch
from jittor._runtime.dispatch import backend_op
from ..._dispatch_mode import _active_threads

_owner = import_module(__package__)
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


def _write_ordering_out(out, vals, idxs, wrapper_cls, op_name, inputs=()):
    from jittor._core.dtypes import dtype_name as _dtype_name
    from ..core import _check_out_tuple_autograd
    _check_out_tuple_autograd(op_name, out, inputs=inputs, results=(vals, idxs), expected_len=2)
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
    return wrapper_cls((out_v, out_i))


def _sort_call(input, dim=-1, descending=False, *, out=None, **kwargs):
    args, options = (input,), {}
    if "stable" in kwargs:
        options["stable"] = kwargs["stable"]
        if dim != -1:
            options["dim"] = dim
        if descending:
            options["descending"] = descending
    elif descending:
        args += (dim, descending)
    elif dim != -1:
        args += (dim,)
    return args, options, out


def _topk_call(input, k, dim=-1, largest=True, sorted=True, *, out=None):
    args = (input, k, dim, largest, sorted)
    count = 5 if not sorted else 4 if not largest else 3 if dim != -1 else 2
    return args[:count], {}, out


def _median_call(input, dim=None, keepdim=False, *, keepdims=None, out=None):
    if dim is None:
        return (input,), {} if out is None else {"out": out}, None
    if keepdims is not None:
        keepdim = keepdims
    return (input, dim, True) if keepdim else (input, dim), {}, out


def _ordering_op(lower, result_type, out_type=None):
    """Preserve the Python call for overrides. Only ATen gets schema defaults trimmed."""
    def decorate(implementation):
        name = implementation.__name__

        @wraps(implementation)
        def public(*args, **kwargs):
            x = args[0] if args else kwargs.get("input")
            if _active_threads or type(x) is not _owner._DENSE_TYPE or kwargs.get("out") is not None:
                from ...wrapper_subclass import dispatch_torch_function, dispatch_torch_dispatch
                handled, result = dispatch_torch_function(public, args, kwargs)
                if handled:
                    return result
                operands, options, out = lower(*args, **kwargs)
                if out is not None:
                    if not isinstance(out, (tuple, list)) or len(out) != 2:
                        from ..core import _check_out_tuple_autograd
                        _check_out_tuple_autograd(name, out, expected_len=2)
                    options["values"], options["indices"] = out
                op = "sort" if name == "argsort" else name
                handled, result = dispatch_torch_dispatch(op, operands, options)
                if handled:
                    if name == "argsort":
                        return result[1]
                    if isinstance(result, (tuple, list)):
                        target_cls = out_type if (out is not None and out_type is not None) else result_type
                        return result if type(result) is target_cls else target_cls(result)
                    return result
            return implementation(*args, **kwargs)

        public.__qualname__ = "_VariableFunctionsClass." + name
        return public
    return decorate


@_ordering_op(_sort_call, _owner._Sort, _owner._SortOut)
def sort(input, dim=-1, descending=False, **kwargs):
    """Return Torch's ``(values, indices)`` pair for a sort along ``dim``."""
    out = kwargs.get("out")
    if out is not None:
        from ..core import _check_out_tuple_autograd
        _check_out_tuple_autograd("sort", out, inputs=(input,), expected_len=2)
    if isinstance(input, _owner.jt.Var) and input.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[-1, 0], but got {dim})"
            )
        res = _owner._Sort((input.clone(), _scalar_zero_index(_owner.jt, input)))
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
            res = _owner._Sort((input.clone(), idx))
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
                # The eager launcher allocates both outputs contiguously.
                if out is None:
                    return _owner._Sort(acl_res)
                res = _owner._Sort((acl_res[0], acl_res[1]))
            elif not stable:
                fast = _try_backend_order(_owner.jt, input, axis, 0, descending, 3, False)
                if fast is not None:
                    res = _owner._Sort((fast[0], fast[1]))
                else:
                    indices, values = _owner._NATIVE_ARGSORT(
                        input, dim=axis, descending=descending, dtype="int64"
                    )
                    res = _owner._Sort((values, indices))
            else:
                indices, values = _owner._NATIVE_ARGSORT(
                    input, dim=axis, descending=descending, stable=True
                )
                res = _owner._Sort((values, indices.int64()))
    if out is not None:
        return _write_ordering_out(out, res.values, res.indices, _owner._SortOut, "sort", inputs=(input,))
    vals, idxs = res.values, res.indices
    changed = False
    if isinstance(vals, _owner.jt.Var) and not vals._storage_is_contiguous():
        vals = vals.contiguous()
        changed = True
    if isinstance(idxs, _owner.jt.Var) and not idxs._storage_is_contiguous():
        idxs = idxs.contiguous()
        changed = True
    return _owner._Sort((vals, idxs)) if changed else res


@_ordering_op(_sort_call, _owner._Sort)
def argsort(input, dim=-1, descending=False, **kwargs):
    """Return only the sorting indices, as Torch's ``argsort`` does."""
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



@_ordering_op(_topk_call, _owner._TopK, _owner._TopKOut)
def topk(input, k, dim=-1, largest=True, sorted=True, *, out=None):
    """Return the ``k`` largest (or smallest) values and their indices.

    Backend selection is shared with native topk. The portable fallback keeps
    the existing argsort/gather path because native ACL slicing is restricted.
    """
    from jittor.ops.sorting import _select_topk_kernel, _validate_int_arg
    if out is not None:
        from ..core import _check_out_tuple_autograd
        _check_out_tuple_autograd("topk", out, inputs=(input,), expected_len=2)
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
        res = _owner._TopK((input.clone(), _scalar_zero_index(_owner.jt, input)))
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
            res = _owner._TopK((vals, idxs))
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
            if fast is not None and out is None:
                return _owner._TopK(fast)
            if fast is None:
                fast = _try_backend_order(_owner.jt, input, axis, k, largest, 0, False)
            if fast is not None:
                res = _owner._TopK((fast[0], fast[1]))
            else:
                kernel = _select_topk_kernel(input, k, dim, largest, sorted)
                if kernel is not None:
                    res = _owner._TopK(kernel(input, k, dim, largest, sorted))
                else:
                    indices, _ = _owner._NATIVE_ARGSORT(input, dim=axis, descending=largest)
                    window = [slice(None)] * rank
                    window[axis] = slice(0, k)
                    indices = indices[tuple(window)]
                    res = _owner._TopK((_owner._NATIVE_GATHER(input, axis, indices), indices.int64()))
        else:
            kernel = _select_topk_kernel(input, k, dim, largest, sorted)
            if kernel is not None:
                res = _owner._TopK(kernel(input, k, dim, largest, sorted))
            else:
                indices, _ = _owner._NATIVE_ARGSORT(input, dim=axis, descending=largest)
                window = [slice(None)] * rank
                window[axis] = slice(0, k)
                indices = indices[tuple(window)]
                res = _owner._TopK((_owner._NATIVE_GATHER(input, axis, indices), indices.int64()))
    vals, idxs = res.values, res.indices
    if isinstance(vals, _owner.jt.Var) and not vals._storage_is_contiguous():
        vals = vals.contiguous()
    if isinstance(idxs, _owner.jt.Var) and not idxs._storage_is_contiguous():
        idxs = idxs.contiguous()
    if out is not None:
        return _write_ordering_out(out, vals, idxs, _owner._TopKOut, "topk", inputs=(input,))
    return _owner._TopK((vals, idxs))


@_ordering_op(_median_call, _owner._Median, _owner._MedianOut)
def median(input, dim=None, keepdim=False, *, keepdims=None, out=None):
    """Return Torch's lower median, with indices when ``dim`` is given."""
    input_name = _owner._jittor_dtype_name(input.dtype)
    if input_name.startswith("complex"):
        if getattr(input.device, "type", "cpu") == "cpu":
            raise NotImplementedError('"median_cpu" not implemented for complex input')
        raise RuntimeError("Sort does not support complex dtypes on CPU")
    if input_name == "bool" and getattr(input.device, "type", "cpu") == "cpu":
        raise NotImplementedError('"median_cpu" not implemented for Bool')
    if keepdims is not None:
        keepdim = bool(keepdims)
    if dim is None:
        if out is not None:
            from ..core import _check_out_autograd
            _check_out_autograd("median", out, inputs=(input,))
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
    if out is not None:
        from ..core import _check_out_tuple_autograd
        _check_out_tuple_autograd("median", out, inputs=(input,), expected_len=2)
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
        if int(input.shape[axis]) == 0:
            raise IndexError(f"median(): Expected reduction dim {dim} to have non-zero size.")
        if int(input.numel()) == 0:
            from ...frontend import tensor_frontend
            from ...tensor_state import compatibility_owner
            from jittor._core.dtypes import dtype_name as _dtype_name
            from jittor._core.var import device_scope_like
            target = compatibility_owner(_owner.jt)
            out_shape = tuple(
                1 if i == axis else int(input.shape[i]) for i in range(input.ndim)
            ) if keepdim else tuple(
                int(input.shape[i]) for i in range(input.ndim) if i != axis
            )
            with device_scope_like(input, prefer_reference=True), tensor_frontend(target.Var, like=input):
                v = _owner.jt.empty(out_shape, dtype=_dtype_name(input.dtype))
                idx = _owner.jt.empty(out_shape, dtype="int64")
        else:
            from jittor._runtime.dispatch import try_dispatch
            from jittor.ops.sorting import _propagate_dim_median_nan
            from ...frontend import tensor_frontend
            from ...tensor_state import compatibility_owner
            target = compatibility_owner(_owner.jt)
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
            with tensor_frontend(target.Var, like=input):
                v, idx = _propagate_dim_median_nan(input, v, idx, axis, bool(keepdim))
    if isinstance(v, _owner.jt.Var) and not v._storage_is_contiguous():
        v = v.contiguous()
    if isinstance(idx, _owner.jt.Var) and not idx._storage_is_contiguous():
        idx = idx.contiguous()
    if out is not None:
        return _write_ordering_out(out, v, idx, _owner._MedianOut, "median", inputs=(input,))
    return _owner._Median((v, idx))


_KEEPDIM_UNSET = object()


@_ordering_op(_median_call, _owner._NanMedian, _owner._NanMedianOut)
def nanmedian(input, dim=None, keepdim=_KEEPDIM_UNSET, *, keepdims=None, out=None):
    """Return Torch's lower median ignoring NaN values."""
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    if dim is None:
        if keepdim is not _KEEPDIM_UNSET or keepdims is not None:
            raise TypeError(
                "nanmedian() received an invalid combination of arguments - "
                "got (Tensor, keepdim=bool)"
            )
        if out is not None:
            raise TypeError(
                "nanmedian() received an invalid combination of arguments - "
                "got (Tensor, out=Tensor)"
            )
    keepdim = bool(keepdims) if keepdims is not None else (
        False if keepdim is _KEEPDIM_UNSET else bool(keepdim)
    )
    dt = dtype_name(input.dtype)
    is_float = bool(input.dtype.is_float())
    target = compatibility_owner(_owner.jt)
    if dim is None:
        with device_scope_like(input, prefer_reference=True), tensor_frontend(target.Var, like=input):
            if int(input.numel()) == 0:
                if not is_float:
                    raise IndexError("median(): Expected reduction dim to have non-zero size.")
                return _owner.jt.full((), float("nan"), dtype=dt)
            if input.ndim == 0:
                return input.clone()
            flat = input.reshape(-1)
            if is_float:
                nan_mask = _owner.jt.isnan(flat)
                clean = _owner.jt.ternary(
                    nan_mask,
                    _owner.jt.full_like(flat, float("nan")),
                    _owner.jt.ternary(flat == 0, _owner.jt.zeros_like(flat), flat),
                )
                valid_count = (~nan_mask).int64().sum()
            else:
                clean = flat
                valid_count = _owner.jt.array(int(flat.numel()), dtype="int64")
            indices, _ = _owner._NATIVE_ARGSORT(
                clean, dim=0, descending=False, dtype="int64", stable=True
            )
            k = (_owner.jt.maximum(valid_count - 1, 0) // 2).int64().reshape((1,))
            pick = _owner.jt.gather(indices, 0, k)
            res = _owner.jt.gather(flat, 0, pick).reshape(())
            if is_float:
                res = _owner.jt.ternary(
                    valid_count == 0, _owner.jt.full_like(res, float("nan")), res
                )
            return res

    rank = input.ndim
    if out is not None:
        from ..core import _check_out_tuple_autograd
        _check_out_tuple_autograd("nanmedian", out, inputs=(input,), expected_len=2)
    if rank == 0:
        if int(dim) not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[-1, 0], but got {dim})"
            )
        with device_scope_like(input, prefer_reference=True), tensor_frontend(target.Var, like=input):
            v, idx = input.clone(), _scalar_zero_index(_owner.jt, input)
    else:
        axis = dim if dim >= 0 else dim + rank
        if axis < 0 or axis >= rank:
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[{-rank}, {rank - 1}], but got {dim})"
            )
        if int(input.shape[axis]) == 0:
            raise IndexError(f"median(): Expected reduction dim {dim} to have non-zero size.")
        keep_shape = tuple(1 if i == axis else int(input.shape[i]) for i in range(rank))
        squeezed_shape = tuple(int(input.shape[i]) for i in range(rank) if i != axis)
        out_shape = keep_shape if keepdim else squeezed_shape
        with device_scope_like(input, prefer_reference=True), tensor_frontend(target.Var, like=input):
            if int(input.numel()) == 0:
                v = _owner.jt.empty(out_shape, dtype=dt)
                idx = _owner.jt.empty(out_shape, dtype="int64")
            else:
                if is_float:
                    nan_mask = _owner.jt.isnan(input)
                    clean = _owner.jt.ternary(
                        nan_mask,
                        _owner.jt.full_like(input, float("nan")),
                        _owner.jt.ternary(input == 0, _owner.jt.zeros_like(input), input),
                    )
                    valid_count = (~nan_mask).int64().sum(dim=axis, keepdims=True)
                else:
                    clean = input
                    valid_count = _owner.jt.full(
                        keep_shape, int(input.shape[axis]), dtype="int64"
                    )
                indices, _ = _owner._NATIVE_ARGSORT(
                    clean, dim=axis, descending=False, dtype="int64", stable=True
                )
                k = (_owner.jt.maximum(valid_count - 1, 0) // 2).int64()
                idx_keep = _owner.jt.gather(indices, axis, k)
                if is_float:
                    idx_keep = _owner.jt.ternary(
                        valid_count == 0, _owner.jt.zeros_like(idx_keep), idx_keep
                    )
                v_keep = _owner.jt.gather(input, axis, idx_keep)
                v = v_keep if keepdim else v_keep.reshape(squeezed_shape)
                idx = idx_keep if keepdim else idx_keep.reshape(squeezed_shape)
    if isinstance(v, _owner.jt.Var) and not v._storage_is_contiguous():
        v = v.contiguous()
    if isinstance(idx, _owner.jt.Var) and not idx._storage_is_contiguous():
        idx = idx.contiguous()
    if out is not None:
        return _write_ordering_out(out, v, idx, _owner._NanMedianOut, "nanmedian", inputs=(input,))
    return _owner._NanMedian((v, idx))
