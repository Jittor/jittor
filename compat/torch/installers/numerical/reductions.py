from jittor._core.dtypes import dtype_name as _jittor_dtype_name
"""Torch numerical reductions operations."""

import operator
from functools import lru_cache

from jittor._core.dtypes import dtype_name

_CUDA_EAGER_BOOL_REDUCE = None
_CUDA_EAGER_BOOL_REDUCE_INIT = False


def _get_cuda_eager_bool_reduce():
    global _CUDA_EAGER_BOOL_REDUCE, _CUDA_EAGER_BOOL_REDUCE_INIT
    if not _CUDA_EAGER_BOOL_REDUCE_INIT:
        from jittor import core as _jt_core
        _CUDA_EAGER_BOOL_REDUCE = getattr(_jt_core, "_cuda_eager_bool_reduce", None)
        _CUDA_EAGER_BOOL_REDUCE_INIT = True
    return _CUDA_EAGER_BOOL_REDUCE


def _reduction_dims(ndim, d, *, allow_trailing_bool=False):
    requested = d if isinstance(d, (tuple, list)) else (d,)
    rank = max(ndim, 1)
    dims = []
    for value in requested:
        if isinstance(value, bool) and not (allow_trailing_bool and dims):
            raise TypeError("expected an integer dimension, got bool")
        value = operator.index(value)
        if not -rank <= value < rank:
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                "[%d, %d], but got %d)" % (-rank, rank - 1, value))
        value %= rank
        if value in dims:
            raise RuntimeError("dim %d appears multiple times in the list of dims" % value)
        dims.append(value)
    return tuple(dims)


def _reduce_alias(native, input, dim=None, keepdim=False, *, axis=None,
                  keepdims=None, out=None, _is_all=None):
    d = axis if axis is not None else dim
    kd = keepdims if keepdims is not None else keepdim
    if d is None and not kd and out is None and _is_all is not None:
        eager_fn = _CUDA_EAGER_BOOL_REDUCE if _CUDA_EAGER_BOOL_REDUCE_INIT else _get_cuda_eager_bool_reduce()
        if eager_fn is not None:
            fast = eager_fn(input, _is_all)
            if fast is not None:
                return fast
    if d is not None and type(d) is not int:
        op_name = "all" if _is_all else "any"
        if isinstance(d, str):
            raise RuntimeError(
                "Invalid name: a valid identifier contains only digits, "
                "alphabetical characters, and/or underscore and starts with "
                "a non-digit. got: %r." % (d,)
            )
        if isinstance(d, (tuple, list)):
            for item in d:
                if isinstance(item, str):
                    raise RuntimeError(
                        "Invalid name: a valid identifier contains only digits, "
                        "alphabetical characters, and/or underscore and starts with "
                        "a non-digit. got: %r." % (item,)
                    )
                if isinstance(item, bool) or type(item) is not int:
                    raise TypeError(
                        "%s() received an invalid combination of arguments - "
                        "got (Tensor, dim=%s)" % (op_name, type(d).__name__)
                    )
        else:
            raise TypeError(
                "%s() received an invalid combination of arguments - "
                "got (Tensor, dim=%s)" % (op_name, type(d).__name__)
            )
    if type(d) is int and input.ndim > 0:
        rank = input.ndim
        if not -rank <= d < rank:
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                "[%d, %d], but got %d)" % (-rank, rank - 1, d))
        result = native(input, d if d >= 0 else d + rank, keepdims=kd)
    else:
        dims = tuple(range(input.ndim)) if d is None else _reduction_dims(input.ndim, d)
        # An empty explicit axis tuple performs no reduction in Torch. Native
        # Jittor uses () for all axes, so handle this and scalar inputs separately.
        if input.ndim == 0 or (d is not None and not dims):
            result = input != 0
        else:
            result = native(input, dims, keepdims=kd)
    # Torch retains the legacy byte-mask result for uint8 inputs; every other
    # input dtype returns bool. Both the truth conversion and cast stay on device.
    if dtype_name(input.dtype) == "uint8":
        result = result.cast("uint8")
    if out is not None:
        if dtype_name(out.dtype) not in ("bool", "uint8"):
            raise RuntimeError(f"all/any: expected out tensor with bool or uint8 dtype, got {out.dtype}")
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(tuple(result.shape))
        out.copy_(result)
        return out
    return result


def all(input, dim=None, keepdim=False, *, axis=None, keepdims=None, out=None):
    from . import (
        _native_all,
        _reduce_alias,
    )
    return _reduce_alias(_native_all, input, dim, keepdim,
                         axis=axis, keepdims=keepdims, out=out, _is_all=True)


def any(input, dim=None, keepdim=False, *, axis=None, keepdims=None, out=None):
    from . import (
        _native_any,
        _reduce_alias,
    )
    return _reduce_alias(_native_any, input, dim, keepdim,
                         axis=axis, keepdims=keepdims, out=out, _is_all=False)


def _nansum_impl(input, dim=None, keepdim=False, **kwargs):
    from . import (
        jt,
    )
    # Replace only NaNs with zero; preserve +inf / -inf untouched.
    values = jt.ternary(jt.isnan(input), jt.zeros_like(input), input)
    if dim is None:
        out = values.sum()
        return out.reshape((1,) * input.ndim) if (keepdim and input.ndim > 0) else out
    return values.sum(dim, keepdims=keepdim)


def nansum(input, dim=None, keepdim=False, **kwargs):
    """Sum tensor values while treating NaNs as zero."""
    from . import (
        _nansum_impl,
    )
    return _nansum_impl(input, dim=dim, keepdim=keepdim, **kwargs)


def _nanmean_impl(input, dim=None, keepdim=False, dtype=None, **kwargs):
    from . import (
        jt,
    )
    from jittor._core.dtypes import dtype_name as _dtype_name
    in_dt = _dtype_name(input.dtype)
    out_dt = _dtype_name(dtype) if dtype is not None else in_dt
    acc_dt = "float32" if out_dt in ("float16", "bfloat16") else out_dt
    work = input.cast(acc_dt) if in_dt != acc_dt else input
    valid = jt.logical_not(jt.isnan(work))
    count = valid.cast(acc_dt)
    values = jt.ternary(valid, work, jt.zeros_like(work))
    if dim is None:
        res = values.sum() / count.sum()
        if keepdim and input.ndim > 0:
            res = res.reshape((1,) * input.ndim)
    else:
        res = values.sum(dim, keepdims=keepdim) / count.sum(dim, keepdims=keepdim)
    return res.cast(out_dt) if _dtype_name(res.dtype) != out_dt else res


def nanmean(input, dim=None, keepdim=False, **kwargs):
    """Mean tensor values while ignoring NaNs in the denominator."""
    from . import (
        _nanmean_impl,
    )
    return _nanmean_impl(input, dim=dim, keepdim=keepdim, **kwargs)


def _quantile_impl(input, q, dim=None, keepdim=False,
                   interpolation="linear", **kwargs):
    from . import (
        jt,
        np,
    )
    values = input._jt_host_numpy()
    quantile = q._jt_host_numpy() if isinstance(q, jt.Var) else q
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    out = kwargs.get("out", None)
    dt = dtype_name(input.dtype)
    axis = dim
    if values.ndim == 0 and axis is not None:
        if int(axis) not in (0, -1):
            raise IndexError(f"Dimension out of range (expected [-1, 0], got {axis})")
        axis = None
    try:
        result = np.quantile(
            values, quantile, axis=axis, keepdims=keepdim, method=interpolation)
    except TypeError:
        result = np.quantile(
            values, quantile, axis=axis, keepdims=keepdim, interpolation=interpolation)
    np_dt = np.float64 if dt == "float64" else np.float32
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    with device_scope_like(input), tensor_frontend(target.Var, like=input):
        res = jt.array(np.asarray(result, dtype=np_dt), dtype=dt)
        if dtype_name(res.dtype) != dt:
            res = res.cast(dt)
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


def quantile(input, q, dim=None, keepdim=False,
             interpolation="linear", **kwargs):
    """Return a NumPy-backed quantile result honoring ``interpolation`` and dtype/device."""
    from . import (
        _quantile_impl,
    )
    return _quantile_impl(
        input, q, dim=dim, keepdim=keepdim,
        interpolation=interpolation, **kwargs)


def _nanquantile_impl(input, q, dim=None, keepdim=False,
                      interpolation="linear", **kwargs):
    from . import (
        jt,
        np,
    )
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    out = kwargs.get("out", None)
    values = input._jt_host_numpy()
    quantile = q._jt_host_numpy() if isinstance(q, jt.Var) else q
    dt = dtype_name(input.dtype)
    axis = dim
    if values.ndim == 0 and axis is not None:
        if int(axis) not in (0, -1):
            raise IndexError(f"Dimension out of range (expected [-1, 0], got {axis})")
        axis = None
    try:
        result = np.nanquantile(
            values, quantile, axis=axis, keepdims=keepdim, method=interpolation)
    except TypeError:
        result = np.nanquantile(
            values, quantile, axis=axis, keepdims=keepdim, interpolation=interpolation)
    np_dt = np.float64 if dt == "float64" else np.float32
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    with device_scope_like(input), tensor_frontend(target.Var, like=input):
        res = jt.array(np.asarray(result, dtype=np_dt), dtype=dt)
        if dtype_name(res.dtype) != dt:
            res = res.cast(dt)
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


def nanquantile(input, q, dim=None, keepdim=False,
                interpolation="linear", **kwargs):
    """Return a NumPy-backed NaN-ignoring quantile for CPU tensors."""
    from . import (
        _nanquantile_impl,
    )
    return _nanquantile_impl(
        input, q, dim=dim, keepdim=keepdim,
        interpolation=interpolation, **kwargs)


def _var_mean_impl(input, dim=None, unbiased=None, keepdim=False,
                   correction=None, out=None, keepdims=None, **kwargs):
    from ..tensor.reductions import var as _tensor_var
    if isinstance(dim, bool):
        if unbiased is not None:
            raise TypeError("var_mean() got multiple values for argument 'unbiased'")
        unbiased = dim
        dim = None
    if keepdims is not None:
        keepdim = bool(keepdims)
    else:
        keepdim = bool(keepdim)
    variance = _tensor_var(
        input, dim=dim, keepdim=keepdim, unbiased=unbiased, correction=correction,
    )
    if dim is None:
        mean = input.mean()
        if keepdim and input.ndim > 0:
            mean = mean.reshape((1,) * input.ndim)
    else:
        mean = input.mean(dim=dim, keepdim=keepdim)
    if dim is None and keepdim and input.ndim > 0 and tuple(variance.shape) != (1,) * input.ndim:
        variance = variance.reshape((1,) * input.ndim)
    if out is not None:
        out_var, out_mean = out
        if tuple(out_var.shape) != tuple(variance.shape):
            out_var.assign(variance.cast(out_var.dtype))
        else:
            out_var.copy_(variance)
        if tuple(out_mean.shape) != tuple(mean.shape):
            out_mean.assign(mean.cast(out_mean.dtype))
        else:
            out_mean.copy_(mean)
        return out_var, out_mean
    return variance, mean


def _std_mean_impl(input, dim=None, unbiased=None, keepdim=False,
                   correction=None, out=None, keepdims=None, **kwargs):
    from jittor._core.var import _std_sqrt
    variance, mean = _var_mean_impl(
        input, dim=dim, unbiased=unbiased, keepdim=keepdim,
        correction=correction, out=None, keepdims=keepdims, **kwargs)
    std = _std_sqrt(variance)
    if out is not None:
        out_std, out_mean = out
        if tuple(out_std.shape) != tuple(std.shape):
            out_std.assign(std.cast(out_std.dtype))
        else:
            out_std.copy_(std)
        if tuple(out_mean.shape) != tuple(mean.shape):
            out_mean.assign(mean.cast(out_mean.dtype))
        else:
            out_mean.copy_(mean)
        return out_std, out_mean
    return std, mean


def std_mean(input, dim=None, unbiased=None, keepdim=False,
             correction=None, out=None, **kwargs):
    """Return standard deviation and mean matching Torch semantics."""
    from . import (
        _std_mean_impl,
    )
    return _std_mean_impl(
        input, dim=dim, unbiased=unbiased, keepdim=keepdim,
        correction=correction, out=out, **kwargs)


def var_mean(input, dim=None, unbiased=None, keepdim=False,
             correction=None, out=None, **kwargs):
    """Return variance and mean matching Torch semantics."""
    from . import (
        _var_mean_impl,
    )
    return _var_mean_impl(
        input, dim=dim, unbiased=unbiased, keepdim=keepdim,
        correction=correction, out=out, **kwargs)


def _aminmax_impl(input, dim=None, keepdim=False):
    from . import (
        _AminMax,
    )
    input_name = _jittor_dtype_name(input.dtype)
    if input_name.startswith("complex"):
        raise NotImplementedError("aminmax does not support complex input")
    if dim is None:
        lo, hi = input.min(), input.max()
        if input_name == "bool":
            lo, hi = lo.cast("bool"), hi.cast("bool")
        if keepdim and input.ndim > 0:
            sh = (1,) * input.ndim
            lo, hi = lo.reshape(sh), hi.reshape(sh)
        return _AminMax((lo, hi))
    if input.ndim == 0:
        if isinstance(dim, (tuple, list)):
            raise TypeError("aminmax(): argument 'dim' must be int or None")
        if int(dim) not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})"
            )
        return _AminMax((input.clone(), input.clone()))
    lo = input.min(dim, keepdims=keepdim)
    hi = input.max(dim, keepdims=keepdim)
    if input_name == "bool":
        lo, hi = lo.cast("bool"), hi.cast("bool")
    return _AminMax((lo, hi))


def aminmax(input, dim=None, keepdim=False, *, out=None):
    """Return named minimum and maximum reductions."""
    from . import (
        _aminmax_impl,
        jt,
    )
    if out is None:
        return _aminmax_impl(input, dim=dim, keepdim=keepdim)
    from ..core import _is_trainable_leaf_or_leaf_view, _out_without_derivative
    from ...context import get_install_context
    if not isinstance(out, (tuple, list)):
        raise TypeError(
            f"aminmax(): argument 'out' must be tuple of Tensors, not {type(out).__name__}"
        )
    if len(out) != 2:
        raise TypeError(f"aminmax(): expected tuple of 2 elements but got {len(out)}")
    for idx, item in enumerate(out):
        if not isinstance(item, jt.Var):
            raise TypeError(
                f"aminmax(): expected Tensor as element {idx} in argument 'out', "
                f"but got {type(item).__name__}"
            )
    out_min, out_max = out
    grad_enabled = not jt.flags.no_grad
    if grad_enabled and (
        _is_trainable_leaf_or_leaf_view(out_min)
        or _is_trainable_leaf_or_leaf_view(out_max)
    ):
        raise RuntimeError(
            "aten::aminmax(): functions with out=... arguments don't support "
            "automatic differentiation, but one of the arguments requires grad."
        )
    with jt.no_grad():
        res = _aminmax_impl(input, dim=dim, keepdim=keepdim)
    res_dt = str(res.min.dtype).replace("torch.", "")
    in_dev = getattr(input, "device", None)
    for target_buf, label in ((out_min, "min"), (out_max, "max")):
        buf_dt = str(target_buf.dtype).replace("torch.", "")
        if buf_dt != res_dt:
            raise RuntimeError(
                f"aminmax(): expected out.{label} dtype {res_dt}, got {buf_dt}"
            )
        if getattr(target_buf, "device", None) != in_dev:
            raise RuntimeError(
                f"aminmax(): expected out.{label} on device {in_dev}, got {getattr(target_buf, 'device', None)}"
            )
    wrapped_min = None
    wrapped_max = None
    if grad_enabled:
        sources = []
        for candidate in (input, out_min, out_max):
            if (
                isinstance(candidate, jt.Var)
                and bool(getattr(candidate, "requires_grad", False))
                and not _any_is(sources, candidate)
            ):
                sources.append(candidate)
        if sources:
            torch_mod = get_install_context(jt).target_namespace
            wrapped_min = _out_without_derivative(torch_mod, "aminmax", res.min, sources)
            wrapped_max = _out_without_derivative(torch_mod, "aminmax", res.max, sources)
    for target_buf, value, wrapped in (
        (out_min, res.min, wrapped_min),
        (out_max, res.max, wrapped_max),
    ):
        if tuple(target_buf.shape) != tuple(value.shape):
            if getattr(target_buf, "_is_meta", False):
                target_buf.assign(value)
                if wrapped is not None:
                    target_buf.copy_(wrapped)
                continue
            target_buf.resize_(tuple(value.shape))
        target_buf.copy_(wrapped if wrapped is not None else value)
    from ...return_types import aminmax_out
    return aminmax_out((out_min, out_max))


def _any_is(items, target):
    for item in items:
        if item is target:
            return True
    return False


def _logcumsumexp_impl(input, dim):
    from . import (
        jt,
    )
    from ..tensor.arithmetic import logaddexp as _logaddexp
    nd = input.ndim
    if nd == 0:
        if int(dim) not in (0, -1):
            raise IndexError(f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})")
        return input.clone()
    d = int(dim) + nd if int(dim) < 0 else int(dim)
    if d < 0 or d >= nd:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {dim})")
    in_dn = str(input.dtype).replace("torch.", "")
    out_dn = in_dn if in_dn in ("float16", "bfloat16", "float32", "float64") else "float32"
    length = int(input.shape[d])
    if length <= 1 or input.numel() == 0:
        return input.cast(out_dn) if out_dn != in_dn else input.clone()
    # Hillis-Steele O(log L) parallel prefix scan with overflow/underflow-safe logaddexp.
    compute_dn = "float32" if out_dn in ("float16", "bfloat16") else out_dn
    out = input.cast(compute_dn) if in_dn != compute_dn else input
    step = 1
    while step < length:
        prefix = [slice(None)] * nd
        suffix = [slice(None)] * nd
        head = [slice(None)] * nd
        prefix[d] = slice(0, length - step)
        suffix[d] = slice(step, length)
        head[d] = slice(0, step)
        combined = _logaddexp(out[tuple(suffix)], out[tuple(prefix)])
        out = jt.concat([out[tuple(head)], combined], dim=d)
        step <<= 1
    if str(out.dtype).replace("torch.", "") != out_dn:
        out = out.cast(out_dn)
    return out


def logcumsumexp(input, dim):
    """Return cumulative log-sum-exp values along ``dim``."""
    from . import (
        _logcumsumexp_impl,
    )
    return _logcumsumexp_impl(input, dim)


@lru_cache(maxsize=1)
def _fixed_row_logsumexp_class():
    """Build the Torch-only CUDA path and its first/second derivative rules."""
    from . import jt
    from jittor._runtime.dispatch import try_dispatch

    class _FixedRowLogsumexpVJP(jt.Function):
        def _run_call(self, x, seed, lse):
            self.original = jt.ops.reshape(x, x.shape)
            self.seed = jt.ops.reshape(seed, seed.shape)
            return super()._run_call(x, seed, lse)

        def execute(self, x, seed, lse):
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                probability = jt.exp(x - lse.reshape((-1, 1)).broadcast(x.shape))
                return probability * seed.broadcast(x.shape)

        def grad(self, direction):
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                probability = jt.nn.softmax(self.original, dim=-1)
                dot = (probability * direction).sum([1], keepdims=True)
                dx = self.seed.broadcast(self.original.shape) * probability * (
                    direction - dot.broadcast(self.original.shape))
                return dx, dot, None

    class _FixedRowLogsumexp(jt.Function):
        def _run_call(self, x):
            self.original = jt.ops.reshape(x, x.shape)
            return super()._run_call(x)

        def execute(self, x):
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                result = try_dispatch('nn.torch_logsumexp_last', x)
            if result is None:
                raise RuntimeError('selected CUDA logsumexp kernel became unavailable')
            self.result = result
            return result

        def grad(self, seed):
            return _FixedRowLogsumexpVJP()(self.original, seed.reshape((-1, 1)), self.result)

    return _FixedRowLogsumexp


def logsumexp(input, dim, keepdim=False):
    """Compute a numerically stable log-sum-exp reduction."""
    from . import (
        jt,
    )
    nd = input.ndim
    dims_list = [dim] if (isinstance(dim, int) and not isinstance(dim, bool)) else list(dim)
    if nd == 0:
        seen_0d = False
        for d in dims_list:
            if int(d) not in (0, -1):
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [-1, 0], but got {d})"
                )
            if seen_0d:
                raise RuntimeError("dim 0 appears multiple times in the list of dims")
            seen_0d = True
        norm_dims = []
    else:
        norm_dims = []
        seen = set()
        for d in dims_list:
            d_int = int(d)
            if d_int < -nd or d_int >= nd:
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {d})"
                )
            d_norm = d_int + nd if d_int < 0 else d_int
            if d_norm in seen:
                raise RuntimeError(f"dim {d_norm} appears multiple times in the list of dims")
            seen.add(d_norm)
            norm_dims.append(d_norm)
        if not norm_dims:
            norm_dims = list(range(nd))

    orig_name = str(input.dtype).replace("torch.", "")
    if orig_name in (
        "bool", "uint8", "int8", "int16", "int32", "int64",
        "uint16", "uint32", "uint64",
    ):
        from ...tensor_state import compatibility_owner
        target = compatibility_owner(jt)
        default_dt = str(target.get_default_dtype()).replace("torch.", "")
        input = input.cast(default_dt)
        name = default_dt
    else:
        name = orig_name

    if nd == 0:
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            m = input.detach()
            m = jt.where(jt.isinf(m), jt.zeros_like(m), m)
            out = m + jt.log(jt.exp(input - m))
            if str(out.dtype).replace("torch.", "") != name:
                out = out.cast(name)
            return out

    # Large FP32 last-axis CUDA reductions are used by TRL's selective
    # log-softmax. The generated reduction can use unordered atomics; select
    # the fixed-order backend only when its placement and layout contract holds.
    # All native Jittor spellings and unsupported Torch cases retain their path.
    if (nd >= 2 and len(norm_dims) == 1 and norm_dims[0] == nd - 1
            and int(input.shape[-1]) >= 32768
            and name == 'float32' and input.numel() > 0):
        from jittor._runtime.dispatch import select_kernel
        row = input.reshape((-1, int(input.shape[-1])))
        if select_kernel('nn.torch_logsumexp_last', row) is not None:
            result = _fixed_row_logsumexp_class()()(row)
            shape = tuple(int(v) for v in input.shape[:-1])
            return result.reshape(shape + ((1,) if keepdim else ()))
    if (isinstance(input, jt.Var) and nd >= 1 and len(norm_dims) == 1
            and norm_dims[0] == nd - 1 and input.numel() > 0):
        from jittor._runtime.dispatch import backend_op, try_dispatch
        fused = try_dispatch("nn.logsumexp", input, dim=norm_dims[0], keepdim=bool(keepdim))
        if fused is not None:
            return fused
        res = backend_op("reduce_ext")(input, 3, 0.0, bool(keepdim))
        if res is not None:
            return res
    if isinstance(input, jt.Var) and nd >= 1 and norm_dims and input.numel() > 0:
        from jittor._runtime.dispatch import try_dispatch
        fast = try_dispatch("nn.logsumexp", input, norm_dims, bool(keepdim))
        if fast is not None:
            return fast

    if input.numel() == 0:
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            work = input.cast("float32") if name in ("float16", "bfloat16") else input
            out = jt.log(jt.exp(work).sum(norm_dims, keepdims=True))
    else:
        # The maximum is only a numerical shift. Differentiating through it
        # causes cancellation at the maximum in large rows; its derivative is
        # unnecessary because the shifted expression is invariant to the shift.
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            m = input.max(norm_dims, keepdims=True).detach()
            m = jt.where(jt.isinf(m), jt.zeros_like(m), m)
            out = m + jt.log(jt.exp(input - m).sum(norm_dims, keepdims=True))
    # Back to the input's dtype for the two half types. The shift-exp-sum-log
    # chain is computed in float32 whatever it is handed -- `exp` is on jittor's
    # white list (`src/type/nano_string.cc`), so it widens -- and that is the
    # right width to compute it at. But torch 2.13 returns float16 for a
    # float16 input and bfloat16 for a bfloat16 one, on CPU and on CUDA, and
    # this handed back a float32: a silent widening in the middle of a half
    # model, at the op transformers reach for in every attention and every
    # cross-entropy. `jittor.nn.functional.softmax.logsumexp` carries the same
    # narrowing for the native spelling.
    if name in ("float16", "bfloat16") and \
            str(out.dtype).replace("torch.", "") != name:
        out = out.cast(name)
    if keepdim:
        return out
    target = [s for i, s in enumerate(input.shape) if i not in norm_dims]
    return out.reshape(tuple(target))
