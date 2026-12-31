"""Small functional operators with torch-compatible semantics."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
import numpy as np
from typing import Any

from .types import _dtype_to_str
from ..diagnostics import swallowed


def _sqrt_norm(total):
    if _jittor_dtype_name(total.dtype).startswith("complex"):
        return jt.sqrt(total)
    if jt.flags.no_grad or total.is_stop_grad():
        return jt.sqrt(total)
    zero = total == 0
    # Avoid the singular sqrt derivative at zero while retaining NaN inputs.
    safe = jt.ternary(zero, jt.ones_like(total).stop_grad(), total)
    return jt.ternary(zero, jt.zeros_like(total).stop_grad(), jt.sqrt(safe))


class _ZeroOrderNorm(jt.Function):
    def execute(self, input, dim, keepdim):
        return jt.linalg.vector_norm(input, ord=0, dim=dim, keepdim=keepdim).start_grad()

    def grad(self, grad_output):
        return None, None, None


def _zero_order_norm(input, dim, keepdim):
    if not jt.flags.no_grad and input.requires_grad:
        return _ZeroOrderNorm.apply(input, dim, keepdim)
    return jt.linalg.vector_norm(input, ord=0, dim=dim, keepdim=keepdim)


def _torch_norm_impl(input, p="fro", dim=None, keepdim=False, dtype=None):
    # torch.norm / Tensor.norm with torch semantics:
    #   * dim=None  -> reduce over ALL dims to a 0-dim scalar (the key fix);
    #   * p='fro' or None -> 2-norm (Frobenius == Euclidean over the flattened
    #     reduced elements); p may be an int/float (1, 2, inf) or 'fro'/'nuc'.
    #   * dim may be an int or a tuple of ints.
    if dtype is not None:
        input = input.cast(_dtype_to_str(dtype))
    # normalize the order p
    if p is None or p == "fro":
        pv = 2.0
    elif p == "nuc":
        # nuclear norm (sum of singular values) -- rare; fall back to numpy.
        import numpy as _np
        arr = input._jt_host_numpy()
        return jt.array(_np.linalg.norm(arr, ord="nuc", axis=dim))
    else:
        pv = float(p)
    if pv == 2.0:
        result = jt.linalg._try_vector_norm(input, pv, dim, keepdim)
        if result is not None:
            return result
    elif pv == 0.0 and not isinstance(dim, (tuple, list)):
        return _zero_order_norm(input, dim, keepdim)
    if dim is None:
        # full reduction over a flattened view -> 0-dim scalar
        x = input.reshape(-1)
        if pv == float("inf"):
            r = x.abs().max()
        elif pv == float("-inf"):
            r = x.abs().min()
        elif pv == 1.0:
            r = x.abs().sum()
        elif pv == 2.0:
            if _jittor_dtype_name(x.dtype) not in ("float32", "float64"):
                x = x.cast("float32")
            r = _sqrt_norm(x.sqr().sum())
        else:
            r = (x.abs() ** pv).sum() ** (1.0 / pv)
        return r.reshape((1,) * input.ndim) if (keepdim and input.ndim > 0) else r
    if isinstance(dim, (tuple, list)):
        # Resolve negative axes against the original rank before reducing.
        if all(isinstance(axis, int) for axis in dim):
            rank = max(input.ndim, 1)
            axes = set()
            for axis in dim:
                if not -rank <= axis < rank:
                    raise IndexError("norm: dimension out of range")
                axes.add(axis % rank)
            if len(axes) != len(dim):
                raise RuntimeError("norm: a dimension appears multiple times in dim")
        if pv == 2.0:
            return _sqrt_norm(input.sqr().sum(dim=tuple(dim), keepdims=keepdim))
        if input.ndim == 0:
            dim = None
        if pv == 0.0:
            return _zero_order_norm(input, dim, keepdim)
        return jt.linalg.vector_norm(input, ord=pv, dim=dim, keepdim=keepdim)
    if pv == float("inf"):
        return input.abs().max(dim=dim, keepdims=keepdim)
    if pv == float("-inf"):
        return input.abs().min(dim=dim, keepdims=keepdim)
    if pv == 1.0:
        return input.abs().sum(dim=dim, keepdims=keepdim)
    if pv == 2.0:
        return _sqrt_norm(input.sqr().sum(dim=dim, keepdims=keepdim))
    return (input.abs() ** pv).sum(dim=dim, keepdims=keepdim) ** (1.0 / pv)


_CUDA_EAGER_WHERE = getattr(jt.core, "_cuda_eager_where", None)


def _where_scalar_dtype(scalar, peer_var):
    if peer_var is not None:
        pname = _jittor_dtype_name(peer_var.dtype)
        if pname.startswith(("float", "bfloat", "complex")):
            return pname
        if isinstance(scalar, complex):
            return "complex128"
        if isinstance(scalar, float):
            return "float32"
        if pname == "bool" and isinstance(scalar, int) and not isinstance(scalar, bool):
            return "int64"
        return pname
    if isinstance(scalar, complex):
        return "complex128"
    if isinstance(scalar, float):
        return "float32"
    if isinstance(scalar, bool):
        return "bool"
    return "int64"


def _torch_where_select(condition, input, other):
    var_args = [x for x in (condition, input, other) if isinstance(x, jt.Var)]
    any_meta = any(getattr(x, "_is_meta", False) for x in var_args)
    if any_meta:
        for x in var_args:
            if getattr(x, "_is_meta", False):
                continue
            if not (x.ndim == 0 and x.device.type == "cpu"):
                raise RuntimeError(
                    f"Tensor on device {x.device} is not on the expected device meta!"
                )
    if (not any_meta and _CUDA_EAGER_WHERE is not None
            and isinstance(condition, jt.Var) and condition.ndim > 0
            and isinstance(input, jt.Var) and input.ndim > 0
            and isinstance(other, jt.Var) and other.ndim > 0):
        eager = _CUDA_EAGER_WHERE(condition, input, other)
        if eager is not None:
            return eager
    from jittor._core.var import device_scope_like
    ref_dev = (input if isinstance(input, jt.Var) else
               (other if isinstance(other, jt.Var) else
                (condition if isinstance(condition, jt.Var) else None)))
    in_var = input if isinstance(input, jt.Var) else None
    oth_var = other if isinstance(other, jt.Var) else None

    def _to_var(x, peer_var, force_bool=False):
        if isinstance(x, jt.Var):
            if any_meta and not getattr(x, "_is_meta", False):
                out = jt.core.meta_to(x, _jittor_dtype_name(x.dtype))
                out._torch_0d = True
                return out
            return x
        dt = "bool" if force_bool else _where_scalar_dtype(x, peer_var)
        if any_meta:
            out = jt.core.meta_empty([], dt)
            out.requires_grad_(False)
            out._torch_0d = True
            return out
        if ref_dev is not None:
            with device_scope_like(ref_dev):
                arr = jt.array(x, dtype=dt)
        else:
            arr = jt.array(x, dtype=dt)
        if isinstance(x, (int, float, bool, complex, np.number, np.bool_)) and arr.ndim == 1 and int(arr.shape[0]) == 1:
            arr = arr.reshape(())
        return arr

    if in_var is None and oth_var is None:
        if any(isinstance(v, complex) for v in (input, other)):
            pair_dt = "complex128"
        elif any(isinstance(v, float) for v in (input, other)):
            pair_dt = "float32"
        elif all(isinstance(v, bool) for v in (input, other)):
            pair_dt = "bool"
        else:
            pair_dt = "int64"
        if any_meta:
            a = jt.core.meta_empty([], pair_dt)
            b = jt.core.meta_empty([], pair_dt)
            a.requires_grad_(False)
            b.requires_grad_(False)
            a._torch_0d = True
            b._torch_0d = True
        elif ref_dev is not None:
            with device_scope_like(ref_dev):
                a = jt.array(input, dtype=pair_dt).reshape(())
                b = jt.array(other, dtype=pair_dt).reshape(())
        else:
            a = jt.array(input, dtype=pair_dt).reshape(())
            b = jt.array(other, dtype=pair_dt).reshape(())
    else:
        a = _to_var(input, oth_var)
        b = _to_var(other, in_var)
    cond = _to_var(condition, None, force_bool=True)

    shapes = [tuple(int(d) for d in x.shape) for x in (cond, a, b)]
    out_shape: Any = ()
    for shape in shapes:
        res = []
        for i in range(1, max(len(out_shape), len(shape)) + 1):
            da = out_shape[-i] if i <= len(out_shape) else 1
            db = shape[-i] if i <= len(shape) else 1
            if da == 1:
                res.append(db)
            elif db == 1 or da == db:
                res.append(da)
            else:
                raise RuntimeError(f"where operands could not be broadcast: {shapes}")
        out_shape = tuple(reversed(res))
    is_scalar = (len(out_shape) == 0)
    bcast_shape = (1,) if is_scalar else out_shape

    def _bcast(x):
        shape = tuple(int(d) for d in x.shape)
        if shape == bcast_shape:
            return x
        if shape == ():
            return x.reshape((1,) * len(bcast_shape)).broadcast(bcast_shape)
        return x.broadcast(bcast_shape)

    cond_b = _bcast(cond)
    if _jittor_dtype_name(cond_b.dtype) != "bool":
        cond_b = cond_b.bool()
    result = jt.ternary(cond_b, _bcast(a), _bcast(b))
    if is_scalar and result.ndim != 0:
        result = result.reshape(())
    if jt.flags.no_grad or not any(isinstance(x, jt.Var) and x.requires_grad
                                   for x in (input, other)):
        if not result.is_stop_grad():
            result.stop_grad()
        return result
    return result


def _diff(x, n=1, dim=-1, prepend=None, append=None):
    # torch.diff(input, n=1, dim=-1, prepend=None, append=None): prepend/append are
    # concatenated along `dim` before differencing (used by transformers' packed-
    # sequence detection via torch.diff(position_ids, prepend=..., dim=-1)).
    import operator as _operator
    n = _operator.index(n)
    if n < 0:
        raise RuntimeError(f"diff: order must be non-negative, got {n}")
    d = _operator.index(dim)
    if d < 0:
        d += x.ndim
    if d < 0 or d >= x.ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-x.ndim}, {x.ndim - 1}], but got {dim})")
    if n == 0:
        for extra in (prepend, append):
            if extra is not None:
                ev = extra if isinstance(extra, jt.Var) else jt.array(extra)
                if ev.ndim != x.ndim or any(
                    i != d and int(ev.shape[i]) != int(x.shape[i]) for i in range(x.ndim)
                ):
                    raise RuntimeError("diff: prepend/append shape does not match input shape")
        return x.clone()
    if n == 1 and prepend is not None and append is None:
        pv = prepend if isinstance(prepend, jt.Var) else jt.array(prepend)
        if (pv.ndim == x.ndim and int(pv.shape[d]) == 1 and int(x.shape[d]) > 0
                and all(i == d or int(pv.shape[i]) == int(x.shape[i]) for i in range(x.ndim))):
            seq_len = int(x.shape[d])
            col = jt.arange(seq_len)
            prev_col = jt.maximum(col - 1, 0)
            idx_prev = [slice(None)] * x.ndim
            idx_prev[d] = prev_col
            shifted = x[tuple(idx_prev)]
            col_shape = [1] * x.ndim
            col_shape[d] = seq_len
            is_first = (col.reshape(col_shape) == 0).broadcast(x.shape)
            prev = jt.ternary(is_first, pv.broadcast(x.shape), shifted)
            return x - prev
    if prepend is not None or append is not None:
        parts = []
        if prepend is not None:
            parts.append(prepend if isinstance(prepend, jt.Var) else jt.array(prepend))
        parts.append(x)
        if append is not None:
            parts.append(append if isinstance(append, jt.Var) else jt.array(append))
        x = jt.concat(parts, dim=d)
    for _ in range(n):
        idx = [slice(None)] * x.ndim
        idx0 = list(idx)
        idx1 = list(idx)
        idx0[d] = slice(1, None)
        idx1[d] = slice(0, -1)
        x = x[tuple(idx0)] - x[tuple(idx1)]
    return x


def _trapz(y, x=None, dx=1, dim=-1, *, out=None):
    # torch.trapz / torch.trapezoid: composite trapezoidal integration along
    # `dim`. Torch accepts a 1-D coordinate vector or a coordinate tensor
    # broadcastable to the pairwise y slices.
    from jittor._core.var import device_scope_like
    y = y if isinstance(y, jt.Var) else jt.array(y)
    ndim = y.ndim
    orig_dim = int(dim)
    dim = orig_dim
    if dim < 0:
        dim += ndim
    if ndim == 0 or dim < 0 or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {orig_dim})"
        )

    def _finish(res):
        if out is not None:
            if tuple(out.shape) != tuple(res.shape):
                out.assign(res.cast(out.dtype))
                return out
            return out.copy_(res)
        return res

    with device_scope_like(y, prefer_reference=True):
        if x is not None:
            x = x if isinstance(x, jt.Var) else jt.array(x)
            if x.ndim == 1:
                if int(x.shape[0]) != int(y.shape[dim]):
                    raise RuntimeError(
                        "trapezoid: There must be one `x` value for each sample point"
                    )
                shape = [1] * ndim
                shape[dim] = int(x.shape[0])
                x = x.reshape(shape)
            elif x.ndim < ndim:
                x = x.reshape((1,) * (ndim - x.ndim) + tuple(x.shape))

        y_len = int(y.shape[dim])
        if y_len <= 1:
            sl0 = [slice(None)] * ndim
            sl0[dim] = slice(0, 0)
            y_empty = y[tuple(sl0)]
            if x is None:
                prod = (y_empty + y_empty) * dx
            elif int(x.shape[dim]) <= 1:
                prod = (y_empty + y_empty) * x[tuple(sl0)]
            else:
                prod = (y_empty + y_empty) * _diff(x, n=1, dim=dim)
            if y_len == 0:
                res = prod.sum(dim=dim)
                y_dt = _jittor_dtype_name(y.dtype)
                if _jittor_dtype_name(res.dtype) != y_dt:
                    res = res.cast(y_dt)
            else:
                res = (prod * 0.5).sum(dim=dim)
            return _finish(res)

        sl0 = [slice(None)] * ndim
        sl1 = [slice(None)] * ndim
        sl0[dim] = slice(0, -1)
        sl1[dim] = slice(1, None)
        y0 = y[tuple(sl0)]
        y1 = y[tuple(sl1)]
        if x is None:
            area = (y0 + y1) * 0.5 * dx
        else:
            d = _diff(x, n=1, dim=dim)
            area = (y0 + y1) * d * 0.5
        res = area.sum(dim=dim)
    return _finish(res)


def _repeat_interleave(x, repeats, dim=None, *, output_size=None):
    if dim is None:
        x = x.reshape(-1)
        dim = 0
    if hasattr(jt, "repeat_interleave"):
        try:
            return jt.repeat_interleave(x, repeats, dim=dim, output_size=output_size)
        except TypeError as exc:
            swallowed("torch/functional.py _repeat_interleave: return jt.repeat_interleave(x, repeats, dim=dim, output...", exc)
    if isinstance(repeats, int):
        idx = jt.arange(x.shape[dim]).reshape(-1, 1).broadcast([x.shape[dim], repeats]).reshape(-1)
    else:
        parts = []
        r = repeats.numpy() if hasattr(repeats, "numpy") else repeats
        for i, c in enumerate(r):
            parts += [i] * int(c)
        idx = jt.array(np.asarray(parts, dtype=np.int32))
    return x[idx] if dim == 0 else x.transpose(0, dim)[idx].transpose(0, dim)


def _isin(elements, test_elements, **kw):
    te = test_elements.numpy() if hasattr(test_elements, "numpy") else test_elements
    import numpy as _np
    el = elements.numpy() if hasattr(elements, "numpy") else _np.asarray(elements)
    return jt.array(_np.isin(el, te))
