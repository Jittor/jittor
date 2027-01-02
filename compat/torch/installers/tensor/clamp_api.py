"""Torch-compatible clamp / clip / clamp_min / clamp_max contracts and autograd."""

import math

import jittor as jt
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.hooks import _backward_grad_mode
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import backend_op as _backend_op

from ... import _tf_fast
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack
from ...context import get_install_context

_BACKEND_UNARY_EXT = _backend_op("unary_ext")
_FAST_UNARY_CLAMP_OP = 27
_FAST_UNARY_CLAMP_MIN_NAME = 1 << 3
_FAST_UNARY_CLAMP_MAX_NAME = 1 << 4
_COMPLEX_DTYPES = frozenset(("complex64", "complex128"))
_FAST_CUDA_CLAMP_DTYPES = frozenset(("float32", "float16", "bfloat16"))


def _is_scalar_bound(value):
    return isinstance(value, (bool, int, float, complex, np.number, np.bool_))


def _normalize_scalar_bound(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.complexfloating):
        return complex(value)
    return value


def _broadcast_shape(shape_a, shape_b):
    na, nb = len(shape_a), len(shape_b)
    nd = max(na, nb)
    out = []
    for k in range(nd):
        da = shape_a[na - nd + k] if k >= nd - na else 1
        db = shape_b[nb - nd + k] if k >= nd - nb else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise RuntimeError(
                f"The size of tensor a ({da}) must match the size of tensor b ({db}) "
                f"at non-singleton dimension {k}"
            )
    return tuple(out)


def _native_clamp_call(x, lo, hi):
    context = get_install_context(jt)
    native_clamp = context.state["tensor_native_api"]["_native_clamp"]
    return native_clamp(x, lo, hi)


def _eval_native_promoted(x, lo, hi, target_dn, inplace_dtype=None):
    x_c = x.cast(target_dn) if isinstance(x, jt.Var) and _jittor_dtype_name(x.dtype) != target_dn else x
    lo_c = lo.cast(target_dn) if isinstance(lo, jt.Var) and _jittor_dtype_name(lo.dtype) != target_dn else lo
    hi_c = hi.cast(target_dn) if isinstance(hi, jt.Var) and _jittor_dtype_name(hi.dtype) != target_dn else hi
    res = _native_clamp_call(x_c, lo_c, hi_c)
    if inplace_dtype is not None and _jittor_dtype_name(res.dtype) != inplace_dtype:
        res = res.cast(inplace_dtype)
    return res


def _zero_like(shape, dtype, ref):
    with device_scope_like(ref, prefer_reference=True):
        out = jt.zeros(shape, dtype=dtype)
    out.stop_grad()
    if getattr(ref, "_is_meta", False):
        out._is_meta = True
    return out


def _scalar_bound_var(val, dtype, target_dn):
    if target_dn == "float64" and isinstance(val, (float, int)) and not isinstance(val, bool):
        return jt.array(np.asarray(val, dtype=np.float64), dtype="float64").stop_grad()
    return jt.unary(val, dtype).stop_grad()


def _storage_token(t):
    if not isinstance(t, jt.Var):
        return 0
    sv = t._saved_storage_version()
    return sv[1] if sv and len(sv) > 1 else 0


def _is_storage_aliased(target, candidate, target_tok):
    if candidate is target:
        return True
    if not isinstance(candidate, jt.Var):
        return False
    if target_tok:
        if _storage_token(candidate) == target_tok:
            return True
        base = getattr(candidate, "_base", None)
        if isinstance(base, jt.Var) and (base is target or _storage_token(base) == target_tok):
            return True
    return False


def _grad_seed_requires_grad(v):
    if v is None or v.is_stop_grad():
        return False
    return bool(jt.core._grad_seed_requires_grad(v))


def _unbroadcast_grad(grad, orig_shape, orig_dtype, grad_out_stop):
    g_shape = tuple(int(d) for d in grad.shape)
    if g_shape != orig_shape:
        ndim_diff = len(g_shape) - len(orig_shape)
        reduce_dims = list(range(ndim_diff))
        for i, s in enumerate(orig_shape):
            if s == 1 and g_shape[ndim_diff + i] != 1:
                reduce_dims.append(ndim_diff + i)
        if reduce_dims:
            grad = jt.sum(grad, dims=reduce_dims)
        if tuple(int(d) for d in grad.shape) != orig_shape:
            grad = grad.reshape(orig_shape)
    if _jittor_dtype_name(grad.dtype) != orig_dtype:
        grad = grad.cast(orig_dtype)
    if _backward_grad_mode.get() and grad_out_stop:
        grad = grad.stop_grad()
    return grad


def _save_tensors_with_hooks(ctx, tensors):
    from ..._autograd_graph import has_active_saved_tensors_hooks, pack_custom_saved
    if has_active_saved_tensors_hooks():
        packed = pack_custom_saved(tensors)
        if packed is not None:
            ctx._clamp_packed = packed
            ctx._clamp_saved = ()
            return
    ctx._clamp_packed = None
    ctx._clamp_saved = tensors


def _load_tensors_with_hooks(ctx):
    if ctx._clamp_packed is not None:
        from ..._autograd_graph import unpack_custom_saved
        return unpack_custom_saved(ctx._clamp_packed)
    return ctx._clamp_saved


class _ClampScalarBase(jt.Function):
    """Differentiable scalar-bound clamp preserving PyTorch grad_fn names."""

    def __init__(self, lo, hi, target_dn, inplace_dtype=None):
        super().__init__()
        self._lo = lo
        self._hi = hi
        self._target_dn = target_dn
        self._inplace_dtype = inplace_dtype

    def execute(self, x):
        self._orig_dtype = _jittor_dtype_name(x.dtype)
        _save_tensors_with_hooks(self, (x,))
        with jt.no_grad():
            res = _eval_native_promoted(x, self._lo, self._hi, self._target_dn, self._inplace_dtype)
        out = res.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        (x,) = _load_tensors_with_hooks(self)
        g_shape = tuple(int(d) for d in grad_out.shape)
        if grad_out.numel() == 0:
            return _zero_like(g_shape, self._orig_dtype, grad_out)
        with jt.no_grad(), device_scope_like(x, prefer_reference=True):
            x_c = x.cast(self._target_dn) if _jittor_dtype_name(x.dtype) != self._target_dn else x
            mask = None
            if self._lo is not None:
                lo_v = _scalar_bound_var(self._lo, x_c.dtype, self._target_dn)
                mask = x_c >= lo_v
            if self._hi is not None:
                hi_v = _scalar_bound_var(self._hi, x_c.dtype, self._target_dn)
                m_hi = x_c <= hi_v
                mask = m_hi if mask is None else (mask & m_hi)
            zero = jt.zeros(g_shape, dtype=grad_out.dtype).stop_grad()
        res = jt.ternary(mask, grad_out, zero)
        if _jittor_dtype_name(res.dtype) != self._orig_dtype:
            res = res.cast(self._orig_dtype)
        if _backward_grad_mode.get() and not _grad_seed_requires_grad(grad_out):
            res = res.stop_grad()
        return res


class _ClampScalar(_ClampScalarBase):
    pass


class _ClampMinScalar(_ClampScalarBase):
    pass


class _ClampMaxScalar(_ClampScalarBase):
    pass


class _ClampScalarInplaceBase(_ClampScalarBase):
    """In-place storage-preserving differentiable scalar clamp."""

    def execute(self, destination):
        self._orig_dtype = _jittor_dtype_name(destination.dtype)
        with jt.no_grad():
            pre_x = destination.detach().clone()
            pre_x.sync(False, False)
        _save_tensors_with_hooks(self, (pre_x,))
        output = destination._storage_data_alias()
        with jt.no_grad():
            res = _eval_native_promoted(pre_x, self._lo, self._hi, self._target_dn, self._inplace_dtype)
            if not output._copy_view_into(res):
                output._copy_into(res)
        output.start_grad()
        return output


class _ClampScalarInplace(_ClampScalarInplaceBase):
    pass


class _ClampMinScalarInplace(_ClampScalarInplaceBase):
    pass


class _ClampMaxScalarInplace(_ClampScalarInplaceBase):
    pass


class _ClampTensorBase(jt.Function):
    """Differentiable tensor-bound clamp matching PyTorch 2.11 masks and grad_fn names."""

    def __init__(self, has_min, has_max, target_dn, inplace_dtype=None):
        super().__init__()
        self._has_min = has_min
        self._has_max = has_max
        self._target_dn = target_dn
        self._inplace_dtype = inplace_dtype

    def _record_meta(self, args):
        self._needs_grad = tuple(not a.is_stop_grad() for a in args)
        self._orig_shapes = tuple(tuple(int(d) for d in a.shape) for a in args)
        self._orig_dtypes = tuple(_jittor_dtype_name(a.dtype) for a in args)

    def execute(self, *args):
        self._record_meta(args)
        _save_tensors_with_hooks(self, args)
        x = args[0]
        lo = args[1] if self._has_min else None
        hi = args[2 if self._has_min else 1] if self._has_max else None
        with jt.no_grad():
            res = _eval_native_promoted(x, lo, hi, self._target_dn, self._inplace_dtype)
        out = res.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        saved = _load_tensors_with_hooks(self)
        g_shape = tuple(int(d) for d in grad_out.shape)
        if grad_out.numel() == 0:
            return tuple(
                None if not ng else _zero_like(sh, dt, grad_out)
                for ng, sh, dt in zip(self._needs_grad, self._orig_shapes, self._orig_dtypes)
            )
        grad_out_stop = _backward_grad_mode.get() and not _grad_seed_requires_grad(grad_out)
        x = saved[0]
        lo = saved[1] if self._has_min else None
        hi = saved[2 if self._has_min else 1] if self._has_max else None
        target_dn = self._target_dn
        with jt.no_grad(), device_scope_like(grad_out, prefer_reference=True):
            x_c = x.cast(target_dn) if _jittor_dtype_name(x.dtype) != target_dn else x
            lo_c = lo.cast(target_dn) if lo is not None and _jittor_dtype_name(lo.dtype) != target_dn else lo
            hi_c = hi.cast(target_dn) if hi is not None and _jittor_dtype_name(hi.dtype) != target_dn else hi
            zero_c = jt.zeros(g_shape, dtype=target_dn).stop_grad()
        grad_out_c = grad_out if _jittor_dtype_name(grad_out.dtype) == target_dn else grad_out.cast(target_dn)

        grads = []
        # Slot 0: x
        if not self._needs_grad[0]:
            grads.append(None)
        else:
            with jt.no_grad():
                if lo_c is not None and hi_c is not None:
                    mask_x = (x_c >= lo_c) & (x_c <= hi_c)
                elif lo_c is not None:
                    mask_x = x_c >= lo_c
                else:
                    mask_x = x_c <= hi_c
            grads.append(
                _unbroadcast_grad(
                    jt.ternary(mask_x, grad_out_c, zero_c),
                    self._orig_shapes[0],
                    self._orig_dtypes[0],
                    grad_out_stop,
                )
            )

        idx = 1
        if self._has_min:
            if not self._needs_grad[idx]:
                grads.append(None)
            else:
                with jt.no_grad():
                    mask_lo = ((x_c < lo_c) & (lo_c < hi_c)) if hi_c is not None else (x_c < lo_c)
                grads.append(
                    _unbroadcast_grad(
                        jt.ternary(mask_lo, grad_out_c, zero_c),
                        self._orig_shapes[idx],
                        self._orig_dtypes[idx],
                        grad_out_stop,
                    )
                )
            idx += 1

        if self._has_max:
            if not self._needs_grad[idx]:
                grads.append(None)
            else:
                with jt.no_grad():
                    mask_hi = ((x_c > hi_c) | (lo_c > hi_c)) if lo_c is not None else (x_c > hi_c)
                grads.append(
                    _unbroadcast_grad(
                        jt.ternary(mask_hi, grad_out_c, zero_c),
                        self._orig_shapes[idx],
                        self._orig_dtypes[idx],
                        grad_out_stop,
                    )
                )
        return tuple(grads)


class _ClampTensor(_ClampTensorBase):
    pass


class _ClampMinTensor(_ClampTensorBase):
    pass


class _ClampMaxTensor(_ClampTensorBase):
    pass


class _ClampTensorInplaceBase(_ClampTensorBase):
    """In-place storage-preserving differentiable tensor-bound clamp."""

    def __init__(self, has_min, has_max, target_dn, inplace_dtype=None, alias_flags=()):
        super().__init__(has_min, has_max, target_dn, inplace_dtype=inplace_dtype)
        self._alias_flags = alias_flags

    def execute(self, destination, *bounds):
        self._record_meta((destination, *bounds))
        with jt.no_grad():
            pre_x = destination.detach().clone()
            pre_x.sync(False, False)
            saved_bounds = []
            for idx, b in enumerate(bounds):
                if idx < len(self._alias_flags) and self._alias_flags[idx]:
                    bc = b.detach().clone()
                    bc.sync(False, False)
                    saved_bounds.append(bc)
                else:
                    saved_bounds.append(b)
            saved_bounds = tuple(saved_bounds)
        _save_tensors_with_hooks(self, (pre_x, *saved_bounds))
        lo = saved_bounds[0] if self._has_min else None
        hi = saved_bounds[1 if self._has_min else 0] if self._has_max else None
        output = destination._storage_data_alias()
        with jt.no_grad():
            res = _eval_native_promoted(pre_x, lo, hi, self._target_dn, self._inplace_dtype)
            if not output._copy_view_into(res):
                output._copy_into(res)
        output.start_grad()
        return output


class _ClampTensorInplace(_ClampTensorInplaceBase):
    pass


class _ClampMinTensorInplace(_ClampTensorInplaceBase):
    pass


class _ClampMaxTensorInplace(_ClampTensorInplaceBase):
    pass


_SCALAR_CLASSES = {
    "clamp": (_ClampScalar, _ClampScalarInplace, "clamp_scalar", "ClampBackward1"),
    "clamp_min": (_ClampMinScalar, _ClampMinScalarInplace, "clamp_min_scalar", "ClampMinBackward0"),
    "clamp_max": (_ClampMaxScalar, _ClampMaxScalarInplace, "clamp_max_scalar", "ClampMaxBackward0"),
}

_TENSOR_CLASSES = {
    "clamp": (_ClampTensor, _ClampTensorInplace, "ClampBackward0"),
    "clamp_min": (_ClampMinTensor, _ClampMinTensorInplace, "ClampMinBackward1"),
    "clamp_max": (_ClampMaxTensor, _ClampMaxTensorInplace, "ClampMaxBackward1"),
}


def _validate_clamp_args(input, lo, hi, mode, *, inplace=False):
    fn_name = f"{mode}_" if inplace else mode
    if not isinstance(input, jt.Var):
        raise TypeError(
            f"{fn_name}(): argument 'input' (position 1) must be Tensor, not {type(input).__name__}"
        )
    if mode == "clamp":
        if lo is None and hi is None:
            raise RuntimeError("torch.clamp: At least one of 'min' or 'max' must not be None")
    elif mode == "clamp_min":
        if lo is None:
            raise TypeError(
                f"{fn_name}() received an invalid combination of arguments - got (Tensor, NoneType), "
                "but expected one of:\n * (Tensor input, Tensor min)\n * (Tensor input, Number min)"
            )
    elif mode == "clamp_max" and hi is None:
        raise TypeError(
            f"{fn_name}() received an invalid combination of arguments - got (Tensor, NoneType), "
            "but expected one of:\n * (Tensor input, Tensor max)\n * (Tensor input, Number max)"
        )

    lo_is_t = isinstance(lo, jt.Var)
    hi_is_t = isinstance(hi, jt.Var)
    if lo is not None and not lo_is_t:
        if not _is_scalar_bound(lo):
            raise TypeError(
                f"{fn_name}() received an invalid combination of arguments - "
                f"argument 'min' has invalid type {type(lo).__name__}"
            )
        lo = _normalize_scalar_bound(lo)
    if hi is not None and not hi_is_t:
        if not _is_scalar_bound(hi):
            raise TypeError(
                f"{fn_name}() received an invalid combination of arguments - "
                f"argument 'max' has invalid type {type(hi).__name__}"
            )
        hi = _normalize_scalar_bound(hi)
    if lo is not None and hi is not None and lo_is_t != hi_is_t:
        raise TypeError(
            f"{fn_name}() received an invalid combination of arguments - "
            f"got mixed Tensor and Number bounds ({type(lo).__name__}, {type(hi).__name__}), "
            "expected either both Tensor or both Number"
        )
    is_tensor_bounds = lo_is_t or hi_is_t

    in_dn = _jittor_dtype_name(input.dtype) if isinstance(input, jt.Var) else ""
    if in_dn in _COMPLEX_DTYPES:
        raise NotImplementedError("clamp is not supported for complex types")
    if (lo_is_t and _jittor_dtype_name(lo.dtype) in _COMPLEX_DTYPES) or (
        hi_is_t and _jittor_dtype_name(hi.dtype) in _COMPLEX_DTYPES
    ):
        raise NotImplementedError("clamp is not supported for complex types")
    if (lo is not None and not lo_is_t and isinstance(lo, complex)) or (
        hi is not None and not hi_is_t and isinstance(hi, complex)
    ):
        raise RuntimeError("value cannot be converted to type float without overflow")

    if in_dn == "bool" and not is_tensor_bounds:
        dev_type = getattr(getattr(input, "device", None), "type", "cpu") or "cpu"
        if dev_type == "cuda":
            kernel = "clamp_scalar_cuda"
        elif mode == "clamp_min" or (mode == "clamp" and hi is None):
            kernel = "clamp_min_scalar_cpu"
        elif mode == "clamp_max" or (mode == "clamp" and lo is None):
            kernel = "clamp_max_scalar_cpu"
        else:
            kernel = "clamp_scalar_cpu"
        raise NotImplementedError(f'"{kernel}" not implemented for \'Bool\'')

    if isinstance(input, jt.Var):
        from ..core import _result_type_many, can_cast
        ops = [input]
        if lo is not None:
            ops.append(lo)
        if hi is not None:
            ops.append(hi)
        target_dn = _result_type_many(*ops)
        if inplace:
            if target_dn != in_dn:
                torch_mod = get_install_context(jt).target_namespace
                if not can_cast(getattr(torch_mod, target_dn), getattr(torch_mod, in_dn)):
                    raise RuntimeError(
                        f"result type {target_dn} can't be cast to the desired output type {in_dn}"
                    )
            if is_tensor_bounds:
                in_shape = tuple(int(d) for d in input.shape)
                out_shape = in_shape
                if lo_is_t:
                    out_shape = _broadcast_shape(out_shape, tuple(int(d) for d in lo.shape))
                if hi_is_t:
                    out_shape = _broadcast_shape(out_shape, tuple(int(d) for d in hi.shape))
                if out_shape != in_shape:
                    raise RuntimeError(
                        f"output with shape {list(in_shape)} doesn't match the broadcast shape {list(out_shape)}"
                    )
    else:
        target_dn = in_dn

    return lo, hi, is_tensor_bounds, in_dn, target_dn


def _clamp_eval(input, lo, hi, *, mode, in_dn, target_dn, is_tensor_bounds, inplace_dtype=None):
    needs_grad = (not jt.flags.no_grad) and any(
        isinstance(t, jt.Var) and t.requires_grad for t in (input, lo, hi)
    )
    if not needs_grad:
        return _eval_native_promoted(input, lo, hi, target_dn, inplace_dtype)

    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if not is_tensor_bounds:
        fn_cls, _, raw_cuda_name, _ = _SCALAR_CLASSES[mode]
        from ..._autograd_graph import has_active_saved_tensors_hooks
        x_c = input.cast(target_dn) if _jittor_dtype_name(input.dtype) != target_dn else input
        if (
            not has_active_saved_tensors_hooks()
            and target_dn in _FAST_CUDA_CLAMP_DTYPES
            and getattr(getattr(x_c, "device", None), "type", "") == "cuda"
            and not (not x_c.is_finished and x_c._producer_op() == "binary.add")
            and (inplace_dtype is None or inplace_dtype == target_dn)
        ):
            lo_f = 0.0 if lo is None else float(lo)
            hi_f = 0.0 if hi is None else float(hi)
            if math.isfinite(lo_f) and math.isfinite(hi_f):
                cflags = (1 if lo is not None else 0) | (2 if hi is not None else 0)
                if mode == "clamp_min":
                    cflags |= _FAST_UNARY_CLAMP_MIN_NAME
                elif mode == "clamp_max":
                    cflags |= _FAST_UNARY_CLAMP_MAX_NAME
                res = _BACKEND_UNARY_EXT(x_c, _FAST_UNARY_CLAMP_OP, lo_f, hi_f, cflags)
                if res is not None:
                    res.__dict__["_torch_released_grad_fn_name"] = (int(res.id), raw_cuda_name)
                    return res
        with tensor_frontend(compatibility_owner(jt).Var, like=input, default_placement=False):
            out = fn_cls(lo, hi, target_dn, inplace_dtype)(input)
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), f"fn:{fn_cls.__name__}")
        return out

    fn_cls, _, _ = _TENSOR_CLASSES[mode]
    var_args = [input]
    if lo is not None:
        var_args.append(lo)
    if hi is not None:
        var_args.append(hi)
    with tensor_frontend(compatibility_owner(jt).Var, like=input, default_placement=False):
        out = fn_cls(lo is not None, hi is not None, target_dn, inplace_dtype)(*var_args)
    out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), f"fn:{fn_cls.__name__}")
    return out


def _has_non_plain_clamp(*values):
    plain = _tf_fast.get_plain_arg_types()
    for v in values:
        if type(v) not in plain:
            return True
    return False


def _has_wrapper_or_dispatch(*values):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        return True
    plain = _tf_fast.get_plain_arg_types()
    for v in values:
        if (
            type(v) not in plain
            and isinstance(v, jt.Var)
            and getattr(type(v), "__torch_dispatch__", None) is not None
        ):
            return True
    return False


def _dispatch_clamp_layer2(op_name, overload, args, kwargs=None):
    from ...wrapper_subclass import dispatch_torch_dispatch
    aten = get_install_context(jt).target_namespace.ops.aten
    op = getattr(getattr(aten, op_name), overload)
    return dispatch_torch_dispatch(op, args, kwargs or {})


def clamp_functional(input, min=None, max=None, min_v=None, max_v=None, *, out=None):
    lo = min if min is not None else min_v
    hi = max if max is not None else max_v
    lo, hi, is_tensor_bounds, in_dn, target_dn = _validate_clamp_args(
        input, lo, hi, "clamp", inplace=False
    )
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        tensor_inputs = tuple(t for t in (input, lo, hi) if isinstance(t, jt.Var))
        _check_out_autograd("clamp", out, inputs=tensor_inputs)
        with jt.no_grad():
            res = _eval_native_promoted(input, lo, hi, target_dn)
        return _write_tensor_out(out, res, "clamp", inputs=tensor_inputs, exact_dtype=True)
    return _clamp_eval(
        input, lo, hi, mode="clamp", in_dn=in_dn, target_dn=target_dn,
        is_tensor_bounds=is_tensor_bounds,
    )


def clamp_min_functional(input, min, *, out=None, public_fn=None):
    if _active_threads or _has_non_plain_clamp(input, min, out):
        from ...wrapper_subclass import dispatch_public_op
        kw = {} if out is None else {"out": out}
        handled, res = dispatch_public_op("clamp_min", (input, min), kw, public_fn)
        if handled:
            return res
    lo, _hi, is_tensor_bounds, in_dn, target_dn = _validate_clamp_args(
        input, min, None, "clamp_min", inplace=False
    )
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        tensor_inputs = tuple(t for t in (input, lo) if isinstance(t, jt.Var))
        _check_out_autograd("clamp_min", out, inputs=tensor_inputs)
        with jt.no_grad():
            res = _eval_native_promoted(input, lo, None, target_dn)
        return _write_tensor_out(out, res, "clamp_min", inputs=tensor_inputs, exact_dtype=True)
    return _clamp_eval(
        input, lo, None, mode="clamp_min", in_dn=in_dn, target_dn=target_dn,
        is_tensor_bounds=is_tensor_bounds,
    )


def clamp_max_functional(input, max, *, out=None, public_fn=None):
    if _active_threads or _has_non_plain_clamp(input, max, out):
        from ...wrapper_subclass import dispatch_public_op
        kw = {} if out is None else {"out": out}
        handled, res = dispatch_public_op("clamp_max", (input, max), kw, public_fn)
        if handled:
            return res
    _lo, hi, is_tensor_bounds, in_dn, target_dn = _validate_clamp_args(
        input, None, max, "clamp_max", inplace=False
    )
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        tensor_inputs = tuple(t for t in (input, hi) if isinstance(t, jt.Var))
        _check_out_autograd("clamp_max", out, inputs=tensor_inputs)
        with jt.no_grad():
            res = _eval_native_promoted(input, None, hi, target_dn)
        return _write_tensor_out(out, res, "clamp_max", inputs=tensor_inputs, exact_dtype=True)
    return _clamp_eval(
        input, None, hi, mode="clamp_max", in_dn=in_dn, target_dn=target_dn,
        is_tensor_bounds=is_tensor_bounds,
    )


def clamp_method(self, min=None, max=None, min_v=None, max_v=None):
    lo = min if min is not None else min_v
    hi = max if max is not None else max_v
    if _has_wrapper_or_dispatch(self, lo, hi):
        ov = "Tensor" if (isinstance(lo, jt.Var) or isinstance(hi, jt.Var)) else "default"
        handled, res = _dispatch_clamp_layer2("clamp", ov, (self, lo, hi))
        if handled:
            return res
    lo, hi, is_tensor_bounds, in_dn, target_dn = _validate_clamp_args(
        self, lo, hi, "clamp", inplace=False
    )
    return _clamp_eval(
        self, lo, hi, mode="clamp", in_dn=in_dn, target_dn=target_dn,
        is_tensor_bounds=is_tensor_bounds,
    )


def clamp_min_method(self, min):
    if _has_wrapper_or_dispatch(self, min):
        ov = "Tensor" if isinstance(min, jt.Var) else "default"
        handled, res = _dispatch_clamp_layer2("clamp_min", ov, (self, min))
        if handled:
            return res
    lo, _, is_tensor_bounds, in_dn, target_dn = _validate_clamp_args(
        self, min, None, "clamp_min", inplace=False
    )
    return _clamp_eval(
        self, lo, None, mode="clamp_min", in_dn=in_dn, target_dn=target_dn,
        is_tensor_bounds=is_tensor_bounds,
    )


def clamp_max_method(self, max):
    if _has_wrapper_or_dispatch(self, max):
        ov = "Tensor" if isinstance(max, jt.Var) else "default"
        handled, res = _dispatch_clamp_layer2("clamp_max", ov, (self, max))
        if handled:
            return res
    _, hi, is_tensor_bounds, in_dn, target_dn = _validate_clamp_args(
        self, None, max, "clamp_max", inplace=False
    )
    return _clamp_eval(
        self, None, hi, mode="clamp_max", in_dn=in_dn, target_dn=target_dn,
        is_tensor_bounds=is_tensor_bounds,
    )


def _clamp_inplace_run(self, lo, hi, mode, ordered_cb, ordered_args):
    from .method_api import (
        _inplace_view_input,
        _ip,
        _maybe_overlapping_view,
        _ordered_view_update,
    )

    lo, hi, is_tensor_bounds, in_dn, target_dn = _validate_clamp_args(
        self, lo, hi, mode, inplace=True
    )
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, ordered_cb, *ordered_args)

    any_rg = (not jt.flags.no_grad) and any(
        isinstance(t, jt.Var) and t.requires_grad for t in (self, lo, hi)
    )
    if not any_rg:
        src = _inplace_view_input(self) if isinstance(self, jt.Var) else self
        res = _eval_native_promoted(src, lo, hi, target_dn, inplace_dtype=in_dn)
        return _ip(self, res, preserve_storage=True)

    self._check_inplace_autograd()
    if self.requires_grad:
        if self.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if self._view_base_is_trainable_leaf():
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )

    prev_id = int(self.id)
    prev_ver = int(self._version)
    is_view = self._is_view()
    base_id = None
    if is_view:
        base = getattr(self, "_base", None)
        if isinstance(base, jt.Var):
            base_id = int(base.id)

    can_direct_inplace = (
        self.requires_grad
        and not is_view
        and not getattr(self, "_is_meta", False)
        and getattr(self, "_torch_data_owner", None) is None
        and getattr(self, "_torch_unsafe_view_owner", None) is None
        and (self._mem_ptr_now or self._shares_autograd_version())
        and not (
            jt.core._state_capture_active()
            or jt.core.graph_capture_active()
            or bool(getattr(jt.flags, "keep_graph", 0))
        )
    )

    if not is_tensor_bounds:
        _, ip_cls, _, gfn_label = _SCALAR_CLASSES[mode]
        raw_hint = f"fn:{ip_cls.__name__}"
        if can_direct_inplace:
            if not self._mem_ptr_now:
                self.sync(False, False)
            from ...frontend import tensor_frontend
            from ...tensor_state import compatibility_owner
            with tensor_frontend(compatibility_owner(jt).Var, like=self, default_placement=False):
                result = ip_cls(lo, hi, target_dn, in_dn)(self)
            self._update_copy_result(result)
            out = self
        else:
            src = _inplace_view_input(self).clone()
            res = _clamp_eval(
                src, lo, hi, mode=mode, in_dn=in_dn, target_dn=target_dn,
                is_tensor_bounds=False, inplace_dtype=in_dn,
            )
            hint = res.__dict__.get("_torch_released_grad_fn_name")
            if hint is not None:
                raw_hint = hint[1]
            out = _ip(self, res, preserve_storage=True)
    else:
        _, ip_cls, gfn_label = _TENSOR_CLASSES[mode]
        raw_hint = f"fn:{ip_cls.__name__}"
        bounds = []
        if lo is not None:
            bounds.append(lo)
        if hi is not None:
            bounds.append(hi)
        if can_direct_inplace:
            if not self._mem_ptr_now:
                self.sync(False, False)
            self_tok = _storage_token(self)
            alias_flags = tuple(_is_storage_aliased(self, b, self_tok) for b in bounds)
            from ...frontend import tensor_frontend
            from ...tensor_state import compatibility_owner
            with tensor_frontend(compatibility_owner(jt).Var, like=self, default_placement=False):
                result = ip_cls(
                    lo is not None, hi is not None, target_dn, in_dn, alias_flags=alias_flags
                )(self, *bounds)
            self._update_copy_result(result)
            out = self
        else:
            self_tok = _storage_token(self)
            src = _inplace_view_input(self).clone()
            lo_arg = (
                src if lo is self
                else (lo.clone() if _is_storage_aliased(self, lo, self_tok) else lo)
            )
            hi_arg = (
                src if hi is self
                else (hi.clone() if _is_storage_aliased(self, hi, self_tok) else hi)
            )
            res = _clamp_eval(
                src, lo_arg, hi_arg, mode=mode, in_dn=in_dn, target_dn=target_dn,
                is_tensor_bounds=True, inplace_dtype=in_dn,
            )
            hint = res.__dict__.get("_torch_released_grad_fn_name")
            if hint is not None:
                raw_hint = hint[1]
            out = _ip(self, res, preserve_storage=True)

    out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), raw_hint)
    from ..._autograd_graph import record_inplace_mutation
    record_inplace_mutation(prev_id, out, prev_ver, gfn_label)
    if base_id is not None:
        record_inplace_mutation(base_id, out, prev_ver, gfn_label)
    return out


def clamp_inplace_method(self, min=None, max=None, min_v=None, max_v=None):
    lo = min if min is not None else min_v
    hi = max if max is not None else max_v
    if _has_wrapper_or_dispatch(self, lo, hi):
        ov = "Tensor" if (isinstance(lo, jt.Var) or isinstance(hi, jt.Var)) else "default"
        handled, res = _dispatch_clamp_layer2("clamp_", ov, (self, lo, hi))
        if handled:
            return res
    return _clamp_inplace_run(
        self, lo, hi, "clamp", clamp_inplace_method, (min, max, min_v, max_v)
    )


def clamp_min_inplace_method(self, min):
    if _has_wrapper_or_dispatch(self, min):
        ov = "Tensor" if isinstance(min, jt.Var) else "default"
        handled, res = _dispatch_clamp_layer2("clamp_min_", ov, (self, min))
        if handled:
            return res
    return _clamp_inplace_run(self, min, None, "clamp_min", clamp_min_inplace_method, (min,))


def clamp_max_inplace_method(self, max):
    if _has_wrapper_or_dispatch(self, max):
        ov = "Tensor" if isinstance(max, jt.Var) else "default"
        handled, res = _dispatch_clamp_layer2("clamp_max_", ov, (self, max))
        if handled:
            return res
    return _clamp_inplace_run(self, None, max, "clamp_max", clamp_max_inplace_method, (max,))
