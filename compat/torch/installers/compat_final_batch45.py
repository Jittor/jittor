"""Compatibility helpers for Batch 45 public API, sampler, init, and vjp contracts."""

import numbers
import operator
import types
import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like
from jittor.nn.functional.loss import _legacy_reduction
from ..tensor_state import compatibility_owner
from .._tf_fast import maybe_dispatch_unary_method, maybe_dispatch_unary_tf
from .autograd_func_batch44 import _tree_flatten, _tree_unflatten

_FLOATING_NAMES = frozenset(("float16", "bfloat16", "float32", "float64"))
_MML_CPU_DTYPES = frozenset(("float32", "float64"))
_MML_REDUCTIONS = frozenset(("none", "mean", "sum"))
_COMPLEX_NAMES = frozenset(("complex64", "complex128"))
_SIGNED_INT_NAMES = frozenset(("int8", "int16", "int32", "int64"))
_WIDE_UNSIGNED_NAMES = frozenset(("uint16", "uint32", "uint64"))
_UNSET = object()
_GRADIENT_OVERLOADS = (
    " * (Tensor input, *, tuple of ints dim, int edge_order = 1)\n"
    " * (Tensor input, *, Number spacing, tuple of ints dim, int edge_order = 1)\n"
    " * (Tensor input, *, Number spacing = None, int dim = None, int edge_order = 1)\n"
    " * (Tensor input, *, tuple of Scalars spacing, int dim = None, int edge_order = 1)\n"
    " * (Tensor input, *, tuple of Scalars spacing, tuple of ints dim, int edge_order = 1)\n"
    " * (Tensor input, *, tuple of Tensors spacing, int dim = None, int edge_order = 1)\n"
    " * (Tensor input, *, tuple of Tensors spacing, tuple of ints dim, int edge_order = 1)\n"
)
_DTYPE_LABELS = {
    "float16": "Half",
    "bfloat16": "BFloat16",
    "float32": "Float",
    "float64": "Double",
    "int8": "Char",
    "uint8": "Byte",
    "uint16": "UInt16",
    "uint32": "UInt32",
    "uint64": "UInt64",
    "int16": "Short",
    "int32": "Int",
    "int64": "Long",
    "bool": "Bool",
    "complex64": "ComplexFloat",
    "complex128": "ComplexDouble",
}


def _frac_raw(input):
    trunc_val = jt.ternary(input >= 0, jt.floor(input), jt.ceil(input))
    return input - trunc_val


class _Frac(jt.Function):
    """Differentiable fractional part preserving ``FracBackward0``."""

    def execute(self, x):
        with jt.no_grad():
            res = _frac_raw(x)
        out = res.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        return grad_out


class _FracInplace(jt.Function):
    """In-place fractional part preserving shared storage and ``FracBackward0``."""

    def execute(self, destination):
        output = destination._storage_data_alias()
        with jt.no_grad():
            res = _frac_raw(destination)
            if not output._copy_view_into(res):
                output._copy_into(res)
        output.start_grad()
        return output

    def grad(self, grad_out):
        return grad_out


def _check_frac_dtype(input):
    dt = _dtype_name(input.dtype)
    if dt not in _FLOATING_NAMES:
        label = _DTYPE_LABELS.get(dt, dt)
        dev_type = getattr(getattr(input, "device", None), "type", "cpu") or "cpu"
        raise NotImplementedError(f'"frac_{dev_type}" not implemented for {label!r}')
    return dt


def _frac_eval(input):
    _check_frac_dtype(input)
    if jt.flags.no_grad or not input.requires_grad:
        return _frac_raw(input)
    out = _Frac()(input)
    out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "fn:_Frac")
    return out


def _frac_inplace_eval(self):
    _check_frac_dtype(self)
    try:
        self._check_inplace_autograd()
    except jt.JittorError as exc:
        from .._autograd_graph import strip_jittor_fileline
        raise RuntimeError(strip_jittor_fileline(str(exc))) from None
    from .tensor.method_api import _ip
    if jt.flags.no_grad or not self.requires_grad:
        return _ip(self, _frac_raw(self), preserve_storage=True)
    prev_id = int(self.id)
    prev_ver = int(self._version)
    is_view = self._is_view()
    base_id = None
    if is_view:
        base = getattr(self, "_base", None)
        if isinstance(base, jt.Var):
            base_id = int(base.id)
    if (
        not is_view
        and not getattr(self, "_is_meta", False)
        and getattr(self, "_torch_data_owner", None) is None
        and getattr(self, "_torch_unsafe_view_owner", None) is None
        and (self._mem_ptr_now or self._shares_autograd_version())
        and not (
            jt.core._state_capture_active()
            or jt.core.graph_capture_active()
            or bool(getattr(jt.flags, "keep_graph", 0))
        )
    ):
        if not self._mem_ptr_now:
            self.sync(False, False)
        result = _FracInplace()(self)
        self._update_copy_result(result)
        out = self
    else:
        recv = self._inplace_view_receiver() if is_view else None
        src = self if recv is None else recv
        out = _ip(self, _Frac()(src), preserve_storage=True)
    out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "fn:_Frac")
    from .._autograd_graph import record_inplace_mutation
    record_inplace_mutation(prev_id, out, prev_ver, "FracBackward0")
    if base_id is not None:
        record_inplace_mutation(base_id, out, prev_ver, "FracBackward0")
    return out


def frac(*args, **kwargs):
    """Module-level ``torch.frac(input, *, out=None)``."""
    n = len(args)
    if n == 1 and not kwargs:
        input = args[0]
        input_pos = True
        out = None
    else:
        if n > 1:
            raise TypeError(f"frac() takes 1 positional argument but {n} were given")
        if n == 1:
            if "input" in kwargs:
                raise TypeError("frac() got multiple values for argument 'input'")
            input = args[0]
            input_pos = True
        else:
            if "input" not in kwargs:
                raise TypeError('frac() missing 1 required positional arguments: "input"')
            input = kwargs["input"]
            input_pos = False
        for k in kwargs:
            if k != "input" and k != "out":
                raise TypeError(f"frac() got an unexpected keyword argument {k!r}")
        out = kwargs.get("out", None)
    handled, res = maybe_dispatch_unary_tf(frac, input, out=out, op_name="frac")
    if handled:
        return res
    if not isinstance(input, jt.Var):
        pos = " (position 1)" if input_pos else ""
        raise TypeError(
            f"frac(): argument 'input'{pos} must be Tensor, not {type(input).__name__}"
        )
    if out is not None and not isinstance(out, jt.Var):
        raise TypeError(
            f"frac(): argument 'out' must be Tensor, not {type(out).__name__}"
        )
    dt = _check_frac_dtype(input)
    if jt.flags.no_grad or not input.requires_grad:
        result = _frac_raw(input)
    else:
        result = _Frac()(input)
        result.__dict__["_torch_released_grad_fn_name"] = (int(result.id), "fn:_Frac")
    if out is not None:
        out_dt = _dtype_name(out.dtype)
        if out_dt != dt:
            out_label = _DTYPE_LABELS.get(out_dt, out_dt)
            in_label = _DTYPE_LABELS.get(dt, dt)
            raise RuntimeError(f"Found dtype {out_label} but expected {in_label}")
        old_shape = tuple(int(d) for d in out.shape)
        req_shape = tuple(int(d) for d in result.shape)
        if old_shape != req_shape:
            if out.numel() > 0:
                import warnings
                warnings.warn(
                    f"An output with one or more elements was resized since it had shape "
                    f"{list(old_shape)}, which does not match the required output shape "
                    f"{list(req_shape)}. This behavior is deprecated, and in a future "
                    f"PyTorch release outputs will not be resized unless they have zero elements.",
                    UserWarning,
                    stacklevel=2,
                )
            out.resize_(req_shape)
        out.copy_(result)
        return out
    return result


def frac_(*args, **kwargs):
    """Module-level in-place ``torch.frac_(input)``."""
    n = len(args)
    if n == 1 and not kwargs:
        input = args[0]
        input_pos = True
    else:
        if n > 1:
            raise TypeError(f"frac_() takes 1 positional argument but {n} were given")
        if n == 1:
            if "input" in kwargs:
                raise TypeError("frac_() got multiple values for argument 'input'")
            input = args[0]
            input_pos = True
        else:
            if "input" not in kwargs:
                raise TypeError('frac_() missing 1 required positional arguments: "input"')
            input = kwargs["input"]
            input_pos = False
        for k in kwargs:
            if k != "input":
                raise TypeError(f"frac_() got an unexpected keyword argument {k!r}")
    handled, res = maybe_dispatch_unary_tf(frac_, input, op_name="frac_")
    if handled:
        return res
    if not isinstance(input, jt.Var):
        pos = " (position 1)" if input_pos else ""
        raise TypeError(
            f"frac_(): argument 'input'{pos} must be Tensor, not {type(input).__name__}"
        )
    return _frac_inplace_eval(input)


def tensor_frac(*args, **kwargs):
    """Method ``Tensor.frac()`` taking no arguments."""
    if len(args) == 1 and not kwargs:
        self = args[0]
        if not isinstance(self, jt.Var):
            raise TypeError(
                f"descriptor 'frac' for 'torch._C.TensorBase' objects doesn't apply to a '{type(self).__name__}' object"
            )
        handled, res = maybe_dispatch_unary_method("frac", self)
        if handled:
            return res
        return _frac_eval(self)
    if not args:
        raise TypeError("unbound method TensorBase.frac() needs an argument")
    self = args[0]
    if not isinstance(self, jt.Var):
        raise TypeError(
            f"descriptor 'frac' for 'torch._C.TensorBase' objects doesn't apply to a '{type(self).__name__}' object"
        )
    if kwargs:
        raise TypeError("TensorBase.frac() takes no keyword arguments")
    raise TypeError(f"TensorBase.frac() takes no arguments ({len(args) - 1} given)")


tensor_frac.__name__ = "frac"


def tensor_frac_(*args, **kwargs):
    """In-place method ``Tensor.frac_()`` taking no arguments."""
    if len(args) == 1 and not kwargs:
        self = args[0]
        if not isinstance(self, jt.Var):
            raise TypeError(
                f"descriptor 'frac_' for 'torch._C.TensorBase' objects doesn't apply to a '{type(self).__name__}' object"
            )
        handled, res = maybe_dispatch_unary_method("frac_", self)
        if handled:
            return res
        return _frac_inplace_eval(self)
    if not args:
        raise TypeError("unbound method TensorBase.frac_() needs an argument")
    self = args[0]
    if not isinstance(self, jt.Var):
        raise TypeError(
            f"descriptor 'frac_' for 'torch._C.TensorBase' objects doesn't apply to a '{type(self).__name__}' object"
        )
    if kwargs:
        raise TypeError("TensorBase.frac_() takes no keyword arguments")
    raise TypeError(f"TensorBase.frac_() takes no arguments ({len(args) - 1} given)")


tensor_frac_.__name__ = "frac_"
frac_api = frac
frac_inplace = tensor_frac_


def _slice_axis(tensor, axis, slc):
    idx = [slice(None)] * tensor.ndim
    idx[axis] = slc
    return tensor[tuple(idx)]


def _gradient_along_dim(work, axis, sp, edge_order, torch_mod):
    n = int(work.shape[axis])
    if not isinstance(sp, jt.Var):
        is_complex_sp = (
            isinstance(sp, numbers.Complex)
            and not isinstance(sp, (bool, numbers.Real))
            and not (type(sp).__module__ == "numpy" and type(sp).__name__ == "bool_")
        )
        if is_complex_sp:
            w_dt = _dtype_name(work.dtype)
            if w_dt == "float16":
                raise NotImplementedError('"div_cpu" not implemented for \'ComplexHalf\'')
            cplx_dt = (
                torch_mod.complex128
                if w_dt in ("float64", "complex128")
                else torch_mod.complex64
            )
            work = work.to(dtype=cplx_dt)
            h = torch_mod.tensor(complex(sp), dtype=cplx_dt, device=work.device)
        else:
            h = float(sp)
        if edge_order == 1:
            left = (_slice_axis(work, axis, slice(1, 2)) - _slice_axis(work, axis, slice(0, 1))) / h
            right = (_slice_axis(work, axis, slice(n - 1, n)) - _slice_axis(work, axis, slice(n - 2, n - 1))) / h
        else:
            f0 = _slice_axis(work, axis, slice(0, 1))
            f1 = _slice_axis(work, axis, slice(1, 2))
            f2 = _slice_axis(work, axis, slice(2, 3))
            left = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h)
            fn1 = _slice_axis(work, axis, slice(n - 1, n))
            fn2 = _slice_axis(work, axis, slice(n - 2, n - 1))
            fn3 = _slice_axis(work, axis, slice(n - 3, n - 2))
            right = (3.0 * fn1 - 4.0 * fn2 + fn3) / (2.0 * h)
        if n > 2:
            mid = (_slice_axis(work, axis, slice(2, n)) - _slice_axis(work, axis, slice(0, n - 2))) / (2.0 * h)
            return torch_mod.cat([left, mid, right], dim=axis)
        return torch_mod.cat([left, right], dim=axis)

    coord_dt = work.real.dtype if _dtype_name(work.dtype) in _COMPLEX_NAMES else work.dtype
    coord = sp.to(device=work.device, dtype=coord_dt)
    dx = coord[1:] - coord[:-1]
    if edge_order == 1:
        left = (_slice_axis(work, axis, slice(1, 2)) - _slice_axis(work, axis, slice(0, 1))) / dx[0]
        right = (_slice_axis(work, axis, slice(n - 1, n)) - _slice_axis(work, axis, slice(n - 2, n - 1))) / dx[n - 2]
    else:
        dx0 = dx[0]
        dx1 = dx[1]
        a_l = -(2.0 * dx0 + dx1) / (dx0 * (dx0 + dx1))
        b_l = (dx0 + dx1) / (dx0 * dx1)
        c_l = -dx0 / (dx1 * (dx0 + dx1))
        left = (
            a_l * _slice_axis(work, axis, slice(0, 1))
            + b_l * _slice_axis(work, axis, slice(1, 2))
            + c_l * _slice_axis(work, axis, slice(2, 3))
        )
        dxm2 = dx[n - 3]
        dxm1 = dx[n - 2]
        a_r = dxm1 / (dxm2 * (dxm2 + dxm1))
        b_r = -(dxm2 + dxm1) / (dxm2 * dxm1)
        c_r = (2.0 * dxm1 + dxm2) / (dxm1 * (dxm2 + dxm1))
        right = (
            a_r * _slice_axis(work, axis, slice(n - 3, n - 2))
            + b_r * _slice_axis(work, axis, slice(n - 2, n - 1))
            + c_r * _slice_axis(work, axis, slice(n - 1, n))
        )
    if n > 2:
        bshape = [1] * work.ndim
        bshape[axis] = n - 2
        dx_prev = dx[:-1].reshape(tuple(bshape))
        dx_next = dx[1:].reshape(tuple(bshape))
        a = -dx_next / (dx_prev * (dx_prev + dx_next))
        b = (dx_next - dx_prev) / (dx_prev * dx_next)
        c = dx_prev / (dx_next * (dx_prev + dx_next))
        mid = (
            a * _slice_axis(work, axis, slice(0, n - 2))
            + b * _slice_axis(work, axis, slice(1, n - 1))
            + c * _slice_axis(work, axis, slice(2, n))
        )
        return torch_mod.cat([left, mid, right], dim=axis)
    return torch_mod.cat([left, right], dim=axis)


def _gradient_arg_type(value):
    if isinstance(value, jt.Var):
        return "Tensor"
    t = type(value)
    if t.__module__ in ("builtins", None):
        return t.__name__
    return f"{t.__module__}.{t.__name__}"


def _gradient_invalid_args(input_val, spacing, dim, edge_order):
    parts = [_gradient_arg_type(input_val)]
    for name, val in (("spacing", spacing), ("dim", dim), ("edge_order", edge_order)):
        if val is not _UNSET:
            parts.append(f"{name}={_gradient_arg_type(val)}")
    got = ", ".join(parts)
    raise TypeError(
        f"gradient() received an invalid combination of arguments - got ({got}), "
        f"but expected one of:\n{_GRADIENT_OVERLOADS}"
    )


def _as_gradient_int(value):
    if isinstance(value, (bool, jt.Var)) or (
        type(value).__module__ == "numpy" and type(value).__name__ == "bool_"
    ):
        return None
    try:
        return int(operator.index(value))
    except TypeError:
        return None


def _is_gradient_scalar(value):
    if isinstance(value, jt.Var):
        return False
    if isinstance(value, (bool, numbers.Number)):
        return True
    return type(value).__module__ == "numpy" and type(value).__name__ == "bool_"


def gradient(input, *, spacing=_UNSET, dim=_UNSET, edge_order=_UNSET):
    """Finite-difference gradient matching ``torch.gradient``."""
    if not isinstance(input, jt.Var):
        raise TypeError(
            f"gradient(): argument 'input' (position 1) must be Tensor, not {type(input).__name__}"
        )

    if edge_order is _UNSET:
        edge_order_val = 1
    else:
        edge_order_val = _as_gradient_int(edge_order)
        if edge_order_val is None:
            _gradient_invalid_args(input, spacing, dim, edge_order)

    if dim is _UNSET or dim is None:
        raw_dims = None
    elif isinstance(dim, (tuple, list)):
        parsed_dims = []
        for raw_d in dim:
            d_val = _as_gradient_int(raw_d)
            if d_val is None:
                _gradient_invalid_args(input, spacing, dim, edge_order)
            parsed_dims.append(d_val)
        raw_dims = tuple(parsed_dims)
    else:
        d_val = _as_gradient_int(dim)
        if d_val is None:
            _gradient_invalid_args(input, spacing, dim, edge_order)
        raw_dims = (d_val,)

    if spacing is _UNSET or spacing is None:
        spacing_kind = "scalar"
        spacing_val = 1
    elif _is_gradient_scalar(spacing):
        spacing_kind = "scalar"
        spacing_val = spacing
    elif isinstance(spacing, (tuple, list)):
        if all(_is_gradient_scalar(item) for item in spacing):
            spacing_kind = "scalars"
            spacing_val = tuple(spacing)
        else:
            for idx, item in enumerate(spacing):
                if not isinstance(item, jt.Var):
                    raise TypeError(
                        f"expected Tensor as element {idx} in argument 1, "
                        f"but got {_gradient_arg_type(item)}"
                    )
            spacing_kind = "tensors"
            spacing_val = tuple(spacing)
    else:
        _gradient_invalid_args(input, spacing, dim, edge_order)

    dt = _dtype_name(input.dtype)
    if dt == "uint8":
        raise RuntimeError("torch.gradient does not support uint8 input.")

    if edge_order_val not in (1, 2):
        raise RuntimeError("torch.gradient only supports edge_order=1 and edge_order=2.")

    ndim = input.ndim
    if raw_dims is None:
        dims = tuple(range(ndim))
    else:
        resolved = []
        seen = set()
        for raw_d in raw_dims:
            if ndim == 0:
                raise IndexError(f"Dimension specified as {raw_d} but tensor has no dimensions")
            d = raw_d + ndim if raw_d < 0 else raw_d
            if d < 0 or d >= ndim:
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {raw_d})"
                )
            if d in seen:
                raise RuntimeError(f"dim {d} appears multiple times in the list of dims")
            seen.add(d)
            resolved.append(d)
        dims = tuple(resolved)

    if spacing_kind == "scalar":
        spacings = (spacing_val,) * len(dims)
    else:
        if len(spacing_val) != len(dims):
            if raw_dims is None:
                raise RuntimeError(
                    "torch.gradient expected spacing to be unspecified, a scalar, "
                    f"or a list of length equal to 'self.dim() = {ndim}', "
                    f"since dim argument was not given, but got a list of length {len(spacing_val)}"
                )
            raise RuntimeError(
                "torch.gradient expected spacing to be unspecified, a scalar or it's "
                f"spacing and dim arguments to have the same length, but got a spacing "
                f"argument of length {len(spacing_val)} and a dim argument of length {len(dims)}."
            )
        if spacing_kind == "tensors":
            for item in spacing_val:
                if item.ndim != 1:
                    raise RuntimeError(
                        "torch.gradient expected each element of spacing to have one dimension, "
                        f"but got an element with {item.ndim} dimensions!"
                    )
        spacings = spacing_val

    if not dims:
        return ()

    for idx, (d, sp) in enumerate(zip(dims, spacings)):
        size_d = int(input.shape[d])
        if size_d < edge_order_val + 1:
            raise RuntimeError("torch.gradient expected each dimension size to be at least edge_order+1")
        if isinstance(sp, jt.Var) and int(sp.shape[0]) != size_d:
            raise RuntimeError(
                f"torch.gradient expected spacing tensor at index {idx} to have size {size_d}, "
                f"but got {int(sp.shape[0])}"
            )

    if dt == "bool":
        raise RuntimeError(
            "Subtraction, the `-` operator, with two bool tensors is not supported. "
            "Use the `^` or `logical_xor()` operator instead."
        )
    if dt in _WIDE_UNSIGNED_NAMES:
        label = _DTYPE_LABELS[dt]
        op_name = "ufunc_add_CUDA" if getattr(input, "is_cuda", False) else "add_stub"
        raise NotImplementedError(f'"{op_name}" not implemented for {label!r}')

    torch_mod = compatibility_owner(jt)
    if dt in _SIGNED_INT_NAMES:
        work = input.to(dtype=torch_mod.get_default_dtype())
    else:
        work = input
    return tuple(
        _gradient_along_dim(work, d, sp, edge_order_val, torch_mod)
        for d, sp in zip(dims, spacings)
    )


def multilabel_margin_loss(input, target, size_average=None, reduce=None, reduction="mean"):
    """Multi-label one-versus-all hinge loss matching ``F.multilabel_margin_loss``."""
    reduction = _legacy_reduction(reduction, size_average, reduce)
    if reduction not in _MML_REDUCTIONS:
        raise ValueError(f"{reduction} is not a valid value for reduction")
    if not isinstance(input, jt.Var):
        raise TypeError(
            f"multilabel_margin_loss(): argument 'input' (position 1) must be Tensor, not {type(input).__name__}"
        )
    if not isinstance(target, jt.Var):
        raise TypeError(
            f"multilabel_margin_loss(): argument 'target' (position 2) must be Tensor, not {type(target).__name__}"
        )

    in_dev = getattr(input, "device", None)
    tgt_dev = getattr(target, "device", None)
    if in_dev is not None and tgt_dev is not None and in_dev != tgt_dev:
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but got target is on {tgt_dev}, "
            f"different from other tensors on {in_dev}"
        )

    in_shape = tuple(int(d) for d in input.shape)
    tgt_shape = tuple(int(d) for d in target.shape)
    if len(in_shape) not in (0, 1, 2) or (len(in_shape) == 1 and in_shape[0] == 0) or (
        len(in_shape) == 2 and in_shape[1] == 0
    ):
        raise RuntimeError(
            f"Expected non-empty vector or matrix with optional 0-dim batch size, but got: {list(in_shape)}"
        )
    if in_shape != tgt_shape and not (
        (in_shape == () and tgt_shape == (1,)) or (in_shape == (1,) and tgt_shape == ())
    ):
        raise RuntimeError(
            f"inconsistent target size: {list(tgt_shape)} for input of size: {list(in_shape)}"
        )

    in_dt = _dtype_name(input.dtype)
    in_dev_type = getattr(in_dev, "type", "cpu" if in_dev is None else str(in_dev).split(":", 1)[0])
    if in_dev_type == "cuda":
        allowed_in_dtypes = _FLOATING_NAMES
        kernel_name = "multilabel_margin_loss_forward_kernel"
    else:
        allowed_in_dtypes = _MML_CPU_DTYPES
        kernel_name = "multilabel_margin_loss_forward_out_frame"
    if in_dt not in allowed_in_dtypes:
        label = _DTYPE_LABELS.get(in_dt, in_dt)
        raise NotImplementedError(f'"{kernel_name}" not implemented for {label!r}')
    tgt_dt = _dtype_name(target.dtype)
    if tgt_dt != "int64":
        label = _DTYPE_LABELS.get(tgt_dt, tgt_dt)
        raise RuntimeError(f"expected scalar type Long but found {label}")

    torch_mod = compatibility_owner(jt)
    unbatched = len(in_shape) <= 1
    x = input.reshape(1, 1) if len(in_shape) == 0 else (input.unsqueeze(0) if unbatched else input)
    t = target.reshape(1, 1) if len(tgt_shape) == 0 else (target.unsqueeze(0) if unbatched else target)
    batch, num_classes = int(x.shape[0]), int(x.shape[1])
    if batch == 0:
        empty_out = x.sum(dim=1) * 0.0
        if reduction == "none":
            return empty_out
        if reduction == "sum":
            return empty_out.sum()
        return empty_out.mean()

    t_rows = t.detach().cpu().tolist()
    valid_rows = []
    safe_rows = []
    is_target_rows = []
    for row in t_rows:
        v_row = [False] * num_classes
        s_row = [0] * num_classes
        mask_row = [False] * num_classes
        stopped = False
        for idx, cls_id in enumerate(row):
            c = int(cls_id)
            if c < -1 or c >= num_classes:
                raise RuntimeError("argument #2 'target' is out of range")
            if c == -1:
                stopped = True
            elif not stopped:
                v_row[idx] = True
                s_row[idx] = c
                mask_row[c] = True
        valid_rows.append(v_row)
        safe_rows.append(s_row)
        is_target_rows.append(mask_row)

    dev = x.device
    valid_mask = torch_mod.tensor(valid_rows, dtype=torch_mod.bool, device=dev)
    safe_tgt = torch_mod.tensor(safe_rows, dtype=torch_mod.int64, device=dev)
    is_target = torch_mod.tensor(is_target_rows, dtype=torch_mod.bool, device=dev)

    x_y = x.gather(1, safe_tgt)
    raw_margin = 1.0 - x_y.unsqueeze(2) + x.unsqueeze(1)
    active_pair = valid_mask.unsqueeze(2) & (~is_target.unsqueeze(1))
    active_hinge = torch_mod.where(
        active_pair & (raw_margin > 0),
        raw_margin,
        torch_mod.zeros_like(raw_margin),
    )
    per_sample = active_hinge.sum(dim=(1, 2)) / float(num_classes)

    if unbatched:
        return per_sample[0]
    if reduction == "none":
        return per_sample
    if reduction == "sum":
        return per_sample.sum()
    return per_sample.mean()


def _check_param_device(param, old_param_device):
    dev = param.device
    dev_type = getattr(dev, "type", str(dev).split(":", 1)[0])
    accel_types = ("cuda", "npu")
    if old_param_device is None:
        return int(param.get_device()) if dev_type in accel_types else -1
    if dev_type in accel_types:
        mismatch = int(param.get_device()) != old_param_device
    else:
        mismatch = old_param_device != -1
    if mismatch:
        raise TypeError(
            "Found two parameters on different devices, this is currently not supported."
        )
    return old_param_device


def _view_or_raise_compat(tensor, shape):
    try:
        return tensor.view(shape)
    except jt.JittorShapeError as exc:
        if "call contiguous() first" in str(exc):
            raise RuntimeError(
                "view size is not compatible with input tensor's size and stride "
                "(at least one dimension spans across two contiguous subspaces). "
                "Use .reshape(...) instead."
            ) from None
        raise RuntimeError(
            f"shape '{list(shape)}' is invalid for input of size {int(tensor.numel())}"
        ) from None


def parameters_to_vector(parameters):
    """Flatten an iterable of parameters into a single 1-D Tensor."""
    torch_mod = compatibility_owner(jt)
    param_device = None
    vec = []
    for param in parameters:
        param_device = _check_param_device(param, param_device)
        vec.append(_view_or_raise_compat(param, (-1,)))
    return torch_mod.cat(vec)


def vector_to_parameters(vec, parameters):
    """Copy slices of a 1-D vector Tensor back into an iterable of parameters."""
    torch_mod = compatibility_owner(jt)
    if not isinstance(vec, torch_mod.Tensor):
        typename = getattr(torch_mod, "typename", None)
        got = typename(vec) if callable(typename) else type(vec).__name__
        raise TypeError(f"expected torch.Tensor, but got: {got}")
    param_device = None
    pointer = 0
    for param in parameters:
        param_device = _check_param_device(param, param_device)
        num_param = int(param.numel())
        if vec.ndim == 0:
            raise IndexError("slice() cannot be applied to a 0-dim tensor.")
        chunk = vec[pointer:pointer + num_param]
        if int(chunk.numel()) != num_param:
            raise RuntimeError(
                f"shape '{list(param.shape)}' is invalid for input of size {int(chunk.numel())}"
            )
        param.data = _view_or_raise_compat(chunk, param.shape).data
        pointer += num_param


def install_convert_parameters(utils_mod, modules_map):
    """Publish ``parameters_to_vector`` / ``vector_to_parameters`` on ``torch.nn.utils``."""
    cp_mod = modules_map.get("torch.nn.utils.convert_parameters")
    if cp_mod is None:
        cp_mod = types.ModuleType("torch.nn.utils.convert_parameters")
        modules_map["torch.nn.utils.convert_parameters"] = cp_mod
    cp_mod.parameters_to_vector = parameters_to_vector
    cp_mod.vector_to_parameters = vector_to_parameters
    cp_mod._check_param_device = _check_param_device
    utils_mod.convert_parameters = cp_mod
    utils_mod.parameters_to_vector = parameters_to_vector
    utils_mod.vector_to_parameters = vector_to_parameters
    utils_mod.remove_spectral_norm = remove_spectral_norm


def validate_random_sampler(sampler):
    """Validate ``RandomSampler`` constructor arguments matching PyTorch 2.11."""
    if not isinstance(sampler.replacement, bool):
        raise TypeError(
            f"replacement should be a boolean value, but got replacement={sampler.replacement}"
        )
    num_samples = sampler.num_samples
    if not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError(
            f"num_samples should be a positive integer value, but got num_samples={num_samples}"
        )


def iter_random_sampler(sampler, torch_ns):
    """Iterate ``RandomSampler`` deriving default seed from global Torch RNG."""
    n = len(sampler.data_source)
    if sampler.generator is None:
        seed = int(torch_ns.empty((), dtype=torch_ns.int64).random_().item())
        generator = torch_ns.Generator()
        generator.manual_seed(seed)
    else:
        generator = sampler.generator

    num_samples = sampler.num_samples
    if sampler.replacement:
        for _ in range(num_samples // 32):
            yield from (
                int(i)
                for i in torch_ns.randint(0, n, (32,), dtype=torch_ns.int64, generator=generator).tolist()
            )
        rem = num_samples % 32
        if rem:
            yield from (
                int(i)
                for i in torch_ns.randint(0, n, (rem,), dtype=torch_ns.int64, generator=generator).tolist()
            )
        return
    for _ in range(num_samples // n):
        yield from (int(i) for i in torch_ns.randperm(n, generator=generator).tolist())
    rem = num_samples % n
    if rem:
        yield from (int(i) for i in torch_ns.randperm(n, generator=generator).tolist()[:rem])


def iter_subset_random_sampler(sampler, torch_ns):
    """Iterate ``SubsetRandomSampler`` using ``torch.randperm(..., generator=self.generator)``."""
    indices = list(sampler.indices)
    if not indices:
        return iter(())
    order = torch_ns.randperm(len(indices), generator=sampler.generator).tolist()
    return (indices[int(i)] for i in order)


def init_eye_(tensor, not_var_fn, assign_fn):
    """Torch ``nn.init.eye_`` preserving explicit CPU/device residency."""
    if not_var_fn(tensor):
        return tensor
    if tensor.ndim != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    torch_mod = compatibility_owner(jt)
    rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
    with jt.no_grad(), device_scope_like(tensor):
        ident = torch_mod.eye(rows, cols, dtype=tensor.dtype, device=tensor.device)
        return assign_fn(tensor, ident)


_TORCH_DEPRECATED_INIT_ALIASES = (
    "uniform",
    "normal",
    "constant",
    "eye",
    "dirac",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "orthogonal",
    "sparse",
)


def _make_deprecated_init_alias(name, target, fn):
    import functools
    import warnings
    msg = f"`nn.init.{name}` is now deprecated in favor of `nn.init.{target}`."

    @functools.wraps(fn)
    def _deprecated_init(*args, **kwargs):
        warnings.warn(msg, FutureWarning, stacklevel=2)
        return fn(*args, **kwargs)

    _deprecated_init.__name__ = name
    _deprecated_init.__qualname__ = name
    return _deprecated_init


def install_deprecated_init_aliases(init_mod):
    """Install PyTorch's non-underscore in-place initializer aliases on ``torch.nn.init``."""
    for name in _TORCH_DEPRECATED_INIT_ALIASES:
        target = name + "_"
        if hasattr(init_mod, target):
            setattr(
                init_mod,
                name,
                _make_deprecated_init_alias(name, target, getattr(init_mod, target)),
            )


def func_vjp_polished(f, primals, has_aux, jt_module):
    """Pytree-aware ``torch.func.vjp`` with strict output/aux validation and clean gradients."""
    if not primals:
        raise RuntimeError("vjp(f, *primals): expected at least one primal argument")
    torch_mod = compatibility_owner(jt_module)
    primal_leaves, primals_spec = _tree_flatten(primals)
    for leaf in primal_leaves:
        if not isinstance(leaf, jt_module.Var):
            raise ValueError(f"Thing passed to transform API must be Tensor, got {type(leaf)}")

    outer_grad = bool(torch_mod.is_grad_enabled())
    any_input_grad = outer_grad and any(bool(p.requires_grad) for p in primal_leaves)

    with jt_module.enable_grad():
        diff_leaves = []
        for leaf in primal_leaves:
            if outer_grad and bool(leaf.requires_grad):
                diff_leaves.append(leaf)
            else:
                cloned = leaf.detach().clone()
                cloned.requires_grad_(True)
                diff_leaves.append(cloned)
        call_args, _ = _tree_unflatten(diff_leaves, primals_spec)
        raw_out = f(*call_args)
        aux = None
        if has_aux:
            if not (isinstance(raw_out, tuple) and len(raw_out) == 2):
                raise RuntimeError(
                    "vjp(f, *primals): output of function f should be a tuple: (output, aux) "
                    "if has_aux is True"
                )
            raw_out, raw_aux = raw_out
            aux_leaves, aux_spec = _tree_flatten(raw_aux)
            for item in aux_leaves:
                if not isinstance(item, jt_module.Var):
                    raise RuntimeError(f"Expected tensors, got unsupported type {type(item)}")
            if any_input_grad:
                aux = raw_aux
            else:
                aux, _ = _tree_unflatten([a.detach() for a in aux_leaves], aux_spec)

        output_leaves, output_spec = _tree_flatten(raw_out)
        if not output_leaves:
            raise RuntimeError("vjp(f, *primals): expected f to return at least one Tensor")
        for out_leaf in output_leaves:
            if not isinstance(out_leaf, jt_module.Var):
                raise RuntimeError(f"Expected tensors, got unsupported type {type(out_leaf)}")
            out_dt = _dtype_name(out_leaf.dtype)
            if out_dt not in _FLOATING_NAMES and out_dt not in _COMPLEX_NAMES:
                raise RuntimeError(
                    "vjp(f, ...): All outputs of f must be floating-point or complex Tensors, "
                    f"got Tensor with dtype {out_leaf.dtype}"
                )

        if any_input_grad:
            public_out = raw_out
        else:
            public_out, _ = _tree_unflatten([o.detach() for o in output_leaves], output_spec)

    def pullback(cotangents, retain_graph=True, create_graph=None):
        cotangent_leaves, cotangent_spec = _tree_flatten(cotangents)
        if cotangent_spec != output_spec:
            raise RuntimeError(
                "Expected pytree structure of cotangents to be the same as pytree "
                "structure of outputs to the function."
            )
        for ct in cotangent_leaves:
            if not isinstance(ct, jt_module.Var):
                raise RuntimeError(f"Expected tensors, got unsupported type {type(ct)}")
        cg = bool(torch_mod.is_grad_enabled()) if create_graph is None else bool(create_graph)
        grads = torch_mod.autograd.grad(
            output_leaves,
            diff_leaves,
            grad_outputs=cotangent_leaves,
            retain_graph=retain_graph,
            create_graph=cg,
            allow_unused=True,
        )
        resolved = [
            torch_mod.zeros_like(inp) if g is None else g
            for g, inp in zip(grads, diff_leaves)
        ]
        unflattened, _ = _tree_unflatten(resolved, primals_spec)
        return unflattened

    return (public_out, pullback, aux) if has_aux else (public_out, pullback)


_EMPTY_OVERLOADS = (
    " * (tuple of ints size, *, tuple of names names, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
    " * (tuple of ints size, *, torch.memory_format memory_format = None, Tensor out = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
)
_RAND_LIKE_OVERLOADS = (
    " * (Tensor input, *, torch.Generator generator, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
    " * (Tensor input, *, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
)
_RANDINT_LIKE_OVERLOADS = (
    " * (Tensor input, int low, int high, *, torch.Generator generator, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
    " * (Tensor input, int low, int high, *, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
    " * (Tensor input, Tensor high, *, torch.Generator generator, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
    " * (Tensor input, Tensor high, *, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
    " * (Tensor input, int high, *, torch.Generator generator, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
    " * (Tensor input, int high, *, torch.memory_format memory_format = None, "
    "torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, "
    "bool pin_memory = False, bool requires_grad = False)\n"
)
_SCHEMA_MF_OVERLOADS = {
    "empty": _EMPTY_OVERLOADS,
    "rand_like": _RAND_LIKE_OVERLOADS,
    "randn_like": _RAND_LIKE_OVERLOADS,
    "randint_like": _RANDINT_LIKE_OVERLOADS,
}


def _mf_arg_type(value):
    if isinstance(value, jt.Var):
        return "Tensor"
    t = type(value)
    if t.__module__ in ("builtins", None):
        return t.__name__
    return f"{t.__module__}.{t.__name__}"


def validate_factory_memory_format(name, mf_req, args=(), kwargs=None):
    """Validate public ``memory_format`` for factory functions matching PyTorch schemas."""
    from ..tensor_layout import memory_format as _MemoryFormat

    if mf_req is None or type(mf_req) is _MemoryFormat:
        return
    overloads = _SCHEMA_MF_OVERLOADS.get(name)
    if overloads is not None:
        parts = [_mf_arg_type(v) for v in args]
        kw_map = kwargs if kwargs is not None else {"memory_format": mf_req}
        for k, v in kw_map.items():
            parts.append(f"{k}={_mf_arg_type(v)}")
        got = ", ".join(parts)
        raise TypeError(
            f"{name}() received an invalid combination of arguments - got ({got}), "
            f"but expected one of:\n{overloads}"
        )
    raise TypeError(
        f"{name}(): argument 'memory_format' must be torch.memory_format, "
        f"not {type(mf_req).__name__}"
    )


def resolve_empty_memory_format(
    orig, accepts_dtype, mf_req, cl4, cl5, contig, preserve, fn_cl4, fn_cl5,
    args=(), kwargs=None,
):
    """Resolve ``torch.empty(..., memory_format=...)`` target and validate format."""
    if mf_req in (cl4, cl5):
        return (fn_cl4 if mf_req is cl4 else fn_cl5), True
    if mf_req is contig:
        return orig, accepts_dtype
    if mf_req is preserve:
        raise RuntimeError("unsupported memory format Preserve")
    validate_factory_memory_format("empty", mf_req, args=args, kwargs=kwargs)


def remove_spectral_norm(module, name="weight"):
    """Remove ``nn.utils.spectral_norm`` reparametrization and restore ``Parameter``."""
    from jittor.nn.utils.weight_norm import _ensure_reparam_hook
    torch_mod = compatibility_owner(jt)
    hooks = _ensure_reparam_hook(module)
    for idx, fn in enumerate(list(hooks)):
        if getattr(fn, "_spectral_norm_name", None) == name:
            fn(module, do_power_iteration=False)
            orig = getattr(module, name + "_orig")
            weight_val = getattr(module, name).detach()
            del hooks[idx]
            for attr in (name, name + "_orig", name + "_u", name + "_v"):
                if hasattr(module, attr):
                    delattr(module, attr)
            module.register_parameter(
                name,
                torch_mod.nn.Parameter(weight_val, requires_grad=bool(orig.requires_grad)),
            )
            return module
    raise ValueError(f"spectral_norm of '{name}' not found in {module}")


def compat_remove_weight_norm(module, name, native_remove_fn):
    """Run native ``remove_weight_norm`` and re-register restored weight as ``nn.Parameter``."""
    torch_mod = compatibility_owner(jt)
    out = native_remove_fn(module, name)
    w = getattr(module, name, None)
    if isinstance(w, jt.Var) and not isinstance(w, torch_mod.nn.Parameter):
        req = bool(w.requires_grad)
        delattr(module, name)
        module.register_parameter(name, torch_mod.nn.Parameter(w.detach(), requires_grad=req))
    return out


_SPECTRAL_NORM_CLS_CACHE = {}


def _get_spectral_norm_cls(torch_mod):
    cls = _SPECTRAL_NORM_CLS_CACHE.get(id(torch_mod))
    if cls is not None:
        return cls

    class _SpectralNorm(torch_mod.nn.Module):
        def __init__(self, weight, n_power_iterations=1, dim=0, eps=1e-12):
            super().__init__()
            ndim = int(weight.ndim)
            if dim >= ndim or dim < -ndim:
                raise IndexError(
                    "Dimension out of range (expected to be in range of "
                    f"[-{ndim}, {ndim - 1}] but got {dim})"
                )
            if n_power_iterations <= 0:
                raise ValueError(
                    "Expected n_power_iterations to be positive, but "
                    f"got n_power_iterations={n_power_iterations}"
                )
            self.dim = dim if dim >= 0 else dim + ndim
            self.eps = eps
            if ndim > 1:
                self.n_power_iterations = int(n_power_iterations)
                with torch_mod.no_grad():
                    weight_mat = self._reshape_weight_to_matrix(weight)
                    h, w = int(weight_mat.shape[0]), int(weight_mat.shape[1])
                    u = weight_mat.new_empty((h,)).normal_(0, 1)
                    v = weight_mat.new_empty((w,)).normal_(0, 1)
                    F = torch_mod.nn.functional
                    self.register_buffer("_u", F.normalize(u, dim=0, eps=self.eps))
                    self.register_buffer("_v", F.normalize(v, dim=0, eps=self.eps))
                    self._power_method(weight_mat, 15)

        def _reshape_weight_to_matrix(self, weight):
            if int(weight.ndim) <= 1:
                raise AssertionError(
                    f"Expected weight to have more than 1 dimension, got {weight.ndim}"
                )
            if self.dim != 0:
                perm = [self.dim] + [d for d in range(int(weight.ndim)) if d != self.dim]
                weight = weight.permute(*perm)
            return weight.reshape(int(weight.shape[0]), -1)

        def _power_method(self, weight_mat, n_power_iterations):
            if int(weight_mat.ndim) <= 1:
                raise AssertionError(
                    f"Expected weight_mat to have more than 1 dimension, got {weight_mat.ndim}"
                )
            F = torch_mod.nn.functional
            with torch_mod.no_grad():
                for _ in range(int(n_power_iterations)):
                    u_next = F.normalize(
                        torch_mod.mv(weight_mat, self._v), dim=0, eps=self.eps
                    )
                    self._u.copy_(u_next)
                    wh = weight_mat.conj().t() if weight_mat.is_complex() else weight_mat.t()
                    v_next = F.normalize(
                        torch_mod.mv(wh, self._u), dim=0, eps=self.eps
                    )
                    self._v.copy_(v_next)

        def forward(self, weight):
            F = torch_mod.nn.functional
            if int(weight.ndim) == 1:
                return F.normalize(weight, dim=0, eps=self.eps)
            weight_mat = self._reshape_weight_to_matrix(weight)
            if self.training:
                self._power_method(weight_mat, self.n_power_iterations)
            u = self._u.clone()
            v = self._v.clone()
            mv = torch_mod.mv(weight_mat, v)
            u_conj = u.conj() if u.is_complex() else u
            sigma = (u_conj * mv).sum()
            return weight / sigma

        def right_inverse(self, value):
            return value

    _SpectralNorm.__module__ = "torch.nn.utils.parametrizations"
    _SPECTRAL_NORM_CLS_CACHE[id(torch_mod)] = _SpectralNorm
    return _SpectralNorm


def parametrized_spectral_norm(module, name="weight", n_power_iterations=1, eps=1e-12, dim=None):
    """Implement ``torch.nn.utils.parametrizations.spectral_norm``."""
    torch_mod = compatibility_owner(jt)
    weight = getattr(module, name, None)
    if not isinstance(weight, jt.Var):
        raise ValueError(
            f"Module '{module}' has no parameter or buffer with name '{name}'"
        )
    if dim is None:
        conv_t = tuple(
            cls for cls in (
                getattr(torch_mod.nn, "ConvTranspose1d", None),
                getattr(torch_mod.nn, "ConvTranspose2d", None),
                getattr(torch_mod.nn, "ConvTranspose3d", None),
            )
            if isinstance(cls, type)
        )
        dim = 1 if (conv_t and isinstance(module, conv_t)) else 0
    spec_cls = _get_spectral_norm_cls(torch_mod)
    p_mod = getattr(torch_mod.nn.utils, "parametrizations", None)
    if p_mod is not None:
        p_mod._SpectralNorm = spec_cls
    torch_mod.nn.utils.parametrize.register_parametrization(
        module, name, spec_cls(weight, n_power_iterations, dim, eps)
    )
    return module
