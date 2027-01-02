"""Torch numerical elementwise operations."""

import math
import numpy as np

import jittor as jt
from jittor._core.dtypes import var_dtype_name
from ..._dispatch_mode import _active_threads
from ..._tf_fast import maybe_dispatch_unary_tf
from ...amp import _autocast_fp32_call, _autocast_state

from jittor._runtime.dispatch import backend_op

_BACKEND_UNARY_EXT = backend_op("unary_ext")
_HAS_ACL = bool(getattr(jt.compiler, "has_acl", False))
_NATIVE_EXP = jt.ops.exp
_EXP_PLAIN_TYPES = ()


def exp(input):
    """Preserve Torch's floating output dtype outside explicit autocast."""
    if not _active_threads and type(input) in _EXP_PLAIN_TYPES:
        if not _HAS_ACL and not _autocast_state.order and not input._is_meta:
            in_dt = input.dtype
            result = _NATIVE_EXP(input)
            if result.dtype != in_dt:
                name = var_dtype_name(input)
                if name in ("float16", "bfloat16"):
                    result = result.cast(name)
            return result
    handled, res = maybe_dispatch_unary_tf(exp, input, op_name="exp")
    if handled:
        return res
    from jittor._core.dtypes import dtype_name
    from ...amp import autocast_dtype
    from ...context import get_install_context
    from ...frontend import tensor_frontend
    context = get_install_context(jt)
    name = dtype_name(input.dtype)
    if (_HAS_ACL and name in ('float16', 'bfloat16') and autocast_dtype() is None
            and isinstance(input, jt.Var) and not getattr(input, '_is_meta', False)
            and (jt.flags.no_grad or input.is_stop_grad())
            and (input.placement_backend == 2 or (input.placement_backend < 0 and jt.flags.use_cuda))):
        from jittor.backends.acl.kernels.ops.pointwise_op import _unary_emit
        with tensor_frontend(context.state['Var'], like=input, default_placement=False):
            return _unary_emit('Exp', input)
    with tensor_frontend(context.state['Var'], like=input, default_placement=False):
        result = jt.exp(input)
        if name in ('float16', 'bfloat16') and autocast_dtype() is None and dtype_name(result.dtype) != name:
            result = result.cast(name)
        return result


def pow(input, exponent, *, out=None):
    """Use the Tensor power's weak-scalar and result-type semantics."""
    from .batch43 import validate_pow_bool_operands; validate_pow_bool_operands(input, exponent)
    import jittor as jt
    from ...context import get_install_context
    from ...frontend import tensor_frontend
    from ..tensor.method_api import _tensor_pow, _tensor_rpow
    if out is not None and not isinstance(out, jt.Var):
        raise TypeError(f"pow(): argument 'out' must be Tensor, not {type(out).__name__}")
    context = get_install_context(jt)
    like = input if isinstance(input, jt.Var) else exponent
    with tensor_frontend(context.state['Var'], like=like):
        if isinstance(input, jt.Var):
            res = _tensor_pow(input, exponent)
        elif isinstance(exponent, jt.Var):
            res = _tensor_rpow(exponent, input)
        else:
            raise TypeError('pow expects at least one Tensor argument')
    if out is not None:
        from ..core import _write_tensor_out
        tensor_inputs = tuple(arg for arg in (input, exponent) if isinstance(arg, jt.Var))
        return _write_tensor_out(out, res, "pow", inputs=tensor_inputs, check_dense_overlap=True)
    return res


def tensor_sqrt(self):
    if not _autocast_state.order:
        return jt.Var.sqrt(self)
    return sqrt(self)


def sqrt(input, *, out=None):
    """Elementwise square root with Torch integer promotion and ``out=`` support."""
    handled, res = maybe_dispatch_unary_tf(sqrt, input, out=out, op_name="sqrt")
    if handled:
        return res
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("sqrt", out, inputs=(input,))
    x = input
    name = var_dtype_name(x)
    if name == "bool" or name.startswith(("int", "uint")):
        from ...context import get_install_context
        from ...types import _dtype_to_str
        default = get_install_context(jt).target_namespace.get_default_dtype()
        x = x.cast(_dtype_to_str(default))
    result = _autocast_fp32_call(jt.ops.sqrt, x, eligible=False)
    if out is not None:
        return _write_tensor_out(out, result, "sqrt", inputs=(input,))
    return result


def _i0_series_coeffs(n_terms):
    coeffs = []
    denom = 1.0
    for k in range(n_terms):
        if k > 0:
            denom *= float(k * k)
        coeffs.append(1.0 / denom)
    return tuple(coeffs)


def _i0_asymp_coeffs(n_terms):
    coeffs = [1.0]
    acc = 1.0
    for k in range(1, n_terms):
        acc *= ((2 * k - 1) ** 2) / (8.0 * k)
        coeffs.append(acc)
    return tuple(coeffs)


def _i1_series_coeffs(n_terms):
    coeffs = []
    denom = 1.0
    for k in range(n_terms):
        if k > 0:
            denom *= float(k * (k + 1))
        coeffs.append(1.0 / denom)
    return tuple(coeffs)


def _i1_asymp_coeffs(n_terms):
    coeffs = [1.0]
    acc = 1.0
    for k in range(1, n_terms):
        acc *= ((2 * k - 1) ** 2 - 4.0) / (8.0 * k)
        coeffs.append(acc)
    return tuple(coeffs)


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_I0_SPLIT_F32 = 10.0
_I0_MACLAURIN_F32 = _i0_series_coeffs(20)
_I0_ASYMP_F32 = _i0_asymp_coeffs(10)
_I1_MACLAURIN_F32 = _i1_series_coeffs(20)
_I1_ASYMP_F32 = _i1_asymp_coeffs(10)

_I0_SPLIT_F64 = 22.0
_I0_MACLAURIN_F64 = _i0_series_coeffs(38)
_I0_ASYMP_F64 = _i0_asymp_coeffs(19)
_I1_MACLAURIN_F64 = _i1_series_coeffs(38)
_I1_ASYMP_F64 = _i1_asymp_coeffs(19)

_I0_MACLAURIN_COEFFS = _I0_MACLAURIN_F64
_I0_ASYMP_COEFFS = _I0_ASYMP_F64


def _eval_horner(u, coeffs):
    val = jt.full_like(u, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        val = val * u + c
    return val


def _i0_eval(x):
    is_f64 = var_dtype_name(x) == "float64"
    split = _I0_SPLIT_F64 if is_f64 else _I0_SPLIT_F32
    mac_coeffs = _I0_MACLAURIN_F64 if is_f64 else _I0_MACLAURIN_F32
    asym_coeffs = _I0_ASYMP_F64 if is_f64 else _I0_ASYMP_F32

    ax = jt.abs(x)
    is_small = ax <= split
    is_large = ax > split
    zero = jt.zeros_like(x)
    split_v = jt.full_like(x, split)

    ax_lo = jt.where(is_small, ax, zero)
    half_lo = ax_lo * 0.5
    u = half_lo * half_lo
    mac = _eval_horner(u, mac_coeffs)

    ax_hi = jt.where(is_large, ax, split_v)
    inv_ax = 1.0 / ax_hi
    asym = _eval_horner(inv_ax, asym_coeffs)
    asym_val = jt.exp(ax_hi) * (_INV_SQRT_2PI / jt.ops.sqrt(ax_hi)) * asym

    return jt.where(is_small, mac, jt.where(is_large, asym_val, x))


def _i1_eval(x):
    is_f64 = var_dtype_name(x) == "float64"
    split = _I0_SPLIT_F64 if is_f64 else _I0_SPLIT_F32
    mac_coeffs = _I1_MACLAURIN_F64 if is_f64 else _I1_MACLAURIN_F32
    asym_coeffs = _I1_ASYMP_F64 if is_f64 else _I1_ASYMP_F32

    ax = jt.abs(x)
    is_small = ax <= split
    is_large = ax > split
    zero = jt.zeros_like(x)
    split_v = jt.full_like(x, split)

    x_lo = jt.where(is_small, x, zero)
    half_lo = x_lo * 0.5
    u = half_lo * half_lo
    mac = half_lo * _eval_horner(u, mac_coeffs)

    ax_hi = jt.where(is_large, ax, split_v)
    inv_ax = 1.0 / ax_hi
    asym = _eval_horner(inv_ax, asym_coeffs)
    asym_mag = jt.exp(ax_hi) * (_INV_SQRT_2PI / jt.ops.sqrt(ax_hi)) * asym
    asym_val = jt.where(x < 0.0, -asym_mag, asym_mag)

    return jt.where(is_small, mac, jt.where(is_large, asym_val, x))


class _I0Fn(jt.Function):
    """Differentiable modified Bessel I_0 with analytical I_1 backward."""

    def execute(self, x):
        from jittor._core.var import device_scope_like

        self.x = x
        with device_scope_like(x, prefer_reference=True):
            return _i0_eval(x)

    def grad(self, dout):
        from jittor._core.var import device_scope_like

        with device_scope_like(self.x, prefer_reference=True):
            return dout * _I1Fn.apply(self.x)


class _I1Fn(jt.Function):
    """Differentiable modified Bessel I_1 supporting higher-order I_0 gradients."""

    def execute(self, x):
        from jittor._core.var import device_scope_like

        self.x = x
        with device_scope_like(x, prefer_reference=True):
            return _i1_eval(x)

    def grad(self, dout):
        from jittor._core.var import device_scope_like

        x = self.x
        with device_scope_like(x, prefer_reference=True):
            i0_x = _I0Fn.apply(x)
            i1_x = _I1Fn.apply(x)
            is_zero = x == 0.0
            safe_x = jt.where(is_zero, jt.ones_like(x), x)
            half = jt.full_like(x, 0.5)
            deriv = jt.where(is_zero, half, i0_x - i1_x / safe_x)
            return dout * deriv


def i0(input, *, out=None):
    """Modified Bessel function of the first kind of order 0, ``I_0(x)``."""
    handled, res = maybe_dispatch_unary_tf(i0, input, out=out, op_name="i0")
    if handled:
        return res
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("i0", out, inputs=(input,))
    from . import jt
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    from ...context import get_install_context
    from ...types import _dtype_to_str

    name = dtype_name(input.dtype)
    if name.startswith("complex"):
        raise RuntimeError("i0 is not implemented for complex tensors")
    if name == "bool" or name.startswith(("int", "uint")):
        default = get_install_context(jt).target_namespace.get_default_dtype()
        name = _dtype_to_str(default)
    if getattr(input, "_is_meta", False):
        x = input if dtype_name(input.dtype) == name else input.cast(name)
        result = jt.abs(x)
        if not input.requires_grad and result.requires_grad:
            result = result.detach()
        if out is not None:
            return _write_tensor_out(out, result, "i0", inputs=(input,))
        return result
    compute = "float64" if name == "float64" else "float32"
    with device_scope_like(input, prefer_reference=True):
        x = input if dtype_name(input.dtype) == compute else input.cast(compute)
        if x.requires_grad and not jt.flags.no_grad:
            result = _I0Fn.apply(x)
        else:
            with jt.no_grad():
                result = _i0_eval(x)
        if compute != name:
            result = result.cast(name)
    if out is not None:
        return _write_tensor_out(out, result, "i0", inputs=(input,))
    return result


def log1p(x):
    """Compute ``log(1 + x)`` elementwise."""
    handled, res = maybe_dispatch_unary_tf(log1p, x, op_name="log1p")
    if handled:
        return res
    from . import (
        jt,
    )
    from jittor._core.dtypes import dtype_name
    from ...context import get_install_context
    from ...types import _dtype_to_str
    name = dtype_name(x.dtype)
    if name == "bool" or name.startswith(("int", "uint")):
        default = get_install_context(jt).target_namespace.get_default_dtype()
        x = x.cast(_dtype_to_str(default))
    return jt.ops.log1p(x)


def logit(input, eps=None, *, out=None):
    """Log odds with Torch's optional clipping and boundary gradients."""
    handled, res = maybe_dispatch_unary_tf(
        logit, input, out=out,
        extra_kwargs={"eps": eps} if eps is not None else None,
        op_name="logit",
    )
    if handled:
        return res
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("logit", out, inputs=(input,))
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...context import get_install_context
    from ...types import _dtype_to_str

    name = dtype_name(input.dtype)
    if name.startswith("complex"):
        raise RuntimeError("logit is not implemented for complex tensors")
    if name == "bool" or name.startswith(("int", "uint")):
        torch = get_install_context(jt).target_namespace
        name = _dtype_to_str(torch.get_default_dtype())
    compute = "float32" if name in ("float16", "bfloat16") else name
    value = input.cast(compute)
    eps = -1.0 if eps is None else float(eps)

    def forward(value):
        if eps >= 0:
            value = jt.where(value < eps, eps, jt.where(value > 1 - eps, 1 - eps, value))
        return jt.log(value) - jt.ops.log1p(-value)

    if value.requires_grad and not jt.flags.no_grad:
        class Logit(jt.Function):
            def execute(self, value):
                self.value = value
                return forward(value)

            def grad(self, upstream):
                x = self.value
                derivative = upstream / (x * (1 - x))
                if eps < 0:
                    return jt.where((x < 0) | (x > 1), float("nan"), derivative)
                return jt.where((x < eps) | (x > 1 - eps), 0, derivative)

        result = Logit()(value)
    else:
        result = forward(value)
    result = result.cast(name)
    if out is not None:
        return _write_tensor_out(out, result, "logit", inputs=(input,))
    return result


def reciprocal(input, *, out=None):
    """Compute the elementwise multiplicative reciprocal."""
    handled, res = maybe_dispatch_unary_tf(reciprocal, input, out=out, op_name="reciprocal")
    if handled:
        return res
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("reciprocal", out, inputs=(input,))
    from . import jt
    from jittor._core.dtypes import dtype_name
    from jittor._runtime.dispatch import try_dispatch
    val = input
    if isinstance(val, jt.Var) and not dtype_name(val.dtype).startswith(("float", "bfloat", "complex")):
        from ...tensor_state import compatibility_owner
        default_dt = dtype_name(compatibility_owner(jt).get_default_dtype())
        val = val.cast(default_dt)
    res = None if getattr(val, "_is_meta", False) else _BACKEND_UNARY_EXT(val, 8, 0.0, 0.0, 0)
    if res is None:
        from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
        res = try_dispatch("math.reciprocal", val)
    if res is None:
        res = 1.0 / val
    if out is not None:
        return _write_tensor_out(out, res, "reciprocal", inputs=(input,))
    return res


def remainder(input, other):
    """Floored remainder: the result takes the sign of ``other``.

    ``torch.remainder`` floors the quotient, which is Jittor's ``%``; the
    truncated spelling is ``torch.fmod``. Only the Tensor method existed, so
    the functional form raised AttributeError -- PEFT's CPT prompt encoder
    calls it while building its prompt mask.
    """
    from .batch43 import validate_bool_operation; validate_bool_operation("remainder", (input, other))
    return input % other


_LERP_ALLOWED_DTYPES = frozenset((
    "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
))
_LERP_COMPLEX_DTYPES = frozenset(("complex64", "complex128"))
_LERP_FLOAT_DTYPES = frozenset(("float16", "bfloat16", "float32", "float64"))
_LERP_SCALAR_TYPES = (bool, int, float, complex, np.bool_, np.number)


def _lerp_arg_type_error(op_name, args, out=None, *, allow_out=True):
    names = [
        "Tensor" if isinstance(a, jt.Var) else type(a).__name__
        for a in args
    ]
    if out is not None:
        out_name = "Tensor" if isinstance(out, jt.Var) else type(out).__name__
        names.append(f"out={out_name}")
    sig = (
        " * (Tensor input, Tensor end, Tensor weight, *, Tensor out = None)"
        " * (Tensor input, Tensor end, Number weight, *, Tensor out = None)"
        if allow_out else
        " * (Tensor end, Tensor weight) * (Tensor end, Number weight)"
    )
    raise TypeError(
        f"{op_name}() received an invalid combination of arguments - "
        f"got ({', '.join(names)}), but expected one of:{sig}"
    )


def _broadcast_two_shapes(sa, sb):
    ra, rb = len(sa), len(sb)
    rank = ra if ra >= rb else rb
    out = [0] * rank
    for i in range(1, rank + 1):
        da = sa[ra - i] if i <= ra else 1
        db = sb[rb - i] if i <= rb else 1
        if da == db:
            out[rank - i] = da
        elif da == 1:
            out[rank - i] = db
        elif db == 1:
            out[rank - i] = da
        else:
            raise RuntimeError(
                f"The size of tensor a ({da}) must match the size of tensor b ({db}) "
                f"at non-singleton dimension {rank - i}"
            )
    return tuple(out)


def _lerp_scalar_type_label(dt):
    if dt == "complex32":
        return "ComplexHalf"
    from ...dtype_metadata import _torch_scalar_type_name
    return _torch_scalar_type_name(dt)


def _cast_lerp_tensor(x, target_dt):
    cur = var_dtype_name(x)
    if cur == target_dt:
        return x
    keep_grad = bool(getattr(x, "requires_grad", False)) and not jt.flags.no_grad
    if target_dt in _LERP_COMPLEX_DTYPES and cur not in _LERP_COMPLEX_DTYPES:
        base_float = "float64" if target_dt == "complex128" else "float32"
        if cur != base_float:
            x = x.cast(base_float)
        res = x.cast(target_dt)
    else:
        res = x.cast(target_dt)
    if not keep_grad and bool(getattr(res, "requires_grad", False)):
        res = res.stop_grad()
    return res


def _check_lerp_arg_types(input, end, weight, *, out=None, inplace=False):
    w_is_tensor = isinstance(weight, jt.Var)
    if (not isinstance(input, jt.Var)
            or not isinstance(end, jt.Var)
            or not (w_is_tensor or isinstance(weight, _LERP_SCALAR_TYPES))
            or (out is not None and not isinstance(out, jt.Var))):
        if inplace:
            _lerp_arg_type_error("lerp_", (end, weight), allow_out=False)
        _lerp_arg_type_error("lerp", (input, end, weight), out, allow_out=True)
    return w_is_tensor


def _validate_lerp_args(input, end, weight, *, out=None, inplace=False):
    """Validate lerp/lerp_ operands in PyTorch's exact error order."""
    w_is_tensor = _check_lerp_arg_types(input, end, weight, out=out, inplace=inplace)

    # 1. Autograd rejection precedes dtype and shape validation.
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("lerp", out, inputs=(input, end, weight))
        check_inplace = getattr(out, "_check_inplace_autograd", None)
        if callable(check_inplace):
            check_inplace()
    elif inplace:
        input._check_inplace_autograd()
        if not jt.flags.no_grad and input.requires_grad:
            if input.is_leaf:
                raise RuntimeError(
                    "a leaf Variable that requires grad is being used in an in-place operation."
                )
            if input._view_base_is_trainable_leaf():
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation."
                )

    from ...dtype_metadata import _torch_cpp_type_name

    in_dt = var_dtype_name(input)
    end_dt = var_dtype_name(end)
    w_is_non0d = w_is_tensor and int(weight.ndim) > 0
    w_dt = var_dtype_name(weight) if w_is_tensor else None
    in_meta = bool(getattr(input, "_is_meta", False))

    # 2. Exact dtype match for end and non-0D tensor weight.
    if end_dt != in_dt:
        if in_meta and bool(getattr(end, "_is_meta", False)):
            raise RuntimeError(
                f"expected dtype torch.{in_dt} for `end`, but got dtype torch.{end_dt}"
            )
        raise RuntimeError(
            f"expected dtype {_torch_cpp_type_name(in_dt)} for `end` "
            f"but got dtype {_torch_cpp_type_name(end_dt)}"
        )
    if w_is_non0d and w_dt != in_dt:
        if in_meta and bool(getattr(weight, "_is_meta", False)):
            raise RuntimeError(
                f"expected dtype torch.{in_dt} for `weight`, but got dtype torch.{w_dt}"
            )
        raise RuntimeError(
            f"expected dtype {_torch_cpp_type_name(in_dt)} for `weight` "
            f"but got dtype {_torch_cpp_type_name(w_dt)}"
        )

    # 3. Device consistency (CPU 0-D scalar weight is allowed with non-CPU inputs).
    in_dev = input.device
    for other in (end, weight if w_is_non0d else None, out):
        if other is not None and other.device != in_dev:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, "
                f"but found at least two devices, {in_dev} and {other.device}!"
            )
    if w_is_tensor and not w_is_non0d and weight.device != in_dev:
        if weight.device.type != "cpu":
            raise RuntimeError(
                f"Expected all tensors to be on the same device, "
                f"but found at least two devices, {weight.device} and {in_dev}!"
            )

    # 4. Scalar / 0-D tensor weight promotion and complex scalar validation.
    scalar_w = None
    if not w_is_tensor:
        scalar_w = weight.item() if isinstance(weight, (np.bool_, np.number)) else weight
        if isinstance(scalar_w, complex) and in_dt not in _LERP_COMPLEX_DTYPES:
            if scalar_w.imag != 0:
                raise RuntimeError(
                    f"value cannot be converted to type {_torch_cpp_type_name(in_dt)} without overflow"
                )
            scalar_w = float(scalar_w.real)
        common_dtype = in_dt
    elif w_is_non0d:
        common_dtype = in_dt
    else:
        if int(input.ndim) == 0 and int(end.ndim) == 0:
            from ..core import _result_type_many
            common_dtype = _result_type_many(input, end, weight)
        elif w_dt in _LERP_COMPLEX_DTYPES:
            if in_dt in _LERP_COMPLEX_DTYPES:
                common_dtype = in_dt
            elif in_dt == "float64":
                common_dtype = "complex128"
            elif in_dt in ("float32", "bfloat16"):
                common_dtype = "complex64"
            elif in_dt == "float16":
                common_dtype = "complex32"
            else:
                common_dtype = w_dt
        elif w_dt in _LERP_FLOAT_DTYPES:
            common_dtype = in_dt if in_dt in _LERP_ALLOWED_DTYPES else w_dt
        else:
            common_dtype = in_dt

    # 5. Broadcast shape check (precedes NotImplementedError and output cast check).
    in_shape = tuple(int(d) for d in input.shape)
    bcast_shape = _broadcast_two_shapes(in_shape, tuple(int(d) for d in end.shape))
    if w_is_non0d:
        bcast_shape = _broadcast_two_shapes(bcast_shape, tuple(int(d) for d in weight.shape))
    if inplace and bcast_shape != in_shape:
        raise RuntimeError(
            f"output with shape {list(in_shape)} doesn't match the broadcast shape {list(bcast_shape)}"
        )

    # 6. Kernel dtype support (skipped on meta except unsupported ComplexHalf).
    if common_dtype not in _LERP_ALLOWED_DTYPES and (not in_meta or common_dtype == "complex32"):
        scalar_name = _lerp_scalar_type_label(common_dtype)
        if in_dev.type == "cuda":
            raise NotImplementedError(f'"lerp_cuda" not implemented for \'{scalar_name}\'')
        kname = "lerp_kernel_tensor" if w_is_tensor else "lerp_kernel_scalar"
        raise NotImplementedError(f'"{kname}" not implemented for \'{scalar_name}\'')

    # 7. Destination dtype & overlap checks before computing or mutating.
    out_dt = None
    if inplace:
        from ..core import _can_cast_names
        if common_dtype != in_dt and not _can_cast_names(common_dtype, in_dt):
            raise RuntimeError(
                f"result type {_lerp_scalar_type_label(common_dtype)} can't be cast "
                f"to the desired output type {_lerp_scalar_type_label(in_dt)}"
            )
    elif out is not None:
        out_dt = var_dtype_name(out)
        if w_is_non0d:
            if out_dt != common_dtype:
                raise RuntimeError(
                    f"Found dtype {_lerp_scalar_type_label(out_dt)} "
                    f"but expected {_lerp_scalar_type_label(common_dtype)}"
                )
        else:
            from ..core import _can_cast_names
            if not _can_cast_names(common_dtype, out_dt):
                raise RuntimeError(
                    f"result type {_lerp_scalar_type_label(common_dtype)} can't be cast "
                    f"to the desired output type {_lerp_scalar_type_label(out_dt)}"
                )
        out_shape = tuple(int(d) for d in out.shape)
        if not in_meta and out_shape == bcast_shape:
            from ..core import _check_elementwise_overlap
            srcs = (input, end, weight) if w_is_tensor else (input, end)
            for src in srcs:
                _check_elementwise_overlap(out, src, None, dense_only=True)

    return (
        in_dt, end_dt, w_dt, w_is_tensor, scalar_w,
        common_dtype, bcast_shape, in_meta, in_dev, out_dt,
    )


def _compute_lerp_validated(input, end, weight, info, *, out=None, inplace=False):
    (
        in_dt, end_dt, w_dt, w_is_tensor, scalar_w,
        common_dtype, bcast_shape, in_meta, in_dev, out_dt,
    ) = info

    if in_meta:
        needs_grad = (
            not jt.flags.no_grad
            and common_dtype in _LERP_ALLOWED_DTYPES
            and (
                bool(getattr(input, "requires_grad", False))
                or bool(getattr(end, "requires_grad", False))
                or (w_is_tensor and bool(getattr(weight, "requires_grad", False)))
            )
        )
        if needs_grad:
            a_m = _cast_lerp_tensor(input, common_dtype)
            b_m = _cast_lerp_tensor(end, common_dtype)
            if w_is_tensor:
                w_m = weight if bool(getattr(weight, "_is_meta", False)) else weight.to("meta")
                w_m = _cast_lerp_tensor(w_m, common_dtype)
                res = a_m + w_m * (b_m - a_m)
            else:
                sw = float(scalar_w) if isinstance(scalar_w, bool) else scalar_w
                res = a_m + sw * (b_m - a_m)
            res = _cast_lerp_tensor(res, common_dtype)
        else:
            from ...context import get_install_context
            torch_mod = get_install_context(jt).target_namespace
            res = torch_mod.empty(
                bcast_shape, dtype=getattr(torch_mod, common_dtype), device="meta"
            )
        if inplace:
            return _cast_lerp_tensor(res, in_dt)
        if out is not None:
            out_shape = tuple(int(d) for d in out.shape)
            if out_shape != bcast_shape and out.numel() > 0:
                import warnings
                warnings.warn(
                    f"An output with one or more elements was resized since it had shape "
                    f"{list(out_shape)}, which does not match the required output shape "
                    f"{list(bcast_shape)}. This behavior is deprecated, and in a future "
                    f"PyTorch release outputs will not be resized unless they have zero elements.",
                    UserWarning,
                    stacklevel=3,
                )
            out.assign(_cast_lerp_tensor(res, out_dt))
            return out
        return res

    any_grad = (
        not jt.flags.no_grad
        and (
            bool(getattr(input, "requires_grad", False))
            or bool(getattr(end, "requires_grad", False))
            or (w_is_tensor and bool(getattr(weight, "requires_grad", False)))
        )
    )
    a = _cast_lerp_tensor(input, common_dtype)
    b = _cast_lerp_tensor(end, common_dtype)
    if w_is_tensor:
        w_dev = weight.to(in_dev) if weight.device != in_dev else weight
        w_use = _cast_lerp_tensor(w_dev, common_dtype)
        diff = b - a
        res = jt.where(
            jt.abs(w_use) < 0.5,
            a + w_use * diff,
            b - diff * (1.0 - w_use),
        )
    else:
        sw = float(scalar_w) if isinstance(scalar_w, bool) else scalar_w
        diff = b - a
        if abs(sw) < 0.5:
            res = a + sw * diff
        else:
            res = b - diff * (1.0 - sw)
    res = _cast_lerp_tensor(res, in_dt if inplace else common_dtype)
    if not any_grad and bool(getattr(res, "requires_grad", False)):
        res = res.stop_grad()

    if out is not None:
        out_shape = tuple(int(d) for d in out.shape)
        if out_shape != bcast_shape:
            if out.numel() > 0:
                import warnings
                warnings.warn(
                    f"An output with one or more elements was resized since it had shape "
                    f"{list(out_shape)}, which does not match the required output shape "
                    f"{list(bcast_shape)}. This behavior is deprecated, and in a future "
                    f"PyTorch release outputs will not be resized unless they have zero elements.",
                    UserWarning,
                    stacklevel=3,
                )
            out.resize_(bcast_shape)
        out.copy_(_cast_lerp_tensor(res, out_dt))
        return out
    return res


def _lerp_eager(input, end, weight, *, out=None):
    """Non-dispatching eager implementation for aten.lerp.* kernels."""
    info = _validate_lerp_args(input, end, weight, out=out, inplace=False)
    return _compute_lerp_validated(input, end, weight, info, out=out)


def lerp(input, end, weight, *, out=None):
    """Linearly interpolate between ``input`` and ``end``."""
    from ..._tf_fast import _PLAIN_ARG_TYPES, get_plain_arg_types
    plain = _PLAIN_ARG_TYPES or get_plain_arg_types()
    need_tf = (
        type(input) not in plain
        or type(end) not in plain
        or type(weight) not in plain
        or (out is not None and type(out) not in plain)
    )
    if need_tf:
        from ...context import get_install_context
        from ...wrapper_subclass import dispatch_torch_function
        kw = {} if out is None else {"out": out}
        pub_fn = getattr(get_install_context(jt).target_namespace, "lerp", lerp)
        handled, res = dispatch_torch_function(pub_fn, (input, end, weight), kw)
        if handled:
            return res
    _check_lerp_arg_types(input, end, weight, out=out, inplace=False)
    if _active_threads or need_tf:
        from ...wrapper_subclass import dispatch_torch_dispatch
        kw = {} if out is None else {"out": out}
        handled, res = dispatch_torch_dispatch("lerp", (input, end, weight), kw)
        if handled:
            return res
    return _lerp_eager(input, end, weight, out=out)


_MISSING_DIM = object()
def softmax(input, dim=_MISSING_DIM, dtype=None, *, out=None):
    """Compute softmax values through Jittor's native nn owner.

    ``dtype=`` casts the input before the op, as Torch's does. It used to be
    swallowed here while ``Tensor.softmax`` (a second, separate closure) applied
    it, so ``torch.softmax(logits, -1, dtype=torch.float32)`` -- vLLM's sampler
    written in functional form -- silently computed in the input's narrow dtype.
    """
    if dim is _MISSING_DIM:
        raise TypeError("softmax() received an invalid combination of arguments - dim is required")
    if dim is None:
        raise RuntimeError("Please look up dimensions by name, got: name = None.")
    from .batch43 import cast_softmax_input
    from . import jt
    if out is not None:
        from ..core import _write_deferred_grad_out
        return _write_deferred_grad_out(
            "softmax",
            out,
            lambda: jt.nn.softmax(cast_softmax_input(input, dtype, "softmax"), dim=dim),
            inputs=(input,),
        )
    input = cast_softmax_input(input, dtype, "softmax")
    return jt.nn.softmax(input, dim=dim)


def log_softmax(input, dim=_MISSING_DIM, dtype=None, *, out=None):
    """Compute log-softmax values through Jittor's native nn owner.

    ``dtype=`` casts the input before the op; see ``softmax`` for why the
    functional spelling used to drop it.
    """
    if dim is _MISSING_DIM:
        raise TypeError("log_softmax() received an invalid combination of arguments - dim is required")
    if dim is None:
        raise RuntimeError("Please look up dimensions by name, got: name = None.")
    from .batch43 import cast_softmax_input
    from . import jt
    if out is not None:
        from ..core import _write_deferred_grad_out
        return _write_deferred_grad_out(
            "log_softmax",
            out,
            lambda: jt.nn.log_softmax(cast_softmax_input(input, dtype, "log_softmax"), dim=dim),
            inputs=(input,),
        )
    input = cast_softmax_input(input, dtype, "log_softmax")
    return jt.nn.log_softmax(input, dim=dim)


def relu(input):
    """Compute elementwise rectified linear activation."""
    handled, result = maybe_dispatch_unary_tf(
        relu, input, op_name="relu"
    )
    if handled:
        return result
    from ..nn.functional import _api_F_relu
    return _api_F_relu(input, inplace=False)


def relu_(input):
    """In-place elementwise rectified linear activation matching ``torch.relu_``."""
    from ..nn.functional import _api_F_relu
    return _api_F_relu(input, inplace=True)


def selu_(input):
    """In-place SELU activation matching ``torch.selu_`` / ``F.selu_``."""
    from ..nn.functional import _selu
    return _selu(input, inplace=True)


# Tail polynomials from Wichura's Algorithm AS 241 (1988), in descending
# order. Working in log(p) keeps tiny representable probabilities distinct.
_NDTRI_TAIL = (
    ((0.0007745450142783414, 0.022723844989269185, 0.2417807251774506,
      1.2704582524523684, 3.6478483247632045, 5.769497221460691,
      4.630337846156546, 1.4234371107496835),
     (1.0507500716444168e-9, 0.0005475938084995345, 0.015198666563616457,
      0.14810397642748008, 0.6897673349851, 1.6763848301838039,
      2.053191626637759, 1.0)),
    ((2.010334399292288e-7, 2.7115555687434876e-5, 0.0012426609473880784,
      0.026532189526576124, 0.2965605718285049, 1.7848265399172913,
      5.463784911164114, 6.657904643501104),
     (2.0442631033899398e-15, 1.4215117583164459e-7, 1.8463183175100548e-5,
      0.0007868691311456133, 0.014875361290850615, 0.1369298809227358,
      0.599832206555888, 1.0)),
)


def _polynomial(x, coefficients):
    value = coefficients[0]
    for coefficient in coefficients[1:]:
        value = value * x + coefficient
    return value


def ndtri(input, *, out=None):
    """Inverse standard normal CDF, including the lower and upper tails."""
    import math
    from . import jt
    from jittor._core.var import device_scope_like

    class _NdtriFn(jt.Function):
        def execute(self, x):
            self.x = x
            with device_scope_like(x, prefer_reference=True):
                p = jt.minimum(x, 1.0 - x)
                tail = (p > 0) & (p < 0.075)
                r = jt.sqrt(-jt.log(jt.where(tail, p, 0.05)))
                near, far = _NDTRI_TAIL
                u, v = r - 1.6, r - 5.0
                magnitude = jt.where(r <= 5,
                                     _polynomial(u, near[0]) / _polynomial(u, near[1]),
                                     _polynomial(v, far[0]) / _polynomial(v, far[1]))
                central = jt.erfinv(2.0 * jt.where(p >= 0.075, x, 0.5) - 1.0) * math.sqrt(2.0)
                result = jt.where(tail, jt.where(x < 0.5, -magnitude, magnitude), central)
                result = jt.where(p == 0, jt.where(x == 0, -float("inf"), float("inf")), result)
                result = jt.where((x >= 0) & (x <= 1), result, float("nan"))
            return result

        def grad(self, dout):
            with device_scope_like(dout, prefer_reference=True):
                y = _NdtriFn.apply(self.x)
                return dout * math.sqrt(2.0 * math.pi) * jt.exp(0.5 * y * y)

    with device_scope_like(input, prefer_reference=True):
        x, dtype, compute = _promote_special_real(input, "ndtri")
        result = _NdtriFn.apply(x)
    return _finalize_special(result, dtype, compute, out)


def _standard_gamma(concentration):
    """Sample from Gamma(concentration, 1) matching ``torch._standard_gamma``."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    from jittor.math_util.gamma import sample_gamma
    c = concentration if isinstance(concentration, jt.Var) else jt.array(concentration)
    dt = dtype_name(c.dtype)
    with device_scope_like(c):
        out = sample_gamma(c, tuple(int(s) for s in c.shape))
        if dtype_name(out.dtype) != dt:
            out = out.cast(dt)
        return out


_TENSOR_TYPENAME_MAP = {
    "float32": "FloatTensor",
    "float64": "DoubleTensor",
    "float16": "HalfTensor",
    "bfloat16": "BFloat16Tensor",
    "int64": "LongTensor",
    "int32": "IntTensor",
    "int16": "ShortTensor",
    "int8": "CharTensor",
    "uint8": "ByteTensor",
    "bool": "BoolTensor",
    "complex64": "ComplexFloatTensor",
    "complex128": "ComplexDoubleTensor",
}


def typename(o):
    """String representation of the type of ``o`` matching ``torch.typename``."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    if isinstance(o, jt.Var):
        dt = dtype_name(o.dtype)
        suffix = _TENSOR_TYPENAME_MAP.get(dt, "Tensor")
        prefix = "torch.cuda." if getattr(o, "is_cuda", False) else "torch."
        return prefix + suffix
    cls = o if isinstance(o, type) else type(o)
    mod = getattr(cls, "__module__", "")
    qual = getattr(cls, "__qualname__", getattr(cls, "__name__", str(cls)))
    if not mod or mod == "builtins":
        return qual
    return f"{mod}.{qual}"


def sym_int(a):
    return int(a)


def sym_float(a):
    return float(a)


def sym_min(a, b):
    return a if a < b else b


def sym_max(a, b):
    return a if a > b else b


def sym_sqrt(a):
    import math
    return math.sqrt(a)


def sym_not(a):
    return not a


def sym_ite(b, t, f):
    return t if b else f


def _shape_as_tensor(input):
    """Return the static tensor shape as an int64 Jittor array."""
    from . import (
        jt,
        np,
    )
    return jt.array(np.asarray(input.shape, dtype=np.int64))


def isin(elements, test_elements, assume_unique=False, invert=False, **kwargs):
    """Test element membership using the captured native owner."""
    from . import (
        _NATIVE_ISIN,
    )
    return _NATIVE_ISIN(
        elements, test_elements, assume_unique=assume_unique, invert=invert)


def nan_to_num_(input, nan=0.0, posinf=None, neginf=None):
    """Replace non-finite values in-place and return the input tensor."""
    from ..tensor.method_api import (
        _inplace_saved_input,
        _ip,
        _maybe_overlapping_view,
        _ordered_view_update,
    )
    if _maybe_overlapping_view(input):
        return _ordered_view_update(input, nan_to_num_, nan, posinf, neginf)
    result = _inplace_saved_input(input, input).nan_to_num(
        nan=nan, posinf=posinf, neginf=neginf
    )
    return _ip(input, result)


def _copysign_impl(input, other, *, out=None):
    from . import (
        jt,
    )
    from ..core import _promote_to_float_dtype, _write_tensor_out
    from jittor._core.var import device_scope_like
    from jittor.ops.numerical import _simple_for
    orig_inputs = (input, other)
    other_is_var = isinstance(other, jt.Var)
    if not isinstance(input, jt.Var):
        if other_is_var:
            with device_scope_like(other, prefer_reference=True):
                input = jt.array(input)
        else:
            input = jt.array(input)
    out_dn = _promote_to_float_dtype(input, other)
    if str(input.dtype).replace("torch.", "") != out_dn:
        input = input.cast(out_dn)
    mag = jt.abs(input)
    if other_is_var:
        other_dn = str(other.dtype).replace("torch.", "")
        if other_dn in ("float16", "bfloat16"):
            neg = _simple_for(other.cast("float32"), "signbit(x)")
        elif other_dn in ("float32", "float64"):
            neg = _simple_for(other, "signbit(x)")
        else:
            neg = other < 0
        result = jt.ternary(neg, -mag, mag)
    else:
        import math as _math
        neg = _math.copysign(1.0, float(other)) < 0
        result = -mag if neg else mag
    if out is not None:
        return _write_tensor_out(out, result, "copysign", inputs=orig_inputs)
    return result


def copysign(input, other, *, out=None):
    """Copy the sign of ``other`` onto the magnitude of ``input``."""
    from . import (
        _copysign_impl,
    )
    return _copysign_impl(input, other, out=out)


def _xlogy_impl(input, other):
    from jittor.ops.numerical import _xlogy_safe
    return _xlogy_safe(input, other)


def xlogy(input, other):
    """Return ``input * log(other)`` with the Torch ``xlogy(0, y) == 0`` rule."""
    from . import (
        _xlogy_impl,
    )
    return _xlogy_impl(input, other)


def _heaviside_impl(input, values):
    from . import (
        jt,
    )
    from jittor._core.var import device_scope_like
    if isinstance(values, jt.Var):
        in_dn = str(input.dtype).replace("torch.", "")
        val_dn = str(values.dtype).replace("torch.", "")
        if in_dn != val_dn:
            raise RuntimeError(
                f"heaviside is not yet implemented for tensors with different dtypes "
                f"(got {input.dtype} and {values.dtype})."
            )
        vals = values
    else:
        with device_scope_like(input, prefer_reference=True):
            vals = jt.full_like(input, values).stop_grad()
    with device_scope_like(input, prefer_reference=True):
        zeros = jt.zeros_like(input).stop_grad()
        ones = jt.ones_like(input).stop_grad()
        return jt.ternary(input > 0, ones, jt.ternary(input == 0, vals, zeros))


def heaviside(input, values):
    """Return the elementwise Heaviside step function."""
    from . import (
        _heaviside_impl,
    )
    return _heaviside_impl(input, values)


def _signbit_impl(input):
    from . import jt
    from jittor._core.dtypes import dtype_name
    dt = dtype_name(input.dtype)
    int_map = {"float16": "int16", "bfloat16": "int16", "float32": "int32", "float64": "int64"}
    if dt in int_map:
        reinterpret = getattr(jt, "reinterpret_view", None)
        if reinterpret is not None:
            bits = reinterpret(input.contiguous(), list(input.shape), int_map[dt])
            return bits < 0
        return (input < 0) | ((input == 0) & ((1.0 / input) < 0))
    return input < 0


def signbit(input):
    """Return a boolean tensor identifying negative values."""
    handled, res = maybe_dispatch_unary_tf(signbit, input, op_name="signbit")
    if handled:
        return res
    from . import (
        _signbit_impl,
    )
    return _signbit_impl(input)


def _float_power_impl(input, exponent):
    from . import (
        jt,
    )
    if isinstance(exponent, jt.Var):
        exponent = exponent.float64()
    return input.float64() ** exponent


def float_power(input, exponent):
    """Raise tensors to a power using Torch's float64 computation policy."""
    from . import (
        _float_power_impl,
    )
    return _float_power_impl(input, exponent)


_ISCLOSE_SCALAR_NAMES = {
    "bool": "Bool",
    "uint8": "Byte",
    "int8": "Char",
    "int16": "Short",
    "int32": "Int",
    "int64": "Long",
    "uint16": "UInt16",
    "uint32": "UInt32",
    "uint64": "UInt64",
    "float16": "Half",
    "bfloat16": "BFloat16",
    "float32": "Float",
    "float64": "Double",
    "complex64": "ComplexFloat",
    "complex128": "ComplexDouble",
}


def _isclose_impl(a, b, rtol=1e-5, atol=1e-8, equal_nan=False, *, _op_name="isclose"):
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    from . import jt

    if not isinstance(a, jt.Var):
        type_name = "numpy.ndarray" if type(a).__module__ == "numpy" and type(a).__name__ == "ndarray" else type(a).__name__
        raise TypeError(f"{_op_name}(): argument 'input' (position 1) must be Tensor, not {type_name}")
    if not isinstance(b, jt.Var):
        type_name = "numpy.ndarray" if type(b).__module__ == "numpy" and type(b).__name__ == "ndarray" else type(b).__name__
        raise TypeError(f"{_op_name}(): argument 'other' (position 2) must be Tensor, not {type_name}")
    dt_a = _jittor_dtype_name(a.dtype)
    dt_b = _jittor_dtype_name(b.dtype)
    if dt_a != dt_b:
        na = _ISCLOSE_SCALAR_NAMES.get(dt_a, dt_a)
        nb = _ISCLOSE_SCALAR_NAMES.get(dt_b, dt_b)
        raise RuntimeError(f"{na} did not match {nb}")
    if a.device != b.device:
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but found at least two devices, {a.device} and {b.device}!"
        )
    owner = compatibility_owner(jt)
    dev = a.device
    with device_scope_like(a, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        if dt_a == "bool":
            return a == b
        if dt_a in ("uint8", "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64"):
            af = a.cast("float64")
            bf = b.cast("float64")
            return jt.abs(af - bf) <= (atol + rtol * jt.abs(bf))
        finite = jt.isfinite(a) & jt.isfinite(b)
        close_finite = jt.abs(a - b) <= (atol + rtol * jt.abs(b))
        out = jt.ternary(finite, close_finite, a == b)
        if equal_nan:
            out = out | (jt.isnan(a) & jt.isnan(b))
        return out


def isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    """Return an elementwise tensor indicating whether values are close."""
    from . import (
        _isclose_impl,
    )
    return _isclose_impl(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


def _allclose_impl(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    from . import (
        _isclose_impl,
    )
    if getattr(a, "_is_meta", False) or getattr(b, "_is_meta", False):
        from ...wrapper_subclass import dispatch_torch_dispatch
        handled, result = dispatch_torch_dispatch("allclose", (a, b, rtol, atol, equal_nan))
        if handled:
            return result
    return bool(_isclose_impl(
        a, b, rtol=rtol, atol=atol, equal_nan=equal_nan, _op_name="allclose"
    ).all().item())


def allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    """Return a Python bool indicating whether all values are close."""
    from . import (
        _allclose_impl,
    )
    return _allclose_impl(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


def _diff_impl(x, n=1, dim=-1, prepend=None, append=None):
    from . import (
        _diff,
    )
    return _diff(x, n=n, dim=dim, prepend=prepend, append=append)


def diff(x, n=1, dim=-1, prepend=None, append=None):
    """Compute consecutive differences along a tensor dimension."""
    from . import (
        _diff_impl,
    )
    return _diff_impl(x, n=n, dim=dim, prepend=prepend, append=append)


_SQUARE_UNSET = object()


def square(input=_SQUARE_UNSET, *, out=None, **kwargs):
    """Return the elementwise square of a tensor, with optional ``out=``."""
    if "x" in kwargs:
        if input is not _SQUARE_UNSET:
            raise TypeError("square() got multiple values for argument 'input'")
        input = kwargs.pop("x")
    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(f"square() got an unexpected keyword argument {unexpected!r}")
    if input is _SQUARE_UNSET:
        raise TypeError("square() missing 1 required positional argument: 'input'")
    handled, res = maybe_dispatch_unary_tf(square, input, out=out, op_name="square")
    if handled:
        return res
    if not isinstance(input, jt.Var):
        raise TypeError(f"square(): argument 'input' must be Tensor, not {type(input).__name__}")
    if out is not None:
        from ..core import _check_elementwise_overlap, _check_out_autograd
        if not isinstance(out, jt.Var):
            raise TypeError(f"square(): argument 'out' must be Tensor, not {type(out).__name__}")
        _check_out_autograd("pow", out, inputs=(input,))
        _check_elementwise_overlap(out, input, "square")
    res = None
    if var_dtype_name(input) == "bool":
        x = input.cast("int64")
        res = x * x
    else:
        if not getattr(input, "_is_meta", False):
            res = _BACKEND_UNARY_EXT(input, 51, 0.0, 0.0, 0)
        if res is None:
            res = input * input
    if out is not None:
        from ..core import _write_tensor_out
        return _write_tensor_out(out, res, "pow", inputs=(input,))
    return res


def _integer_result(dtype):
    """Whether a result of ``dtype`` is an integral one."""
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    return _jittor_dtype_name(dtype).startswith(("int", "uint"))


def div(input, other, *, rounding_mode=None, out=None):
    """``torch.div``, including its one Torch-only keyword, ``rounding_mode``.

    The three modes are three different operations rather than three spellings
    of one: ``None`` is true division, ``"floor"`` is :func:`jt.floor_divide`,
    and ``"trunc"`` rounds **toward zero** -- which jittor has no primitive for,
    and which differs from ``"floor"`` exactly when the quotient is negative and
    inexact (``trunc(-7/3) = -2``, ``floor(-7/3) = -3``).

    Values and output dtypes measured against real torch 2.13 on CPU, over
    ``7,-7`` divided by ``3,3,-3,-3``:

        int32    None   -> float32  2.33, -2.33, -2.33,  2.33
        int32    trunc  -> int32    2,    -2,    -2,     2
        int32    floor  -> int32    2,    -3,    -3,     2
        float32  trunc  -> float32  2.0,  -2.0,  -2.0,   2.0
        float32  floor  -> float32  2.0,  -3.0,  -3.0,   2.0

    An integral pair therefore gives an integral result under either rounded
    mode and true division gives a float, which is what ``jt.floor_divide`` and
    ``jt.div`` already do. ``"trunc"`` on integers is computed in integer
    arithmetic (floor, corrected by one where the remainder is non-zero and the
    signs differ) so it stays exact past the float32 mantissa; on floats it is
    the quotient rounded toward zero.

    An optional ``out`` receives the result after rounding and is returned.
    """
    result = _div_result(input, other, rounding_mode)
    if out is not None:
        from ..core import _write_tensor_out
        return _write_tensor_out(out, result, "div", inputs=(input, other))
    return result


def _div_result(input, other, rounding_mode):
    from . import _native_div, jt
    from ..core import _has_wide_unsigned_operand, result_type
    from ...frontend import check_meta_binary_devices as _check_meta_binary_devices

    _check_meta_binary_devices(input, other)
    if rounding_mode not in (None, "trunc", "floor"):
        raise RuntimeError(
            "div expected rounding_mode to be one of None, 'trunc', or 'floor' "
            "but found %r" % (rounding_mode,))
    if _has_wide_unsigned_operand(input, other):
        if rounding_mode is None:
            return input / other
        promoted = result_type(input, other)
        if input.dtype != promoted:
            input = input.cast(promoted)
        if other.dtype != promoted:
            other = other.cast(promoted)
    if rounding_mode is None:
        return input / other
    floored = jt.floor_divide(input, other)
    if rounding_mode == "floor":
        return floored
    if _integer_result(floored.dtype):
        # `%` follows the floor convention, so a zero remainder is exactly
        # "divisible", and the quotient needs correcting only when the two
        # operands have opposite signs.
        remainder = input % other
        opposite_signs = (input < 0) != (other < 0)
        return floored + (remainder != 0) * opposite_signs
    quotient = _native_div(input, other)
    return jt.ternary(quotient < 0, jt.ceil(quotient), jt.floor(quotient))


#: ``torch.divide`` is documented as an alias of ``torch.div`` and accepts the
#: same ``rounding_mode``; published as the same object so the two spellings
#: cannot drift apart.
divide = div


def true_divide(dividend, divisor, *, out=None):
    """``torch.true_divide``: alias for true division with optional ``out=``."""
    return div(dividend, divisor, out=out)


# Cody (1969) Chebyshev rational approximations for erfcx(x) = exp(x^2) * erfc(x)
_ERFCX_C = (
    5.64188496988670089e-1,
    8.88314979438837594e0,
    6.61191906371416295e1,
    2.98635138197400131e2,
    8.81952221241769090e2,
    1.71204761263407058e3,
    2.05107837782607147e3,
    1.23033935479799725e3,
    2.15311535474403846e-8,
)
_ERFCX_D = (
    1.57449261107098347e1,
    1.17693950891312499e2,
    5.37181101862009858e2,
    1.62138957456669019e3,
    3.29079923573345963e3,
    4.36261909014324716e3,
    3.43936767414372164e3,
    1.23033935480374942e3,
)
_ERFCX_P = (
    3.05326634961232344e-1,
    3.60344899949804439e-1,
    1.25781726111229246e-1,
    1.60837851487422766e-2,
    6.58749161529837803e-4,
    1.63153871373020978e-2,
)
_ERFCX_Q = (
    2.56852019228982242e0,
    1.87295284992346047e0,
    5.27905102951428412e-1,
    6.05183413124413191e-2,
    2.33520497626869185e-3,
)


def _promote_special_real(input, op_name):
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...context import get_install_context
    from ...types import _dtype_to_str

    name = dtype_name(input.dtype)
    if name.startswith("complex"):
        raise RuntimeError(f"{op_name} is not implemented for complex tensors")
    if name == "bool" or name.startswith(("int", "uint")):
        default = get_install_context(jt).target_namespace.get_default_dtype()
        name = _dtype_to_str(default)
    compute = "float64" if name == "float64" else "float32"
    return input.cast(compute), name, compute


def _erfcx_nonneg(a):
    """Differentiable high-precision erfcx(a) for a >= 0 on CPU and CUDA."""
    import math
    from . import jt

    # Region 1: 0 <= a <= 0.46875
    is_lo = a <= 0.46875
    a_lo = jt.where(is_lo, a, 0.46875)
    r_lo = jt.exp(a_lo * a_lo) * (1.0 - jt.erf(a_lo))

    # Region 2: 0.46875 < a <= 4.0
    is_le4 = a <= 4.0
    a_mid = jt.where((~is_lo) & is_le4, a, 1.0)
    xnum = _ERFCX_C[8] * a_mid
    xden = a_mid
    for i in range(7):
        xnum = (xnum + _ERFCX_C[i]) * a_mid
        xden = (xden + _ERFCX_D[i]) * a_mid
    r_mid = (xnum + _ERFCX_C[7]) / (xden + _ERFCX_D[7])

    # Region 3: a > 4.0 (also carries NaN so both value and gradient stay NaN)
    a_hi = jt.where(is_le4, 4.0, a)
    y = 1.0 / (a_hi * a_hi)
    pnum = _ERFCX_P[5] * y
    pden = y
    for i in range(4):
        pnum = (pnum + _ERFCX_P[i]) * y
        pden = (pden + _ERFCX_Q[i]) * y
    r_hi = (1.0 / math.sqrt(math.pi) - y * (pnum + _ERFCX_P[4]) / (pden + _ERFCX_Q[4])) / a_hi

    return jt.where(is_lo, r_lo, jt.where(is_le4, r_mid, r_hi))


def _finalize_special(result, out_dtype, compute_dtype, out, op_name=None, inputs=()):
    if compute_dtype != out_dtype:
        result = result.cast(out_dtype)
    if out is not None:
        if op_name is not None:
            from ..core import _write_tensor_out
            return _write_tensor_out(out, result, op_name, inputs=inputs)
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        return out.copy_(result)
    return result


def erfcx(input, *, out=None):
    """Scaled complementary error function ``exp(x^2) * erfc(x)``."""
    from . import jt
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("special_erfcx", out, inputs=(input,))

    x, out_dtype, compute = _promote_special_real(input, "erfcx")
    is_nonneg = x >= 0.0
    a = jt.where(is_nonneg, x, -x)
    pos = _erfcx_nonneg(a)
    x_neg = jt.where(is_nonneg, 0.0, x)
    neg_val = 2.0 * jt.exp(x_neg * x_neg) - pos
    result = jt.where(is_nonneg, pos, neg_val)
    return _finalize_special(result, out_dtype, compute, out, "special_erfcx", (input,))


_NEG_TWO_OVER_SQRT_PI = -2.0 / math.sqrt(math.pi)


def _erfc_eval(x):
    is_le = x <= 0.5
    x_le = jt.where(is_le, x, 0.5)
    r_le = 1.0 - jt.erf(x_le)
    x_gt = jt.where(is_le, 0.5, x)
    r_gt = jt.exp(-(x_gt * x_gt)) * _erfcx_nonneg(x_gt)
    return jt.where(is_le, r_le, r_gt)


class _ErfcFn(jt.Function):
    """Differentiable complementary error function preserving ``ErfcBackward0``."""

    def execute(self, x):
        from jittor._core.var import device_scope_like

        self.x = x
        with device_scope_like(x, prefer_reference=True):
            return _erfc_eval(x)

    def grad(self, dout):
        from jittor._core.var import device_scope_like

        x = self.x
        with device_scope_like(x, prefer_reference=True):
            return dout * (_NEG_TWO_OVER_SQRT_PI * jt.exp(-(x * x)))


def erfc(input, *, out=None):
    """Complementary error function ``1 - erf(x)`` without tail cancellation."""
    handled, res = maybe_dispatch_unary_tf(erfc, input, out=out, op_name="erfc")
    if handled:
        return res
    from . import jt
    from jittor._core.var import device_scope_like
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("erfc", out, inputs=(input,))

    if getattr(input, "_is_meta", False):
        x, out_dtype, compute = _promote_special_real(input, "erfc")
        result = jt.abs(x)
        if not input.requires_grad and result.requires_grad:
            result = result.detach()
        return _finalize_special(result, out_dtype, compute, out, "erfc", (input,))

    with device_scope_like(input, prefer_reference=True):
        x, out_dtype, compute = _promote_special_real(input, "erfc")
        if x.requires_grad and not jt.flags.no_grad:
            result = _ErfcFn.apply(x)
        else:
            with jt.no_grad():
                result = _erfc_eval(x)
    return _finalize_special(result, out_dtype, compute, out, "erfc", (input,))


def log_ndtr(input, *, out=None):
    """Log of the standard normal CDF ``log(Phi(x))``, accurate on all reals."""
    handled, res = maybe_dispatch_unary_tf(log_ndtr, input, out=out, op_name=None)
    if handled:
        return res
    import math
    from . import jt
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("special_log_ndtr", out, inputs=(input,))

    x, out_dtype, compute = _promote_special_real(input, "log_ndtr")
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    is_nonneg = x >= 0.0

    # x >= 0: log1p(-0.5 * erfc(x / sqrt(2))) avoids catastrophic cancellation near 1
    x_pos = jt.where(is_nonneg, x, 0.0)
    t_pos = x_pos * inv_sqrt2
    t_le = t_pos <= 0.5
    t_pos_le = jt.where(t_le, t_pos, 0.5)
    t_pos_gt = jt.where(t_le, 0.5, t_pos)
    erfc_pos = jt.where(
        t_le,
        1.0 - jt.erf(t_pos_le),
        jt.exp(-(t_pos_gt * t_pos_gt)) * _erfcx_nonneg(t_pos_gt),
    )
    r_pos = jt.ops.log1p(-0.5 * erfc_pos)

    # x < 0 (and NaN): -(t^2) + log(0.5 * erfcx(t)) with t = -x / sqrt(2) > 0, never underflows
    x_neg = jt.where(is_nonneg, 0.0, x)
    t_neg = -x_neg * inv_sqrt2
    r_neg = -(t_neg * t_neg) + jt.log(0.5 * _erfcx_nonneg(t_neg))

    result = jt.where(is_nonneg, r_pos, r_neg)
    return _finalize_special(result, out_dtype, compute, out, "special_log_ndtr", (input,))


def _tensor_div(self, other, *, rounding_mode=None):
    """``Tensor.div`` -- the method spelling of the same operation.

    Torch's method form takes the same ``rounding_mode`` as the function form
    (measured against real torch 2.13: ``x.div(y, rounding_mode="trunc")`` gives
    the values *and* the dtype of ``torch.div(x, y, rounding_mode="trunc")``),
    so it has to reach this adapter instead of the native binary op that jittor
    generates from the ``div`` op name. ``div_``/``divide_`` keep the native path,
    and ``true_divide`` takes no ``rounding_mode`` in torch either.
    """
    return div(self, other, rounding_mode=rounding_mode)


def _round_decimals_raw(input, dec, name):
    from . import jt
    if dec > 0:
        scale = float(10 ** dec)
        if name.startswith(("int", "uint", "bool")):
            return input.clone()
        return jt.ops.round(input * scale) / scale
    scale = float(10 ** (-dec))
    if name.startswith(("int", "uint")):
        return (jt.ops.round(input.cast("float64") / scale) * scale).cast(name)
    return jt.ops.round(input / scale) * scale


class _RoundDecimals(jt.Function):
    """Differentiable ``torch.round(..., decimals!=0)`` preserving ``RoundBackward1``."""

    def __init__(self, dec, dtype_name_str):
        self._dec = dec
        self._dtype_name = dtype_name_str

    def execute(self, x):
        with jt.no_grad():
            res = _round_decimals_raw(x, self._dec, self._dtype_name)
        out = res.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        from ..core import _zero_grad_like
        return _zero_grad_like(grad_out)


def round(input, *, decimals=0, out=None):
    """``torch.round`` supporting ``decimals`` and ``out=`` on CPU and CUDA."""
    handled, res = maybe_dispatch_unary_tf(
        round, input, out=out,
        extra_kwargs={"decimals": decimals} if decimals != 0 else None,
        op_name="round",
    )
    if handled:
        return res
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("round", out, inputs=(input,))
    from . import jt
    from jittor._core.dtypes import dtype_name

    dec = int(decimals)
    name = dtype_name(input.dtype)
    if dec == 0:
        result = jt.ops.round(input)
    elif not jt.flags.no_grad and isinstance(input, jt.Var) and input.requires_grad:
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        with tensor_frontend(compatibility_owner(jt).Var, like=input, default_placement=False):
            result = _RoundDecimals(dec, name)(input)
        result.__dict__["_torch_released_grad_fn_name"] = (int(result.id), "fn:_RoundDecimals")
    else:
        result = _round_decimals_raw(input, dec, name)
    if out is not None:
        return _write_tensor_out(out, result, "round", inputs=(input,))
    return result


def _tensor_round(self, *, decimals=0):
    return round(self, decimals=decimals)


def isreal(input):
    """``torch.isreal`` / ``Tensor.isreal``: elementwise bool indicating real values."""
    handled, res = maybe_dispatch_unary_tf(isreal, input, op_name="isreal")
    if handled:
        return res
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=input):
        if dtype_name(input.dtype).startswith("complex"):
            return input.imag == 0
        return jt.ones(tuple(input.shape), dtype="bool")


def conj_physical(input, *, out=None):
    """``torch.conj_physical``: physical elementwise complex conjugate (copy for real)."""
    handled, res = maybe_dispatch_unary_tf(conj_physical, input, out=out, op_name="conj_physical")
    if handled:
        return res
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)

    def _compute():
        with tensor_frontend(target.Var, like=input):
            if dtype_name(input.dtype).startswith("complex"):
                return input.conj().clone()
            return input.clone()

    if out is not None:
        from ..core import _write_deferred_grad_out
        return _write_deferred_grad_out(
            "conj_physical", out, _compute, inputs=(input,), exact_dtype=False
        )
    return _compute()


def _fminmax_impl(input, other, is_max, *, out=None):
    op_name = "fmax" if is_max else "fmin"
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd(op_name, out, inputs=(input, other))
    from . import jt, _dtype_to_str
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)
    ref = input if isinstance(input, jt.Var) else (other if isinstance(other, jt.Var) else None)
    with tensor_frontend(target.Var, like=ref):
        a = input if isinstance(input, jt.Var) else jt.array(input)
        b = other if isinstance(other, jt.Var) else jt.array(other)
        if not isinstance(input, jt.Var) and a.ndim == 1 and int(a.shape[0]) == 1:
            a = a.reshape(())
        if not isinstance(other, jt.Var) and b.ndim == 1 and int(b.shape[0]) == 1:
            b = b.reshape(())
        promo = target.result_type(a, b)
        p_name = _dtype_to_str(promo)
        if dtype_name(a.dtype) != p_name:
            a = a.cast(p_name)
        if dtype_name(b.dtype) != p_name:
            b = b.cast(p_name)
        shapes = (tuple(int(d) for d in a.shape), tuple(int(d) for d in b.shape))
        out_shape = ()
        for shape in shapes:
            res_dims = []
            for i in range(1, max(len(out_shape), len(shape)) + 1):
                da = out_shape[-i] if i <= len(out_shape) else 1
                db = shape[-i] if i <= len(shape) else 1
                if da == 1:
                    res_dims.append(db)
                elif db == 1 or da == db:
                    res_dims.append(da)
                else:
                    raise RuntimeError(f"fmax/fmin operands could not be broadcast: {shapes}")
            out_shape = tuple(reversed(res_dims))
        is_scalar = (len(out_shape) == 0)
        bshape = (1,) if is_scalar else out_shape
        a_shape = tuple(int(d) for d in a.shape)
        b_shape = tuple(int(d) for d in b.shape)
        aa = a.reshape((1,) * len(bshape)).broadcast(bshape) if a_shape == () else (
            a if a_shape == bshape else a.broadcast(bshape)
        )
        bb = b.reshape((1,) * len(bshape)).broadcast(bshape) if b_shape == () else (
            b if b_shape == bshape else b.broadcast(bshape)
        )
        if p_name.startswith(("float", "bfloat")):
            a_nan = jt.isnan(aa)
            b_nan = jt.isnan(bb)
            cmp = (aa >= bb) if is_max else (aa <= bb)
            pick_a = (a_nan & b_nan) | ((~a_nan) & (b_nan | cmp))
            result = jt.where(pick_a, aa, bb)
        else:
            cmp = (aa >= bb) if is_max else (aa <= bb)
            result = jt.where(cmp, aa, bb)
        if is_scalar and result.ndim != 0:
            result = result.reshape(())
    if out is not None:
        return _write_tensor_out(out, result, op_name, inputs=(input, other))
    return result


def fmax(input, other, *, out=None):
    """Elementwise maximum ignoring NaNs, matching ``torch.fmax``."""
    return _fminmax_impl(input, other, True, out=out)


def fmin(input, other, *, out=None):
    """Elementwise minimum ignoring NaNs, matching ``torch.fmin``."""
    return _fminmax_impl(input, other, False, out=out)
