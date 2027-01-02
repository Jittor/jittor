"""Unified Torch-compatible module-level and Tensor in-place API surface (#19730).

PyTorch 2.11 exposes 74 module-level in-place functions (``torch.<name>_``),
65 matching ``torch.Tensor.<name>_`` methods, and 9 module-only in-place
activation/dropout/embedding helpers. This module maintains the single
data-driven registry and installs both sides consistently on ``torch`` and
``torch.Tensor`` (while keeping the 9 module-only helpers off ``Tensor``),
alongside the 4 canonical out-of-place entries (``torch.fix``, ``Tensor.fix``,
``Tensor.erfc``, ``Tensor.i0``, ``Tensor.logit``).
"""

import math

import numpy as np

import jittor as jt
from jittor._core.dtypes import var_dtype_name
from jittor._core.var import device_scope_like

from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack
from ..._tf_fast import (
    get_plain_arg_types,
    has_non_plain_args,
    maybe_dispatch_unary_tf,
)
from ...context import get_install_context
from ...fidelity import Fidelity, register_api_bindings, register_fidelity
from .method_api import (
    _api_round_,
    _as_strided,
    _dispatch_inplace,
    _inplace_saved_input,
    _inplace_view_input,
    _ip,
    _maybe_overlapping_view,
    _ordered_view_update,
)

# All 74 module-level in-place functions exposed by PyTorch 2.11 on ``torch``.
MODULE_INPLACE_NAMES = (
    "abs_", "acos_", "acosh_", "addmv_", "alpha_dropout_", "arccos_",
    "arccosh_", "arcsin_", "arcsinh_", "arctan_", "arctanh_", "as_strided_",
    "asin_", "asinh_", "atan_", "atanh_", "ceil_", "celu_", "clamp_",
    "clamp_max_", "clamp_min_", "clip_", "conj_physical_", "cos_", "cosh_",
    "deg2rad_", "detach_", "dropout_", "embedding_renorm_", "erf_", "erfc_",
    "exp2_", "exp_", "expm1_", "feature_alpha_dropout_", "feature_dropout_",
    "fill_", "fix_", "floor_", "frac_", "gcd_", "i0_", "index_put_", "lcm_",
    "ldexp_", "log10_", "log1p_", "log2_", "log_", "logit_", "nan_to_num_",
    "neg_", "negative_", "rad2deg_", "reciprocal_", "relu_", "resize_as_",
    "resize_as_sparse_", "round_", "rrelu_", "rsqrt_", "selu_", "sigmoid_",
    "sin_", "sinc_", "sinh_", "sqrt_", "square_", "tan_", "tanh_",
    "threshold_", "trunc_", "xlogy_", "zero_",
)

# The 9 module-only in-place functions that PyTorch 2.11 does NOT expose on Tensor.
MODULE_ONLY_INPLACE_NAMES = frozenset((
    "alpha_dropout_", "celu_", "dropout_", "embedding_renorm_",
    "feature_alpha_dropout_", "feature_dropout_", "rrelu_", "selu_",
    "threshold_",
))

TENSOR_INPLACE_NAMES = tuple(
    name for name in MODULE_INPLACE_NAMES if name not in MODULE_ONLY_INPLACE_NAMES
)

_TORCH_SCALAR_LABELS = {
    "bool": "Bool",
    "uint8": "Byte",
    "int8": "Char",
    "int16": "Short",
    "int32": "Int",
    "int64": "Long",
    "float16": "Half",
    "bfloat16": "BFloat16",
    "float32": "Float",
    "float64": "Double",
    "complex64": "ComplexFloat",
    "complex128": "ComplexDouble",
}

_FLOAT_DTYPES = frozenset(("float16", "bfloat16", "float32", "float64"))
_FLOAT_OR_COMPLEX_DTYPES = frozenset((
    "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
))
_INT_DTYPES = frozenset(("int8", "uint8", "int16", "int32", "int64"))
_ALPHA_DROPOUT_ALPHA = -1.7580993408473766


def _device_key(tensor):
    dev = getattr(tensor, "device", None)
    if dev is None:
        return ("cpu", None)
    dt = getattr(dev, "type", None)
    if dt is None:
        s = str(dev)
        if ":" in s:
            t, idx = s.split(":", 1)
            return (t, int(idx))
        return (s, 0 if s == "cuda" else None)
    idx = getattr(dev, "index", None)
    return (dt, 0 if dt == "cuda" and idx is None else idx)


def _dtype_label(dt_name):
    return _TORCH_SCALAR_LABELS.get(dt_name, dt_name)


def _check_float_inplace_dtype(tensor, op_name):
    dt = var_dtype_name(tensor)
    if dt not in _FLOAT_OR_COMPLEX_DTYPES:
        raise RuntimeError(
            f"result type Float can't be cast to the desired output type {_dtype_label(dt)}"
        )
    return dt


def _broadcast_shape(shape_a, shape_b):
    na, nb = len(shape_a), len(shape_b)
    n = max(na, nb)
    out = []
    for i in range(1, n + 1):
        da = shape_a[-i] if i <= na else 1
        db = shape_b[-i] if i <= nb else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise RuntimeError(
                f"The size of tensor a ({da}) must match the size of tensor b ({db}) "
                f"at non-singleton dimension {n - i}"
            )
    out.reverse()
    return tuple(out)


def _check_inplace_broadcast(dst, other):
    if not isinstance(other, jt.Var):
        return
    dst_shape = tuple(int(d) for d in dst.shape)
    other_shape = tuple(int(d) for d in other.shape)
    bcast = _broadcast_shape(dst_shape, other_shape)
    if bcast != dst_shape:
        raise RuntimeError(
            f"output with shape {list(dst_shape)} doesn't match the broadcast shape {list(bcast)}"
        )


def _maybe_dispatch_aten_inplace(aten_name, args, overload="default", kwargs=None):
    if not (_active_threads and any_torch_dispatch_mode_on_stack()):
        return False, None
    from ..._aten_signatures import SIGNATURES as _ATEN_SIGS

    overloads = _ATEN_SIGS.get(aten_name)
    if overloads is None or overload not in overloads:
        return False, None
    return _dispatch_inplace(aten_name, overload, args, kwargs)


def _make_unary_inplace_method(
    name, op_fn, *, require_float=True, save_input=True,
    aten_name=None, released_grad_fn=None,
):
    dispatch_op = aten_name or name

    def _method(self):
        handled, res = _maybe_dispatch_aten_inplace(dispatch_op, (self,))
        if handled:
            return res
        if _maybe_overlapping_view(self):
            return _ordered_view_update(self, _method)
        if require_float:
            _check_float_inplace_dtype(self, name)
        self._check_inplace_autograd()
        src = _inplace_saved_input(self, self) if save_input else _inplace_view_input(self)
        with device_scope_like(self, prefer_reference=True):
            if not self.requires_grad or jt.flags.no_grad:
                with jt.no_grad():
                    val = op_fn(src)
                    if var_dtype_name(val) != var_dtype_name(self):
                        val = val.cast(self.dtype)
            else:
                val = op_fn(src)
                if var_dtype_name(val) != var_dtype_name(self):
                    val = val.cast(self.dtype)
        out = _ip(self, val)
        if released_grad_fn is not None and not jt.flags.no_grad and out.requires_grad:
            out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), released_grad_fn)
        return out

    _method.__name__ = name
    _method.__doc__ = f"In-place version of :meth:`~Tensor.{name[:-1]}`."
    return _method


def _make_module_unary_inplace(name, raw_method, *, aten_name=None):
    dispatch_op = aten_name or name

    def _fn(input):
        handled, res = maybe_dispatch_unary_tf(_fn, input, op_name=dispatch_op)
        if handled:
            return res
        return raw_method(input)

    _fn.__name__ = name
    _fn.__doc__ = f"In-place version of :func:`torch.{name[:-1]}`."
    return _fn


def _make_module_multiarg_inplace(name, method_name, raw_fallback=None):
    def _fn(*args, **kwargs):
        plain = get_plain_arg_types()
        if has_non_plain_args(args, kwargs, plain):
            from ...wrapper_subclass import dispatch_torch_function
            handled, res = dispatch_torch_function(_fn, args, kwargs)
            if handled:
                return res
        if args:
            if "input" in kwargs:
                raise TypeError(f"{name}() got multiple values for argument 'input'")
            target = args[0]
            rest = args[1:]
        elif "input" in kwargs:
            kwargs = dict(kwargs)
            target = kwargs.pop("input")
            rest = ()
        else:
            raise TypeError(f"{name}() missing 1 required positional argument: 'input'")
        if raw_fallback is not None and isinstance(target, jt.Var):
            return raw_fallback(target, *rest, **kwargs)
        return getattr(target, method_name)(*rest, **kwargs)

    _fn.__name__ = name
    _fn.__doc__ = f"In-place version of :func:`torch.{name[:-1]}`."
    return _fn


def _make_module_only_inplace(name, impl):
    def _fn(*args, **kwargs):
        plain = get_plain_arg_types()
        if has_non_plain_args(args, kwargs, plain):
            from ...wrapper_subclass import dispatch_torch_function
            handled, res = dispatch_torch_function(_fn, args, kwargs)
            if handled:
                return res
        return impl(*args, **kwargs)

    _fn.__name__ = name
    _fn.__doc__ = f"In-place version of :func:`torch.{name[:-1]}`."
    return _fn


# ---- Specialized Tensor in-place implementations ----


def _tensor_round_(self, *, decimals=0):
    dec = int(decimals)
    if dec == 0:
        return _api_round_(self)
    handled, res = _maybe_dispatch_aten_inplace(
        "round_", (self,), overload="decimals", kwargs={"decimals": dec}
    )
    if handled:
        return res
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, lambda t: _tensor_round_(t, decimals=dec))
    self._check_inplace_autograd()
    from ..numerical.elementwise import round as _torch_round
    src = _inplace_view_input(self)
    if not self.requires_grad or jt.flags.no_grad:
        with jt.no_grad():
            res_val = _torch_round(src, decimals=dec)
    else:
        res_val = _torch_round(src, decimals=dec)
    out = _ip(self, res_val)
    if not jt.flags.no_grad and out.requires_grad:
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "fn:_RoundDecimals")
    return out


def _tensor_logit_(self, eps=None):
    handled, res = _maybe_dispatch_aten_inplace("logit_", (self, eps))
    if handled:
        return res
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, lambda t: _tensor_logit_(t, eps=eps))
    _check_float_inplace_dtype(self, "logit_")
    self._check_inplace_autograd()
    from ..numerical.elementwise import logit as _torch_logit
    src = _inplace_saved_input(self, self)
    if not self.requires_grad or jt.flags.no_grad:
        with jt.no_grad():
            val = _torch_logit(src, eps=eps)
            if var_dtype_name(val) != var_dtype_name(self):
                val = val.cast(self.dtype)
    else:
        val = _torch_logit(src, eps=eps)
        if var_dtype_name(val) != var_dtype_name(self):
            val = val.cast(self.dtype)
    return _ip(self, val)


def _tensor_nan_to_num_(self, nan=0.0, posinf=None, neginf=None):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(
            self, lambda t: _tensor_nan_to_num_(t, nan=nan, posinf=posinf, neginf=neginf)
        )
    self._check_inplace_autograd()
    src = _inplace_saved_input(self, self)
    if not self.requires_grad or jt.flags.no_grad:
        with jt.no_grad():
            res = src.nan_to_num(nan=nan, posinf=posinf, neginf=neginf)
            if var_dtype_name(res) != var_dtype_name(self):
                res = res.cast(self.dtype)
    else:
        res = src.nan_to_num(nan=nan, posinf=posinf, neginf=neginf)
        if var_dtype_name(res) != var_dtype_name(self):
            res = res.cast(self.dtype)
    return _ip(self, res)


def _tensor_conj_physical_(self):
    handled, res = _maybe_dispatch_aten_inplace("conj_physical_", (self,))
    if handled:
        return res
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _tensor_conj_physical_)
    self._check_inplace_autograd()
    from ..numerical.elementwise import conj_physical as _torch_conj_physical
    src = _inplace_view_input(self)
    if not self.requires_grad or jt.flags.no_grad:
        with jt.no_grad():
            val = _torch_conj_physical(src)
    else:
        val = _torch_conj_physical(src)
    return _ip(self, val)


def _tensor_xlogy_(self, other):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _tensor_xlogy_, other)
    dt = var_dtype_name(self)
    dev_type = getattr(getattr(self, "device", None), "type", "cpu") or "cpu"
    if dt in ("complex64", "complex128"):
        raise NotImplementedError(
            f'"xlogy_{dev_type}" not implemented for {_dtype_label(dt)!r}'
        )
    if dt not in _FLOAT_DTYPES:
        raise RuntimeError(
            f"result type Float can't be cast to the desired output type {_dtype_label(dt)}"
        )
    if isinstance(other, jt.Var):
        odt = var_dtype_name(other)
        if odt in ("complex64", "complex128"):
            raise RuntimeError(
                f"result type {_dtype_label(odt)} can't be cast to the desired output type {_dtype_label(dt)}"
            )
    elif isinstance(other, (complex, np.complexfloating)):
        raise RuntimeError(  # noqa: TRY004
            f"result type ComplexFloat can't be cast to the desired output type {_dtype_label(dt)}"
        )
    _check_inplace_broadcast(self, other)
    self._check_inplace_autograd()
    from ..numerical.elementwise import xlogy as _torch_xlogy
    src = _inplace_saved_input(self, self)
    needs_grad = (
        not jt.flags.no_grad
        and (self.requires_grad or (isinstance(other, jt.Var) and other.requires_grad))
    )
    with device_scope_like(self, prefer_reference=True):
        if needs_grad:
            val = _torch_xlogy(src, other)
            if var_dtype_name(val) != dt:
                val = val.cast(self.dtype)
        else:
            with jt.no_grad():
                val = _torch_xlogy(src, other)
                if var_dtype_name(val) != dt:
                    val = val.cast(self.dtype)
    return _ip(self, val)


def _tensor_addmv_(self, mat, vec, *, beta=1, alpha=1):
    if _maybe_overlapping_view(self):
        return _ordered_view_update(
            self, lambda t: _tensor_addmv_(t, mat, vec, beta=beta, alpha=alpha)
        )
    if self.ndim != 1:
        raise RuntimeError(f"addmv_: self must be a 1-D vector, got {self.ndim}-D tensor")
    if mat.ndim != 2:
        raise RuntimeError(f"addmv_: mat must be a 2-D matrix, got {mat.ndim}-D tensor")
    if vec.ndim != 1:
        raise RuntimeError(f"addmv_: vec must be a 1-D vector, got {vec.ndim}-D tensor")
    if int(mat.shape[0]) != int(self.shape[0]) or int(mat.shape[1]) != int(vec.shape[0]):
        raise RuntimeError(
            f"addmv_: shape mismatch for self {tuple(self.shape)}, "
            f"mat {tuple(mat.shape)}, vec {tuple(vec.shape)}"
        )
    self._check_inplace_autograd()
    from ..numerical.linalg import mv as _torch_mv
    src = _inplace_saved_input(self, self)
    needs_grad = (
        not jt.flags.no_grad
        and (self.requires_grad or mat.requires_grad or vec.requires_grad)
    )
    with device_scope_like(self, prefer_reference=True):
        def _eval_addmv():
            if beta == 0 and alpha == 0:
                res = jt.zeros_like(src)
            elif beta == 0:
                mv_res = _torch_mv(mat, vec)
                res = mv_res if alpha == 1 else mv_res * alpha
            elif alpha == 0:
                res = src if beta == 1 else src * beta
            else:
                mv_res = _torch_mv(mat, vec)
                if alpha != 1:
                    mv_res = mv_res * alpha
                res = (src + mv_res) if beta == 1 else (src * beta + mv_res)
            if var_dtype_name(res) != var_dtype_name(self):
                res = res.cast(self.dtype)
            return res

        if needs_grad:
            res = _eval_addmv()
        else:
            with jt.no_grad():
                res = _eval_addmv()
    return _ip(self, res)


def _tensor_as_strided_(self, size, stride, storage_offset=None):
    view = _as_strided(self, size, stride, storage_offset)
    meta_layout = view.__dict__.get("_jittor_torch_meta_layout")
    is_0d = bool(getattr(view, "_torch_0d", False))
    self._apply_inplace_view(view)
    if meta_layout is not None:
        self.__dict__["_jittor_torch_meta_layout"] = meta_layout
    else:
        self.__dict__.pop("_jittor_torch_meta_layout", None)
    if is_0d:
        self._torch_0d = True
    else:
        self.__dict__.pop("_torch_0d", None)
    return self


def _integer_binary_inplace(self, other, op_name, np_fn):
    if not isinstance(other, jt.Var):
        raise TypeError(
            f"{op_name}_(): argument 'other' (position 1) must be Tensor, not {type(other).__name__}"
        )
    dt = var_dtype_name(self)
    odt = var_dtype_name(other)
    dev_type = getattr(getattr(self, "device", None), "type", "cpu") or "cpu"
    if dt not in _INT_DTYPES:
        raise NotImplementedError(f'"{op_name}_{dev_type}" not implemented for {_dtype_label(dt)!r}')
    if odt not in _INT_DTYPES:
        raise NotImplementedError(
            f'"{op_name}_{dev_type}" not implemented for {_dtype_label(odt)!r}'
        )
    if _device_key(self) != _device_key(other):
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but got other is on {other.device}, "
            f"different from other tensors on {self.device}"
        )
    _check_inplace_broadcast(self, other)
    if getattr(self, "_is_meta", False):
        self._check_inplace_autograd()
        return self
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, lambda t: _integer_binary_inplace(t, other, op_name, np_fn))
    self._check_inplace_autograd()
    a_np = np.asarray(self.detach().cpu().numpy(), dtype=np.int64)
    other_np = np.asarray(other.detach().cpu().numpy(), dtype=np.int64)
    out_np = np_fn(a_np, other_np)
    with device_scope_like(self, prefer_reference=True), jt.no_grad():
        res = jt.array(out_np).cast(dt)
    return _ip(self, res)


def _tensor_gcd_(self, other):
    return _integer_binary_inplace(self, other, "gcd", np.gcd)


def _tensor_lcm_(self, other):
    return _integer_binary_inplace(self, other, "lcm", np.lcm)


def _ldexp_scale_real(src, exp_v, exp2_fn, step, n_steps):
    rem = exp_v
    acc = src
    for _ in range(n_steps):
        chunk = jt.clamp(rem, -step, step)
        rem = rem - chunk
        acc = acc * exp2_fn(chunk)
    return jt.where(jt.isnan(exp_v), exp_v, acc)


def _tensor_ldexp_(self, other):
    if not isinstance(other, jt.Var):
        raise TypeError(
            f"ldexp_(): argument 'other' (position 1) must be Tensor, not {type(other).__name__}"
        )
    dt = var_dtype_name(self)
    odt = var_dtype_name(other)
    dev_type = getattr(getattr(self, "device", None), "type", "cpu") or "cpu"
    if odt == "bool":
        raise NotImplementedError(f'"ldexp_{dev_type}_exp" not implemented for \'Bool\'')
    if dt not in _FLOAT_OR_COMPLEX_DTYPES:
        raise RuntimeError(f"ldexp can't be cast to the desired output type {_dtype_label(dt)}")
    is_complex = dt in ("complex64", "complex128")
    other_complex = odt in ("complex64", "complex128")
    if not is_complex and other_complex:
        raise RuntimeError(
            f"result type {_dtype_label(odt)} can't be cast to the desired output type {_dtype_label(dt)}"
        )
    if _device_key(self) != _device_key(other):
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but found at least two devices, "
            f"{self.device} and {other.device}!"
        )
    _check_inplace_broadcast(self, other)
    if getattr(self, "_is_meta", False):
        self._check_inplace_autograd()
        return self
    if _maybe_overlapping_view(self):
        return _ordered_view_update(self, _tensor_ldexp_, other)
    self._check_inplace_autograd()
    from ..core import exp2 as _torch_exp2
    src = _inplace_saved_input(self, self)
    needs_grad = not jt.flags.no_grad and (self.requires_grad or other.requires_grad)

    def _eval_ldexp():
        if is_complex:
            real_dt = "float32" if dt == "complex64" else "float64"
            step = 64.0 if real_dt == "float32" else 512.0
            if other_complex:
                exp_re = other.real if var_dtype_name(other.real) == real_dt else other.real.cast(real_dt)
                exp_im = other.imag if var_dtype_name(other.imag) == real_dt else other.imag.cast(real_dt)
                re_s = _ldexp_scale_real(src.real, exp_re, _torch_exp2, step, 5)
                im_s = _ldexp_scale_real(src.imag, exp_re, _torch_exp2, step, 5)
                ang = exp_im * math.log(2.0)
                c, s = jt.cos(ang), jt.sin(ang)
                re_out = re_s * c - im_s * s
                im_out = re_s * s + im_s * c
            else:
                exp_v = other if odt == real_dt else other.cast(real_dt)
                re_out = _ldexp_scale_real(src.real, exp_v, _torch_exp2, step, 5)
                im_out = _ldexp_scale_real(src.imag, exp_v, _torch_exp2, step, 5)
            return jt.nn.view_as_complex(jt.stack([re_out, im_out], dim=-1))
        compute_dt = "float32" if dt in ("float16", "bfloat16") else dt
        step = 64.0 if compute_dt == "float32" else 512.0
        src_c = src if dt == compute_dt else src.cast(compute_dt)
        exp_v = other if odt == compute_dt else other.cast(compute_dt)
        val = _ldexp_scale_real(src_c, exp_v, _torch_exp2, step, 5)
        return val if var_dtype_name(val) == dt else val.cast(dt)

    with device_scope_like(self, prefer_reference=True):
        if needs_grad:
            val = _eval_ldexp()
        else:
            with jt.no_grad():
                val = _eval_ldexp()
    return _ip(self, val)


def _tensor_resize_as_sparse_(self, the_template):
    dev = getattr(getattr(self, "device", None), "type", "cpu") or "cpu"
    backend = "CUDA" if dev == "cuda" else dev.upper()
    raise NotImplementedError(
        f"Could not run 'aten::resize_as_sparse_' with arguments from the '{backend}' backend."
    )


# ---- Module-only in-place implementations ----


def _dropout_inplace(input, p, train):
    F = get_install_context(jt).target_namespace.nn.functional
    return F.dropout(input, p=p, training=bool(train), inplace=True)


def _alpha_dropout_inplace(input, p, train):
    from ..nn.extra_api import _alpha_dropout_fn
    return _alpha_dropout_fn(input, p=p, training=bool(train), inplace=True)


def _feature_dropout_common(input, p, train, *, alpha=False):
    from ..nn.extra_api import _check_dropout_input, _dropout_probability
    from ..nn.functional import _inplace_view_src

    p_val = _dropout_probability(p)
    if not isinstance(train, bool):
        raise TypeError(
            f"feature_dropout_(): argument 'train' (position 3) must be bool, not {type(train).__name__}"
        )
    if not _check_dropout_input(input, p_val, train, True):
        return input
    if input.ndim < 2:
        raise RuntimeError("Feature dropout requires at least 2 dimensions in the input")
    target = get_install_context(jt).target_namespace
    dt = var_dtype_name(input)
    src = _inplace_view_src(input, True)
    mask_shape = tuple(int(d) for d in input.shape[:2]) + (1,) * (input.ndim - 2)
    with device_scope_like(input, prefer_reference=True):
        if p_val == 1.0:
            out = (src * 0.0).cast(dt)
        elif alpha:
            keep_prob = 1.0 - p_val
            a = math.pow(
                keep_prob + _ALPHA_DROPOUT_ALPHA * _ALPHA_DROPOUT_ALPHA * keep_prob * (1.0 - keep_prob),
                -0.5,
            )
            b = -a * (1.0 - keep_prob) * _ALPHA_DROPOUT_ALPHA
            with jt.no_grad():
                noise = target.rand(mask_shape, dtype=target.float32, device=input.device) < keep_prob
            alpha_v = jt.array(_ALPHA_DROPOUT_ALPHA, dtype=dt)
            out = jt.where(noise, src, alpha_v) * a + b
            if var_dtype_name(out) != dt:
                out = out.cast(dt)
        else:
            with jt.no_grad():
                mask = target.rand(mask_shape, dtype=target.float32, device=input.device) >= p_val
                scale = (mask.cast(dt) * (1.0 / (1.0 - p_val))).cast(dt)
            out = src * scale
            if var_dtype_name(out) != dt:
                out = out.cast(dt)
    return _ip(input, out)


def _feature_dropout_inplace(input, p, train):
    return _feature_dropout_common(input, p, train, alpha=False)


def _feature_alpha_dropout_inplace(input, p, train):
    return _feature_dropout_common(input, p, train, alpha=True)


def _threshold_inplace(input, threshold, value):
    from ..nn.functional import _threshold
    return _threshold(input, threshold, value, inplace=True)


# ---- Canonical out-of-place wrappers (fix, Tensor.erfc, Tensor.i0, Tensor.logit) ----


def fix(input, *, out=None):
    """Alias for :func:`torch.trunc`."""
    handled, res = maybe_dispatch_unary_tf(fix, input, out=out, op_name="fix")
    if handled:
        return res
    from ..core import _check_out_autograd, _trunc_impl, _write_tensor_out
    if out is not None:
        _check_out_autograd("trunc", out, inputs=(input,))
        result = _trunc_impl(input)
        return _write_tensor_out(out, result, "trunc", inputs=(input,))
    return _trunc_impl(input)


def _tensor_fix(self):
    """Alias for :meth:`Tensor.trunc`."""
    from ..core import _trunc_impl
    return _trunc_impl(self)


def _tensor_erfc(self):
    """Complementary error function ``erfc(self)``."""
    from ..numerical.elementwise import erfc as _torch_erfc
    return _torch_erfc(self)


def _tensor_i0(self):
    """Modified Bessel function of the first kind of order 0, ``I_0(self)``."""
    from ..numerical.elementwise import i0 as _torch_i0
    return _torch_i0(self)


def _tensor_logit(self, eps=None):
    """Log odds of ``self``."""
    from ..numerical.elementwise import logit as _torch_logit
    return _torch_logit(self, eps=eps)


def install_inplace_surface(ctx):
    """Install the complete PyTorch 2.11 module/Tensor in-place & canonical out-of-place surface."""
    g = ctx.jittor_module
    Var = ctx.state["Var"]

    from jittor.ops.numerical import deg2rad as _jt_deg2rad
    from jittor.ops.numerical import expm1 as _jt_expm1
    from jittor.ops.numerical import rad2deg as _jt_rad2deg
    from jittor.ops.numerical import sinc as _jt_sinc

    from ..core import exp2 as _core_exp2
    from ..core import log10 as _core_log10
    from ..nn.functional import _celu_, _rrelu_
    from ..numerical.elementwise import erfc as _elem_erfc
    from ..numerical.elementwise import i0 as _elem_i0

    # 1. Canonical out-of-place parity (torch.fix, Tensor.fix/erfc/i0/logit).
    g.fix = fix
    Var.fix = _tensor_fix
    Var.erfc = _tensor_erfc
    Var.i0 = _tensor_i0
    Var.logit = _tensor_logit
    register_fidelity("torch.fix", fix, Fidelity.APPROXIMATE, "Alias of torch.trunc.")
    register_api_bindings(
        Var, "torch.Tensor", ("fix", "erfc", "i0", "logit"), Fidelity.APPROXIMATE,
        "Canonical out-of-place unary Tensor methods matching module-level Torch ops.",
    )

    # 2. Pure unary Tensor in-place methods (data-driven table).
    unary_specs = (
        ("acos_", jt.acos, True, True, "acos_", None),
        ("acosh_", jt.acosh, True, True, "acosh_", None),
        ("asin_", jt.asin, True, True, "asin_", None),
        ("asinh_", jt.asinh, True, True, "asinh_", None),
        ("atan_", jt.atan, True, True, "atan_", None),
        ("atanh_", jt.atanh, True, True, "atanh_", None),
        ("cos_", jt.cos, True, True, "cos_", None),
        ("cosh_", jt.cosh, True, True, "cosh_", None),
        ("sin_", jt.sin, True, True, "sin_", None),
        ("sinh_", jt.sinh, True, True, "sinh_", None),
        ("tan_", jt.tan, True, True, "tan_", None),
        ("deg2rad_", _jt_deg2rad, True, True, "deg2rad_", None),
        ("rad2deg_", _jt_rad2deg, True, True, "rad2deg_", None),
        ("erfc_", _elem_erfc, True, True, "erfc_", "fn:_ErfcFn"),
        ("exp2_", _core_exp2, True, True, "exp2_", None),
        ("expm1_", _jt_expm1, True, True, "expm1_", None),
        ("i0_", _elem_i0, True, True, "i0_", "fn:_I0Fn"),
        ("log10_", _core_log10, True, True, "log10_", None),
        ("sinc_", _jt_sinc, True, True, "sinc_", None),
    )
    raw_tensor_methods = {}
    for name, op_fn, req_float, save_in, aten_name, rel_gfn in unary_specs:
        method = _make_unary_inplace_method(
            name, op_fn, require_float=req_float, save_input=save_in,
            aten_name=aten_name, released_grad_fn=rel_gfn,
        )
        setattr(Var, name, method)
        raw_tensor_methods[name] = method

    # 3. Specialized multi-arg / keyword Tensor in-place methods.
    special_tensor_methods = {
        "addmv_": _tensor_addmv_,
        "as_strided_": _tensor_as_strided_,
        "conj_physical_": _tensor_conj_physical_,
        "gcd_": _tensor_gcd_,
        "lcm_": _tensor_lcm_,
        "ldexp_": _tensor_ldexp_,
        "logit_": _tensor_logit_,
        "nan_to_num_": _tensor_nan_to_num_,
        "resize_as_sparse_": _tensor_resize_as_sparse_,
        "round_": _tensor_round_,
        "xlogy_": _tensor_xlogy_,
    }
    for name, method in special_tensor_methods.items():
        method.__name__ = name
        setattr(Var, name, method)
        raw_tensor_methods[name] = method

    # 4. In-place Tensor aliases (exact canonical targets).
    alias_pairs = (
        ("arccos_", "acos_"),
        ("arccosh_", "acosh_"),
        ("arcsin_", "asin_"),
        ("arcsinh_", "asinh_"),
        ("arctan_", "atan_"),
        ("arctanh_", "atanh_"),
        ("negative_", "neg_"),
        ("fix_", "trunc_"),
    )
    for alias, target_name in alias_pairs:
        target_raw = raw_tensor_methods.get(target_name) or Var.__dict__.get(target_name) or getattr(Var, target_name)
        setattr(Var, alias, target_raw)
        raw_tensor_methods[alias] = target_raw

    # 5. Bind all 65 Tensor-backed in-place functions onto module `torch`.
    # Preserve existing specialized module owners (clamp_, fill_, frac_, index_put_, relu_).
    preserve_module_owners = frozenset(("clamp_", "fill_", "frac_", "index_put_", "relu_"))
    multiarg_module_ops = frozenset((
        "addmv_", "as_strided_", "clamp_max_", "clamp_min_", "clip_", "gcd_",
        "lcm_", "ldexp_", "logit_", "nan_to_num_", "resize_as_",
        "resize_as_sparse_", "round_", "xlogy_",
    ))
    module_bound = []
    for name in TENSOR_INPLACE_NAMES:
        if name in preserve_module_owners and hasattr(g, name):
            continue
        raw_impl = raw_tensor_methods.get(name) or Var.__dict__.get(name) or getattr(Var, name)
        if name in multiarg_module_ops:
            # resize_as_sparse_ must dispatch to _SparseCOO/_SparseCSR method when target is sparse.
            fallback = None if name == "resize_as_sparse_" else raw_impl
            mod_fn = _make_module_multiarg_inplace(name, name, raw_fallback=fallback)
        else:
            mod_fn = _make_module_unary_inplace(name, raw_impl, aten_name=name)
        setattr(g, name, mod_fn)
        module_bound.append(name)

    # 6. Bind the 9 module-only in-place functions on `torch` ONLY (never on `Var`).
    module_only_impls = {
        "alpha_dropout_": _alpha_dropout_inplace,
        "celu_": _celu_,
        "dropout_": _dropout_inplace,
        "feature_alpha_dropout_": _feature_alpha_dropout_inplace,
        "feature_dropout_": _feature_dropout_inplace,
        "rrelu_": _rrelu_,
        "threshold_": _threshold_inplace,
    }
    for name, impl in module_only_impls.items():
        setattr(g, name, _make_module_only_inplace(name, impl))
        module_bound.append(name)

    register_api_bindings(
        Var, "torch.Tensor", tuple(sorted(raw_tensor_methods)), Fidelity.APPROXIMATE,
        "PyTorch 2.11 Tensor in-place operations with autograd, view, and storage preservation.",
    )
    register_api_bindings(
        g, "torch", tuple(sorted(module_bound)), Fidelity.APPROXIMATE,
        "PyTorch 2.11 module-level in-place operations with __torch_function__ and autograd support.",
    )
