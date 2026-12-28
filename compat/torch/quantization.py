"""PyTorch-compatible quantization schemes, observers, and quantized_decomposed ops."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import namedtuple
from functools import partial
from typing import Any, cast

import jittor as jt

from .context import get_install_context
from .fidelity import Fidelity, register_api_bindings


class qscheme:
    """Quantization scheme sentinel matching ``torch.qscheme``."""

    def __init__(self, name: str):
        self._name = str(name)

    def __repr__(self) -> str:
        return "torch." + self._name

    def __reduce__(self):
        return (_resolve_qscheme, (self._name,))


per_tensor_affine = qscheme("per_tensor_affine")
per_tensor_symmetric = qscheme("per_tensor_symmetric")
per_channel_affine = qscheme("per_channel_affine")
per_channel_symmetric = qscheme("per_channel_symmetric")
per_channel_affine_float_qparams = qscheme("per_channel_affine_float_qparams")

QSCHEMES = {
    "per_tensor_affine": per_tensor_affine,
    "per_tensor_symmetric": per_tensor_symmetric,
    "per_channel_affine": per_channel_affine,
    "per_channel_symmetric": per_channel_symmetric,
    "per_channel_affine_float_qparams": per_channel_affine_float_qparams,
}


def _resolve_qscheme(name: str) -> qscheme:
    return QSCHEMES[name]


def _torch_ns():
    return get_install_context(jt).target_namespace


class QConfig(namedtuple("QConfig", ("activation", "weight"))):
    """Factories for activation and weight observers, not shared module instances."""

    __slots__ = ()

    def __new__(cls, activation, weight):
        if isinstance(activation, jt.nn.Module) or isinstance(weight, jt.nn.Module):
            raise ValueError("Expected observer factories instead of observer instances")
        return super().__new__(cls, activation, weight)


class _QuantizerFactory:
    """Bind defaults while computing deferred arguments for each new module."""

    def __init__(self, factory, deferred=None):
        self.p = factory
        self.callable_args = deferred or {}

    def __call__(self, *args, **kwargs):
        for name, make in self.callable_args.items():
            if name not in kwargs:
                kwargs[name] = make()
        return self.p(*args, **kwargs)

    def with_args(self, **kwargs):
        return _QuantizerFactory(partial(self, **kwargs))

    def with_callable_args(self, **kwargs):
        return _QuantizerFactory(self.p, {**self.callable_args, **kwargs})


class _FakeQuantizeMethods(ABC):
    """State and controls for a subclass implementing the quantization rule."""

    def __init__(self):
        super().__init__()
        torch = _torch_ns()
        for name in ("fake_quant_enabled", "observer_enabled"):
            self.register_buffer(name, torch.tensor([1], dtype=torch.uint8))

    @abstractmethod
    def forward(self, x):
        raise NotImplementedError

    @abstractmethod
    def calculate_qparams(self, **kwargs):
        raise NotImplementedError

    def enable_fake_quant(self, enabled=True):
        self.fake_quant_enabled[0] = int(bool(enabled))

    def disable_fake_quant(self):
        self.enable_fake_quant(False)

    def enable_observer(self, enabled=True):
        self.observer_enabled[0] = int(bool(enabled))

    def disable_observer(self):
        self.enable_observer(False)

    @classmethod
    def with_args(cls, **kwargs):
        return _QuantizerFactory(partial(cls, **kwargs))


def bind_quantization_protocols(ctx, namespace):
    """Bind both import paths to the same per-frontend abstract module."""
    module_type = ctx.state["Module"]
    base = ctx.state.get("fake_quantize_base")
    if base is None or not issubclass(base, module_type):
        base = type("FakeQuantizeBase", (_FakeQuantizeMethods, module_type), {
            "__module__": "torch.ao.quantization.fake_quantize",
            "__doc__": _FakeQuantizeMethods.__doc__,
        })
        ctx.state["fake_quantize_base"] = base

    legacy = ctx.registry.ensure("torch.quantization")
    legacy.__path__ = getattr(legacy, "__path__", [])
    ctx.target_namespace.quantization = legacy
    for parent, path in ((namespace, "torch.ao.quantization"), (legacy, "torch.quantization")):
        parent.qconfig = ctx.registry.ensure(path + ".qconfig")
        parent.fake_quantize = ctx.registry.ensure(path + ".fake_quantize")
        parent.QConfig = parent.qconfig.QConfig = QConfig
        parent.FakeQuantizeBase = parent.fake_quantize.FakeQuantizeBase = base


def _dtype_key(dtype) -> str:
    text = str(dtype)
    if text.startswith("torch."):
        text = text[len("torch."):]
    return text


_DTYPE_QBOUNDS = {
    "uint8": (0, 255),
    "quint8": (0, 255),
    "int8": (-128, 127),
    "qint8": (-128, 127),
    "int16": (-32768, 32767),
    "uint16": (0, 65535),
    "int32": (-2147483648, 2147483647),
    "qint32": (-2147483648, 2147483647),
}


def _check_qmin_qmax(quant_min: int, quant_max: int, dtype=None):
    if quant_min >= quant_max:
        raise AssertionError(
            "quant_min must be < quant_max, got quant_min=%s quant_max=%s"
            % (quant_min, quant_max)
        )
    if dtype is not None:
        key = _dtype_key(dtype)
        if key not in _DTYPE_QBOUNDS:
            raise AssertionError("Unsupported quantized dtype: %r" % (dtype,))
        lo, hi = _DTYPE_QBOUNDS[key]
        if quant_min < lo or quant_max > hi:
            raise AssertionError(
                "quant_min=%s, quant_max=%s out of bounds [%s, %s] for dtype %s"
                % (quant_min, quant_max, lo, hi, dtype)
            )


def _check_min_max_valid(min_val, max_val) -> bool:
    if min_val.numel() == 0 or max_val.numel() == 0:
        return False
    return bool(int((min_val <= max_val).all().item()))


def _default_qrange(dtype_name: str, reduce_range: bool):
    if dtype_name in ("uint8", "quint8"):
        return (0, 127) if reduce_range else (0, 255)
    if dtype_name in ("int8", "qint8"):
        return (-64, 63) if reduce_range else (-128, 127)
    if dtype_name == "int16":
        return (-32768, 32767)
    if dtype_name in ("int32", "qint32"):
        return (-2147483648, 2147483647)
    raise ValueError("Unsupported observer dtype: %r" % (dtype_name,))


def _determine_qparams(
    min_val,
    max_val,
    quant_min: int,
    quant_max: int,
    dtype,
    eps,
    has_customized_qrange: bool,
    qscheme_val: qscheme = per_tensor_affine,
    output_float64: bool = False,
):
    torch = _torch_ns()
    if not _check_min_max_valid(min_val, max_val):
        s_dtype = torch.float64 if output_float64 else min_val.dtype
        return (
            torch.tensor([1.0], dtype=s_dtype, device=min_val.device),
            torch.tensor([0], dtype=torch.int64, device=min_val.device),
        )

    min_val_neg = torch.minimum(min_val, torch.zeros_like(min_val))
    max_val_pos = torch.maximum(max_val, torch.zeros_like(max_val))
    device = min_val_neg.device
    eps_t = (
        cast(Any, eps).to(device=device, dtype=min_val_neg.dtype)
        if isinstance(eps, jt.Var)
        else torch.tensor([float(eps)], dtype=min_val_neg.dtype, device=device)
    )
    zero_point = torch.zeros(min_val_neg.shape, dtype=torch.int64, device=device)
    dtype_name = _dtype_key(dtype)

    if qscheme_val in (per_tensor_symmetric, per_channel_symmetric):
        max_abs = torch.maximum(-min_val_neg, max_val_pos)
        scale = (max_abs / (float(quant_max - quant_min) / 2.0)).to(min_val_neg.dtype)
        scale = torch.maximum(scale, eps_t).to(min_val_neg.dtype)
        if dtype_name in ("uint8", "quint8"):
            zp_fill = (quant_min + quant_max) // 2 if has_customized_qrange else 128
            zero_point = torch.full(min_val_neg.shape, zp_fill, dtype=torch.int64, device=device)
        elif dtype_name == "uint16":
            zero_point = torch.full(min_val_neg.shape, 2**15, dtype=torch.int64, device=device)
    elif qscheme_val == per_channel_affine_float_qparams:
        scale = ((max_val - min_val) / float(quant_max - quant_min)).to(min_val_neg.dtype)
        scale = torch.where(scale > eps_t, scale, torch.ones_like(scale))
        zero_point = (-1.0 * min_val / scale).to(min_val_neg.dtype)
    else:
        scale = ((max_val_pos - min_val_neg) / float(quant_max - quant_min)).to(min_val_neg.dtype)
        scale = torch.maximum(scale, eps_t).to(min_val_neg.dtype)
        zero_point = quant_min - torch.round(min_val_neg / scale).to(torch.int64)
        zero_point = torch.clamp(zero_point, quant_min, quant_max)

    if len(scale.shape) == 0:
        scale = scale.reshape(1)
    if len(zero_point.shape) == 0:
        zero_point = zero_point.reshape(1)

    if output_float64:
        return scale.to(torch.float64), zero_point.to(torch.int64)
    return scale, zero_point


class _UniformQuantizationObserverBase(jt.nn.Module):
    """Shared min/max observer state and qparam calculation matching PyTorch AO."""

    _torch_typed_initializer = True

    def __init__(
        self,
        dtype=None,
        qscheme=per_tensor_affine,
        reduce_range: bool = False,
        quant_min=None,
        quant_max=None,
        factory_kwargs=None,
        eps=None,
        is_dynamic: bool = False,
    ):
        super().__init__()
        torch = _torch_ns()
        self.dtype = torch.quint8 if dtype is None else dtype
        self.qscheme = qscheme
        self.reduce_range = bool(reduce_range)
        self.is_dynamic = bool(is_dynamic)
        self.has_customized_qrange = quant_min is not None and quant_max is not None
        default_min, default_max = _default_qrange(_dtype_key(self.dtype), self.reduce_range)
        self.quant_min = default_min if quant_min is None else int(quant_min)
        self.quant_max = default_max if quant_max is None else int(quant_max)
        fk = dict(factory_kwargs) if factory_kwargs else {}
        buf_dtype = fk.get("dtype", torch.float32)
        buf_device = fk.get("device", None)
        eps_val = float(torch.finfo(torch.float32).eps) if eps is None else float(eps)
        self.min_val = torch.empty((0,), dtype=buf_dtype, device=buf_device)
        self.max_val = torch.empty((0,), dtype=buf_dtype, device=buf_device)
        self.eps = torch.tensor([eps_val], dtype=buf_dtype, device=buf_device)
        self._buffer_names = {"min_val", "max_val", "eps"}

    def _calculate_qparams(self, min_val, max_val):
        return _determine_qparams(
            min_val,
            max_val,
            self.quant_min,
            self.quant_max,
            self.dtype,
            self.eps,
            self.has_customized_qrange,
            qscheme_val=self.qscheme,
            output_float64=False,
        )

    def calculate_qparams(self):
        return self._calculate_qparams(self.min_val, self.max_val)

    def reset_min_max_vals(self):
        torch = _torch_ns()
        self.min_val = torch.empty((0,), dtype=self.min_val.dtype, device=self.min_val.device)
        self.max_val = torch.empty((0,), dtype=self.max_val.dtype, device=self.max_val.device)


class MinMaxObserver(_UniformQuantizationObserverBase):
    """Per-tensor min/max observer (``torch.ao.quantization.MinMaxObserver``)."""

    def execute(self, x_orig):
        if x_orig.numel() == 0:
            return x_orig
        torch = _torch_ns()
        x = x_orig.detach().to(self.min_val.dtype)
        min_cur, max_cur = torch.aminmax(x)
        if self.min_val.numel() == 0 or self.max_val.numel() == 0:
            self.min_val = min_cur
            self.max_val = max_cur
        else:
            self.min_val = torch.minimum(min_cur, self.min_val.to(min_cur.device))
            self.max_val = torch.maximum(max_cur, self.max_val.to(max_cur.device))
        return x_orig

    def forward(self, x_orig):
        return self.execute(x_orig)


class PerChannelMinMaxObserver(_UniformQuantizationObserverBase):
    """Per-channel min/max observer (``torch.ao.quantization.PerChannelMinMaxObserver``)."""

    def __init__(
        self,
        ch_axis: int = 0,
        dtype=None,
        qscheme=per_channel_affine,
        reduce_range: bool = False,
        quant_min=None,
        quant_max=None,
        factory_kwargs=None,
        eps=None,
        is_dynamic: bool = False,
    ):
        super().__init__(
            dtype=dtype,
            qscheme=qscheme,
            reduce_range=reduce_range,
            quant_min=quant_min,
            quant_max=quant_max,
            factory_kwargs=factory_kwargs,
            eps=eps,
            is_dynamic=is_dynamic,
        )
        self.ch_axis = int(ch_axis)

    def execute(self, x_orig):
        if x_orig.numel() == 0:
            return x_orig
        torch = _torch_ns()
        x = x_orig.detach()
        ndim = len(x.shape)
        axis = self.ch_axis if self.ch_axis >= 0 else ndim + self.ch_axis
        order = list(range(ndim))
        order[axis], order[0] = 0, axis
        y = x.permute(tuple(order)).to(self.min_val.dtype)
        y = torch.flatten(y, start_dim=1)
        min_cur, max_cur = torch.aminmax(y, dim=1)
        if self.min_val.numel() == 0 or self.max_val.numel() == 0:
            self.min_val = min_cur
            self.max_val = max_cur
        else:
            self.min_val = torch.minimum(min_cur, self.min_val.to(min_cur.device))
            self.max_val = torch.maximum(max_cur, self.max_val.to(max_cur.device))
        return x_orig

    def forward(self, x_orig):
        return self.execute(x_orig)


def _permute_to_axis_zero(x, axis: int):
    ndim = x.dim()
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise AssertionError("Expecting axis to be in [0, %d), got %d" % (ndim, axis))
    order = list(range(ndim))
    order[axis], order[0] = 0, axis
    return x.permute(tuple(order)), order


def _scalar_or_tensor(value, device, dtype):
    if isinstance(value, jt.Var):
        return cast(Any, value).to(device=device, dtype=dtype)
    return value


def quantize_per_tensor(input, scale, zero_point, quant_min, quant_max, dtype):
    torch = _torch_ns()
    if input.dtype in (torch.float16, torch.bfloat16):
        input = input.to(torch.float32)
    if input.dtype != torch.float32:
        raise AssertionError("Expecting input to have dtype torch.float32, got %s" % (input.dtype,))
    _check_qmin_qmax(quant_min, quant_max, dtype)
    scale_v = _scalar_or_tensor(scale, input.device, torch.float32)
    zp_v = _scalar_or_tensor(zero_point, input.device, torch.float32)
    inv_scale = 1.0 / scale_v
    return torch.clamp(torch.round(input * inv_scale) + zp_v, quant_min, quant_max).to(dtype)


def dequantize_per_tensor(input, scale, zero_point, quant_min, quant_max, dtype, *, out_dtype=None):
    torch = _torch_ns()
    if input.dtype != dtype:
        raise AssertionError("Expecting input to have dtype %s, got %s" % (dtype, input.dtype))
    if out_dtype is None:
        out_dtype = torch.float32
    _check_qmin_qmax(quant_min, quant_max, dtype)
    scale_v = _scalar_or_tensor(scale, input.device, out_dtype)
    zp_v = _scalar_or_tensor(zero_point, input.device, out_dtype)
    return (input.to(out_dtype) - zp_v) * scale_v


def quantize_per_channel(input, scales, zero_points, axis, quant_min, quant_max, dtype):
    torch = _torch_ns()
    if input.dtype in (torch.float16, torch.bfloat16):
        input = input.to(torch.float32)
    if input.dtype != torch.float32:
        raise AssertionError("Expecting input to have dtype torch.float32, got %s" % (input.dtype,))
    _check_qmin_qmax(quant_min, quant_max, dtype)
    x, permute_back = _permute_to_axis_zero(input, int(axis))
    new_shape = [1] * x.dim()
    new_shape[0] = int(x.shape[0])
    scales_v = scales.to(device=x.device, dtype=torch.float32).reshape(new_shape)
    zp_v = zero_points.to(device=x.device, dtype=torch.float32).reshape(new_shape)
    res = torch.clamp(torch.round(x * (1.0 / scales_v)) + zp_v, quant_min, quant_max)
    return res.permute(tuple(permute_back)).to(dtype)


def dequantize_per_channel(input, scales, zero_points, axis, quant_min, quant_max, dtype, *, out_dtype=None):
    torch = _torch_ns()
    if input.dtype != dtype:
        raise AssertionError("Expecting input to have dtype %s, got %s" % (dtype, input.dtype))
    if out_dtype is None:
        out_dtype = torch.float32
    _check_qmin_qmax(quant_min, quant_max, dtype)
    x, permute_back = _permute_to_axis_zero(input, int(axis))
    new_shape = [1] * x.dim()
    new_shape[0] = int(x.shape[0])
    scales_v = scales.to(device=x.device, dtype=out_dtype).reshape(new_shape)
    if zero_points is not None:
        zp_v = zero_points.to(device=x.device, dtype=out_dtype).reshape(new_shape)
        res = (x.to(out_dtype) - zp_v) * scales_v
    else:
        res = x.to(out_dtype) * scales_v
    return res.to(out_dtype).permute(tuple(permute_back))


def quantize_per_channel_group(input, scales, zero_points, quant_min, quant_max, dtype, group_size=128):
    torch = _torch_ns()
    if group_size <= 1:
        raise AssertionError("group_size must be > 1")
    if group_size > input.shape[-1] and scales.shape[-1] == 1:
        group_size = input.shape[-1]
    if input.shape[-1] % group_size != 0:
        raise AssertionError("input.shape[-1] must be divisible by group_size")
    if input.dim() != 2:
        raise AssertionError("input must be 2-dimensional")
    to_quant = input.reshape(-1, group_size)
    if int(torch.isnan(to_quant).sum().item()) != 0:
        raise AssertionError("to_quant must not contain NaNs")
    scales_v = scales.to(device=input.device).reshape(-1, 1)
    zp_v = zero_points.to(device=input.device).reshape(-1, 1)
    return (
        torch.clamp(torch.round(to_quant * (1.0 / scales_v) + zp_v), quant_min, quant_max)
        .to(dtype)
        .reshape(input.shape)
    )


def dequantize_per_channel_group(
    w_int8, scales, zero_points, quant_min, quant_max, dtype, group_size=128, output_dtype=None
):
    torch = _torch_ns()
    if output_dtype is None:
        output_dtype = torch.float32
    if group_size <= 1:
        raise AssertionError("group_size must be > 1")
    if group_size > w_int8.shape[-1] and scales.shape[-1] == 1:
        group_size = w_int8.shape[-1]
    if w_int8.shape[-1] % group_size != 0:
        raise AssertionError("w_int8.shape[-1] must be divisible by group_size")
    if w_int8.dim() != 2:
        raise AssertionError("w_int8 must be 2-dimensional")
    w_grouped = w_int8.reshape(-1, group_size)
    scales_v = scales.to(device=w_int8.device).reshape(-1, 1)
    if zero_points is not None:
        zp_v = zero_points.to(device=w_int8.device).reshape(-1, 1)
        w_dq = (w_grouped.to(scales_v.dtype) - zp_v.to(scales_v.dtype)) * scales_v
    else:
        w_dq = w_grouped.to(scales_v.dtype) * scales_v
    return w_dq.reshape(w_int8.shape).to(output_dtype)


def choose_qparams_tensor(input, qmin, qmax, eps, dtype):
    torch = _torch_ns()
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise AssertionError("Expecting float32/16/b16 input, got %s" % (input.dtype,))
    _check_qmin_qmax(qmin, qmax, dtype)
    min_val, max_val = torch.aminmax(input)
    return _determine_qparams(
        min_val,
        max_val,
        int(qmin),
        int(qmax),
        dtype,
        float(eps),
        has_customized_qrange=False,
        qscheme_val=per_tensor_affine,
        output_float64=True,
    )


def choose_qparams_symmetric_tensor(input, qmin, qmax, eps, dtype):
    torch = _torch_ns()
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise AssertionError("Expecting float32/16/b16 input, got %s" % (input.dtype,))
    _check_qmin_qmax(qmin, qmax, dtype)
    min_val, max_val = torch.aminmax(input)
    return _determine_qparams(
        min_val,
        max_val,
        int(qmin),
        int(qmax),
        dtype,
        float(eps),
        has_customized_qrange=False,
        qscheme_val=per_tensor_symmetric,
        output_float64=True,
    )


def choose_qparams_per_token_asymmetric(input, dtype):
    torch = _torch_ns()
    qmin, qmax = -128, 127
    min_val = torch.amin(input, dim=-1, keepdim=True)
    max_val = torch.amax(input, dim=-1, keepdim=True)
    min_val_neg = torch.minimum(min_val, torch.zeros_like(min_val))
    max_val_pos = torch.maximum(max_val, torch.zeros_like(max_val))
    eps = float(torch.finfo(torch.float32).eps)
    scale = (max_val_pos - min_val_neg) / float(qmax - qmin)
    scale = torch.clamp(scale, min=eps)
    descaled_min = min_val_neg / scale
    descaled_max = max_val_pos / scale
    zero_point_from_min_error = qmin + descaled_min
    zero_point_from_max_error = qmax + descaled_max
    zero_point = torch.where(
        zero_point_from_min_error + zero_point_from_max_error > 0,
        qmin - descaled_min,
        qmax - descaled_max,
    )
    zero_point = torch.round(torch.clamp(zero_point, qmin, qmax))
    return scale.to(torch.float64), zero_point.to(torch.int64)


_QUANTIZED_DECOMPOSED_OPS = (
    ("quantize_per_tensor", quantize_per_tensor),
    ("quantize_per_tensor.tensor", quantize_per_tensor),
    ("dequantize_per_tensor", dequantize_per_tensor),
    ("dequantize_per_tensor.tensor", dequantize_per_tensor),
    ("quantize_per_channel", quantize_per_channel),
    ("dequantize_per_channel", dequantize_per_channel),
    ("quantize_per_channel_group", quantize_per_channel_group),
    ("dequantize_per_channel_group", dequantize_per_channel_group),
    ("choose_qparams", choose_qparams_tensor),
    ("choose_qparams.tensor", choose_qparams_tensor),
    ("choose_qparams_symmetric", choose_qparams_symmetric_tensor),
    ("choose_qparams_symmetric.tensor", choose_qparams_symmetric_tensor),
    ("choose_qparams_per_token_asymmetric", choose_qparams_per_token_asymmetric),
)


def install_quantized_decomposed(g, decomposed_mod=None):
    """Register ``torch.ops.quantized_decomposed.*`` and populate ``torch.ao.quantization.fx._decomposed``."""
    ops = getattr(g, "ops", None)
    if ops is not None and hasattr(ops, "get_or_create"):
        for op_name, impl in _QUANTIZED_DECOMPOSED_OPS:
            reg = ops.get_or_create("quantized_decomposed", op_name)
            reg.register_impl("CompositeExplicitAutograd", impl, allow_override=True)
    if decomposed_mod is not None:
        lib_cls = getattr(getattr(g, "library", None), "Library", None)
        decomposed_mod.quantized_decomposed_lib = (
            lib_cls("quantized_decomposed", "FRAGMENT") if lib_cls is not None else None
        )
        for fn_name, fn in (
            ("quantize_per_tensor", quantize_per_tensor),
            ("dequantize_per_tensor", dequantize_per_tensor),
            ("quantize_per_channel", quantize_per_channel),
            ("dequantize_per_channel", dequantize_per_channel),
            ("quantize_per_channel_group", quantize_per_channel_group),
            ("dequantize_per_channel_group", dequantize_per_channel_group),
            ("choose_qparams_tensor", choose_qparams_tensor),
            ("choose_qparams_symmetric_tensor", choose_qparams_symmetric_tensor),
            ("choose_qparams_per_token_asymmetric", choose_qparams_per_token_asymmetric),
        ):
            setattr(decomposed_mod, fn_name, fn)
        register_api_bindings(
            decomposed_mod,
            "torch.ao.quantization.fx._decomposed",
            (
                "quantize_per_tensor",
                "dequantize_per_tensor",
                "quantize_per_channel",
                "dequantize_per_channel",
                "quantize_per_channel_group",
                "dequantize_per_channel_group",
                "choose_qparams_tensor",
                "choose_qparams_symmetric_tensor",
                "choose_qparams_per_token_asymmetric",
            ),
            Fidelity.APPROXIMATE,
            "Decomposed affine quantization ops executed over native Jittor tensor arithmetic.",
        )


__all__ = [
    "MinMaxObserver",
    "PerChannelMinMaxObserver",
    "QSCHEMES",
    "install_quantized_decomposed",
    "per_channel_affine",
    "per_channel_affine_float_qparams",
    "per_channel_symmetric",
    "per_tensor_affine",
    "per_tensor_symmetric",
    "qscheme",
]
