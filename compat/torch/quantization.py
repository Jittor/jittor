"""PyTorch-compatible quantization schemes, protocols, and calibration observers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import namedtuple
from functools import partial
from typing import Any, cast
import warnings

import jittor as jt

from .context import get_install_context
from .fidelity import Fidelity, register_api_bindings

_UNSET = object()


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


def _decomposed_dtype_bounds(torch):
    return {
        torch.uint8: (0, 255),
        torch.int8: (-128, 127),
        torch.uint16: (0, 65535),
        torch.int16: (-32768, 32767),
        torch.int32: (-2147483648, 2147483647),
        torch.float8_e5m2: (-57344, 57344),
        torch.float8_e4m3fn: (-448, 448),
    }


def _validate_qmin_qmax(quant_min: int, quant_max: int) -> None:
    if not (quant_min <= 0 <= quant_max):
        raise AssertionError("Used-specified quantization range must include 0.")
    if quant_min >= quant_max:
        raise AssertionError(
            "qmin must be strictly less than qmax for user-specified quantization range."
        )


def _calculate_qmin_qmax(
    quant_min,
    quant_max,
    has_customized_qrange: bool,
    dtype,
    reduce_range: bool,
) -> tuple[int, int]:
    torch = _torch_ns()
    if has_customized_qrange:
        qmin_i, qmax_i = int(quant_min), int(quant_max)
        qrange_len = qmax_i - qmin_i + 1
        if dtype in (torch.qint8, torch.int8):
            if not (0 < qrange_len <= 256):
                raise AssertionError(
                    "quantization range should be positive and not exceed the maximum bit range (=256)."
                )
        elif dtype in (torch.qint32, torch.int32):
            if not (0 < qrange_len <= 2**32):
                raise AssertionError(
                    "quantization range should be positive and not exceed the maximum bit range (=4294967296)."
                )
        if reduce_range:
            return qmin_i // 2, qmax_i // 2
        return qmin_i, qmax_i
    if dtype in (torch.qint8, torch.int8):
        return (-64, 63) if reduce_range else (-128, 127)
    if dtype in (torch.quint8, torch.uint8):
        return (0, 127) if reduce_range else (0, 255)
    if dtype in (torch.qint32, torch.int32):
        return (-2147483648, 2147483647)
    if dtype == torch.uint16:
        return (0, 65535)
    if dtype == torch.int16:
        return (-32768, 32767)
    return (0, 15)


def _check_min_max_valid(min_val, max_val) -> bool:
    if min_val.numel() == 0 or max_val.numel() == 0:
        warnings.warn(
            "must run observer before calling calculate_qparams. Returning default values.",
            stacklevel=2,
        )
        return False
    if min_val.dim() == 0 or max_val.dim() == 0:
        if bool((min_val == float("inf")).item()) and bool((max_val == float("-inf")).item()):
            warnings.warn(
                "must run observer before calling calculate_qparams. Returning default values.",
                stacklevel=2,
            )
            return False
        if bool((min_val > max_val).item()):
            raise AssertionError("min %s should be less than max %s" % (min_val, max_val))
    else:
        if bool(_torch_ns().any(min_val > max_val).item()):
            raise AssertionError("min %s should be less than max %s" % (min_val, max_val))
    return True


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
    uint16_sym_midpoint: bool = False,
):
    torch = _torch_ns()
    if not _check_min_max_valid(min_val, max_val):
        s_dtype = torch.float64 if output_float64 else torch.float32
        return (
            torch.tensor([1.0], dtype=s_dtype, device=min_val.device),
            torch.tensor([0], dtype=torch.int64, device=min_val.device),
        )

    min_val_neg = torch.minimum(min_val, torch.zeros_like(min_val))
    max_val_pos = torch.maximum(max_val, torch.zeros_like(max_val))
    device = min_val_neg.device
    eps_t = (
        cast(Any, eps).to(device=device)
        if isinstance(eps, jt.Var)
        else torch.tensor([float(eps)], dtype=torch.float32, device=device)
    )
    zero_point = torch.zeros(min_val_neg.shape, dtype=torch.int64, device=device)
    dtype_name = _dtype_key(dtype)

    if qscheme_val in (per_tensor_symmetric, per_channel_symmetric):
        max_abs = torch.maximum(-min_val_neg, max_val_pos)
        scale = (max_abs / (float(quant_max - quant_min) / 2.0)).to(min_val_neg.dtype)
        scale = torch.maximum(scale, eps_t)
        if dtype_name in ("uint8", "quint8"):
            zp_fill = (quant_min + quant_max) // 2 if has_customized_qrange else 128
            zero_point = torch.full(min_val_neg.shape, zp_fill, dtype=torch.int64, device=device)
        elif uint16_sym_midpoint and dtype_name == "uint16":
            zero_point = torch.full(min_val_neg.shape, 2**15, dtype=torch.int64, device=device)
    elif qscheme_val == per_channel_affine_float_qparams:
        scale = ((max_val - min_val) / float(quant_max - quant_min)).to(min_val_neg.dtype)
        scale = torch.where(scale > eps_t, scale, torch.ones_like(scale))
        zero_point = -1.0 * min_val / scale
    else:
        scale = ((max_val_pos - min_val_neg) / float(quant_max - quant_min)).to(min_val_neg.dtype)
        scale = torch.maximum(scale, eps_t)
        zero_point = quant_min - torch.round(min_val_neg / scale).to(torch.int32)
        zero_point = torch.clamp(zero_point, quant_min, quant_max)

    if len(scale.shape) == 0:
        scale = scale.reshape(1)
    if len(zero_point.shape) == 0:
        zero_point = zero_point.reshape(1)

    if output_float64:
        return scale.to(torch.float64), zero_point.to(torch.int64)
    return scale, zero_point


def _observer_allowed_dtypes(torch):
    return (
        torch.qint8,
        torch.quint8,
        torch.quint4x2,
        torch.qint32,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.float8_e5m2,
        torch.float8_e4m3fn,
        torch.uint16,
    )


class _UniformQuantizationObserverBase(jt.nn.Module):
    """Shared min/max observer state and qparam calculation matching PyTorch AO."""

    _torch_typed_initializer = True

    def __init__(
        self,
        dtype=_UNSET,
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
        self.dtype = torch.quint8 if dtype is _UNSET else dtype
        self.qscheme = qscheme
        self.reduce_range = bool(reduce_range)
        self.is_dynamic = bool(is_dynamic)
        fk = dict(factory_kwargs) if factory_kwargs else {}
        buf_dtype = fk.get("dtype", torch.float32)
        buf_device = fk.get("device", None)
        eps_val = float(torch.finfo(torch.float32).eps) if eps is None else float(eps)
        self.register_buffer("eps", torch.tensor([eps_val], dtype=buf_dtype, device=buf_device))
        if self.qscheme not in (
            per_tensor_affine,
            per_tensor_symmetric,
            per_channel_affine,
            per_channel_symmetric,
            per_channel_affine_float_qparams,
        ):
            raise AssertionError(
                "Default Observer only works for per_tensor_affine, per_tensor_symmetric, "
                "per_channel_affine, per_channel_symmetric and per_channel_float_qparams quantization scheme"
            )
        allowed_dtypes = _observer_allowed_dtypes(torch)
        if self.dtype not in allowed_dtypes:
            raise AssertionError("Default Observer only works for %s data type" % (allowed_dtypes,))
        self.has_customized_qrange = (quant_min is not None) and (quant_max is not None)
        if self.has_customized_qrange:
            _validate_qmin_qmax(int(quant_min), int(quant_max))
        self.quant_min, self.quant_max = _calculate_qmin_qmax(
            quant_min,
            quant_max,
            self.has_customized_qrange,
            self.dtype,
            self.reduce_range,
        )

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
            uint16_sym_midpoint=True,
        )

    def calculate_qparams(self):
        return self._calculate_qparams(self.min_val, self.max_val)

    def reset_min_max_vals(self):
        raise NotImplementedError("Cannot reset min/max values in the given observer.")


class MinMaxObserver(_UniformQuantizationObserverBase):
    """Per-tensor min/max observer (``torch.ao.quantization.MinMaxObserver``)."""

    def __init__(
        self,
        dtype=_UNSET,
        qscheme=per_tensor_affine,
        reduce_range: bool = False,
        quant_min=None,
        quant_max=None,
        factory_kwargs=None,
        eps=None,
        is_dynamic: bool = False,
    ):
        if qscheme not in (per_tensor_affine, per_tensor_symmetric):
            raise NotImplementedError(
                "MinMaxObserver's qscheme only support torch.per_tensor_symmetric "
                "and torch.per_tensor_affine."
            )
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
        torch = _torch_ns()
        fk = dict(factory_kwargs) if factory_kwargs else {}
        buf_dtype = fk.get("dtype", torch.float32)
        buf_device = fk.get("device", None)
        self.register_buffer("min_val", torch.tensor(float("inf"), dtype=buf_dtype, device=buf_device))
        self.register_buffer("max_val", torch.tensor(float("-inf"), dtype=buf_dtype, device=buf_device))
        if self.qscheme == per_tensor_symmetric and self.reduce_range and self.dtype == torch.quint8:
            raise NotImplementedError("Cannot reduce range for symmetric quantization for quint8")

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

    def reset_min_max_vals(self):
        torch = _torch_ns()
        self.min_val = torch.tensor(float("inf"), dtype=self.min_val.dtype, device=self.min_val.device)
        self.max_val = torch.tensor(float("-inf"), dtype=self.max_val.dtype, device=self.max_val.device)


class PerChannelMinMaxObserver(_UniformQuantizationObserverBase):
    """Per-channel min/max observer (``torch.ao.quantization.PerChannelMinMaxObserver``)."""

    def __init__(
        self,
        ch_axis: int = 0,
        dtype=_UNSET,
        qscheme=per_channel_affine,
        reduce_range: bool = False,
        quant_min=None,
        quant_max=None,
        factory_kwargs=None,
        eps=None,
        is_dynamic: bool = False,
    ):
        if qscheme not in (per_channel_affine, per_channel_symmetric, per_channel_affine_float_qparams):
            raise NotImplementedError(
                "PerChannelMinMaxObserver's qscheme only support "
                "torch.per_channel_symmetric, torch.per_channel_affine and torch.per_channel_affine_float_qparams."
            )
        if is_dynamic:
            raise NotImplementedError("PerChannelMinMaxObserver doesn't support dynamic quantization")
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
        torch = _torch_ns()
        fk = dict(factory_kwargs) if factory_kwargs else {}
        buf_dtype = fk.get("dtype", torch.float32)
        buf_device = fk.get("device", None)
        self.ch_axis = int(ch_axis)
        self.register_buffer("min_val", torch.empty((0,), dtype=buf_dtype, device=buf_device))
        self.register_buffer("max_val", torch.empty((0,), dtype=buf_dtype, device=buf_device))
        if self.qscheme == per_channel_symmetric and self.reduce_range and self.dtype == torch.quint8:
            raise NotImplementedError("Cannot reduce range for symmetric quantization for quint8")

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

    def reset_min_max_vals(self):
        torch = _torch_ns()
        self.min_val = torch.empty((0,), dtype=self.min_val.dtype, device=self.min_val.device)
        self.max_val = torch.empty((0,), dtype=self.max_val.dtype, device=self.max_val.device)


__all__ = [
    "MinMaxObserver",
    "PerChannelMinMaxObserver",
    "QSCHEMES",
    "per_channel_affine",
    "per_channel_affine_float_qparams",
    "per_channel_symmetric",
    "per_tensor_affine",
    "per_tensor_symmetric",
    "qscheme",
]
