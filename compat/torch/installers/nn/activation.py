"""Torch activation signatures and modules sharing the functional writeback path."""

import jittor as jt

from ...context import get_install_context
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack


def leaky_relu(input, negative_slope=0.01, inplace=False):
    from .functional import _check_activation_input, _leaky_relu_
    if inplace:
        return _leaky_relu_(input, negative_slope)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        args = (input,) if negative_slope == 0.01 else (input, negative_slope)
        handled, result = dispatch_nn_aten("leaky_relu", args)
        if handled:
            return result
    _check_activation_input(input, "leaky_relu")
    return jt.nn.leaky_relu(input, scale=negative_slope)


def elu(input, alpha=1.0, inplace=False):
    from .functional import _check_activation_input, _elu_
    if inplace:
        return _elu_(input, alpha)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        handled, result = dispatch_nn_aten("elu", (input, alpha))
        if handled:
            return result
    _check_activation_input(input, "elu")
    return jt.nn.elu(input, alpha)


def relu6(input, inplace=False):
    from .functional import _hardtanh
    return _hardtanh(input, 0, 6, inplace)


def _unary(input, inplace, function):
    from .functional import (
        _activation_result, _check_activation_input, _check_inplace_trainable, _inplace_view_src,
    )
    dtype = _check_activation_input(input, function.__name__)
    if inplace:
        _check_inplace_trainable(input)
    src = _inplace_view_src(input, inplace)
    # These derivatives need the original input, which writeback will replace.
    if inplace and not jt.flags.no_grad and input.requires_grad:
        if function is jt.nn.hardsigmoid:
            from ..tensor.method_api import _InplaceHardsigmoidMask
            return _activation_result(input, _InplaceHardsigmoidMask.apply(src), True)
        src = src.clone()
    if dtype.startswith("complex"):
        if not jt.flags.no_grad and input.requires_grad:
            raise RuntimeError("silu does not support automatic differentiation for outputs with complex dtype.")
        result = src / (1 + jt.exp(-src))
    else:
        result = function(src)
    return _activation_result(input, result, inplace)


def silu(input, inplace=False):
    inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from .functional import _dispatch_activation
        handled, result = _dispatch_activation(input, "silu", inplace)
        if handled:
            return result
    if inplace:
        fast = jt.core._try_inplace_activation(input, False)
        if fast is not None:
            return fast
    return _unary(input, inplace, jt.nn.silu)


def mish(input, inplace=False):
    inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        handled, result = dispatch_nn_aten(
            "mish_" if inplace else "mish", (input,), inplace_target=input if inplace else None,
        )
        if handled:
            return result
    return _unary(input, inplace, jt.nn.mish)


def hardswish(input, inplace=False):
    inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        handled, result = dispatch_nn_aten(
            "hardswish_" if inplace else "hardswish", (input,), inplace_target=input if inplace else None,
        )
        if handled:
            return result
    if inplace:
        fast = jt.core._try_inplace_hard_activation(input, True)
        if fast is not None:
            return fast
    return _unary(input, inplace, jt.nn.hardswish)


def hardsigmoid(input, inplace=False):
    inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        handled, result = dispatch_nn_aten(
            "hardsigmoid_" if inplace else "hardsigmoid", (input,), inplace_target=input if inplace else None,
        )
        if handled:
            return result
    if inplace:
        fast = jt.core._try_inplace_hard_activation(input, False)
        if fast is not None:
            return fast
    return _unary(input, inplace, jt.nn.hardsigmoid)


class _Activation(jt.Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def execute(self, input):
        functional = get_install_context(jt).target_namespace.nn.functional
        return getattr(functional, self._function_name)(input, inplace=self.inplace)


class ReLU(_Activation):
    _function_name = "relu"

    def __init__(self, inplace=False):
        super().__init__(inplace)

    def extra_repr(self):
        return "inplace=True" if self.inplace else ""


class ReLU6(_Activation):
    _function_name = "relu6"

    def __init__(self, inplace=False):
        super().__init__(inplace)

    def extra_repr(self):
        return "inplace=True" if self.inplace else ""


class SiLU(_Activation):
    _function_name = "silu"

    def __init__(self, inplace=False):
        super().__init__(inplace)

    def extra_repr(self):
        return "inplace=True" if self.inplace else ""


class Mish(_Activation):
    _function_name = "mish"

    def __init__(self, inplace=False):
        super().__init__(inplace)

    def extra_repr(self):
        return "inplace=True" if self.inplace else ""


class Hardswish(_Activation):
    _function_name = "hardswish"

    def __init__(self, inplace=False):
        super().__init__(inplace)


class Hardsigmoid(_Activation):
    _function_name = "hardsigmoid"

    def __init__(self, inplace=False):
        super().__init__(inplace)


class LeakyReLU(_Activation):
    def __init__(self, negative_slope=0.01, inplace=False):
        super().__init__(inplace)
        self.negative_slope = negative_slope

    def execute(self, input):
        return leaky_relu(input, self.negative_slope, self.inplace)

    def extra_repr(self):
        inplace_str = ", inplace=True" if self.inplace else ""
        return f"negative_slope={self.negative_slope}{inplace_str}"


class ELU(_Activation):
    def __init__(self, alpha=1.0, inplace=False):
        super().__init__(inplace)
        self.alpha = alpha

    def execute(self, input):
        return elu(input, self.alpha, self.inplace)

    def extra_repr(self):
        inplace_str = ", inplace=True" if self.inplace else ""
        return f"alpha={self.alpha}{inplace_str}"


class RReLU(_Activation):
    def __init__(self, lower=1. / 8, upper=1. / 3, inplace=False):
        super().__init__(inplace)
        self.lower = lower
        self.upper = upper

    def execute(self, input):
        from .functional import _rrelu
        return _rrelu(input, self.lower, self.upper, self.is_training(), self.inplace)

    def extra_repr(self):
        inplace_str = ", inplace=True" if self.inplace else ""
        return f"lower={self.lower}, upper={self.upper}{inplace_str}"


class Threshold(_Activation):
    def __init__(self, threshold, value, inplace=False):
        super().__init__(inplace)
        self.threshold = threshold
        self.value = value

    def execute(self, input):
        from .functional import _threshold
        return _threshold(input, self.threshold, self.value, self.inplace)

    def extra_repr(self):
        inplace_str = ", inplace=True" if self.inplace else ""
        return f"threshold={self.threshold}, value={self.value}{inplace_str}"


class Tanh(jt.Module):
    def execute(self, input):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.tanh(input)


class Sigmoid(jt.Module):
    def execute(self, input):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.sigmoid(input)


class GELU(jt.Module):
    def __init__(self, approximate="none"):
        super().__init__()
        self.approximate = approximate

    def execute(self, input):
        functional = get_install_context(jt).target_namespace.nn.functional
        return functional.gelu(input, approximate=self.approximate)

    def extra_repr(self):
        return f"approximate={self.approximate!r}"


ACTIVATION_CLASSES = (ReLU, ReLU6, SiLU, Mish, Hardswish, Hardsigmoid,
                      LeakyReLU, ELU, RReLU, Threshold, Tanh, Sigmoid, GELU)
