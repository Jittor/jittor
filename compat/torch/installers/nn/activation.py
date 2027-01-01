"""Torch activation signatures and modules sharing the functional writeback path."""

import jittor as jt

from ...context import get_install_context
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack


def leaky_relu(input, negative_slope=0.01, inplace=False):
    from .functional import _check_activation_input, _leaky_relu_
    if inplace:
        return _leaky_relu_(input, negative_slope)
    _check_activation_input(input, "leaky_relu")
    return jt.nn.leaky_relu(input, scale=negative_slope)


def elu(input, alpha=1.0, inplace=False):
    from .functional import _check_activation_input, _elu_
    if inplace:
        return _elu_(input, alpha)
    _check_activation_input(input, "elu")
    return jt.nn.elu(input, alpha)


def relu6(input, inplace=False):
    from .functional import _hardtanh
    return _hardtanh(input, 0., 6., inplace)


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
    return _unary(input, inplace, jt.nn.mish)


def hardswish(input, inplace=False):
    return _unary(input, inplace, jt.nn.hardswish)


def hardsigmoid(input, inplace=False):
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


class ReLU6(_Activation):
    _function_name = "relu6"


class SiLU(_Activation):
    _function_name = "silu"


class Mish(_Activation):
    _function_name = "mish"


class Hardswish(_Activation):
    _function_name = "hardswish"


class Hardsigmoid(_Activation):
    _function_name = "hardsigmoid"


class LeakyReLU(_Activation):
    def __init__(self, negative_slope=0.01, inplace=False):
        super().__init__(inplace)
        self.negative_slope = negative_slope

    def execute(self, input):
        return leaky_relu(input, self.negative_slope, self.inplace)


class ELU(_Activation):
    def __init__(self, alpha=1.0, inplace=False):
        super().__init__(inplace)
        self.alpha = alpha

    def execute(self, input):
        return elu(input, self.alpha, self.inplace)


class RReLU(_Activation):
    def __init__(self, lower=1. / 8, upper=1. / 3, inplace=False):
        super().__init__(inplace)
        self.lower = lower
        self.upper = upper

    def execute(self, input):
        from .functional import _rrelu
        return _rrelu(input, self.lower, self.upper, self.is_training(), self.inplace)


class Threshold(_Activation):
    def __init__(self, threshold, value, inplace=False):
        super().__init__(inplace)
        self.threshold = threshold
        self.value = value

    def execute(self, input):
        from .functional import _threshold
        return _threshold(input, self.threshold, self.value, self.inplace)


ACTIVATION_CLASSES = (ReLU, ReLU6, SiLU, Mish, Hardswish, Hardsigmoid,
                      LeakyReLU, ELU, RReLU, Threshold)
