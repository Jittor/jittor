from collections.abc import Iterable
from functools import lru_cache

import jittor as jt

from .._soc import allow_reduced_precision
from ._code import acl_emit, acl_program


def _conv_output_shape(x, weight, stride, padding, dilation):
    dimensions = x.ndim - 2
    if dimensions not in (2, 3) or weight.ndim != x.ndim:
        raise ValueError("ACL convolution requires matching 4-D or 5-D input and weight")
    if any(len(value) != dimensions for value in (stride, padding, dilation)):
        raise ValueError("ACL convolution spatial parameters must match the input rank")
    spatial_shape = tuple(
        (size + 2 * pad - dil * (kernel - 1) - 1) // step + 1
        for size, kernel, step, pad, dil in zip(
            x.shape[2:], weight.shape[2:], stride, padding, dilation)
    )
    if any(size <= 0 for size in spatial_shape):
        raise ValueError("ACL convolution has a non-positive output spatial dimension")
    return (x.shape[0], weight.shape[0]) + spatial_shape


_BIASED_GRAD_SRC = "\n            // aclop\n            Conv2dBackwardOpRunner op;\n            op.add(dout, true);\n            op.add(in0, true);\n            op.add(in1, true);\n            op.add(in2, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            op.add(out2, false);\n            \n            op.run();\n            "

_UNBIASED_GRAD_SRC = "\n            // aclop\n            Conv2dBackwardOpRunner op;\n            op.add(dout, true);\n            op.add(in0, true);\n            op.add(in1, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            \n            op.run();\n            "

# Frequently repeated geometries should not rebuild attribute dictionaries.
# The shared acl_program cache owns long-lived code. Keep only a bounded
# working set here. Arithmetic policy is part of the key, even for backward.
_MAPPED_CONV2D = getattr(getattr(getattr(jt, "core", None), "ops", None), "mapped_conv2d", None)
_ORIG_ACL_EMIT = acl_emit


def _norm_spatial(value, dims):
    if type(value) is int:
        return (value,) * dims
    return tuple(value) if isinstance(value, Iterable) else (value,) * dims


def _conv_attributes(stride, padding, output_padding, dilation, groups, cube_math_type):
    return {
        "convStrides": list(stride),
        "convPads": list(padding),
        "convDilations": list(dilation),
        "group": groups,
        "convOutPads": list(output_padding),
        "cube_math_type": cube_math_type,
    }


@lru_cache(maxsize=64)
def _conv_program(biased, stride, padding, dilation, groups, cube_math_type):
    attributes = _conv_attributes(
        stride, padding, (0,) * len(stride), dilation, groups, cube_math_type)
    return acl_program(
        "Conv2d", 3 if biased else 2, 1,
        attributes=attributes,
        multi_grad_src=_BIASED_GRAD_SRC if biased else _UNBIASED_GRAD_SRC,
        multi_grad_attributes=attributes,
    )


class ConvACL:
    def __call__(self, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if groups <= 0:
            raise ValueError("groups must be a positive integer")
        dims = x.ndim - 2
        stride = _norm_spatial(stride, dims)
        padding = _norm_spatial(padding, dims)
        dilation = _norm_spatial(dilation, dims)
        reduced = bool(allow_reduced_precision())
        if acl_emit is _ORIG_ACL_EMIT and _MAPPED_CONV2D is not None:
            try:
                return _MAPPED_CONV2D(
                    x, weight, [] if bias is None else [bias],
                    stride, padding, dilation, int(groups), reduced,
                )
            except RuntimeError:
                _conv_output_shape(x, weight, stride, padding, dilation)
                raise
        output_shape = _conv_output_shape(x, weight, stride, padding, dilation)
        inputs = [x, weight] if bias is None else [x, weight, bias]
        program = _conv_program(bias is not None, stride, padding, dilation, groups, int(reduced))
        return acl_emit(program, inputs, [x.dtype], [output_shape])[0]


@lru_cache(maxsize=64)
def _conv_transpose_program(biased, stride, padding, output_padding, dilation,
                            groups, cube_math_type):
    attributes = _conv_attributes(
        stride, padding, output_padding, dilation, groups, cube_math_type)
    attributes["is_transposed"] = True
    return acl_program("Conv2d", 3 if biased else 2, 1, attributes=attributes)


@lru_cache(maxsize=64)
def _conv_transpose_bwd_program(biased, stride, padding, output_padding, dilation,
                                groups, cube_math_type):
    return acl_program(
        "ConvTranspose2dBackward", 3, 3 if biased else 2,
        attributes=_conv_attributes(
            stride, padding, output_padding, dilation, groups, cube_math_type),
    )


def _conv_transpose_forward(x, weight, bias, params, cube_math_type):
    stride, padding, output_padding, dilation, groups = params
    output_shape = (x.shape[0], weight.shape[1] * groups) + tuple(
        (size - 1) * step - 2 * pad + dil * (kernel - 1) + out_pad + 1
        for size, kernel, step, pad, out_pad, dil in zip(
            x.shape[2:], weight.shape[2:], stride, padding, output_padding, dilation)
    )
    program = _conv_transpose_program(bias is not None, *params, cube_math_type)
    inputs = [x, weight] if bias is None else [x, weight, bias]
    return acl_emit(program, inputs, [x.dtype], [output_shape])[0]


class _ConvTranspose2dGradFn(jt.Function):
    def execute(self, x, weight, bias, params, cube_math_type):
        self._x = x
        self._w = weight
        self._bias = bias
        self._params = params
        self._cube = cube_math_type
        return _conv_transpose_forward(x, weight, bias, params, cube_math_type)

    def grad(self, grad_out):
        x, w, bias = self._x, self._w, self._bias
        program = _conv_transpose_bwd_program(bias is not None, *self._params, self._cube)
        variables = (x, w) if bias is None else (x, w, bias)
        return tuple(acl_emit(
            program, [grad_out.contiguous(), x, w],
            [v.dtype for v in variables], [v.shape for v in variables],
        ))


class ConvTranspose2dACL:
    """ACL 2D transpose convolution with native forward and backward."""

    def __call__(self, x, weight, bias, stride, padding, output_padding,
                 dilation, groups):
        params = (tuple(stride), tuple(padding), tuple(output_padding),
                  tuple(dilation), int(groups))
        cube_math_type = int(bool(allow_reduced_precision()))
        if jt.flags.no_grad:
            return _conv_transpose_forward(x, weight, bias, params, cube_math_type)
        return _ConvTranspose2dGradFn.apply(x, weight, bias, params, cube_math_type)
