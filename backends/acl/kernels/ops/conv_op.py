from collections.abc import Iterable

import jittor as jt

from ._code import acl_emit, acl_program
from .._soc import allow_reduced_precision


def _spatial_tuple(value, dimensions):
    return tuple(value) if isinstance(value, Iterable) else (value,) * dimensions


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


class ConvACL:
    def __call__(self, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if groups <= 0:
            raise ValueError("groups must be a positive integer")
        dimensions = x.ndim - 2
        padding = _spatial_tuple(padding, dimensions)
        stride = _spatial_tuple(stride, dimensions)
        dilation = _spatial_tuple(dilation, dimensions)
        _conv_output_shape(x, weight, stride, padding, dilation)
        inputs = [x, weight] if bias is None else [x, weight, bias]
        return jt.core.ops.mapped_convolution(
            inputs, stride, padding, dilation, groups, allow_reduced_precision())[0]


_CONV_TRANSPOSE_PROGRAMS = {}


def _conv_transpose_program(biased, stride, padding, output_padding, dilation,
                            groups, cube_math_type):
    key = (biased, stride, padding, output_padding, dilation, groups, cube_math_type)
    program = _CONV_TRANSPOSE_PROGRAMS.get(key)
    if program is None:
        program = acl_program(
            "Conv2d", 3 if biased else 2, 1,
            attributes={
                "convStrides": list(stride),
                "convPads": list(padding),
                "convDilations": list(dilation),
                "group": groups,
                "convOutPads": list(output_padding),
                "cube_math_type": cube_math_type,
                "is_transposed": True,
            },
        )
        _CONV_TRANSPOSE_PROGRAMS[key] = program
    return program


class ConvTranspose2dACL:
    """Inference-only transpose convolution; admission is owned by neural.py."""

    def __call__(self, x, weight, bias, stride, padding, output_padding,
                 dilation, groups):
        if not jt.flags.no_grad:
            raise RuntimeError("ACL ConvTranspose2d requires no_grad; gradients are not implemented")
        output_shape = (x.shape[0], weight.shape[1] * groups) + tuple(
            (size - 1) * step - 2 * pad + dil * (kernel - 1) + out_pad + 1
            for size, kernel, step, pad, out_pad, dil in zip(
                x.shape[2:], weight.shape[2:], stride, padding, output_padding, dilation)
        )
        program = _conv_transpose_program(
            bias is not None, tuple(stride), tuple(padding), tuple(output_padding),
            tuple(dilation), groups, 1 if allow_reduced_precision() else 0,
        )
        inputs = [x, weight] if bias is None else [x, weight, bias]
        return acl_emit(program, inputs, [x.dtype], [output_shape])[0]
