from collections.abc import Iterable

import jittor as jt

from ._code import acl_emit, acl_program
from .._soc import allow_reduced_precision, soc_name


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


def _conv_transpose_program(biased, stride, padding, output_padding, dilation,
                            groups, cube_math_type, backward=False):
    count = 3 if biased else 2
    return acl_program(
        "Conv2dBackward" if backward else "Conv2d",
        count + 1 if backward else count, count if backward else 1,
        attributes={
            "convStrides": stride, "convPads": padding,
            "convDilations": dilation, "group": groups, "convOutPads": output_padding,
            "cube_math_type": cube_math_type, "is_transposed": True,
        })


class _TransposeConv(jt.Function):
    def __init__(self, geometry, shape):
        self.geometry, self.shape = geometry, shape

    def execute(self, x, weight, *bias):
        self.inputs = (x, weight, *bias)
        program = _conv_transpose_program(bool(bias), *self.geometry)
        return acl_emit(program, self.inputs, [x.dtype], [self.shape])[0]

    def grad(self, dout):
        return _TransposeConvGrad(self.geometry, self.shape)(dout, *self.inputs)


class _TransposeConvGrad(_TransposeConv):
    def execute(self, dout, x, weight, *bias):
        self.inputs = (dout, x, weight)
        operands = (x, weight, *bias)
        program = _conv_transpose_program(bool(bias), *self.geometry, backward=True)
        return acl_emit(program, [dout, *operands], [v.dtype for v in operands],
                        [v.shape for v in operands])

    def grad(self, ux, uw, *ub):
        # The transpose convolution is bilinear in x and weight. Differentiating
        # its adjoint reuses the same convolution pair and precision policy.
        dout, x, w = self.inputs
        forward = _TransposeConv(self.geometry, self.shape)
        adjoint = _TransposeConvGrad(self.geometry, self.shape)
        terms = []
        dx = dw = None
        if ux is not None:
            terms.append(forward(ux, w))
            dw = adjoint(dout, ux, w)[1]
        if uw is not None:
            terms.append(forward(x, uw))
            dx = adjoint(dout, x, uw)[0]
        if ub and ub[0] is not None:
            terms.append(ub[0].reshape(1, -1, 1, 1).broadcast(dout.shape))
        ddout = sum(terms[1:], terms[0]) if terms else None
        return (ddout, dx, dw, *(None for _ in ub))


class ConvTranspose2dACL:
    def __call__(self, x, weight, bias, stride, padding, output_padding,
                 dilation, groups):
        if not jt.flags.no_grad and not soc_name().startswith("Ascend910B"):
            raise RuntimeError("ACL transpose convolution gradients require Ascend910B")
        output_shape = (x.shape[0], weight.shape[1] * groups) + tuple(
            (size - 1) * step - 2 * pad + dil * (kernel - 1) + out_pad + 1
            for size, kernel, step, pad, out_pad, dil in zip(
                x.shape[2:], weight.shape[2:], stride, padding, output_padding, dilation)
        )
        geometry = (tuple(stride), tuple(padding), tuple(output_padding),
                    tuple(dilation), groups, int(allow_reduced_precision()))
        func = _TransposeConv(geometry, output_shape)
        inputs = (x, weight) if bias is None else (x, weight, bias)
        return func(*inputs)
