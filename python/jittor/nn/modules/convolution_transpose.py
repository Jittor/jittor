"""Transposed convolution layer implementations."""

import math

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from ..functional.convolution_transpose import _compute_output_padding


class ConvTranspose(jt.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, \
                 padding=0, output_padding=0, groups=1, bias=True, dilation=1, \
                 padding_mode="zeros", device=None, dtype=None):
        if padding_mode != "zeros":
            raise ValueError(
                f'Only "zeros" padding mode is supported for {type(self).__name__}'
            )
        self.in_channels = in_channels
        self.out_channels = out_channels

        # added
        self.dilation = dilation
        self.groups = groups
        self.padding_mode = padding_mode

        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        # added
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.real_padding = (self.dilation[0] * (self.kernel_size[0] - 1) - self.padding[0],
            self.dilation[1] * (self.kernel_size[1] - 1) - self.padding[1])
        self.output_padding = output_padding if isinstance (output_padding, tuple) else (output_padding, output_padding)

        init_dtype = _jittor_dtype_name(dtype) if dtype is not None else "float"
        self.weight = jt.nn.init.invariant_uniform((in_channels, out_channels//groups) + self.kernel_size, dtype=init_dtype)
        if bias:
            fan=1
            for i in self.weight.shape[1:]:
                fan *= i
            if fan == 0:
                self.bias = jt.zeros([out_channels], dtype=init_dtype)
            else:
                bound = 1 / math.sqrt(fan)
                self.bias = jt.nn.init.uniform([out_channels], dtype=init_dtype, low=-bound, high=bound)
        else:
            self.bias = None

    def execute(self, x, output_size=None):
        unbatched = x.dim() == 3
        if unbatched:
            x = x.unsqueeze(0)
        if x.dim() != 4:
            raise jt.JittorShapeError(f'Expected 3D (unbatched) or 4D (batched) input to conv_transpose2d, but got input of size: {list(x.shape)}')
        output_padding = (
            _compute_output_padding(
                x.shape[2:], output_size, self.stride, self.padding,
                self.kernel_size, 2, self.dilation,
            )
            if output_size is not None
            else self.output_padding
        )
        y = jt.nn.conv_transpose2d(x, self.weight, self.bias, self.stride, self.padding,
                                   output_padding, self.groups, self.dilation)
        return y.squeeze(0) if unbatched else y


class ConvTranspose3d(jt.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, \
                 padding=0, output_padding=0, groups=1, bias=True, dilation=1, \
                 padding_mode="zeros", device=None, dtype=None):
        if padding_mode != "zeros":
            raise ValueError(
                f'Only "zeros" padding mode is supported for {type(self).__name__}'
            )
        self.in_channels = in_channels
        self.out_channels = out_channels

        # added
        self.dilation = dilation
        self.groups = groups
        self.padding_mode = padding_mode
        self.group = groups

        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation, dilation)
        # added
        self.padding = padding if isinstance(padding, tuple) else (padding, padding, padding)
        self.real_padding = (
            self.dilation[0] * (self.kernel_size[0] - 1) - self.padding[0],
            self.dilation[1] * (self.kernel_size[1] - 1) - self.padding[1],
            self.dilation[2] * (self.kernel_size[2] - 1) - self.padding[2])
        self.output_padding = output_padding if isinstance (output_padding, tuple) else (output_padding, output_padding, output_padding)
        assert self.output_padding[0] < max(self.stride[0], self.dilation[0]) and \
            self.output_padding[1] < max(self.stride[1], self.dilation[1]) and \
            self.output_padding[2] < max(self.stride[2], self.dilation[2]), \
            "output padding must be smaller than max(stride, dilation)"

        init_dtype = _jittor_dtype_name(dtype) if dtype is not None else "float"
        self.weight = jt.nn.init.invariant_uniform((in_channels, out_channels // groups) + self.kernel_size, dtype=init_dtype)
        if bias:
            fan=1
            for i in self.weight.shape[1:]:
                fan *= i
            bound = 1 / math.sqrt(fan)
            self.bias = jt.nn.init.uniform([out_channels], dtype=init_dtype, low=-bound, high=bound)
        else:
            self.bias = None

    def execute(self, x, output_size=None):
        unbatched = x.dim() == 4
        if unbatched:
            x = x.unsqueeze(0)
        output_padding = (
            _compute_output_padding(
                x.shape[2:], output_size, self.stride, self.padding,
                self.kernel_size, 3, self.dilation,
            )
            if output_size is not None
            else self.output_padding
        )
        y = jt.nn.conv_transpose3d(x, self.weight, self.bias, self.stride, self.padding, output_padding, self.group, self.dilation)
        return y.squeeze(0) if unbatched else y
