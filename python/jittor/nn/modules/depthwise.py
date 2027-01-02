# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers:
#     Guoye Yang <498731903@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
from functools import lru_cache
import jittor as jt
from jittor import nn
from jittor import Function
from jittor._core.dtypes import dtype_name
from jittor._runtime import dispatch as _dispatch
from jittor._runtime.dispatch import (
    dispatch_context as _ORIG_DISPATCH_CONTEXT,
    native_rule,
    register_kernel,
    select_kernel,
)
from jittor.nn.functional._amp import bias_for_compute_dtype
from jittor.nn.functional._layout import channels_last_source, channels_last_view, records_no_grad
from jittor.backends.cuda.kernels.nn.depthwise import (
    depthwise_forward, depthwise_forward_nhwc, depthwise_backward,
    _depthwise_forward_rows, _signal_geometry, _supports_depthwise_rows,
)

_ORIG_SELECT_KERNEL = select_kernel
_NHWC_MOD = None


def _depthwise_output_shape(x, weight, stride, padding, dilation):
    N, C, H, W = x.shape
    o, i, Kh, Kw = weight.shape
    assert o == C
    oh = (H + padding[0] * 2 - Kh * dilation[0] + dilation[0] - 1) // stride[0] + 1
    ow = (W + padding[1] * 2 - Kw * dilation[1] + dilation[1] - 1) // stride[1] + 1
    assert oh > 0 and ow > 0
    return [N, C, oh, ow]


def _execute_depthwise_cuda(x, weight, stride, padding, dilation, bias=None):
    shape = _depthwise_output_shape(x, weight, stride, padding, dilation)
    if bias is not None:
        if dtype_name(x.dtype) == "bfloat16":
            return depthwise_forward(x, weight, shape, stride, padding, dilation, bias)
        return _depthwise_forward_rows(x, weight, shape, padding, bias)
    N, C, oh, ow = shape
    if records_no_grad(x, weight):
        nhwc_x = channels_last_source(x)
        if nhwc_x is not None:
            output_shape = [N, oh, ow, C]
            geometry = stride, padding, dilation
            out = channels_last_view(depthwise_forward_nhwc(
                nhwc_x, weight, output_shape, *geometry))
            if jt.flags.no_grad and not jt.flags.amp_reg and dtype_name(x.dtype) in (
                    "float16", "bfloat16"):
                operands = nhwc_x, weight
                stamps = tuple(value._saved_storage_version() for value in operands)

                def apply_affine(scale, shift, *, silu=False):
                    if tuple(value._saved_storage_version() for value in operands) != stamps:
                        return None
                    return channels_last_view(depthwise_forward_nhwc(
                        *operands, output_shape, *geometry, affine=(scale, shift), silu=silu))

                out._jt_depthwise_affine = (out.id, apply_affine)
            return out
    return depthwise_forward(x, weight, shape, stride, padding, dilation)


class DepthwiseConv(Function):
    _SKIP_REBIND_KEYS = Function._SKIP_REBIND_KEYS | frozenset((
        "stride", "padding", "dilation", "has_bias", "_cuda_verified",
    ))

    def __init__(self, stride=1, padding=0, dilation=1):
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)

    def __call__(self, x, weight):
        if type(self) is DepthwiseConv and _is_cuda_depthwise_fast(x, weight):
            if jt.flags.no_grad and DepthwiseConv.execute is _ORIG_DEPTHWISE_EXECUTE:
                return _execute_depthwise_cuda(x, weight, self.stride, self.padding, self.dilation)
            ctx = object.__new__(DepthwiseConv)
            ctx.stride = self.stride
            ctx.padding = self.padding
            ctx.dilation = self.dilation
            ctx._cuda_verified = True
            return ctx._run_call(x, weight)
        kernel = select_kernel("depthwise_conv2d", x, weight, self)
        return kernel(x, weight, self)

    def _output_shape(self, x, weight):
        return _depthwise_output_shape(x, weight, self.stride, self.padding, self.dilation)

    def execute(self, x, weight, bias=None):
        if not getattr(self, "_cuda_verified", False):
            if not _is_cuda_depthwise_fast(x, weight):
                if select_kernel("depthwise_conv2d", x, weight, self) is not _depthwise_cuda:
                    return _depthwise_generic(x, weight, self, bias)
        self.save_vars = x, weight
        self.has_bias = bias is not None
        return _execute_depthwise_cuda(x, weight, self.stride, self.padding, self.dilation, bias)

    def grad(self, grad):
        x, weight = self.save_vars
        gradients = depthwise_backward(
            x, weight, grad, weight.shape[-2:], self.stride, self.padding, self.dilation,
            need_dx=not x.is_stop_grad(), need_dw=not weight.is_stop_grad())
        if self.has_bias:
            return (*gradients, grad.sum((0, 2, 3)))
        return gradients


_ORIG_DEPTHWISE_EXECUTE = DepthwiseConv.execute


@lru_cache(maxsize=1)
def _depthwise_cuda_default_fastpath(generation):
    with _dispatch._lock:
        wild = _dispatch._kernels.get(("depthwise_conv2d", "*"), ())
        if (len(wild) != 1
                or wild[0].implementation is not _depthwise_generic
                or wild[0].supports is not None
                or wild[0].dtypes is not None
                or wild[0].runtime_modes is not None
                or wild[0].priority > 0):
            return False
        cuda = _dispatch._kernels.get(("depthwise_conv2d", "cuda"), ())
        return (
            len(cuda) == 1
            and cuda[0].implementation is _depthwise_cuda
            and cuda[0].supports is _supports_depthwise
            and cuda[0].dtypes is None
            and cuda[0].runtime_modes is None
            and cuda[0].priority >= 0
        )


def _is_cuda_depthwise_fast(x, weight):
    if (select_kernel is not _ORIG_SELECT_KERNEL
            or _dispatch.select_kernel is not _ORIG_SELECT_KERNEL
            or _dispatch.dispatch_context is not _ORIG_DISPATCH_CONTEXT
            or x.dtype != weight.dtype
            or not _depthwise_cuda_default_fastpath(_dispatch.generation)):
        return False
    xb = x.placement_backend
    wb = weight.placement_backend
    if xb == 1 and wb == 1 and not x._is_meta and not weight._is_meta:
        return True
    return jt.core.dispatch_context((x, weight))[0] == "cuda"


def _depthwise_generic(x, weight, operator, bias=None):
    return nn.conv2d(x, weight, bias, operator.stride, operator.padding,
                     operator.dilation, x.shape[1], _depthwise_fast_path=False)


def _depthwise_cuda(x, weight, operator):
    return Function.__call__(operator, x, weight)


def _supports_depthwise(x, weight, operator):
    return x.dtype == weight.dtype


@native_rule("depthwise_conv2d")
def _supports_depthwise_conv2d(x, weight, bias, stride, padding, dilation, groups,
                              *, _depthwise_fast_path=True):
    return (_depthwise_fast_path and groups == weight.shape[0] == x.shape[1]
            and x.dtype == weight.dtype)


def _depthwise_conv2d(x, weight, bias, stride, padding, dilation, groups,
                      *, _depthwise_fast_path=True):
    st = stride if isinstance(stride, tuple) else (stride, stride)
    pd = padding if isinstance(padding, tuple) else (padding, padding)
    dl = dilation if isinstance(dilation, tuple) else (dilation, dilation)
    fast_cuda = _is_cuda_depthwise_fast(x, weight)
    fuse_bias = False
    if (isinstance(bias, jt.Var) and not jt.flags.amp_reg
            and dtype_name(bias.dtype) == dtype_name(x.dtype)
            and x._storage_is_contiguous()):
        if dtype_name(x.dtype) == "bfloat16":
            # Single-channel cuDNN convolutions add bias after rounding.
            # Leave short 1-D filters on the dedicated signal kernel.
            fuse_bias = (groups > 1 and tuple(bias.shape) == (groups,)
                         and bias._storage_is_contiguous()
                         and _signal_geometry(x, weight.shape[-2:], st, pd, dl) is None)
        else:
            fuse_bias = _supports_depthwise_rows(
                x, weight, _depthwise_output_shape(x, weight, st, pd, dl), st, dl)
    if fast_cuda:
        if jt.flags.no_grad and DepthwiseConv.execute is _ORIG_DEPTHWISE_EXECUTE:
            if fuse_bias:
                return _execute_depthwise_cuda(x, weight, st, pd, dl, bias)
            y = _execute_depthwise_cuda(x, weight, st, pd, dl)
        else:
            operator = object.__new__(DepthwiseConv)
            operator.stride = st
            operator.padding = pd
            operator.dilation = dl
            operator._cuda_verified = True
            if fuse_bias:
                return operator._run_call(x, weight, bias)
            y = operator._run_call(x, weight)
    else:
        operator = DepthwiseConv(st, pd, dl)
        if fuse_bias:
            return Function.__call__(operator, x, weight, bias)
        y = operator(x, weight)
    if bias is not None:
        y = y + bias_for_compute_dtype(y, bias).broadcast(y.shape, [0, 2, 3])
    return y


register_kernel("depthwise_conv2d", "cuda", _depthwise_cuda,
                supports=_supports_depthwise)
register_kernel("depthwise_conv2d", "*", _depthwise_generic)
register_kernel("conv2d", "cuda", _depthwise_conv2d,
                supports=_supports_depthwise_conv2d, priority=20)


def _load_nhwc_mod():
    global _NHWC_MOD
    mod = _NHWC_MOD
    if mod is None:
        from jittor.backends.cuda.kernels.nn import depthwise_nhwc_cuda as mod
        _NHWC_MOD = mod
    return mod


def _supports_depthwise_nhwc(x, weight, bias, stride, padding, dilation, groups, **kwargs):
    # Cheap early rejection for non-depthwise and NCHW inputs before loading
    # or running the NHWC predicate.
    if (not kwargs.get("_depthwise_fast_path", True)
            or x.ndim != 4 or weight.ndim != 4
            or groups != x.shape[1] or x.shape[1] != weight.shape[0]
            or channels_last_source(x) is None):
        return False
    return _load_nhwc_mod().supports_depthwise_nhwc(
        x, weight, bias, stride, padding, dilation, groups, **kwargs)


def _depthwise_nhwc(*args, **kwargs):
    return _load_nhwc_mod().depthwise_nhwc(*args, **kwargs)


register_kernel("conv2d", "cuda", _depthwise_nhwc,
                supports=_supports_depthwise_nhwc, priority=30)
