"""ROCm transposed convolutions use the data adjoint of ordinary convolution."""
import math
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.backend_libraries import get_library, get_library_ops
from jittor.nn.functional._amp import bias_for_compute_dtype


_MIOPEN_MAX = (1 << 31) - 1
_MAX_EXTENT = (1 << 63) - 1
_FLOATING = ('float16', 'bfloat16', 'float32', 'float64')


def _spatial(value, rank, minimum):
    return (isinstance(value, (tuple, list, jt.NanoVector)) and len(value) == rank
            and all(type(v) is int and minimum <= v <= _MAX_EXTENT for v in value))


@lru_cache(maxsize=256)
def _shape(input_shape, weight_shape, stride, padding, output_padding, dilation, groups):
    rank = len(input_shape) - 2
    if (not 0 <= input_shape[0] <= _MAX_EXTENT or input_shape[1] != weight_shape[0]
            or input_shape[1] % groups or not _spatial(stride, rank, 1)
            or not _spatial(padding, rank, 0) or not _spatial(output_padding, rank, 0)
            or not _spatial(dilation, rank, 1)
            or not all(0 < dim <= _MAX_EXTENT for dim in (*input_shape[1:], *weight_shape))
            or any(extra >= max(step, spacing) for extra, step, spacing in zip(output_padding, stride, dilation))):
        return None
    spatial = tuple((size - 1) * step - 2 * pad + (kernel - 1) * spacing + extra + 1
                    for size, kernel, step, pad, spacing, extra in
                    zip(input_shape[2:], weight_shape[2:], stride, padding, dilation, output_padding))
    shape = (input_shape[0], weight_shape[1] * groups, *spatial)
    if any(not 0 < dim <= _MAX_EXTENT for dim in shape[1:]) or math.prod(shape) > (1 << 63) - 1:
        return None
    return shape


def _geometry(x, weight, bias, stride, padding, output_padding, dilation, groups, rank):
    if (not isinstance(x, jt.Var) or not isinstance(weight, jt.Var)
            or x.ndim != rank + 2 or weight.ndim != rank + 2
            or type(groups) is not int or not 0 < groups <= _MAX_EXTENT
            or dtype_name(x.dtype) not in _FLOATING or dtype_name(weight.dtype) not in _FLOATING):
        return None
    if not all(isinstance(v, (tuple, list, jt.NanoVector)) for v in (stride,padding,output_padding,dilation)):
        return None
    # Validate element types before entering the shape cache. In particular,
    # Python's True and 1 are equivalent as dictionary keys.
    values = tuple(tuple(v) for v in (stride,padding,output_padding,dilation))
    if not all(type(i) is int for vector in values for i in vector):
        return None
    shape = _shape(tuple(x.shape), tuple(weight.shape), *values, groups)
    if bias is not None and (shape is None or not isinstance(bias, jt.Var) or
                             tuple(bias.shape) != (shape[1],) or dtype_name(bias.dtype) not in _FLOATING):
        return None
    from .convolution3d import precision_supported
    return shape if precision_supported(x, weight, bias) else None


def _device(x, weight, bias=None):
    tensors = [x, weight] if bias is None else [x, weight, bias]
    backend, index = jt.core.dispatch_context(tensors)
    return index if backend == 'rocm' else -1


def supported(x, weight, bias, stride, padding, output_padding, dilation, groups):
    return (_geometry(x, weight, bias, stride, padding, output_padding, dilation, groups, 2) is not None
            and _device(x, weight, bias) >= 0)


def _output_padding3d(x, weight, output_spatial, stride, padding, dilation):
    if (not isinstance(x, jt.Var) or not isinstance(weight, jt.Var)
            or x.ndim != 5 or weight.ndim != 5 or not _spatial(output_spatial, 3, 1)
            or not _spatial(stride, 3, 1) or not _spatial(padding, 3, 0) or not _spatial(dilation, 3, 1)):
        return None
    return tuple(out - ((size - 1) * step - 2 * pad + (kernel - 1) * spacing + 1)
                 for out, size, kernel, step, pad, spacing in
                 zip(output_spatial, x.shape[2:], weight.shape[2:], stride, padding, dilation))


def supported3d(x, weight, output_spatial, stride, padding, dilation, groups):
    extra = _output_padding3d(x, weight, output_spatial, stride, padding, dilation)
    return (_geometry(x, weight, None, stride, padding, extra, dilation, groups, 3) is not None
            and _device(x, weight) >= 0)


def _dense(x, dtype):
    if x.dtype != dtype:
        x = x.cast(dtype)
    return x if x._storage_is_contiguous() else x.contiguous()


def _vendor2d(x, weight, shape, stride, padding, dilation, groups, requires_grad):
    module = get_library('hipblas')
    if (module is None or dtype_name(x.dtype) == 'float64' or not shape[0]
            or max(x.numel(), weight.numel(), math.prod(shape), groups,
                   *stride, *padding, *dilation) > _MIOPEN_MAX):
        return None
    if requires_grad:
        # The native 2D solver's three differentiable directions support
        # dense groups=1. Other groups use the shared rank-five adjoint.
        native = getattr(get_library_ops('hipblas'), 'miopen_conv2d', None)
        if groups == 1 and native is not None:
            try:
                return native(x, weight, shape, stride, padding, dilation, 1)
            except jt.JittorError as error:
                if 'MIOpen training convolution has no bounded solution' not in str(error):
                    raise
    else:
        query = getattr(module, 'miopen_conv_transpose2d_available', None)
        if query is not None and query(x.shape, weight.shape, shape, dtype_name(x.dtype),
                                       _device(x, weight), stride, padding, dilation, groups):
            return get_library_ops('hipblas').miopen_conv_transpose2d(
                x, weight, shape, stride, padding, dilation, groups)
    return None


def conv_transpose2d(x, weight, bias, stride, padding, output_padding, dilation, groups):
    shape = _geometry(x, weight, bias, stride, padding, output_padding, dilation, groups, 2)
    if shape is None:
        return None
    dtype = jt.binary_dtype_infer('multiply', weight.dtype, x.dtype)
    grad = _output_requires_grad(x, weight, bias)
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        x, weight = _dense(x, dtype), _dense(weight, dtype)
        out = None
        # Only this interval is a canonical inverse of the ordinary forward
        # output-size formula. PyTorch permits larger extras when dilation > stride.
        if all(extra < step for extra, step in zip(output_padding, stride)):
            out = _vendor2d(x, weight, shape, stride, padding, dilation, groups, grad)
        if out is None:
            from .convolution3d import conv3d_direction
            out = conv3d_direction(x.unsqueeze(2), weight.unsqueeze(2), (*shape[:2], 1, *shape[2:]),
                                   (1, *stride), (0, *padding), (1, *dilation), groups, 1).squeeze(2)
    if bias is not None:
        out = out + bias_for_compute_dtype(out, bias).reshape((1, shape[1], 1, 1))
    return out if grad else _stop_grad_outputs(out)


def conv_transpose3d(x, weight, output_spatial, stride, padding, dilation, groups):
    extra = _output_padding3d(x, weight, output_spatial, stride, padding, dilation)
    shape = _geometry(x, weight, None, stride, padding, extra, dilation, groups, 3)
    if shape is None:
        return None
    from .convolution3d import conv3d_direction
    dtype = jt.binary_dtype_infer('multiply', weight.dtype, x.dtype)
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        return conv3d_direction(_dense(x, dtype), _dense(weight, dtype), shape,
                                stride, padding, dilation, groups, 1)
