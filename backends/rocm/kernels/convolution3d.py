"""ROCm volume convolutions with a common differentiable forward/dX/dW op."""
from functools import lru_cache
from numbers import Integral

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.backend_libraries import get_library, get_library_ops
from jittor.nn.functional._amp import bias_for_compute_dtype

_DTYPES = ('float16', 'bfloat16', 'float32', 'float64')
_I64_MAX = (1 << 63) - 1


@lru_cache(maxsize=32)
def _has_native_double(device):
    return get_library('hipblas').rocm_volume_has_fp64(device)


def precision_supported(x, weight, bias=None):
    """Check every floating operand before promotion, including the external bias."""
    values = (x, weight) if bias is None else (x, weight, bias)
    if not any(dtype_name(v.dtype) == 'float64' for v in values):
        return True
    backend, device = jt.core.dispatch_context(list(values))
    return backend == 'rocm' and _has_native_double(device)


def _spatial(value, minimum):
    if isinstance(value, Integral):
        value = (value,) * 3
    if not isinstance(value, (tuple, list, jt.NanoVector)) or len(value) != 3:
        return None
    if not all(isinstance(i, Integral) and not isinstance(i, bool) and minimum <= i <= _I64_MAX for i in value):
        return None
    return tuple(map(int, value))


def _geometry(x, weight, bias, stride, padding, dilation, groups):
    if (not isinstance(x, jt.Var) or not isinstance(weight, jt.Var) or x.ndim != 5 or weight.ndim != 5
            or dtype_name(x.dtype) not in _DTYPES or dtype_name(weight.dtype) not in _DTYPES
            or not isinstance(groups, Integral) or isinstance(groups, bool) or not 1 <= groups <= _I64_MAX):
        return None
    if bias is not None and not isinstance(bias, jt.Var):
        return None
    if not precision_supported(x, weight, bias):
        return None
    n, ic, *volume = x.shape
    oc, cg, *kernel = weight.shape
    if (ic != groups * cg or oc % groups or not 0 <= n <= _I64_MAX
            or not all(0 < size <= _I64_MAX for size in (*x.shape[1:], *weight.shape))
            or (bias is not None and (not isinstance(bias, jt.Var) or tuple(bias.shape) != (oc,)
                                      or dtype_name(bias.dtype) not in _DTYPES))):
        return None
    s, p, d = _spatial(stride, 1), _spatial(padding, 0), _spatial(dilation, 1)
    if s is None or p is None or d is None:
        return None
    spatial = tuple((i + 2*pad - dil*(k-1) - 1)//step + 1
                    for i, k, pad, dil, step in zip(volume, kernel, p, d, s))
    if not all(0 < size <= _I64_MAX for size in spatial):
        return None
    return (n, oc, *spatial), s, p, d


def supported(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    return _geometry(x, weight, bias, stride, padding, dilation, groups) is not None


def conv3d_direction(a, b, output_shape, stride, padding, dilation, groups, direction):
    """Run the shared convolution map (0), its data adjoint (1), or weight adjoint (2).

    Inputs are (x,w), (dy,w), and (dy,x), respectively. The explicit destination
    shape preserves the output-padding tail in the forward and all adjoints.
    The caller normalizes dimensions and selects the compute dtype.
    """
    if not precision_supported(a, b):
        return None
    if not a._storage_is_contiguous():
        a = a.contiguous()
    if not b._storage_is_contiguous():
        b = b.contiguous()
    return get_library_ops('hipblas').rocm_conv3d(a, b, tuple(output_shape), tuple(stride),
                                                  tuple(padding), tuple(dilation), int(groups), direction)


def conv3d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    geometry = _geometry(x, weight, bias, stride, padding, dilation, groups)
    if geometry is None:
        return None
    shape, stride, padding, dilation = geometry
    dtype = jt.binary_dtype_infer('multiply', x.dtype, weight.dtype)
    if x.dtype != dtype:
        x = x.cast(dtype)
    if weight.dtype != dtype:
        weight = weight.cast(dtype)
    y = conv3d_direction(x, weight, shape, stride, padding, dilation, groups, 0)
    if bias is not None:
        y = y + bias_for_compute_dtype(y, bias).reshape((1, shape[1], 1, 1, 1))
    return y
