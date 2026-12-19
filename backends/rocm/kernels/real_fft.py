"""Optional dense, inference-only real FFTs through the native ROCm SDK."""
from numbers import Integral
import math

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.backend_libraries import get_library, get_library_ops
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_INT_MAX = (1 << 31) - 1


def _length(value, n, dim, norm, inverse):
    if (not isinstance(value, jt.Var) or jt.flags.amp_reg or _output_requires_grad(value)
            or not isinstance(dim, Integral) or not -value.ndim <= dim < value.ndim
            or (n is not None and not isinstance(n, Integral))
            or norm not in (None, 'backward', 'forward', 'ortho')):
        return None
    if dtype_name(value.dtype) != ('complex64' if inverse else 'float32'):
        return None
    width = value.shape[dim]
    if n is None:
        length = 2 * (width - 1) if inverse else width
    else:
        length = int(n)
    if length < 1 or length > _INT_MAX or width != (length // 2 + 1 if inverse else length):
        return None
    if not 0 < value.numel() // width <= _INT_MAX:
        return None
    return length


def _execute(value, dim, length, norm, inverse):
    # Move the transform axis to the end. The SDK takes packed batches, so
    # materialize views only when their physical layout requires it.
    from jittor.fft import _to_last

    rows, restore = _to_last(value, dim)
    if not rows._storage_is_contiguous():
        rows = rows.contiguous()
    scale = 1.0
    if norm == 'ortho':
        scale = 1.0 / math.sqrt(length)
    elif (inverse and norm in (None, 'backward')) or (not inverse and norm == 'forward'):
        scale = 1.0 / length
    ops = get_library_ops('hipfft')
    if scale != 1.0 and get_library('hipfft').hipfft_has_plan_scale():
        output = ops.hipfft_real(rows, length, inverse, scale)
    else:
        output = ops.hipfft_real(rows, length, inverse)
        if scale != 1.0:
            output = output * scale
    if restore is not None:
        output = output.permute(*restore)
    return _stop_grad_outputs(output)


def rfft(value, n=None, dim=-1, norm=None):
    return _execute(value, dim, _length(value, n, dim, norm, False), norm, False)


def irfft(value, n=None, dim=-1, norm=None):
    return _execute(value, dim, _length(value, n, dim, norm, True), norm, True)


def supports_rfft(value, n=None, dim=-1, norm=None):
    return _length(value, n, dim, norm, False) is not None


def supports_irfft(value, n=None, dim=-1, norm=None):
    return _length(value, n, dim, norm, True) is not None
