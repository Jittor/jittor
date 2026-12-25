"""Torch-compatible functional average pooling.

Average pooling has exactly one implementation in this package.  Everything
that averages a window -- ``nn.functional.avg_pool2d`` / ``avg_pool3d``,
``nn.AvgPool2d`` / ``nn.AvgPool3d``, ``jt.pool.AvgPool2d`` / ``AvgPool3d`` /
``avg_pool2d``, and ``jt.pool.Pool(op="mean")`` / ``Pool3d(op="mean")`` --
ends in :func:`_avg_pool_nd`.  There used to be three (a corrected 2-D one
here, an uncorrected 2-D one in ``jt.pool``, and a third in the 3-D pooling
kernel), which is how ``jt.nn.AvgPool2d`` and ``jt.pool.AvgPool2d`` came to
return different numbers for the same arguments.
"""

from math import gcd
import operator

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
from jittor.misc import _pair, _triple
from jittor._runtime.dispatch import try_dispatch

_CUDA_AVG_POOL_LOADED = False


def _ensure_cuda_avg_pool():
    global _CUDA_AVG_POOL_LOADED
    if not _CUDA_AVG_POOL_LOADED:
        _CUDA_AVG_POOL_LOADED = True
        from jittor.backends.cuda.kernels.pooling import avg_pool_cuda as _cuda_avg_pool_kernels  # noqa: F401


def _pool_output_size(size, kernel, stride, padding, ceil_mode):
    """One spatial extent of a pooling output, exactly as torch computes it.

    ``ceil_mode`` rounds up, and then torch *drops a trailing window that would
    start inside the right padding* -- ``pooling_output_shape_pad_lr``'s
    ``if ((out - 1) * stride >= size + padding) --out;``.  Omitting that
    correction is why the legacy ``Pool``/``Pool3d`` emit one extra plane for
    ``ceil_mode=True`` with non-zero padding.
    """
    if not ceil_mode:
        return (size + 2 * padding - kernel) // stride + 1
    out_size = (size + 2 * padding - kernel + stride - 1) // stride + 1
    if (out_size - 1) * stride >= size + padding:
        out_size -= 1
    return out_size


def _window_counts(size, kernel, stride, padding, out_size, count_include_pad):
    """The averaging divisor along one axis, per output position.

    torch clamps each window to the *padded* extent when ``count_include_pad``
    is true and to the real input when it is false.  The divisor separates per
    axis, so the N-d divisor is the outer product of these vectors -- and it
    depends only on the geometry, so it is a constant rather than a graph node.
    """
    counts = []
    for index in range(out_size):
        start = index * stride - padding
        end = start + kernel
        if count_include_pad:
            low, high = start, min(end, size + padding)
        else:
            low, high = max(start, 0), min(end, size)
        counts.append(max(high - low, 1))
    return counts


def _avg_pool_nd(x, rank, kernel_size, stride, padding, ceil_mode,
                 count_include_pad, api, divisor_override=None):
    """Average pooling over the trailing ``rank`` dimensions.

    2-D and 3-D differ only in the rank, so they share this body; keeping two
    copies is what let the two of them drift apart in the first place.
    """
    if x.ndim == rank + 1:
        return _avg_pool_nd(
            x.unsqueeze(0), rank, kernel_size, stride, padding,
            ceil_mode, count_include_pad, api,
            divisor_override=divisor_override,
        ).squeeze(0)
    if x.ndim != rank + 2:
        raise ValueError(
            "{}: expected a {}-D or {}-D input, but got a "
            "{}-D input of shape {}.".format(
                api, rank + 1, rank + 2, x.ndim, tuple(x.shape)))
    div_override = None
    if divisor_override is not None:
        if isinstance(divisor_override, bool):
            raise TypeError(f"{api}: divisor_override must be an int, not bool")
        div_override = operator.index(divisor_override)
        if div_override == 0:
            raise RuntimeError("divisor must be not zero")
    as_tuple = _pair if rank == 2 else _triple
    kernel = as_tuple(kernel_size)
    strides = kernel if stride is None else as_tuple(stride)
    pads = as_tuple(padding)
    sizes = [int(s) for s in x.shape[2:]]
    for axis in range(rank):
        if kernel[axis] <= 0:
            raise RuntimeError(
                "{}: kernel_size must be greater than zero, but got {}".format(
                    api, kernel_size))
        if strides[axis] <= 0:
            raise RuntimeError(
                "{}: stride must be greater than zero, but got {}".format(
                    api, stride))
        if pads[axis] < 0:
            raise RuntimeError(
                "{}: padding must be non-negative, but got {}".format(
                    api, padding))
        if pads[axis] * 2 > kernel[axis]:
            raise RuntimeError(
                "{}: padding should be at most half of kernel size, but got "
                "padding={} and kernel_size={}".format(api, padding,
                                                       kernel_size))
    out_sizes = [
        _pool_output_size(sizes[a], kernel[a], strides[a], pads[a], ceil_mode)
        for a in range(rank)
    ]
    if min(out_sizes) <= 0:
        raise RuntimeError(
            "{}: output size is non-positive ({}): input {} is too small for "
            "kernel {}, stride {}, padding {}.".format(
                api, tuple(out_sizes), tuple(x.shape), kernel, strides, pads))
    if div_override is None:
        if rank == 2:
            _ensure_cuda_avg_pool()
            fast = try_dispatch("nn.pool2d", x, kernel, strides, pads, None, False,
                                ceil_mode, count_include_pad, "mean")
            if fast is not None:
                return fast
        elif rank == 3:
            _ensure_cuda_avg_pool()
            fast = try_dispatch("nn.avg_pool3d", x, kernel, strides, pads,
                                ceil_mode, count_include_pad)
            if fast is not None:
                return fast
    window = ["i{}*{}-{}+i{}".format(2 + a, strides[a], pads[a], 2 + rank + a)
              for a in range(rank)]
    with device_scope_like(x, prefer_reference=True):
        summed = x.reindex(
            [x.shape[0], x.shape[1]] + out_sizes + list(kernel),
            ["i0", "i1"] + window,
            overflow_value=0.0,
        ).reduce("add", list(range(2 + rank, 2 + 2 * rank)))
        if div_override is not None:
            if _jittor_dtype_name(summed.dtype) in ("float16", "bfloat16"):
                return (summed.float32() / float(div_override)).cast(summed.dtype)
            return summed / jt.array(div_override, dtype=summed.dtype)
        if count_include_pad and not any(pads) and not ceil_mode:
            # Every window is full, so the divisor is a scalar and the whole
            # per-position table below collapses.
            volume = 1
            for extent in kernel:
                volume *= extent
            return summed / volume
        divisor = None
        for axis in range(rank):
            counts = _window_counts(sizes[axis], kernel[axis], strides[axis],
                                    pads[axis], out_sizes[axis], count_include_pad)
            view = [1, 1] + [1] * rank
            view[2 + axis] = out_sizes[axis]
            part = jt.array(counts).reshape(view)
            divisor = part if divisor is None else divisor * part
        # The counts are integers; casting them to the input dtype (rather than
        # letting an int32/float16 division promote) keeps float16 in, float16 out.
        return summed / divisor.cast(summed.dtype)


def avg_pool2d(
    x,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    """Apply two-dimensional average pooling with Torch divisor semantics."""
    return _avg_pool_nd(x, 2, kernel_size, stride, padding, ceil_mode,
                        count_include_pad, "avg_pool2d",
                        divisor_override=divisor_override)


def avg_pool3d(
    x,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    """Apply three-dimensional average pooling with Torch divisor semantics."""
    return _avg_pool_nd(x, 3, kernel_size, stride, padding, ceil_mode,
                        count_include_pad, "avg_pool3d",
                        divisor_override=divisor_override)


def _adaptive_axis(size, output_size):
    # The largest remainder of i * size modulo output_size is
    # output_size - gcd(size, output_size). It determines the longest bin.
    max_window = (size + 2 * output_size - gcd(size, output_size) - 1) // output_size
    dtype = "int32" if size * output_size + output_size <= 2**31 else "int64"
    pos = jt.index((output_size,), 0, dtype=dtype)
    start = (pos * size) // output_size
    end = ((pos + 1) * size + (output_size - 1)) // output_size
    return start, end, max_window


def adaptive_avg_pool2d(input, output_size):
    """Apply two-dimensional adaptive average pooling with overlapping bins."""
    if input.ndim not in (3, 4):
        raise ValueError("adaptive_avg_pool2d expects a 3-D or 4-D input")
    if isinstance(output_size, bool):
        raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers")
    try:
        scalar_size = operator.index(output_size)
    except TypeError:
        if (isinstance(output_size, str) or not hasattr(output_size, "__len__")
                or len(output_size) != 2):
            raise ValueError("adaptive_avg_pool2d output_size must be an int or a pair")
    else:
        output_size = (scalar_size, scalar_size)
    normalized_size = []
    for i, size in enumerate(output_size):
        size = input.shape[-2 + i] if size is None else size
        if isinstance(size, bool):
            raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers")
        try:
            size = operator.index(size)
        except TypeError:
            raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers") from None
        if size <= 0:
            raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers")
        normalized_size.append(size)
    output_size = tuple(normalized_size)
    if any(size <= 0 for size in input.shape[-3:]):
        raise ValueError("adaptive_avg_pool2d requires nonempty channel and spatial dimensions")
    if input.ndim == 3:
        return adaptive_avg_pool2d(input.unsqueeze(0), output_size).squeeze(0)
    out_height, out_width = output_size
    _ensure_cuda_avg_pool()
    dispatched = try_dispatch("nn.adaptive_avg_pool2d", input, output_size)
    if dispatched is not None:
        return dispatched
    n, channels, height, width = input.shape
    if out_height == 1 and out_width == 1:
        return jt.mean(input, [2, 3], keepdims=True)

    with device_scope_like(input, prefer_reference=True):
        start_height, end_height, max_height = _adaptive_axis(height, out_height)
        start_width, end_width, max_width = _adaptive_axis(width, out_width)
        pixel_count = (end_height - start_height).reshape(out_height, 1) * (
            end_width - start_width).reshape(1, out_width)
        output = input.reindex(
            [n, channels, out_height, out_width, max_height, max_width],
            ["i0", "i1", "@e0(i2) + i4", "@e2(i3) + i5"],
            extras=[start_height, end_height, start_width, end_width],
            overflow_conditions=[
                "i4 >= @e1(i2) - @e0(i2)",
                "i5 >= @e3(i3) - @e2(i3)",
            ],
            overflow_value=0,
        )
        return output.reduce("sum", [4, 5]) / pixel_count[None, None, ...]


__all__ = ["adaptive_avg_pool2d", "avg_pool2d", "avg_pool3d"]
