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
from jittor._runtime.dispatch import backend_op, try_dispatch
from jittor._core.hooks import _backward_grad_mode
from .._layout import channels_last_source, channels_last_view, records_no_grad

_BACKEND_AVG_POOL = backend_op("avg_pool")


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


def _fast_pair_int(v):
    if type(v) is int:
        return (v, v)
    if type(v) is tuple and len(v) == 2 and type(v[0]) is int and type(v[1]) is int:
        return v
    return _pair(v)


def _fast_triple_int(v):
    if type(v) is int:
        return (v, v, v)
    if (type(v) is tuple and len(v) == 3
            and type(v[0]) is int and type(v[1]) is int and type(v[2]) is int):
        return v
    return _triple(v)


def _avg_pool_nd(x, rank, kernel_size, stride, padding, ceil_mode,
                 count_include_pad, api, divisor_override=None):
    """Average pooling over the trailing ``rank`` dimensions.

    2-D and 3-D differ only in the rank, so they share this body; keeping two
    copies is what let the two of them drift apart in the first place.
    """
    x_ndim = x.ndim
    if x_ndim == rank + 1:
        return _avg_pool_nd(
            x.unsqueeze(0), rank, kernel_size, stride, padding,
            ceil_mode, count_include_pad, api,
            divisor_override=divisor_override,
        ).squeeze(0)
    if x_ndim != rank + 2:
        raise ValueError(
            "{}: expected a {}-D or {}-D input, but got a "
            "{}-D input of shape {}.".format(
                api, rank + 1, rank + 2, x_ndim, tuple(x.shape)))
    div_override = None
    if divisor_override is not None:
        if isinstance(divisor_override, bool):
            raise TypeError(f"{api}: divisor_override must be an int, not bool")
        div_override = operator.index(divisor_override)
        if div_override == 0:
            raise RuntimeError("divisor must be not zero")
    as_tuple = _fast_pair_int if rank == 2 else _fast_triple_int
    kernel = as_tuple(kernel_size)
    strides = kernel if stride is None else as_tuple(stride)
    pads = as_tuple(padding)
    x_shape = x.shape
    if x_shape[1] == 0:
        raise RuntimeError(f"{api}: Expected non-zero channel dimension, got {list(x_shape)}")
    if rank == 2:
        k0, k1 = kernel
        s0, s1 = strides
        p0, p1 = pads
        if k0 <= 0 or k1 <= 0:
            raise RuntimeError(
                "{}: kernel_size must be greater than zero, but got {}".format(
                    api, kernel_size))
        if s0 <= 0 or s1 <= 0:
            raise RuntimeError(
                "{}: stride must be greater than zero, but got {}".format(
                    api, stride))
        if p0 < 0 or p1 < 0:
            raise RuntimeError(
                "{}: padding must be non-negative, but got {}".format(
                    api, padding))
        if p0 * 2 > k0 or p1 * 2 > k1:
            raise RuntimeError(
                "{}: padding should be at most half of kernel size, but got "
                "padding={} and kernel_size={}".format(api, padding, kernel_size))
        sz0, sz1 = int(x_shape[2]), int(x_shape[3])
        o0 = _pool_output_size(sz0, k0, s0, p0, ceil_mode)
        o1 = _pool_output_size(sz1, k1, s1, p1, ceil_mode)
        if o0 <= 0 or o1 <= 0:
            raise RuntimeError(
                "{}: output size is non-positive ({}): input {} is too small for "
                "kernel {}, stride {}, padding {}.".format(
                    api, (o0, o1), tuple(x_shape), kernel, strides, pads))
        if div_override is None and not _backward_grad_mode.get():
            res = _BACKEND_AVG_POOL(x, kernel, strides, pads, (o0, o1), bool(count_include_pad), 0)
            if res is not None:
                return res
            fast = try_dispatch("nn.pool2d", x, kernel, strides, pads, None, False,
                                ceil_mode, count_include_pad, "mean")
            if fast is not None:
                return fast
        sizes = (sz0, sz1)
        out_sizes = [o0, o1]
    else:
        k0, k1, k2 = kernel
        s0, s1, s2 = strides
        p0, p1, p2 = pads
        if k0 <= 0 or k1 <= 0 or k2 <= 0:
            raise RuntimeError(
                "{}: kernel_size must be greater than zero, but got {}".format(
                    api, kernel_size))
        if s0 <= 0 or s1 <= 0 or s2 <= 0:
            raise RuntimeError(
                "{}: stride must be greater than zero, but got {}".format(
                    api, stride))
        if p0 < 0 or p1 < 0 or p2 < 0:
            raise RuntimeError(
                "{}: padding must be non-negative, but got {}".format(
                    api, padding))
        if p0 * 2 > k0 or p1 * 2 > k1 or p2 * 2 > k2:
            raise RuntimeError(
                "{}: padding should be at most half of kernel size, but got "
                "padding={} and kernel_size={}".format(api, padding, kernel_size))
        sz0, sz1, sz2 = int(x_shape[2]), int(x_shape[3]), int(x_shape[4])
        o0 = _pool_output_size(sz0, k0, s0, p0, ceil_mode)
        o1 = _pool_output_size(sz1, k1, s1, p1, ceil_mode)
        o2 = _pool_output_size(sz2, k2, s2, p2, ceil_mode)
        if o0 <= 0 or o1 <= 0 or o2 <= 0:
            raise RuntimeError(
                "{}: output size is non-positive ({}): input {} is too small for "
                "kernel {}, stride {}, padding {}.".format(
                    api, (o0, o1, o2), tuple(x_shape), kernel, strides, pads))
        if div_override is None and not _backward_grad_mode.get():
            res = _BACKEND_AVG_POOL(x, kernel, strides, pads, (o0, o1, o2), bool(count_include_pad), 1)
            if res is not None:
                return res
            fast = try_dispatch("nn.avg_pool3d", x, kernel, strides, pads,
                                ceil_mode, count_include_pad)
            if fast is not None:
                return fast
        sizes = (sz0, sz1, sz2)
        out_sizes = [o0, o1, o2]

    window = ["i{}*{}-{}+i{}".format(2 + a, strides[a], pads[a], 2 + rank + a)
              for a in range(rank)]
    with device_scope_like(x, prefer_reference=True):
        summed = x.reindex(
            [x_shape[0], x_shape[1]] + out_sizes + list(kernel),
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


from .higher_order import seed_requires_grad


def adaptive_avg_pool2d(input, output_size):
    """Apply two-dimensional adaptive average pooling with overlapping bins."""
    in_ndim = input.ndim
    if in_ndim != 4 and in_ndim != 3:
        raise ValueError("adaptive_avg_pool2d expects a 3-D or 4-D input")
    in_shape = input.shape
    if isinstance(output_size, int):
        out_pair = (output_size, output_size)
    elif isinstance(output_size, (tuple, list)) and len(output_size) == 2:
        out_pair = tuple(in_shape[-2+i] if v is None else int(v) for i, v in enumerate(output_size))
    else:
        out_pair = None
    if out_pair is not None and any(v == 0 for v in out_pair):
        empty = jt.zeros(tuple(int(v) for v in in_shape[:-2]) + out_pair, dtype=input.dtype)
        return empty + input.sum() * 0 if input.requires_grad else empty
    if type(output_size) is int:
        if output_size <= 0:
            raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers")
        out_height = out_width = output_size
        output_size = (output_size, output_size)
    elif (type(output_size) is tuple and len(output_size) == 2
          and type(output_size[0]) is int and type(output_size[1]) is int):
        out_height, out_width = output_size
        if out_height <= 0 or out_width <= 0:
            raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers")
    else:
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
            size = in_shape[-2 + i] if size is None else size
            if isinstance(size, bool):
                raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers")
            try:
                size = operator.index(size)
            except TypeError:
                raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers") from None
            if size <= 0:
                raise ValueError("adaptive_avg_pool2d output dimensions must be positive integers")
            normalized_size.append(size)
        out_height, out_width = normalized_size
        output_size = (out_height, out_width)
    if in_shape[-2] <= 0 or in_shape[-1] <= 0:
        raise ValueError("adaptive_avg_pool2d requires nonempty spatial dimensions")
    if in_shape[-3] == 0:
        return input.reshape((*in_shape[:-2], out_height, out_width))
    if in_ndim == 3:
        return adaptive_avg_pool2d(input.unsqueeze(0), output_size).squeeze(0)
    n, channels, height, width = in_shape
    if (out_height != 1 or out_width != 1) and (
            not input._storage_is_contiguous() or channels == 1 or (height == 1 and width == 1)
    ) and records_no_grad(input):
        source = channels_last_source(input)
        if source is not None and not _backward_grad_mode.get():
            res = _BACKEND_AVG_POOL(source, (), (), (), output_size, True, 3)
            if res is not None:
                return channels_last_view(res).stop_grad()
    res = None if _backward_grad_mode.get() else _BACKEND_AVG_POOL(input, (), (), (), output_size, True, 2)
    if res is not None:
        return res
    dispatched = (None if _backward_grad_mode.get()
                 else try_dispatch("nn.adaptive_avg_pool2d", input, output_size))
    if dispatched is not None:
        return dispatched
    if out_height == 1 and out_width == 1:
        class _AdaptiveMean(jt.Function):
            def execute(self, x):
                self._shape = tuple(x.shape)
                return jt.mean(x, [2, 3], keepdims=True)
            def grad(self, g):
                result = g.broadcast(self._shape)
                if not seed_requires_grad(g):
                    return result.detach().stop_grad()
                return result
        return _AdaptiveMean.apply(input)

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
