"""Stateless pooling 1d pooling implementation."""

import math
import jittor as jt
from jittor._runtime.dispatch import backend_op, try_dispatch

_BACKEND_AVG_POOL = backend_op("avg_pool")
_BACKEND_MAX_POOL = backend_op("max_pool")


def _with_batch_dim(x, operation):
    """Run a 1-D pooling kernel for batched or unbatched Torch inputs."""
    if x.ndim == 3:
        return operation(x)
    if x.ndim == 2:
        result = operation(x.unsqueeze(0))
        if isinstance(result, tuple):
            return tuple(v.squeeze(0) for v in result)
        return result.squeeze(0)
    raise jt.JittorShapeError(
        "pool1d expected a 2-D (C, L) or 3-D (N, C, L) input, but got a %d-D "
        "input of shape %s." % (x.ndim, list(x.shape)))


def _adaptive_avg_pool1d(x, *, output_size):
    # x: (N, C, L) -> (N, C, output_size); mirrors AdaptiveAvgPool2d for 1d.
    return _with_batch_dim(
        x, lambda batched: _adaptive_avg_pool1d_batched(
            batched, output_size=output_size))


def _adaptive_avg_pool1d_batched(x, *, output_size):
    ol = output_size[0] if isinstance(output_size, (tuple, list)) else output_size
    if ol is None:
        ol = x.shape[2]
    N, C, L = x.shape
    if ol > 0 and L > 0:
        res = _BACKEND_AVG_POOL(x.reshape((N, C, 1, L)), [], [], [], [1, int(ol)], True, 2)
        if res is not None:
            return res.reshape((N, C, int(ol)))
    if ol == 1:
        return x.reduce("mean", [2], keepdims=True)
    s = math.floor(L / ol)
    ks = L - (ol - 1) * s
    l = (L - ks) // s + 1
    xx = x.reindex([N, C, l, ks], [
        "i0",          # Nid
        "i1",          # Cid
        f"i2*{s}+i3",  # Lid
    ])
    return xx.reduce("mean", [3])


def _one(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise ValueError("pool1d requires one spatial parameter")
        return value[0]
    return value


def _max_pool1d_parameters(kernel_size, stride=None, padding=0, dilation=1, return_indices=None, ceil_mode=False):
    assert _one(dilation) == 1, "MaxPool1d: dilation>1 not supported"
    p_kernel_size = _one(kernel_size)
    p_stride = p_kernel_size if stride is None else _one(stride)
    p_padding = _one(padding)
    p_ceil_mode = ceil_mode
    p_return_indices = return_indices
    return {
        "ceil_mode": p_ceil_mode,
        "kernel_size": p_kernel_size,
        "padding": p_padding,
        "return_indices": p_return_indices,
        "stride": p_stride,
    }


def _max_pool1d(x, *, ceil_mode, kernel_size, padding, return_indices, stride):
    return _with_batch_dim(
        x, lambda batched: _max_pool1d_batched(
            batched, ceil_mode=ceil_mode, kernel_size=kernel_size,
            padding=padding, return_indices=return_indices, stride=stride))


def _max_pool1d_batched(x, *, ceil_mode, kernel_size, padding, return_indices, stride):
    native = try_dispatch("nn.max_pool1d", x, kernel_size, stride, padding, ceil_mode, return_indices)
    if native is not None:
        return native
    N, C, L = x.shape
    k, s, p = kernel_size, stride, padding
    if ceil_mode:
        lo = (L + 2 * p - k + s - 1) // s + 1
    else:
        lo = (L + 2 * p - k) // s + 1
    if not return_indices and lo > 0 and (lo - 1) * s < L + p:
        res = _BACKEND_MAX_POOL(
            x.reshape((N, C, 1, L)), [1, int(k)], [1, int(s)], [0, int(p)],
            [1, int(lo)], False, False,
        )
        if res is not None:
            return res[0].reshape((N, C, int(lo)))
    xx = x.reindex([N, C, lo, k], ["i0", "i1", f"i2*{s}+i3-{p}"],
                   overflow_value=float("-inf"))
    return xx.reduce("maximum", [3])


def _avg_pool1d_parameters(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    p_kernel_size = _one(kernel_size)
    p_stride = p_kernel_size if stride is None else _one(stride)
    p_padding = _one(padding)
    p_ceil_mode = ceil_mode
    p_count_include_pad = count_include_pad
    return {
        "ceil_mode": p_ceil_mode,
        "count_include_pad": p_count_include_pad,
        "kernel_size": p_kernel_size,
        "padding": p_padding,
        "stride": p_stride,
    }


def _avg_pool1d(x, *, ceil_mode, count_include_pad, kernel_size, padding, stride):
    return _with_batch_dim(
        x, lambda batched: _avg_pool1d_batched(
            batched, ceil_mode=ceil_mode,
            count_include_pad=count_include_pad, kernel_size=kernel_size,
            padding=padding, stride=stride))


def _avg_pool1d_batched(x, *, ceil_mode, count_include_pad, kernel_size, padding, stride):
    native = try_dispatch("nn.avg_pool1d", x, kernel_size, stride, padding, ceil_mode, count_include_pad)
    if native is not None:
        return native
    N, C, L = x.shape
    k, s, p = kernel_size, stride, padding
    if ceil_mode:
        lo = (L + 2 * p - k + s - 1) // s + 1
        if (lo - 1) * s >= L + p:
            lo -= 1
    else:
        lo = (L + 2 * p - k) // s + 1
    if lo > 0:
        res = _BACKEND_AVG_POOL(
            x.reshape((N, C, 1, L)), [1, int(k)], [1, int(s)], [0, int(p)],
            [1, int(lo)], bool(count_include_pad), 0,
        )
        if res is not None:
            return res.reshape((N, C, int(lo)))
    idx = ["i0", "i1", f"i2*{s}+i3-{p}"]
    summed = x.reindex([N, C, lo, k], idx, overflow_value=0.0).reduce("add", [3])
    if count_include_pad:
        return summed / k
    # denominator = count of real (non-pad) elements per window
    ones = jt.ones([N, C, L]).reindex([N, C, lo, k], idx, overflow_value=0.0)
    return summed / ones.reduce("add", [3]).maximum(1.0)
