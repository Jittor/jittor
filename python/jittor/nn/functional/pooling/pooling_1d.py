"""Stateless pooling 1d pooling implementation."""

import jittor as jt
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import backend_op, try_dispatch
from .average import _pool_output_size, _window_counts

_BACKEND_AVG_POOL = backend_op("avg_pool")
_BACKEND_MAX_POOL = backend_op("max_pool")


def _with_batch_dim(x, operation):
    """Run a 1-D pooling kernel for batched or unbatched Torch inputs."""
    if x.ndim == 3:
        return operation(x)
    if x.ndim == 2:
        result = operation(x.unsqueeze(0))
        if isinstance(result, tuple):
            return tuple(t.squeeze(0) for t in result)
        return result.squeeze(0)
    raise jt.JittorShapeError(
        "pool1d expected a 2-D (C, L) or 3-D (N, C, L) input, but got a %d-D "
        "input of shape %s." % (x.ndim, list(x.shape)))


def _adaptive_avg_pool1d(x, *, output_size):
    # x: (N, C, L) -> (N, C, output_size); mirrors AdaptiveAvgPool2d for 1d.
    if x.ndim == 3:
        return _adaptive_avg_pool1d_batched(x, output_size=output_size)
    return _with_batch_dim(
        x, lambda batched: _adaptive_avg_pool1d_batched(
            batched, output_size=output_size))


def _adaptive_avg_pool1d_batched(x, *, output_size):
    ol = output_size[0] if isinstance(output_size, (tuple, list)) else output_size
    N, C, L = x.shape
    if ol is None:
        ol = L
    else:
        ol = int(ol)
    if ol > 0 and L > 0:
        res = _BACKEND_AVG_POOL(x, (), (), (), (ol,), True, 2)
        if res is not None:
            return res
    if ol == 1:
        return x.reduce("mean", [2], keepdims=True)
    if ol == L:
        return x.clone()
    if L % ol == 0:
        s = L // ol
        xx = x.reindex([N, C, ol, s], [
            "i0",          # Nid
            "i1",          # Cid
            f"i2*{s}+i3",  # Lid
        ])
        return xx.reduce("mean", [3])
    chunks = []
    for idx in range(ol):
        start = (idx * L) // ol
        end = ((idx + 1) * L + ol - 1) // ol
        chunks.append(x[:, :, start:end].reduce("mean", [2], keepdims=True))
    return jt.concat(chunks, dim=2)


def _max_pool1d_parameters(kernel_size, stride=None, padding=0, dilation=1, return_indices=None, ceil_mode=False):
    p_kernel_size = kernel_size
    p_stride = stride if stride else kernel_size
    p_padding = padding
    p_ceil_mode = ceil_mode
    p_return_indices = return_indices
    return {
        "ceil_mode": p_ceil_mode,
        "kernel_size": p_kernel_size,
        "padding": p_padding,
        "return_indices": p_return_indices,
        "stride": p_stride,
        "dilation": dilation,
    }


def _max_pool1d(x, *, ceil_mode, kernel_size, padding, return_indices, stride, dilation=1):
    if x.ndim == 3:
        return _max_pool1d_batched(
            x, ceil_mode=ceil_mode, kernel_size=kernel_size,
            padding=padding, return_indices=return_indices, stride=stride, dilation=dilation)
    return _with_batch_dim(
        x, lambda batched: _max_pool1d_batched(
            batched, ceil_mode=ceil_mode, kernel_size=kernel_size,
            padding=padding, return_indices=return_indices, stride=stride, dilation=dilation))


def _max_pool1d_batched(x, *, ceil_mode, kernel_size, padding, return_indices, stride, dilation=1):
    N, C, L = x.shape
    if dilation != 1:
        from .entrypoints import _dilated_max_pool1d
        return _dilated_max_pool1d(x, int(kernel_size), int(stride), int(padding), int(dilation), bool(return_indices), bool(ceil_mode))
    if C == 0:
        raise RuntimeError(f"Expected non-zero channel dimension for 1D pooling, got {list(x.shape)}")
    k, s, p = int(kernel_size), int(stride), int(padding)
    lo = _pool_output_size(L, k, s, p, ceil_mode)
    if lo > 0 and (lo - 1) * s < L + p:
        need_idx = bool(return_indices)
        res = _BACKEND_MAX_POOL(x, (k,), (s,), (p,), (lo,), need_idx, False, not need_idx)
        if res is not None:
            return res
        cast_bf16 = (
            not getattr(jt.flags, "no_grad", 0)
            and str(x.dtype).replace("torch.", "") == "bfloat16"
        )
        x_in = x.cast("float32") if cast_bf16 else x
        fast = try_dispatch(
            "nn.pool2d", x_in.reshape((N, C, 1, L)), (1, k), (1, s),
            (0, p), None, need_idx, bool(ceil_mode), False, "maximum",
        )
        if fast is not None:
            if need_idx and isinstance(fast, tuple):
                v = fast[0].reshape((N, C, lo))
                return (v.cast("bfloat16") if cast_bf16 else v), fast[1].reshape((N, C, lo)).int64()
            if not need_idx:
                v = fast.reshape((N, C, lo))
                return v.cast("bfloat16") if cast_bf16 else v
    # Start padded windows at the first real element so even an all -inf
    # window selects a valid input. Arg-reduction routes ties to one winner.
    pos = f"i2*{s}+i3-{p}"
    xx = x.reindex([N, C, lo, k], ["i0", "i1", f"{pos}<0 ? 0 : {pos}"],
                   overflow_value=float("-inf"))
    if not return_indices and (jt.flags.no_grad or x.is_stop_grad()):
        return xx.reduce("maximum", [3])
    if not return_indices:
        return jt.arg_reduce(xx, "max", 3)[1]
    from .adaptive import _indexed_window_max
    values, offsets = _indexed_window_max(xx)
    with device_scope_like(x, prefer_reference=True):
        starts = jt.index((lo,), 0, dtype="int64") * s - p
    return values, (starts + offsets).maximum(0)


def _avg_pool1d_parameters(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    p_kernel_size = kernel_size
    p_stride = stride if stride else kernel_size
    p_padding = padding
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
    if x.ndim == 3:
        return _avg_pool1d_batched(
            x, ceil_mode=ceil_mode,
            count_include_pad=count_include_pad, kernel_size=kernel_size,
            padding=padding, stride=stride)
    return _with_batch_dim(
        x, lambda batched: _avg_pool1d_batched(
            batched, ceil_mode=ceil_mode,
            count_include_pad=count_include_pad, kernel_size=kernel_size,
            padding=padding, stride=stride))


def _avg_pool1d_batched(x, *, ceil_mode, count_include_pad, kernel_size, padding, stride):
    N, C, L = x.shape
    if C == 0:
        raise RuntimeError(f"Expected non-zero channel dimension for 1D pooling, got {list(x.shape)}")
    k, s, p = int(kernel_size), int(stride), int(padding)
    lo = _pool_output_size(L, k, s, p, ceil_mode)
    if lo > 0:
        res = _BACKEND_AVG_POOL(x, (k,), (s,), (p,), (lo,), bool(count_include_pad), 0)
        if res is not None:
            return res
        fast = try_dispatch(
            "nn.pool2d", x.reshape((N, C, 1, L)), (1, k), (1, s),
            (0, p), None, False, bool(ceil_mode), bool(count_include_pad), "mean",
        )
        if fast is not None:
            return fast.reshape((N, C, lo))
    idx = ["i0", "i1", f"i2*{s}+i3-{p}"]
    summed = x.reindex([N, C, lo, k], idx, overflow_value=0.0).reduce("add", [3])
    if count_include_pad:
        counts = _window_counts(L, k, s, p, lo, True)
        if all(c == k for c in counts):
            return summed / k
        with device_scope_like(x, prefer_reference=True):
            divisor = jt.array(counts).reshape([1, 1, lo]).cast(summed.dtype)
        return summed / divisor
    # denominator = count of real (non-pad) elements per window
    ones = jt.ones([N, C, L]).reindex([N, C, lo, k], idx, overflow_value=0.0)
    return summed / ones.reduce("add", [3]).maximum(1.0)
