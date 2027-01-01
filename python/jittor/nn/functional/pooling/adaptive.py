"""Stateless adaptive pooling implementation."""

import math
import operator
import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
from ._checks import expect_rank
from .core_3d import _triple
from .entrypoints import max_pool2d, max_pool3d


def _normalize_adaptive_output_size(x, output_size, spatial_rank, api):
    if isinstance(output_size, bool):
        raise ValueError(f"{api} output dimensions must be positive integers")
    try:
        scalar = operator.index(output_size)
    except TypeError:
        if (isinstance(output_size, str) or not hasattr(output_size, "__len__")
                or len(output_size) != spatial_rank):
            raise TypeError(
                f"{api} only supports int or length-{spatial_rank} sequence output_size, got {output_size!r}"
            )
        raw = tuple(output_size)
    else:
        raw = (scalar,) * spatial_rank
    out = []
    for idx, size in enumerate(raw):
        if size is None:
            size = int(x.shape[-spatial_rank + idx])
        elif isinstance(size, bool):
            raise ValueError(f"{api} output dimensions must be positive integers")
        else:
            try:
                size = operator.index(size)
            except TypeError:
                raise ValueError(f"{api} output dimensions must be positive integers") from None
        if size < 0:
            raise ValueError(f"{api} output dimensions must be non-negative integers, got {size}")
        out.append(size)
    return tuple(out)


def _max_overflow_value(dtype):
    dname = _jittor_dtype_name(dtype)
    if dname in ("float16", "bfloat16", "float32", "float64"):
        return float("-inf")
    if dname == "bool":
        return False
    return int(np.iinfo(np.dtype(dname)).min)


def _argmax_indices(x, dim):
    res = jt.argmax(x, dim)
    return res[0] if isinstance(res, tuple) else res


def _indexed_window_max(windows):
    """Choose the last NaN or the first maximum in a flattened window."""
    axis = windows.ndim - 1
    idx = _argmax_indices(windows, axis)
    if _jittor_dtype_name(windows.dtype) in ("float16", "bfloat16", "float32", "float64"):
        # argmax by itself breaks all ties at the first position, even NaNs.
        with device_scope_like(windows, prefer_reference=True):
            offsets = jt.index(windows.shape, axis, dtype="int32")
            last_nan = jt.ternary(windows != windows, offsets, -1).reduce("maximum", [axis])
            idx = jt.ternary(last_nan >= 0, last_nan, idx)
    return windows.gather(axis, idx.unsqueeze(-1)).squeeze(-1), idx


def _adaptive_max_pool_nd(x, output_size, spatial_rank, return_indices, api):
    ndim = len(x.shape)
    if ndim not in (spatial_rank + 1, spatial_rank + 2):
        expect_rank(x, spatial_rank + 2, api)
    unbatched = (ndim == spatial_rank + 1)
    if unbatched:
        x = x.unsqueeze(0)
    out_sizes = _normalize_adaptive_output_size(x, output_size, spatial_rank, api)
    if any(size == 0 for size in out_sizes):
        shape = (int(x.shape[0]), int(x.shape[1])) + tuple(out_sizes)
        empty = jt.zeros(shape, dtype=x.dtype)
        if x.requires_grad:
            empty = empty + x.sum() * 0
        if return_indices:
            return empty, jt.zeros(shape, dtype="int64")
        return empty.squeeze(0) if unbatched else empty
    if x.shape[1] == 0:
        raise RuntimeError(f"{api}(): Expected input to have non-zero size for non-batch dimensions")
    in_sizes = tuple(int(s) for s in x.shape[2:])
    if any(s <= 0 for s in in_sizes):
        raise ValueError(f"{api} requires non-empty spatial dimensions, got {tuple(x.shape)}")
    spatial_dims = list(range(2, 2 + spatial_rank))
    _is_stop_grad = getattr(x, "is_stop_grad", None)
    needs_grad = not jt.flags.no_grad and not (_is_stop_grad() if callable(_is_stop_grad) else True)
    if all(o == 1 for o in out_sizes) and not return_indices:
        if not needs_grad:
            y = x.reduce("maximum", spatial_dims, keepdims=True)
            return y.squeeze(0) if unbatched else y
        flat_spatial = x.reshape([x.shape[0], x.shape[1], -1])
        win_idx = _argmax_indices(flat_spatial, -1)
        y = flat_spatial.gather(-1, win_idx.unsqueeze(-1)).reshape(
            [x.shape[0], x.shape[1]] + [1] * spatial_rank
        )
        return y.squeeze(0) if unbatched else y

    # Fast exact-stride path when every input dim is a positive multiple of output dim.
    if all(s >= o and s % o == 0 for s, o in zip(in_sizes, out_sizes)):
        strides = tuple(s // o for s, o in zip(in_sizes, out_sizes))
        kernels = tuple(s - (o - 1) * st for s, o, st in zip(in_sizes, out_sizes, strides))
        if return_indices:
            pool_fn = max_pool2d if spatial_rank == 2 else max_pool3d
            res = pool_fn(kernel_size=kernels, stride=strides, return_indices=True, x=x)
            if not unbatched:
                return res
            y, idx = res
            return y.squeeze(0), idx.squeeze(0)
        N, C = x.shape[0], x.shape[1]
        window_shape = [N, C] + list(out_sizes) + list(kernels)
        reindex_exprs = ["i0", "i1"] + [
            f"i{2 + a}*{strides[a]}+i{2 + spatial_rank + a}" for a in range(spatial_rank)
        ]
        windowed = x.reindex(window_shape, reindex_exprs)
        if not needs_grad:
            y = windowed.reduce(
                "maximum", list(range(2 + spatial_rank, 2 + 2 * spatial_rank))
            )
            return y.squeeze(0) if unbatched else y
        flat_win = windowed.reshape([N, C] + list(out_sizes) + [-1])
        win_idx = _argmax_indices(flat_win, -1)
        y = flat_win.gather(-1, win_idx.unsqueeze(-1)).squeeze(-1)
        return y.squeeze(0) if unbatched else y

    # General PyTorch-compatible overlapping-window adaptive max pooling
    # (supports output_size > input_size as well as non-divisible sizes).
    N, C = x.shape[0], x.shape[1]
    starts = []
    lengths = []
    max_ks = []
    with device_scope_like(x, prefer_reference=True):
        for in_s, out_s in zip(in_sizes, out_sizes):
            st = [(i * in_s) // out_s for i in range(out_s)]
            en = [((i + 1) * in_s + out_s - 1) // out_s for i in range(out_s)]
            ln = [e - s for s, e in zip(st, en)]
            starts.append(jt.array(st, dtype="int32"))
            lengths.append(jt.array(ln, dtype="int32"))
            max_ks.append(max(ln))

    extras = starts + lengths
    window_shape = [N, C] + list(out_sizes) + max_ks
    reindex_exprs = ["i0", "i1"] + [
        f"@e{a}(i{2 + a}) + i{2 + spatial_rank + a}" for a in range(spatial_rank)
    ]
    overflow_conds = [
        f"i{2 + spatial_rank + a} >= @e{spatial_rank + a}(i{2 + a})"
        for a in range(spatial_rank)
    ]
    windowed = x.reindex(
        window_shape,
        reindex_exprs,
        extras=extras,
        overflow_conditions=overflow_conds,
        overflow_value=_max_overflow_value(x.dtype),
    )
    if not return_indices and not needs_grad:
        y = windowed.reduce("maximum", list(range(2 + spatial_rank, 2 + 2 * spatial_rank)))
        return y.squeeze(0) if unbatched else y

    win_vol = 1
    for k in max_ks:
        win_vol *= k
    flat_win = windowed.reshape([N, C] + list(out_sizes) + [win_vol])
    if not return_indices:
        local_idx = _argmax_indices(flat_win, -1)
        y = flat_win.gather(-1, local_idx.unsqueeze(-1)).squeeze(-1)
        return y.squeeze(0) if unbatched else y
    y, local_idx = _indexed_window_max(flat_win)
    # Decode local_idx into per-axis offsets and map to flat spatial index.
    rem = local_idx.int64()
    coords = []
    stride_win = win_vol
    for a in range(spatial_rank):
        stride_win //= max_ks[a]
        off = rem // stride_win
        rem = rem - off * stride_win
        bcast_shape = [1] * (2 + spatial_rank)
        bcast_shape[2 + a] = out_sizes[a]
        coords.append(starts[a].int64().reshape(bcast_shape) + off)
    flat_idx = coords[0]
    for a in range(1, spatial_rank):
        flat_idx = flat_idx * in_sizes[a] + coords[a]
    return (y.squeeze(0), flat_idx.squeeze(0)) if unbatched else (y, flat_idx)


def _adaptive_avg_pool3d_general(x, output_size):
    ndim = len(x.shape)
    if ndim not in (4, 5):
        expect_rank(x, 5, "adaptive_avg_pool3d")
    unbatched = (ndim == 4)
    if unbatched:
        x = x.unsqueeze(0)
    od, oh, ow = _normalize_adaptive_output_size(x, output_size, 3, "adaptive_avg_pool3d")
    if od == 0 or oh == 0 or ow == 0:
        shape = (int(x.shape[0]), int(x.shape[1]), od, oh, ow)
        empty = jt.zeros(shape, dtype=x.dtype)
        if x.requires_grad:
            empty = empty + x.sum() * 0
        return empty.squeeze(0) if unbatched else empty
    N, C, D, H, W = x.shape
    if C == 0:
        raise RuntimeError("adaptive_avg_pool3d(): Expected input to have non-zero size for non-batch dimensions")
    if D <= 0 or H <= 0 or W <= 0:
        raise ValueError(f"adaptive_avg_pool3d requires non-empty spatial dimensions, got {tuple(x.shape)}")
    if od == 1 and oh == 1 and ow == 1:
        y = x.reduce("mean", [2, 3, 4], keepdims=True)
        return y.squeeze(0) if unbatched else y
    if D >= od and H >= oh and W >= ow and D % od == 0 and H % oh == 0 and W % ow == 0:
        sd, sh, sw = D // od, H // oh, W // ow
        ksd, ksh, ksw = D - (od - 1) * sd, H - (oh - 1) * sh, W - (ow - 1) * sw
        xx = x.reindex([N, C, od, oh, ow, ksd, ksh, ksw], [
            "i0", "i1", f"i2*{sd}+i5", f"i3*{sh}+i6", f"i4*{sw}+i7",
        ])
        y = xx.reduce("mean", [5, 6, 7])
        return y.squeeze(0) if unbatched else y
    in_sizes = (D, H, W)
    out_sizes = (od, oh, ow)
    starts, lengths, max_ks = [], [], []
    with device_scope_like(x, prefer_reference=True):
        for in_s, out_s in zip(in_sizes, out_sizes):
            st = [(i * in_s) // out_s for i in range(out_s)]
            en = [((i + 1) * in_s + out_s - 1) // out_s for i in range(out_s)]
            ln = [e - s for s, e in zip(st, en)]
            starts.append(jt.array(st, dtype="int32"))
            lengths.append(jt.array(ln, dtype="int32"))
            max_ks.append(max(ln))
    extras = starts + lengths
    windowed = x.reindex(
        [N, C, od, oh, ow] + max_ks,
        ["i0", "i1", "@e0(i2) + i5", "@e1(i3) + i6", "@e2(i4) + i7"],
        extras=extras,
        overflow_conditions=["i5 >= @e3(i2)", "i6 >= @e4(i3)", "i7 >= @e5(i4)"],
        overflow_value=0,
    )
    counts = (
        lengths[0].reshape((1, 1, od, 1, 1))
        * lengths[1].reshape((1, 1, 1, oh, 1))
        * lengths[2].reshape((1, 1, 1, 1, ow))
    )
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        y = (windowed.float32().reduce("sum", [5, 6, 7]) / counts.float32()).cast(x.dtype)
    else:
        y = windowed.reduce("sum", [5, 6, 7]) / counts.cast(x.dtype)
    return y.squeeze(0) if unbatched else y


from .higher_order import seed_requires_grad


class _AdaptiveMean1x1(jt.Function):
    def execute(self, x):
        self._shape = tuple(x.shape)
        return jt.mean(x, [2, 3], keepdims=True)
    def grad(self, g):
        result = g.broadcast(self._shape)
        if not seed_requires_grad(g): return result.detach().stop_grad()
        return result


def _legacy_adaptive_avg_pool2d(x, *, output_size):
    if isinstance(output_size, int):
        oh = output_size
        ow = output_size
    elif hasattr(output_size, "__len__") and not isinstance(output_size, str):
        # tuple / list / jittor NanoVector (e.g. x.shape[2:] from a semantic head)
        oh = x.shape[2] if output_size[0] is None else int(output_size[0])
        ow = x.shape[3] if output_size[1] is None else int(output_size[1])
    else:
        raise TypeError(f"AdaptiveAvgPool2d only support int, tuple or list input. Not support {type(output_size)} yet.")
    if oh == 1 and ow == 1:
        return _AdaptiveMean1x1.apply(x)
    expect_rank(x, 4, "adaptive_avg_pool2d")
    N,C,H,W = x.shape
    sh = math.floor(H / oh)
    sw = math.floor(W / ow)
    ksh = H - (oh - 1) * sh
    ksw = W - (ow - 1) * sw
    h = (H-ksh)//sh+1
    w = (W-ksw)//sw+1
    xx = x.reindex([N,C,h,w,ksh,ksw], [
        "i0", # Nid
        "i1", # Cid
        f"i2*{sh}+i4", # Hid
        f"i3*{sw}+i5", # Wid
    ])
    return xx.reduce("mean", [4,5])


def _adaptive_max_pool2d_parameters(output_size, return_indices=False):
    p_output_size = output_size
    p_return_indices = return_indices
    return {
        "output_size": p_output_size,
        "return_indices": p_return_indices,
    }


def _adaptive_max_pool2d(x, *, output_size, return_indices):
    return _adaptive_max_pool_nd(x, output_size, 2, bool(return_indices), "adaptive_max_pool2d")


def _adaptive_avg_pool3d_parameters(output_size):
    p_output_size = _triple(output_size)
    return {
        "output_size": p_output_size,
    }


def _adaptive_avg_pool3d(x, *, output_size):
    return _adaptive_avg_pool3d_general(x, output_size)


def _adaptive_max_pool3d_parameters(output_size, return_indices=False):
    p_output_size = _triple(output_size)
    p_return_indices = return_indices
    return {
        "output_size": p_output_size,
        "return_indices": p_return_indices,
    }


def _adaptive_max_pool3d(x, *, output_size, return_indices):
    return _adaptive_max_pool_nd(x, output_size, 3, bool(return_indices), "adaptive_max_pool3d")
