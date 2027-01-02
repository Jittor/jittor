"""Functional tensor padding."""

import operator

from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import backend_op, dispatch_context, try_dispatch

_BACKEND_PAD4D = backend_op("pad4d")

from ..backends import hooks as _backend_hooks
from ._layout import channels_last_source, channels_last_view

_PAD_MODE_ID = {
    "constant": 0,
    "replicate": 1,
    "reflect": 2,
    "circular": 3,
}


def _concat_pad(x, left, right, mode, value):
    """Pad by slicing + broadcast + concat, without a reindex op.

    The ACL backend has no reindex kernel, so a replicate pad (the alias-free
    resampler's default) used to fall back to the host one call at a time.
    Every positive pad width is one concat of the edge slice broadcast to the
    pad width, or a constant fill; negative widths crop with a slice.
    """
    import jittor as jt

    result = x
    for axis in range(x.ndim):
        before = int(left[axis])
        after = int(right[axis])
        if before == 0 and after == 0:
            continue
        size = int(result.shape[axis])
        if before < 0 or after < 0:
            stop = size - (-after if after < 0 else 0)
            start = -before if before < 0 else 0
            if stop <= start:
                return None
            index = [slice(None)] * result.ndim
            index[axis] = slice(start, stop)
            before = max(before, 0)
            after = max(after, 0)
            result = result[tuple(index)]
            size = int(result.shape[axis])
        pieces = []
        for width, edge in ((before, 0), (after, 1)):
            if width == 0:
                continue
            if mode == "constant":
                shape = list(result.shape)
                shape[axis] = width
                fill = 0.0 if value is None else float(value)
                pieces.append(("fill", jt.full(shape, fill, dtype=result.dtype)))
            else:
                index = [slice(None)] * result.ndim
                index[axis] = slice(0, 1) if edge == 0 else slice(size - 1, size)
                shape = list(result.shape)
                shape[axis] = width
                pieces.append(("fill", result[tuple(index)].broadcast(shape)))
        if not pieces:
            continue
        ordered = []
        if before:
            ordered.append(pieces[0][1])
        ordered.append(result)
        if after:
            ordered.append(pieces[1][1] if before else pieces[0][1])
        result = jt.concat(ordered, axis)
    return result


def pad(x, padding=None, mode="constant", value=0, pad=None):
    import jittor as jt

    # Torch spells the amounts argument ``pad``; Jittor historically used
    # ``padding``. Keep both spellings on the canonical function.
    if padding is None:
        padding = pad
    pm = _PAD_MODE_ID.get(mode)
    if pm is None:
        raise jt.JittorValueError(
            f"pad: unsupported mode {mode!r}; expected one of 'constant', 'replicate', 'reflect', 'circular'"
        )
    plen = len(padding)
    x_ndim = x.ndim
    if (plen & 1) != 0 or (plen >> 1) > x_ndim:
        raise jt.JittorValueError(
            f"pad: padding length ({plen}) must be even and at most 2 * input.ndim ({2 * x_ndim}), "
            f"got padding={padding} for input shape {list(x.shape)}"
        )

    if mode != "constant":
        supported = 1 if x_ndim <= 3 else x_ndim - 2
        if plen // 2 != supported:
            raise NotImplementedError(
                f"Padding size {plen} is not supported for {x_ndim}D input tensor"
            )
        if (x_ndim == 2 and int(x.shape[0]) == 0) or (x_ndim >= 3 and int(x.shape[1]) == 0):
            raise RuntimeError(f"Expected non-zero batch/channel dimensions for {mode} padding, got {list(x.shape)}")
        spatial = tuple(int(v) for v in x.shape[-supported:])
        pairs = tuple(zip(padding[::2], padding[1::2]))
        if any(v == 0 for v in spatial):
            raise RuntimeError(
                f"Expected non-empty spatial dimensions for {mode} padding, got {list(x.shape)}"
            )
        for dim, (left, right) in zip(reversed(spatial), pairs):
            if mode == "reflect" and (left >= dim or right >= dim):
                raise RuntimeError("Padding size should be less than the corresponding input dimension")
            if mode == "circular" and (left > dim or right > dim):
                raise RuntimeError("Padding value causes wrapping around more than once.")

    # Fast exact-int normalization for common 2/4/6-element pad tuples/lists.
    if plen == 2 and type(padding[0]) is int and type(padding[1]) is int:
        pl, pr = padding[0], padding[1]
        if pl == 0 and pr == 0:
            return jt.core.ops.copy(x)
        widths = (pl, pr)
    elif (plen == 4 and type(padding[0]) is int and type(padding[1]) is int
          and type(padding[2]) is int and type(padding[3]) is int):
        pl, pr, pt, pb_pad = padding[0], padding[1], padding[2], padding[3]
        if pl == 0 and pr == 0 and pt == 0 and pb_pad == 0:
            return jt.core.ops.copy(x)
        widths = (pl, pr, pt, pb_pad)
    elif (plen == 6 and type(padding[0]) is int and type(padding[1]) is int
          and type(padding[2]) is int and type(padding[3]) is int
          and type(padding[4]) is int and type(padding[5]) is int):
        pl, pr, pt, pb_pad, pd0, pd1 = padding[0], padding[1], padding[2], padding[3], padding[4], padding[5]
        if pl == 0 and pr == 0 and pt == 0 and pb_pad == 0 and pd0 == 0 and pd1 == 0:
            return jt.core.ops.copy(x)
        widths = (pl, pr, pt, pb_pad, pd0, pd1)
    else:
        widths = []
        for width in padding:
            if isinstance(width, bool):
                raise TypeError("pad widths must be integers, not bool")
            if isinstance(width, jt.Var):
                # Var.__index__ historically truncates floating point values.
                # Guard it here without changing the global tensor protocol.
                integral = dtype_name(width.dtype) in ("int8", "uint8", "int16", "int32", "int64")
                if not integral or width.numel() != 1:
                    raise TypeError("pad tensor widths must contain exactly one integer")
            widths.append(operator.index(width))
        if all(w == 0 for w in widths):
            # Avoid emitting a scalar multi-axis ReindexOp with overflow checks
            # for a no-op pad while preserving PyTorch's non-aliasing copy contract.
            return jt.core.ops.copy(x)

    # Single-path CUDA pad for 3D (len 2), 4D (len 2/4), and 5D (len 2/4/6).
    # Keep channels-last 4D constant pad eligible for NHWC storage-order reindex.
    if 3 <= x_ndim <= 5 and plen <= (x_ndim - 2) * 2:
        x_shape = x.shape
        may_be_nhwc_const = (
            pm == 0 and x_ndim == 4
            and (not x._storage_is_contiguous() or x_shape[1] == 1 or (x_shape[2] == 1 and x_shape[3] == 1))
        )
        if not may_be_nhwc_const:
            pl = widths[0]
            pr = widths[1]
            pt = widths[2] if plen >= 4 else 0
            pb_pad = widths[3] if plen >= 4 else 0
            pd0 = widths[4] if plen == 6 else 0
            pd1 = widths[5] if plen == 6 else 0
            if pl >= 0 and pr >= 0 and pt >= 0 and pb_pad >= 0 and pd0 >= 0 and pd1 >= 0:
                in_w = int(x_shape[x_ndim - 1])
                in_h = int(x_shape[x_ndim - 2]) if x_ndim >= 4 else 1
                in_d = int(x_shape[2]) if x_ndim == 5 else 1
                if pm == 0:
                    pad_ok = True
                elif pm == 1:
                    pad_ok = (in_w > 0 and in_h > 0 and in_d > 0)
                elif pm == 2:
                    pad_ok = (
                        pl < in_w and pr < in_w
                        and (x_ndim < 4 or (pt < in_h and pb_pad < in_h))
                        and (x_ndim < 5 or (pd0 < in_d and pd1 < in_d))
                    )
                else:
                    pad_ok = (
                        in_w > 0 and pl <= in_w and pr <= in_w
                        and (x_ndim < 4 or (in_h > 0 and pt <= in_h and pb_pad <= in_h))
                        and (x_ndim < 5 or (in_d > 0 and pd0 <= in_d and pd1 <= in_d))
                    )
                if pad_ok:
                    fill = 0.0 if value is None else float(value)
                    if x_ndim == 5:
                        res = _BACKEND_PAD4D(x, pl, pr, pt, pb_pad, pm, fill, pd0, pd1)
                    else:
                        res = _BACKEND_PAD4D(x, pl, pr, pt, pb_pad, pm, fill)
                    if res is not None:
                        return res

    padding = list(widths) if type(widths) is not list else widths
    left = [0] * (x_ndim - plen // 2) + padding[::2][::-1]
    right = [0] * (x_ndim - plen // 2) + padding[1::2][::-1]

    if mode == "constant":
        acl_pad = _backend_hooks.acl_constant_pad
        if acl_pad is not None:
            result = acl_pad(x, padding, value)
            if result is not None:
                return result

    if mode in ("reflect", "replicate", "circular"):
        result = try_dispatch("nn.spatial_pad", x, padding, mode)
        if result is not None:
            return result

    backend = dispatch_context(x).backend if mode in ("constant", "replicate", "circular") else None
    if backend == "acl":
        if mode == "circular" and all(w >= 0 for w in padding):
            cur = x
            ok = True
            for axis in range(cur.ndim - 1, -1, -1):
                pl, pr = left[axis], right[axis]
                if pl == 0 and pr == 0:
                    continue
                sz = int(cur.shape[axis])
                if sz <= 0 or pl > sz or pr > sz:
                    ok = False
                    break
                parts = []
                if pl > 0:
                    sl = [slice(None)] * cur.ndim
                    sl[axis] = slice(sz - pl, sz)
                    parts.append(cur[tuple(sl)])
                parts.append(cur)
                if pr > 0:
                    sr = [slice(None)] * cur.ndim
                    sr[axis] = slice(0, pr)
                    parts.append(cur[tuple(sr)])
                cur = jt.concat(parts, dim=axis)
            if ok:
                return cur
        else:
            result = _concat_pad(x, left, right, mode, value)
            if result is not None:
                return result

    # Spatial padding can run in storage order, keeping the channel axis
    # contiguous for the next convolution.
    source = (channels_last_source(x)
              if backend == "cuda" and mode == "constant" and plen <= 4 else None)
    if source is None and pm == 0 and x_ndim == 4 and plen <= 4 and all(w >= 0 for w in padding):
        pl = padding[0]
        pr = padding[1]
        pt = padding[2] if plen == 4 else 0
        pb_pad = padding[3] if plen == 4 else 0
        res = _BACKEND_PAD4D(x, pl, pr, pt, pb_pad, 0, 0.0 if value is None else float(value))
        if res is not None:
            return res
    if source is not None:
        x = source
        left = [left[i] for i in (0, 2, 3, 1)]
        right = [right[i] for i in (0, 2, 3, 1)]

    out_dims = []
    out_shape = []
    for index, size, before, after in zip(range(x.ndim), x.shape, left, right):
        out_shape.append(int(size) + int(before) + int(after))
        # Widths may be negative (cropping). Parenthesize numeric operands:
        # an unquoted i2-<before=-5> becomes i2--5, a C++ decrement token.
        if mode == "constant":
            out_dims.append("i{}-({})".format(index, before))
        elif mode == "replicate":
            out_dims.append(
                "i{0}<({1}) ? 0 : i{0} > ({2}) ? ({3}) : i{0}-({1})".format(
                    index, before, size + before - 1, size - 1
                )
            )
        elif mode == "reflect":
            out_dims.append(
                "i{0}<({1}) ? ({1})-i{0} : i{0} > ({2}) ? ({3})-i{0} : i{0}-({1})".format(
                    index,
                    before,
                    size + before - 1,
                    2 * (size - 1) + before,
                )
            )
        else:
            c0 = max(0, -int(before))
            c1 = int(size) - max(0, -int(after))
            span = c1 - c0
            p_left = max(0, int(before))
            if span <= 0:
                out_dims.append("0")
            else:
                out_dims.append(
                    "({0})+((((i{1}-({2}))%({3}))+({3}))%({3}))".format(
                        c0, index, p_left, span
                    )
                )

    overflow_val = 0.0 if value is None else float(value)
    result = x.reindex(out_shape, out_dims, overflow_value=overflow_val)
    return channels_last_view(result) if source is not None else result


__all__ = ["pad"]
