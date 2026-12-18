"""Functional tensor padding."""

import operator

from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import backend_op, dispatch_context

_BACKEND_PAD4D = backend_op("pad4d")
_PAD_ND_CUDA = None


def _get_pad_nd_cuda():
    global _PAD_ND_CUDA
    if _PAD_ND_CUDA is None:
        from jittor.backends.cuda.kernels.nn.pad_nd_cuda import _pad_nd_cuda
        _PAD_ND_CUDA = _pad_nd_cuda
    return _PAD_ND_CUDA

from ..backends import hooks as _backend_hooks
from ._layout import channels_last_source, channels_last_view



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
                pieces.append(("fill", jt.full(shape, float(value), dtype=result.dtype)))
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
    if mode not in ("constant", "replicate", "reflect", "circular"):
        raise jt.JittorValueError(
            f"pad: unsupported mode {mode!r}; expected one of 'constant', 'replicate', 'reflect', 'circular'"
        )
    if len(padding) % 2 != 0 or len(padding) // 2 > x.ndim:
        raise jt.JittorValueError(
            f"pad: padding length ({len(padding)}) must be even and at most 2 * input.ndim ({2 * x.ndim}), "
            f"got padding={padding} for input shape {list(x.shape)}"
        )

    # Widths are shape metadata. Normalize before either backend dispatch or
    # reindex expression construction; formatting a Var is not an index, and
    # the ACL constant-pad route deliberately accepts integer widths only.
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
    padding = widths
    left = [0] * (x.ndim - len(padding) // 2) + padding[::2][::-1]
    right = [0] * (x.ndim - len(padding) // 2) + padding[1::2][::-1]
    if all(w == 0 for w in padding):
        # Avoid emitting a scalar multi-axis ReindexOp with overflow checks
        # for a no-op pad while preserving PyTorch's non-aliasing copy contract.
        return jt.core.ops.copy(x)

    if mode == "constant":
        acl_pad = _backend_hooks.acl_constant_pad
        if acl_pad is not None:
            result = acl_pad(x, padding, value)
            if result is not None:
                return result

    if mode in ("reflect", "replicate", "circular"):
        from ..._runtime.dispatch import try_dispatch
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
              if backend == "cuda" and mode == "constant" and len(padding) <= 4 else None)
    if (
        source is None
        and x.ndim == 4
        and len(padding) in (2, 4)
        and all(w >= 0 for w in padding)
    ):
        pl = int(padding[0])
        pr = int(padding[1])
        pt = int(padding[2]) if len(padding) == 4 else 0
        pb_pad = int(padding[3]) if len(padding) == 4 else 0
        in_h = int(x.shape[2])
        in_w = int(x.shape[3])
        pad_ok = (
            mode == "constant"
            or (mode == "replicate" and in_h > 0 and in_w > 0)
            or (mode == "reflect" and pl < in_w and pr < in_w and pt < in_h and pb_pad < in_h)
            or (
                mode == "circular"
                and in_h > 0 and in_w > 0
                and pl <= in_w and pr <= in_w and pt <= in_h and pb_pad <= in_h
            )
        )
        if pad_ok:
            _pm = 0 if mode == "constant" else (1 if mode == "replicate" else (2 if mode == "reflect" else 3))
            res = _BACKEND_PAD4D(x, pl, pr, pt, pb_pad, _pm, 0.0 if value is None else float(value))
            if res is not None:
                return res
    if source is None and x.ndim in (3, 5) and all(w >= 0 for w in padding):
        res = _get_pad_nd_cuda()(x, padding, mode, value)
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
