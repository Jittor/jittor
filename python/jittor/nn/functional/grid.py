"""Affine-grid construction and grid-sampling operations."""

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like

import jittor as jt
import numpy as np

from .interpolation import _bicubic, _interpolate
from ..._runtime.dispatch import backend_op, dispatch_context, register_kernel, select_kernel, try_dispatch

_BACKEND_GRID_SAMPLE = backend_op("grid_sample")
_BACKEND_AFFINE_GRID = backend_op("affine_grid")
_GS_MODE_MAP = {"bilinear": 0, "nearest": 1}
_GS_PAD_MAP = {"zeros": 0, "border": 1, "reflection": 2}
_CAPTURE_GS_HELPER = None


def _get_capture_gs_helper():
    global _CAPTURE_GS_HELPER
    if _CAPTURE_GS_HELPER is None:
        from jittor.backends.cuda.kernels.nn.grid_sample_cuda import (
            _grid_sample_capture_bilinear,
            _supports_capture_bilinear,
        )
        _CAPTURE_GS_HELPER = (_supports_capture_bilinear, _grid_sample_capture_bilinear)
    return _CAPTURE_GS_HELPER


def grid_sample_v0(input, grid, mode="bilinear", padding_mode="zeros"):
    r"""
    Given an input and a flow-field grid, computes the output using input values and pixel locations from grid.

    grid specifies the sampling pixel locations normalized by the input spatial dimensions. Therefore, it should have most values in the range of [-1, 1]. For example, values x = -1, y = -1 is the left-top pixel of input, and values x = 1, y = 1 is the right-bottom pixel of input.

    Args:

        [in] input (var): the source input var, whose shape is (N, C, Hi, Wi)

        [in] grid (var): the pixel locations, whose shape is (N, Ho, Wo, 2)

        [in] mode (string): the interpolate way, default: bilinear.

        [in] padding_mode (string): the padding way, default: zeros.

        [out] output (var): the output var, whose shape is (N, C, Ho, Wo)

    Example:

        >>> x = jt.array([[[[1,2],[3,4]]]])
        >>> print(x)
        [[[[1 2]
        [3 4]]]]

        >>> grid = jt.array([[[[0.5, 0.5]]]])
        >>> print(x.shape, grid.shape)
        [1,1,2,2,], [1,1,2,2,]

        >>> nn.grid_sample(x, grid)
        [[[[3.25]]]]
    """
    if padding_mode != "zeros":
        raise jt.JittorValueError(
            f"grid_sample_v0 only supports padding_mode='zeros', got {padding_mode!r}"
        )
    if len(input.shape) != 4 or len(grid.shape) != 4:
        raise jt.JittorShapeError(
            f"grid_sample_v0 expects 4-D input and 4-D grid, got input {list(input.shape)} and grid {list(grid.shape)}"
        )
    Ni, Ci, Hi, Wi = input.shape
    No, Ho, Wo, D = grid.shape
    if D != 2:
        raise jt.JittorShapeError(
            f"grid_sample_v0 expects grid last dim to be 2, got grid shape {list(grid.shape)}"
        )
    if Ni != No:
        raise jt.JittorShapeError(
            f"grid_sample_v0 expects matching batch sizes, got input {list(input.shape)} and grid {list(grid.shape)}"
        )

    nid, cid, hid, wid = jt.index((Ni, Ci, Ho, Wo))
    x = ((grid[:, :, :, 1].unsqueeze(1).repeat([1, Ci, 1, 1]) + 1) / 2) * (Hi - 1)
    y = ((grid[:, :, :, 0].unsqueeze(1).repeat([1, Ci, 1, 1]) + 1) / 2) * (Wi - 1)
    return _interpolate(input, x, y, (nid, cid), mode)


def linspace_from_neg_one(grid, num_steps, align_corners):
    if num_steps <= 0:
        return jt.array([], dtype=grid.dtype)
    if num_steps == 1:
        return jt.zeros((1,), dtype=grid.dtype)
    # Build coordinates directly on the target device with jt.index instead of
    # np.linspace (which forces a host-to-device copy on every affine_grid call).
    idx = jt.index((num_steps,), dim=0).cast(grid.dtype)
    step = 2.0 / (num_steps - 1)
    ra = idx * step - 1.0
    if not align_corners:
        ra = ra * ((num_steps - 1) / num_steps)
    if ra.dtype != grid.dtype:
        ra = ra.cast(grid.dtype)
    return ra


def _make_base_grid_4d_acl(theta, N, C, H, W, align_corners):
    x = jt.nn.linspace_from_neg_one(theta, W, align_corners)
    x = x.reshape(1, 1, W, 1).broadcast((N, H, W, 1))
    y = jt.nn.linspace_from_neg_one(theta, H, align_corners)
    y = y.reshape(1, H, 1, 1).broadcast((N, H, W, 1))
    one = jt.ones((N, H, W, 1), dtype=theta.dtype)
    return jt.concat((x, y, one), dim=-1)


def _make_base_grid_4d(theta, N, C, H, W, align_corners):
    return _make_base_grid_4d_acl(theta, N, C, H, W, align_corners)


def _make_base_grid_5d_acl(theta, N, C, D, H, W, align_corners):
    x = jt.nn.linspace_from_neg_one(theta, W, align_corners)
    x = x.reshape(1, 1, 1, W, 1).broadcast((N, D, H, W, 1))
    y = jt.nn.linspace_from_neg_one(theta, H, align_corners)
    y = y.reshape(1, 1, H, 1, 1).broadcast((N, D, H, W, 1))
    z = jt.nn.linspace_from_neg_one(theta, D, align_corners)
    z = z.reshape(1, D, 1, 1, 1).broadcast((N, D, H, W, 1))
    one = jt.ones((N, D, H, W, 1), dtype=theta.dtype)
    return jt.concat((x, y, z, one), dim=-1)


def _make_base_grid_5d(theta, N, C, D, H, W, align_corners):
    return _make_base_grid_5d_acl(theta, N, C, D, H, W, align_corners)


register_kernel("nn.base_grid_4d", "*", _make_base_grid_4d)
register_kernel("nn.base_grid_4d", "acl", _make_base_grid_4d_acl)
register_kernel("nn.base_grid_5d", "*", _make_base_grid_5d)
register_kernel("nn.base_grid_5d", "acl", _make_base_grid_5d_acl)


def make_base_grid_4D(theta, N, C, H, W, align_corners):
    kernel = select_kernel("nn.base_grid_4d", theta)
    with device_scope_like(theta):
        return kernel(theta, N, C, H, W, align_corners)


def make_base_grid_5D(theta, N, C, D, H, W, align_corners):
    kernel = select_kernel("nn.base_grid_5d", theta)
    with device_scope_like(theta):
        return kernel(theta, N, C, D, H, W, align_corners)


def affine_grid_generator_4D(theta, N, C, H, W, align_corners):
    if int(theta.shape[0]) == int(N):
        res = _BACKEND_AFFINE_GRID(theta, int(H), int(W), bool(align_corners))
        if res is not None:
            return res
    fast = try_dispatch("nn.affine_grid_4d", theta, N, C, H, W, align_corners)
    if fast is not None:
        return fast
    base_grid = jt.nn.make_base_grid_4D(theta, N, C, H, W, align_corners)
    grid = jt.nn.bmm(base_grid.reshape(N, H * W, 3), theta.transpose(0, 2, 1))
    return grid.reshape(N, H, W, 2)


def affine_grid_generator_5D(theta, N, C, D, H, W, align_corners):
    base_grid = jt.nn.make_base_grid_5D(theta, N, C, D, H, W, align_corners)
    grid = jt.nn.bmm(base_grid.reshape(N, D * H * W, 4), theta.transpose(0, 2, 1))
    return grid.reshape(N, D, H, W, 3)


def affine_grid(theta, size, align_corners=False):
    theta_dtype = _jittor_dtype_name(theta.dtype)
    if theta_dtype not in ("float", "float16", "bfloat16", "float32", "float64"):
        raise jt.JittorTypeError(
            f"affine_grid expects floating-point theta, got dtype {theta_dtype}"
        )
    if len(size) not in (4, 5):
        raise jt.JittorValueError(
            f"affine_grid only supports 4-D (N, C, H, W) or 5-D (N, C, D, H, W) size, got {list(size)}"
        )
    if min(size) <= 0:
        raise jt.JittorValueError(
            f"affine_grid expects all dimensions of size to be positive, got {list(size)}"
        )
    if len(size) == 4:
        if not (theta.ndim == 3 and theta.shape[-2] == 2 and theta.shape[-1] == 3):
            raise jt.JittorShapeError(
                f"affine_grid expects theta of shape [N, 2, 3] for 4-D size {list(size)}, got {list(theta.shape)}"
            )
        return jt.nn.affine_grid_generator_4D(
            theta, size[0], size[1], size[2], size[3], align_corners
        )
    if len(size) == 5:
        if not (theta.ndim == 3 and theta.shape[-2] == 3 and theta.shape[-1] == 4):
            raise jt.JittorShapeError(
                f"affine_grid expects theta of shape [N, 3, 4] for 5-D size {list(size)}, got {list(theta.shape)}"
            )
        return jt.nn.affine_grid_generator_5D(
            theta, size[0], size[1], size[2], size[3], size[4], align_corners
        )


def grid_sampler_unnormalize(coord, size, align_corners):
    if align_corners:
        # unnormalize coord from [-1, 1] to [0, size - 1]
        return ((coord + 1) / 2) * (size - 1)
    # unnormalize coord from [-1, 1] to [-0.5, size - 0.5]
    return ((coord + 1) * size - 1) / 2


def clip_coordinates(x, clip_limit):
    return jt.clamp(x, min_v=0, max_v=clip_limit - 1)


def reflect_coordinates(x, twice_low, twice_high):
    if twice_low == twice_high:
        return jt.zeros_like(x)
    m = twice_low / 2
    span = (twice_high - twice_low) / 2
    x = (x - m).abs()
    # `fmod` returns same sign as `in`, which is positive after the `fabs` above.
    extra = x.mod(span)
    flips = (x / span).floor_int()
    result1 = extra + m
    result2 = span - extra + m
    con = flips % 2 == 0
    not_con = flips % 2 != 0
    result1[not_con] = 0.0
    result2[con] = 0.0
    return result1 + result2


def grid_sampler_compute_source_index(coord, size, padding_mode, align_corners):
    # ATen treats NaN grid coordinates as the -1 normalized coordinate.  The
    # explicit finite mapping is required before clamp/reflect because those
    # operations otherwise propagate NaN and backend-specific integer casts of
    # infinities can select arbitrary elements.
    if padding_mode in ("border", "reflection"):
        coord = jt.ternary(coord != coord, -1.0, coord)
        # Fold infinities to the first finite point of the reflection period.
        # This keeps the mapping bounded for every spatial size and avoids the
        # backend-dependent integer overflow of large sentinels.
        if padding_mode == "reflection":
            # A whole number of reflection periods is finite and preserves the
            # same folded boundary as the ATen CPU kernel for every size.
            periods = float(2 * size * (1 << 24))
            low, high = -periods, periods
        else:
            low, high = -1.0, 1.0
        coord = jt.ternary(coord == float("inf"), high, coord)
        coord = jt.ternary(coord == float("-inf"), low, coord)
    coord = jt.nn.grid_sampler_unnormalize(coord, size, align_corners)
    if padding_mode == "border":
        # clip coordinates to image borders
        coord = jt.nn.clip_coordinates(coord, size)
    elif padding_mode == "reflection":
        # reflect coordinates by image borders
        if align_corners:
            coord = jt.nn.reflect_coordinates(coord, 0, 2 * (size - 1))
        else:
            coord = jt.nn.reflect_coordinates(coord, -1, 2 * size - 1)
        # clip coordinates to image borders
        coord = jt.nn.clip_coordinates(coord, size)
    return coord


class _AttachZeroGridGrad(jt.Function):
    def execute(self, out, grid):
        self._grid_shape = grid.shape
        self._grid_dtype = grid.dtype
        # A detached image gives reindex a stopped output. Keep the custom
        # backward reachable without doing arithmetic on grid (possibly NaN).
        if out.is_stop_grad() and not jt.flags.no_grad:
            return out.detach().start_grad()
        return out

    def grad(self, grad_out):
        with device_scope_like(grad_out):
            return grad_out, jt.zeros(self._grid_shape, self._grid_dtype)


def grid_sampler_3d(X, grid, mode, padding_mode, align_corners):
    N = X.shape[0]
    C = X.shape[1]
    inp_D = X.shape[2]
    inp_H = X.shape[3]
    inp_W = X.shape[4]

    D = grid.shape[1]
    H = grid.shape[2]
    W = grid.shape[3]
    x = grid[:, :, :, :, 0]
    y = grid[:, :, :, :, 1]
    z = grid[:, :, :, :, 2]
    shape = [N, C, D, H, W]
    with device_scope_like(X):
        cid = jt.index(shape, dim=1)
        nid = jt.index(shape, dim=0)

    x = jt.nn.grid_sampler_compute_source_index(x, inp_W, padding_mode, align_corners)
    y = jt.nn.grid_sampler_compute_source_index(y, inp_H, padding_mode, align_corners)
    z = jt.nn.grid_sampler_compute_source_index(z, inp_D, padding_mode, align_corners)
    xid = x.reindex(shape, ["i0", "i2", "i3", "i4"])
    yid = y.reindex(shape, ["i0", "i2", "i3", "i4"])
    zid = z.reindex(shape, ["i0", "i2", "i3", "i4"])

    if mode == "nearest":
        # Sampling at a half-integer coordinate selects the even index.
        out = X.reindex([nid, cid, zid.round().int32(), yid.round().int32(), xid.round().int32()])
        if not grid.is_stop_grad():
            out = _AttachZeroGridGrad.apply(out, grid)
        return out
    if mode == "bilinear":
        fx, fy, fz = xid.floor_int(), yid.floor_int(), zid.floor_int()
        cx, cy, cz = fx + 1, fy + 1, fz + 1
        dx, dy, dz = xid - fx, yid - fy, zid - fz
        dnx, dny, dnz = cx - xid, cy - yid, cz - zid
        a = X.reindex([nid, cid, fz, fy, fx])
        b = X.reindex([nid, cid, cz, fy, fx])
        c = X.reindex([nid, cid, fz, cy, fx])
        d = X.reindex([nid, cid, fz, fy, cx])
        e = X.reindex([nid, cid, fz, cy, cx])
        f = X.reindex([nid, cid, cz, fy, cx])
        g = X.reindex([nid, cid, cz, cy, fx])
        h = X.reindex([nid, cid, cz, cy, cx])
        return (
            a * dnx * dny * dnz
            + b * dnx * dny * dz
            + c * dnx * dy * dnz
            + d * dx * dny * dnz
            + e * dx * dy * dnz
            + f * dx * dny * dz
            + g * dnx * dy * dz
            + h * dx * dy * dz
        )


def _cubic_taps(coordinate, length, shape, padding_mode, align_corners):
    # Compute the weights on the unpadded grid. Clamping or reflecting the
    # coordinate before interpolation would change both values and gradients.
    source = grid_sampler_unnormalize(coordinate, length, align_corners)
    source = source.reindex(shape, ["i0", "i2", "i3"])
    left = source.floor()
    delta = source - left
    weights = (_bicubic(delta + 1, -0.75, 2), _bicubic(delta, -0.75, 1),
               _bicubic(1 - delta, -0.75, 1), _bicubic(2 - delta, -0.75, 2))
    left64 = left.float64() if (padding_mode == "reflection" and length > 1) else None
    taps = []
    for offset, weight in zip((-1, 0, 1, 2), weights):
        if padding_mode == "border" or (padding_mode == "reflection" and length == 1):
            coord = left + float(offset)
            index = jt.minimum(jt.maximum(coord, 0.0), float(length - 1)).int32()
        elif padding_mode == "reflection":
            # Without corner alignment, both edge pixels repeat at each turn.
            # Promote `left` to float64 BEFORE adding tap offsets so +/- 1
            # neighbors beyond 2**24 never round back to `left` (which would
            # corrupt bicubic grid gradients). Fold exact integers in int64 up
            # to 2**52 and use float64 fmod beyond 2**52 without cancellation.
            edge = 0 if align_corners else 1
            period_i = 2 * (length - 1 + edge)
            coord64 = left64 + float(offset)
            safe_i64 = (coord64 >= -4503599627370496.0) & (coord64 <= 4503599627370496.0)
            ci = jt.ternary(safe_i64, coord64, 0.0).int64()
            raw_i = jt.ternary(ci < 0, -ci - edge, ci)
            folded_exact = (raw_i % period_i).int32()
            period_f = float(period_i)
            raw_f = jt.ternary(coord64 < 0.0, -coord64 - float(edge), coord64)
            folded_f = jt.mod(raw_f, period_f)
            folded_large = jt.minimum(jt.maximum(folded_f.int32(), 0), period_i - 1)
            folded_i = jt.ternary(safe_i64, folded_exact, folded_large)
            index = jt.minimum(folded_i, period_i - edge - folded_i)
        else:
            coord = left + float(offset)
            # zeros padding: map any out-of-range coordinate to -1 before int32
            # narrowing so huge coordinates cannot wrap back into [0, length).
            in_range = (coord >= 0.0) & (coord < float(length))
            index = jt.ternary(in_range, coord, -1.0).int32()
        taps.append((index, weight))
    return taps


def grid_sampler_2d(X, grid, mode, padding_mode, align_corners):
    N = X.shape[0]
    C = X.shape[1]
    inp_H = X.shape[2]
    inp_W = X.shape[3]

    H = grid.shape[1]
    W = grid.shape[2]
    x = grid[:, :, :, 0]
    y = grid[:, :, :, 1]
    shape = [N, C, H, W]
    with device_scope_like(X):
        cid = jt.index(shape, dim=1)
        nid = jt.index(shape, dim=0)

    if mode == "bicubic":
        xs = _cubic_taps(x, inp_W, shape, padding_mode, align_corners)
        ys = _cubic_taps(y, inp_H, shape, padding_mode, align_corners)
        return sum(wy * sum(wx * X.reindex([nid, cid, iy, ix], overflow_value=0.0)
                            for ix, wx in xs) for iy, wy in ys)

    x = jt.nn.grid_sampler_compute_source_index(x, inp_W, padding_mode, align_corners)
    y = jt.nn.grid_sampler_compute_source_index(y, inp_H, padding_mode, align_corners)
    xid = x.reindex(shape, ["i0", "i2", "i3"])
    yid = y.reindex(shape, ["i0", "i2", "i3"])

    if mode == "nearest":
        # Sampling at a half-integer coordinate selects the even index.
        out = X.reindex([nid, cid, yid.round().int32(), xid.round().int32()])
        if not grid.is_stop_grad():
            out = _AttachZeroGridGrad.apply(out, grid)
        return out
    if mode == "bilinear":
        # xid,yid = (xid+0.00001),(yid+0.00001)
        fx, fy = xid.floor_int(), yid.floor_int()
        cx, cy = fx + 1, fy + 1
        dx, dy = xid - fx, yid - fy
        dnx, dny = cx - xid, cy - yid

        a = X.reindex([nid, cid, fy, fx], overflow_value=0.0)
        b = X.reindex([nid, cid, cy, fx], overflow_value=0.0)
        c = X.reindex([nid, cid, fy, cx], overflow_value=0.0)
        d = X.reindex([nid, cid, cy, cx], overflow_value=0.0)
        return a * dnx * dny + b * dnx * dy + c * dx * dny + d * dx * dy


def grid_sampler(X, grid, mode, padding_mode, align_corners):
    if X.dtype != grid.dtype:
        raise jt.JittorTypeError(
            f"grid_sample expects input and grid to have the same dtype, got "
            f"{_jittor_dtype_name(X.dtype)} and {_jittor_dtype_name(grid.dtype)}"
        )
    if not ((X.ndim == 4 or X.ndim == 5) and X.ndim == grid.ndim):
        raise jt.JittorShapeError(
            f"grid_sample expects both input and grid to be 4-D or 5-D, got "
            f"input {list(X.shape)} and grid {list(grid.shape)}"
        )
    if X.shape[0] != grid.shape[0] or grid.shape[-1] != X.ndim - 2:
        raise jt.JittorShapeError(
            f"grid_sample expects matching batch size and grid last dim {X.ndim - 2}, got "
            f"input {list(X.shape)} and grid {list(grid.shape)}"
        )
    if mode == "bicubic" and X.ndim != 4:
        raise jt.JittorValueError("grid_sample mode='bicubic' only supports 4-D input")
    if any(int(s) <= 0 for s in X.shape[2:]):
        raise RuntimeError(
            f"grid_sampler(): expected input to have non-empty spatial dimensions, "
            f"but input has sizes {list(X.shape)}"
        )
    if X.shape[0] == 0 or X.shape[1] == 0 or any(int(s) == 0 for s in grid.shape[1:-1]):
        out_shape = (int(X.shape[0]), int(X.shape[1])) + tuple(int(s) for s in grid.shape[1:-1])
        zero_x = X.reshape((-1,))[:0].sum().cast(X.dtype)
        zero_g = grid.reshape((-1,))[:0].sum().cast(X.dtype)
        return (zero_x + zero_g).broadcast(out_shape)
    if X.numel() <= 0:
        raise jt.JittorShapeError(
            f"grid_sample expects non-empty input, got input shape {list(X.shape)}"
        )
    if X.ndim == 4:
        return jt.nn.grid_sampler_2d(X, grid, mode, padding_mode, align_corners)
    return jt.nn.grid_sampler_3d(X, grid, mode, padding_mode, align_corners)


def grid_sample(
    input,
    grid,
    mode="bilinear",
    padding_mode="zeros",
    align_corners=False,
):
    if mode not in ("bilinear", "nearest", "bicubic"):
        raise jt.JittorValueError(
            f"grid_sample mode must be 'bilinear', 'nearest' or 'bicubic', got {mode!r}"
        )
    if padding_mode not in ("zeros", "border", "reflection"):
        raise jt.JittorValueError(
            f"grid_sample padding_mode must be 'zeros', 'border' or 'reflection', got {padding_mode!r}"
        )
    # The backend opcode encodes only nearest and bilinear. Other modes
    # still consult the public kernel registry before portable evaluation.
    if (mode in _GS_MODE_MAP and input.ndim == 4 and grid.ndim == 4 and input.dtype == grid.dtype
            and input.shape[0] == grid.shape[0] and grid.shape[3] == 2
            and input.shape[0] > 0 and input.shape[1] > 0
            and input.shape[2] > 0 and input.shape[3] > 0
            and grid.shape[1] > 0 and grid.shape[2] > 0):
        if (jt.flags.no_grad and mode == "bilinear" and padding_mode == "zeros"
                and type(align_corners) is bool and 1 <= int(grid.shape[2]) <= 8):
            supports_cap, run_cap = _get_capture_gs_helper()
            if supports_cap(input, grid, mode, padding_mode, align_corners):
                with device_scope_like(input):
                    return run_cap(input, grid, mode, padding_mode, align_corners)
        res = _BACKEND_GRID_SAMPLE(
            input, grid, _GS_MODE_MAP[mode], _GS_PAD_MAP[padding_mode], bool(align_corners)
        )
        if res is not None:
            return res
    kernel = select_kernel("nn.grid_sample", input, grid, mode, padding_mode, align_corners)
    if kernel is not None:
        return kernel(input, grid, mode, padding_mode, align_corners)
    if mode == "bicubic":
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            if input.dtype == grid.dtype and _jittor_dtype_name(input.dtype) in ("float16", "bfloat16"):
                return grid_sampler(input.float32(), grid.float32(), mode, padding_mode, align_corners).cast(input.dtype)
            return grid_sampler(input, grid, mode, padding_mode, align_corners)
    # ROCm 2-D bilinear interpolation uses FP32 opmath for low-precision
    # operands. Rounding normalized coordinates and each interpolation weight
    # separately to half/BF16 can move the sample by a fraction of a pixel,
    # even with exact input values. Widen once, keep the differentiable FP32
    # sampler (including its gradient accumulation), then cast the result once.
    if (mode == "bilinear" and input.ndim == grid.ndim == 4
            and input.dtype == grid.dtype
            and _jittor_dtype_name(input.dtype) in ("float16", "bfloat16")
            and dispatch_context(input, grid).backend == "rocm"):
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            return grid_sample(input.float32(), grid.float32(), mode,
                               padding_mode, align_corners).cast(input.dtype)
    return jt.nn.grid_sampler(input, grid, mode, padding_mode, align_corners)


__all__ = [
    "affine_grid",
    "affine_grid_generator_4D",
    "affine_grid_generator_5D",
    "clip_coordinates",
    "grid_sample",
    "grid_sample_v0",
    "grid_sampler",
    "grid_sampler_2d",
    "grid_sampler_3d",
    "grid_sampler_compute_source_index",
    "grid_sampler_unnormalize",
    "linspace_from_neg_one",
    "make_base_grid_4D",
    "make_base_grid_5D",
    "reflect_coordinates",
]
