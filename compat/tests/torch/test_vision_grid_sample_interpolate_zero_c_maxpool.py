"""Spatial operator regressions #19436–#19439, checked against PyTorch 2.11."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from _device_assertions import require_physical_device, require_residency


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    return require_physical_device(request.param)


def _array(t):
    return t.detach().cpu().numpy()


_GRID = [[-.75, -.5], [0., .25], [.6, -.9], [1., 1.], [-1.1, .3], [.5, .5]]
_IN_RANGE = [[.1, .2], [-.4, .6], [0., -.5], [.2, .3], [.7, -.2], [-.6, .4]]
_VOLUME = [[-.5, -.25, 0.], [.5, .25, -.5], [1., -1., .5], [0., 0., 0.],
           [.25, .5, -.75], [-.25, -.5, .75], [.1, .2, .3], [-.1, -.2, -.3]]


def _sample(device, coords, padding, mode, x_grad=False, grid_grad=True):
    volume = coords is _VOLUME
    shape = (1, 1, 3, 4, 5) if volume else (1, 2, 4, 5)
    grid_shape = (1, 2, 2, 2, 3) if volume else (1, 2, 3, 2)
    x = torch.arange(1, math.prod(shape) + 1, device=device, dtype=torch.float32).reshape(shape)
    x = x.requires_grad_() if x_grad else x.detach()
    grid = torch.tensor(coords, device=device).reshape(grid_shape).requires_grad_(grid_grad)
    y = F.grid_sample(x, grid, mode=mode, padding_mode=padding, align_corners=False)
    assert y.requires_grad
    require_residency(y, device)
    weights = torch.arange(1, y.numel() + 1, device=device, dtype=y.dtype).reshape(y.shape) / 7
    inputs = [t for t in (x, grid) if t.requires_grad]
    grads = torch.autograd.grad((y * weights).sum(), inputs)
    for t, grad in zip(inputs, grads):
        require_residency(grad, device)
        assert grad.dtype == t.dtype and grad.shape == t.shape
    return [_array(g) for g in grads]


@pytest.mark.parametrize("coords", [_GRID, _IN_RANGE, _VOLUME])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
def test_nearest_grid_only_grad(device, coords, padding):
    grad, = _sample(device, coords, padding, "nearest")
    np.testing.assert_array_equal(grad, 0)


@pytest.mark.parametrize("grid_grad", [False, True])
def test_nearest_input_grad(device, grid_grad):
    grads = _sample(device, _GRID, "zeros", "nearest", True, grid_grad)
    expected = np.zeros((2, 20))
    expected[:, [0, 12, 4, 13]] = [[1, 2, 3, 6], [7, 8, 9, 12]]
    np.testing.assert_allclose(grads[0].reshape(2, 20), expected / 7, atol=1e-6)
    if grid_grad:
        np.testing.assert_array_equal(grads[1], 0)


@pytest.mark.parametrize("coords, expected", [
    (_GRID, [20, 80, 25, 100, 21, 468, -600, -480, 1010, 40, 45, 180]),
    (_VOLUME, [2.5, 10, 30, 5, 20, 60, -150, 120, 22.5, 10, 40, 120,
               10.9375, 43.75, 120.9375, 13.125, 52.5, -403.875, 17.5, 70, 210, 20, 80, 240]),
])
def test_bilinear_grid_grad(device, coords, expected):
    grad, = _sample(device, coords, "zeros", "bilinear")
    np.testing.assert_allclose(grad.ravel(), np.array(expected) / 7, atol=1e-5, rtol=1e-5)


_SHAPES = [(1, 2, 5), (1, 2, 4, 5), (1, 1, 4, 5, 6)]
_SIZES = [8, (7, 9), (5, 7, 9)]


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("mode", ["nearest", "nearest-exact", "area"])
@pytest.mark.parametrize("align", [False, True])
def test_align_corners_rejected(device, rank, mode, align):
    x = torch.zeros(_SHAPES[rank - 1], device=device)
    for arg in (dict(size=_SIZES[rank - 1]), dict(scale_factor=2.)):
        with pytest.raises(ValueError, match="align_corners option can only be set"):
            F.interpolate(x, mode=mode, align_corners=align, **arg)
        with pytest.raises(ValueError, match="align_corners option can only be set"):
            torch.nn.Upsample(mode=mode, align_corners=align, **arg)(x)


@pytest.mark.parametrize("rank, factor, recompute", [
    (1, None, False), (1, 1.5, False), (1, .5, False), (1, 1.5, True),
    (2, None, False), (2, 1., False), (2, 1.5, False), (2, .5, False),
    (2, (1.5, 1.6), False), (2, 1.5, True),
    (3, None, False), (3, (.5,) * 3, False), (3, (1.5,) * 3, False),
    (3, (.75, 1.5, 2.), True),
])
def test_nearest_exact(device, rank, factor, recompute):
    shape = _SHAPES[rank - 1]
    data = np.arange(1, math.prod(shape) + 1, dtype=np.float32).reshape(shape)
    kwargs = dict(mode="nearest-exact")
    if factor is None:
        kwargs["size"] = _SIZES[rank - 1]
        size = (kwargs["size"],) if rank == 1 else kwargs["size"]
    else:
        kwargs.update(scale_factor=factor, recompute_scale_factor=recompute)
        factors = factor if isinstance(factor, tuple) else (factor,) * rank
        size = tuple(math.floor(s * f) for s, f in zip(shape[2:], factors))
    expected = data
    for axis, target in enumerate(size, 2):
        scale = shape[axis] / target if factor is None or recompute else 1 / factors[axis - 2]
        indices = np.floor((np.arange(target) + .5) * scale).astype(int)
        expected = np.take(expected, indices, axis)
    x = torch.tensor(data, device=device, requires_grad=True)
    y = F.interpolate(x, **kwargs)
    module_y = torch.nn.Upsample(**kwargs)(x)
    for out in (y, module_y):
        require_residency(out, device)
        assert out.dtype == x.dtype
        np.testing.assert_array_equal(_array(out), expected)
    y.sum().backward()
    require_residency(x.grad, device)
    counts = np.bincount(expected.astype(int).ravel(), minlength=data.size + 1)[1:]
    np.testing.assert_array_equal(_array(x.grad), counts.reshape(shape))


def test_nearest_default_align(device):
    data = np.arange(1, 41, dtype=np.float32).reshape(1, 2, 4, 5)
    y = F.interpolate(torch.tensor(data, device=device), size=(7, 9), mode="nearest")
    expected = data[:, :, np.arange(7)[:, None] * 4 // 7, np.arange(9) * 5 // 9]
    np.testing.assert_array_equal(_array(y), expected)


@pytest.mark.parametrize("rank, length, kernel, channels, bias, batch", [
    (1, 5, 3, 2, None, 1), (1, 5, 3, 2, [.1, .2], 1),
    (2, 4, 2, 3, None, 1), (2, 2, 1, 3, [.1, .2, .3], 1),
    (3, 3, 2, 2, None, 1), (3, 2, 1, 2, [.5, -.5], 1),
    (2, 4, 2, 3, None, 0),
])
def test_zero_channel_conv(device, rank, length, kernel, channels, bias, batch):
    x = torch.zeros((batch, 0) + (length,) * rank, device=device, requires_grad=True)
    w = torch.zeros((channels, 0) + (kernel,) * rank, device=device, requires_grad=True)
    b = None if bias is None else torch.tensor(bias, device=device, requires_grad=True)
    y = getattr(F, f"conv{rank}d")(x, w, b)
    assert tuple(y.shape) == (batch, 0) + (length - kernel + 1,) * rank
    assert y.numel() == 0 and y.device.type == device and y.dtype == x.dtype
    y.sum().backward()
    for t in (x, w) if b is None else (x, w, b):
        assert t.grad.shape == t.shape and t.grad.device.type == device
        np.testing.assert_array_equal(_array(t.grad), 0)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_empty_weight(device, rank):
    length = (5, 4, 3)[rank - 1]
    x = torch.zeros((1, 2) + (length,) * rank, device=device)
    w = torch.zeros((0, 2) + ((3 if rank == 1 else 2),) * rank, device=device)
    with pytest.raises(RuntimeError, match="expected weight to be at least"):
        getattr(F, f"conv{rank}d")(x, w)
    x = torch.zeros((1, 0) + (3,) * rank, device=device)
    w = torch.zeros((0, 2) + (2,) * rank, device=device)
    with pytest.raises(RuntimeError, match="expected weight to be at least"):
        getattr(F, f"conv_transpose{rank}d")(x, w)


def test_transpose_empty_output_channels(device):
    x = torch.zeros((1, 2, 3, 3), device=device)
    w = torch.zeros((2, 0, 2, 2), device=device)
    # PyTorch 2.11 CUDA accepts this shape, CPU rejects the empty weight.
    if device == "cuda":
        y = F.conv_transpose2d(x, w)
        assert tuple(y.shape) == (1, 0, 4, 4) and y.device.type == device
    else:
        with pytest.raises(RuntimeError, match="non-empty"):
            F.conv_transpose2d(x, w)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_zero_channel_pooling(device, rank):
    x = torch.zeros((1, 0) + (4,) * rank, device=device)
    for op in ("max_pool", "avg_pool", "adaptive_max_pool"):
        with pytest.raises(RuntimeError):
            getattr(F, f"{op}{rank}d")(x, 2)
    with pytest.raises(RuntimeError):
        getattr(F, f"max_pool{rank}d")(x, 2, return_indices=True)
    if rank == 3:
        with pytest.raises(RuntimeError):
            F.adaptive_avg_pool3d(x, (2, 2, 2))
    else:
        y = F.adaptive_avg_pool1d(x, 2) if rank == 1 else F.adaptive_avg_pool2d(x, (2, 2))
        assert tuple(y.shape) == (1, 0) + (2,) * rank and y.device.type == device


def test_zero_channel_interpolate_pad(device):
    x = torch.zeros((1, 0, 4, 4), device=device)
    for mode, align in (("nearest", None), ("bilinear", False)):
        with pytest.raises(RuntimeError, match="Non-empty 4D"):
            F.interpolate(x, scale_factor=2, mode=mode, align_corners=align)
    area = F.interpolate(x, scale_factor=.5, mode="area")
    assert tuple(area.shape) == (1, 0, 2, 2) and area.device.type == device
    padded = F.pad(x, (1, 1, 1, 1))
    assert tuple(padded.shape) == (1, 0, 6, 6) and padded.device.type == device
    with pytest.raises(RuntimeError):
        F.pad(x, (1, 1, 1, 1), mode="reflect")


def _check_pool(x, result, indices, shape):
    values, idx = result
    require_residency(values, x.device.type)
    require_residency(idx, x.device.type)
    assert values.dtype == x.dtype and idx.dtype == torch.int64
    np.testing.assert_array_equal(_array(idx), np.reshape(indices, shape))
    np.testing.assert_array_equal(_array(values), _array(x).ravel()[indices].reshape(shape))
    values.sum().backward()
    require_residency(x.grad, x.device.type)
    expected = np.bincount(indices, minlength=x.numel()).reshape(x.shape)
    np.testing.assert_array_equal(_array(x.grad), expected)


@pytest.mark.parametrize("case, nan_positions, indices", [
    ("nan", [1], [1, 7, 13, 15]),
    ("first", [0], [0, 7, 13, 15]),
    ("multi", [1, 2, 15], [1, 2, 13, 15]),
    ("same-window", [0, 1, 5], [5, 7, 13, 15]),
    ("negative-infinity", [], [0, 2, 8, 10]),
    ("unbatched", [0], [0, 7, 13, 15]),
    ("double", [0], [0, 7, 13, 15]),
    ("module", [1], [1, 7, 13, 15]),
])
def test_indexed_max_pool2d(device, case, nan_positions, indices):
    data = np.arange(1, 17, dtype=np.float64 if case == "double" else np.float32)
    data[nan_positions] = np.nan
    if case == "negative-infinity":
        data[:] = [-np.inf, -np.inf, -1, -2, -np.inf, -np.inf, -3, -4, *range(-5, -13, -1)]
    leading = (1,) if case == "unbatched" else (1, 1)
    x = torch.tensor(data.reshape(leading + (4, 4)), device=device, requires_grad=True)
    if case in ("nan", "first"):
        np.testing.assert_array_equal(_array(F.max_pool2d(x.detach(), 2)).ravel(), data[indices])
    if case == "module":
        result = torch.nn.MaxPool2d(2, return_indices=True)(x)
    else:
        result = F.max_pool2d(x, 2, return_indices=True)
    _check_pool(x, result, indices, leading + (2, 2))


@pytest.mark.parametrize("size, indices", [(1, [1]), (3, [1, 1, 9, 16, 18, 19, 21, 23, 24])])
def test_indexed_adaptive_max_pool2d(device, size, indices):
    data = np.arange(1, 26, dtype=np.float32)
    data[1] = np.nan
    x = torch.tensor(data.reshape(1, 1, 5, 5), device=device, requires_grad=True)
    if size == 1:
        assert np.isnan(_array(F.adaptive_max_pool2d(x.detach(), (1, 1))).item())
    result = F.adaptive_max_pool2d(x, (size, size), return_indices=True)
    _check_pool(x, result, indices, (1, 1, size, size))


@pytest.mark.parametrize("adaptive", [False, True, "module"])
@pytest.mark.parametrize("winner", [0, 3, 7])
def test_indexed_max_pool3d(device, adaptive, winner):
    data = np.arange(1, 9, dtype=np.float32)
    if winner == 0:
        data.fill(-np.inf)
    else:
        data[winner] = np.nan
    x = torch.tensor(data.reshape(1, 1, 2, 2, 2), device=device, requires_grad=True)
    if adaptive == "module":
        result = torch.nn.AdaptiveMaxPool3d((1, 1, 1), return_indices=True)(x)
    elif adaptive:
        result = F.adaptive_max_pool3d(x, (1, 1, 1), return_indices=True)
    else:
        result = F.max_pool3d(x, 2, return_indices=True)
    _check_pool(x, result, [winner], (1, 1, 1, 1, 1))


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("value", [np.nan, -np.inf, 1.0])
def test_indexed_window_ties(device, rank, value):
    x = torch.full((1, 1) + (5,) * rank, value, dtype=torch.float32, device=device, requires_grad=True)
    if rank == 1:
        result = F.max_pool1d(x, 3, stride=2, padding=1, return_indices=True)
    else:
        result = getattr(F, f"adaptive_max_pool{rank}d")(x, 3, return_indices=True)
    # Both geometries give bins [0, 2), [1, 4), [3, 5) on every axis.
    winners = [1, 3, 4] if np.isnan(value) else [0, 1, 3]
    indices = np.arange(5 ** rank).reshape((5,) * rank)[np.ix_(*([winners] * rank))]
    _check_pool(x, result, indices.ravel().tolist(), (1, 1) + (3,) * rank)
