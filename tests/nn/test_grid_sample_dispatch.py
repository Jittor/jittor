"""Canonical CPU grid sampling and public kernel-selection seam."""
import numpy as np
import pytest
import jittor as jt

from _helpers import capability as _test_capability
from _helpers.grid_sample_reference import bilinear_grid_sample


@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align", [False, True])
def test_cpu_grid_sample_keeps_geometry_after_dispatch(padding, align):
    values = np.arange(40, dtype=np.float32).reshape(1, 2, 4, 5) / 32
    grid = np.asarray([[[[-1., -1.], [1., 1.], [.25, -.5]],
                        [[0., 0.], [-1.25, 1.25], [3.5, -3.5]]]], dtype=np.float32)
    with jt.runtime.scope(use_cuda=0), jt.no_grad():
        output = jt.nn.grid_sample(jt.array(values), jt.array(grid),
                                   padding_mode=padding, align_corners=align)
        np.testing.assert_allclose(output.numpy(), bilinear_grid_sample(values, grid, padding, align),
                                   rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_nearest_grid_sample_rounds_half_coordinates_to_even(dimensions, backend):
    if backend == "cuda" and not _test_capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    values = np.array([10, 20, 30, 40], dtype=np.float32).reshape((1,) * (dimensions + 1) + (4,))
    grid = np.zeros((1,) * dimensions + (5, dimensions), dtype=np.float32)
    grid[..., 0] = [-1., -0.5, 0., 0.5, 1.]
    with jt.runtime.scope(use_cuda=int(backend == "cuda")), jt.no_grad():
        result = jt.nn.grid_sample(jt.array(values), jt.array(grid), mode="nearest", align_corners=False)
        np.testing.assert_array_equal(result.numpy().reshape(-1), [10, 10, 30, 30, 0])


def test_grid_sample_forwards_arguments_once_to_selected_kernel(monkeypatch):
    from jittor.nn.functional import grid as module
    selected, calls = [], []
    sentinel = object()
    def kernel(*args):
        calls.append(args)
        return sentinel
    def select(name, *args):
        selected.append((name, args))
        return kernel
    monkeypatch.setattr(module, "select_kernel", select)
    with jt.runtime.scope(use_cuda=0):
        x, positions = jt.ones((1, 2, 3, 4)), jt.zeros((1, 2, 2, 2))
        assert module.grid_sample(x, positions, "bilinear", "border", True) is sentinel
    expected = (x, positions, "bilinear", "border", True)
    assert selected == [("nn.grid_sample", expected)] and calls == [expected]


def _cubic_axis(grid, size, padding, align):
    """Reference weights from a padded identity matrix, one column per source pixel."""
    position = (grid + 1) * ((size - 1) if align else size) / 2 - (0 if align else .5)
    indices = np.floor(position).astype(np.int64)[..., None] + np.arange(-1, 3)
    distance = np.abs(position[..., None] - indices)
    weights = np.where(distance <= 1, 1.25 * distance**3 - 2.25 * distance**2 + 1,
                       -.75 * (distance - 1) * (distance - 2)**2)
    mode = {"zeros": "constant", "border": "edge",
            "reflection": "reflect" if align else "symmetric"}[padding]
    width = max(0, -indices.min(), indices.max() - size + 1)
    basis = np.pad(np.eye(size), ((width, width), (0, 0)), mode=mode)
    return (basis[indices + width] * weights[..., None]).sum(axis=-2)


@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align", [False, True])
def test_bicubic_samples_each_tap_before_padding_and_differentiates(padding, align):
    values = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4) / 16
    grid = np.array([[[[-1.15, .41], [-.39, -.79], [.17, .29]],
                      [[.86, 1.28], [2.31, -2.54], [-3.25, 3.14]]]], dtype=np.float32)
    seed = np.linspace(-.7, .8, 12, dtype=np.float32).reshape(1, 2, 2, 3)
    x, g = jt.array(values).start_grad(), jt.array(grid).start_grad()
    out = jt.nn.grid_sample(x, g, mode="bicubic", padding_mode=padding, align_corners=align)
    dx, dg = jt.grad((out * jt.array(seed)).sum(), [x, g])

    def weights(points):
        return (_cubic_axis(points[..., 1], values.shape[2], padding, align),
                _cubic_axis(points[..., 0], values.shape[3], padding, align))

    def sample(points):
        return np.einsum("nchw,nijh,nijw->ncij", values, *weights(points))

    points = grid.astype(np.float64)
    np.testing.assert_allclose(out.numpy(), sample(points), rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(dx.numpy(), np.einsum("ncij,nijh,nijw->nchw", seed, *weights(points)),
                               rtol=3e-5, atol=3e-5)
    expected = np.empty_like(points)
    for axis, delta in enumerate(np.eye(2) * 1e-5):
        expected[..., axis] = ((sample(points + delta) - sample(points - delta)) * seed).sum(axis=1) / 2e-5
    np.testing.assert_allclose(dg.numpy(), expected, rtol=3e-5, atol=3e-5)


def test_bicubic_reflects_singletons_and_rejects_volumes():
    x = jt.ones((1, 1, 1, 1))
    g = jt.array([[[[-2.5, .75], [.2, 4.5]]]], dtype="float32")
    for align in (True, False):
        np.testing.assert_allclose(jt.nn.grid_sample(x, g, "bicubic", "reflection", align).numpy(),
                                   np.ones((1, 1, 1, 2)), rtol=3e-5, atol=3e-5)
    for batch in (0, 1):
        with pytest.raises(jt.JittorValueError, match="only supports 4-D"):
            jt.nn.grid_sample(jt.ones((batch, 1, 2, 3, 4)), jt.zeros((batch, 1, 1, 1, 3)), mode="bicubic")
