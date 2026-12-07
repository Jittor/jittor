"""ROCm grid_sample (inference, training border, and opmath) tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_grid_sample.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

from _helpers import capability
from _helpers.grid_sample_reference import bilinear_grid_sample


@pytest.fixture
def rocm_scope():
    if not capability.check_accelerator('rocm', backend=jt).enabled:
        pytest.skip('requires ROCm')
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        yield


@pytest.mark.parametrize('shape, output', [((1, 3, 7, 13), (33, 37)),
                                         ((2, 5, 1, 7), (31, 37)),
                                         ((2, 65, 23, 32), (15, 17)),
                                         ((1, 1, 31, 33), (57, 73))])
@pytest.mark.parametrize('align_corners', [False, True])
def test_border_bilinear_on_rocm(rocm_scope, shape, output, align_corners):
    rng = np.random.default_rng(48)
    values = rng.standard_normal(shape, dtype=np.float32)
    grid = rng.uniform(-3, 3, (shape[0], *output, 2)).astype(np.float32)
    grid.reshape(-1, 2)[:4] = [(-1, -1), (1, 1), (0, 0), (-9, 12)]
    with jt.no_grad():
        x, grid_tensor = jt.array(values), jt.array(grid)
        actual = jt.nn.grid_sample(x, grid_tensor, padding_mode='border', align_corners=align_corners)
        assert jt.core.dispatch_context([actual])[0] == 'rocm'
        assert actual._producer_name() == 'code'
        assert actual._storage_is_contiguous()
        expected = bilinear_grid_sample(values, grid, 'border', align_corners)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize('align_corners', [False, True])
def test_rocm_border_preserves_nonfinite_values(rocm_scope, align_corners):
    values = np.ones((1, 3, 4, 5), np.float32)
    values[:, :, 0, 0] = np.nan
    values[:, :, -1, -1] = np.inf
    points = np.array([[-1, -1], [1, 1], [np.nan, 0], [0, np.nan], [0, 0],
                       [np.inf, 0], [0, -np.inf], [-0., 0.] ], np.float32)
    points = np.broadcast_to(points, (1, 256, 8, 2)).copy()
    with jt.no_grad():
        x, grid = jt.array(values), jt.array(points)
        actual = jt.nn.grid_sample(x, grid, padding_mode='border', align_corners=align_corners)
        expected = jt.nn.grid_sampler_2d(x, grid, 'bilinear', 'border', align_corners)
        assert actual._producer_name() == 'code'
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())


def test_rocm_border_replays_new_coordinates(rocm_scope):
    rng = np.random.default_rng(512)
    values = rng.standard_normal((2, 5, 7, 13), dtype=np.float32)
    coords = rng.uniform(-2.0, 2.0, (2, 29, 37, 2)).astype(np.float32)
    with jt.runtime.scope(auto_graph_replay=0), jt.no_grad():
        run = jt.capture_step(lambda input, grid: jt.nn.grid_sample(input, grid, padding_mode='border',
                                                                   align_corners=True), record=False)
        try:
            for shift in range(6):
                x = values + .125 * shift
                grid = coords + .125 * shift
                result = run(jt.array(x), jt.array(grid))
                np.testing.assert_allclose(result.numpy(), bilinear_grid_sample(x, grid, 'border', True),
                                           atol=3e-5, rtol=3e-5)
            assert run.stats['replayed'] >= 2
        finally:
            run.invalidate()


def test_rocm_border_keeps_gradient_path(rocm_scope):
    x = jt.array(np.arange(3 * 5 * 7, dtype=np.float32).reshape(1, 3, 5, 7)).start_grad()
    positions = jt.zeros((1, 31, 37, 2)).start_grad()
    out = jt.nn.grid_sample(x, positions, padding_mode='border')
    assert out._producer_name() != 'code'
    dx, dg = jt.grad(out.sum(), [x, positions])
    assert np.all(np.isfinite(dx.numpy())) and np.all(np.isfinite(dg.numpy()))


def test_rocm_border_retains_original_fast_math_route(rocm_scope):
    from jittor._runtime.dispatch import select_kernel

    with jt.no_grad():
        x = jt.ones((1, 3, 5, 7))
        grid = jt.zeros((1, 31, 37, 2))
        with jt.runtime.scope(cuda_kernel_math='fast'):
            assert select_kernel('nn.grid_sample', x, grid, 'bilinear', 'border', False) is None


# ========================================================================
# test_rocm_grid_sample_border.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest

from _helpers.capability import check_accelerator
from jittor.backends.rocm.kernels.grid_sample import training_grid_sample as hip_grid_sample, supports_training as supported
from jittor.nn.functional.grid import grid_sampler_2d


@pytest.fixture(autouse=True)
def rocm_grid_scope():
    if not check_accelerator('rocm', backend=jt).enabled:
        pytest.skip('requires a real ROCm device')
    with jt.flag_scope(use_cuda=1, backend_fallback='error', auto_graph_replay=0):
        yield


def _loss_vjp(sample, values, positions, upstream, align, higher=False):
    x, grid, dy = [jt.array(a).start_grad() for a in (values, positions, upstream)]
    output = sample(x, grid, 'bilinear', 'border', align)
    dx, dg = jt.grad((output * dy).sum(), [x, grid], retain_graph=higher)
    result = (output, dx, dg)
    if higher:
        result += tuple(jt.grad(dx.sum() + dg.sum(), [x, grid, dy]))
    return [a.numpy() for a in result]


@pytest.mark.parametrize('align', [False, True])
def test_rocm_grid_sample_border_changes_grid_without_readback(align):
    rng = np.random.default_rng(6)
    values = rng.normal(size=(2, 3, 13, 17)).astype(np.float32)
    positions = rng.uniform(-1.4, 1.4, (2, 65, 33, 2)).astype(np.float32)
    positions[0, 0, :7] = [[-1., -1.], [1., 1.], [-1.2, 1.4], [0., 0.],
                          [np.nan, .25], [-.03, np.nan], [np.inf, -np.inf]]
    upstream = rng.normal(size=(2, 3, 65, 33)).astype(np.float32)
    x, grid = jt.array(values), jt.array(positions)
    assert supported(x, grid, 'bilinear', 'border', align)
    assert not supported(x, grid, 'bilinear', 'reflection', align)
    assert not supported(x, grid[:, :, ::2], 'bilinear', 'border', align)
    with jt.no_grad():
        assert jt.nn.grid_sample(x, grid, 'bilinear', 'border', align)._producer_name() == 'code'
    ref = _loss_vjp(grid_sampler_2d, values, positions, upstream, align)
    actual = _loss_vjp(jt.nn.grid_sample, values, positions, upstream, align)
    for a, b in zip(actual, ref, strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=2e-4, equal_nan=True)


def test_rocm_border_sampler_higher_derivative_matches_composite():
    rng = np.random.default_rng(17)
    values = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
    positions = rng.uniform(-.9, .9, (2, 3, 5, 2)).astype(np.float32)
    upstream = rng.normal(size=(2, 3, 3, 5)).astype(np.float32)
    # Direct provider call uses small tensors to exercise the same derivative
    # construction while keeping the higher derivative unit test inexpensive.
    ref = _loss_vjp(grid_sampler_2d, values, positions, upstream, True, higher=True)
    actual = _loss_vjp(hip_grid_sample, values, positions, upstream, True, higher=True)
    for a, b in zip(actual, ref, strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=2e-4)


# ========================================================================
# test_rocm_grid_sample_opmath.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest

from _helpers.capability import check_accelerator
from _helpers.grid_sample_reference import bilinear_grid_sample


@pytest.fixture(autouse=True)
def _opmath_rocm_scope():
    if not check_accelerator('rocm', backend=jt).enabled:
        pytest.skip('requires a real ROCm device')
    with jt.flag_scope(use_cuda=1, backend_fallback='error', auto_graph_replay=0,
                       amp_reg=jt.amp_flags.disabled):
        yield


def _quantized(value, dtype):
    return jt.array(value).cast(dtype).float32().numpy()


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('padding', ['zeros', 'border', 'reflection'])
@pytest.mark.parametrize('align', [False, True])
@pytest.mark.parametrize('strided', [False, True])
def test_grid_sample_rounds_only_at_output(dtype, padding, align, strided):
    rng = np.random.default_rng(4301)
    values = rng.normal(size=(2, 3, 17, 32)).astype(np.float32)
    coords = rng.uniform(-1.5, 1.5, (2, 5, 6, 2)).astype(np.float32)
    # Include non-exact pixel coordinates and both padding edges.
    coords[0, 0, :4] = [[.6504, -.725], [-1., 1.], [1., -1.], [1.25, -1.5]]
    x, grid = jt.array(values).cast(dtype), jt.array(coords).cast(dtype)
    if strided:
        x = x[..., 1::2]
        grid = grid[:, :, 1::2]
        assert not x._storage_is_contiguous() and not grid._storage_is_contiguous()
    with jt.no_grad():
        y = jt.nn.grid_sample(x, grid, 'bilinear', padding, align)
        assert y.sync(True).location() == 'device' and y.dtype == x.dtype
        ref = bilinear_grid_sample(x.float32().numpy(), grid.float32().numpy(), padding, align)
        expected = _quantized(ref.astype(np.float32), dtype)
        actual = y.float32().numpy()
    # Different FP32 interpolation orders may straddle a low-precision
    # rounding boundary, but must not magnify coordinate error by width.
    atol = 0.001 if dtype == 'float16' else 0.004
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=atol)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('padding', ['zeros', 'border', 'reflection'])
@pytest.mark.parametrize('align', [False, True])
def test_grid_sample_backward_promotes_repeated_accumulation(dtype, padding, align):
    rng = np.random.default_rng(1731)
    values = _quantized(rng.normal(size=(1, 4, 7, 11)).astype(np.float32), dtype)
    # Repeated coordinates require many gradient contributions to the same
    # source pixels. Avoid interpolation kinks in the backward comparison.
    coordinates = np.tile(np.array([[[[.263, -.321], [1.14, -.183], [-.183, .49]]]],
                                   dtype=np.float32), (1, 33, 4, 1))
    positions = _quantized(coordinates, dtype)
    upstream = _quantized(rng.normal(size=(1, 4, 33, 12)).astype(np.float32), dtype)
    def run(storage_dtype):
        x, g, v = [jt.array(a).cast(storage_dtype).start_grad()
                   for a in (values, positions, upstream)]
        output = jt.nn.grid_sample(x, g, 'bilinear', padding, align)
        dx, dg = jt.grad((output * v).sum(), [x, g])
        assert output.sync(True).location() == dx.sync(True).location() == dg.sync(True).location() == 'device'
        assert dx.dtype == x.dtype and dg.dtype == g.dtype
        return [t.float32().numpy() for t in (output, dx, dg)]
    actual = run(dtype)
    reference = [_quantized(v, dtype) for v in run('float32')]
    atol = .002 if dtype == 'float16' else .012
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(a, b, atol=atol, rtol=atol)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('align', [False, True])
@pytest.mark.parametrize('hw', [(1, 7), (8, 1), (8, 7)])
def test_narrow_border_sampling(rocm_scope, dtype, align, hw):
    from jittor._runtime.dispatch import select_kernel
    from jittor.backends.rocm.kernels.grid_sample import supports_border

    rng = np.random.default_rng(71)
    with jt.no_grad():
        x = jt.array(rng.normal(size=(2, 5, *hw)).astype('float32')).cast(dtype).sync()
        g = jt.array(rng.uniform(-1.7, 1.7, size=(2, 133, 1, 2)).astype('float32')).cast(dtype).sync()
        assert supports_border(x, g, 'bilinear', 'border', align)
        assert select_kernel('nn.grid_sample', x, g, 'bilinear', 'border', align) is not None
        y = jt.nn.grid_sample(x, g, 'bilinear', 'border', align)
        assert y._producer_name() == 'code'
        y.sync()
        assert y.location() == 'device' and y.dtype == x.dtype
        ref = bilinear_grid_sample(x.float32().numpy(), g.float32().numpy(), 'border', align)
        rounded = jt.array(ref).cast(dtype).float32().numpy()
        np.testing.assert_allclose(y.float32().numpy(), rounded, rtol=.008, atol=.002)
    with jt.enable_grad():
        x.start_grad()
        assert not supports_border(x, g, 'bilinear', 'border', align)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_narrow_border_replay(rocm_scope, dtype):
    rng = np.random.default_rng(72)
    with jt.runtime.scope(auto_graph_replay=0), jt.no_grad():
        x = jt.array(rng.normal(size=(2, 7, 9, 11)).astype('float32')).cast(dtype).sync()
        g = jt.array(rng.uniform(-1, 1, size=(2, 257, 1, 2)).astype('float32')).cast(dtype).sync()
        run = jt.capture_step(lambda a, b: jt.nn.grid_sample(a, b, 'bilinear', 'border', True), record=False)
        try:
            for _ in range(6):
                y = run(x, g).sync()
                ref = bilinear_grid_sample(x.float32().numpy(), g.float32().numpy(), 'border', True)
                rounded = jt.array(ref).cast(dtype).float32().numpy()
                np.testing.assert_allclose(y.float32().numpy(), rounded, rtol=.008, atol=.002)
                assert y.location() == 'device'
                g.assign(-g).sync()
            assert run.stats['replayed'] >= 2
        finally:
            run.invalidate()
