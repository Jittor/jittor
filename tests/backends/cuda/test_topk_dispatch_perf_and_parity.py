"""CUDA top-k dispatch and exact, stable selection across tile boundaries."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor.ops import sorting


@pytest.fixture(autouse=True)
def cuda():
    capability.require_accelerator("cuda")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1):
        yield
    assert jt.core.backend_fallback_count() == before


def _reference(source, k, largest):
    # NaNs precede even +inf in descending order. Stable sort keeps both
    # signed zeros in input order and breaks ties by the original column.
    if largest:
        order = np.lexsort((-source, ~np.isnan(source)), axis=-1)
    else:
        order = np.argsort(source, axis=-1, kind="stable")
    ids = order[..., :k]
    return np.take_along_axis(source, ids, -1), ids


def _check(x, source, k, largest, sorted_flag):
    vals, ids = jt.topk(x, k, dim=-1, largest=largest, sorted=sorted_flag)
    expected, columns = _reference(source, k, largest)
    assert vals.dtype == x.dtype and str(ids.dtype) == "int64"
    assert vals.placement_backend == ids.placement_backend == x.placement_backend
    np.testing.assert_array_equal(ids.numpy(), columns)
    actual = vals.float32().numpy()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0]))
    return vals, columns


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("shape,k", [
    ((8192, 64), 2), ((8192, 128), 4), ((8192, 256), 8),
    ((32, 4096), 8), ((2, 3, 24515), 65), ((5, 24515), 512),
])
def test_special_values_and_gradient(dtype, largest, shape, k):
    # All numbers are exactly representable, including in bf16.
    source = np.random.default_rng(k).integers(-12, 13, size=shape).astype(np.float32)
    rows = source.reshape(-1, shape[-1])
    rows[0] = np.nan
    rows[1] = 1
    rows[2, ::2], rows[2, 1::2] = -0., 0.
    rows[3, [0, 2, -2, -1]] = [np.inf, np.nan, -np.inf, np.nan]
    rows[4] = np.nan
    rows[4, -1] = np.inf
    x = jt.array(source).cast(dtype).start_grad()
    for sorted_flag in (False, True):
        vals, ids = _check(x, source, k, largest, sorted_flag)
        weights = np.arange(ids.size, dtype=np.float32).reshape(ids.shape) % 127 + 1
        dx = jt.grad((vals * jt.array(weights).cast(dtype)).float32().sum(), x)
        ref = np.zeros_like(source)
        np.put_along_axis(ref, ids, weights, axis=-1)
        assert dx.dtype == x.dtype
        np.testing.assert_array_equal(dx.float32().numpy(), ref)


@pytest.mark.parametrize("shape,k", [
    ((24515,), 1), ((24515,), 64), ((32, 151936), 100), ((32, 151936), 128),
    ((3, 24515), 256), ((3, 4097), 257), ((3, 2049), 512),
    ((3, 1025), 512), ((3, 129), 129), ((1, 64), 2), ((4, 128), 4),
])
def test_boundaries_and_strided_input(shape, k):
    data = np.random.default_rng(k).standard_normal(shape, dtype=np.float32)
    if len(shape) == 1:
        x = jt.array(data)
    else:
        x = jt.array(data.T.copy()).transpose(0, 1)
    vals, ids = _check(x.start_grad(), data, k, True, True)
    dx = jt.grad(vals.sum(), x)
    expected = np.zeros_like(data)
    np.put_along_axis(expected, ids, 1, axis=-1)
    np.testing.assert_array_equal(dx.numpy(), expected)


@pytest.mark.parametrize("dtype", ["float64", "int32", "int64"])
def test_other_dtypes_decline_cuda_selection(dtype):
    data = np.random.default_rng(1).permutation(24515).astype(dtype)[None]
    with jt.no_grad():
        x = jt.array(data, dtype=dtype)
        assert sorting._select_topk_kernel(x, 128, 1, True, True) is None
        _check(x, data, 128, True, True)


def test_dispatch_skips_full_sort_and_large_batch_order(monkeypatch):
    from jittor.backends.cuda.kernels.misc.topk_cuda import wide_topk_cuda

    def unexpected(*args, **kwargs):
        pytest.fail("router or tiled topk fell through to full sort or block order")

    monkeypatch.setattr(jt, "argsort", unexpected)
    with jt.no_grad():
        x = jt.ones((1, 24515))
        for k in (64, 65, 100, 128, 256, 512):
            assert sorting._select_topk_kernel(x, k, 1, True, True) is wide_topk_cuda
        assert sorting._select_topk_kernel(x, 513, 1, True, True) is None
        monkeypatch.setattr(sorting, "_try_backend_order", unexpected)
        for cols, k in ((64, 2), (128, 4), (256, 8)):
            _, ids = jt.topk(jt.ones((8192, cols)), k)
            np.testing.assert_array_equal(ids.numpy()[0], np.arange(k))


def test_strided_grad_on_user_stream():
    from jittor.backends.cuda.kernels.misc.topk_cuda import _topk_training_cuda_cls

    dev = jt.core.current_device()
    old = jt.core._cuda_user_stream_get_current(dev)
    stream = jt.core._cuda_user_stream_create(dev)
    try:
        jt.core._cuda_user_stream_set_current(dev, stream)
        ctx = _topk_training_cuda_cls(24515, 65, False, True)()
        x = jt.array(np.tile(np.arange(24515, dtype=np.float32), (3, 1)))
        ctx.execute(x)
        weights = np.arange(195, dtype=np.float32).reshape(65, 3)
        grad = jt.array(weights).transpose(0, 1)
        assert not grad._storage_is_contiguous()
        dx = ctx.grad(grad)
        dx.sync()
        jt.core._cuda_user_stream_synchronize(dev, stream)
    finally:
        jt.core._cuda_user_stream_set_current(dev, old)
        jt.core._cuda_user_stream_destroy(dev, stream)
    np.testing.assert_array_equal(dx.numpy(), np.pad(weights.T, ((0, 0), (0, 24515 - 65))))


@pytest.mark.parametrize("cols,k", [(128, 4), (24515, 128)])
def test_capture_replays_changed_inputs(cols, k):
    rows = 8192 if cols == 128 else 3
    source = np.random.default_rng(k).standard_normal((rows, cols), dtype=np.float32)
    with jt.no_grad():
        x, y = jt.array(source), jt.array(-source)
        jt.sync([x, y], device_sync=True)
        with jt.flag_scope(keep_graph=1):
            _check(x, source, k, True, True)
        step = jt.capture_step(lambda a: jt.topk(a, k))
        step(x)
        step(x)
        vals, ids = step(y)
        expected, columns = _reference(-source, k, True)
        np.testing.assert_array_equal(vals.numpy(), expected)
        np.testing.assert_array_equal(ids.numpy(), columns)
        assert step.stats["captured"] and step.stats["replayed"]
