"""Public CUDA spatial means across launch geometries and storage offsets."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.cuda.kernels.nn import spatial_mean_cuda as spatial_mean


pytestmark = pytest.mark.cuda
_DTYPES = ("float32", "float16", "bfloat16")


@pytest.fixture(autouse=True)
def _cuda():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_flush_ops=0), jt.no_grad(), forbid_backend_fallbacks():
        yield


def _check_mean(x, expected):
    with patch.object(spatial_mean, "_spatial_mean_cuda", wraps=spatial_mean._spatial_mean_cuda) as kernel:
        method = x.mean((2, 3))
        root = jt.mean(x, dims=(2, 3), keepdims=True)
        assert kernel.call_count == 2
    assert method._producer_op() == root._producer_op() == "code"
    assert tuple(method.shape) == expected.shape
    assert tuple(root.shape) == (*expected.shape, 1, 1)
    jt.sync([method, root])
    assert method.location() == root.location() == "device"
    assert method.dtype == root.dtype == x.dtype
    actual = method.float32().numpy()
    other = root.float32().numpy().reshape(expected.shape)
    np.testing.assert_array_equal(actual.view(np.uint32), other.view(np.uint32))
    rtol = {"float32": 1e-6, "float16": 5e-4, "bfloat16": 4e-3}[str(x.dtype)]
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=rtol)
    return actual


@pytest.mark.parametrize("dtype", _DTYPES)
def test_dense_spatial_mean_reuses_code_across_row_counts(dtype):
    rng = np.random.default_rng(901)
    jit = Path(jt.flags.cache_path) / "jit"
    # Warm both output ranks for each load/reduction policy. Vary rows across
    # CTA-size boundaries, including a partial final CTA.
    for shapes in (
        ((1, 32, 7, 7), (64, 1280, 7, 7)),
        ((1, 64, 14, 14), (1, 64, 28, 28), (2, 128, 28, 28), (1, 257, 14, 14),
         (1, 129, 32, 64), (16, 64, 56, 56), (32, 512, 14, 14)),
        ((1, 32, 112, 112), (1, 128, 32, 64), (1, 32, 56, 56), (1, 128, 56, 56),
         (2, 64, 64, 64), (2, 64, 112, 112)),
    ):
        for i, shape in enumerate(shapes):
            data = rng.normal(0, .25, shape).astype("float32")
            x = jt.array(data).cast(dtype).stop_grad()
            expected = x.float32().numpy().mean((2, 3), dtype=np.float64)
            _check_mean(x, expected)
            if i == 0:
                warmed = set(jit.glob("*.so"))
            else:
                assert not set(jit.glob("*.so")) - warmed


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("side", [14, 112])
def test_unaligned_spatial_mean(dtype, side):
    # Dropping a whole channel preserves alignment for vectorizable planes.
    # Drop one element before reshaping to force the scalar path instead.
    shape = (1, 17, side, side)
    data = np.arange(np.prod(shape) + 1, dtype=np.float32) % 31 - 15
    source = jt.array(data).cast(dtype).stop_grad().sync()
    x = source[1:].reshape(shape)
    x.sync()
    assert x._storage_is_contiguous()
    assert x._storage_address == source._storage_address + (4 if dtype == "float32" else 2)
    _check_mean(x, data[1:].reshape(shape).mean((2, 3), dtype=np.float64))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_channels_last_spatial_mean(dtype):
    # Exercise both the direct and tiled NHWC reductions independently of pooling.
    for side in (7, 28):
        data = np.arange(2 * side * side * 17, dtype=np.float32).reshape(2, side, side, 17) % 31 - 15
        x = jt.array(data).cast(dtype)._storage_permute((0, 3, 1, 2))
        assert not x._storage_is_contiguous()
        _check_mean(x, data.mean((1, 2), dtype=np.float64))


def test_noncontiguous_channel_slice_uses_generic_reduction():
    data = np.arange(2 * 33 * 14 * 14, dtype=np.float32).reshape(2, 33, 14, 14) % 31 - 15
    x = jt.array(data)[:, 1:, :, :]
    assert not x._storage_is_contiguous()
    result = x.mean((2, 3))
    assert result._producer_op() != "code"
    result.sync()
    assert result.location() == "device"
    np.testing.assert_allclose(result.numpy(), data[:, 1:].mean((2, 3), dtype=np.float64),
                               atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("side", [28, 56, 112])
def test_bfloat16_mean_stays_finite(side):
    limit = np.float32(float.fromhex("0x1.fep127"))
    data = np.full((1, 16, side, side), limit, dtype=np.float32)
    data[:, ::2] *= -1
    actual = _check_mean(jt.array(data).bfloat16(), data[:, :, 0, 0].astype(np.float64))
    np.testing.assert_array_equal(actual, data[:, :, 0, 0])
