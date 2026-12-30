"""Strict FP32 parity for the CUDA last-axis fast reductions and scans."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability


pytestmark = pytest.mark.skipif(
    not capability.check_accelerator("cuda", backend=jt).enabled,
    reason="CUDA required",
)
_WIDTHS = (1, 7, 15, 31, 32, 33, 63, 64, 128, 255, 256, 257, 511, 512,
           513, 768, 1023, 1024, 1025, 2048, 4096, 4097, 4104, 4352, 4353, 6144, 6145,
           8192, 8193, 12288, 16384, 24576, 32768, 65536)
_HALF = ("float16", "bfloat16")


def _round(x, dtype):
    if dtype == "float32":
        return x
    if dtype == "float16":
        return x.astype(np.float16).astype(np.float32)
    bits = x.view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return np.where(np.isnan(x), x, rounded.view(np.float32))


def _input(x, dtype, offset):
    base = jt.array(np.pad(x.ravel(), (offset, 0))).cast(dtype).sync()
    view = base._strided_view(x.shape, (x.shape[1], 1), offset).sync()
    assert view._storage_address % 16 == offset * (4 if dtype == "float32" else 2)
    return view


def _check(out, expected, dtype):
    assert str(out.dtype) == dtype
    assert out.sync().location() == "device"
    np.testing.assert_array_equal(out.float32().numpy(), _round(expected, dtype))


def _row_sum(x):
    # Reproduce the FP32 lane order, including the XOR warp reduction.
    rows, width = x.shape
    threads = 32 if rows >= 8 and width <= 1024 else 256
    padded = np.pad(x, ((0, 0), (0, -width % threads)))
    lanes = np.add.accumulate(padded.reshape(rows, -1, threads), axis=1)[:, -1]
    lanes = lanes.reshape(rows, -1, 32)
    for d in (16, 8, 4, 2, 1):
        lanes = lanes + lanes[:, :, np.arange(32) ^ d]
    warps = lanes[:, :, 0]
    while warps.shape[1] > 1:
        a, b = np.split(warps, 2, axis=1)
        warps = a + b
    return warps


def _scan(x, prod):
    op = np.multiply if prod else np.add
    identity = 1 if prod else 0
    rows, width = x.shape
    padded = np.pad(x, ((0, 0), (0, -width % 32)), constant_values=identity)
    tiles = padded.reshape(rows, -1, 32)
    for d in (1, 2, 4, 8, 16):
        tiles[:, :, d:] = op(tiles[:, :, d:], tiles[:, :, :-d])
    carries = np.full(tiles.shape[:2], identity, np.float32)
    carries[:, 1:] = op.accumulate(tiles[:, :-1, -1], axis=1)
    return op(tiles, carries[:, :, None]).reshape(rows, -1)[:, :width]


@pytest.mark.parametrize("dtype", ("float32",) + _HALF)
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("width", _WIDTHS)
def test_normalize_and_centered_variance(width, offset, dtype):
    rng = np.random.default_rng(width)
    # Exact binary fractions keep square products independent of FMA contraction.
    x = rng.integers(-512, 513, size=(9, width)).astype(np.float32) / 128
    x[0] = 0
    x[1] = 1e-30
    x[2] = 1e30
    x[3, -1] = np.nan
    x[4, 0] = np.inf
    x[5] = -0.0
    x[6] = 1e-15
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), np.errstate(all="ignore"):
        v = _input(x, dtype, offset)
        x = _round(x, dtype)
        eps = np.float32(1e-12)
        inv = 1 / np.maximum(np.sqrt(_row_sum(x * x)), eps)
        _check(jt.ops.fast_reduce_ext(v, 4, float(eps), False), x * inv, dtype)
        if dtype == "float32":
            return
        x = rng.standard_normal((9, width), dtype=np.float32)
        x[:5] += 1000
        x[5] = 0
        x[6, 0] = np.inf
        x[7, -1] = np.nan
        v = _input(x, dtype, offset)
        x = _round(x, dtype)
        d = x - _row_sum(x) / np.float32(width)
        sq = _row_sum(d * d)[:, 0]
        for correction in (0, 1):
            # FastReduceExtOp follows PyTorch's Welford finalize contract:
            # a nonpositive divisor (width <= correction) yields NaN when m2 == 0
            # or the mean is non-finite (width == 1 has m2 == 0 on all finite rows).
            var = sq / np.float32(width - correction) if width > correction else np.full_like(sq, np.nan)
            for kind, ref in enumerate((var, np.sqrt(var))):
                _check(jt.ops.fast_reduce_ext(v, kind, float(correction), False), ref, dtype)


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("width", _WIDTHS)
def test_scan(width, offset, dtype):
    rng = np.random.default_rng(width)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), np.errstate(all="ignore"):
        for prod in (False, True):
            x = rng.standard_normal((7, width), dtype=np.float32)
            if prod:
                x = 1 + x / 64
            x[0] = 0
            x[1, width // 2] = np.nan
            x[2, min(width - 1, 255)] = np.inf
            x[2, 256:] = 0
            x[3, ::2] = -1
            x[4, :256] = 2
            x[4, 256:] = 0.5
            v = _input(x, dtype, offset)
            _check(jt.ops.fast_scan(v, -1, prod), _scan(_round(x, dtype), prod), dtype)


@pytest.mark.parametrize("dtype", ("float32",) + _HALF)
def test_few_rows_block_reduction(dtype):
    # The block path also handles short rows when fewer than eight are present.
    x = np.arange(3 * 128, dtype=np.float32).reshape(3, 128) / 512
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        v = _input(x, dtype, 0)
        x = _round(x, dtype)
        inv = 1 / np.maximum(np.sqrt(_row_sum(x * x)), np.float32(2.5))
        _check(jt.ops.fast_reduce_ext(v, 4, 2.5, False), x * inv, dtype)
        if dtype in _HALF:
            d = x - _row_sum(x) / x.shape[1]
            _check(jt.ops.fast_reduce_ext(v, 0, 0.0, False), _row_sum(d * d)[:, 0] / x.shape[1], dtype)
