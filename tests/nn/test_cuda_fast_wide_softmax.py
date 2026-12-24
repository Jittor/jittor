"""Contiguous native CUDA softmax and its backward, including offset views."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator


WIDTHS = (64, 256, 512, 513, 1024, 1025, 1536, 2048, 3072, 4096, 4104,
          8192, 32000, 151936)
RTOL = {"float32": 4e-6, "float16": 1e-3, "bfloat16": 8e-3}


def _input(raw, dtype, offset):
    if not offset:
        return jt.array(raw).cast(dtype).sync()
    buf = np.pad(raw.ravel(), (offset, 8), constant_values=np.nan)
    v = jt.array(buf).cast(dtype)._strided_view(raw.shape, (raw.shape[1], 1), offset).sync()
    assert v.device_raw_ptr % 16 != 0
    return v


def _check(raw, grad, dtype, log, offset=0, copies=1):
    x = _input(raw, dtype, offset)
    g = _input(grad, dtype, offset)
    if copies > 1:
        # Exercise the full launch grid without constructing a multi-GB
        # float64 host reference. Check the last tile after both launches.
        shape = (copies, *raw.shape)
        x = x.broadcast(shape).contiguous().reshape((-1, raw.shape[1])).sync()
        g = g.broadcast(shape).contiguous().reshape((-1, raw.shape[1])).sync()
    # These producer names plus contiguous storage select cuda_fast_softmax
    # and cuda_fast_softmax_bwd in FastSoftmax{,Bwd}Op::run.
    assert x._storage_is_contiguous() and g._storage_is_contiguous()
    y = jt.ops.fast_softmax(x, -1, log)
    assert y._producer_op() == "fast_softmax"
    y.sync()
    assert y._storage_is_contiguous()
    dx = jt.ops.fast_softmax_bwd(y, g, -1, log)
    assert dx._producer_op() == "fast_softmax_bwd"
    dx.sync()
    assert y.location() == dx.location() == "device"

    def reference_tile(v):
        if copies > 1:
            v = v._strided_view(raw.shape, (raw.shape[1], 1), (copies - 1) * raw.size)
        return v.float32().numpy().astype(np.float64)

    a, b, out, actual = map(reference_tile, (x, g, y, dx))
    with np.errstate(invalid="ignore", over="ignore"):
        shifted = a - a.max(-1, keepdims=True)
        weights = np.exp(shifted)
        total = weights.sum(-1, keepdims=True)
        expected = shifted - np.log(total) if log else weights / total
        # Backward receives the rounded saved output, especially important
        # for log probabilities in BF16.
        if log:
            derivative = b - np.exp(out) * b.sum(-1, keepdims=True)
        else:
            derivative = out * (b - (out * b).sum(-1, keepdims=True))
        if dtype == "float16":
            # A difference of two finite half logits can overflow half.
            expected = expected.astype(np.float16).astype(np.float64)
            derivative = derivative.astype(np.float16).astype(np.float64)
    atol = 6e-8 if dtype == "float16" else 1e-10
    np.testing.assert_allclose(out, expected, rtol=RTOL[dtype], atol=2e-6 if log else atol,
                               equal_nan=True)
    np.testing.assert_allclose(actual, derivative, rtol=RTOL[dtype], atol=4e-6 if log else 1e-7,
                               equal_nan=True)


@pytest.mark.parametrize("dtype", RTOL)
@pytest.mark.parametrize("log", [False, True])
def test_fast_softmax_shapes(dtype, log):
    require_accelerator("cuda")
    rng = np.random.default_rng(2048)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        for width in WIDTHS:
            for rows in (1, 4, 16, 128, 1024):
                tile = min(rows, 16) if rows * width > 2**21 else rows
                shape = (tile, width)
                _check(rng.standard_normal(shape, dtype=np.float32),
                       rng.standard_normal(shape, dtype=np.float32), dtype, log, copies=rows // tile)


@pytest.mark.parametrize("dtype", RTOL)
@pytest.mark.parametrize("log", [False, True])
def test_fast_softmax_masks_and_offsets(dtype, log):
    require_accelerator("cuda")
    rng = np.random.default_rng(151936)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        for width in (256, 1024, 1536, 4096, 4104, 8192, 32000, 151936):
            raw = rng.standard_normal((16, width), dtype=np.float32)
            grad = rng.standard_normal(raw.shape, dtype=np.float32)
            raw[0] = -np.inf
            raw[1, ::3] = -np.inf
            raw[2, -1] = np.inf
            raw[3, -1] = np.nan
            raw[4, :-1] = -np.inf
            raw[5, 0:2] = (1e4, -1e4)
            raw[6, 0:2] = (60000, -60000)
            raw[7, :] = -60000
            grad[8] = 0
            grad[9, -1] = np.nan
            raw[10] = -np.inf
            raw[10, 0] = np.nan
            _check(raw, grad, dtype, log)
            if width in (256, 1024, 4096, 8192):
                _check(raw, grad, dtype, log, offset=1)
