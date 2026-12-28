"""Real Ascend 910B tests for native ACL SegmentedOp (all 5 modes, fwd + bwd, zero fallback)."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


def _require_acl():
    require_accelerator("acl")


MODES = ("sum", "mean", "max", "min", "softmax")
DTYPES = ("float32", "float16", "bfloat16")


def _fetch_segmented_npu(v, expect_dtype=None):
    v.sync()
    if expect_dtype is not None:
        assert str(v.dtype) == expect_dtype
    if v.numel():
        assert v.location() == "device"
    arr = v.float32().numpy() if str(v.dtype) == "bfloat16" else v.numpy()
    return arr.astype(np.float32) if expect_dtype is not None else arr


def _ref_fwd_bwd(x_np, offsets, mode, w_np):
    x = x_np.astype(np.float64)
    w = w_np.astype(np.float64)
    S = len(offsets) - 1
    out_shape = x.shape if mode == "softmax" else (S,) + x.shape[1:]
    out = np.empty(out_shape, dtype=np.float64)
    dx = np.zeros_like(x, dtype=np.float64)
    for s in range(S):
        lo, hi = int(offsets[s]), int(offsets[s + 1])
        length = hi - lo
        part = x[lo:hi]
        if mode == "sum":
            out[s] = part.sum(axis=0) if length else 0.0
            if length:
                dx[lo:hi] = w[s]
        elif mode == "mean":
            out[s] = part.mean(axis=0) if length else 0.0
            if length:
                dx[lo:hi] = w[s] / length
        elif mode in ("max", "min"):
            if length == 0:
                out[s] = -np.inf if mode == "max" else np.inf
            else:
                best = np.maximum.reduce(part, axis=0) if mode == "max" else np.minimum.reduce(part, axis=0)
                out[s] = best
                wins = (part == best) | (np.isnan(part) & np.isnan(best))
                cnt = wins.sum(axis=0)
                dx[lo:hi] = np.where(wins, w[s] / np.maximum(cnt, 1), 0.0)
        else:
            if length:
                m = np.maximum.reduce(part, axis=0)
                e = np.exp(part - m)
                p = e / e.sum(axis=0)
                out[lo:hi] = p
                dot = (p * w[lo:hi]).sum(axis=0)
                dx[lo:hi] = p * (w[lo:hi] - dot)
    return out.astype(np.float32), dx.astype(np.float32)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", [1, 7, 16, 128])
def test_acl_segmented_all_modes_fwd_bwd_no_fallback(mode, dtype, width):
    _require_acl()
    offsets = np.array([0, 0, 1, 4, 21, 21, 149, 517], dtype=np.int64)
    shape = (int(offsets[-1]), width) if width > 1 else (int(offsets[-1]),)
    rng = np.random.RandomState(567)
    data = (rng.randint(-32, 33, size=shape) / 16.0).astype(np.float32)
    out_shape = shape if mode == "softmax" else (len(offsets) - 1,) + shape[1:]
    w_np = (rng.randint(-16, 17, size=out_shape) / 16.0).astype(np.float32)

    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        x = jt.array(data, dtype=dtype)
        w = jt.array(w_np, dtype=dtype)
        off = jt.array(offsets, dtype="int64")
        xq = _fetch_segmented_npu(x).astype(np.float32)
        wq = _fetch_segmented_npu(w).astype(np.float32)
        ref_y, ref_dx = _ref_fwd_bwd(xq, offsets, mode, wq)

        y = getattr(jt, "segmented_" + mode)(x, off)
        dx = jt.grad((y.float32() * w.float32()).sum(), x)
        jt.sync_all(True)

        assert str(y.dtype) == dtype
        assert str(dx.dtype) == dtype
        tol = {"float32": 1e-4, "float16": 5e-3, "bfloat16": 2e-2}[dtype]
        np.testing.assert_allclose(_fetch_segmented_npu(y).astype(np.float32), ref_y, rtol=tol, atol=tol)
        np.testing.assert_allclose(_fetch_segmented_npu(dx).astype(np.float32), ref_dx, rtol=tol, atol=tol)


@pytest.mark.parametrize("off_dtype", ["int32", "int64"])
@pytest.mark.parametrize("width", [1, 7, 16, 1088])
def test_acl_segmented_ties_nan_empty_and_extreme_logits(off_dtype, width):
    _require_acl()
    # Includes empty segment, tied maxima/minima, NaN ties, and extreme logits (+/-80)
    base = np.array([1.0, 4.0, 4.0, -2.0, np.nan, 3.0, np.nan, -80.0, 80.0, 80.0], dtype=np.float32)
    x_np = np.repeat(base[:, None], width, axis=1)
    offsets = np.array([0, 0, 4, 7, 10], dtype=off_dtype)
    rng = np.random.RandomState(11)
    w_seg = rng.randn(4, width).astype(np.float32)

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        x = jt.array(x_np)
        off = jt.array(offsets, dtype=off_dtype)
        for mode in ("max", "min"):
            ref_y, ref_dx = _ref_fwd_bwd(x_np, offsets, mode, w_seg)
            y = getattr(jt, "segmented_" + mode)(x, off)
            dx = jt.grad((y * jt.array(w_seg)).sum(), x)
            jt.sync_all(True)
            np.testing.assert_allclose(_fetch_segmented_npu(y), ref_y, rtol=1e-5, atol=1e-5, equal_nan=True)
            np.testing.assert_allclose(_fetch_segmented_npu(dx), ref_dx, rtol=1e-5, atol=1e-5, equal_nan=True)

        # Extreme logits softmax stability (segment 3: [-80, 80, 80] -> [0, 0.5, 0.5])
        x_sm = np.where(np.isnan(x_np), 0.0, x_np)
        w_tok = rng.randn(10, width).astype(np.float32)
        ref_y, ref_dx = _ref_fwd_bwd(x_sm, offsets, "softmax", w_tok)
        xs = jt.array(x_sm)
        ys = jt.segmented_softmax(xs, off)
        dxs = jt.grad((ys * jt.array(w_tok)).sum(), xs)
        jt.sync_all(True)
        np.testing.assert_allclose(_fetch_segmented_npu(ys), ref_y, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_fetch_segmented_npu(dxs), ref_dx, rtol=1e-5, atol=1e-5)


def test_acl_segmented_views_and_long_singleton():
    """Tests non-contiguous transposed inputs, strided offsets, and unaligned long slices."""
    _require_acl()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4)).transpose(0, 1)
        off = jt.array([0, -1, 2, -1, 4], dtype="int32")[::2]
        out = jt.segmented_sum(x, off)
        jt.sync_all(True)
        np.testing.assert_array_equal(_fetch_segmented_npu(out), [[1, 9, 17], [5, 13, 21]])

        # Long segment + empty segment + unaligned packed input
        data = np.random.RandomState(19).randn(4097, 129).astype(np.float32)
        offsets = np.array([0, 1, 1, 4097], dtype=np.int32)
        a = data.ravel()[1:1 + 4097 * 128].reshape(4097, 128)
        xv = jt.array(data.ravel())[1:1 + 4097 * 128].reshape((4097, 128))
        y = jt.segmented_softmax(xv, jt.array(offsets, dtype="int32"))
        dx = jt.grad((y * jt.array(a)).sum(), xv)
        jt.sync_all(True)
        ref_y, ref_dx = _ref_fwd_bwd(a, offsets, "softmax", a)
        np.testing.assert_allclose(_fetch_segmented_npu(y), ref_y, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(_fetch_segmented_npu(dx), ref_dx, rtol=1e-4, atol=1e-5)


def test_acl_segmented_empty_tokens():
    """Zero tokens with nonempty segments returns empty-segment identities cleanly."""
    _require_acl()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.empty((0, 16), dtype="float32")
        off = jt.array([0, 0, 0], dtype="int32")
        np.testing.assert_array_equal(_fetch_segmented_npu(jt.segmented_sum(x, off)), np.zeros((2, 16), np.float32))
        np.testing.assert_array_equal(_fetch_segmented_npu(jt.segmented_mean(x, off)), np.zeros((2, 16), np.float32))
        np.testing.assert_array_equal(_fetch_segmented_npu(jt.segmented_max(x, off)), np.full((2, 16), -np.inf, np.float32))
        np.testing.assert_array_equal(_fetch_segmented_npu(jt.segmented_min(x, off)), np.full((2, 16), np.inf, np.float32))
        y_sm = jt.segmented_softmax(x, off)
        jt.sync_all(True)
        assert tuple(y_sm.shape) == (0, 16)
