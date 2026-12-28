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


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("mode", ["sum", "mean", "max", "min", "softmax"])
@pytest.mark.parametrize("width", [64, 128, 256])
def test_acl_segmented_batched_burst_short_and_long_segments(dtype, mode, width):
    _require_acl()
    lengths = [0, 1, 7, 19, 85, 3, 140, 12]
    offsets_np = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total_tokens = int(offsets_np[-1])
    rng = np.random.default_rng(19041 + width)
    x_np = rng.uniform(-1.5, 1.5, size=(total_tokens, width)).astype(np.float32)
    if mode in ("max", "min"):
        s3 = int(offsets_np[3])
        x_np[s3 + 2, :16] = 4.0 if mode == "max" else -4.0
        x_np[s3 + 9, :16] = 4.0 if mode == "max" else -4.0
        s2 = int(offsets_np[2])
        x_np[s2 + 3, :8] = np.nan
    w_shape = (total_tokens, width) if mode == "softmax" else (len(lengths), width)
    w_np = rng.uniform(-1.0, 1.0, size=w_shape).astype(np.float32)

    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        x = jt.array(x_np, dtype=dtype)
        off = jt.array(offsets_np, dtype="int64")
        w = jt.array(w_np, dtype=dtype)
        x_q = _fetch_segmented_npu(x).astype(np.float32)
        w_q = _fetch_segmented_npu(w).astype(np.float32)
        fn = {
            "sum": jt.segmented_sum,
            "mean": jt.segmented_mean,
            "max": jt.segmented_max,
            "min": jt.segmented_min,
            "softmax": jt.segmented_softmax,
        }[mode]
        y = fn(x, off)
        dx = jt.grad((y * w).sum(), x)
        got_y = _fetch_segmented_npu(y).astype(np.float32)
        got_dx = _fetch_segmented_npu(dx).astype(np.float32)
        jt.sync_all(True)

    ref_y = np.zeros(w_shape, dtype=np.float64)
    ref_dx = np.zeros_like(x_q, dtype=np.float64)
    for s, l in enumerate(lengths):
        a, b = int(offsets_np[s]), int(offsets_np[s + 1])
        if l == 0:
            if mode == "max":
                ref_y[s] = -np.inf
            elif mode == "min":
                ref_y[s] = np.inf
            continue
        seg = x_q[a:b].astype(np.float64)
        if mode == "sum":
            ref_y[s] = seg.sum(axis=0)
            ref_dx[a:b] = w_q[s]
        elif mode == "mean":
            ref_y[s] = seg.mean(axis=0)
            ref_dx[a:b] = w_q[s] / float(l)
        elif mode in ("max", "min"):
            best = seg.max(axis=0) if mode == "max" else seg.min(axis=0)
            has_nan = np.isnan(seg).any(axis=0)
            best = np.where(has_nan, np.nan, best)
            ref_y[s] = best
            is_best = np.where(np.isnan(best)[None, :], np.isnan(seg), seg == best[None, :])
            cnt = np.maximum(is_best.sum(axis=0), 1.0)
            ref_dx[a:b] = np.where(is_best, w_q[s][None, :] / cnt[None, :], 0.0)
        else:
            mx = seg.max(axis=0, keepdims=True)
            ex = np.exp(seg - mx)
            sm = ex / ex.sum(axis=0, keepdims=True)
            ref_y[a:b] = sm
            dy = w_q[a:b].astype(np.float64)
            dot = (sm * dy).sum(axis=0, keepdims=True)
            ref_dx[a:b] = sm * (dy - dot)

    tol = 1e-4 if dtype == "float32" else (2e-2 if dtype == "bfloat16" else 1e-2)
    fin_y = np.isfinite(ref_y)
    np.testing.assert_allclose(got_y[fin_y], ref_y[fin_y], rtol=tol, atol=tol)
    assert np.array_equal(np.isnan(got_y), np.isnan(ref_y))
    assert np.array_equal(np.isinf(got_y), np.isinf(ref_y))
    fin_dx = np.isfinite(ref_dx)
    np.testing.assert_allclose(got_dx[fin_dx], ref_dx[fin_dx], rtol=tol, atol=tol)
