"""Tests for ReindexReduceOp FP32 accumulation (FP16/BF16) and native mean reduction."""
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), auto_convert_64_to_32=0,
                       amp_reg=0), forbid_backend_fallbacks():
        yield request.param
        jt.sync_all(True)


def _read(x, device):
    x.sync()
    if x.numel():
        assert x.location() == ("device" if device == "cuda" else "cpu")
    if str(x.dtype) == "bfloat16":
        return x.float32().numpy()
    return x.numpy()


def _ref_reindex_mean(arr, idx, out_len, overflow_mask=None):
    arr64 = np.asarray(arr, dtype=np.float64)
    idx_np = np.asarray(idx, dtype=np.int64)
    sums = np.zeros((out_len,) + arr64.shape[1:], dtype=np.float64)
    counts = np.zeros((out_len,) + arr64.shape[1:], dtype=np.float64)
    for i in range(arr64.shape[0]):
        if overflow_mask is not None and overflow_mask[i]:
            continue
        b = int(idx_np[i])
        if 0 <= b < out_len:
            sums[b] += arr64[i]
            counts[b] += 1.0
    out = np.zeros_like(sums)
    nz = counts > 0
    out[nz] = sums[nz] / counts[nz]
    return out, counts


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_high_fanin_add(device, dtype):
    """High-fan-in FP16/BF16 scatter-add accumulates in FP32 to avoid collapse/overflow."""
    # Native BF16 stops incrementing at 256 (for 1.0) and FP16 at 2048 (for 1.0).
    # Scattering 6000 contributions into bin 0 and 5000 into bin 1 requires FP32 accumulation.
    n = 11000
    vals_np = np.full((n, 2), 0.5, dtype=np.float32)
    vals_np[:6000, 1] = 0.25
    vals_np[6000:, 1] = 0.5
    idx_np = np.empty(n, dtype=np.int32)
    idx_np[:6000] = 0
    idx_np[6000:] = 1

    y = jt.array(vals_np, dtype=dtype)
    idx = jt.array(idx_np)
    out = y.reindex_reduce("add", [3, 2], ["@e0(i0)", "i1"], extras=[idx])
    assert str(out.dtype) == dtype
    got = _read(out, device)

    # Expected: bin 0 -> [3000.0, 1500.0], bin 1 -> [2500.0, 2500.0], bin 2 -> [0.0, 0.0].
    expected = np.array([[3000.0, 1500.0], [2500.0, 2500.0], [0.0, 0.0]], dtype=np.float32)
    expected_q = _read(jt.array(expected, dtype=dtype), device)
    np.testing.assert_allclose(got, expected_q, rtol=1e-3, atol=1.0)
    # Specifically assert against the low-precision collapse threshold (256 / 2048).
    assert got[0, 0] > 2900.0
    assert got[0, 1] > 1400.0
    assert got[1, 0] > 2400.0
    assert got[2, 0] == 0.0 and got[2, 1] == 0.0

    # Large-offset cancellation: 2048 + 4096 * 0.25 - 2048 = 1024 (exact in FP16 and BF16).
    # Without FP32 accumulation, adding 0.25 to 2048 loses every 0.25 in both FP16 and BF16.
    c_vals = np.full(4098, 0.25, dtype=np.float32)
    c_vals[0] = 2048.0
    c_vals[-1] = -2048.0
    c_idx = np.zeros(4098, dtype=np.int32)
    c_out = jt.array(c_vals, dtype=dtype).reindex_reduce("add", [1], ["@e0(i0)"], extras=[jt.array(c_idx)])
    assert str(c_out.dtype) == dtype
    np.testing.assert_allclose(_read(c_out, device), np.array([1024.0], dtype=np.float32), atol=1e-2)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_add_grad_before_and_after_sync(device, dtype):
    """Verify FP32-accumulated add works identically for grad-before-sync, sync-before-grad, and no_grad sync."""
    n = 6000
    idx_np = np.zeros(n, dtype=np.int32)
    idx_np[3000:] = 1
    vals_np = np.full((n,), 0.5, dtype=np.float32)
    w_np = np.array([2.0, -3.0, 5.0], dtype=np.float32)

    # 1) grad before sync (lazy)
    y1 = jt.array(vals_np, dtype=dtype).start_grad()
    idx1 = jt.array(idx_np)
    out1 = y1.reindex_reduce("add", [3], ["@e0(i0)"], extras=[idx1])
    dy1 = jt.grad((out1 * jt.array(w_np, dtype=dtype)).sum(), y1)
    out1_v, dy1_v = _read(out1, device), _read(dy1, device)

    # 2) sync before grad (triggers graph_optimize before backward)
    y2 = jt.array(vals_np, dtype=dtype).start_grad()
    idx2 = jt.array(idx_np)
    out2 = y2.reindex_reduce("add", [3], ["@e0(i0)"], extras=[idx2])
    out2_v = _read(out2, device)
    dy2 = jt.grad((out2 * jt.array(w_np, dtype=dtype)).sum(), y2)
    dy2_v = _read(dy2, device)

    # 3) sync inside no_grad, then grad outside no_grad
    y3 = jt.array(vals_np, dtype=dtype).start_grad()
    idx3 = jt.array(idx_np)
    out3 = y3.reindex_reduce("add", [3], ["@e0(i0)"], extras=[idx3])
    with jt.no_grad():
        out3_v = _read(out3, device)
    dy3 = jt.grad((out3 * jt.array(w_np, dtype=dtype)).sum(), y3)
    dy3_v = _read(dy3, device)

    expected_out = np.array([1500.0, 1500.0, 0.0], dtype=np.float32)
    expected_dy = np.where(idx_np == 0, 2.0, -3.0).astype(np.float32)
    for ov, dv in ((out1_v, dy1_v), (out2_v, dy2_v), (out3_v, dy3_v)):
        np.testing.assert_allclose(ov, expected_out, rtol=1e-2, atol=1.0)
        np.testing.assert_array_equal(dv, expected_dy)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reindex_and_getitem_backward_wrap_neg_check_bounds(device, dtype):
    """ReindexOp::grad sets wrap_neg/check_bounds on ReindexReduceOp; must stay type-safe and FP32-accurate."""
    # 1) Direct reindex with high-fan-in gather (5000 duplicates -> bin 1)
    n = 5000
    table = jt.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=dtype).start_grad()
    idx = jt.array(np.ones(n, dtype=np.int32))
    gathered = table.reindex([n, 2], ["@e0(i0)", "i1"], extras=[idx])
    dtable = jt.grad((gathered * jt.array(0.5, dtype=dtype)).sum(), table)
    assert str(dtable.dtype) == dtype
    got = _read(dtable, device)
    expected = np.array([[0.0, 0.0], [2500.0, 2500.0], [0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(got, expected, rtol=1e-2, atol=1.0)
    assert got[1, 0] > 2400.0

    # 2) On CUDA, `_ops.getitem` with a fusable consumer lowers via `getitem_to_fusable_reindex`
    # into `ReindexOp(wrap_neg=True, check_bounds=True)`, so `jt.grad` exercises
    # `ReindexOp::grad -> static_cast<ReindexReduceOp*>(g->input())` setting `wrap_neg` & `check_bounds`.
    if device == "cuda":
        from jittor_core import ops as _ops
        table2 = jt.array([[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]], dtype=dtype).start_grad()
        neg_idx = jt.array(np.full(n, -1, dtype=np.int32))
        scaled2 = _ops.getitem(table2, (neg_idx,)) * jt.array(0.5, dtype=dtype)
        scaled2.sync()
        dtable2 = jt.grad(scaled2.sum(), table2)
        assert dtable2._producer_op() == "reindex_reduce.add"
        assert str(dtable2.dtype) == dtype
        got2 = _read(dtable2, device)
        expected2 = _read(jt.array([[0.0, 0.0], [0.0, 0.0], [2500.0, 2500.0]], dtype=dtype), device)
        np.testing.assert_allclose(got2, expected2, rtol=1e-2, atol=1.0)
        assert got2[2, 0] > 2400.0

    # 3) Multiply and maximum backward on FP16/BF16 (invokes mk_rr(..., ns_add))
    v = jt.array([2.0, 0.0, 3.0, 3.0], dtype=dtype).start_grad()
    b_idx = jt.array([0, 0, 1, 1], dtype="int32")
    prod_out = v.reindex_reduce("multiply", [2], ["@e0(i0)"], extras=[b_idx])
    dv_prod = jt.grad(prod_out.sum(), v)
    np.testing.assert_allclose(_read(dv_prod, device), [0.0, 2.0, 3.0, 3.0], atol=1e-2)

    max_out = v.reindex_reduce("maximum", [2], ["@e0(i0)"], extras=[b_idx])
    dv_max = jt.grad(max_out.sum(), v)
    np.testing.assert_allclose(_read(dv_max, device), [1.0, 0.0, 0.5, 0.5], atol=1e-2)


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_reindex_reduce_mean_forward_and_backward(device, dtype):
    """Native mean forward/backward with empty bins, overflow_conditions, and analytical grad."""
    rng = np.random.default_rng(771)
    # 12 entries mapping to 5 bins: bin 0 (3 hits), bin 1 (0 hits - empty!), bin 2 (1 hit),
    # bin 3 (4 hits, 1 masked by overflow_conditions -> 3 valid), bin 4 (3 hits, 1 OOB ignored).
    idx_np = np.array([0, 0, 0, 2, 3, 3, 3, 3, 4, 4, 4, -1], dtype=np.int32)
    raw = rng.uniform(-2.0, 2.0, size=(12, 3)).astype(np.float64)
    w_np = rng.uniform(-1.5, 1.5, size=(5, 3)).astype(np.float64)
    # Overflow condition excludes i0 == 5 (one of the bin-3 entries).
    ofd = ["i0 == 5"]
    ov_mask = np.zeros(12, dtype=bool)
    ov_mask[5] = True

    y = jt.array(raw, dtype=dtype).start_grad()
    idx = jt.array(idx_np)
    out = y.reindex_reduce("mean", [5, 3], ["@e0(i0)", "i1"], overflow_conditions=ofd, extras=[idx])
    assert str(out.dtype) == dtype

    w = jt.array(w_np, dtype=dtype).stop_grad()
    dy = jt.grad((out * w).sum(), y)
    assert str(dy.dtype) == dtype

    got_out = _read(out, device)
    got_dy = _read(dy, device)

    # Quantize inputs to match exact input dtype precision
    q_raw = _read(jt.array(raw, dtype=dtype), device)
    q_w = _read(jt.array(w_np, dtype=dtype), device)
    ref_out, counts = _ref_reindex_mean(q_raw, idx_np, 5, ov_mask)
    ref_dy = np.zeros_like(q_raw, dtype=np.float64)
    for i in range(12):
        b = int(idx_np[i])
        if not ov_mask[i] and 0 <= b < 5:
            ref_dy[i] = q_w[b] / counts[b]

    tol = {"float64": 1e-12, "float32": 1e-5, "float16": 5e-3, "bfloat16": 2e-2}[dtype]
    assert np.all(np.isfinite(got_out))
    assert np.all(np.isfinite(got_dy))
    # Empty bin 1 must be exact zero (no NaN division by zero).
    np.testing.assert_array_equal(got_out[1], np.zeros(3, dtype=np.float32))
    # Overflowed entry i0==5 and OOB entry i0==11 must receive zero gradient.
    np.testing.assert_array_equal(got_dy[5], np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(got_dy[11], np.zeros(3, dtype=np.float32))
    np.testing.assert_allclose(got_out, ref_out, rtol=tol, atol=tol)
    np.testing.assert_allclose(got_dy, ref_dy, rtol=tol, atol=tol)


def test_reindex_reduce_mean_finite_diff_and_second_order(device):
    """Finite-difference gradcheck in float64 and second-order AD for reindex_reduce('mean')."""
    rng = np.random.default_rng(909)
    raw = rng.uniform(-1.5, 1.5, size=(10, 2)).astype(np.float64)
    idx_np = np.array([0, 0, 2, 2, 2, 4, 4, 4, 4, 99], dtype=np.int32)  # bins 1, 3 empty; last OOB
    w_np = rng.uniform(-1.0, 1.0, size=(5, 2)).astype(np.float64)
    ofd = ["i0 == 6"]
    ov_mask = np.zeros(10, dtype=bool)
    ov_mask[6] = True

    y = jt.array(raw, dtype="float64").start_grad()
    idx = jt.array(idx_np)
    out = y.reindex_reduce("mean", [5, 2], ["@e0(i0)", "i1"], overflow_conditions=ofd, extras=[idx])
    dy = jt.grad((out * jt.array(w_np, dtype="float64")).sum(), y)

    eps = 1e-6
    num_dy = np.zeros_like(raw)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            r_p = raw.copy(); r_p[i, j] += eps
            r_m = raw.copy(); r_m[i, j] -= eps
            lp = (_ref_reindex_mean(r_p, idx_np, 5, ov_mask)[0] * w_np).sum()
            lm = (_ref_reindex_mean(r_m, idx_np, 5, ov_mask)[0] * w_np).sum()
            num_dy[i, j] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(_read(dy, device), num_dy, rtol=1e-7, atol=1e-7)

    # Second-order gradient of 0.5 * sum(mean(y)^2): d^2/dy^2 (0.5 * (y_b_mean)^2) applied to v
    v_np = rng.uniform(-1.0, 1.0, size=(10, 2)).astype(np.float64)
    y2 = jt.array(raw, dtype="float64").start_grad()
    out2 = y2.reindex_reduce("mean", [5, 2], ["@e0(i0)", "i1"], overflow_conditions=ofd, extras=[idx])
    g1 = jt.grad(0.5 * (out2 * out2).sum(), y2, retain_graph=True)
    hvp = jt.grad((g1 * jt.array(v_np, dtype="float64").stop_grad()).sum(), y2)

    # Analytical HVP: reindex(mean(v) / count)
    v_mean, counts = _ref_reindex_mean(v_np, idx_np, 5, ov_mask)
    expected_hvp = np.zeros_like(v_np)
    for i in range(10):
        b = int(idx_np[i])
        if not ov_mask[i] and 0 <= b < 5:
            expected_hvp[i] = v_mean[b] / counts[b]
    np.testing.assert_allclose(_read(hvp, device), expected_hvp, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reindex_reduce_mean_high_fanin_half_precision(device, dtype):
    """High-fan-in FP16/BF16 mean avoids numerator/denominator overflow via FP32 accumulation."""
    n = 6000
    # Half 1.0, half 3.0 -> exact mean is 2.0 (sum=12000 would stagnate in BF16/FP16).
    vals = np.empty(n, dtype=np.float32)
    vals[:3000] = 1.0
    vals[3000:] = 3.0
    idx = np.zeros(n, dtype=np.int32)
    y = jt.array(vals, dtype=dtype).start_grad()
    out = y.reindex_reduce("mean", [2], ["@e0(i0)"], extras=[jt.array(idx)])
    assert str(out.dtype) == dtype
    got = _read(out, device)
    np.testing.assert_allclose(got, np.array([2.0, 0.0], dtype=np.float32), atol=1e-2)
    # Backward: dout=[6000.0, 0.0] -> dy = 6000 / 6000 = 1.0
    dy = jt.grad((out * jt.array([6000.0, 0.0], dtype=dtype)).sum(), y)
    np.testing.assert_allclose(_read(dy, device), np.ones(n, dtype=np.float32), atol=1e-2)


def test_reindex_reduce_mean_int_bool_and_empty(device):
    """Integer/bool inputs promote to float for mean; empty inputs/outputs return zeros safely."""
    idx = jt.array([0, 0, 2, 2, 2], dtype="int32")
    x_i32 = jt.array([1, 2, 3, 4, 5], dtype="int32")
    m_i32 = x_i32.reindex_reduce("mean", [4], ["@e0(i0)"], extras=[idx])
    assert str(m_i32.dtype) == "float32"
    np.testing.assert_allclose(_read(m_i32, device), [1.5, 0.0, 4.0, 0.0], atol=1e-6)

    x_i64 = jt.array([1, 2, 3, 4, 5], dtype="int64")
    m_i64 = x_i64.reindex_reduce("mean", [4], ["@e0(i0)"], extras=[idx])
    assert str(m_i64.dtype) == "float64"
    np.testing.assert_allclose(_read(m_i64, device), [1.5, 0.0, 4.0, 0.0], atol=1e-12)

    x_bool = jt.array([True, False, True, True, False], dtype="bool")
    m_bool = x_bool.reindex_reduce("mean", [4], ["@e0(i0)"], extras=[idx])
    assert str(m_bool.dtype) == "float32"
    np.testing.assert_allclose(_read(m_bool, device), [0.5, 0.0, 2.0 / 3.0, 0.0], atol=1e-6)

    # Empty input -> all-zero output (no NaN)
    empty_in = jt.zeros((0, 4), dtype="float32")
    empty_idx = jt.zeros((0,), dtype="int32")
    m_empty = empty_in.reindex_reduce("mean", [3, 4], ["@e0(i0)", "i1"], extras=[empty_idx])
    np.testing.assert_array_equal(_read(m_empty, device), np.zeros((3, 4), dtype=np.float32))

    # Empty output shape
    nonempty = jt.ones((3, 4), dtype="float32")
    m_empty_out = nonempty.reindex_reduce("mean", [0, 4], ["i0", "i1"])
    assert tuple(m_empty_out.shape) == (0, 4)

    # Shape/index mismatch still raises RuntimeError
    with pytest.raises(RuntimeError, match="Number of shape and indexes should be the same"):
        nonempty.reindex_reduce("mean", [3, 4], ["i0"])


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_scatter_reduce_compat(device, dtype):
    """Existing scatter_reduce(sum/mean) remains compatible and accurate under FP32 accumulation."""
    n = 5000
    x = jt.zeros((3,), dtype=dtype)
    idx = jt.array(np.zeros(n, dtype=np.int64))
    src = jt.array(np.full(n, 0.5, dtype=np.float32), dtype=dtype)
    out_sum = x.scatter_reduce(0, idx, src, reduce="sum", include_self=True)
    np.testing.assert_allclose(_read(out_sum, device), [2500.0, 0.0, 0.0], rtol=1e-2, atol=1.0)
    out_mean = x.scatter_reduce(0, idx, src, reduce="mean", include_self=False)
    np.testing.assert_allclose(_read(out_mean, device), [0.5, 0.0, 0.0], rtol=1e-2, atol=1e-2)
