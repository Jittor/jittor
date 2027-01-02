"""Tests for generalized single-pass TupleReduceOp meta-operators.

Covers CPU and CUDA (with backend_fallback='error') parity, edge cases,
numerical stability (Welford catastrophic cancellation), and exact autograd /
float64 finite-difference gradchecks for:
  - tuple_welford:   (mean, var)
  - tuple_logsumexp: (max_val, logsumexp)
  - tuple_argmax:    (values, int64 indices)
  - tuple_argmin:    (values, int64 indices)
"""
import numpy as np
import pytest

import jittor as jt


def _has_cuda():
    try:
        return bool(jt.has_cuda)
    except Exception:
        return False


def _devices():
    devs = ["cpu"]
    if _has_cuda():
        devs.append("cuda")
    return devs


def _device_ctx(device):
    if device == "cuda":
        return jt.flag_scope(use_cuda=1, backend_fallback="error", auto_convert_64_to_32=0)
    return jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0)


def _np_logsumexp(a, axis, keepdims=False):
    m = np.max(a, axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        shifted = np.where(np.isinf(m) & (m < 0), -np.inf, a - m)
        s = np.sum(np.exp(shifted), axis=axis, keepdims=True)
        lse = np.where(
            np.isnan(m),
            np.nan,
            np.where(
                np.isinf(m) & (m < 0),
                -np.inf,
                np.where(np.isinf(m) & (m > 0), np.inf, m + np.log(s)),
            ),
        )
    if not keepdims:
        m = np.squeeze(m, axis=axis)
        lse = np.squeeze(lse, axis=axis)
    return m, lse


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ("float32", "float64", "float16", "bfloat16"))
@pytest.mark.parametrize("unbiased", (True, False))
@pytest.mark.parametrize("keepdims", (False, True))
@pytest.mark.parametrize("shape,dim", [
    ((1,), 0),
    ((7,), 0),
    ((12, 32), -1),
    ((12, 33), -1),
    ((8, 256), -1),
    ((4, 1024), -1),
    ((4, 8192), -1),
    ((16, 48), 0),
    ((6, 37, 24), 1),
    ((2, 5, 19, 12), 2),
])
def test_tuple_welford_forward_matrix(device, dtype, unbiased, keepdims, shape, dim):
    rng = np.random.default_rng(1001)
    x_np = rng.normal(loc=1.5, scale=0.7, size=shape).astype(np.float64)
    if dtype != "float64":
        x_np_in = x_np.astype(np.float32)
    else:
        x_np_in = x_np

    with _device_ctx(device), jt.no_grad():
        x = jt.array(x_np_in).cast(dtype).sync()
        x_ref = x.float64().numpy()
        mean, var = jt.tuple_welford(x, dim=dim, keepdims=keepdims, unbiased=unbiased)
        jt.sync([mean, var])
        assert str(mean.dtype) == dtype and str(var.dtype) == dtype
        if device == "cuda":
            assert mean.location() == "device" and var.location() == "device"

        ddof = 1 if unbiased else 0
        ref_mean = x_ref.mean(axis=dim, keepdims=keepdims)
        if x_ref.shape[dim] - ddof <= 0:
            ref_var = np.full_like(ref_mean, np.nan)
        else:
            ref_var = x_ref.var(axis=dim, ddof=ddof, keepdims=keepdims)

        rtol = 1e-11 if dtype == "float64" else 1e-5 if dtype == "float32" else 2e-2
        atol = 1e-11 if dtype == "float64" else 1e-5 if dtype == "float32" else 2e-2
        np.testing.assert_allclose(mean.float64().numpy(), ref_mean, rtol=rtol, atol=atol)
        np.testing.assert_allclose(var.float64().numpy(), ref_var, rtol=rtol, atol=atol, equal_nan=True)


@pytest.mark.parametrize("device", _devices())
def test_tuple_welford_catastrophic_cancellation(device):
    """Large constant offset + unit noise: naive E[x^2] - E[x]^2 fails catastrophically,
    while single-pass Chan/Welford stays accurate."""
    rng = np.random.default_rng(2025)
    noise = rng.normal(loc=0.0, scale=1.0, size=(16, 2048))
    # Float32: offset 1e4 (1e8 squared exceeds 24-bit mantissa; naive variance loses ~100% precision)
    x32 = (1e4 + noise).astype(np.float32)
    ref_mean32 = x32.astype(np.float64).mean(axis=-1)
    ref_var32 = x32.astype(np.float64).var(axis=-1, ddof=1)
    # Float64: offset 1e8 (1e16 squared exceeds 53-bit mantissa)
    x64 = (1e8 + noise).astype(np.float64)
    ref_mean64 = x64.mean(axis=-1)
    ref_var64 = x64.var(axis=-1, ddof=1)

    # Confirm naive E[x^2] - E[x]^2 suffers catastrophic cancellation on both
    # inputs (>0.5 absolute variance error) while Chan/Welford stays accurate.
    naive_var32 = (x32 * x32).mean(axis=-1) - np.square(x32.mean(axis=-1))
    assert float(np.max(np.abs(naive_var32 - ref_var32))) > 0.5
    naive_var64 = (x64 * x64).mean(axis=-1) - np.square(x64.mean(axis=-1))
    assert float(np.max(np.abs(naive_var64 - ref_var64))) > 0.5

    with _device_ctx(device), jt.no_grad():
        m32, v32 = jt.tuple_welford(jt.array(x32).sync(), dim=-1, unbiased=True)
        m64, v64 = jt.tuple_welford(jt.array(x64).sync(), dim=-1, unbiased=True)
        jt.sync([m32, v32, m64, v64])
        np.testing.assert_allclose(m32.numpy(), ref_mean32, rtol=1e-5, atol=2e-2)
        np.testing.assert_allclose(v32.numpy(), ref_var32, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(m64.numpy(), ref_mean64, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(v64.numpy(), ref_var64, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ("float32", "float64", "float16", "bfloat16"))
@pytest.mark.parametrize("keepdims", (False, True))
@pytest.mark.parametrize("shape,dim", [
    ((1,), 0),
    ((7,), 0),
    ((16, 32), -1),
    ((16, 33), -1),
    ((8, 256), -1),
    ((4, 1024), -1),
    ((4, 8192), -1),
    ((20, 40), 0),
    ((5, 35, 24), 1),
])
def test_tuple_logsumexp_forward_matrix(device, dtype, keepdims, shape, dim):
    rng = np.random.default_rng(3003)
    x_np = rng.normal(loc=0.0, scale=2.0, size=shape).astype(np.float64)
    if dtype != "float64":
        x_np_in = x_np.astype(np.float32)
    else:
        x_np_in = x_np

    with _device_ctx(device), jt.no_grad():
        x = jt.array(x_np_in).cast(dtype).sync()
        x_ref = x.float64().numpy()
        mx, lse = jt.tuple_logsumexp(x, dim=dim, keepdims=keepdims)
        jt.sync([mx, lse])
        assert str(mx.dtype) == dtype and str(lse.dtype) == dtype
        ref_m, ref_lse = _np_logsumexp(x_ref, axis=dim, keepdims=keepdims)
        rtol = 1e-11 if dtype == "float64" else 1e-5 if dtype == "float32" else 2e-2
        atol = 1e-11 if dtype == "float64" else 1e-5 if dtype == "float32" else 2e-2
        np.testing.assert_allclose(mx.float64().numpy(), ref_m, rtol=rtol, atol=atol)
        np.testing.assert_allclose(lse.float64().numpy(), ref_lse, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _devices())
def test_tuple_special_values_and_empty_dim(device):
    with _device_ctx(device), jt.no_grad():
        # LogSumExp & Welford special rows
        arr = np.array([
            [1.0, np.nan, 5.0, np.nan],
            [3.0, 3.0, 2.0, 3.0],
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [np.inf, 1.0, np.inf, 2.0],
            [-np.inf, 2.0, -np.inf, -np.inf],
            [1000.0, 1000.0, 1000.0, 1000.0],
            [-1000.0, -1000.0, -1000.0, -1000.0],
            [np.inf, -np.inf, 0.0, 1.0],
        ], dtype=np.float32)
        x = jt.array(arr).sync()

        mx, lse = jt.tuple_logsumexp(x, dim=-1)
        jt.sync([mx, lse])
        mx_np, lse_np = mx.numpy(), lse.numpy()
        assert np.isnan(mx_np[0]) and np.isnan(lse_np[0])
        np.testing.assert_allclose(mx_np[1], 3.0)
        np.testing.assert_allclose(lse_np[1], 3.0 + np.log(3.0 + np.exp(-1.0)), rtol=1e-5)
        assert mx_np[2] == -np.inf and lse_np[2] == -np.inf
        assert mx_np[3] == np.inf and lse_np[3] == np.inf
        np.testing.assert_allclose(mx_np[4], 2.0)
        np.testing.assert_allclose(lse_np[4], 2.0)
        np.testing.assert_allclose(mx_np[5], 1000.0)
        np.testing.assert_allclose(lse_np[5], 1000.0 + np.log(4.0), rtol=1e-5)
        np.testing.assert_allclose(mx_np[6], -1000.0)
        np.testing.assert_allclose(lse_np[6], -1000.0 + np.log(4.0), rtol=1e-5)
        assert mx_np[7] == np.inf and lse_np[7] == np.inf

        # ArgMax / ArgMin NaN (first NaN wins!) & tie-breaking (first index wins!)
        max_v, max_i = jt.tuple_argmax(x, dim=-1)
        min_v, min_i = jt.tuple_argmin(x, dim=-1)
        jt.sync([max_v, max_i, min_v, min_i])
        assert str(max_i.dtype) == "int64" and str(min_i.dtype) == "int64"
        assert np.isnan(max_v.numpy()[0]) and max_i.numpy()[0] == 1
        assert np.isnan(min_v.numpy()[0]) and min_i.numpy()[0] == 1
        assert max_v.numpy()[1] == 3.0 and max_i.numpy()[1] == 0
        assert min_v.numpy()[1] == 2.0 and min_i.numpy()[1] == 2
        assert max_v.numpy()[2] == -np.inf and max_i.numpy()[2] == 0
        assert min_v.numpy()[2] == -np.inf and min_i.numpy()[2] == 0
        assert max_v.numpy()[3] == np.inf and max_i.numpy()[3] == 0
        assert min_v.numpy()[3] == 1.0 and min_i.numpy()[3] == 1

        # Welford special rows (+inf/+inf -> mean=+inf, var=nan; +inf/-inf -> nan, nan)
        w_m, w_v = jt.tuple_welford(x, dim=-1, unbiased=True)
        jt.sync([w_m, w_v])
        assert np.isnan(w_m.numpy()[0]) and np.isnan(w_v.numpy()[0])
        assert w_m.numpy()[2] == -np.inf and np.isnan(w_v.numpy()[2])
        assert w_m.numpy()[3] == np.inf and np.isnan(w_v.numpy()[3])
        assert np.isnan(w_m.numpy()[7]) and np.isnan(w_v.numpy()[7])

        # Empty reduction dim
        empty = jt.zeros((4, 0), dtype="float32").sync()
        em, ev = jt.tuple_welford(empty, dim=-1)
        el_m, el_s = jt.tuple_logsumexp(empty, dim=-1)
        jt.sync([em, ev, el_m, el_s])
        assert np.isnan(em.numpy()).all() and np.isnan(ev.numpy()).all()
        assert np.isneginf(el_m.numpy()).all() and np.isneginf(el_s.numpy()).all()
        with pytest.raises(Exception):
            jt.tuple_argmax(empty, dim=-1)[0].sync()


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", (
    "float32", "float64", "float16", "bfloat16",
    "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "bool",
))
@pytest.mark.parametrize("shape,dim,keepdims", [
    ((1,), 0, False),
    ((33,), 0, True),
    ((12, 256), -1, False),
    ((4, 1024), -1, True),
    ((16, 40), 0, False),
    ((5, 33, 20), 1, True),
])
def test_tuple_argmax_argmin_all_dtypes(device, dtype, shape, dim, keepdims):
    rng = np.random.default_rng(4004)
    if dtype == "bool":
        arr = rng.integers(0, 2, size=shape).astype(np.bool_)
    elif dtype.startswith("uint"):
        arr = rng.integers(0, 50, size=shape).astype(getattr(np, dtype))
    elif dtype.startswith("int"):
        arr = rng.integers(-25, 25, size=shape).astype(getattr(np, dtype))
    else:
        arr = rng.integers(-10, 10, size=shape).astype(np.float32) * 0.5
        if dtype == "float64":
            arr = arr.astype(np.float64)

    with _device_ctx(device), jt.no_grad():
        x = jt.array(arr).cast(dtype).sync()
        x_np = x.float32().numpy() if dtype == "bfloat16" else x.numpy()
        for fn, np_val_fn, np_idx_fn in [
            (jt.tuple_argmax, np.max, np.argmax),
            (jt.tuple_argmin, np.min, np.argmin),
        ]:
            v, idx = fn(x, dim=dim, keepdims=keepdims)
            jt.sync([v, idx])
            assert str(idx.dtype) == "int64"
            assert str(v.dtype) == dtype
            ref_v = np_val_fn(x_np, axis=dim, keepdims=keepdims)
            ref_i = np_idx_fn(x_np, axis=dim, keepdims=keepdims).astype(np.int64)
            got_v = v.float32().numpy() if dtype == "bfloat16" else v.numpy()
            np.testing.assert_array_equal(got_v, ref_v)
            np.testing.assert_array_equal(idx.numpy(), ref_i)


@pytest.mark.parametrize("device", _devices())
def test_tuple_reduce_non_contiguous_inputs(device):
    rng = np.random.default_rng(5005)
    base_np = rng.normal(size=(24, 48)).astype(np.float32)
    with _device_ctx(device), jt.no_grad():
        base = jt.array(base_np).sync()
        x_t = base.transpose(1, 0)
        m, v = jt.tuple_welford(x_t, dim=-1, unbiased=True)
        mx, lse = jt.tuple_logsumexp(x_t, dim=-1)
        av, ai = jt.tuple_argmax(x_t, dim=-1)
        jt.sync([m, v, mx, lse, av, ai])
        np.testing.assert_allclose(m.numpy(), base_np.T.mean(-1), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(v.numpy(), base_np.T.var(-1, ddof=1), rtol=1e-5, atol=1e-5)
        ref_m, ref_lse = _np_logsumexp(base_np.T, axis=-1)
        np.testing.assert_allclose(mx.numpy(), ref_m, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(lse.numpy(), ref_lse, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(ai.numpy(), base_np.T.argmax(-1))


def _numerical_grad(fn, x_np, eps=1e-6):
    grad = np.zeros_like(x_np, dtype=np.float64)
    flat_x = x_np.reshape(-1)
    flat_g = grad.reshape(-1)
    for i in range(flat_x.size):
        xp = flat_x.copy()
        xm = flat_x.copy()
        xp[i] += eps
        xm[i] -= eps
        flat_g[i] = (fn(xp.reshape(x_np.shape)) - fn(xm.reshape(x_np.shape))) / (2.0 * eps)
    return grad


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape,dim", [((4, 7), -1), ((5, 4), 0), ((2, 5, 3), 1)])
@pytest.mark.parametrize("unbiased", (True, False))
def test_tuple_welford_autograd_gradcheck(device, shape, dim, unbiased):
    rng = np.random.default_rng(6006)
    x_np = rng.normal(size=shape).astype(np.float64)
    out_shape = list(shape)
    out_shape.pop(dim)
    w_m_np = rng.normal(size=out_shape).astype(np.float64)
    w_v_np = rng.normal(size=out_shape).astype(np.float64)

    with _device_ctx(device):
        wm = jt.array(w_m_np).sync()
        wv = jt.array(w_v_np).sync()

        # Test mean-only, var-only, and joint (mean + var) gradients
        for use_m, use_v in ((True, False), (False, True), (True, True)):
            def eval_loss(arr):
                with jt.no_grad():
                    m, v = jt.tuple_welford(jt.array(arr), dim=dim, unbiased=unbiased)
                    loss = 0.0
                    if use_m:
                        loss = loss + (m * wm).sum().item()
                    if use_v:
                        loss = loss + (v * wv).sum().item()
                    return float(loss)

            x = jt.array(x_np).start_grad().sync()
            m, v = jt.tuple_welford(x, dim=dim, unbiased=unbiased)
            loss = None
            if use_m:
                loss = (m * wm).sum()
            if use_v:
                term = (v * wv).sum()
                loss = term if loss is None else (loss + term)
            gx = jt.grad(loss, x).sync().numpy()
            num_gx = _numerical_grad(eval_loss, x_np)
            np.testing.assert_allclose(gx, num_gx, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape,dim", [((4, 7), -1), ((5, 4), 0), ((2, 5, 3), 1)])
def test_tuple_logsumexp_autograd_gradcheck(device, shape, dim):
    rng = np.random.default_rng(7007)
    # Well-separated values so max is strictly differentiable for finite-diff
    x_np = rng.normal(size=shape).astype(np.float64) * 2.0
    out_shape = list(shape)
    out_shape.pop(dim)
    w0_np = rng.normal(size=out_shape).astype(np.float64)
    w1_np = rng.normal(size=out_shape).astype(np.float64)

    with _device_ctx(device):
        w0 = jt.array(w0_np).sync()
        w1 = jt.array(w1_np).sync()
        for use_max, use_lse in ((True, False), (False, True), (True, True)):
            def eval_loss(arr):
                with jt.no_grad():
                    mx, lse = jt.tuple_logsumexp(jt.array(arr), dim=dim)
                    loss = 0.0
                    if use_max:
                        loss = loss + (mx * w0).sum().item()
                    if use_lse:
                        loss = loss + (lse * w1).sum().item()
                    return float(loss)

            x = jt.array(x_np).start_grad().sync()
            mx, lse = jt.tuple_logsumexp(x, dim=dim)
            loss = None
            if use_max:
                loss = (mx * w0).sum()
            if use_lse:
                term = (lse * w1).sum()
                loss = term if loss is None else (loss + term)
            gx = jt.grad(loss, x).sync().numpy()
            num_gx = _numerical_grad(eval_loss, x_np)
            np.testing.assert_allclose(gx, num_gx, rtol=1e-5, atol=1e-6)

        # Tie-splitting on max_val grad + -inf row lse grad (matches PyTorch 2.11)
        x_tie = jt.array(np.array([[3.0, 3.0, 1.0, 3.0]], dtype=np.float32)).start_grad().sync()
        mx_t, _ = jt.tuple_logsumexp(x_tie, dim=-1)
        g_tie = jt.grad(mx_t.sum(), x_tie).sync().numpy()
        np.testing.assert_allclose(g_tie, [[1.0 / 3.0, 1.0 / 3.0, 0.0, 1.0 / 3.0]], rtol=1e-6, atol=1e-6)

        x_inf = jt.array(np.array([[-np.inf, -np.inf, -np.inf]], dtype=np.float32)).start_grad().sync()
        _, lse_i = jt.tuple_logsumexp(x_inf, dim=-1)
        g_inf = jt.grad(lse_i.sum(), x_inf).sync().numpy()
        assert np.isnan(g_inf).all()


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape,dim", [((4, 7), -1), ((5, 4), 0), ((2, 5, 3), 1)])
def test_tuple_argmax_argmin_autograd_gradcheck(device, shape, dim):
    rng = np.random.default_rng(8008)
    x_np = rng.normal(size=shape).astype(np.float64) * 2.0
    out_shape = list(shape)
    out_shape.pop(dim)
    w_np = rng.normal(size=out_shape).astype(np.float64)

    with _device_ctx(device):
        w = jt.array(w_np).sync()
        for fn in (jt.tuple_argmax, jt.tuple_argmin):
            def eval_loss(arr):
                with jt.no_grad():
                    v, _ = fn(jt.array(arr), dim=dim)
                    return float((v * w).sum().item())

            x = jt.array(x_np).start_grad().sync()
            v, idx = fn(x, dim=dim)
            assert idx.is_stop_grad()
            gx = jt.grad((v * w).sum(), x).sync().numpy()
            num_gx = _numerical_grad(eval_loss, x_np)
            np.testing.assert_allclose(gx, num_gx, rtol=1e-5, atol=1e-6)

        # Tied extrema scatter strictly into first winning index (matching torch.max/min)
        x_tie = jt.array(np.array([[2.0, 5.0, 5.0, 1.0]], dtype=np.float32)).start_grad().sync()
        v_t, idx_t = jt.tuple_argmax(x_tie, dim=-1)
        gx_t = jt.grad((v_t * 3.0).sum(), x_tie).sync().numpy()
        assert idx_t.numpy()[0] == 1
        np.testing.assert_array_equal(gx_t, np.array([[0.0, 3.0, 0.0, 0.0]], dtype=np.float32))
