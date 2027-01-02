"""Tests for first-class elementwise math meta-operator primitives.

Covers forward/backward numerical accuracy, edge values, multi-dtype parity,
elementwise fusion, in-process NVRTC compilation, and Tier-0 execution on CPU
and CUDA for:
  - Unary: rsqrt, expm1, exp2, log2, trunc, sign
  - Binary: atan2, hypot, copysign, logaddexp, xlogy
"""

import math
import numpy as np
import pytest

import jittor as jt
from _helpers import capability


HAS_CUDA = bool(jt.has_cuda)


def _devices():
    devs = ["cpu"]
    if HAS_CUDA:
        devs.append("cuda")
    return devs


def _cast_roundtrip(arr, dtype):
    """Quantize a numpy float array through the target Jittor dtype."""
    with jt.flag_scope(use_cuda=0, jit_tier="1", auto_convert_64_to_32=0):
        v = jt.array(arr).cast(dtype)
        return v.float64().numpy()


def _tol_for(dtype):
    if dtype == "float64":
        return 1e-12, 1e-12
    if dtype == "float32":
        return 1e-5, 1e-6
    if dtype == "float16":
        return 2e-2, 2e-2
    return 4e-2, 4e-2  # bfloat16


def _assert_close_exact_nan(got, ref, rtol, atol, msg=""):
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol, equal_nan=True, err_msg=msg)


# ---------------------------------------------------------------------------
# 1. Forward & Backward Numerical Parity + Finite-Difference Check (CPU & CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_unary_meta_primitives_forward_and_backward(device, dtype):
    use_cuda = int(device == "cuda")
    rtol, atol = _tol_for(dtype)
    rng = np.random.default_rng(101)

    pos_raw = rng.uniform(0.25, 4.0, size=(32,)).astype(np.float64)
    any_raw = rng.uniform(-2.5, 2.5, size=(32,)).astype(np.float64)
    # Keep values away from integer discontinuities for trunc/sign checks.
    any_raw = np.where(np.abs(any_raw - np.round(any_raw)) < 0.1, any_raw + 0.25, any_raw)
    w_raw = rng.uniform(-1.5, 1.5, size=(32,)).astype(np.float64)

    pos_q = _cast_roundtrip(pos_raw, dtype)
    any_q = _cast_roundtrip(any_raw, dtype)
    w_q = _cast_roundtrip(w_raw, dtype)

    cases = [
        ("rsqrt", jt.rsqrt, pos_raw, pos_q,
         lambda x: 1.0 / np.sqrt(x),
         lambda x, w: -0.5 * w * (x ** -1.5)),
        ("expm1", jt.expm1, any_raw, any_q,
         lambda x: np.expm1(x),
         lambda x, w: w * np.exp(x)),
        ("exp2", jt.ops.exp2, any_raw, any_q,
         lambda x: np.exp2(x),
         lambda x, w: w * np.exp2(x) * math.log(2.0)),
        ("log2", jt.log2, pos_raw, pos_q,
         lambda x: np.log2(x),
         lambda x, w: w / (x * math.log(2.0))),
        ("trunc", jt.ops.trunc, any_raw, any_q,
         lambda x: np.trunc(x),
         lambda x, w: np.zeros_like(x)),
        ("sign", jt.ops.sign, any_raw, any_q,
         lambda x: np.sign(x),
         lambda x, w: np.zeros_like(x)),
    ]

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        for name, fn, raw, q, ref_fwd, ref_bwd in cases:
            x = jt.array(raw).cast(dtype).start_grad()
            w = jt.array(w_raw).cast(dtype).stop_grad()
            y = fn(x)
            assert str(y.dtype) == dtype, f"{name} dtype mismatch on {device}"
            _assert_close_exact_nan(
                y.float64().numpy(), ref_fwd(q), rtol=rtol, atol=atol,
                msg=f"{name} fwd {device} {dtype}",
            )
            g = jt.grad((y * w).sum(), x)
            assert str(g.dtype) == dtype, f"{name} grad dtype mismatch on {device}"
            _assert_close_exact_nan(
                g.float64().numpy(), ref_bwd(q, w_q), rtol=rtol * 4, atol=atol * 4,
                msg=f"{name} bwd {device} {dtype}",
            )


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_binary_meta_primitives_forward_and_backward(device, dtype):
    use_cuda = int(device == "cuda")
    rtol, atol = _tol_for(dtype)
    rng = np.random.default_rng(202)

    a_raw = rng.uniform(-2.5, 2.5, size=(32,)).astype(np.float64)
    a_raw = np.where(np.abs(a_raw) < 0.25, 0.5, a_raw)
    b_raw = rng.uniform(-2.5, 2.5, size=(32,)).astype(np.float64)
    b_raw = np.where(np.abs(b_raw) < 0.25, -0.75, b_raw)
    b_pos_raw = rng.uniform(0.25, 4.0, size=(32,)).astype(np.float64)
    w_raw = rng.uniform(-1.5, 1.5, size=(32,)).astype(np.float64)

    a_q = _cast_roundtrip(a_raw, dtype)
    b_q = _cast_roundtrip(b_raw, dtype)
    b_pos_q = _cast_roundtrip(b_pos_raw, dtype)
    w_q = _cast_roundtrip(w_raw, dtype)

    cases = [
        ("atan2", jt.atan2, a_raw, b_raw, a_q, b_q,
         lambda a, b: np.arctan2(a, b),
         lambda a, b, w: (w * b / (a * a + b * b), -w * a / (a * a + b * b))),
        ("hypot", jt.hypot, a_raw, b_raw, a_q, b_q,
         lambda a, b: np.hypot(a, b),
         lambda a, b, w: (w * a / np.hypot(a, b), w * b / np.hypot(a, b))),
        ("copysign", jt.ops.copysign, a_raw, b_raw, a_q, b_q,
         lambda a, b: np.copysign(a, b),
         lambda a, b, w: (w * (np.copysign(a, b) / a), np.zeros_like(b))),
        ("logaddexp", jt.ops.logaddexp, a_raw, b_raw, a_q, b_q,
         lambda a, b: np.logaddexp(a, b),
         lambda a, b, w: (
             w / (1.0 + np.exp(b - a)),
             w / (1.0 + np.exp(a - b)),
         )),
        ("xlogy", jt.ops.xlogy, a_raw, b_pos_raw, a_q, b_pos_q,
         lambda a, b: a * np.log(b),
         lambda a, b, w: (w * np.log(b), w * a / b)),
    ]

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        for name, fn, ar, br, aq, bq, ref_fwd, ref_bwd in cases:
            a = jt.array(ar).cast(dtype).start_grad()
            b = jt.array(br).cast(dtype).start_grad()
            w = jt.array(w_raw).cast(dtype).stop_grad()
            y = fn(a, b)
            assert str(y.dtype) == dtype, f"{name} dtype mismatch on {device}"
            _assert_close_exact_nan(
                y.float64().numpy(), ref_fwd(aq, bq), rtol=rtol, atol=atol,
                msg=f"{name} fwd {device} {dtype}",
            )
            ga, gb = jt.grad((y * w).sum(), [a, b])
            ref_ga, ref_gb = ref_bwd(aq, bq, w_q)
            _assert_close_exact_nan(
                ga.float64().numpy(), ref_ga, rtol=rtol * 4, atol=atol * 4,
                msg=f"{name} grad_a {device} {dtype}",
            )
            _assert_close_exact_nan(
                gb.float64().numpy(), ref_gb, rtol=rtol * 4, atol=atol * 4,
                msg=f"{name} grad_b {device} {dtype}",
            )


@pytest.mark.parametrize("device", _devices())
def test_finite_difference_gradcheck_float64(device):
    """Central finite-difference gradcheck in float64 for every smooth primitive."""
    use_cuda = int(device == "cuda")
    eps = 1e-6
    x_pos = np.array([0.4, 1.3, 2.7, 5.1], dtype=np.float64)
    x_any = np.array([-1.7, -0.3, 0.4, 1.9], dtype=np.float64)
    y_any = np.array([0.8, -1.2, 2.1, -0.6], dtype=np.float64)
    y_pos = np.array([0.5, 1.7, 2.9, 0.25], dtype=np.float64)
    w_np = np.array([0.7, -1.1, 0.4, 1.3], dtype=np.float64)

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        w = jt.array(w_np).stop_grad()

        for name, fn, x0 in [
            ("rsqrt", jt.rsqrt, x_pos),
            ("expm1", jt.expm1, x_any),
            ("exp2", jt.ops.exp2, x_any),
            ("log2", jt.log2, x_pos),
        ]:
            x = jt.array(x0).start_grad()
            g_auto = jt.grad((fn(x) * w).sum(), x).numpy()
            g_fd = np.zeros_like(x0)
            for i in range(len(x0)):
                xp, xm = x0.copy(), x0.copy()
                xp[i] += eps
                xm[i] -= eps
                lp = (fn(jt.array(xp)) * w).sum().item()
                lm = (fn(jt.array(xm)) * w).sum().item()
                g_fd[i] = (lp - lm) / (2 * eps)
            np.testing.assert_allclose(g_auto, g_fd, rtol=1e-7, atol=1e-7, err_msg=f"{name} {device}")

        for name, fn, a0, b0 in [
            ("atan2", jt.atan2, x_any, y_any),
            ("hypot", jt.hypot, x_any, y_any),
            ("copysign", jt.ops.copysign, x_any, y_any),
            ("logaddexp", jt.ops.logaddexp, x_any, y_any),
            ("xlogy", jt.ops.xlogy, x_any, y_pos),
        ]:
            a = jt.array(a0).start_grad()
            b = jt.array(b0).start_grad()
            ga, gb = jt.grad((fn(a, b) * w).sum(), [a, b])
            ga_np, gb_np = ga.numpy(), gb.numpy()
            fd_a, fd_b = np.zeros_like(a0), np.zeros_like(b0)
            for i in range(len(a0)):
                ap, am = a0.copy(), a0.copy()
                ap[i] += eps
                am[i] -= eps
                fd_a[i] = ((fn(jt.array(ap), jt.array(b0)) * w).sum().item()
                           - (fn(jt.array(am), jt.array(b0)) * w).sum().item()) / (2 * eps)
                bp, bm = b0.copy(), b0.copy()
                bp[i] += eps
                bm[i] -= eps
                fd_b[i] = ((fn(jt.array(a0), jt.array(bp)) * w).sum().item()
                           - (fn(jt.array(a0), jt.array(bm)) * w).sum().item()) / (2 * eps)
            np.testing.assert_allclose(ga_np, fd_a, rtol=1e-7, atol=1e-7, err_msg=f"{name} da {device}")
            np.testing.assert_allclose(gb_np, fd_b, rtol=1e-7, atol=1e-7, err_msg=f"{name} db {device}")


@pytest.mark.parametrize("device", _devices())
def test_second_order_derivatives(device):
    """Smooth elementwise primitives support higher-order differentiation."""
    use_cuda = int(device == "cuda")
    x0 = np.array([0.5, 1.2, 2.5], dtype=np.float64)
    y0 = np.array([0.7, -1.5, 0.9], dtype=np.float64)
    y_pos = np.array([0.6, 1.8, 3.2], dtype=np.float64)

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        # rsqrt''(x) = 3/4 * x^(-5/2)
        x = jt.array(x0).start_grad()
        g1 = jt.grad(jt.rsqrt(x).sum(), x)
        g2 = jt.grad(g1.sum(), x)
        np.testing.assert_allclose(g2.numpy(), 0.75 * (x0 ** -2.5), rtol=1e-10, atol=1e-10)

        # expm1''(x) = exp(x)
        x = jt.array(x0).start_grad()
        g1 = jt.grad(jt.expm1(x).sum(), x)
        g2 = jt.grad(g1.sum(), x)
        np.testing.assert_allclose(g2.numpy(), np.exp(x0), rtol=1e-10, atol=1e-10)

        # exp2''(x) = exp2(x) * ln(2)^2
        x = jt.array(x0).start_grad()
        g1 = jt.grad(jt.ops.exp2(x).sum(), x)
        g2 = jt.grad(g1.sum(), x)
        np.testing.assert_allclose(g2.numpy(), np.exp2(x0) * (math.log(2.0) ** 2), rtol=1e-10, atol=1e-10)

        # log2''(x) = -1 / (x^2 * ln(2))
        x = jt.array(x0).start_grad()
        g1 = jt.grad(jt.log2(x).sum(), x)
        g2 = jt.grad(g1.sum(), x)
        np.testing.assert_allclose(g2.numpy(), -1.0 / (x0 * x0 * math.log(2.0)), rtol=1e-10, atol=1e-10)

        # logaddexp d2/da2 = sigmoid(a-b)*(1 - sigmoid(a-b))
        a = jt.array(x0).start_grad()
        b = jt.array(y0).start_grad()
        ga = jt.grad(jt.ops.logaddexp(a, b).sum(), a)
        ga2 = jt.grad(ga.sum(), a)
        sig = 1.0 / (1.0 + np.exp(y0 - x0))
        np.testing.assert_allclose(ga2.numpy(), sig * (1.0 - sig), rtol=1e-10, atol=1e-10)

        # xlogy d2/db2 = -a / b^2
        a = jt.array(x0).start_grad()
        b = jt.array(y_pos).start_grad()
        gb = jt.grad(jt.ops.xlogy(a, b).sum(), b)
        gb2 = jt.grad(gb.sum(), b)
        np.testing.assert_allclose(gb2.numpy(), -x0 / (y_pos * y_pos), rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. Integer & Bool Coverage for trunc and sign
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_trunc_and_sign_integers_and_bool(device):
    use_cuda = int(device == "cuda")
    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0):
        for dtype, np_dt, vals, exp_sign in [
            ("int8", np.int8, [-127, -1, 0, 1, 127], [-1, -1, 0, 1, 1]),
            ("int16", np.int16, [-30000, -1, 0, 1, 30000], [-1, -1, 0, 1, 1]),
            ("int32", np.int32, [-100000, -1, 0, 1, 100000], [-1, -1, 0, 1, 1]),
            ("int64", np.int64, [-(1 << 55) - 3, -1, 0, 1, (1 << 55) + 7], [-1, -1, 0, 1, 1]),
            ("uint8", np.uint8, [0, 1, 255], [0, 1, 1]),
            ("uint16", np.uint16, [0, 1, 65535], [0, 1, 1]),
            ("uint32", np.uint32, [0, 1, (1 << 31) + 5], [0, 1, 1]),
            ("uint64", np.uint64, [0, 1, (1 << 55) + 9], [0, 1, 1]),
            ("bool", np.bool_, [False, True], [False, True]),
        ]:
            arr = np.array(vals, dtype=np_dt)
            x = jt.array(arr)
            t = jt.ops.trunc(x)
            s = jt.ops.sign(x)
            assert str(t.dtype) == dtype
            assert str(s.dtype) == dtype
            np.testing.assert_array_equal(t.numpy(), arr)
            np.testing.assert_array_equal(s.numpy(), np.array(exp_sign, dtype=np_dt))


# ---------------------------------------------------------------------------
# 3. Special & Edge Values (Forward + Backward Parity vs PyTorch 2.11)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_unary_edge_values(device, dtype):
    use_cuda = int(device == "cuda")
    np_dt = np.float32 if dtype == "float32" else np.float64
    vals = np.array(
        [-np.inf, -40.0, -2.7, -0.5, -0.0, 0.0, 1e-8, 0.5, 1.0, 2.7, np.inf, np.nan],
        dtype=np_dt,
    )

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        x = jt.array(vals).start_grad()

        # sign: NaN propagates, -0.0 -> +0.0 (signbit False)
        s = jt.ops.sign(x).numpy()
        np.testing.assert_array_equal(s[:11], np.array([-1, -1, -1, -1, 0, 0, 1, 1, 1, 1, 1], dtype=np_dt))
        assert np.isnan(s[11])
        assert not np.signbit(s[4]), "sign(-0.0) should produce +0.0"

        # trunc: preserves signed zero and inf/nan
        tr = jt.ops.trunc(x).numpy()
        np.testing.assert_array_equal(tr[:11], np.trunc(vals[:11]))
        assert np.signbit(tr[3]) and np.signbit(tr[4]) and not np.signbit(tr[5])
        assert np.isnan(tr[11])

        # rsqrt: -0.0 -> -inf (grad +inf), +0.0 -> +inf (grad -inf), +inf -> 0 (grad -0.0)
        y_rs = jt.rsqrt(x)
        g_rs = jt.grad(y_rs.sum(), x)
        rs_np, grs_np = y_rs.numpy(), g_rs.numpy()
        assert np.all(np.isnan(rs_np[:4])) and np.isnan(rs_np[11])
        assert np.isneginf(rs_np[4]) and np.isposinf(rs_np[5]) and rs_np[10] == 0.0
        assert np.isposinf(grs_np[4]) and np.isneginf(grs_np[5]) and grs_np[10] == 0.0

        # expm1: cancellation accuracy near zero, signed zero, -40 tail grad
        y_em = jt.expm1(x)
        g_em = jt.grad(y_em.sum(), x)
        em_np, gem_np = y_em.numpy(), g_em.numpy()
        assert np.signbit(em_np[4]) and not np.signbit(em_np[5])
        np.testing.assert_allclose(em_np[6], np.expm1(vals[6]), rtol=4 * np.finfo(np_dt).eps, atol=0)
        assert em_np[0] == -1.0 and np.isposinf(em_np[10]) and np.isnan(em_np[11])
        assert gem_np[0] == 0.0 and np.isposinf(gem_np[10]) and np.isnan(gem_np[11])
        np.testing.assert_allclose(gem_np[1], np.exp(vals[1]), rtol=4 * np.finfo(np_dt).eps, atol=0)

        # exp2: -inf -> 0 (grad 0), +inf -> +inf (grad +inf), nan -> nan
        y_e2 = jt.ops.exp2(x)
        g_e2 = jt.grad(y_e2.sum(), x)
        e2_np, ge2_np = y_e2.numpy(), g_e2.numpy()
        assert e2_np[0] == 0.0 and np.isposinf(e2_np[10]) and np.isnan(e2_np[11])
        assert ge2_np[0] == 0.0 and np.isposinf(ge2_np[10]) and np.isnan(ge2_np[11])

        # log2: 0 -> -inf, +inf -> +inf, neg -> nan
        y_l2 = jt.log2(x)
        g_l2 = jt.grad(y_l2.sum(), x)
        l2_np, gl2_np = y_l2.numpy(), g_l2.numpy()
        assert np.all(np.isnan(l2_np[:4])) and np.isneginf(l2_np[5]) and np.isposinf(l2_np[10])
        assert np.isposinf(gl2_np[5]) and gl2_np[10] == 0.0


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_binary_edge_values_and_grads(device, dtype):
    use_cuda = int(device == "cuda")
    np_dt = np.float32 if dtype == "float32" else np.float64

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        # 1. atan2: signed zeros, quadrants, (0, 0) grad == 0
        a = jt.array(np.array([0.0, -0.0, 0.0, -0.0, 1.0, -1.0, np.inf, np.nan], dtype=np_dt)).start_grad()
        b = jt.array(np.array([0.0, 0.0, -0.0, -0.0, 0.0, 0.0, np.inf, 1.0], dtype=np_dt)).start_grad()
        y = jt.atan2(a, b)
        ga, gb = jt.grad(y.sum(), [a, b])
        np.testing.assert_allclose(y.numpy(), np.arctan2(a.numpy(), b.numpy()), rtol=1e-6, atol=1e-6, equal_nan=True)
        assert np.signbit(y.numpy()[1]) and not np.signbit(y.numpy()[0])
        assert ga.numpy()[0] == 0.0 and gb.numpy()[0] == 0.0

        # 2. hypot: overflow-free large, underflow-free small, (inf, nan) -> +inf, (0, 0) grad == 0
        big = np_dt(1e38 if dtype == "float32" else 1e200)
        small = np_dt(1e-30 if dtype == "float32" else 1e-200)
        a = jt.array(np.array([0.0, big, small, np.inf, -np.inf, np.nan, 0.0], dtype=np_dt)).start_grad()
        b = jt.array(np.array([0.0, big, small, np.nan, 1.0, np.inf, np.nan], dtype=np_dt)).start_grad()
        y = jt.hypot(a, b)
        ga, gb = jt.grad(y.sum(), [a, b])
        y_np, ga_np, gb_np = y.numpy(), ga.numpy(), gb.numpy()
        assert y_np[0] == 0.0 and ga_np[0] == 0.0 and gb_np[0] == 0.0
        np.testing.assert_allclose(y_np[1], big * math.sqrt(2.0), rtol=1e-5)
        np.testing.assert_allclose(y_np[2], small * math.sqrt(2.0), rtol=1e-5)
        assert np.isposinf(y_np[3]) and np.isposinf(y_np[4]) and np.isposinf(y_np[5])
        assert np.isnan(y_np[6])
        np.testing.assert_allclose(ga_np[1], 1.0 / math.sqrt(2.0), rtol=1e-5)
        np.testing.assert_allclose(gb_np[1], 1.0 / math.sqrt(2.0), rtol=1e-5)

        # 3. copysign: signed zero, +/-inf, NaN, PyTorch 2.11 grad contract
        a = jt.array(np.array([0.0, -0.0, 3.0, -3.0, 3.0, -3.0, 1.0, np.inf, np.nan], dtype=np_dt)).start_grad()
        b = jt.array(np.array([-0.0, 0.0, 4.0, 4.0, -4.0, -4.0, np.nan, 1.0, -1.0], dtype=np_dt)).start_grad()
        y = jt.ops.copysign(a, b)
        ga, gb = jt.grad(y.sum(), [a, b])
        y_np, ga_np, gb_np = y.numpy(), ga.numpy(), gb.numpy()
        assert np.signbit(y_np[0]) and not np.signbit(y_np[1])
        np.testing.assert_array_equal(y_np[2:7], np.array([3.0, 3.0, -3.0, -3.0, 1.0], dtype=np_dt))
        assert np.isposinf(y_np[7]) and np.isnan(y_np[8])
        np.testing.assert_array_equal(ga_np[:7], np.array([0.0, 0.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np_dt))
        assert np.isnan(ga_np[7]) and np.isnan(ga_np[8])
        np.testing.assert_array_equal(gb_np, np.zeros_like(gb_np))

        # 4. logaddexp: (+inf, +inf)->+inf, (-inf, -inf)->-inf, (-inf, x)->x, (x, nan)->nan, large stable
        large = np_dt(88.0 if dtype == "float32" else 1000.0)
        a = jt.array(np.array([np.inf, -np.inf, np.inf, -np.inf, 2.0, 1.0, large, -large], dtype=np_dt)).start_grad()
        b = jt.array(np.array([np.inf, -np.inf, -np.inf, 2.0, -np.inf, np.nan, large, -large], dtype=np_dt)).start_grad()
        y = jt.ops.logaddexp(a, b)
        ga, gb = jt.grad(y.sum(), [a, b])
        y_np, ga_np, gb_np = y.numpy(), ga.numpy(), gb.numpy()
        assert np.isposinf(y_np[0]) and np.isneginf(y_np[1]) and np.isposinf(y_np[2])
        np.testing.assert_allclose(y_np[3], 2.0, rtol=1e-6)
        np.testing.assert_allclose(y_np[4], 2.0, rtol=1e-6)
        assert np.isnan(y_np[5])
        np.testing.assert_allclose(y_np[6], large + math.log(2.0), rtol=1e-6)
        np.testing.assert_allclose(y_np[7], -large + math.log(2.0), rtol=1e-6)
        # Gradients match PyTorch 2.11 at +/-inf and large finite values
        assert np.isnan(ga_np[0]) and np.isnan(gb_np[0])
        assert np.isnan(ga_np[1]) and np.isnan(gb_np[1])
        np.testing.assert_array_equal(ga_np[2:5], np.array([1.0, 0.0, 1.0], dtype=np_dt))
        np.testing.assert_array_equal(gb_np[2:5], np.array([0.0, 1.0, 0.0], dtype=np_dt))
        assert np.isnan(ga_np[5]) and np.isnan(gb_np[5])
        np.testing.assert_allclose(ga_np[6:8], [0.5, 0.5], rtol=1e-6)
        np.testing.assert_allclose(gb_np[6:8], [0.5, 0.5], rtol=1e-6)

        # 5. xlogy: (0, 0)->0, (0, -1)->0, (0, inf)->0, (0, nan)->nan, grads match PyTorch 2.11
        a = jt.array(np.array([0.0, -0.0, 0.0, 0.0, 0.0, 1.0, 3.0], dtype=np_dt)).start_grad()
        b = jt.array(np.array([0.0, 0.0, -1.0, np.inf, np.nan, 0.0, 4.0], dtype=np_dt)).start_grad()
        y = jt.ops.xlogy(a, b)
        ga, gb = jt.grad(y.sum(), [a, b])
        y_np, ga_np, gb_np = y.numpy(), ga.numpy(), gb.numpy()
        np.testing.assert_array_equal(y_np[:4], np.zeros(4, dtype=np_dt))
        assert np.isnan(y_np[4]) and np.isneginf(y_np[5])
        np.testing.assert_allclose(y_np[6], 3.0 * math.log(4.0), rtol=1e-6)
        np.testing.assert_array_equal(ga_np[:3], np.zeros(3, dtype=np_dt))
        assert np.isposinf(ga_np[3]) and np.isnan(ga_np[4]) and np.isneginf(ga_np[5])
        np.testing.assert_allclose(ga_np[6], math.log(4.0), rtol=1e-6)
        assert np.isnan(gb_np[0]) and np.isnan(gb_np[1])
        assert gb_np[2] == 0.0 and gb_np[3] == 0.0 and np.isnan(gb_np[4]) and np.isposinf(gb_np[5])
        np.testing.assert_allclose(gb_np[6], 0.75, rtol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_mixed_dtypes_broadcasting_and_frontend_wrappers(device):
    """Mixed float16+float64, integer inputs, and broadcasting via numerical.py."""
    use_cuda = int(device == "cuda")
    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        # Mixed float16 + float64 promotes to float64
        h = jt.array(np.array([1.0, 2.0, -3.0], dtype=np.float16))
        d = jt.array(np.array([4.0, -5.0, 6.0], dtype=np.float64))
        for fn, ref in [
            (jt.atan2, np.arctan2),
            (jt.hypot, np.hypot),
            (jt.ops.copysign, np.copysign),
            (jt.ops.logaddexp, np.logaddexp),
        ]:
            out = fn(h, d)
            assert str(out.dtype) == "float64"
            np.testing.assert_allclose(out.numpy(), ref(h.float64().numpy(), d.numpy()), rtol=1e-12)

        # Broadcasting (4, 1) with (1, 5) + grad reduction
        a = jt.array(np.linspace(0.5, 2.0, 4, dtype=np.float32).reshape(4, 1)).start_grad()
        b = jt.array(np.linspace(1.0, 3.0, 5, dtype=np.float32).reshape(1, 5)).start_grad()
        out = jt.atan2(a, b) + jt.hypot(a, b) + jt.ops.logaddexp(a, b) + jt.ops.xlogy(a, b)
        assert tuple(out.shape) == (4, 5)
        ga, gb = jt.grad(out.sum(), [a, b])
        assert tuple(ga.shape) == (4, 1) and tuple(gb.shape) == (1, 5)
        assert np.all(np.isfinite(ga.numpy())) and np.all(np.isfinite(gb.numpy()))

        # Integer promotion through frontend wrappers (int32 -> float32)
        ia = jt.array(np.array([3, 0], dtype=np.int32))
        ib = jt.array(np.array([4, 1], dtype=np.int32))
        assert str(jt.atan2(ia, ib).dtype) == "float32"
        assert str(jt.hypot(ia, ib).dtype) == "float32"
        from jittor.ops.numerical import _xlogy_safe
        assert str(_xlogy_safe(ia, ib).dtype) == "float32"
        np.testing.assert_allclose(jt.hypot(ia, ib).numpy(), [5.0, 1.0], rtol=1e-6)
        np.testing.assert_allclose(_xlogy_safe(ia, ib).numpy(), [3.0 * math.log(4.0), 0.0], rtol=1e-6)

        # Small fp16 rsqrt grad remains finite and exact even under prefer16
        for amp_reg in (0, jt.amp_flags.prefer16):
            with jt.flag_scope(amp_reg=amp_reg):
                x = jt.array(np.full((8,), 1e-6, dtype=np.float32)).cast("float16").start_grad()
                y = jt.rsqrt(x)
                dx = jt.grad((y * (2.0 ** -20)).sum(), x)
                assert str(dx.dtype) == "float16"
                assert np.all(np.isfinite(dx.numpy()))


# ---------------------------------------------------------------------------
# 4. Elementwise Fusion Proof (Single Kernel, Zero CodeOp / FastExt Split)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_elementwise_fusion_single_kernel_no_code_op(device):
    """Chains like atan2(a+1, b*2).expm1() and rsqrt(x*x+1e-5) fuse into 1 kernel."""
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(303)
    a_np = rng.uniform(-2.0, 2.0, size=(256,)).astype(np.float32)
    b_np = rng.uniform(-2.0, 2.0, size=(256,)).astype(np.float32)
    c_np = rng.uniform(0.5, 3.0, size=(256,)).astype(np.float32)

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", use_nvrtc=1):
        a = jt.array(a_np)
        b = jt.array(b_np)
        c = jt.array(c_np)
        jt.sync([a, b, c])

        def _assert_single_fused_kernel(builder, ref_np, label):
            # Producer check before execution: pure native elementwise ops, never code/fast_*_ext
            y = builder()
            assert y._producer_op() in (
                "unary.expm1", "unary.rsqrt", "unary.log2", "unary.trunc", "unary.sign",
                "binary.atan2", "binary.hypot", "binary.copysign", "binary.logaddexp", "binary.xlogy",
            ), f"{label}: unexpected producer {y._producer_op()}"
            y.sync()
            np.testing.assert_allclose(y.numpy(), ref_np, rtol=1e-5, atol=1e-5, err_msg=label)

            # Profile execution of the fused chain: must execute as exactly 1 fused kernel, no CodeOp
            with jt.profile_scope() as report:
                y2 = builder()
                y2.sync(device_sync=True)
            # Filter out header row and summary rows
            rows = [r for r in report[1:] if len(r) >= 2 and not str(r[0]).startswith("Total")]
            op_names = [str(r[0]) for r in rows]
            assert not any("code" in n.lower() for n in op_names), f"{label}: unexpected CodeOp in {op_names}"
            assert not any("fast_unary_ext" in n or "fast_binary_ext" in n for n in op_names), (
                f"{label}: unexpected unfused fast_*_ext in {op_names}"
            )
            assert len(rows) == 1, f"{label}: expected 1 fused kernel, got {len(rows)}: {op_names}"

        _assert_single_fused_kernel(
            lambda: jt.atan2(a + 1.0, b * 2.0).expm1(),
            np.expm1(np.arctan2(a_np + 1.0, b_np * 2.0)),
            f"atan2_expm1_{device}",
        )
        _assert_single_fused_kernel(
            lambda: jt.rsqrt(a * a + 1e-5),
            1.0 / np.sqrt(a_np * a_np + 1e-5),
            f"rsqrt_chain_{device}",
        )
        _assert_single_fused_kernel(
            lambda: jt.hypot(a + 1.0, b - 2.0).log2(),
            np.log2(np.hypot(a_np + 1.0, b_np - 2.0)),
            f"hypot_log2_{device}",
        )
        _assert_single_fused_kernel(
            lambda: a.copysign(b).exp2().trunc(),
            np.trunc(np.exp2(np.copysign(a_np, b_np))),
            f"copysign_exp2_trunc_{device}",
        )
        _assert_single_fused_kernel(
            lambda: a.logaddexp(b).xlogy(c + 2.0).sign(),
            np.sign(np.logaddexp(a_np, b_np) * np.log(c_np + 2.0)),
            f"logaddexp_xlogy_sign_{device}",
        )


# ---------------------------------------------------------------------------
# 5. In-Process NVRTC Compilation Without Fallback (CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
def test_nvrtc_in_process_compilation_zero_fallback():
    capability.require_accelerator("cuda")
    rng = np.random.default_rng(404)
    a_np = rng.uniform(0.5, 2.5, size=(512,)).astype(np.float32)
    b_np = rng.uniform(-2.0, 2.0, size=(512,)).astype(np.float32)
    b_pos_np = rng.uniform(0.5, 3.0, size=(512,)).astype(np.float32)

    with jt.flag_scope(
        use_cuda=1,
        use_nvrtc=1,
        jit_tier="1",
        cuda_kernel_math="strict",
        auto_convert_64_to_32=0,
    ), jt.no_grad():
        for dtype in ("float32", "float64", "float16", "bfloat16"):
            a = jt.array(a_np).cast(dtype)
            b = jt.array(b_np).cast(dtype)
            bp = jt.array(b_pos_np).cast(dtype)
            jt.sync([a, b, bp])

            stats_before = jt.core._nvrtc_stats()
            launches_before = stats_before[3]
            fallbacks_before = stats_before[4]

            # Fused unary + binary chains exercising all 11 primitives.
            # Syncing together proves horizontal + vertical fusion into NVRTC with zero fallback.
            y1 = jt.atan2(a + 1.0, b * 2.0).expm1()
            y2 = jt.rsqrt(a * a + 1e-3).exp2().log2()
            y3 = jt.hypot(a, b).copysign(b).trunc()
            y4 = a.logaddexp(b).xlogy(bp + 1.0).sign()
            jt.sync([y1, y2, y3, y4])

            stats_after = jt.core._nvrtc_stats()
            assert stats_after[3] > launches_before, (
                f"Expected NVRTC launch for {dtype}, got {stats_after[3] - launches_before}"
            )
            assert stats_after[4] == fallbacks_before, (
                f"Unexpected NVRTC fallback for {dtype}: {fallbacks_before} -> {stats_after[4]}"
            )

            # Also verify each fused chain launches individually via NVRTC with zero fallback
            l_ind = stats_after[3]
            fb_ind = stats_after[4]
            z1 = jt.atan2(a + 2.0, b * 3.0).expm1()
            z1.sync()
            z2 = jt.rsqrt(a * a + 2e-3).exp2().log2()
            z2.sync()
            z3 = jt.hypot(a + 0.5, b).copysign(b).trunc()
            z3.sync()
            z4 = a.logaddexp(b + 0.25).xlogy(bp + 1.5).sign()
            z4.sync()
            stats_ind = jt.core._nvrtc_stats()
            assert stats_ind[3] >= l_ind + 4, (
                f"Expected >=4 individual NVRTC launches for {dtype}, got {stats_ind[3] - l_ind}"
            )
            assert stats_ind[4] == fb_ind, (
                f"Unexpected NVRTC fallback on individual chains for {dtype}: {fb_ind} -> {stats_ind[4]}"
            )

        # Integer trunc and sign also compile via NVRTC with zero fallback
        for dtype, np_dt in (("int32", np.int32), ("int64", np.int64), ("uint8", np.uint8), ("bool", np.bool_)):
            vals = np.array([False, True] * 64, dtype=np.bool_) if dtype == "bool" else (
                np.array([0, 1, 5, 17] * 32, dtype=np_dt) if dtype.startswith("u")
                else np.array([-7, 0, 5, 17] * 32, dtype=np_dt)
            )
            xi = jt.array(vals)
            xi.sync()
            stats_before = jt.core._nvrtc_stats()
            yt = jt.ops.trunc(xi)
            yt.sync()
            ys = jt.ops.sign(xi)
            ys.sync()
            stats_after = jt.core._nvrtc_stats()
            assert stats_after[3] >= stats_before[3] + 2, f"Expected NVRTC launches for {dtype}"
            assert stats_after[4] == stats_before[4], f"Unexpected NVRTC fallback for {dtype}"
            np.testing.assert_array_equal(yt.numpy(), vals)


# ---------------------------------------------------------------------------
# 6. Tier-0 Execution (jit_tier="0" and jit_tier="auto") on CPU & CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("tier", ["0", "auto"])
def test_tier0_execution_and_parity(device, tier):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(505)
    a_np = rng.uniform(0.5, 2.5, size=(128,)).astype(np.float32)
    b_np = rng.uniform(-2.0, 2.0, size=(128,)).astype(np.float32)
    b_pos_np = rng.uniform(0.5, 3.0, size=(128,)).astype(np.float32)

    for dtype in ("float32", "float64", "float16", "bfloat16"):
        rtol, atol = _tol_for(dtype)
        with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", cuda_kernel_math="strict", auto_convert_64_to_32=0), jt.no_grad():
            a_ref = jt.array(a_np).cast(dtype)
            b_ref = jt.array(b_np).cast(dtype)
            bp_ref = jt.array(b_pos_np).cast(dtype)
            ref_vals = [
                jt.rsqrt(a_ref).float64().numpy(),
                jt.expm1(b_ref).float64().numpy(),
                jt.ops.exp2(b_ref).float64().numpy(),
                jt.log2(a_ref).float64().numpy(),
                jt.ops.trunc(b_ref).float64().numpy(),
                jt.ops.sign(b_ref).float64().numpy(),
                jt.atan2(a_ref, b_ref).float64().numpy(),
                jt.hypot(a_ref, b_ref).float64().numpy(),
                jt.ops.copysign(a_ref, b_ref).float64().numpy(),
                jt.ops.logaddexp(a_ref, b_ref).float64().numpy(),
                jt.ops.xlogy(b_ref, bp_ref).float64().numpy(),
                jt.atan2(a_ref + 1.0, b_ref * 2.0).expm1().float64().numpy(),
            ]

        with jt.flag_scope(use_cuda=use_cuda, jit_tier=tier, cuda_kernel_math="strict", auto_convert_64_to_32=0), jt.no_grad():
            a = jt.array(a_np).cast(dtype)
            b = jt.array(b_np).cast(dtype)
            bp = jt.array(b_pos_np).cast(dtype)
            jt.sync([a, b, bp])
            s0 = jt.core._jit_tier_stats()
            t0_before = s0[1] + s0[2]

            builders = [
                lambda: jt.rsqrt(a),
                lambda: jt.expm1(b),
                lambda: jt.ops.exp2(b),
                lambda: jt.log2(a),
                lambda: jt.ops.trunc(b),
                lambda: jt.ops.sign(b),
                lambda: jt.atan2(a, b),
                lambda: jt.hypot(a, b),
                lambda: jt.ops.copysign(a, b),
                lambda: jt.ops.logaddexp(a, b),
                lambda: jt.ops.xlogy(b, bp),
                lambda: jt.atan2(a + 1.0, b * 2.0).expm1(),
            ]
            outs = []
            for fn in builders:
                out = fn()
                out.sync()
                outs.append(out)
            s1 = jt.core._jit_tier_stats()
            t0_after = s1[1] + s1[2]
            if tier == "0":
                assert t0_after >= t0_before + len(outs), (
                    f"Expected Tier-0 execution for all ops ({device}, {dtype}): {t0_before} -> {t0_after}"
                )
            for idx, (out, ref) in enumerate(zip(outs, ref_vals)):
                _assert_close_exact_nan(
                    out.float64().numpy(), ref, rtol=rtol, atol=atol,
                    msg=f"tier={tier} {device} {dtype} op#{idx}",
                )

    # Also verify integer/bool trunc & sign on Tier-0
    with jt.flag_scope(use_cuda=use_cuda, jit_tier=tier, cuda_kernel_math="strict", auto_convert_64_to_32=0), jt.no_grad():
        for dtype, np_dt, vals, exp_s in [
            ("int32", np.int32, [-5, 0, 7, -1], [-1, 0, 1, -1]),
            ("int64", np.int64, [-9999, 0, 42, 1], [-1, 0, 1, 1]),
            ("uint8", np.uint8, [0, 1, 200, 3], [0, 1, 1, 1]),
            ("bool", np.bool_, [False, True, False, True], [False, True, False, True]),
        ]:
            xi = jt.array(np.array(vals, dtype=np_dt))
            xi.sync()
            s0 = jt.core._jit_tier_stats()
            yt = jt.ops.trunc(xi)
            yt.sync()
            ys = jt.ops.sign(xi)
            ys.sync()
            s1 = jt.core._jit_tier_stats()
            if tier == "0":
                assert (s1[1] + s1[2]) >= (s0[1] + s0[2]) + 2
            np.testing.assert_array_equal(yt.numpy(), np.array(vals, dtype=np_dt))
            np.testing.assert_array_equal(ys.numpy(), np.array(exp_s, dtype=np_dt))

    if tier == "auto":
        jt.core._jit_tier_wait_bg()


@pytest.mark.cuda
def test_output_only_backward_drops_input_for_rsqrt_and_exp2():
    """rsqrt and exp2 differentiate from output alone, releasing input buffer."""
    capability.require_accelerator("cuda")
    MiB = 1 << 20

    def kept_bytes(fn):
        def used():
            jt.sync_all(True)
            jt.gc()
            return jt.core.device_memory_used(0)

        with jt.flag_scope(use_cuda=1, jit_tier="1"):
            x = jt.rand(1024, 1024) + 0.5
            base = used()
            h = x * 2.0
            h.sync()
            y = fn(h)
            y.sync()
            del h
            kept = used() - base
            del x, y
        return kept

    for name, fn in (("rsqrt", jt.rsqrt), ("exp2", jt.ops.exp2)):
        assert kept_bytes(fn) == 4 * MiB, f"{name} unexpectedly retained its input buffer"
