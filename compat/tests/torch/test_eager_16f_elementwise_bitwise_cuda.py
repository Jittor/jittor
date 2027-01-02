"""Regression tests for multi-dtype CUDA eager elementwise, bitwise, predicate, and compare dispatch."""

import threading
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import jittor as jt
from jittor._runtime.dispatch import override_kernel


pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and getattr(jt.compiler, "is_cuda", False)), reason="requires native CUDA backend")


def _ready(t):
    t.sync(device_sync=True)
    return t


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [1, 7, 17, 1025, 65536])
def test_eager_unary_16f_and_f32_parity(dtype, n):
    rng = np.random.default_rng(12345)
    pos_np = rng.uniform(0.25, 2.5, size=(n,)).astype(np.float32)
    unit_np = rng.uniform(-0.75, 0.75, size=(n,)).astype(np.float32)
    gen_np = rng.uniform(-3.0, 3.0, size=(n,)).astype(np.float32)

    x_pos = _ready(torch.tensor(pos_np, device="cuda", dtype=dtype))
    x_unit = _ready(torch.tensor(unit_np, device="cuda", dtype=dtype))
    x_gen = _ready(torch.tensor(gen_np, device="cuda", dtype=dtype))

    rtol = 1e-5 if dtype == torch.float32 else (3e-3 if dtype == torch.float16 else 2e-2)
    atol = 1e-5 if dtype == torch.float32 else (3e-3 if dtype == torch.float16 else 2e-2)

    for name, fn, inp, ref_fn in (
        ("exp", torch.exp, x_gen, lambda a: np.exp(a)),
        ("log", torch.log, x_pos, lambda a: np.log(a)),
        ("log1p", torch.log1p, x_pos, lambda a: np.log1p(a)),
        ("log2", torch.log2, x_pos, lambda a: np.log2(a)),
        ("exp2", torch.exp2, x_gen, lambda a: np.exp2(a)),
        ("expm1", torch.expm1, x_gen, lambda a: np.expm1(a)),
        ("sqrt", torch.sqrt, x_pos, lambda a: np.sqrt(a)),
        ("rsqrt", torch.rsqrt, x_pos, lambda a: 1.0 / np.sqrt(a)),
        ("reciprocal", torch.reciprocal, x_pos, lambda a: 1.0 / a),
        ("abs", torch.abs, x_gen, lambda a: np.abs(a)),
        ("neg", torch.neg, x_gen, lambda a: -a),
        ("negative", torch.negative, x_gen, lambda a: -a),
        ("sin", torch.sin, x_gen, lambda a: np.sin(a)),
        ("cos", torch.cos, x_gen, lambda a: np.cos(a)),
        ("tanh", torch.tanh, x_gen, lambda a: np.tanh(a)),
        ("sigmoid", torch.sigmoid, x_gen, lambda a: 1.0 / (1.0 + np.exp(-a))),
        ("torch.relu", torch.relu, x_gen, lambda a: np.maximum(a, 0.0)),
        ("F.relu", F.relu, x_gen, lambda a: np.maximum(a, 0.0)),
        ("F.silu", F.silu, x_gen, lambda a: a / (1.0 + np.exp(-a))),
        ("F.gelu", F.gelu, x_gen, None),
        ("F.gelu_tanh", lambda t: F.gelu(t, approximate="tanh"), x_gen, None),
        ("floor", torch.floor, x_gen, lambda a: np.floor(a)),
        ("ceil", torch.ceil, x_gen, lambda a: np.ceil(a)),
        ("round", torch.round, x_gen, lambda a: np.rint(a)),
        ("trunc", torch.trunc, x_gen, lambda a: np.trunc(a)),
        ("sign", torch.sign, x_gen, lambda a: np.sign(a)),
        ("square", torch.square, x_gen, lambda a: a * a),
        ("asin", torch.asin, x_unit, lambda a: np.arcsin(a)),
        ("acos", torch.acos, x_unit, lambda a: np.arccos(a)),
        ("atan", torch.atan, x_gen, lambda a: np.arctan(a)),
        ("sinh", torch.sinh, x_unit, lambda a: np.sinh(a)),
        ("cosh", torch.cosh, x_unit, lambda a: np.cosh(a)),
        ("asinh", torch.asinh, x_gen, lambda a: np.arcsinh(a)),
        ("atanh", torch.atanh, x_unit, lambda a: np.arctanh(a)),
        ("clamp", lambda t: torch.clamp(t, -1.0, 1.0), x_gen, lambda a: np.clip(a, -1.0, 1.0)),
    ):
        out = fn(inp)
        assert out.dtype == dtype, f"{name} dtype mismatch"
        assert out.device.type == "cuda", f"{name} device mismatch"
        if name in {"exp", "log1p", "sqrt", "abs", "neg", "round"}:
            assert not out.is_finished, f"expected unified lazy+U0 graph for {name} dtype={dtype} n={n}"
        else:
            assert out.is_finished, f"expected eager finish for {name} dtype={dtype} n={n}"
        assert not out.requires_grad, f"{name} unexpected requires_grad"
        if ref_fn is not None:
            ref = ref_fn(inp.float().cpu().numpy())
            np.testing.assert_allclose(out.float().cpu().numpy(), ref, rtol=rtol, atol=atol, err_msg=name)
        else:
            ref = fn(inp.float().cpu()).numpy()
            np.testing.assert_allclose(out.float().cpu().numpy(), ref, rtol=rtol, atol=atol, err_msg=name)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_relu_consistent_across_eager_threshold_and_lazy(dtype):
    specials = np.array([float("nan"), -0.0, 0.0, -1.5, 2.25, float("-inf"), float("inf")], dtype=np.float32)
    cutoff = 1 << 21
    # Test ready at cutoff (eager), ready at cutoff + 1 (lazy fallback), and pending lazy input
    x_small = _ready(torch.tensor(specials, device="cuda", dtype=dtype))
    x_cut = _ready(torch.zeros((cutoff,), device="cuda", dtype=dtype))
    x_cut[:len(specials)] = x_small
    x_cut = _ready(x_cut)
    x_over = _ready(torch.zeros((cutoff + 1,), device="cuda", dtype=dtype))
    x_over[:len(specials)] = x_small
    x_over = _ready(x_over)
    x_pend = x_small + 0.0
    assert not x_pend.is_finished

    for fn in (torch.relu, F.relu):
        out_small = fn(x_small)
        out_cut = fn(x_cut)
        out_over = fn(x_over)
        out_pend = fn(x_pend)
        assert out_small.dtype == dtype and out_small.is_finished
        assert out_cut.dtype == dtype and out_cut.is_finished
        assert out_over.dtype == dtype and not out_over.is_finished
        assert out_pend.dtype == dtype and not out_pend.is_finished

        ref = out_pend.float().cpu().numpy()
        ref_bits = ref.view(np.uint32)
        for label, cand in (("small", out_small), ("cutoff", out_cut[:len(specials)]), ("over", out_over[:len(specials)])):
            arr = cand.float().cpu().numpy()
            np.testing.assert_array_equal(arr.view(np.uint32), ref_bits, err_msg=f"{fn} {dtype} {label}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_eager_pow_negative_base_and_special_exponents_parity(dtype):
    bases = np.array([-2.0, -2.0, -2.0, -2.0, -1.0, -0.5, -2.0, 2.0, 2.0, -3.0], dtype=np.float32)
    exps = np.array([2.0, 3.0, -2.0, -3.0, float("inf"), float("-inf"), float("inf"), 3.0, 0.5, 0.5], dtype=np.float32)
    bx = _ready(torch.tensor(bases, device="cuda", dtype=dtype))
    by = _ready(torch.tensor(exps, device="cuda", dtype=dtype))
    eager_out = torch.pow(bx, by)
    assert eager_out.dtype == dtype and not eager_out.is_finished
    # Pending inputs force Jittor lazy/NVRTC pow path; eager must match it bit-for-bit.
    lazy_out = torch.pow(bx + 0.0, by + 0.0)
    assert not lazy_out.is_finished
    e_np = eager_out.float().cpu().numpy()
    l_np = lazy_out.float().cpu().numpy()
    np.testing.assert_array_equal(np.isnan(e_np), np.isnan(l_np))
    valid = ~np.isnan(l_np)
    np.testing.assert_array_equal(e_np[valid].view(np.uint32), l_np[valid].view(np.uint32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [1, 7, 17, 1025])
def test_eager_binary_16f_and_f32_parity(dtype, n):
    with jt.flag_scope(cuda_kernel_math="strict"):
        rng = np.random.default_rng(67890)
        a_np = rng.uniform(0.5, 3.0, size=(n,)).astype(np.float32)
        b_np = rng.uniform(0.5, 2.5, size=(n,)).astype(np.float32)
        s_np = rng.uniform(-3.0, 3.0, size=(n,)).astype(np.float32)

        a = _ready(torch.tensor(a_np, device="cuda", dtype=dtype))
        b = _ready(torch.tensor(b_np, device="cuda", dtype=dtype))
        s = _ready(torch.tensor(s_np, device="cuda", dtype=dtype))

        rtol = 1e-5 if dtype == torch.float32 else (3e-3 if dtype == torch.float16 else 2e-2)
        atol = 1e-5 if dtype == torch.float32 else (3e-3 if dtype == torch.float16 else 2e-2)

        for name, fn, x, y, ref_fn in (
            ("add", torch.add, s, b, lambda u, v: u + v),
            ("sub", torch.sub, s, b, lambda u, v: u - v),
            ("mul", torch.mul, s, b, lambda u, v: u * v),
            ("op_add", lambda u, v: u + v, s, b, lambda u, v: u + v),
            ("op_sub", lambda u, v: u - v, s, b, lambda u, v: u - v),
            ("op_mul", lambda u, v: u * v, s, b, lambda u, v: u * v),
            ("div", torch.div, s, b, lambda u, v: u / v),
            ("div_floor", lambda u, v: torch.div(u, v, rounding_mode="floor"), s, b, lambda u, v: np.floor(u / v)),
            ("pow", torch.pow, a, b, lambda u, v: np.power(u, v)),
            ("atan2", torch.atan2, s, b, lambda u, v: np.arctan2(u, v)),
            ("maximum", torch.maximum, s, b, lambda u, v: np.maximum(u, v)),
            ("minimum", torch.minimum, s, b, lambda u, v: np.minimum(u, v)),
            ("hypot", torch.hypot, s, b, lambda u, v: np.hypot(u, v)),
            ("logaddexp", torch.logaddexp, s, b, lambda u, v: np.logaddexp(u, v)),
            ("floor_divide", torch.floor_divide, s, b, lambda u, v: np.floor_divide(u, v)),
            ("fmod", torch.fmod, s, b, lambda u, v: np.fmod(u, v)),
            ("remainder", torch.remainder, s, b, lambda u, v: np.remainder(u, v)),
        ):
            out = fn(x, y)
            assert out.dtype == dtype, f"{name} dtype mismatch"
            assert out.device.type == "cuda", f"{name} device mismatch"
            if name in {"div", "div_floor", "pow", "remainder"}:
                assert not out.is_finished, f"expected unified lazy+U0 graph for {name} dtype={dtype} n={n}"
            else:
                assert out.is_finished, f"expected eager finish for {name} dtype={dtype} n={n}"
            ref = ref_fn(x.float().cpu().numpy(), y.float().cpu().numpy())
            np.testing.assert_allclose(out.float().cpu().numpy(), ref, rtol=rtol, atol=atol, err_msg=name)


def test_eager_bitwise_logical_predicate_compare_parity():
    for dtype, np_dt in ((torch.int32, np.int32), (torch.int64, np.int64)):
        a_np = np.array([0, 1, 7, 42, 255, 1023, -1, 13], dtype=np_dt)
        b_np = np.array([1, 3, 5, 15, 170, 511, 15, 6], dtype=np_dt)
        s_np = np.array([0, 1, 2, 3, 1, 4, 2, 1], dtype=np_dt)
        a = _ready(torch.tensor(a_np, device="cuda", dtype=dtype))
        b = _ready(torch.tensor(b_np, device="cuda", dtype=dtype))
        s = _ready(torch.tensor(s_np, device="cuda", dtype=dtype))

        for fn, y, expected in (
            (torch.bitwise_and, b, a_np & b_np),
            (torch.bitwise_or, b, a_np | b_np),
            (torch.bitwise_xor, b, a_np ^ b_np),
            (torch.bitwise_left_shift, s, a_np << s_np),
            (torch.bitwise_right_shift, s, a_np >> s_np),
        ):
            out = fn(a, y)
            assert out.dtype == dtype and (not out.is_finished if fn in (torch.bitwise_left_shift, torch.bitwise_right_shift) else out.is_finished)
            np.testing.assert_array_equal(out.cpu().numpy(), expected)

        out_not = torch.bitwise_not(a)
        assert out_not.dtype == dtype and out_not.is_finished
        np.testing.assert_array_equal(out_not.cpu().numpy(), ~a_np)

        for fn, expected in (
            (torch.eq, a_np == b_np),
            (torch.ne, a_np != b_np),
            (torch.less, a_np < b_np),
            (torch.less_equal, a_np <= b_np),
            (torch.greater, a_np > b_np),
            (torch.greater_equal, a_np >= b_np),
        ):
            out = fn(a, b)
            assert out.dtype == torch.bool and out.is_finished
            np.testing.assert_array_equal(out.cpu().numpy(), expected)

    ba_np = np.array([True, False, True, False, True, False, True, False], dtype=np.bool_)
    bb_np = np.array([True, True, False, False, False, True, True, False], dtype=np.bool_)
    ba = _ready(torch.tensor(ba_np, device="cuda", dtype=torch.bool))
    bb = _ready(torch.tensor(bb_np, device="cuda", dtype=torch.bool))
    for fn, expected in (
        (torch.logical_and, np.logical_and(ba_np, bb_np)),
        (torch.logical_or, np.logical_or(ba_np, bb_np)),
        (torch.logical_xor, np.logical_xor(ba_np, bb_np)),
    ):
        out = fn(ba, bb)
        assert out.dtype == torch.bool and out.is_finished
        np.testing.assert_array_equal(out.cpu().numpy(), expected)
    out_lnot = torch.logical_not(ba)
    assert out_lnot.dtype == torch.bool and out_lnot.is_finished
    np.testing.assert_array_equal(out_lnot.cpu().numpy(), np.logical_not(ba_np))

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x_np = np.array([0.0, 1.5, -2.0, float("nan"), float("inf"), float("-inf")], dtype=np.float32)
        y_np = np.array([0.0, 2.0, -3.0, float("nan"), float("inf"), 1.0], dtype=np.float32)
        x = _ready(torch.tensor(x_np, device="cuda", dtype=dtype))
        y = _ready(torch.tensor(y_np, device="cuda", dtype=dtype))
        for fn, ref_fn in (
            (torch.isnan, np.isnan),
            (torch.isinf, np.isinf),
            (torch.isfinite, np.isfinite),
        ):
            out = fn(x)
            assert out.dtype == torch.bool and out.is_finished
            np.testing.assert_array_equal(out.cpu().numpy(), ref_fn(x_np))
        for fn, expected in (
            (torch.eq, x_np == y_np),
            (torch.ne, x_np != y_np),
            (torch.less, x_np < y_np),
            (torch.less_equal, x_np <= y_np),
            (torch.greater, x_np > y_np),
            (torch.greater_equal, x_np >= y_np),
        ):
            out = fn(x, y)
            assert out.dtype == torch.bool and out.is_finished
            np.testing.assert_array_equal(out.cpu().numpy(), expected)


def test_override_kernel_respected_for_relu_and_classify():
    # Warmup eager paths before overriding
    x32 = _ready(torch.tensor([-1.0, 2.0, float("nan")], device="cuda", dtype=torch.float32))
    x16 = _ready(torch.tensor([-1.0, 2.0, float("nan")], device="cuda", dtype=torch.bfloat16))
    assert torch.relu(x16).is_finished
    assert F.relu(x16).is_finished
    assert torch.isnan(x32).is_finished

    relu_calls = []

    def sentinel_relu(x, inplace=False):
        relu_calls.append(str(x.dtype))
        return jt.ones_like(x) * 42.0

    with override_kernel("nn.relu", "cuda", sentinel_relu):
        for dt, t in (("float32", x32), ("bfloat16", x16)):
            r1 = torch.relu(t)
            r2 = F.relu(t)
            np.testing.assert_allclose(r1.float().cpu().numpy(), np.full(3, 42.0), rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(r2.float().cpu().numpy(), np.full(3, 42.0), rtol=1e-2, atol=1e-2)
    assert len(relu_calls) == 4
    # Restored after context exit
    assert torch.relu(x16).is_finished
    assert F.relu(x16).is_finished

    classify_calls = []

    def sentinel_classify(x, predicate, acl_body):
        classify_calls.append(predicate)
        return jt.ones(x.shape, "bool")

    with override_kernel("misc.classify", "cuda", sentinel_classify):
        for fn, expected_pred in (
            (torch.isnan, "isnan"),
            (torch.isinf, "isinf"),
            (torch.isfinite, "isfinite"),
            (lambda v: torch.ne(v, v), "isnan"),
        ):
            out = fn(x32)
            np.testing.assert_array_equal(out.cpu().numpy(), np.array([True, True, True]))
            assert classify_calls[-1] == expected_pred
    assert len(classify_calls) == 4
    # Restored after context exit
    out_after = torch.isnan(x32)
    assert out_after.is_finished
    np.testing.assert_array_equal(out_after.cpu().numpy(), np.array([False, False, True]))


def test_override_cache_retries_after_lookup_exception(monkeypatch):
    from jittor._runtime import dispatch as rt_dispatch

    x16 = _ready(torch.tensor([-1.0, 2.0, float("nan")], device="cuda", dtype=torch.bfloat16))
    x32 = _ready(torch.tensor([-1.0, 2.0, float("nan")], device="cuda", dtype=torch.float32))
    # Populate all five caches (relu, clamp, sigmoid, classify, silu) with ok=True first.
    assert torch.relu(x16).is_finished
    assert torch.clamp(x16, -1.0, 1.0).is_finished
    assert torch.sigmoid(x32).is_finished
    assert torch.isnan(x32).is_finished
    assert F.silu(x16).is_finished

    orig_kernels = rt_dispatch._kernels
    calls = []

    def sentinel_relu(x, inplace=False):
        calls.append("relu")
        return jt.ones_like(x) * 7.0

    def sentinel_clamp(x, min_v=None, max_v=None):
        calls.append("clamp")
        return jt.ones_like(x) * 9.0

    def sentinel_sigmoid(x):
        calls.append("sigmoid")
        return jt.ones_like(x) * 0.25

    def sentinel_classify(x, predicate, acl_body):
        calls.append("classify")
        return jt.ones(x.shape, "bool")

    def sentinel_silu(x, inplace=False):
        calls.append("silu")
        return jt.ones_like(x) * 5.0

    class FailingKernels(dict):
        def get(self, *args, **kwargs):
            raise RuntimeError("injected candidate lookup error")

    with override_kernel("nn.relu", "cuda", sentinel_relu), \
         override_kernel("clamp.scalar", "cuda", sentinel_clamp), \
         override_kernel("tensor.sigmoid", "cuda", sentinel_sigmoid), \
         override_kernel("misc.classify", "cuda", sentinel_classify), \
         override_kernel("nn.silu", "cuda", sentinel_silu):
        # Inject transient failure during first candidate lookup at the new epoch.
        monkeypatch.setattr(rt_dispatch, "_kernels", FailingKernels())
        for trigger in (
            lambda: jt.core._cuda_eager_unary(x16, 16),
            lambda: jt.core._cuda_eager_unary(x16, 27, -1.0, 1.0, 3),
            lambda: jt.core._cuda_eager_unary(x32, 15),
            lambda: jt.core._cuda_eager_predicate(x32, 0),
            lambda: F.silu(x16),
        ):
            with pytest.raises(RuntimeError, match="injected candidate lookup error"):
                trigger()
        # Restore lookup WITHOUT changing the registry epoch; caches must retry and see overrides!
        monkeypatch.setattr(rt_dispatch, "_kernels", orig_kernels)
        assert jt.core._cuda_eager_unary(x16, 16) is None
        assert jt.core._cuda_eager_unary(x16, 27, -1.0, 1.0, 3) is None
        assert jt.core._cuda_eager_unary(x32, 15) is None
        assert jt.core._cuda_eager_predicate(x32, 0) is None
        r_relu = torch.relu(x16)
        r_sig = torch.sigmoid(x32)
        r_cls = torch.isnan(x32)
        r_silu = F.silu(x16)
        np.testing.assert_allclose(r_relu.float().cpu().numpy(), np.full(3, 7.0), rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(r_sig.float().cpu().numpy(), np.full(3, 0.25), rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(r_cls.cpu().numpy(), np.array([True, True, True]))
        np.testing.assert_allclose(r_silu.float().cpu().numpy(), np.full(3, 5.0), rtol=1e-2, atol=1e-2)
        assert {"relu", "sigmoid", "classify", "silu"}.issubset(set(calls))

    # P1-3: Reentrant holder rebinding during cache-miss lookup must revalidate Var* safely
    # (never dereferencing a freed or moved-to-CPU Var*).
    for mode in ("unary_relu", "predicate_isnan"):
        target = _ready(torch.tensor([-1.0, 2.0, float("nan")], device="cuda", dtype=torch.float32))
        rebound = [False]

        class RebindingKernels(dict):
            def get(self, key, default=None):
                if not rebound[0]:
                    rebound[0] = True
                    # Rebind target's VarHolder to a fresh CPU Var, releasing the old CUDA Var.
                    target.update(torch.tensor([1.0, 2.0, 3.0], device="cpu", dtype=torch.float32))
                return orig_kernels.get(key, default)

        # Register an override on "cpu" (not "cuda") so the op stays in _registered_ops,
        # the registry epoch advances, _resolved is cleared, and lookup("cuda") queries
        # _kernels.get(...) and still sees ok=True after RebindingKernels rebinds target!
        op_name = "nn.relu" if mode == "unary_relu" else "misc.classify"
        with override_kernel(op_name, "cpu", sentinel_relu if mode == "unary_relu" else sentinel_classify):
            monkeypatch.setattr(rt_dispatch, "_kernels", RebindingKernels())
            try:
                if mode == "unary_relu":
                    res = jt.core._cuda_eager_unary(target, 16)
                else:
                    res = jt.core._cuda_eager_predicate(target, 0)
            finally:
                monkeypatch.setattr(rt_dispatch, "_kernels", orig_kernels)
        assert rebound[0], f"expected reentrant lookup callback to run for {mode}"
        assert res is None, f"rebound-to-CPU holder must decline CUDA eager for {mode}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sigmoid_special_values_consistent_across_eager_and_lazy(dtype):
    """P1-1: Sigmoid must preserve identical NaN/Inf/signed-zero semantics across eager/lazy/cutoff."""
    specials = np.array(
        [float("nan"), float("-inf"), float("inf"), -0.0, 0.0, -100.0, -1.5, 1.5, 100.0],
        dtype=np.float32,
    )
    cutoff = 1 << 21
    x_small = _ready(torch.tensor(specials, device="cuda", dtype=dtype))
    x_cut = _ready(torch.zeros((cutoff,), device="cuda", dtype=dtype))
    x_cut[:len(specials)] = x_small
    x_cut = _ready(x_cut)
    x_over = _ready(torch.zeros((cutoff + 1,), device="cuda", dtype=dtype))
    x_over[:len(specials)] = x_small
    x_over = _ready(x_over)
    x_pending = x_small + 0.0
    assert not x_pending.is_finished

    out_small = torch.sigmoid(x_small)
    out_cut = torch.sigmoid(x_cut)
    out_over = torch.sigmoid(x_over)
    out_pending = torch.sigmoid(x_pending)
    assert out_small.is_finished and out_cut.is_finished
    assert not out_over.is_finished

    ref_arr = out_pending.float().cpu().numpy()
    ref_bits = ref_arr.view(np.uint32)
    ref_nan = np.isnan(ref_arr)
    assert ref_nan[0], f"{dtype}: sigmoid(NaN) must remain NaN, got {ref_arr[0]}"
    assert ref_arr[1] == 0.0 and ref_arr[2] == 1.0
    assert ref_arr[3] == 0.5 and ref_arr[4] == 0.5
    assert ref_arr[5] == 0.0 and ref_arr[8] == 1.0
    for label, out in (("small", out_small), ("cut", out_cut[:len(specials)]), ("over", out_over[:len(specials)])):
        arr = out.float().cpu().numpy()
        np.testing.assert_array_equal(np.isnan(arr), ref_nan, err_msg=f"{dtype}:{label} nan mismatch")
        valid = ~ref_nan
        np.testing.assert_array_equal(
            arr[valid].view(np.uint32), ref_bits[valid], err_msg=f"{dtype}:{label} bit mismatch"
        )
    del x_small, x_cut, x_over, x_pending, out_small, out_cut, out_over, out_pending
    jt.sync_all(True)
    jt.gc()


def test_sigmoid_override_respected_and_restored():
    """P1-2: Public torch.sigmoid honors tensor.sigmoid CUDA overrides after warmup and restores after exit."""
    x32 = _ready(torch.tensor([-2.0, 0.0, 2.0], device="cuda", dtype=torch.float32))
    x16 = _ready(torch.tensor([-2.0, 0.0, 2.0], device="cuda", dtype=torch.bfloat16))
    # Warm up eager cache
    w32 = torch.sigmoid(x32)
    assert w32.is_finished
    _ = torch.sigmoid(x16)

    calls = []

    def sentinel_sigmoid(x):
        calls.append(str(x.dtype))
        return jt.ones_like(x) * 0.125

    with override_kernel("tensor.sigmoid", "cuda", sentinel_sigmoid):
        o32 = torch.sigmoid(x32)
        o16 = torch.sigmoid(x16)
        np.testing.assert_allclose(o32.cpu().numpy(), np.full(3, 0.125), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(o16.float().cpu().numpy(), np.full(3, 0.125), rtol=1e-2, atol=1e-2)
    assert len(calls) == 2

    # Restored after exit
    r32 = torch.sigmoid(x32)
    assert r32.is_finished
    np.testing.assert_allclose(
        r32.cpu().numpy(),
        1.0 / (1.0 + np.exp(-np.array([-2.0, 0.0, 2.0], dtype=np.float32))),
        rtol=1e-4,
        atol=1e-4,
    )


def test_keep_graph_and_profiler_enable_decline_eager():
    x = _ready(torch.tensor([1.0, -2.0, 3.0], device="cuda", dtype=torch.bfloat16))
    y = _ready(torch.tensor([0.5, 1.5, 2.5], device="cuda", dtype=torch.bfloat16))
    xi = _ready(torch.tensor([1, 2, 3], device="cuda", dtype=torch.int32))
    yi = _ready(torch.tensor([3, 2, 1], device="cuda", dtype=torch.int32))

    assert jt.core._cuda_eager_unary(x, 0) is not None
    assert jt.core._cuda_eager_binary(x, y, 2) is not None
    assert jt.core._cuda_eager_bitwise(xi, yi, 0) is not None
    assert jt.core._cuda_eager_predicate(x, 0) is not None
    assert jt.core._cuda_eager_compare(x, y, 0) is not None

    for flag_name in ("keep_graph", "profiler_enable"):
        prev = getattr(jt.flags, flag_name)
        try:
            setattr(jt.flags, flag_name, 1)
            assert jt.core._cuda_eager_unary(x, 0) is None
            assert jt.core._cuda_eager_binary(x, y, 2) is None
            assert jt.core._cuda_eager_bitwise(xi, yi, 0) is None
            assert jt.core._cuda_eager_predicate(x, 0) is None
            assert jt.core._cuda_eager_compare(x, y, 0) is None
        finally:
            setattr(jt.flags, flag_name, prev)

    assert jt.core._cuda_eager_unary(x, 0) is not None


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
def test_eager_16f_autocast_complete_matrix(amp_dtype):
    x = _ready(torch.tensor([0.5, 1.0, 1.5, 2.0], device="cuda", dtype=amp_dtype))
    y = _ready(torch.tensor([1.5, 2.0, 1.5, 2.0], device="cuda", dtype=amp_dtype))

    # 1. Main-thread autocast promotes public exp and pow to float32
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        assert torch.exp(x).dtype == torch.float32
        assert torch.pow(x, y).dtype == torch.float32
        assert jt.core._cuda_eager_unary(x, 0) is None
        assert jt.core._cuda_eager_binary(x, y, 0) is None
        # Nested disable/re-enable
        with torch.amp.autocast("cuda", enabled=False):
            assert torch.exp(x).dtype == amp_dtype
            assert torch.pow(x, y).dtype == amp_dtype
        assert torch.exp(x).dtype == torch.float32

    # 2. Explicit amp_reg rejects 16f eager
    prev_amp = jt.flags.amp_reg
    try:
        jt.flags.amp_reg = 1
        assert jt.core._cuda_eager_unary(x, 0) is None
        assert jt.core._cuda_eager_binary(x, y, 0) is None
    finally:
        jt.flags.amp_reg = prev_amp

    # 3. Worker thread conservatively rejects 16f eager (autocast thread-local safety)
    worker_res = []

    def worker():
        worker_res.append(jt.core._cuda_eager_unary(x, 0))
        worker_res.append(jt.core._cuda_eager_binary(x, y, 0))
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            worker_res.append(torch.exp(x).dtype)
            worker_res.append(torch.pow(x, y).dtype)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert worker_res[0] is None and worker_res[1] is None
    assert worker_res[2] == torch.float32 and worker_res[3] == torch.float32


def test_eager_autograd_per_op_and_view_safety():
    # Independent per-op gradient checks (prevents masked detachment)
    base_a = np.array([-1.25, -0.25, 0.5, 1.75], dtype=np.float32)
    base_b = np.array([0.75, 1.25, -0.5, 2.0], dtype=np.float32)
    sig_a = 1.0 / (1.0 + np.exp(-base_a))
    unary_cases = [
        ("exp", torch.exp, np.exp(base_a)),
        ("relu", torch.relu, (base_a > 0).astype(np.float32)),
        ("F.relu", F.relu, (base_a > 0).astype(np.float32)),
        ("F.silu", F.silu, sig_a * (1.0 + base_a * (1.0 - sig_a))),
        ("F.gelu", F.gelu, None),
        ("F.gelu_tanh", lambda v: F.gelu(v, approximate="tanh"), None),
        ("abs", torch.abs, np.sign(base_a)),
        ("neg", torch.neg, -np.ones_like(base_a)),
        ("clamp", lambda v: torch.clamp(v, -0.5, 1.0), ((base_a >= -0.5) & (base_a <= 1.0)).astype(np.float32)),
    ]
    for name, fn, expected_grad in unary_cases:
        a = torch.tensor(base_a, device="cuda", dtype=torch.float32, requires_grad=True)
        out = fn(a)
        assert out.requires_grad, f"{name} detached gradient"
        out.sum().backward()
        assert a.grad is not None, f"{name} missing grad"
        if expected_grad is not None:
            np.testing.assert_allclose(a.grad.cpu().numpy(), expected_grad, rtol=1e-4, atol=1e-4, err_msg=name)
        else:
            a_cpu = torch.tensor(base_a, dtype=torch.float32, requires_grad=True)
            fn(a_cpu).sum().backward()
            np.testing.assert_allclose(a.grad.cpu().numpy(), a_cpu.grad.numpy(), rtol=1e-4, atol=1e-4, err_msg=name)

    # One-sided requires_grad for binary ops (left-only and right-only)
    for name, fn, exp_ga, exp_gb in (
        ("add", lambda u, v: u + v, np.ones_like(base_a), np.ones_like(base_b)),
        ("sub", lambda u, v: u - v, np.ones_like(base_a), -np.ones_like(base_b)),
        ("mul", lambda u, v: u * v, base_b, base_a),
    ):
        a1 = torch.tensor(base_a, device="cuda", dtype=torch.float32, requires_grad=True)
        b1 = _ready(torch.tensor(base_b, device="cuda", dtype=torch.float32, requires_grad=False))
        y1 = fn(a1, b1)
        assert y1.requires_grad, f"{name} left-grad detached"
        y1.sum().backward()
        np.testing.assert_allclose(a1.grad.cpu().numpy(), exp_ga, rtol=1e-4, atol=1e-4, err_msg=name + "_L")

        a2 = _ready(torch.tensor(base_a, device="cuda", dtype=torch.float32, requires_grad=False))
        b2 = torch.tensor(base_b, device="cuda", dtype=torch.float32, requires_grad=True)
        y2 = fn(a2, b2)
        assert y2.requires_grad, f"{name} right-grad detached"
        y2.sum().backward()
        np.testing.assert_allclose(b2.grad.cpu().numpy(), exp_gb, rtol=1e-4, atol=1e-4, err_msg=name + "_R")

    # Materialized view with requires_grad and storage offset
    base = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32, requires_grad=True)
    view_off = base[1:3]
    out_v = torch.exp(view_off)
    assert out_v.requires_grad
    out_v.sum().backward()
    np.testing.assert_allclose(
        base.grad.cpu().numpy(),
        np.array([0.0, np.exp(2.0), np.exp(3.0), 0.0], dtype=np.float32),
        rtol=1e-4,
        atol=1e-4,
    )

    # View created under no_grad: eager ops inside no_grad must not require grad,
    # and a detached view outside no_grad must not require grad.
    base_ng = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        v_ng = base_ng.view(2, 2)
        out_ng = torch.exp(v_ng)
    assert not out_ng.requires_grad
    v_det = base_ng.detach().view(2, 2)
    assert not torch.exp(v_det).requires_grad


def test_integer_promotion_and_out_parameter_preserved():
    xi = _ready(torch.tensor([1, 4, 9, 16], device="cuda", dtype=torch.int32))
    yi = _ready(torch.tensor([2, 2, 3, 4], device="cuda", dtype=torch.int32))

    # Float-promoting ops must promote int32 -> default float dtype
    for name, fn, expected in (
        ("sqrt", torch.sqrt, np.sqrt([1, 4, 9, 16])),
        ("div", torch.div, np.array([0.5, 2.0, 3.0, 4.0])),
        ("reciprocal", torch.reciprocal, 1.0 / np.array([1, 4, 9, 16])),
        ("exp2", torch.exp2, np.exp2([1, 4, 9, 16])),
    ):
        r = fn(xi, yi) if name == "div" else fn(xi)
        assert r.dtype == torch.float32, f"{name} failed int promotion: {r.dtype}"
        np.testing.assert_allclose(r.cpu().numpy(), expected, rtol=1e-4, atol=1e-4, err_msg=name)

    # Non-default float64 promotion check
    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert torch.sqrt(xi).dtype == torch.float64
        assert torch.reciprocal(xi).dtype == torch.float64
        assert torch.exp2(xi).dtype == torch.float64
        assert torch.div(xi, yi).dtype == torch.float64
    finally:
        torch.set_default_dtype(prev_dt)

    # Integer-preserving ops
    x_signed = _ready(torch.tensor([-3, 0, 4, -1], device="cuda", dtype=torch.int32))
    assert torch.sign(x_signed).dtype == torch.int32
    np.testing.assert_array_equal(torch.sign(x_signed).cpu().numpy(), np.array([-1, 0, 1, -1], dtype=np.int32))
    assert torch.neg(x_signed).dtype == torch.int32
    np.testing.assert_array_equal(torch.neg(x_signed).cpu().numpy(), np.array([3, 0, -4, 1], dtype=np.int32))
    assert torch.trunc(x_signed).dtype == torch.int32
    np.testing.assert_array_equal(torch.trunc(x_signed).cpu().numpy(), np.array([-3, 0, 4, -1], dtype=np.int32))
    assert torch.round(x_signed).dtype == torch.int32
    np.testing.assert_array_equal(torch.round(x_signed).cpu().numpy(), np.array([-3, 0, 4, -1], dtype=np.int32))

    # out= parameter identity AND values preserved
    xf = _ready(torch.tensor([1.2, 4.7, 9.1, 16.8], device="cuda", dtype=torch.float32))
    yf = _ready(torch.tensor([2.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32))
    for name, call, expected in (
        ("sqrt", lambda dst: torch.sqrt(xf, out=dst), np.sqrt([1.2, 4.7, 9.1, 16.8])),
        ("div", lambda dst: torch.div(xf, yf, out=dst), np.array([1.2, 4.7, 9.1, 16.8]) / np.array([2.0, 2.0, 3.0, 4.0])),
        ("round", lambda dst: torch.round(xf, out=dst), np.rint([1.2, 4.7, 9.1, 16.8])),
        ("reciprocal", lambda dst: torch.reciprocal(xf, out=dst), 1.0 / np.array([1.2, 4.7, 9.1, 16.8])),
        ("neg", lambda dst: torch.neg(xf, out=dst), -np.array([1.2, 4.7, 9.1, 16.8])),
    ):
        dst = _ready(torch.empty_like(xf))
        ret = call(dst)
        assert ret is dst, f"{name} out= identity violated"
        np.testing.assert_allclose(dst.cpu().numpy(), expected, rtol=1e-4, atol=1e-4, err_msg=name)


@pytest.mark.parametrize("n,expect_eager", [
    ((1 << 21) - 1, True),
    (1 << 21, True),
    ((1 << 21) + 1, False),
])
def test_large_tensors_decline_eager_to_preserve_fusion(n, expect_eager):
    # Boundary test around kMaxEagerElementwiseNumel (2**21) across every eager family:
    # tensors <= 2**21 execute eagerly (under strict math); tensors > 2**21 stay lazy to preserve fusion.
    xf = _ready(torch.ones((n,), device="cuda", dtype=torch.bfloat16))
    yf = _ready(torch.ones((n,), device="cuda", dtype=torch.bfloat16))
    xi = _ready(torch.ones((n,), device="cuda", dtype=torch.int32))
    yi = _ready(torch.ones((n,), device="cuda", dtype=torch.int32))

    with jt.flag_scope(cuda_kernel_math="strict"):
        # Unary, binary, bitwise, predicate, compare, silu, and arithmetic operator methods
        u_out = torch.sin(xf)
        b_out = torch.maximum(xf, yf)
        bw_out = torch.bitwise_and(xi, yi)
        p_out = torch.isnan(xf)
        c_eager = jt.core._cuda_eager_compare(xf, yf, 4)
        assert (c_eager is not None) is expect_eager, f"compare helper at n={n}: got {c_eager is not None}"
        s_out = F.silu(xf)
        m_out = xf * yf
        a_out = xf + yf

        for name, out in (
            ("unary", u_out),
            ("binary", b_out),
            ("bitwise", bw_out),
            ("predicate", p_out),
            ("silu", s_out),
            ("mul_method", m_out),
            ("add_method", a_out),
        ):
            assert out.is_finished is expect_eager, f"{name} at n={n}: is_finished={out.is_finished}, expected {expect_eager}"

        # Unified lazy+U0 ops (exp, pow) preserve multi-op fusion across all sizes
        assert not torch.exp(xf).is_finished and not torch.pow(xf, yf).is_finished
        chain = xf * torch.exp(xf) + yf * torch.tanh(yf)
        assert not chain.is_finished
        ref = float(np.exp(1.0) + np.tanh(1.0))
        assert abs(float(chain[0].float().item()) - ref) < 3e-2

    if n == (1 << 21) - 1:
        # P2-2: Non-strict math mode declines eager arithmetic methods cleanly while preserving values
        with jt.flag_scope(cuda_kernel_math="fast"):
            a_fast = xf + yf
            assert not a_fast.is_finished
            assert abs(float(a_fast[0].float().item()) - 2.0) < 1e-2
            del a_fast

    del u_out, b_out, bw_out, p_out, c_eager, s_out, m_out, a_out, chain, xf, yf, xi, yi
    jt.sync_all(True)
    jt.gc()
