"""Real Ascend 910B tests for native ACL ScanOp (unary scans + AscendC Mamba affine_scan)."""

import itertools
import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


def _require_acl():
    require_accelerator("acl")


OPS = dict(add=np.add, mul=np.multiply, max=np.maximum, min=np.minimum)


def _reference_unary(x, dim, op, rev, excl):
    x = np.moveaxis(x, dim, -1)
    if rev:
        x = x[..., ::-1]
    y = OPS[op].accumulate(x, axis=-1, dtype=x.dtype)
    if excl and y.shape[-1]:
        y = np.roll(y, 1, -1)
        hi, lo = (np.inf, -np.inf) if x.dtype.kind == "f" else (
            np.iinfo(x.dtype).max, np.iinfo(x.dtype).min)
        y[..., 0] = dict(add=0, mul=1, max=lo, min=hi)[op]
    return np.moveaxis(y[..., ::-1] if rev else y, -1, dim)


def _reference_affine(a, b, dim, rev):
    a_m = np.moveaxis(a.astype(np.float64), dim, -1)
    b_m = np.moveaxis(b.astype(np.float64), dim, -1)
    L = a_m.shape[-1]
    y = np.zeros_like(b_m)
    if L == 0:
        return np.moveaxis(y, -1, dim).astype(np.float32)
    h = np.zeros(a_m.shape[:-1], dtype=np.float64)
    if not rev:
        for t in range(L):
            h = a_m[..., t] * h + b_m[..., t]
            y[..., t] = h
    else:
        for t in range(L - 1, -1, -1):
            coeff = a_m[..., t + 1] if t < L - 1 else 0.0
            h = coeff * h + b_m[..., t]
            y[..., t] = h
    return np.moveaxis(y, -1, dim).astype(np.float32)


def _reference_affine_bwd(a, b, dy, dim, rev):
    y = _reference_affine(a, b, dim, rev)
    dh = _reference_affine(a, dy, dim, not rev)
    # previous(x, dim, reverse=False): shift right by 1 with 0 fill
    def prev_fwd(arr):
        m = np.moveaxis(arr, dim, -1)
        out = np.zeros_like(m)
        if m.shape[-1] > 1:
            out[..., 1:] = m[..., :-1]
        return np.moveaxis(out, -1, dim)

    da = (y * prev_fwd(dh)) if rev else (dh * prev_fwd(y))
    return y, da.astype(np.float32), dh.astype(np.float32)


def _read_npu(v):
    v.sync()
    if v.numel():
        assert v.location() == "device"
    if str(v.dtype) == "bfloat16":
        return v.float32().numpy()
    return v.numpy()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int32", "int64"])
def test_acl_scan_matrix_all_ops_no_fallback(dtype):
    _require_acl()
    np_type = "float32" if dtype in ("float16", "bfloat16") else dtype
    lengths = (0, 1, 7, 32, 33, 256, 2048, 4097)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0), forbid_backend_fallbacks():
        for n, dim in itertools.product(lengths, (0, 1, -1)):
            pattern = np.resize(np.array([1, -1, -1, 1, 1, 1, -1, -1], np_type), n)
            data = np.moveaxis(np.stack((pattern, -pattern))[None], -1, dim).copy()
            x = jt.array(data, dtype=dtype)
            for rev, excl, op in itertools.product((False, True), (False, True), OPS):
                y = jt.associative_scan(x, dim, op, rev, excl)
                assert str(y.dtype) == dtype
                np.testing.assert_array_equal(_read_npu(y), _reference_unary(data, dim, op, rev, excl))
            if np.dtype(np_type).kind == "f":
                a = jt.array(np.ones_like(data), dtype=dtype)
                for rev in (False, True):
                    y = jt.affine_scan(a, x, dim, rev)
                    assert str(y.dtype) == dtype
                    np.testing.assert_array_equal(_read_npu(y), _reference_unary(data, dim, "add", rev, False))
        jt.sync_all(True)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((4, 128, 64), 1),     # Regime 0: Batched-Time SIMD (D=64, D%16==0)
        ((2, 64, 256), 1),     # Regime 0: Batched-Time SIMD (D=256)
        ((2, 137, 35), 1),     # Regime 1: Wide-D SIMD (odd D=35)
        ((2, 16, 2304), 1),    # Regime 1: Wide-D SIMD (> DTILE=2048)
        ((2, 3, 4097), -1),    # Regime 2: Narrow-D (D=1, L=4097)
        ((2, 513, 3), 1),      # Regime 2: Narrow-D (D=3)
    ],
)
@pytest.mark.parametrize("rev", [False, True])
def test_acl_affine_scan_forward_and_backward_no_fallback(dtype, shape, dim, rev):
    _require_acl()
    rng = np.random.RandomState(534)
    aa = rng.uniform(-0.85, 0.85, shape).astype(np.float32)
    bb = rng.uniform(-0.85, 0.85, shape).astype(np.float32)
    ww = rng.uniform(-0.85, 0.85, shape).astype(np.float32)

    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        a = jt.array(aa, dtype=dtype)
        b = jt.array(bb, dtype=dtype)
        w = jt.array(ww, dtype=dtype)
        # Quantized inputs for fair FP16/BF16 reference comparison
        a_q = _read_npu(a).astype(np.float32)
        b_q = _read_npu(b).astype(np.float32)
        w_q = _read_npu(w).astype(np.float32)
        ref_y, ref_da, ref_db = _reference_affine_bwd(a_q, b_q, w_q, dim, rev)

        out = jt.affine_scan(a, b, dim, rev)
        da, db = jt.grad((out.float32() * w.float32()).sum(), [a, b])
        jt.sync_all(True)

        atol = 1e-4 if dtype == "float32" else 5e-2
        rtol = 1e-4 if dtype == "float32" else 5e-2
        np.testing.assert_allclose(_read_npu(out).astype(np.float32), ref_y, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_read_npu(da).astype(np.float32), ref_da, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_read_npu(db).astype(np.float32), ref_db, rtol=rtol, atol=atol)


@pytest.mark.parametrize("op", ["add", "mul", "max", "min"])
def test_acl_unary_scan_grad_no_fallback(op):
    _require_acl()
    values = np.array([[2, 0, -3, -3, 0, 4, 4], [0, 2, 2, -1, 1, 1, 3]], np.float32)
    weights = np.arange(1, values.size + 1, dtype=np.float32).reshape(values.shape)

    for rev, excl in itertools.product((False, True), repeat=2):
        # Compute exact finite-difference / analytical reference on CPU
        with jt.flag_scope(use_cuda=0):
            xc = jt.array(values)
            yc = jt.associative_scan(xc, -1, op, rev, excl)
            dxc = jt.grad((yc * jt.array(weights)).sum(), xc).numpy()

        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            x = jt.array(values)
            y = jt.associative_scan(x, -1, op, rev, excl)
            dx = jt.grad((y * jt.array(weights)).sum(), x)
            jt.sync_all(True)
            np.testing.assert_allclose(_read_npu(dx), dxc, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_acl_scan_wide_fp32_accumulator_and_grad(dtype):
    """A narrow accumulator stops incrementing at 256 (BF16) or 2048 (FP16)."""
    _require_acl()
    values = np.ones((2, 4096), dtype=np.float32)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        a = jt.array(values, dtype=dtype)
        b = jt.array(values, dtype=dtype)
        y = jt.affine_scan(a, b)
        da, db = jt.grad(y.float32().sum(), [a, b])
        u = jt.associative_scan(b, -1, "add")
        jt.sync_all(True)
        np.testing.assert_array_equal(_read_npu(y)[:, -1], [4096, 4096])
        np.testing.assert_array_equal(_read_npu(db)[:, 0], [4096, 4096])
        np.testing.assert_array_equal(_read_npu(da)[:, :1], np.zeros((2, 1)))
        np.testing.assert_array_equal(_read_npu(u)[:, -1], [4096, 4096])


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_acl_scan_modular_arithmetic(dtype):
    _require_acl()
    limits = np.iinfo(dtype)
    data = np.array([limits.max, 2, 3, limits.min, -1, 7], dtype=dtype)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        for op in OPS:
            y = jt.associative_scan(jt.array(data), op=op)
            jt.sync_all(True)
            np.testing.assert_array_equal(_read_npu(y), _reference_unary(data, -1, op, False, False))


@pytest.mark.parametrize("op", ["max", "min"])
def test_acl_scan_latest_nan_wins_and_grad_no_fallback(op):
    _require_acl()
    values = np.array([1, 1, np.nan, 8, np.nan, 0, 1], np.float32)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(values)
        y = jt.associative_scan(x, op=op)
        dx = jt.grad(y.sum(), x)
        jt.sync_all(True)
        np.testing.assert_array_equal(_read_npu(dx), [1, 1, 2, 0, 3, 0, 0])


def test_acl_scan_noncontiguous_and_nan():
    _require_acl()
    data = np.array([[1, 0, np.nan, 3, np.nan], [1, -2, 4, -5, 3]], np.float32)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(data).transpose(0, 1)
        for op in OPS:
            y = jt.associative_scan(x, 0, op)
            np.testing.assert_array_equal(_read_npu(y), _reference_unary(data.T, 0, op, False, False))
        a = jt.array(np.ones_like(data)).transpose(0, 1)
        ya = jt.affine_scan(a, x, 0)
        jt.sync_all(True)
        np.testing.assert_array_equal(_read_npu(ya), data.T.cumsum(0))
