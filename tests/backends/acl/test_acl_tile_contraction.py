"""Native Ascend ACL tests for TileContractionOp (tiled_matmul & grouped_gemm)."""
import itertools
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers.capability import require_accelerator

DTYPES = ("float32", "float16", "bfloat16")
ACTS = ("none", "relu", "gelu", "silu")


def _np_act(x, act):
    if act in ("none", "residual_add"):
        return x
    if act == "relu":
        return np.maximum(x, 0.0)
    if act == "silu":
        return x / (1.0 + np.exp(-x))
    if act == "gelu":
        from math import erf
        vec_erf = np.vectorize(erf)
        return 0.5 * x * (1.0 + vec_erf(x * 0.7071067811865475))
    raise ValueError(act)


def _read(v):
    v.sync()
    if v.numel():
        assert v.location() == "device"
    return v.float32().numpy() if str(v.dtype) == "bfloat16" else v.numpy()


def _check_against_cpu(dtype, shapes, op_fn, act):
    rng = np.random.default_rng(2026)
    raw = [rng.normal(0.0, 0.25, s).astype(np.float32) for s in shapes]
    tol = {"float32": 5e-5, "float16": 5e-3, "bfloat16": 2.5e-2}[dtype]

    # CPU reference (forward + VJP)
    with jt.flag_scope(use_cuda=0, amp_reg=0, auto_convert_64_to_32=0):
        c_ins = [jt.array(a, dtype=dtype) for a in raw]
        c_y = op_fn(*c_ins)
        dy_np = rng.choice([-0.5, 0.25, 0.5], tuple(c_y.shape)).astype(np.float32)
        c_grads = jt.grad((c_y * jt.array(dy_np, dtype=dtype)).sum(), c_ins)
        c_outs = [
            (v.float32().numpy() if str(v.dtype) == "bfloat16" else v.numpy()).copy()
            for v in [c_y, *c_grads]
        ]

    # Ascend ACL device execution with backend fallbacks strictly forbidden
    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        d_ins = [jt.array(a, dtype=dtype) for a in raw]
        d_y = op_fn(*d_ins)
        assert str(d_y.dtype) == dtype
        d_grads = jt.grad((d_y * jt.array(dy_np, dtype=dtype)).sum(), d_ins)
        d_outs = [_read(v) for v in [d_y, *d_grads]]
        jt.sync_all(True)

    for actual, expected in zip(d_outs, c_outs):
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("act", ACTS + ("residual_add",))
def test_acl_dense_tiled_matmul_vjp(dtype, act):
    require_accelerator("acl")
    for ta, tb, bias in itertools.product((False, True), repeat=3):
        batch = (2,) if ta != bias else ()
        m, n, k = 16, 32, 64
        res = act == "residual_add" or tb
        shapes = [batch + ((k, m) if ta else (m, k)), batch + ((n, k) if tb else (k, n))]
        if bias:
            shapes.append((n,))
        if res:
            shapes.append(batch + (m, n))

        def op_fn(a, b, *extra):
            return jt.tiled_matmul(
                a, b, extra[0] if bias else None,
                extra[-1] if res else None, ta, tb, act,
            )

        _check_against_cpu(dtype, shapes, op_fn, act)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("off_dtype", ("int32", "int64"))
def test_acl_packed_grouped_gemm_vjp(dtype, act, off_dtype):
    require_accelerator("acl")
    # Includes empty expert (13->13) and uneven ragged token counts
    cuts = [0, 13, 13, 16, 85, 112]
    for bias in (False, True):
        shapes = [(112, 64), (5, 96, 64)] + ([(5, 96)] if bias else [])

        def op_fn(x, w, *extra):
            offs = jt.array(cuts, dtype=off_dtype)
            return jt.grouped_gemm(x, w, offs, extra[0] if bias else None, act)

        _check_against_cpu(dtype, shapes, op_fn, act)


def test_acl_grouped_gemm_all_empty_and_zero_k():
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        w = jt.ones((4, 16, 8), dtype="float32")
        b = jt.ones((4, 16), dtype="float32")
        x = jt.zeros((0, 8), dtype="float32")
        y = jt.grouped_gemm(x, w, jt.zeros((5,), dtype="int32"), b, "silu")
        assert tuple(y.shape) == (0, 16)
        dw, db = jt.grad(y.sum(), [w, b])
        np.testing.assert_array_equal(_read(dw), np.zeros((4, 16, 8), dtype=np.float32))
        np.testing.assert_array_equal(_read(db), np.zeros((4, 16), dtype=np.float32))
        jt.sync_all(True)


def test_acl_explicit_placement_under_cpu_default_scope():
    """Explicitly placed ACL dense/grouped nonlinear contractions must stay on replay under use_cuda=0."""
    require_accelerator("acl")
    from jittor_core import ops as _ops
    rng = np.random.default_rng(4099)
    x_np = (rng.standard_normal((16, 32)) * 0.2).astype(np.float32)
    w_np = (rng.standard_normal((24, 32)) * 0.2).astype(np.float32)
    b_np = (rng.standard_normal((24,)) * 0.1).astype(np.float32)
    gx_np = (rng.standard_normal((20, 32)) * 0.2).astype(np.float32)
    gw_np = (rng.standard_normal((3, 24, 32)) * 0.2).astype(np.float32)
    gb_np = (rng.standard_normal((3, 24)) * 0.1).astype(np.float32)
    cuts = np.array([0, 7, 7, 20], dtype=np.int32)

    # CPU reference
    with jt.flag_scope(use_cuda=0, amp_reg=0):
        xc, wc, bc = jt.array(x_np), jt.array(w_np), jt.array(b_np)
        yc = jt.tiled_matmul(xc, wc, bc, epilogue="silu")
        dxc, dwc, dbc = jt.grad(yc.sum(), [xc, wc, bc])
        ref_dense = [yc.numpy(), dxc.numpy(), dwc.numpy(), dbc.numpy()]

        gxc, gwc, gbc = jt.array(gx_np), jt.array(gw_np), jt.array(gb_np)
        gyc = jt.grouped_gemm(gxc, gwc, jt.array(cuts).stop_grad(), gbc, "gelu")
        dgxc, dgwc, dgbc = jt.grad(gyc.sum(), [gxc, gwc, gbc])
        ref_grouped = [gyc.numpy(), dgxc.numpy(), dgwc.numpy(), dgbc.numpy()]

    # Explicitly placed ACL tensors constructed & differentiated under ambient use_cuda=0
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        xa = jt.array(x_np).to_device(0).start_grad()
        wa = jt.array(w_np).to_device(0).start_grad()
        ba = jt.array(b_np).to_device(0).start_grad()
        gxa = jt.array(gx_np).to_device(0).start_grad()
        gwa = jt.array(gw_np).to_device(0).start_grad()
        gba = jt.array(gb_np).to_device(0).start_grad()
        offs_a = jt.array(cuts).to_device(0).stop_grad()
        jt.sync_all(True)

    with jt.flag_scope(use_cuda=0, amp_reg=0, tile_contraction_save_preact_bytes=64 << 20), forbid_backend_fallbacks():
        # Must NOT allocate saved preactivation output for explicitly placed ACL inputs under use_cuda=0
        raw_dense = _ops.tile_contraction([xa, wa, ba], 0, False, True, 3, True, False, False)
        assert len(raw_dense) == 1
        raw_grouped = _ops.tile_contraction([gxa, gwa, offs_a, gba], 1, False, True, 2, True, False, False)
        assert len(raw_grouped) == 1

        ya = jt.tiled_matmul(xa, wa, ba, epilogue="silu")
        dxa, dwa, dba = jt.grad(ya.sum(), [xa, wa, ba])
        for actual, expected in zip((ya, dxa, dwa, dba), ref_dense):
            actual.sync(True)
            assert actual.location() == "device"
            np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-4, atol=1e-4)

        gya = jt.grouped_gemm(gxa, gwa, offs_a, gba, "gelu")
        dgxa, dgwa, dgba = jt.grad(gya.sum(), [gxa, gwa, gba])
        for actual, expected in zip((gya, dgxa, dgwa, dgba), ref_grouped):
            actual.sync(True)
            assert actual.location() == "device"
            np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-4, atol=1e-4)
    jt.sync_all(True)
