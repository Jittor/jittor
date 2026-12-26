"""Regression tests for unified single-path CUDA linalg ops (dot, inner, outer, kron, mv, cross)."""
import numpy as np
import pytest
import jittor as jt
import torch

from jittor.compat.torch.installers.numerical import linalg as linalg_installer
from tests._helpers import capability


@pytest.fixture(autouse=True)
def require_cuda():
    capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        yield


def test_linalg_installer_retires_cuda_eager_dot():
    """Single-path invariant: linalg installer routes through BackendOpSlot, not _CUDA_EAGER_DOT."""
    assert not hasattr(linalg_installer, "_CUDA_EAGER_DOT")


@pytest.mark.parametrize("dtype,tol", [
    (torch.float32, 1e-4),
    (torch.float16, 1e-2),
    (torch.bfloat16, 2e-2),
])
@pytest.mark.parametrize("n", [0, 1, 7, 16, 255, 1024, 16384, 16385])
def test_dot_direct_exec_and_graph_autograd_parity(dtype, tol, n):
    rng = np.random.default_rng(17)
    a_np = rng.standard_normal((n,)).astype(np.float32) * 0.25
    b_np = np.random.default_rng(18).standard_normal((n,)).astype(np.float32) * 0.25
    a = torch.tensor(a_np, device="cuda", dtype=dtype)
    b = torch.tensor(b_np, device="cuda", dtype=dtype)
    jt.sync_all(True)

    with torch.no_grad():
        out_dot = torch.dot(a, b)
        out_ein = torch.einsum("i,i->", a, b)
        out_td = torch.tensordot(a, b, dims=1)
        out_in = torch.inner(a, b)
        if n <= 16384:
            assert out_dot.is_finished, f"expected direct-exec for n={n}"
            assert out_ein.is_finished, f"expected einsum dot direct-exec for n={n}"
            assert out_in.is_finished, f"expected inner 1D direct-exec for n={n}"
            if n > 0:
                assert out_td.is_finished, f"expected tensordot 1D direct-exec for n={n}"
        else:
            # n > 16384 falls back to FastDotOp graph node (multi-block reduction)
            assert not out_dot.is_finished
            assert out_dot._producer_op() == "fast_dot"
            assert out_ein._producer_op() == "fast_dot"
            assert out_td._producer_op() == "fast_dot"
            assert out_in._producer_op() == "fast_dot"
        assert out_dot.shape == ()
        assert out_dot.dtype == dtype
        # Nonzero storage offset contiguous slice must still direct-exec cleanly
        if n >= 8:
            a_sl = a[3:n]
            b_sl = b[3:n]
            out_sl = torch.dot(a_sl, b_sl)
            assert out_sl.is_finished == (n - 3 <= 16384)
            ref_sl = float(np.dot(
                a_sl.float().cpu().numpy().astype(np.float64),
                b_sl.float().cpu().numpy().astype(np.float64),
            ))
            np.testing.assert_allclose(float(out_sl.float().cpu().item()), ref_sl, rtol=tol, atol=tol)

    # Grad-enabled path builds FastDotOp and computes exact gradients
    ag = a.detach().clone().requires_grad_(True)
    bg = b.detach().clone().requires_grad_(True)
    out_g = torch.dot(ag, bg)
    assert out_g._producer_op() == "fast_dot"
    if n > 0:
        assert torch.einsum("i,i->", ag, bg)._producer_op() == "fast_dot"
        assert torch.tensordot(ag, bg, dims=1)._producer_op() == "fast_dot"
    ga, gb = torch.autograd.grad(out_g.float(), [ag, bg])
    jt.sync_all(True)

    a_q = a.float().cpu().numpy().astype(np.float64)
    b_q = b.float().cpu().numpy().astype(np.float64)
    ref = float(np.dot(a_q, b_q))
    for val in (out_dot, out_ein, out_td, out_in, out_g):
        np.testing.assert_allclose(float(val.float().cpu().item()), ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(ga.float().cpu().numpy(), b_q, rtol=tol, atol=tol)
    np.testing.assert_allclose(gb.float().cpu().numpy(), a_q, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,tol", [
    (torch.float32, 1e-4),
    (torch.float16, 1e-2),
    (torch.bfloat16, 2e-2),
])
@pytest.mark.parametrize("M,N,K", [
    (8, 8, 256),
    (16, 12, 17),
    (4, 5, 0),
    (0, 5, 8),
    (4, 0, 8),
    (1, 1, 513),
])
def test_inner_2d_direct_exec_and_autograd_parity(dtype, tol, M, N, K):
    rng = np.random.default_rng(23)
    a_np = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
    b_np = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    a = torch.tensor(a_np, device="cuda", dtype=dtype)
    b = torch.tensor(b_np, device="cuda", dtype=dtype)
    jt.sync_all(True)

    with torch.no_grad():
        out_dir = torch.inner(a, b)
        assert out_dir.is_finished, f"expected direct-exec for inner 2D ({M},{N},{K})"
        assert tuple(out_dir.shape) == (M, N)
        assert out_dir.dtype == dtype

        # Nonzero storage offset contiguous slices still direct-exec
        if M >= 4 and N >= 4 and K > 0:
            a_sl = a[2:]
            b_sl = b[1:]
            out_sl = torch.inner(a_sl, b_sl)
            assert out_sl.is_finished
            ref_sl = (
                a_sl.float().cpu().numpy().astype(np.float64)
                @ b_sl.float().cpu().numpy().astype(np.float64).T
            )
            np.testing.assert_allclose(out_sl.float().cpu().numpy(), ref_sl, rtol=tol, atol=tol)

        # Pending inputs must execute through FastLinalgPairOp and match identically
        out_pend = torch.inner(a + 0.0, b)
        assert out_pend._producer_op() == "fast_linalg_pair"

    ag = a.detach().clone().requires_grad_(True)
    bg = b.detach().clone().requires_grad_(True)
    out_g = torch.inner(ag, bg)
    assert out_g._producer_op() == "fast_linalg_pair"
    if M > 0 and N > 0:
        w = torch.tensor(rng.standard_normal((M, N)).astype(np.float32), device="cuda", dtype=dtype)
        ga, gb = torch.autograd.grad((out_g.float() * w.float()).sum(), [ag, bg])
        jt.sync_all(True)
        a_q = a.float().cpu().numpy().astype(np.float64)
        b_q = b.float().cpu().numpy().astype(np.float64)
        w_q = w.float().cpu().numpy().astype(np.float64)
        ref = a_q @ b_q.T
        ref_ga = w_q @ b_q
        ref_gb = w_q.T @ a_q
        np.testing.assert_allclose(out_dir.float().cpu().numpy(), ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_pend.float().cpu().numpy(), ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_g.float().cpu().numpy(), ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(ga.float().cpu().numpy(), ref_ga, rtol=tol, atol=tol)
        np.testing.assert_allclose(gb.float().cpu().numpy(), ref_gb, rtol=tol, atol=tol)

    # Exact closed-form 2nd-order gradient check (FP32, contiguous + non-contiguous)
    if dtype is torch.float32 and M > 0 and N > 0 and K > 0:
        a2 = a.detach().clone().requires_grad_(True)
        b2 = b.detach().clone().requires_grad_(True)
        y2 = torch.inner(a2, b2)
        g1 = torch.autograd.grad((y2 ** 2).sum(), [a2], create_graph=True)[0]
        g2 = torch.autograd.grad(g1.sum(), [b2])[0]
        jt.sync_all(True)
        a_q = a.cpu().numpy().astype(np.float64)
        b_q = b.cpu().numpy().astype(np.float64)
        y_q = a_q @ b_q.T
        g2_ref = 2.0 * (
            b_q.sum(axis=1, keepdims=True) * a_q.sum(axis=0, keepdims=True)
            + y_q.sum(axis=0)[:, None]
        )
        np.testing.assert_allclose(g2.cpu().numpy(), g2_ref, rtol=1e-4, atol=1e-4)


def test_inner_2d_cutoff_boundaries_and_long_k_precision():
    """P1-1: Verify both sides of M*N <= 4096 and K <= 8192 cutoffs and long-K FP32 accuracy."""
    # M*N == 4096 hits fast_linalg_pair; M*N == 64*65 == 4160 falls back to matmul_transpose
    a_ok = torch.randn((64, 16), device="cuda", dtype=torch.float32)
    b_ok = torch.randn((64, 16), device="cuda", dtype=torch.float32)
    b_big = torch.randn((65, 16), device="cuda", dtype=torch.float32)
    jt.sync_all(True)
    with torch.no_grad():
        assert torch.inner(a_ok, b_ok).is_finished
        assert torch.inner(a_ok + 0.0, b_ok)._producer_op() == "fast_linalg_pair"
        out_big_mn = torch.inner(a_ok + 0.0, b_big)
        assert out_big_mn._producer_op() != "fast_linalg_pair"
        ref_mn = a_ok.cpu().numpy().astype(np.float64) @ b_big.cpu().numpy().astype(np.float64).T
        np.testing.assert_allclose(out_big_mn.cpu().numpy(), ref_mn, rtol=1e-4, atol=1e-4)

    # K == 8192 hits fast_linalg_pair; K == 8193 falls back to matmul_transpose / cuBLAS
    ak_ok = torch.randn((2, 8192), device="cuda", dtype=torch.float32)
    bk_ok = torch.randn((2, 8192), device="cuda", dtype=torch.float32)
    ak_hi = torch.randn((2, 8193), device="cuda", dtype=torch.float32)
    bk_hi = torch.randn((2, 8193), device="cuda", dtype=torch.float32)
    jt.sync_all(True)
    with torch.no_grad():
        assert torch.inner(ak_ok, bk_ok).is_finished
        assert torch.inner(ak_ok + 0.0, bk_ok)._producer_op() == "fast_linalg_pair"
        out_hi_k = torch.inner(ak_hi + 0.0, bk_hi)
        assert out_hi_k._producer_op() != "fast_linalg_pair"
        ref_hi_k = ak_hi.cpu().numpy().astype(np.float64) @ bk_hi.cpu().numpy().astype(np.float64).T
        np.testing.assert_allclose(out_hi_k.cpu().numpy(), ref_hi_k, rtol=1e-3, atol=1e-3)

    # Long-K (1<<20) stays on cuBLAS GEMM (not linear-accum warp kernel) and stays accurate
    # on Astra's adversarial FP32 pattern (128 large terms followed by ~1M tiny 2^-22 terms,
    # where a linear single-accumulator warp kernel loses ~0.195%).
    K_long = 1 << 20
    a_long = torch.ones((2, K_long), device="cuda", dtype=torch.float32)
    b_long = torch.full((2, K_long), 2.0 ** -22, device="cuda", dtype=torch.float32)
    b_long[:, :128] = 1.0
    jt.sync_all(True)
    with torch.no_grad():
        out_long = torch.inner(a_long, b_long)
        out_long_buf = torch.empty((2, 2), device="cuda", dtype=torch.float32)
        assert torch.inner(a_long, b_long, out=out_long_buf) is out_long_buf
    expected = np.full((2, 2), 128.0 + (K_long - 128) * (2.0 ** -22), dtype=np.float32)
    np.testing.assert_allclose(out_long.cpu().numpy(), expected, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(out_long_buf.cpu().numpy(), expected, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("dtype,tol", [
    (torch.float32, 1e-4),
    (torch.float16, 1e-2),
    (torch.bfloat16, 2e-2),
])
def test_linalg_pair_direct_exec_cross_outer_kron_mv(dtype, tol):
    rng = np.random.default_rng(71)

    # 1. cross (inner==1 and strided dim==1, plus broadcasted fallback)
    for shape, dim in (((64, 3), -1), ((8, 3, 16), 1), ((0, 3), -1)):
        ca = torch.tensor(rng.standard_normal(shape).astype(np.float32) * 0.5, device="cuda", dtype=dtype)
        cb = torch.tensor(rng.standard_normal(shape).astype(np.float32) * 0.5, device="cuda", dtype=dtype)
        jt.sync_all(True)
        with torch.no_grad():
            out_c = torch.linalg.cross(ca, cb, dim=dim)
            assert out_c.is_finished
            assert tuple(out_c.shape) == shape
        cag = ca.detach().clone().requires_grad_(True)
        cbg = cb.detach().clone().requires_grad_(True)
        out_cg = torch.linalg.cross(cag, cbg, dim=dim)
        assert out_cg._producer_op() == "fast_linalg_pair"
        if np.prod(shape) > 0:
            ref_c = np.cross(
                ca.float().cpu().numpy().astype(np.float64),
                cb.float().cpu().numpy().astype(np.float64),
                axis=dim,
            )
            np.testing.assert_allclose(out_c.float().cpu().numpy(), ref_c, rtol=tol, atol=tol)
            np.testing.assert_allclose(out_cg.float().cpu().numpy(), ref_c, rtol=tol, atol=tol)
            ga, gb = torch.autograd.grad(out_cg.float().sum(), [cag, cbg])
            assert np.all(np.isfinite(ga.float().cpu().numpy()))
            assert np.all(np.isfinite(gb.float().cpu().numpy()))

    # Broadcasted cross falls back cleanly
    ba = torch.tensor(rng.standard_normal((1, 3)).astype(np.float32), device="cuda", dtype=dtype)
    bb = torch.tensor(rng.standard_normal((4, 3)).astype(np.float32), device="cuda", dtype=dtype)
    with torch.no_grad():
        out_bc = torch.linalg.cross(ba, bb, dim=-1)
        ref_bc = np.cross(
            ba.float().cpu().numpy().astype(np.float64),
            bb.float().cpu().numpy().astype(np.float64),
            axis=-1,
        )
    np.testing.assert_allclose(out_bc.float().cpu().numpy(), ref_bc, rtol=tol, atol=tol)

    # 2. mv (standard + K==0 zero-fill + M==0 empty)
    for M, K in ((32, 64), (16, 0), (0, 8)):
        mat = torch.tensor(rng.standard_normal((M, K)).astype(np.float32) * 0.2, device="cuda", dtype=dtype)
        vec = torch.tensor(rng.standard_normal((K,)).astype(np.float32) * 0.2, device="cuda", dtype=dtype)
        jt.sync_all(True)
        with torch.no_grad():
            out_mv = torch.mv(mat, vec)
            assert out_mv.is_finished
            assert tuple(out_mv.shape) == (M,)
        ref_mv = mat.float().cpu().numpy().astype(np.float64) @ vec.float().cpu().numpy().astype(np.float64)
        np.testing.assert_allclose(out_mv.float().cpu().numpy(), ref_mv, rtol=tol, atol=tol)

    # 3. kron (2D) & outer/ger (1D)
    ka = torch.tensor(rng.standard_normal((4, 8)).astype(np.float32) * 0.3, device="cuda", dtype=dtype)
    kb = torch.tensor(rng.standard_normal((6, 8)).astype(np.float32) * 0.3, device="cuda", dtype=dtype)
    va = torch.tensor(rng.standard_normal((17,)).astype(np.float32) * 0.3, device="cuda", dtype=dtype)
    vb = torch.tensor(rng.standard_normal((23,)).astype(np.float32) * 0.3, device="cuda", dtype=dtype)
    jt.sync_all(True)
    with torch.no_grad():
        out_k = torch.kron(ka, kb)
        out_o = torch.ger(va, vb)
        assert out_k.is_finished
        assert out_o.is_finished
    ref_k = np.kron(ka.float().cpu().numpy().astype(np.float64), kb.float().cpu().numpy().astype(np.float64))
    ref_o = np.outer(va.float().cpu().numpy().astype(np.float64), vb.float().cpu().numpy().astype(np.float64))
    np.testing.assert_allclose(out_k.float().cpu().numpy(), ref_k, rtol=tol, atol=tol)
    np.testing.assert_allclose(out_o.float().cpu().numpy(), ref_o, rtol=tol, atol=tol)


@pytest.mark.parametrize("explicit_cuda", [False, True])
def test_native_jt_var_inputs_preserve_torch_tensor_frontend(explicit_cuda):
    """P1-2 & P2-2: Passing native CUDA jt.Var (implicit or explicit placement) always returns torch.Tensor."""
    v1 = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    v2 = jt.array(np.array([4.0, 5.0, 6.0], dtype=np.float32))
    m1 = jt.array(np.arange(6, dtype=np.float32).reshape(2, 3))
    m2 = jt.array(np.arange(1, 7, dtype=np.float32).reshape(2, 3))
    if explicit_cuda:
        v1 = v1.to("cuda:0")
        v2 = v2.to("cuda:0")
        m1 = m1.to("cuda:0")
        m2 = m2.to("cuda:0")
        for t in (v1, v2, m1, m2):
            assert type(t) is jt.Var
            assert t.placement_backend == 1
    jt.sync_all(True)

    with torch.no_grad():
        r_dot = torch.dot(v1, v2)
        r_in1 = torch.inner(v1, v2)
        r_in2 = torch.inner(m1, m2)
        r_cross = torch.linalg.cross(v1, v2)
        r_ger = torch.ger(v1, v2)
        r_mv = torch.mv(m1, v1)
        r_kron = torch.kron(m1, m2)
        if explicit_cuda:
            for name, res in (
                ("dot", r_dot), ("inner1d", r_in1), ("inner2d", r_in2),
                ("cross", r_cross), ("ger", r_ger), ("mv", r_mv), ("kron", r_kron),
            ):
                assert res.is_finished, f"expected scoped direct-exec for explicit CUDA native jt.Var {name}"

    for name, res in (
        ("dot", r_dot),
        ("inner1d", r_in1),
        ("inner2d", r_in2),
        ("cross", r_cross),
        ("ger", r_ger),
        ("mv", r_mv),
        ("kron", r_kron),
    ):
        assert type(res) is torch.Tensor, f"torch.{name} returned {type(res)} for native jt.Var inputs"
    np.testing.assert_allclose(float(r_dot.cpu().item()), 32.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(r_in1.cpu().item()), 32.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_in2.cpu().numpy(), np.arange(6).reshape(2, 3) @ np.arange(1, 7).reshape(2, 3).T, rtol=1e-5)
    np.testing.assert_allclose(r_cross.cpu().numpy(), np.cross([1, 2, 3], [4, 5, 6]), rtol=1e-5)
    np.testing.assert_allclose(r_ger.cpu().numpy(), np.outer([1, 2, 3], [4, 5, 6]), rtol=1e-5)
    np.testing.assert_allclose(r_mv.cpu().numpy(), np.arange(6).reshape(2, 3) @ np.array([1, 2, 3]), rtol=1e-5)
    np.testing.assert_allclose(r_kron.cpu().numpy(), np.kron(np.arange(6).reshape(2, 3), np.arange(1, 7).reshape(2, 3)), rtol=1e-5)


def test_dot_ger_mv_out_validation_resize_and_view_identity():
    """P1-3: Unified out= semantics (identity, resize, view update, autograd/device/dtype/type errors)."""
    x = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32)
    y = torch.tensor([4.0, 5.0, 6.0], device="cuda", dtype=torch.float32)
    m = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device="cuda", dtype=torch.float32)
    jt.sync_all(True)

    # Empty out buffers are resized in-place and preserve identity
    out_dot = torch.empty((0,), device="cuda", dtype=torch.float32)
    assert torch.dot(x, y, out=out_dot) is out_dot
    assert out_dot.shape == () and np.isclose(float(out_dot.cpu().item()), 32.0)

    out_ger = torch.empty((0,), device="cuda", dtype=torch.float32)
    assert torch.ger(x, y, out=out_ger) is out_ger
    assert tuple(out_ger.shape) == (3, 3)
    np.testing.assert_allclose(out_ger.cpu().numpy(), np.outer([1, 2, 3], [4, 5, 6]), rtol=1e-5)

    out_mv = torch.empty((0,), device="cuda", dtype=torch.float32)
    assert torch.mv(m, x, out=out_mv) is out_mv
    assert tuple(out_mv.shape) == (2,)
    np.testing.assert_allclose(out_mv.cpu().numpy(), [14.0, 32.0], rtol=1e-5)

    # View slice out= updates shared parent storage (mv must NOT replace holder via assign)
    parent = torch.zeros((4,), device="cuda", dtype=torch.float32)
    view_slice = parent[1:3]
    assert torch.mv(m, x, out=view_slice) is view_slice
    np.testing.assert_allclose(parent.cpu().numpy(), [0.0, 14.0, 32.0, 0.0], rtol=1e-5)

    # Autograd guard on inputs and out= leaves destination untouched
    xg = x.clone().requires_grad_(True)
    mg = m.clone().requires_grad_(True)
    sentinel_0d = torch.full((), -9.0, device="cuda", dtype=torch.float32)
    sentinel_2d = torch.full((3, 3), -9.0, device="cuda", dtype=torch.float32)
    sentinel_1d = torch.full((2,), -9.0, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="out="):
        torch.dot(xg, y, out=sentinel_0d)
    assert float(sentinel_0d.cpu().item()) == -9.0
    with pytest.raises(RuntimeError, match="out="):
        torch.ger(xg, y, out=sentinel_2d)
    assert float(sentinel_2d[0, 0].cpu().item()) == -9.0
    with pytest.raises(RuntimeError, match="out="):
        torch.mv(mg, x, out=sentinel_1d)
    assert float(sentinel_1d[0].cpu().item()) == -9.0

    # Wrong device raises RuntimeError
    with pytest.raises(RuntimeError):
        torch.dot(x, y, out=torch.empty((), device="cpu", dtype=torch.float32))
    with pytest.raises(RuntimeError):
        torch.ger(x, y, out=torch.empty((3, 3), device="cpu", dtype=torch.float32))
    with pytest.raises(RuntimeError):
        torch.mv(m, x, out=torch.empty((2,), device="cpu", dtype=torch.float32))

    # Wrong dtype raises RuntimeError (dot/mv exact dtype; ger refuses float->int)
    with pytest.raises(RuntimeError):
        torch.dot(x, y, out=torch.empty((), device="cuda", dtype=torch.float64))
    with pytest.raises(RuntimeError):
        torch.mv(m, x, out=torch.empty((2,), device="cuda", dtype=torch.float64))
    with pytest.raises(RuntimeError):
        torch.ger(x, y, out=torch.empty((3, 3), device="cuda", dtype=torch.int32))

    # Non-Tensor out= raises TypeError
    with pytest.raises(TypeError):
        torch.dot(x, y, out=[])
    with pytest.raises(TypeError):
        torch.ger(x, y, out=[])
    with pytest.raises(TypeError):
        torch.mv(m, x, out=[])


def test_linalg_noncontiguous_backward_autocast_and_stop_grad_parity():
    rng = np.random.default_rng(91)
    # Non-contiguous inner 2D forward + 1st & 2nd order backward
    a_base = torch.tensor(rng.standard_normal((32, 16)).astype(np.float32) * 0.3, device="cuda", requires_grad=True)
    b_base = torch.tensor(rng.standard_normal((32, 12)).astype(np.float32) * 0.3, device="cuda", requires_grad=True)
    a2 = a_base.transpose(0, 1)  # (16, 32) non-contiguous
    b2 = b_base.transpose(0, 1)  # (12, 32) non-contiguous
    assert not a2.is_contiguous() and not b2.is_contiguous()
    w = torch.tensor(rng.standard_normal((12, 16)).astype(np.float32), device="cuda").transpose(0, 1)
    assert not w.is_contiguous()

    y = torch.inner(a2, b2)
    ga, gb = torch.autograd.grad((y * w).sum(), [a_base, b_base], retain_graph=True)
    g1 = torch.autograd.grad((y ** 2).sum(), [a_base], create_graph=True)[0]
    g2 = torch.autograd.grad(g1.sum(), [b_base])[0]
    jt.sync_all(True)

    a_q = a_base.detach().cpu().numpy().T.astype(np.float64)
    b_q = b_base.detach().cpu().numpy().T.astype(np.float64)
    w_q = w.contiguous().cpu().numpy().astype(np.float64)
    y_q = a_q @ b_q.T
    np.testing.assert_allclose(y.detach().cpu().numpy(), y_q, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ga.cpu().numpy(), (w_q @ b_q).T, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gb.cpu().numpy(), (w_q.T @ a_q).T, rtol=1e-4, atol=1e-4)
    g2_ref = 2.0 * (
        b_q.sum(axis=1, keepdims=True) * a_q.sum(axis=0, keepdims=True)
        + y_q.sum(axis=0)[:, None]
    )
    np.testing.assert_allclose(g2.cpu().numpy(), g2_ref.T, rtol=1e-4, atol=1e-4)

    # Autocast active declines fast allow_amp=false backend slot cleanly
    x = torch.randn((16,), device="cuda", dtype=torch.float32)
    y_vec = torch.randn((16,), device="cuda", dtype=torch.float32)
    jt.sync_all(True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_ac = torch.dot(x, y_vec)
    ref_ac = float(np.dot(x.cpu().numpy().astype(np.float64), y_vec.cpu().numpy().astype(np.float64)))
    np.testing.assert_allclose(float(out_ac.float().cpu().item()), ref_ac, rtol=2e-2, atol=2e-2)

    # Cross-device inputs raise cleanly (no silent corruption or segfault)
    with pytest.raises(RuntimeError):
        torch.dot(x, torch.randn((16,), device="cpu", dtype=torch.float32))

    # P1-2: Native no_grad parity & reversible-freezing contract (matching Stage-0 reference)
    na = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32)).stop_grad()
    nb = jt.array(np.array([4.0, 5.0, 6.0], dtype=np.float32)).stop_grad()
    jt.sync_all(True)
    with jt.no_grad():
        d_dir = torch.dot(na, nb)
        d_graph = torch.dot(na + 0.0, nb)
        assert d_dir.is_finished
        assert d_graph._producer_op() == "fast_dot"
        assert d_dir.is_stop_grad() == d_graph.is_stop_grad()
    np.testing.assert_allclose(float(d_dir.cpu().item()), float(d_graph.cpu().item()), rtol=1e-5)

    # Native reversible-freezing: requires_grad = False under native policy declines
    # direct-exec so FastDotOp retains the reversible flag; under Torch autograd policy
    # (stop_outputs_when_inputs_stopped=True) it direct-execs with stop_grad output.
    from jittor._runtime.dispatch import backend_op
    dot_slot = backend_op("dot")
    na_rev = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32)).to("cuda:0")
    nb_rev = jt.array(np.array([4.0, 5.0, 6.0], dtype=np.float32)).to("cuda:0")
    na_rev.start_grad()
    nb_rev.start_grad()
    jt.sync_all(True)
    na_rev.requires_grad = False
    nb_rev.requires_grad = False
    out_nat_rev = dot_slot(na_rev, nb_rev)
    assert out_nat_rev is not None
    assert not out_nat_rev.is_finished
    assert out_nat_rev._producer_op() == "fast_dot"

    jt.core._set_autograd_policy(True, False)
    try:
        out_torch_rev = dot_slot(na_rev, nb_rev)
        assert out_torch_rev is not None
        assert out_torch_rev.is_finished
        assert out_torch_rev.is_stop_grad()
    finally:
        jt.core._set_autograd_policy(False, False)
    np.testing.assert_allclose(float(out_nat_rev.numpy()), 32.0, rtol=1e-5)
    np.testing.assert_allclose(float(out_torch_rev.numpy()), 32.0, rtol=1e-5)
