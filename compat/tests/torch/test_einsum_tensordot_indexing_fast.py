"""Regression tests for cached einsum planner, fast tensordot/inner, scatter_, and *_like."""
from unittest import mock

import numpy as np
import pytest
import jittor as jt
import torch


_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def test_inner_integer_dtypes_preserved_before_and_after_dot():
    """P0-1: Integer inner contractions preserve exact input dtype and wrap semantics (CPU & CUDA)."""
    for dev in _DEVICES:
        for dt, np_dt, vals_a, vals_b in (
            (torch.int8, np.int8, [10, 10], [10, 10]),
            (torch.int32, np.int32, [40000, 40000], [40000, 40000]),
        ):
            a1 = torch.tensor(vals_a, device=dev, dtype=dt)
            b1 = torch.tensor(vals_b, device=dev, dtype=dt)
            r1 = torch.inner(a1, b1)
            assert r1.dtype == dt, f"1D {dt} on {dev} returned {r1.dtype}"
            exp1 = np.inner(np.array(vals_a, dtype=np_dt), np.array(vals_b, dtype=np_dt))
            assert int(r1.cpu().item()) == int(exp1)

            # Call torch.dot on float32 to ensure _CUDA_EAGER_DOT is initialized, then re-test int inner
            _ = torch.dot(
                torch.tensor([1.0, 2.0], device=dev, dtype=torch.float32),
                torch.tensor([3.0, 4.0], device=dev, dtype=torch.float32),
            )
            r1_after = torch.inner(a1, b1)
            assert r1_after.dtype == dt
            assert int(r1_after.cpu().item()) == int(exp1)

            # 2D and 3D integer inner
            a2 = torch.tensor([vals_a], device=dev, dtype=dt)
            b2 = torch.tensor([vals_b], device=dev, dtype=dt)
            r2 = torch.inner(a2, b2)
            assert r2.dtype == dt
            assert int(r2.cpu().item()) == int(exp1)

            a3 = a2.unsqueeze(0)
            b3 = b2.unsqueeze(0)
            r3 = torch.inner(a3, b3)
            assert r3.dtype == dt
            assert int(r3.cpu().item()) == int(exp1)


def test_einsum_preserves_torch_function_dispatch_and_identity():
    """P1-1: __torch_function__ wrappers receive torch.einsum and handle dispatch."""
    seen = []

    class Wrap:
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            seen.append((func, types, args))
            return "handled"

    w = Wrap()
    assert torch.einsum("ij->ji", w) == "handled"
    assert torch.einsum("ij,jk->ik", w, w) == "handled"
    assert len(seen) == 2
    assert seen[0][0] is torch.einsum
    assert seen[1][0] is torch.einsum


def test_einsum_tensordot_and_scatter_respect_monkeypatch_and_restore():
    """P1-2: Monkeypatching torch.matmul or _rocm_eager_scatter_inplace never sticks after restore."""
    x = torch.randn((4, 4), dtype=torch.float32)
    ref_mm = torch.matmul(x, x)
    # Patch before first call and restore
    with mock.patch.object(torch, "matmul", lambda a, b: "mocked_mm"):
        assert torch.einsum("ij,jk->ik", x, x) == "mocked_mm"
        assert torch.tensordot(x, x, dims=1) == "mocked_mm"
    out_mm = torch.einsum("ij,jk->ik", x, x)
    out_td = torch.tensordot(x, x, dims=1)
    np.testing.assert_allclose(out_mm.numpy(), ref_mm.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out_td.numpy(), ref_mm.numpy(), rtol=1e-4, atol=1e-4)

    # Patch after warmup and restore
    with mock.patch.object(torch, "matmul", lambda a, b: "mocked_mm2"):
        assert torch.einsum("ij,jk->ik", x, x) == "mocked_mm2"
    np.testing.assert_allclose(torch.einsum("ij,jk->ik", x, x).numpy(), ref_mm.numpy(), rtol=1e-4, atol=1e-4)

    # Patch _rocm_eager_scatter_inplace and restore
    dst = torch.zeros((4, 4), dtype=torch.float32)
    idx = torch.zeros((4, 1), dtype=torch.int64)
    src = torch.ones((4, 1), dtype=torch.float32)
    with mock.patch.object(jt.core, "_rocm_eager_scatter_inplace", lambda *a: "mocked_rocm", create=True):
        assert dst.scatter_(1, idx, src) == "mocked_rocm"
        assert dst.scatter_add_(1, idx, src) == "mocked_rocm"
    with mock.patch.object(jt.core, "_cuda_eager_scatter_inplace", lambda *a: "mocked_cuda", create=True):
        assert dst.scatter_(1, idx, src) == "mocked_cuda"
        assert dst.scatter_add_(1, idx, src) == "mocked_cuda"
    out_sc = dst.scatter_(1, idx, src)
    assert float(out_sc[:, 0].sum().item()) == 4.0


def test_like_delegate_cache_detects_partial_keyword_mutation_and_restore():
    """P1-3: Mutating functools.partial.keywords in place invalidates _LIKE_DELEGATE_CACHE."""
    from jittor.compat.torch.context import get_install_context
    from jittor.compat.torch.installers import factories

    state = get_install_context(jt).state
    impl = state.get("factory_implementations", {}).get("zeros_like")
    if impl is None or not hasattr(impl, "keywords"):
        pytest.skip("zeros_like implementation is not a functools.partial")
    assert factories._cuda_like_delegate_matches("zeros_like", state) is True
    orig_kw = dict(impl.keywords)
    try:
        impl.keywords["dtype"] = torch.float64
        assert factories._cuda_like_delegate_matches("zeros_like", state) is False
        if torch.cuda.is_available():
            x = torch.ones((8,), device="cuda", dtype=torch.float32)
            assert torch.zeros_like(x).dtype == torch.float64
    finally:
        impl.keywords.clear()
        impl.keywords.update(orig_kw)
    assert factories._cuda_like_delegate_matches("zeros_like", state) is True


@pytest.mark.parametrize("dev", _DEVICES)
def test_einsum_half_precision_dot_avoids_product_overflow(dev):
    """P1-4: FP16/BF16 einsum dot & mul_sum_all accumulate in FP32 and avoid 512*512 overflow."""
    for dt in (torch.float16, torch.bfloat16):
        a = torch.tensor([512.0, 512.0], device=dev, dtype=dt)
        b = torch.tensor([512.0, -512.0], device=dev, dtype=dt)
        r = torch.einsum("i,i->", a, b)
        assert r.dtype == dt
        val = float(r.float().cpu().item())
        assert np.isfinite(val) and abs(val) < 1e-3, f"{dt} on {dev}: got {val}"

        a2 = a.reshape(1, 2)
        b2 = b.reshape(1, 2)
        r2 = torch.einsum("ij,ij->", a2, b2)
        assert r2.dtype == dt
        val2 = float(r2.float().cpu().item())
        assert np.isfinite(val2) and abs(val2) < 1e-3, f"2D {dt} on {dev}: got {val2}"


@pytest.mark.parametrize("dev", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_einsum_tensordot_inner_autograd_edges_and_factories(dev, dtype):
    """P2-1: Comprehensive CPU+CUDA parity, autograd, autocast, out=, zero-size, neg-axes, factories & scatter_."""
    torch.manual_seed(42)
    a2 = torch.randn((8, 12), device=dev, dtype=dtype)
    b2 = torch.randn((12, 6), device=dev, dtype=dtype)
    c2 = torch.randn((8, 12), device=dev, dtype=dtype)
    q = torch.randn((2, 4, 8, 16), device=dev, dtype=dtype)
    k = torch.randn((2, 4, 8, 16), device=dev, dtype=dtype)
    v1 = torch.randn((16,), device=dev, dtype=dtype)
    v2 = torch.randn((16,), device=dev, dtype=dtype)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4

    an, bn, cn = a2.float().cpu().numpy(), b2.float().cpu().numpy(), c2.float().cpu().numpy()
    qn, kn = q.float().cpu().numpy(), k.float().cpu().numpy()
    v1n, v2n = v1.float().cpu().numpy(), v2.float().cpu().numpy()

    for eq, args, ref in (
        ("ij,jk->ik", (a2, b2), np.einsum("ij,jk->ik", an, bn)),
        ("ij,kj->ik", (a2, c2), np.einsum("ij,kj->ik", an, cn)),
        ("bhid,bhjd->bhij", (q, k), np.einsum("bhid,bhjd->bhij", qn, kn)),
        ("i,i->", (v1, v2), np.einsum("i,i->", v1n, v2n)),
        ("i,j->ij", (v1, v2), np.einsum("i,j->ij", v1n, v2n)),
        ("ij,ij->i", (a2, c2), np.einsum("ij,ij->i", an, cn)),
        ("ij->ji", (a2,), np.einsum("ij->ji", an)),
        ("ij->i", (a2,), np.einsum("ij->i", an)),
    ):
        out = torch.einsum(eq, *args)
        assert out.dtype == dtype
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, rtol=tol, atol=tol, err_msg=eq)

    # Tensordot: integer dims, negative axes, out=
    t3a = torch.randn((3, 4, 5), device=dev, dtype=dtype)
    t3b = torch.randn((4, 5, 6), device=dev, dtype=dtype)
    td = torch.tensordot(t3a, t3b, dims=2)
    ref_td = np.tensordot(t3a.float().cpu().numpy(), t3b.float().cpu().numpy(), axes=2)
    np.testing.assert_allclose(td.float().cpu().numpy(), ref_td, rtol=tol, atol=tol)

    td_neg = torch.tensordot(a2, c2, dims=([-1], [-1]))
    np.testing.assert_allclose(td_neg.float().cpu().numpy(), an @ cn.T, rtol=tol, atol=tol)

    out_td = torch.empty((3, 6), device=dev, dtype=dtype)
    ret_td = torch.tensordot(t3a, t3b, dims=2, out=out_td)
    assert ret_td is out_td
    np.testing.assert_allclose(out_td.float().cpu().numpy(), ref_td, rtol=tol, atol=tol)

    # Inner 1D, 2D, 3D + out=
    np.testing.assert_allclose(torch.inner(v1, v2).float().cpu().numpy(), np.inner(v1n, v2n), rtol=tol, atol=tol)
    np.testing.assert_allclose(torch.inner(a2, c2).float().cpu().numpy(), np.inner(an, cn), rtol=tol, atol=tol)
    out_in = torch.empty((8, 8), device=dev, dtype=dtype)
    assert torch.inner(a2, c2, out=out_in) is out_in
    np.testing.assert_allclose(out_in.float().cpu().numpy(), np.inner(an, cn), rtol=tol, atol=tol)

    # Zero-sized tensors fallback cleanly
    z1 = torch.empty((0, 4), device=dev, dtype=dtype)
    z2 = torch.empty((4, 3), device=dev, dtype=dtype)
    assert tuple(torch.einsum("ij,jk->ik", z1, z2).shape) == (0, 3)
    assert tuple(torch.tensordot(z1, z2, dims=1).shape) == (0, 3)

    # Autograd on einsum, tensordot, and inner (float32)
    if dtype == torch.float32:
        ga = torch.randn((4, 6), device=dev, dtype=dtype, requires_grad=True)
        gb = torch.randn((6, 5), device=dev, dtype=dtype, requires_grad=True)
        torch.einsum("ij,jk->ik", ga, gb).sum().backward()
        assert ga.grad is not None and gb.grad is not None

        ta = torch.randn((3, 4), device=dev, dtype=dtype, requires_grad=True)
        tb = torch.randn((4, 5), device=dev, dtype=dtype, requires_grad=True)
        torch.tensordot(ta, tb, dims=1).sum().backward()
        assert ta.grad is not None and tb.grad is not None

        ia = torch.randn((4, 6), device=dev, dtype=dtype, requires_grad=True)
        ib = torch.randn((5, 6), device=dev, dtype=dtype, requires_grad=True)
        torch.inner(ia, ib).sum().backward()
        assert ia.grad is not None and ib.grad is not None

    # Autocast context on CUDA
    if dev == "cuda" and dtype == torch.float32:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ac_out = torch.einsum("ij,jk->ik", a2, b2)
            assert ac_out.dtype == torch.bfloat16

    # Factories: zeros_like, ones_like, empty_like
    zl = torch.zeros_like(a2)
    ol = torch.ones_like(a2)
    el = torch.empty_like(a2)
    assert zl.shape == a2.shape and zl.dtype == dtype and float(zl.float().abs().max().item()) == 0.0
    assert ol.shape == a2.shape and ol.dtype == dtype and float((ol.float() - 1.0).abs().max().item()) == 0.0
    assert el.shape == a2.shape and el.dtype == dtype

    # Direct overwrite scatter_ AND scatter_add_
    dst = torch.zeros((4, 6), device=dev, dtype=dtype)
    idx = torch.tensor([[0, 2], [1, 3], [2, 4], [3, 5]], device=dev, dtype=torch.int64)
    src = torch.ones((4, 2), device=dev, dtype=dtype) * 2.0
    dst.scatter_(1, idx, src)
    assert float(dst.float().sum().item()) == 16.0
    dst.scatter_add_(1, idx, src)
    assert float(dst.float().sum().item()) == 32.0


def test_einsum_fallback_preserves_torch_frontend_for_native_vars_and_complex_patterns():
    """P1-1: einsum fallback returns torch.Tensor (not raw jittor_core.Var) for native Var & non-fast patterns."""
    raw = jt.ones((2, 2), dtype="float32")
    diag = torch.einsum("ii->i", raw)
    assert type(diag) is torch.Tensor
    np.testing.assert_allclose(diag.cpu().numpy(), np.ones(2, dtype=np.float32))

    # Ellipsis & 3-operand contractions also preserve torch.Tensor frontend
    a = torch.randn((2, 3, 4), dtype=torch.float32)
    b = torch.randn((2, 4, 5), dtype=torch.float32)
    c = torch.randn((2, 5, 2), dtype=torch.float32)
    e_ell = torch.einsum("...ij,...jk->...ik", a, b)
    e_tri = torch.einsum("bij,bjk,bkl->bil", a, b, c)
    assert type(e_ell) is torch.Tensor
    assert type(e_tri) is torch.Tensor
    np.testing.assert_allclose(e_ell.cpu().numpy(), np.einsum("...ij,...jk->...ik", a.numpy(), b.numpy()), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(e_tri.cpu().numpy(), np.einsum("bij,bjk,bkl->bil", a.numpy(), b.numpy(), c.numpy()), rtol=1e-4, atol=1e-4)


def test_native_var_inner_and_tensordot_preserve_torch_frontend():
    """P1-1 & P1-2: Native jt.Var inputs to inner and tensordot must succeed and return torch.Tensor."""
    raw = jt.ones((2, 2), dtype="float32")
    out_in = torch.inner(raw, raw)
    assert type(out_in) is torch.Tensor
    np.testing.assert_allclose(out_in.cpu().numpy(), np.full((2, 2), 2.0, dtype=np.float32))

    out_td1 = torch.tensordot(raw, raw, dims=1)
    out_td0 = torch.tensordot(raw, raw, dims=0)
    out_td_ax = torch.tensordot(raw, raw, dims=([0], [1]))
    for out_td in (out_td1, out_td0, out_td_ax):
        assert type(out_td) is torch.Tensor
    np.testing.assert_allclose(out_td1.cpu().numpy(), np.full((2, 2), 2.0, dtype=np.float32))
    np.testing.assert_allclose(out_td0.cpu().numpy(), np.ones((2, 2, 2, 2), dtype=np.float32))
    np.testing.assert_allclose(out_td_ax.cpu().numpy(), np.full((2, 2), 2.0, dtype=np.float32))

    # Preserve out= identity & values on tensordot fallback (no_grad since jt.ones has requires_grad=True)
    raw_ng = raw.stop_grad()
    dst = torch.empty((2, 2), device=out_td1.device, dtype=torch.float32)
    ret = torch.tensordot(raw_ng, raw_ng, dims=1, out=dst)
    assert ret is dst
    np.testing.assert_allclose(dst.cpu().numpy(), np.full((2, 2), 2.0, dtype=np.float32))


def test_transposed_contractions_ignore_conflicting_ambient_device():
    """P1-2 & P1-3: CPU einsum, tensordot, and inner must not inherit ambient with torch.device("cuda")."""
    x2 = torch.ones((2, 2), device="cpu", dtype=torch.float32)
    x3 = torch.ones((2, 3, 4), device="cpu", dtype=torch.float32)
    with torch.device("cuda"):
        out_ein = torch.einsum("ij,kj->ik", x2, x2)
        out_td = torch.tensordot(x2, x2, dims=([-1], [-1]))
        out_in2 = torch.inner(x2, x2)
        out_in3 = torch.inner(x3, x3)
        out_in0 = torch.inner(torch.tensor(2.0, device="cpu"), x2)
    for out in (out_ein, out_td, out_in2, out_in3, out_in0):
        assert type(out) is torch.Tensor and out.device.type == "cpu"
    np.testing.assert_allclose(out_ein.numpy(), np.full((2, 2), 2.0, dtype=np.float32))
    np.testing.assert_allclose(out_td.numpy(), np.full((2, 2), 2.0, dtype=np.float32))
    np.testing.assert_allclose(out_in2.numpy(), np.full((2, 2), 2.0, dtype=np.float32))
    np.testing.assert_allclose(out_in3.numpy(), np.full((2, 3, 2, 3), 4.0, dtype=np.float32))
    np.testing.assert_allclose(out_in0.numpy(), np.full((2, 2), 2.0, dtype=np.float32))


def test_binary_int32_contractions_preserve_dtype_and_cpu_fp16_no_overflow():
    """P1-4 & P1-5: Binary int32 contractions preserve int32 wrap; CPU FP16 transposed contractions avoid NaN."""
    # P1-4: int32 dot, mul_sum, matmul, and tensordot preserve int32 dtype & 32-bit wrap
    v = torch.tensor([40000, 40000], dtype=torch.int32)
    d_out = torch.einsum("i,i->", v, v)
    assert d_out.dtype == torch.int32 and int(d_out.item()) == -1094967296

    m = torch.tensor([[40000, 40000], [1, 2]], dtype=torch.int32)
    ms_out = torch.einsum("ij,ij->i", m, m)
    assert ms_out.dtype == torch.int32
    np.testing.assert_array_equal(ms_out.numpy(), np.array([-1094967296, 5], dtype=np.int32))

    mm_out = torch.einsum("ij,kj->ik", m, m)
    assert mm_out.dtype == torch.int32 and int(mm_out[0, 0].item()) == -1094967296

    td_out = torch.tensordot(m, m.transpose(0, 1), dims=1)
    assert td_out.dtype == torch.int32 and int(td_out[0, 0].item()) == -1094967296

    # Unary integer reduction still promotes to int64 (PyTorch semantics)
    u_out = torch.einsum("i->", v)
    assert u_out.dtype == torch.int64 and int(u_out.item()) == 80000

    # P1-5: CPU FP16 transposed contractions must accumulate in FP32 and return 0 (not NaN)
    a16 = torch.tensor([[512.0, 512.0]], device="cpu", dtype=torch.float16)
    b16 = torch.tensor([[512.0, -512.0]], device="cpu", dtype=torch.float16)
    for name, res in (
        ("einsum_nt", torch.einsum("ij,kj->ik", a16, b16)),
        ("tensordot_nt", torch.tensordot(a16, b16, dims=([-1], [-1]))),
        ("inner_nt", torch.inner(a16, b16)),
    ):
        assert res.dtype == torch.float16, name
        val = float(res.float().item())
        assert np.isfinite(val) and abs(val) < 1e-3, f"{name}: got {val}"


def test_factory_delegate_cache_observes_partial_setstate():
    """P2-2: _cuda_like_delegate_matches must invalidate when functools.partial is mutated via __setstate__."""
    import functools
    from jittor.compat.torch.installers import factories

    orig = factories._make_like_partial("zeros_like") if hasattr(factories, "_make_like_partial") else None
    p = functools.partial(factories._like_constructor, "zeros_like") if hasattr(factories, "_like_constructor") else None
    if p is None:
        # Use a real installed state's partial copy if helper name differs
        if factories._EMPTY_FAST_TARGET is not None:
            st = factories._EMPTY_FAST_TARGET[3]
            stock_impl = st.get("factory_implementations", {}).get("zeros_like")
            if isinstance(stock_impl, functools.partial):
                p = functools.partial(stock_impl.func, *stock_impl.args, **(stock_impl.keywords or {}))
    if p is not None:
        fake_state = {"factory_implementations": {"zeros_like": p}}
        assert factories._cuda_like_delegate_matches("zeros_like", fake_state) is True
        p.__setstate__((lambda *a, **kw: None, ("mutated",), {}, None))
        assert factories._cuda_like_delegate_matches("zeros_like", fake_state) is False


def test_einsum_torch_dispatch_identity_numerical_grads_and_nograd_scatter():
    """P2-1 & P2-3: Verify forwarding __torch_dispatch__ ATen schema, weighted numerical gradients, and no_grad scatter."""
    # 1. Forwarding __torch_dispatch__ subclass expecting ATen schema (equation, tensors_list)
    seen = []

    class ForwardingSub(torch.nn.Parameter):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            eq, tensors = args
            assert isinstance(eq, str) and isinstance(tensors, list) and len(tensors) == 2
            seen.append((func, eq, len(tensors)))
            return torch.einsum(eq, *[t.data if isinstance(t, ForwardingSub) else t for t in tensors])

    sub = ForwardingSub(torch.ones((2, 2), dtype=torch.float32), requires_grad=False)
    out_var = torch.einsum("ij,jk->ik", sub, sub)
    out_lst = torch.einsum("ij,jk->ik", [sub, sub])
    assert len(seen) == 2 and seen[0][0] is torch.ops.aten.einsum.default and seen[1][0] is torch.ops.aten.einsum.default
    np.testing.assert_allclose(out_var.numpy(), np.full((2, 2), 2.0, dtype=np.float32))
    np.testing.assert_allclose(out_lst.numpy(), np.full((2, 2), 2.0, dtype=np.float32))

    # 2. Weighted upstream numerical gradient verification across einsum, tensordot, and inner
    rng = np.random.default_rng(2026)

    # 2a. Transposed einsum ij,kj->ik
    a_np = rng.standard_normal((2, 3)).astype(np.float32)
    b_np = rng.standard_normal((4, 3)).astype(np.float32)
    w_np = rng.standard_normal((2, 4)).astype(np.float32)
    a = torch.tensor(a_np, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(b_np, dtype=torch.float32, requires_grad=True)
    (torch.einsum("ij,kj->ik", a, b) * torch.tensor(w_np)).sum().backward()
    np.testing.assert_allclose(a.grad.numpy(), np.einsum("ik,kj->ij", w_np, b_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(b.grad.numpy(), np.einsum("ik,ij->kj", w_np, a_np), rtol=1e-4, atol=1e-4)

    # 2b. Permuted general einsum contraction bqd,bkd->bhqk style (ijm,knm->jkn)
    p_np = rng.standard_normal((2, 3, 4)).astype(np.float32)
    q_np = rng.standard_normal((5, 2, 4)).astype(np.float32)
    wp_np = rng.standard_normal((3, 5, 2)).astype(np.float32)
    p = torch.tensor(p_np, dtype=torch.float32, requires_grad=True)
    q = torch.tensor(q_np, dtype=torch.float32, requires_grad=True)
    (torch.einsum("ijm,kim->jki", p, q) * torch.tensor(wp_np)).sum().backward()
    np.testing.assert_allclose(p.grad.numpy(), np.einsum("jki,kim->ijm", wp_np, q_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(q.grad.numpy(), np.einsum("jki,ijm->kim", wp_np, p_np), rtol=1e-4, atol=1e-4)

    # 2c. Multi-axis tensordot (dims=2) and negative-axis tensordot (dims=([-1], [-1]))
    t1_np = rng.standard_normal((2, 3, 4)).astype(np.float32)
    t2_np = rng.standard_normal((3, 4, 5)).astype(np.float32)
    wt_np = rng.standard_normal((2, 5)).astype(np.float32)
    t1 = torch.tensor(t1_np, dtype=torch.float32, requires_grad=True)
    t2 = torch.tensor(t2_np, dtype=torch.float32, requires_grad=True)
    (torch.tensordot(t1, t2, dims=2) * torch.tensor(wt_np)).sum().backward()
    np.testing.assert_allclose(t1.grad.numpy(), np.einsum("im,jkm->ijk", wt_np, t2_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(t2.grad.numpy(), np.einsum("im,ijk->jkm", wt_np, t1_np), rtol=1e-4, atol=1e-4)

    n1_np = rng.standard_normal((2, 3, 4)).astype(np.float32)
    n2_np = rng.standard_normal((5, 4)).astype(np.float32)
    wn_np = rng.standard_normal((2, 3, 5)).astype(np.float32)
    n1 = torch.tensor(n1_np, dtype=torch.float32, requires_grad=True)
    n2 = torch.tensor(n2_np, dtype=torch.float32, requires_grad=True)
    (torch.tensordot(n1, n2, dims=([-1], [-1])) * torch.tensor(wn_np)).sum().backward()
    np.testing.assert_allclose(n1.grad.numpy(), np.einsum("ijk,kl->ijl", wn_np, n2_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(n2.grad.numpy(), np.einsum("ijk,ijl->kl", wn_np, n1_np), rtol=1e-4, atol=1e-4)

    # 2d. Higher-rank inner
    h1 = torch.tensor(n1_np, dtype=torch.float32, requires_grad=True)
    h2 = torch.tensor(n2_np, dtype=torch.float32, requires_grad=True)
    (torch.inner(h1, h2) * torch.tensor(wn_np)).sum().backward()
    np.testing.assert_allclose(h1.grad.numpy(), np.einsum("ijk,kl->ijl", wn_np, n2_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(h2.grad.numpy(), np.einsum("ijk,ijl->kl", wn_np, n1_np), rtol=1e-4, atol=1e-4)

    # 3. Elementwise scatter_ verification under torch.no_grad() (exercising accelerated path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        dst = torch.zeros((3, 4), device=dev, dtype=torch.float32)
        idx = torch.tensor([[1, 3], [0, 2], [2, 1]], device=dev, dtype=torch.int64)
        src = torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]], device=dev, dtype=torch.float32)
        dst.scatter_(1, idx, src)
        expected = np.array([
            [0.0, 5.0, 0.0, 6.0],
            [7.0, 0.0, 8.0, 0.0],
            [0.0, 10.0, 9.0, 0.0],
        ], dtype=np.float32)
        np.testing.assert_allclose(dst.cpu().numpy(), expected, rtol=0.0, atol=0.0)
    jt.sync_all(True)
    jt.gc()


def test_fallback_int32_out_and_cpu_fp16_batched_out_parity():
    """P1-1 & P1-2: Consistent int32 wrap and CPU FP16 widening across fallbacks, ellipses, sublists, and out=."""
    # P1-1: int32 wrap on tensordot with/without out=, ellipsis einsum, and sublist einsum
    a32 = torch.tensor([[40000, 40000]], dtype=torch.int32)
    r_td = torch.tensordot(a32, a32, dims=([-1], [-1]))
    assert r_td.dtype == torch.int32 and int(r_td.item()) == -1094967296

    out_i32 = torch.empty_like(r_td)
    ret_i32 = torch.tensordot(a32, a32, dims=([-1], [-1]), out=out_i32)
    assert ret_i32 is out_i32 and int(out_i32.item()) == -1094967296

    out_i64 = torch.empty(r_td.shape, dtype=torch.int64)
    with pytest.raises(RuntimeError):
        torch.tensordot(a32, a32, dims=([-1], [-1]), out=out_i64)

    r_ell = torch.einsum("...ij,...kj->...ik", a32, a32)
    assert r_ell.dtype == torch.int32 and int(r_ell.item()) == -1094967296
    r_sub = torch.einsum(a32, [0, 1], a32, [2, 1], [0, 2])
    assert r_sub.dtype == torch.int32 and int(r_sub.item()) == -1094967296

    # Independent & broadcast int32 reductions must preserve PyTorch's int64 promotion (not narrow to int32)
    v32 = torch.tensor([40000, 40000], dtype=torch.int32)
    r_indep = torch.einsum("i,j->", v32, v32)
    assert r_indep.dtype == torch.int64 and int(r_indep.item()) == 6400000000
    r_bcast = torch.einsum("i,i->", v32, v32[:1])
    assert r_bcast.dtype == torch.int64 and int(r_bcast.item()) == 3200000000

    # P1-2: CPU FP16 cancellation (0, not NaN) across batched/ellipsis einsum, tensordot(out=), and inner(out=)
    a16 = torch.tensor([[512.0, 512.0]], device="cpu", dtype=torch.float16)
    b16 = torch.tensor([[512.0, -512.0]], device="cpu", dtype=torch.float16)
    ba16 = a16.unsqueeze(0)
    bb16 = b16.unsqueeze(0)

    out_td16 = torch.empty((1, 1), device="cpu", dtype=torch.float16)
    out_in16 = torch.empty((1, 1, 1, 1), device="cpu", dtype=torch.float16)
    for name, res in (
        ("batched_einsum", torch.einsum("bij,bkj->bik", ba16, bb16)),
        ("ellipsis_einsum", torch.einsum("...ij,...kj->...ik", ba16, bb16)),
        ("sublist_einsum", torch.einsum(ba16, [0, 1, 2], bb16, [0, 3, 2], [0, 1, 3])),
        ("tensordot_out", torch.tensordot(a16, b16, dims=([-1], [-1]), out=out_td16)),
        ("inner_3d", torch.inner(ba16, bb16)),
        ("inner_3d_out", torch.inner(ba16, bb16, out=out_in16)),
    ):
        assert res.dtype == torch.float16, name
        val = float(res.float().reshape(()).item())
        assert np.isfinite(val) and abs(val) < 1e-3, f"{name}: got {val}"
    assert out_td16.dtype == torch.float16 and abs(float(out_td16.float().item())) < 1e-3
    assert out_in16.dtype == torch.float16 and abs(float(out_in16.float().reshape(()).item())) < 1e-3


def test_einsum_interleaved_sublist_forwarding_torch_dispatch():
    """P1-2 & P2-1: Interleaved sublist einsum uses canonical 0..25->A..Z, 26..51->a..z mapping and validates range."""
    seen = []

    class SublistForwardSub(torch.nn.Parameter):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            eq, tensors = args
            assert isinstance(eq, str) and isinstance(tensors, list)
            seen.append((func, eq, len(tensors)))
            return torch.einsum(eq, *[t.data if isinstance(t, SublistForwardSub) else t for t in tensors])

    sub = SublistForwardSub(torch.ones((2, 2), dtype=torch.float32), requires_grad=False)
    out = torch.einsum(sub, [0, 1], sub, [1, 2], [0, 2])
    assert seen[-1] == (torch.ops.aten.einsum.default, "AB,BC->AC", 2)
    np.testing.assert_allclose(out.numpy(), np.full((2, 2), 2.0, dtype=np.float32))

    # Implicit output ordering must sort by numeric label (0='A' before 26='a' -> transpose (2,3) to (3,2))
    sub_rect = SublistForwardSub(torch.arange(6, dtype=torch.float32).reshape(2, 3), requires_grad=False)
    out_imp = torch.einsum(sub_rect, [26, 0])
    assert seen[-1] == (torch.ops.aten.einsum.default, "aA", 1)
    assert tuple(out_imp.shape) == (3, 2)
    np.testing.assert_allclose(out_imp.numpy(), np.arange(6, dtype=np.float32).reshape(2, 3).T)

    # Out-of-range subscript 52 must raise RuntimeError rather than silently aliasing a valid letter
    with pytest.raises(RuntimeError):
        torch.einsum(sub_rect, [52, 0])



def test_tensordot_sequence_dims_fast_path_and_edge_cases():
    """Verify contiguous sequence dims (e.g. OpInfo dims=([1, 2], [0, 1])) take fast path and match references."""
    from jittor.compat.torch.installers.numerical import linalg as _linalg

    rng = np.random.default_rng(2026)
    a_np = rng.standard_normal((4, 8, 6)).astype(np.float32)
    b_np = rng.standard_normal((8, 6, 5)).astype(np.float32)
    ref_lead = np.tensordot(a_np, b_np, axes=([1, 2], [0, 1]))

    b_trail_np = rng.standard_normal((5, 8, 6)).astype(np.float32)
    ref_trail = np.tensordot(a_np, b_trail_np, axes=([1, 2], [1, 2]))

    # Reversed axis order on asymmetric shape must NOT take the ordered contiguous fast path
    b_rev_np = rng.standard_normal((6, 8, 5)).astype(np.float32)
    ref_rev = np.tensordot(a_np, b_rev_np, axes=([2, 1], [0, 1]))

    for dev in _DEVICES:
        for dt, atol in ((torch.float32, 1e-4), (torch.bfloat16, 1.5e-1), (torch.float16, 5e-2)):
            a = torch.tensor(a_np, dtype=dt, device=dev)
            b = torch.tensor(b_np, dtype=dt, device=dev)
            bt = torch.tensor(b_trail_np, dtype=dt, device=dev)
            br = torch.tensor(b_rev_np, dtype=dt, device=dev)

            # Instrument fallback to prove ordered leading/trailing sequence dims bypass it
            # while reversed asymmetric axes still reach it.
            fb_calls = []
            orig_fb = _linalg._TENSORDOT_FALLBACK[0]
            real_fn = orig_fb if orig_fb is not None else jt.tensordot

            def _spy_fb(*args, **kwargs):
                fb_calls.append(kwargs.get("dims"))
                return real_fn(*args, **kwargs)

            _linalg._TENSORDOT_FALLBACK[0] = _spy_fb
            try:
                # Trailing-a / leading-b (positive and negative axes, list and tuple)
                out1 = torch.tensordot(a, b, dims=([1, 2], [0, 1]))
                out2 = torch.tensordot(a, b, dims=((-2, -1), (0, 1)))
                out3 = torch.tensordot(a, b, dims=([1, 2], [-3, -2]))
                out_int = torch.tensordot(a, b, dims=2)
                # Multi-axis trailing-a / trailing-b
                out_tr1 = torch.tensordot(a, bt, dims=([1, 2], [1, 2]))
                out_tr2 = torch.tensordot(a, bt, dims=((-2, -1), (-2, -1)))
                assert fb_calls == [], f"Ordered sequence dims unexpectedly hit fallback on {dev}/{dt}: {fb_calls}"

                # Reversed axes on asymmetric shapes must reach fallback and match numpy
                out_rev = torch.tensordot(a, br, dims=([2, 1], [0, 1]))
                assert len(fb_calls) == 1, f"Reversed sequence dims should hit fallback on {dev}/{dt}"
            finally:
                _linalg._TENSORDOT_FALLBACK[0] = orig_fb

            assert out1.dtype == dt and tuple(out1.shape) == (4, 5)
            assert np.allclose(out1.float().cpu().numpy(), ref_lead, atol=atol, rtol=1e-2)
            assert np.allclose(out2.float().cpu().numpy(), out1.float().cpu().numpy(), atol=0.0)
            assert np.allclose(out3.float().cpu().numpy(), out1.float().cpu().numpy(), atol=0.0)
            assert np.allclose(out_int.float().cpu().numpy(), out1.float().cpu().numpy(), atol=0.0)

            assert out_tr1.dtype == dt and tuple(out_tr1.shape) == (4, 5)
            assert np.allclose(out_tr1.float().cpu().numpy(), ref_trail, atol=atol, rtol=1e-2)
            assert np.allclose(out_tr2.float().cpu().numpy(), out_tr1.float().cpu().numpy(), atol=0.0)

            assert out_rev.dtype == dt and tuple(out_rev.shape) == (4, 5)
            assert np.allclose(out_rev.float().cpu().numpy(), ref_rev, atol=atol, rtol=1e-2)

        # Autograd on dims=([1, 2], [0, 1])
        a_g = torch.tensor(a_np, dtype=torch.float32, device=dev, requires_grad=True)
        b_g = torch.tensor(b_np, dtype=torch.float32, device=dev, requires_grad=True)
        loss = torch.tensordot(a_g, b_g, dims=([1, 2], [0, 1])).sum()
        loss.backward()
        expected_da = np.broadcast_to(b_np.sum(axis=2)[None, :, :], a_np.shape)
        expected_db = np.broadcast_to(a_np.sum(axis=0)[:, :, None], b_np.shape)
        assert np.allclose(a_g.grad.cpu().numpy(), expected_da, atol=1e-4)
        assert np.allclose(b_g.grad.cpu().numpy(), expected_db, atol=1e-4)

        # Non-contiguous transposed inputs on dims=([1, 2], [0, 1])
        a_nc = torch.tensor(np.swapaxes(a_np, 0, 1), dtype=torch.float32, device=dev).transpose(0, 1)
        b_nc = torch.tensor(np.swapaxes(b_np, 1, 2), dtype=torch.float32, device=dev).transpose(1, 2)
        out_nc = torch.tensordot(a_nc, b_nc, dims=([1, 2], [0, 1]))
        assert np.allclose(out_nc.cpu().numpy(), ref_lead, atol=1e-4)

        # 1D dot via sequence dims ([0], [0]) and int dims=1
        v1 = torch.tensor(rng.standard_normal((16,)).astype(np.float32), device=dev)
        v2 = torch.tensor(rng.standard_normal((16,)).astype(np.float32), device=dev)
        ref_dot = float(np.dot(v1.cpu().numpy(), v2.cpu().numpy()))
        assert np.allclose(float(torch.tensordot(v1, v2, dims=([0], [0])).cpu().item()), ref_dot, atol=1e-4)
        assert np.allclose(float(torch.tensordot(v1, v2, dims=1).cpu().item()), ref_dot, atol=1e-4)

        # int32 dtype preservation on sequence dims
        ai = torch.tensor(rng.integers(-5, 6, size=(3, 4, 5), dtype=np.int32), dtype=torch.int32, device=dev)
        bi = torch.tensor(rng.integers(-5, 6, size=(4, 5, 2), dtype=np.int32), dtype=torch.int32, device=dev)
        out_i32 = torch.tensordot(ai, bi, dims=([1, 2], [0, 1]))
        assert out_i32.dtype == torch.int32
        assert np.array_equal(
            out_i32.cpu().numpy(),
            np.tensordot(ai.cpu().numpy(), bi.cpu().numpy(), axes=([1, 2], [0, 1])).astype(np.int32),
        )

    # Dedicated CPU float16 widening parity
    a_cpu16 = torch.tensor(a_np, dtype=torch.float16, device="cpu")
    b_cpu16 = torch.tensor(b_np, dtype=torch.float16, device="cpu")
    out_cpu16 = torch.tensordot(a_cpu16, b_cpu16, dims=([1, 2], [0, 1]))
    assert out_cpu16.dtype == torch.float16 and out_cpu16.device.type == "cpu"
    assert np.allclose(out_cpu16.float().numpy(), ref_lead, atol=5e-2, rtol=1e-2)
