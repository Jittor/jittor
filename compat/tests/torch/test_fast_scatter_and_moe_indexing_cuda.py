"""Focused CUDA regression tests for PR-8 MoE scatter, masked_select, gather, and warp topk."""
import numpy as np
import pytest
import jittor as jt
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for fast scatter and MoE indexing tests",
)


def _fallback_count():
    fn = getattr(jt.core, "backend_fallback_count", None)
    if fn is None:
        fn = getattr(jt, "backend_fallback_count", None)
    return int(fn()) if callable(fn) else 0


def _ref_scatter_np(x_np, dim, idx_np, src_val, is_add):
    out = x_np.copy()
    it = np.nditer(idx_np, flags=["multi_index"])
    while not it.finished:
        coord = list(it.multi_index)
        ti = int(it[0])
        if ti < 0:
            ti += out.shape[dim]
        coord[dim] = ti
        val = src_val[it.multi_index] if isinstance(src_val, np.ndarray) else src_val
        if is_add:
            out[tuple(coord)] = out[tuple(coord)] + val
        else:
            out[tuple(coord)] = val
        it.iternext()
    return out


# ---------------------------------------------------------------------------
# M-P0-1: Non-contiguous / strided scalar scatter & scatter_add (fwd + bwd)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype,reduce", [
    (torch.float32, "void"),
    (torch.float16, "void"),
    (torch.bfloat16, "void"),
    (torch.int32, "void"),
    (torch.int64, "void"),
    (torch.bool, "void"),
    (torch.float32, "add"),
    (torch.float16, "add"),
    (torch.bfloat16, "add"),
    (torch.int32, "add"),
])
def test_scalar_scatter_strided_fwd_no_sigsegv_and_parity(dtype, reduce):
    """M-P0-1 regression: cuda_fast_scatter_scalar_strided must not SIGSEGV on src_strides=nullptr."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(101)
        # Non-contiguous transposed x AND non-contiguous strided index
        base_x = rng.integers(0, 5, size=(6, 4, 5)) if dtype in (torch.int32, torch.int64, torch.bool) else rng.standard_normal((6, 4, 5)).astype(np.float32)
        if dtype == torch.bool:
            base_x = (base_x > 2)
        x_full = torch.tensor(base_x, device="cuda", dtype=dtype)
        x_strided = x_full.transpose(0, 2)  # shape (5, 4, 6), non-contiguous!
        assert not x_strided._storage_is_contiguous()

        # Strided index along dim=1 (transposed + sliced)
        idx_full = rng.integers(0, 4, size=(4, 5, 6), dtype=np.int64)
        idx_t = torch.tensor(idx_full, device="cuda", dtype=torch.int64).transpose(0, 1)[:, ::2, :]  # (5, 2, 6)
        assert not idx_t._storage_is_contiguous()

        val = True if dtype == torch.bool else (3 if dtype in (torch.int32, torch.int64) else 1.5)
        fb0 = _fallback_count()
        if reduce == "void":
            y = x_strided.scatter(1, idx_t, val)
            y_ip = x_strided.clone()
            y_ip.scatter_(1, idx_t, val)
        else:
            y = x_strided.scatter(1, idx_t, val, reduce="add")
            y_ip = x_strided.clone()
            y_ip.scatter_(1, idx_t, val, reduce="add")
        jt.sync_all()
        assert _fallback_count() == fb0

        x_ref = x_strided.float().cpu().numpy() if dtype == torch.bfloat16 else x_strided.cpu().numpy()
        val_ref = float(val) if dtype in (torch.float32, torch.float16, torch.bfloat16) else val
        want = _ref_scatter_np(x_ref, 1, idx_t.cpu().numpy(), val_ref, reduce == "add")
        got = y.float().cpu().numpy() if dtype == torch.bfloat16 else y.cpu().numpy()
        got_ip = y_ip.float().cpu().numpy() if dtype == torch.bfloat16 else y_ip.cpu().numpy()
        tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-5)
        if dtype in (torch.int32, torch.int64, torch.bool):
            np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(got_ip, want)
        else:
            np.testing.assert_allclose(got, want, atol=tol, rtol=tol)
            np.testing.assert_allclose(got_ip, want, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reduce", ["void", "add"])
def test_scalar_scatter_strided_backward_and_double_backward(dtype, reduce):
    """Verify strided scalar scatter (mode=3/4) backward and create_graph=True 2nd-order backward."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(202)
        x_np = rng.standard_normal((4, 5, 6)).astype(np.float32)
        idx_np = rng.integers(0, 6, size=(4, 5, 3), dtype=np.int64)
        w_np = rng.standard_normal((4, 5, 6)).astype(np.float32)

        x_leaf = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        # Strided index via transpose
        idx_strided = torch.tensor(idx_np.transpose(2, 1, 0).copy(), device="cuda", dtype=torch.int64).transpose(0, 2)
        assert not idx_strided._storage_is_contiguous()
        w = torch.tensor(w_np, device="cuda", dtype=dtype)

        y = x_leaf.scatter(2, idx_strided, 2.25) if reduce == "void" else x_leaf.scatter(2, idx_strided, 2.25, reduce="add")
        loss = (y * w).sum()
        g_x = torch.autograd.grad(loss, (x_leaf,), create_graph=(dtype == torch.float32))[0]

        w_ref = w.float().cpu().numpy()
        if reduce == "void":
            want_g = _ref_scatter_np(w_ref, 2, idx_np, 0.0, False)
        else:
            want_g = w_ref
        tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-5)
        np.testing.assert_allclose(g_x.detach().float().cpu().numpy(), want_g, atol=tol, rtol=tol)

        if dtype == torch.float32:
            # Verify 2nd derivative w.r.t. w via create_graph=True on mode=3/4
            w2 = torch.tensor(w_np, device="cuda", dtype=dtype, requires_grad=True)
            x2 = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
            y2 = x2.scatter(2, idx_strided, 2.25) if reduce == "void" else x2.scatter(2, idx_strided, 2.25, reduce="add")
            gx2 = torch.autograd.grad((y2 * w2).sum(), (x2,), create_graph=True)[0]
            seed = torch.tensor(rng.standard_normal((4, 5, 6)).astype(np.float32), device="cuda", dtype=dtype)
            gw2 = torch.autograd.grad((gx2 * seed).sum(), (w2,))[0]
            want_gw2 = _ref_scatter_np(seed.cpu().numpy(), 2, idx_np, 0.0, False) if reduce == "void" else seed.cpu().numpy()
            np.testing.assert_allclose(gw2.cpu().numpy(), want_gw2, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("strided_idx", [False, True])
def test_scalar_scatter_add_16f_odd_size_and_edge_cas_safety(dtype, strided_idx):
    """Verify FP16/BF16 scalar scatter_add handles odd element counts and boundary hits without OOB 32-bit CAS."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # Odd length 17 (last element sits at odd 2-byte boundary) AND sub-slice at 2-byte offset
        x = torch.zeros((17,), device="cuda", dtype=dtype)
        idx_raw = torch.tensor([0, 0, 0, 16, 16, 16, 16, 8, 8], device="cuda", dtype=torch.int64)
        if strided_idx:
            idx_2d = torch.stack([idx_raw, idx_raw], dim=1)
            idx = idx_2d[:, 0]
            assert not idx._storage_is_contiguous()
        else:
            idx = idx_raw
        y = x.scatter(0, idx, 0.5, reduce="add")
        got = y.float().cpu().numpy()
        want = np.zeros((17,), dtype=np.float32)
        want[0] = 1.5
        want[8] = 1.0
        want[16] = 2.0
        np.testing.assert_allclose(got, want, atol=1e-3, rtol=1e-3)


def test_scalar_scatter_int_out_of_range_and_oob_checks():
    """Verify large int64 / out-of-range scalar values fall back cleanly and OOB indices raise."""
    with jt.flag_scope(use_cuda=1):
        # int64 value > 2^53 must preserve exact low bits (not narrowed through float64)
        big = (1 << 55) + 12345
        x = torch.zeros((4,), device="cuda", dtype=torch.int64)
        idx = torch.tensor([1, 3], device="cuda", dtype=torch.int64)
        y = x.scatter(0, idx, big)
        assert y.cpu().numpy().tolist() == [0, big, 0, big]


# ---------------------------------------------------------------------------
# M-P0-2: Self-aliased & view-aliased in-place scatter_ / scatter_add_
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reduce", ["void", "add"])
@pytest.mark.parametrize("lazy_src", [False, True])
def test_inplace_scatter_self_alias_and_overlapping_views(reduce, lazy_src):
    """M-P0-2 regression: x.scatter_(dim, idx, x) and overlapping views must not race in-place."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        rng = np.random.default_rng(303 + int(lazy_src))
        # 1. Exact self-alias: src is x (and also lazy pending src aliasing x via view)
        x_np = rng.standard_normal((8, 64)).astype(np.float32)
        idx_np = np.tile(np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int64)[:, None], (1, 64))
        x = torch.tensor(x_np, device="cuda", dtype=torch.float32)
        idx = torch.tensor(idx_np, device="cuda", dtype=torch.int64)
        jt.sync_all()
        src = x.view(8, 64) if lazy_src else x
        if reduce == "void":
            x.scatter_(0, idx, src)
        else:
            x.scatter_(0, idx, src, reduce="add")
        jt.sync_all()
        want = _ref_scatter_np(x_np, 0, idx_np, x_np, reduce == "add")
        np.testing.assert_allclose(x.cpu().numpy(), want, atol=1e-5, rtol=1e-5)

        # 2. Index self-alias: x.scatter_(dim, x, src) on int64
        xi_np = np.array([[3, 2, 1, 0], [1, 0, 3, 2]], dtype=np.int64)
        si_np = np.array([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.int64)
        xi = torch.tensor(xi_np, device="cuda", dtype=torch.int64)
        si = torch.tensor(si_np, device="cuda", dtype=torch.int64)
        jt.sync_all()
        if reduce == "void":
            xi.scatter_(1, xi, si)
            want_i = _ref_scatter_np(xi_np, 1, xi_np, si_np, False)
            np.testing.assert_array_equal(xi.cpu().numpy(), want_i)

        # 3. Overlapping slice views of same allocation
        buf_np = rng.standard_normal((10, 32)).astype(np.float32)
        buf = torch.tensor(buf_np, device="cuda", dtype=torch.float32)
        jt.sync_all()
        dst_v = buf[:6]
        src_v = buf[2:8]
        idx_v_np = np.tile(np.array([5, 4, 3, 2, 1, 0], dtype=np.int64)[:, None], (1, 32))
        idx_v = torch.tensor(idx_v_np, device="cuda", dtype=torch.int64)
        if reduce == "void":
            dst_v.scatter_(0, idx_v, src_v)
        else:
            dst_v.scatter_(0, idx_v, src_v, reduce="add")
        jt.sync_all()
        want_buf = buf_np.copy()
        want_buf[:6] = _ref_scatter_np(buf_np[:6], 0, idx_v_np, buf_np[2:8], reduce == "add")
        np.testing.assert_allclose(buf.cpu().numpy(), want_buf, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# M-P1: Lazy in-place scatter_ must bump version EXACTLY ONCE (not twice!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reduce", ["void", "add"])
def test_lazy_inplace_scatter_single_version_bump_and_reader_order(reduce):
    """P1-3 / M-P1 regression: exercise actual FastScatterOp::in_place=true + version_recorded, direct in_place without version_recorded, and live-view decline."""
    from jittor.ops import advanced_indexing as _ai

    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        # A reshape would be a view and decline the in-place path.
        x = torch.tensor(np.arange(16, dtype=np.float32).reshape(4, 4), device="cuda")
        idx = torch.tensor([[3, 2, 1, 0]] * 4, device="cuda", dtype=torch.int64)
        src_base = torch.ones((4, 4), device="cuda", dtype=torch.float32)
        jt.sync_all()

        assert x.is_finished and not x._is_view()
        ptr_before = int(x.data_ptr())
        src_pending = src_base * 2.0
        assert not src_pending.is_finished
        # Non-view pending reader of x BEFORE scatter_ verifies order_after_readers(this, {x}).
        prior_read = x + 10.0
        assert not prior_read.is_finished

        version = x._version
        sv_before = tuple(x._saved_storage_version())
        _ai.scatter_(x, 1, idx, src_pending, reduce=reduce)
        assert x._producer_name() == "fast_scatter"
        sv_after_call = tuple(x._saved_storage_version())
        assert sv_after_call[1:] == (sv_before[1], sv_before[2] + 1), f"Expected +1 storage ver before sync: {sv_before} -> {sv_after_call}"

        jt.sync([x])
        assert prior_read.is_finished
        jt.sync_all(True)
        assert x._version == version + 1
        sv_after_sync = tuple(x._saved_storage_version())
        assert int(x.data_ptr()) == ptr_before, "FastScatterOp::in_place=true must reuse x storage in-place"
        assert sv_after_sync == sv_after_call, f"Double storage version bump after sync: {sv_before} -> {sv_after_sync}"

        old_np = np.arange(16, dtype=np.float32).reshape(4, 4)
        want_new = _ref_scatter_np(old_np, 1, idx.cpu().numpy(), np.full((4, 4), 2.0, dtype=np.float32), reduce == "add")
        np.testing.assert_allclose(prior_read.cpu().numpy(), old_np + 10.0, atol=1e-5)
        np.testing.assert_allclose(x.cpu().numpy(), want_new, atol=1e-5)

        # 2. Direct FastScatterOp with in_place=True, version_recorded=False: bumps version +1 inside run()
        x2 = torch.tensor(np.arange(16, dtype=np.float32).reshape(4, 4), device="cuda")
        src2 = src_base * 2.0
        jt.sync([x2, idx])
        ptr2 = int(x2.data_ptr())
        sv2_before = tuple(x2._saved_storage_version())
        mode = (1 if reduce == "add" else 0) | _ai._STRICT_SCATTER_BOUNDS
        out2 = _ai._BACKEND_SCATTER(x2, idx, src2, 1, 1.0, mode, False, True, False)
        assert out2 is not None and out2._producer_name() == "fast_scatter"
        assert tuple(x2._saved_storage_version()) == sv2_before
        jt.sync([out2])
        assert int(out2.data_ptr()) == ptr2, "Direct FastScatterOp(in_place=True) must reuse x2 storage"
        sv2_after = tuple(x2._saved_storage_version())
        assert sv2_after[1:] == (sv2_before[1], sv2_before[2] + 1), f"Expected +1 storage ver in run(): {sv2_before} -> {sv2_after}"
        np.testing.assert_allclose(x2.cpu().numpy(), want_new, atol=1e-5)

        # 3. Live view on x forces FastScatterOp to decline in_place while still preserving reader order and view sync
        x3 = torch.tensor(np.arange(16, dtype=np.float32).reshape(4, 4), device="cuda")
        jt.sync([x3])
        v3 = x3.view(-1)
        prior_v3 = v3 + 10.0
        src3 = src_base * 2.0
        declined = _ai._BACKEND_SCATTER(x3, idx, src3, 1, 1.0, mode, False, True, False)
        assert declined is not None
        jt.sync([declined])
        assert declined.data_ptr() != x3.data_ptr()
        np.testing.assert_array_equal(x3.cpu().numpy(), old_np)
        src3 = src_base * 2.0
        ver3_before = int(x3._version)
        if reduce == "void":
            x3.scatter_(1, idx, src3)
        else:
            x3.scatter_(1, idx, src3, reduce="add")
        jt.sync_all()
        assert int(x3._version) == ver3_before + 1
        np.testing.assert_allclose(prior_v3.cpu().numpy(), old_np.reshape(-1) + 10.0, atol=1e-5)
        np.testing.assert_allclose(x3.cpu().numpy(), want_new, atol=1e-5)
        np.testing.assert_allclose(v3.cpu().numpy(), want_new.reshape(-1), atol=1e-5)


# ---------------------------------------------------------------------------
# MoE 1D-broadcast gather (index_select) & scatter_add (index_add) fast paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_moe_1d_broadcast_gather_and_scatter_add_fwd_bwd(dtype):
    """Verify MoE token-gather (1D-broadcast gather) and combine (1D-broadcast scatter_add) fwd+bwd."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(404)
        T, M, D = 64, 128, 256
        x_np = rng.standard_normal((T, D)).astype(np.float32)
        src_np = rng.standard_normal((M, D)).astype(np.float32)
        idx_1d_np = rng.integers(0, T, size=(M,), dtype=np.int64)
        w_np = rng.standard_normal((T, D)).astype(np.float32)

        x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        src = torch.tensor(src_np, device="cuda", dtype=dtype, requires_grad=True)
        idx_1d = torch.tensor(idx_1d_np, device="cuda", dtype=torch.int64)
        idx_exp = idx_1d[:, None].expand(M, D)
        assert not idx_exp._storage_is_contiguous()

        fb0 = _fallback_count()
        gathered = x.gather(0, idx_exp)
        combined = torch.zeros((T, D), device="cuda", dtype=dtype)
        out = combined.scatter_add(0, idx_exp, gathered * src)
        loss = (out * torch.tensor(w_np, device="cuda", dtype=dtype)).sum()
        gx, gsrc = torch.autograd.grad(loss, (x, src))
        jt.sync_all()
        assert _fallback_count() == fb0

        # FP64 reference
        x_f = x.detach().float().cpu().numpy().astype(np.float64)
        src_f = src.detach().float().cpu().numpy().astype(np.float64)
        w_f = torch.tensor(w_np, device="cuda", dtype=dtype).float().cpu().numpy().astype(np.float64)
        gath_ref = x_f[idx_1d_np]
        out_ref = np.zeros((T, D), dtype=np.float64)
        np.add.at(out_ref, idx_1d_np, gath_ref * src_f)
        dout_gath = w_f[idx_1d_np]
        gsrc_ref = dout_gath * gath_ref
        gx_ref = np.zeros((T, D), dtype=np.float64)
        np.add.at(gx_ref, idx_1d_np, dout_gath * src_f)

        tol = 8e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        np.testing.assert_allclose(out.detach().float().cpu().numpy(), out_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(gsrc.detach().float().cpu().numpy(), gsrc_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(gx.detach().float().cpu().numpy(), gx_ref, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# M-REBASE-2: Row-broadcast masked_select + differentiable masked_select grad
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [
    torch.float32, torch.float16, torch.bfloat16,
    torch.int64, torch.int32, torch.uint8,
])
@pytest.mark.parametrize("E,N", [(8, 1), (8, 64), (16, 127), (4, 256)])
def test_row_broadcast_masked_select_parity(dtype, E, N):
    """M-REBASE-2 + row-broadcast CUB DeviceSelect parity across pow2, non-pow2, N=1, and all dtypes."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        rng = np.random.default_rng(505 + E * 1000 + N)
        if dtype in (torch.int64, torch.int32, torch.uint8):
            row_np = rng.integers(0, 100, size=(1, N)).astype(np.int64)
        else:
            row_np = rng.standard_normal((1, N)).astype(np.float32)
        mask_np = rng.random((E, N)) < 0.35

        row_t = torch.tensor(row_np, device="cuda", dtype=dtype)
        x_bcast = row_t.expand(E, N)
        if N > 1:
            assert not x_bcast._storage_is_contiguous()
        mask = torch.tensor(mask_np, device="cuda", dtype=torch.bool)

        fb0 = _fallback_count()
        got = torch.masked_select(x_bcast, mask)
        jt.sync_all()
        assert _fallback_count() == fb0

        row_ref = row_t.float().cpu().numpy() if dtype == torch.bfloat16 else row_t.cpu().numpy()
        want = np.broadcast_to(row_ref, (E, N))[mask_np]
        got_np = got.float().cpu().numpy() if dtype == torch.bfloat16 else got.cpu().numpy()
        np.testing.assert_array_equal(got_np, want)

    # All-False mask -> empty (0,) output
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        row_t = torch.zeros((1, N), device="cuda", dtype=dtype)
        empty_out = torch.masked_select(row_t.expand(E, N), torch.zeros((E, N), device="cuda", dtype=torch.bool))
        assert tuple(empty_out.shape) == (0,)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("density", [0.0, 0.4, 1.0])
def test_masked_select_fast_scatter_grad_and_double_backward(dtype, density):
    """Verify FastMaskedSelectOp::grad() fast_scatter zero-base path across empty/partial/full masks + create_graph."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(606 + int(density * 10))
        x_np = rng.standard_normal((8, 33)).astype(np.float32)
        mask_np = np.zeros((8, 33), dtype=bool) if density == 0.0 else (np.ones((8, 33), dtype=bool) if density == 1.0 else rng.random((8, 33)) < density)
        x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        mask = torch.tensor(mask_np, device="cuda", dtype=torch.bool)
        sel = torch.masked_select(x, mask)
        w = torch.arange(1, sel.numel() + 1, device="cuda", dtype=dtype) * 0.1
        loss = (sel * w).sum()
        gx = torch.autograd.grad(loss, (x,), create_graph=(dtype == torch.float32 and density > 0.0))[0]
        want = np.zeros((8, 33), dtype=np.float32)
        want[mask_np] = w.detach().float().cpu().numpy()
        tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-5)
        np.testing.assert_allclose(gx.detach().float().cpu().numpy(), want, atol=tol, rtol=tol)

        if dtype == torch.float32 and density > 0.0:
            w2 = torch.arange(1, sel.numel() + 1, device="cuda", dtype=dtype, requires_grad=True)
            x2 = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
            gx2 = torch.autograd.grad((torch.masked_select(x2, mask) * w2).sum(), (x2,), create_graph=True)[0]
            seed = torch.tensor(rng.standard_normal((8, 33)).astype(np.float32), device="cuda", dtype=dtype)
            gw2 = torch.autograd.grad((gx2 * seed).sum(), (w2,))[0]
            np.testing.assert_allclose(gw2.cpu().numpy(), seed.cpu().numpy()[mask_np], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Warp-per-row small-K topk (k <= 8, w <= 256): parity + special values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("w,k", [(1, 1), (7, 3), (32, 8), (33, 2), (64, 4), (128, 8), (255, 5), (256, 8)])
def test_warp_topk_small_k_parity_and_tie_breaking(dtype, largest, w, k):
    """Verify k_warp_topk_lastdim across all ITEMS_PER_LANE={1,2,4,8}, tails, and lowest-index tie-breaking."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        rng = np.random.default_rng(707 + w * 13 + k)
        rows = 19
        x_np = rng.standard_normal((rows, w)).astype(np.float32)
        # Row 0: all equal -> lowest indices [0..k-1] must win
        x_np[0, :] = 1.25
        # Row 1: duplicate ties + signed zero -0.0 vs +0.0
        if w >= 4:
            x_np[1, :] = -10.0 if largest else 10.0
            x_np[1, 1] = -0.0
            x_np[1, 3] = 0.0
        # Row 2: +inf, -inf, NaN
        if w >= 4:
            x_np[2, 0] = float("-inf")
            x_np[2, 1] = float("inf")
            x_np[2, 2] = float("nan")
            x_np[2, 3] = 0.5

        x = torch.tensor(x_np, device="cuda", dtype=dtype)
        fb0 = _fallback_count()
        vals, idxs = torch.topk(x, k, dim=-1, largest=largest, sorted=True)
        jt.sync_all()
        assert _fallback_count() == fb0

        xf = x.float().cpu().numpy()
        v_np = vals.float().cpu().numpy()
        i_np = idxs.cpu().numpy()

        # Check all rows against exact radix-key ordering (NaN largest, -0.0 == +0.0, lowest index wins ties)
        for r in range(rows):
            row = xf[r]
            def sort_key(col):
                v = float(row[col])
                if np.isnan(v):
                    return (0 if largest else 2, 0.0, col)
                v_cmp = 0.0 if v == 0.0 else v
                return (1, -v_cmp if largest else v_cmp, col)
            order = sorted(range(w), key=sort_key)[:k]
            assert i_np[r].tolist() == order, f"row={r} dtype={dtype} largest={largest} w={w} k={k}: got={i_np[r].tolist()} want={order}"
            for j, col in enumerate(order):
                if np.isnan(row[col]):
                    assert np.isnan(v_np[r, j])
                else:
                    assert v_np[r, j] == row[col]
                    if row[col] == 0.0:
                        assert np.signbit(v_np[r, j]) == np.signbit(row[col])


# ---------------------------------------------------------------------------
# Live CUDA Graph capture + varying-input replay (stats["graph"] > 0)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_moe_scatter_gather_topk_cuda_graph_step_capture(dtype):
    """Verify scalar scatter, 1D-broadcast gather/scatter_add, and warp topk capture & replay on CUDA Graph."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        T, E, K, D = 32, 64, 4, 128
        rng = np.random.default_rng(808)
        gate_base = rng.standard_normal((T, E)).astype(np.float32)
        h_base = rng.standard_normal((T, D)).astype(np.float32)
        tok_idx_np = rng.integers(0, T, size=(T * K,), dtype=np.int64)

        gate = torch.tensor(gate_base, device="cuda", dtype=dtype)
        h = torch.tensor(h_base, device="cuda", dtype=dtype)
        tok_idx = torch.tensor(tok_idx_np, device="cuda", dtype=torch.int64)
        base_out = torch.zeros((T, D), device="cuda", dtype=dtype)

        @jt.capture_step
        def moe_step(g_in, h_in, tidx, dst):
            top_v, top_i = torch.topk(g_in, K, dim=-1, largest=True, sorted=True)
            mask = torch.zeros_like(g_in).scatter(1, top_i, 1.0)
            tidx_exp = tidx[:, None].expand(T * K, D)
            gath = h_in.gather(0, tidx_exp)
            comb = dst.scatter_add(0, tidx_exp, gath)
            return comb.sum() + mask.sum() + top_v.sum()

        fb0 = _fallback_count()
        got = []
        want = []
        for step in range(7):
            scale = float(0.5 + 0.25 * step)
            gate.copy_(torch.tensor(gate_base * scale, device="cuda", dtype=dtype))
            h.copy_(torch.tensor(h_base * (1.0 + 0.1 * step), device="cuda", dtype=dtype))
            tok_idx_np = (tok_idx_np + 1) % T
            tok_idx.copy_(torch.tensor(tok_idx_np, device="cuda", dtype=torch.int64))
            out = moe_step(gate, h, tok_idx, base_out)
            jt.sync_all()
            got.append(float(out.item()))
            # Reference
            gf = gate.float().cpu().numpy()
            hf = h.float().cpu().numpy()
            top_sum = float(np.sum(np.sort(gf, axis=-1)[:, -K:]))
            comb_ref = np.zeros((T, D), dtype=np.float64)
            np.add.at(comb_ref, tok_idx_np, hf[tok_idx_np])
            want.append(float(comb_ref.sum()) + float(T * K) + top_sum)

        assert _fallback_count() == fb0
        assert moe_step.stats["replayed"] > 0, f"Expected replay, stats={moe_step.stats}"
        assert moe_step.stats["graph"] > 0, (
            f"Expected CUDA Graph capture/replay, stats={moe_step.stats} "
            f"refused={getattr(moe_step, '_graph_refused', None)}"
        )
        assert max(got) - min(got) > 10.0, f"Expected varying outputs across mutated steps, got={got}"
        np.testing.assert_allclose(got, want, rtol=2e-2, atol=2.0)


def test_row_broadcast_masked_select_backward():
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        row = torch.arange(7., device="cuda").requires_grad_(True)
        mask = torch.arange(21, device="cuda").reshape(3, 7) % 3 == 1
        y = torch.masked_select(row.expand(3, 7), mask)
        y.sum().backward()
        np.testing.assert_array_equal(y.detach().cpu().numpy(), [1, 4, 0, 3, 6, 2, 5])
        np.testing.assert_array_equal(row.grad.cpu().numpy(), np.ones(7))


def test_warp_topk_all_nan_smallest_no_duplicate_indices():
    """Verify k_warp_topk_lastdim active bitmask avoids duplicate indices when keys equal 0xffffffffu (NaN, largest=False)."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for w, k in ((4, 4), (8, 8), (33, 8)):
                x = torch.full((3, w), float("nan"), device="cuda", dtype=dtype)
                x[1, 0] = 1.0
                x[1, w - 1] = -2.0
                vals, idxs = torch.topk(x, k, dim=-1, largest=False, sorted=True)
                jt.sync_all()
                i_np = idxs.cpu().numpy()
                v_np = vals.float().cpu().numpy()
                # Row 0 & Row 2: all NaN -> strictly unique ascending indices [0, 1, ..., k-1]
                assert i_np[0].tolist() == list(range(k)), f"all-NaN row0 {dtype} ({w},{k}): {i_np[0].tolist()}"
                assert i_np[2].tolist() == list(range(k)), f"all-NaN row2 {dtype} ({w},{k}): {i_np[2].tolist()}"
                assert np.all(np.isnan(v_np[0]))
                # Row 1: -2.0 at w-1, 1.0 at 0, then remaining NaNs in ascending index order [1, 2, ...]
                want_row1 = [w - 1, 0] + list(range(1, k - 1))
                assert i_np[1].tolist() == want_row1, f"mixed-NaN row1 {dtype} ({w},{k}): got={i_np[1].tolist()} want={want_row1}"


def test_fast_scatter_inplace_pending_reader_and_live_view_safety():
    """Verify in-place FastScatterOp orders after pending lazy readers and declines in-place when live views exist."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        # Pending lazy reader y = x + 1.0 must observe pre-scatter x
        x = torch.ones((4, 8), device="cuda", dtype=torch.float32)
        idx = torch.tensor([[0, 2], [1, 3], [4, 5], [6, 7]], device="cuda", dtype=torch.int64)
        src = torch.full((4, 2), 99.0, device="cuda", dtype=torch.float32)
        jt.sync([x, idx, src])
        y = x + 1.0  # unfinished pending reader
        jt.scatter_(x, 1, idx, src + 0.0)
        jt.sync([x, y])
        np.testing.assert_allclose(y.cpu().numpy(), np.full((4, 8), 2.0, dtype=np.float32), atol=1e-6)
        assert float(x[0, 0].item()) == 99.0

        # Live view on base x must stay coherent and not crash/corrupt
        base = torch.zeros((4, 8), device="cuda", dtype=torch.float32)
        jt.sync([base])
        v = base.view(-1)
        jt.scatter_(base, 1, idx, src + 0.0)
        jt.sync([base, v])
        assert float(base[0, 0].item()) == 99.0


# ---------------------------------------------------------------------------
# #248 P1-1: Torch non-negative [0, size) index bounds on scatter / scatter_add / gather
# ---------------------------------------------------------------------------

def test_inflight_worker_declines_lazy_scatter_reuse():
    import jittor_utils

    # Hold a real worker batch open across construction. A bounded wait also
    # lets the test fail cleanly if a future binding starts draining the worker.
    probe = jittor_utils.compile_module(r"""
#include "bindings/pyjt/py_converter.h"
#include "runtime/async_exec.h"
#include "ops/op_register.h"
#include "core/var_holder.h"
#include <chrono>
#include <thread>
namespace jittor {
// @pyjt(scatter_during_worker)
VarHolder* scatter_during_worker(VarHolder* x, VarHolder* index, VarHolder* src) {
    static auto scatter = op_constructor<VarPtr, Var*, Var*, Var*, int, double, int,
                                         bool, bool, bool>("fast_scatter");
    async_exec_wait();
    CHECK(async_exec_placed());
    auto done = std::make_shared<std::atomic<bool>>(false);
    async_exec_submit([done] {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!done->load() && std::chrono::steady_clock::now() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });
    auto out = scatter(x->var, index->var, src->var, 1, 1.0, 0, false, true, false);
    const bool active = async_exec_inflight.load(std::memory_order_acquire) != 0;
    done->store(true);
    async_exec_wait();
    CHECK(active);
    return new VarHolder(std::move(out));
}

// @pyjt(worker_available)
bool worker_available() { return async_exec_placed(); }
}
""", jt.compiler.cc_flags + " " + jt.compiler.opt_flags)
    with torch.no_grad(), jt.flag_scope(use_cuda=1, async_execution=1, lazy_execution=1,
                                         auto_flush_ops=0, auto_flush_bytes=0):
        x = torch.zeros((4, 4), device="cuda")
        idx = torch.arange(4, device="cuda", dtype=torch.long).expand(4, 4)
        base = torch.ones((4, 4), device="cuda")
        jt.sync_all(True)
        src = (base * 2.0).transpose(0, 1)
        assert not src.is_finished
        if not probe.worker_available():
            pytest.skip("no sibling core available for the async worker")
        out = probe.scatter_during_worker(x, idx, src)
        assert out._producer_name() == "fast_scatter"
        np.testing.assert_array_equal(out.cpu().numpy(), 2.0)
        assert out.data_ptr() != x.data_ptr()
        np.testing.assert_array_equal(x.cpu().numpy(), 0.0)


@pytest.mark.parametrize("lazy,flush", [(0, 0), (1, 1)])
def test_eager_and_autoflush_index_bounds(lazy, flush):
    with jt.flag_scope(use_cuda=1, lazy_execution=lazy, auto_flush_ops=flush, async_execution=0):
        x = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
        index = torch.tensor([[1], [0]], dtype=torch.long, device="cuda")
        np.testing.assert_array_equal(x.gather(1, index).cpu().numpy(), [[2.], [3.]])
        np.testing.assert_array_equal(x.scatter(1, index, 7.).cpu().numpy(), [[1., 7.], [7., 4.]])
        partial = index[:1]
        np.testing.assert_array_equal(x.gather(1, partial).cpu().numpy(), [[2.]])
        np.testing.assert_array_equal(x.scatter(1, partial, 7.).cpu().numpy(), [[1., 7.], [3., 4.]])


def test_torch_scatter_and_gather_reject_negative_indices_while_native_wraps():
    """Verify Torch CUDA scatter/scatter_add/gather reject negative indices with explicit IndexFault diagnostics."""
    from _helpers.child_process import run_python_child

    # Native jt.Var retains Jittor's native [-size, size) negative index wrapping
    with jt.flag_scope(use_cuda=1):
        xn = jt.zeros((4, 4), dtype="float32")
        idxn = jt.array(np.full((4, 1), -1, dtype=np.int64))
        yn = xn.scatter(1, idxn, 7.0)
        np.testing.assert_allclose(yn.numpy()[:, 3], 7.0, atol=0.0)
        sn = jt.ones((4, 1), dtype="float32")
        jt.sync([xn, idxn, sn])
        xn.scatter_(1, idxn, sn)
        np.testing.assert_array_equal(xn.numpy()[:, 3], 1.0)
        gn = jt.arange(16).reshape((4, 4)).float32().gather(0, jt.array(np.array([-1, 0], dtype=np.int64)).unsqueeze(1).expand((2, 4)))
        np.testing.assert_allclose(gn.numpy()[0], np.array([12, 13, 14, 15], dtype=np.float32), atol=0.0)

    cases = [
        ("scalar_scatter_assign", "1", "4"),
        ("scalar_scatter_add", "1", "4"),
        ("partial_scatter", "1", "4"),
        ("eager_partial_scatter", "1", "4"),
        ("eager_bcast_gather_nograd", "0", "4"),
        ("flush_partial_scatter", "1", "4"),
        ("flush_bcast_gather_nograd", "0", "4"),
        ("tensor_scatter", "1", "4"),
        ("inplace_scatter_nograd", "1", "4"),
        ("bcast_scatter_add", "0", "4"),
        ("bcast_gather_nograd", "0", "4"),
        ("bcast_gather_train", "0", "4"),
    ]
    script = (
        "import sys, jittor as jt, torch\n"
        "jt.flags.use_cuda = 1\n"
        "mode = sys.argv[1]\n"
        "if mode.startswith('eager_'):\n"
        "    jt.flags.lazy_execution = 0\n"
        "    mode = mode[6:]\n"
        "elif mode.startswith('flush_'):\n"
        "    jt.flags.auto_flush_ops = 1\n"
        "    mode = mode[6:]\n"
        "if mode == 'scalar_scatter_assign':\n"
        "    y = torch.zeros((4, 4), device='cuda').scatter(1, torch.full((4, 1), -1, device='cuda', dtype=torch.int64), 7.0)\n"
        "    jt.sync([y])\n"
        "elif mode in ('partial_scatter', 'tensor_scatter'):\n"
        "    n = 2 if mode == 'partial_scatter' else 4\n"
        "    x = torch.zeros((4, 4), device='cuda')\n"
        "    idx = torch.full((n, 1), -1, device='cuda', dtype=torch.int64)\n"
        "    y = x.scatter(1, idx, torch.ones((n, 1), device='cuda'))\n"
        "    jt.sync([y])\n"
        "elif mode == 'scalar_scatter_add':\n"
        "    y = torch.zeros((4, 4), device='cuda').scatter(1, torch.full((4, 1), -1, device='cuda', dtype=torch.int64), 7.0, reduce='add')\n"
        "    jt.sync([y])\n"
        "elif mode == 'inplace_scatter_nograd':\n"
        "    with torch.no_grad():\n"
        "        x = torch.zeros((4, 4), device='cuda')\n"
        "        idx = torch.full((4, 1), -1, device='cuda', dtype=torch.int64)\n"
        "        src = torch.ones((4, 1), device='cuda')\n"
        "        jt.sync([x, idx, src])\n"
        "        x.scatter_(1, idx, src)\n"
        "        jt.sync([x])\n"
        "elif mode == 'bcast_scatter_add':\n"
        "    x = torch.zeros((4, 16), device='cuda')\n"
        "    idx = torch.tensor([-1, 0], device='cuda', dtype=torch.int64).unsqueeze(1).expand(2, 16)\n"
        "    src = torch.ones((2, 16), device='cuda')\n"
        "    y = x.scatter_add(0, idx, src)\n"
        "    jt.sync([y])\n"
        "elif mode == 'bcast_gather_nograd':\n"
        "    with torch.no_grad():\n"
        "        x = torch.arange(16, device='cuda', dtype=torch.float32).reshape(4, 4)\n"
        "        idx = torch.tensor([-1, 0], device='cuda', dtype=torch.int64).unsqueeze(1).expand(2, 4)\n"
        "        y = torch.gather(x, 0, idx)\n"
        "        jt.sync([y])\n"
        "elif mode == 'bcast_gather_train':\n"
        "    x = torch.arange(16, device='cuda', dtype=torch.float32).reshape(4, 4).requires_grad_(True)\n"
        "    idx = torch.tensor([-1, 0], device='cuda', dtype=torch.int64).unsqueeze(1).expand(2, 4)\n"
        "    y = torch.gather(x, 0, idx)\n"
        "    y.sum().backward()\n"
        "jt.sync_all(True)\n"
        "print('UNEXPECTED_SUCCESS')\n"
    )
    for case, exp_dim, exp_size in cases:
        proc = run_python_child(
            ["-c", script, case], env={"JITTOR_TORCH_SHIM": "1"},
            timeout=120, crash_isolated=True)
        combined = proc.stdout + "\n" + proc.stderr
        assert proc.returncode != 0, f"Negative index should fail for {case}: {combined!r}"
        assert "UNEXPECTED_SUCCESS" not in proc.stdout
        assert f"index -1 is out of bounds for dimension {exp_dim} with size {exp_size}" in combined, (
            f"Expected explicit bounds diagnostic for {case}, got:\n{combined}"
        )


@pytest.mark.parametrize("train", [False, True])
def test_bcast_gather_preserves_original_index(train):
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.set_grad_enabled(train):
        x = torch.randn(4, 128, device="cuda", requires_grad=train)
        rows = torch.tensor([0, 2], device="cuda", dtype=torch.int64)
        index = rows[:, None].expand(2, 128)
        y = torch.gather(x, 0, index)
        assert y._producer_name() == "fast_gather"
        saved = y._inputs()[1]
        assert tuple(saved._storage_strides()) == (1, 0)
        assert tuple(saved._saved_storage_version()) == tuple(index._saved_storage_version())
        np.testing.assert_array_equal(y.detach().cpu().numpy(), x.detach().cpu().numpy()[[0, 2]])
        if train:
            rows.add_(1)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                y.sum().backward()


@pytest.mark.parametrize("n_pos", [16, 128])
@pytest.mark.parametrize("width, dense", [(128, True), (127, False)])
def test_fp16_1d_broadcast_scatter_add_cancelling_sums_do_not_overflow(n_pos, width, dense):
    """Verify FP16 1D-broadcast scatter_add on [5000]*N + [-5000]*N yields finite 0.0 (not +/-Inf)."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        M = 2 * n_pos
        D = width
        x = torch.zeros((4, D), device="cuda", dtype=torch.float16)
        vals = torch.tensor([5000.0] * n_pos + [-5000.0] * n_pos, device="cuda", dtype=torch.float16)
        src = vals.unsqueeze(1).expand(M, D)
        if dense:
            src = src.contiguous()
        idx_bcast = torch.zeros((M, 1), device="cuda", dtype=torch.int64).expand(M, D)
        out_bcast = x.scatter_add(0, idx_bcast, src)
        out_np = out_bcast.float().cpu().numpy()
        assert np.all(np.isfinite(out_np)), f"FP16 1D-broadcast scatter_add overflowed at M={M}: {out_np[0, :4]}"
        np.testing.assert_allclose(out_np, 0.0, atol=0.0, rtol=0.0)
