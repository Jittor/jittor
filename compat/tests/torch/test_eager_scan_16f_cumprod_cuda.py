"""Regression tests for unified CUDA eager 16f/32f scan (cumsum and cumprod)."""
import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime.dispatch import override_kernel


import functools
from tests._helpers.capability import require_accelerator

pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _require_cuda():
    require_accelerator("cuda")


def _ready(t):
    t.sync(device_sync=True)
    return t


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((16, 1), 1),
        ((16, 7), 1),
        ((16, 64), -1),
        ((16, 256), 1),
        ((16, 512), 1),
        ((4, 32, 16), 1),   # strided inner > 1
        ((8, 16, 4), 0),    # outer == 1, inner > 1
        ((4, 2048), 1),     # outer < 8, dim_size > 256 -> declines eager to FastScanOp
        ((8, 2048), 1),     # exact eager cutoff
        ((8, 2049), 1),     # above eager cutoff -> FastScanOp
    ],
)
def test_eager_cumsum_and_cumprod_16f_f32_parity(dtype, shape, dim):
    rng = np.random.default_rng(2026)
    x_sum_np = rng.uniform(-0.25, 0.25, size=shape).astype(np.float32)
    x_prod_np = rng.uniform(0.95, 1.05, size=shape).astype(np.float32)

    xs = _ready(torch.tensor(x_sum_np, device="cuda", dtype=dtype))
    xp = _ready(torch.tensor(x_prod_np, device="cuda", dtype=dtype))

    norm_dim = dim if dim >= 0 else len(shape) + dim
    outer = int(np.prod(shape[:norm_dim])) if norm_dim > 0 else 1
    dim_size = shape[norm_dim]
    inner = int(np.prod(shape[norm_dim + 1:])) if norm_dim + 1 < len(shape) else 1
    expect_eager = (dim_size <= 2048) and not (inner == 1 and outer < 8 and dim_size > 256)

    rtol = 1e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2.5e-2)
    atol = 1e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2.5e-2)

    with torch.no_grad():
        ys = torch.cumsum(xs, dim=dim)
        yp = torch.cumprod(xp, dim=dim)
        jys = jt.cumsum(xs, dim=dim)
        jyp = jt.cumprod(xp, dim=dim)

    expect_eager_torch_cumprod = expect_eager and not (inner == 1 and dim_size > 256)
    for name, out, exp_fin in (
        ("torch.cumsum", ys, expect_eager),
        ("torch.cumprod", yp, expect_eager_torch_cumprod),
        ("jt.cumsum", jys, expect_eager),
        ("jt.cumprod", jyp, expect_eager),
    ):
        assert out.dtype == dtype, f"{name} dtype mismatch"
        assert out.is_finished is exp_fin, f"{name} shape={shape} dim={dim} expect_eager={exp_fin}"

    ref_s = np.cumsum(xs.float().cpu().numpy(), axis=norm_dim)
    ref_p = np.cumprod(xp.float().cpu().numpy(), axis=norm_dim)
    np.testing.assert_allclose(ys.float().cpu().numpy(), ref_s, rtol=rtol, atol=atol)
    np.testing.assert_allclose(jys.float().cpu().numpy(), ref_s, rtol=rtol, atol=atol)
    np.testing.assert_allclose(yp.float().cpu().numpy(), ref_p, rtol=rtol, atol=atol)
    np.testing.assert_allclose(jyp.float().cpu().numpy(), ref_p, rtol=rtol, atol=atol)
    del xs, xp, ys, yp, jys, jyp
    jt.sync_all(True)
    jt.gc()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cumprod_zeros_negatives_and_autograd_preserved(dtype):
    vals = np.array([
        [1.0, -2.0, 0.5, 0.0, 3.0, -1.0],
        [0.0, 2.0, 3.0, 0.0, 4.0, 5.0],
        [2.0, 0.5, -1.0, -2.0, 0.25, 4.0],
    ], dtype=np.float32)
    # 1. no_grad eager forward with zeros and negatives
    x = _ready(torch.tensor(vals, device="cuda", dtype=dtype))
    with torch.no_grad():
        out = torch.cumprod(x, dim=1)
        assert out.is_finished
    ref = np.cumprod(x.float().cpu().numpy(), axis=1)
    np.testing.assert_allclose(out.float().cpu().numpy(), ref, rtol=2e-2, atol=2e-2)

    # 2. requires_grad=True must decline eager and compute exact zero-safe gradients
    xg = torch.tensor(vals, device="cuda", dtype=dtype, requires_grad=True)
    og = torch.cumprod(xg, dim=1)
    assert og.requires_grad and not og.is_finished
    og.float().sum().backward()
    assert xg.grad is not None and xg.grad.dtype == dtype
    xc = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
    torch.cumprod(xc, dim=1).sum().backward()
    rtol = 1e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 3e-2)
    atol = 1e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 3e-2)
    np.testing.assert_allclose(xg.grad.float().cpu().numpy(), xc.grad.numpy(), rtol=rtol, atol=atol)

    # 3. cumsum autograd preserved
    xs = torch.tensor(vals, device="cuda", dtype=dtype, requires_grad=True)
    os_ = torch.cumsum(xs, dim=1)
    assert os_.requires_grad and not os_.is_finished
    os_.float().sum().backward()
    assert xs.grad is not None and xs.grad.dtype == dtype
    expected_cs_grad = np.broadcast_to(np.arange(6, 0, -1, dtype=np.float32), vals.shape)
    np.testing.assert_allclose(xs.grad.float().cpu().numpy(), expected_cs_grad, rtol=rtol, atol=atol)
    del x, out, xg, og, xs, os_
    jt.sync_all(True)
    jt.gc()


def test_cumprod_respects_custom_override_and_flags():
    x = _ready(torch.ones((8, 16), device="cuda", dtype=torch.bfloat16))
    with torch.no_grad():
        assert jt.core._cuda_eager_scan(x, 1, True) is not None
        # keep_graph / profiler_enable / amp_reg must decline eager 16f scan
        for flag_name in ("keep_graph", "profiler_enable", "amp_reg"):
            prev = getattr(jt.flags, flag_name)
            try:
                setattr(jt.flags, flag_name, 1)
                assert jt.core._cuda_eager_scan(x, 1, True) is None
                assert jt.core._cuda_eager_scan(x, 1, False) is None
            finally:
                setattr(jt.flags, flag_name, prev)

        # Custom override_kernel on tensor.cumprod must be respected by torch.cumprod
        seen = []
        def custom_cp(t, d):
            seen.append((str(t.dtype), d))
            return jt.ones_like(t) * 9.0

        with override_kernel("tensor.cumprod", "cuda", custom_cp):
            r = torch.cumprod(x, dim=1)
            np.testing.assert_allclose(r.float().cpu().numpy(), np.full((8, 16), 9.0), rtol=1e-2, atol=1e-2)
        assert seen == [("torch.bfloat16", 1)]
        # Restored after exit -> eager resumes
        r2 = torch.cumprod(x, dim=1)
        assert r2.is_finished
    jt.sync_all(True)
    jt.gc()


def test_functools_wraps_cumprod_override_respected_for_all_dtypes_and_readiness():
    """P1.1: Decorated overrides using functools.wraps(stock) must not be misclassified as stock."""
    from jittor.backends.cuda.kernels.misc import tensor_ops as cuda_tensor_ops

    stock = cuda_tensor_ops._cumprod_cuda_fast
    calls = []

    @functools.wraps(stock)
    def wrapped_custom(x, dim):
        calls.append((str(x.dtype), bool(x.is_finished)))
        return jt.ones_like(x) * 9.0

    with override_kernel("tensor.cumprod", "cuda", wrapped_custom):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x_ready = _ready(torch.full((4, 16), 2.0, device="cuda", dtype=dtype))
            x_pend = x_ready + 0.0
            assert not x_pend.is_finished
            with torch.no_grad():
                out_r = torch.cumprod(x_ready, dim=1)
                out_p = torch.cumprod(x_pend, dim=1)
            np.testing.assert_allclose(out_r.float().cpu().numpy(), np.full((4, 16), 9.0), rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(out_p.float().cpu().numpy(), np.full((4, 16), 9.0), rtol=1e-2, atol=1e-2)
    assert len(calls) == 6
    jt.sync_all(True)
    jt.gc()


@pytest.mark.parametrize("outer", [7, 8])
def test_long_contiguous_cumprod_257_preserves_sequential_overflow_and_zero_semantics(outer):
    """P1.2: Contiguous width > 256 must avoid intermediate overflow->inf and 0*inf->NaN."""
    row_scale = [1.0 / 1024.0] + [1.0 / 128.0] * 15 + [256.0] * 16 + [1.0] * 225
    row_zero = [0.0] + [1.0] * 15 + [256.0] * 16 + [1.0] * 225
    assert len(row_scale) == 257 and len(row_zero) == 257

    for name, row, exp_last in (("scale_cancel", row_scale, 8192.0), ("zero_prefix", row_zero, 0.0)):
        x_ready = _ready(torch.tensor([row] * outer, device="cuda", dtype=torch.float32))
        x_pend = x_ready + 0.0
        assert not x_pend.is_finished
        with torch.no_grad():
            y_ready = torch.cumprod(x_ready, dim=1)
            y_pend = torch.cumprod(x_pend, dim=1)
        yr = y_ready.cpu().numpy()
        yp = y_pend.cpu().numpy()
        assert np.all(np.isfinite(yr)), f"{name} ready produced non-finite values"
        assert np.all(np.isfinite(yp)), f"{name} pending produced non-finite values"
        np.testing.assert_allclose(yr[:, -1], np.full((outer,), exp_last, dtype=np.float32), rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(yr.view(np.uint32), yp.view(np.uint32))
    jt.sync_all(True)
    jt.gc()


def test_public_autocast_and_explicit_dtype_out_semantics():
    """P2.1 & P2.3: Public torch.autocast, explicit dtype conversion, and out= identity."""
    x32 = _ready(torch.full((4, 32), 1.01, device="cuda", dtype=torch.float32))
    x16 = _ready(torch.full((4, 32), 1.01, device="cuda", dtype=torch.bfloat16))
    for amp_dt in (torch.float16, torch.bfloat16):
        with torch.amp.autocast("cuda", dtype=amp_dt):
            for op in (torch.cumsum, torch.cumprod):
                o32 = op(x32, dim=1)
                o16 = op(x16, dim=1)
                assert o32.dtype == torch.float32
                assert o16.dtype == torch.bfloat16
                o_exp = op(x16, dim=1, dtype=torch.float32)
                assert o_exp.dtype == torch.float32
                dst = _ready(torch.empty((4, 32), device="cuda", dtype=torch.float32))
                ret = op(x16, dim=1, out=dst)
                assert ret is dst and dst.dtype == torch.float32
                assert torch.isfinite(dst).all().item()
    jt.sync_all(True)
    jt.gc()


def test_pending_dispatch_fusion_and_boundary_guards():
    """P2.2 & P2.3: Pending FP16/BF16 fast_scan, noncontiguous fallback, empty/scalar/invalid dims, keep_graph/profiler_enable."""
    # 1. Pending FP16/BF16 cumprod stays lazy and matches reference; ready requires_grad declines eager
    for dtype in (torch.float16, torch.bfloat16):
        x = _ready(torch.full((4, 32), 1.02, device="cuda", dtype=dtype))
        xp = x + 0.0
        assert not xp.is_finished
        from unittest import mock
        from jittor.ops import scan as jt_scan
        with torch.no_grad():
            jt_scan._ensure_scan_bindings()
            orig_fs = jt_scan._BACKEND_SCAN
            fs_hits = []
            def spy_fs(*a, **kw):
                out = orig_fs(*a, **kw)
                fs_hits.append(out is not None)
                return out
            with mock.patch.object(jt_scan, "_BACKEND_SCAN", side_effect=spy_fs):
                yp = torch.cumprod(xp, dim=1)
            assert not yp.is_finished
            assert fs_hits == [True], f"expected pending {dtype} cumprod to hit _BACKEND_SCAN (FastScanOp), got {fs_hits}"
            yr = torch.cumprod(x, dim=1)
            assert yr.is_finished
            np.testing.assert_allclose(yp.float().cpu().numpy(), yr.float().cpu().numpy(), rtol=2e-2, atol=2e-2)

        xg = _ready(torch.full((4, 32), 1.02, device="cuda", dtype=dtype)).detach().requires_grad_(True)
        yg = torch.cumprod(xg, dim=1)
        assert not yg.is_finished and yg.requires_grad

    # 2. Noncontiguous input falls back cleanly
    x_nc = _ready(torch.randn((8, 16), device="cuda", dtype=torch.bfloat16) * 0.05 + 1.0).transpose(0, 1)
    assert not x_nc.is_contiguous()
    with torch.no_grad():
        y_nc = torch.cumprod(x_nc, dim=1)
        y_c = torch.cumprod(x_nc.contiguous(), dim=1)
        np.testing.assert_allclose(y_nc.float().cpu().numpy(), y_c.float().cpu().numpy(), rtol=2e-2, atol=2e-2)

    # 3. Scalar, empty (scan dim & non-scan dim), invalid dims, keep_graph/profiler_enable guards
    sc = _ready(torch.tensor(3.0, device="cuda", dtype=torch.bfloat16))
    with torch.no_grad():
        assert float(torch.cumprod(sc, dim=0).float().item()) == 3.0
        assert float(torch.cumsum(sc, dim=0).float().item()) == 3.0
        e1 = _ready(torch.empty((4, 0), device="cuda", dtype=torch.bfloat16))
        e2 = _ready(torch.empty((0, 4), device="cuda", dtype=torch.bfloat16))
        assert tuple(torch.cumprod(e1, dim=1).shape) == (4, 0)
        assert tuple(torch.cumprod(e2, dim=1).shape) == (0, 4)
        for bad_dim in (2, -3):
            with pytest.raises(IndexError):
                torch.cumprod(e1, dim=bad_dim)
        x_sm = _ready(torch.full((4, 16), 1.02, device="cuda", dtype=torch.bfloat16))
        with jt.flag_scope(keep_graph=1):
            assert jt.core._cuda_eager_scan(x_sm, 1, True) is None
        with jt.flag_scope(profiler_enable=1):
            assert jt.core._cuda_eager_scan(x_sm, 1, True) is None
        del sc, e1, e2, x_sm, x_nc, y_nc, y_c, x, xp, yp, yr, xg, yg
    jt.sync_all(True)
    jt.gc()
