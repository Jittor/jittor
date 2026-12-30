"""Regression tests for deterministic 2-pass BF16/FP16/FP32 sum/mean and packed rank-3 BMM direct-exec."""

import numpy as np
import pytest
import jittor as jt
import torch
from jittor._runtime.dispatch import override_kernel


def _skip_unless_nvidia_cuda():
    if not (
        jt.has_cuda
        and getattr(jt.compiler, "has_cuda", False)
        and not getattr(jt.compiler, "is_rocm", False)
        and not getattr(jt.compiler, "is_corex", False)
    ):
        pytest.skip("requires NVIDIA CUDA")

def _ready(t):
    t.sync()
    return t


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(64, 128), (256, 1024), (2048, 4096)])
def test_direct_sum_mean_lastdim_and_full_parity(dtype, shape):
    _skip_unless_nvidia_cuda()
    rng = np.random.default_rng(1234 + shape[0])
    arr = rng.standard_normal(shape).astype(np.float32) * 0.25
    x = _ready(torch.tensor(arr, dtype=dtype, device="cuda"))
    x_f64 = x.float().cpu().numpy().astype(np.float64)
    rtol = 1e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    atol = 1e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)

    with torch.no_grad():
        for keepdim in (False, True):
            s1 = x.sum(dim=-1, keepdim=keepdim)
            s2 = torch.sum(x, dim=-1, keepdim=keepdim)
            assert s1.is_finished and s2.is_finished
            assert s1.dtype == dtype and s2.dtype == dtype
            ref_s = x_f64.sum(axis=-1, keepdims=keepdim)
            np.testing.assert_allclose(s1.float().cpu().numpy(), ref_s, rtol=rtol, atol=atol)
            np.testing.assert_allclose(s2.float().cpu().numpy(), ref_s, rtol=rtol, atol=atol)

            m1 = x.mean(dim=-1, keepdim=keepdim)
            m2 = torch.mean(x, dim=-1, keepdim=keepdim)
            assert m1.is_finished and m2.is_finished
            assert m1.dtype == dtype and m2.dtype == dtype
            ref_m = x_f64.mean(axis=-1, keepdims=keepdim)
            np.testing.assert_allclose(m1.float().cpu().numpy(), ref_m, rtol=rtol, atol=atol)
            np.testing.assert_allclose(m2.float().cpu().numpy(), ref_m, rtol=rtol, atol=atol)

            sa1 = x.sum(keepdim=keepdim) if keepdim else x.sum()
            sa2 = torch.sum(x, keepdim=keepdim) if keepdim else torch.sum(x)
            ma1 = x.mean(keepdim=keepdim) if keepdim else x.mean()
            ma2 = torch.mean(x, keepdim=keepdim) if keepdim else torch.mean(x)
            assert sa1.is_finished and sa2.is_finished and ma1.is_finished and ma2.is_finished
            expected_shape = (1, 1) if keepdim else ()
            assert tuple(sa1.shape) == expected_shape and tuple(ma1.shape) == expected_shape
            ref_sa = x_f64.sum(keepdims=keepdim)
            ref_ma = x_f64.mean(keepdims=keepdim)
            np.testing.assert_allclose(sa1.float().cpu().numpy(), ref_sa, rtol=rtol, atol=atol)
            np.testing.assert_allclose(sa2.float().cpu().numpy(), ref_sa, rtol=rtol, atol=atol)
            np.testing.assert_allclose(ma1.float().cpu().numpy(), ref_ma, rtol=rtol, atol=atol)
            np.testing.assert_allclose(ma2.float().cpu().numpy(), ref_ma, rtol=rtol, atol=atol)


def test_full_reduce_overflow_recovery_and_specials():
    _skip_unless_nvidia_cuda()
    with torch.no_grad():
        x_ovf = _ready(torch.full((2048, 4096), 1e35, dtype=torch.bfloat16, device="cuda"))
        m_ovf = x_ovf.mean()
        assert m_ovf.is_finished
        m_val = float(m_ovf.float().cpu().item())
        assert np.isfinite(m_val) and np.isclose(m_val, 1e35, rtol=2e-2), f"overflow recovery failed: {m_val}"

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            base = np.ones((64, 128), dtype=np.float32)
            for tag, patch_vals, expect in (
                ("nan", [(0, float("nan"))], "nan"),
                ("pinf", [(123, float("inf"))], "pinf"),
                ("ninf", [(456, float("-inf"))], "ninf"),
                ("mixed_inf", [(10, float("inf")), (7000, float("-inf"))], "nan"),
            ):
                arr = base.copy().reshape(-1)
                for pos, val in patch_vals:
                    arr[pos] = val
                t = _ready(torch.tensor(arr.reshape(64, 128), dtype=dtype, device="cuda"))
                for fn_name, fn in (("sum", lambda z: z.sum()), ("mean", lambda z: z.mean())):
                    out = fn(t)
                    assert out.is_finished
                    v = float(out.float().cpu().item())
                    if expect == "nan":
                        assert np.isnan(v), f"{dtype} {tag} {fn_name}: expected NaN, got {v}"
                    elif expect == "pinf":
                        assert np.isposinf(v), f"{dtype} {tag} {fn_name}: expected +inf, got {v}"
                    else:
                        assert np.isneginf(v), f"{dtype} {tag} {fn_name}: expected -inf, got {v}"


def test_reduce_guards_int_promotion_out_dtype_grad_and_affine_mean():
    _skip_unless_nvidia_cuda()
    with torch.no_grad():
        xi = _ready(torch.ones((16, 32), dtype=torch.int32, device="cuda"))
        si = xi.sum()
        assert si.dtype == torch.int64 and int(si.cpu().item()) == 512
        xf = _ready(torch.randn((16, 32), dtype=torch.bfloat16, device="cuda"))
        s_f32 = xf.sum(dim=-1, dtype=torch.float32)
        assert s_f32.dtype == torch.float32
        out_buf = _ready(torch.empty((16,), dtype=torch.bfloat16, device="cuda"))
        ret = xf.sum(dim=-1, out=out_buf)
        assert ret is out_buf
        x32 = _ready(torch.randn((256, 256), dtype=torch.float32, device="cuda"))
        y_aff = x32 * 2.0 + 1.0
        m_aff = y_aff.mean()
        np.testing.assert_allclose(
            m_aff.cpu().item(), (x32.cpu().numpy() * 2.0 + 1.0).mean(), rtol=1e-4, atol=1e-4
        )
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            xb = _ready(torch.randn((512, 1024), dtype=torch.bfloat16, device="cuda"))
            sb = xb.sum(dim=-1)
            sa = xb.sum()
        s.synchronize()
        ref = xb.float().cpu().numpy().astype(np.float64)
        np.testing.assert_allclose(sb.float().cpu().numpy(), ref.sum(axis=-1), rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(sa.float().cpu().item(), ref.sum(), rtol=1e-2, atol=1e-2)

    xg = _ready(torch.randn((32, 64), dtype=torch.bfloat16, device="cuda")).detach().clone().requires_grad_(True)
    yg = xg.sum(dim=-1)
    assert yg.requires_grad and not yg.is_finished
    (gx,) = torch.autograd.grad(yg.square().sum(), xg)
    ref_gx = np.broadcast_to((2.0 * xg.detach().float().cpu().numpy().sum(axis=-1, keepdims=True)), (32, 64))
    np.testing.assert_allclose(gx.float().cpu().numpy(), ref_gx, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(8, 32, 64, 48), (16, 128, 64, 128)])
def test_direct_bmm_rank3_parity_and_guards(dtype, shape):
    _skip_unless_nvidia_cuda()
    B, M, K, N = shape
    a = _ready(torch.randn((B, M, K), dtype=dtype, device="cuda") * 0.2)
    b = _ready(torch.randn((B, K, N), dtype=dtype, device="cuda") * 0.2)
    ref = np.matmul(a.float().cpu().numpy().astype(np.float64), b.float().cpu().numpy().astype(np.float64))
    rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-3)
    atol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-3)

    with torch.no_grad():
        c = torch.bmm(a, b)
        assert c.is_finished, f"expected direct-exec bmm for {dtype} {shape}"
        assert c.dtype == dtype and tuple(c.shape) == (B, M, N)
        np.testing.assert_allclose(c.float().cpu().numpy(), ref, rtol=rtol, atol=atol)

    ag = a.detach().clone().requires_grad_(True)
    bg = b.detach().clone().requires_grad_(True)
    cg = torch.bmm(ag, bg)
    assert cg.requires_grad and not cg.is_finished
    ga, gb = torch.autograd.grad(cg.square().sum(), (ag, bg))
    c_np = cg.detach().float().cpu().numpy().astype(np.float64)
    a_np = a.float().cpu().numpy().astype(np.float64)
    b_np = b.float().cpu().numpy().astype(np.float64)
    np.testing.assert_allclose(ga.float().cpu().numpy(), np.matmul(2.0 * c_np, np.swapaxes(b_np, -1, -2)), rtol=3e-2, atol=3e-2)
    np.testing.assert_allclose(gb.float().cpu().numpy(), np.matmul(np.swapaxes(a_np, -1, -2), 2.0 * c_np), rtol=3e-2, atol=3e-2)


def test_direct_bmm_declines_tiny_f32_row_product_transpose_deterministic_and_override():
    _skip_unless_nvidia_cuda()
    with torch.no_grad():
        a_tiny = _ready(torch.randn((8, 16, 4), dtype=torch.float32, device="cuda"))
        b_tiny = _ready(torch.randn((8, 4, 16), dtype=torch.float32, device="cuda"))
        c_tiny = torch.bmm(a_tiny, b_tiny)
        assert not c_tiny.is_finished
        np.testing.assert_allclose(
            c_tiny.cpu().numpy(), np.matmul(a_tiny.cpu().numpy(), b_tiny.cpu().numpy()), rtol=1e-4, atol=1e-4
        )

        a_row = _ready(torch.randn((8, 1, 32), dtype=torch.float32, device="cuda"))
        b_row = _ready(torch.randn((8, 32, 16), dtype=torch.float32, device="cuda"))
        c_row = torch.bmm(a_row, b_row)
        assert not c_row.is_finished
        np.testing.assert_allclose(
            c_row.cpu().numpy(), np.matmul(a_row.cpu().numpy(), b_row.cpu().numpy()), rtol=1e-4, atol=1e-4
        )

        a_t = _ready(torch.randn((4, 32, 16), dtype=torch.bfloat16, device="cuda")).transpose(1, 2)
        b_c = _ready(torch.randn((4, 32, 24), dtype=torch.bfloat16, device="cuda"))
        c_t = torch.bmm(a_t, b_c)
        assert not c_t.is_finished
        np.testing.assert_allclose(
            c_t.float().cpu().numpy(),
            np.matmul(a_t.float().cpu().numpy(), b_c.float().cpu().numpy()),
            rtol=2e-2, atol=2e-2,
        )

        a = _ready(torch.randn((4, 16, 16), dtype=torch.bfloat16, device="cuda"))
        b = _ready(torch.randn((4, 16, 16), dtype=torch.bfloat16, device="cuda"))
        assert torch.bmm(a, b).is_finished
        seen = []
        def custom_bmm(x, y, *args, **kwargs):
            seen.append(tuple(x.shape))
            return torch.zeros((x.shape[0], x.shape[1], y.shape[2]), dtype=x.dtype, device=x.device)
        with override_kernel("batched_matmul", "cuda", custom_bmm):
            r = torch.bmm(a, b)
            assert seen == [(4, 16, 16)]
            np.testing.assert_array_equal(r.float().cpu().numpy(), np.zeros((4, 16, 16), dtype=np.float32))
        assert torch.bmm(a, b).is_finished

        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            cs = torch.bmm(a, b)
            assert cs.is_finished
        s.synchronize()
        np.testing.assert_allclose(
            cs.float().cpu().numpy(),
            np.matmul(a.float().cpu().numpy(), b.float().cpu().numpy()),
            rtol=2e-2, atol=2e-2,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_full_reduce_boundaries_tails_and_special_values_both_paths(dtype):
    """Exact 4K/16K crossover boundaries, odd vector tails, and non-finite values in both paths."""
    _skip_unless_nvidia_cuda()
    rng = np.random.default_rng(77)
    atol = 1e-3 if dtype == torch.float32 else (2e-1 if dtype == torch.float16 else 5e-1)
    mean_atol = 1e-4 if dtype == torch.float32 else 1e-2

    with torch.no_grad():
        for n in (4095, 4096, 4097, 16383, 16384, 16385, 131071, 131073):
            arr = (rng.standard_normal(n) * 0.25).astype(np.float32)
            t = _ready(torch.tensor(arr, device="cuda", dtype=dtype))
            ref_arr = t.float().cpu().numpy().astype(np.float64)
            s_out = t.sum()
            m_out = t.mean()
            assert s_out.is_finished and m_out.is_finished
            np.testing.assert_allclose(s_out.float().cpu().item(), float(ref_arr.sum()), atol=atol, rtol=2e-2)
            np.testing.assert_allclose(m_out.float().cpu().item(), float(ref_arr.mean()), atol=mean_atol, rtol=2e-2)

        # Exercise NaN, +Inf, -Inf, +Inf + -Inf, and large-sum overflow in BOTH one-block (8192) & two-pass (65536)
        for n in (8192, 65536):
            for vals, check in [
                ([float("nan")] + [1.0] * (n - 1), lambda v: np.isnan(v)),
                ([float("inf")] + [1.0] * (n - 1), lambda v: np.isposinf(v)),
                ([float("-inf")] + [1.0] * (n - 1), lambda v: np.isneginf(v)),
                ([float("inf"), float("-inf")] + [1.0] * (n - 2), lambda v: np.isnan(v)),
            ]:
                t = _ready(torch.tensor(np.array(vals, dtype=np.float32), device="cuda", dtype=dtype))
                assert check(t.sum().float().cpu().item()), f"sum failed for n={n}, dtype={dtype}"
                assert check(t.mean().float().cpu().item()), f"mean failed for n={n}, dtype={dtype}"

            # Large finite values whose sum overflows fp16 (65504) or fp32-partial (3.4e38)
            big_val = 200.0 if dtype == torch.float16 else (1e35 if dtype == torch.float32 else 1e34)
            t_big = _ready(torch.full((n,), big_val, device="cuda", dtype=dtype))
            m_big = t_big.mean().float().cpu().item()
            assert np.isfinite(m_big) and abs(m_big - big_val) / max(abs(big_val), 1.0) < 2e-2, (
                f"mean overflow recovery failed for n={n}, dtype={dtype}: got {m_big}, expected {big_val}"
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_full_reduce_scratch_cuda_graph_capture_and_replay(dtype):
    """Two-pass full reduction with scratch buffer stays safe across CUDA graph capture & replay."""
    _skip_unless_nvidia_cuda()
    if not jt.core.graph_capture_supported():
        pytest.skip("requires NVIDIA CUDA graph capture support")
    rng = np.random.default_rng(99)
    n = 65536  # > 16384 -> exercises two-pass full reduce with RAII scratch allocation
    x_np1 = (rng.standard_normal(n) * 0.5).astype(np.float32)
    x_np2 = (rng.standard_normal(n) * 0.5 + 0.25).astype(np.float32)
    x = torch.tensor(x_np1, device="cuda", dtype=dtype)
    x.sync(True, False)
    handle = 0
    s_out = None
    m_out = None
    try:
        with torch.no_grad(), jt.flag_scope(keep_graph=1):
            s_out = x.sum()
            m_out = x.mean()
            jt.sync([s_out, m_out], True, False)
            assert jt.core.graph_capture_begin()
            try:
                jt.sync([s_out, m_out], False, False)
            finally:
                handle = jt.core.graph_capture_end()
        assert handle, "full reduction graph must produce a captured CUDA graph"
        jt.core.graph_bind_leaves(handle, [s_out, m_out])
        for arr in (x_np1, x_np2):
            src_typed = torch.tensor(arr, device="cuda", dtype=dtype)
            src_typed.sync(True, False)
            ref = src_typed.float().cpu().numpy().astype(np.float64)
            x._copy_into(src_typed, False)
            jt.core.graph_launch(handle)
            jt.core.graph_wait()
            got_s = torch.empty_like(s_out)
            got_m = torch.empty_like(m_out)
            got_s.sync(True, False)
            got_m.sync(True, False)
            got_s._copy_into(s_out, False)
            got_m._copy_into(m_out, False)
            atol = 1e-2 if dtype == torch.float32 else 5e-1
            np.testing.assert_allclose(got_s.float().cpu().item(), float(ref.sum()), atol=atol, rtol=2e-2)
            np.testing.assert_allclose(got_m.float().cpu().item(), float(ref.mean()), atol=2e-2, rtol=2e-2)
    finally:
        if handle:
            jt.core.graph_release(handle)
        if s_out is not None:
            s_out._release_kept()
        if m_out is not None:
            m_out._release_kept()
