"""Regression tests for Wave 2 PR 8 dual-platform tail optimizations & Py3.9 fixes."""

import ctypes
import inspect
import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F

from _helpers.capability import check_accelerator, require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


# ---------------------------------------------------------------------------
# Reference helpers (pure NumPy, independent of Jittor ops)
# ---------------------------------------------------------------------------


def _numpy_bilinear_2d(x_np, out_h, out_w, align_corners=False):
    """Independent float64 bilinear 2-D upsample reference matching PyTorch."""
    n, c, in_h, in_w = x_np.shape
    x64 = x_np.astype(np.float64)
    out = np.empty((n, c, out_h, out_w), dtype=np.float64)

    def _coord(dst, in_sz, out_sz):
        if align_corners:
            if out_sz == 1:
                return 0.0
            return dst * (in_sz - 1.0) / (out_sz - 1.0)
        scale = float(in_sz) / float(out_sz)
        v = (dst + 0.5) * scale - 0.5
        return 0.0 if v < 0.0 else v

    for oh in range(out_h):
        ih = _coord(oh, in_h, out_h)
        h0 = int(np.floor(ih))
        h1 = min(h0 + 1, in_h - 1)
        dh = ih - h0
        for ow in range(out_w):
            iw = _coord(ow, in_w, out_w)
            w0 = int(np.floor(iw))
            w1 = min(w0 + 1, in_w - 1)
            dw = iw - w0
            out[:, :, oh, ow] = (
                (1.0 - dh) * (1.0 - dw) * x64[:, :, h0, w0]
                + (1.0 - dh) * dw * x64[:, :, h0, w1]
                + dh * (1.0 - dw) * x64[:, :, h1, w0]
                + dh * dw * x64[:, :, h1, w1]
            )
    return out


def _numpy_bilinear_2d_grad(grad_out_np, in_h, in_w, align_corners=False):
    """Independent float64 spatial backward reference for bilinear 2-D upsample."""
    n, c, out_h, out_w = grad_out_np.shape
    g64 = grad_out_np.astype(np.float64)
    gx = np.zeros((n, c, in_h, in_w), dtype=np.float64)

    def _coord(dst, in_sz, out_sz):
        if align_corners:
            if out_sz == 1:
                return 0.0
            return dst * (in_sz - 1.0) / (out_sz - 1.0)
        scale = float(in_sz) / float(out_sz)
        v = (dst + 0.5) * scale - 0.5
        return 0.0 if v < 0.0 else v

    for oh in range(out_h):
        ih = _coord(oh, in_h, out_h)
        h0 = int(np.floor(ih))
        h1 = min(h0 + 1, in_h - 1)
        dh = ih - h0
        for ow in range(out_w):
            iw = _coord(ow, in_w, out_w)
            w0 = int(np.floor(iw))
            w1 = min(w0 + 1, in_w - 1)
            dw = iw - w0
            go = g64[:, :, oh, ow]
            gx[:, :, h0, w0] += (1.0 - dh) * (1.0 - dw) * go
            gx[:, :, h0, w1] += (1.0 - dh) * dw * go
            gx[:, :, h1, w0] += dh * (1.0 - dw) * go
            gx[:, :, h1, w1] += dh * dw * go
    return gx


def _numpy_scatter_add(base_np, dim, idx_np, src_np):
    ref = base_np.copy()
    it = np.nditer(idx_np, flags=["multi_index"])
    while not it.finished:
        pos = list(it.multi_index)
        dst_pos = list(pos)
        dst_pos[dim] = int(it[0])
        ref[tuple(dst_pos)] = ref[tuple(dst_pos)] + src_np[tuple(pos)]
        it.iternext()
    return ref


def _active_backend_label():
    """Return ('acl', 'npu', 2) or ('cuda', 'cuda', 1) or ('cpu', 'cpu', 0)."""
    if check_accelerator("acl", backend=jt).enabled:
        return "acl", "npu", 2
    if check_accelerator("cuda", backend=jt).enabled:
        return "cuda", "cuda", 1
    return "cpu", "cpu", 0


def _acl_supports_bf16():
    from jittor.backends.acl.kernels._soc import supports_bfloat16
    return bool(supports_bfloat16())


# ---------------------------------------------------------------------------
# 1. Backend-independent Python 3.9 annotation & CPU baseline tests
# ---------------------------------------------------------------------------


def test_py39_future_annotations_imports():
    """Verify modules using PEP 604 union annotations import cleanly on Python 3.9+."""
    import jittor.compat.shim.cpp_extension.torch_utils as torch_utils
    import jittor.compat.torch.installers.distributed as dist_inst
    import jittor.compat.torch.installers.nn.extras as nn_extras

    assert callable(torch_utils.library_paths)
    assert callable(dist_inst._api_get_node_local_rank)
    assert callable(nn_extras.sdpa_kernel)
    assert inspect.signature(torch_utils.library_paths) is not None
    assert inspect.signature(nn_extras.sdpa_kernel) is not None


def test_cpu_silu_mul_and_autograd():
    """Backend-independent CPU correctness for silu(g)*u and autograd boundaries."""
    with jt.flag_scope(use_cuda=0):
        g = torch.randn((16, 32), device="cpu", dtype=torch.float32, requires_grad=True)
        u = torch.randn((16, 32), device="cpu", dtype=torch.float32, requires_grad=True)
        assert g.placement_backend == 0 and u.placement_backend == 0
        s = F.silu(g)
        s.retain_grad()
        (s * u).sum().backward()

        gn = g.detach().numpy()
        un = u.detach().numpy()
        sig = 1.0 / (1.0 + np.exp(-gn))
        np.testing.assert_allclose(g.grad.numpy(), un * sig * (1.0 + gn * (1.0 - sig)), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(u.grad.numpy(), gn * sig, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(s.grad.numpy(), un, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. CUDA-specific FastSiluOp(gate) * up fusion & IEEE rounding tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_silu_mul_fusion_bit_exact_and_large_shapes(dtype):
    """Verify CUDA eager & deferred FastSiluOp(g)*u matches materialized F.silu(g)*u bit-for-bit."""
    require_accelerator("cuda")
    if check_accelerator("acl", backend=jt).enabled:
        pytest.skip("CUDA-only FastSiluOp test skipped on ACL backend")

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        # Exercise both <=2M and >2M (above kMaxEagerElementwiseNumel) shapes
        for shape in ((32, 64), (2, 1024, 1536)):
            with torch.no_grad():
                g = torch.randn(shape, device="cuda", dtype=dtype)
                u = torch.randn(shape, device="cuda", dtype=dtype)
                assert g.placement_backend == 1 and u.placement_backend == 1
                jt.sync_all(True)

                # Materialized separate silu intermediate (ground truth for dtype boundary)
                s_mat = F.silu(g)
                jt.sync_all(True)
                ref = (s_mat * u).float().cpu().numpy()

                # Eager fused path (both inputs finished)
                out1 = (F.silu(g) * u).float().cpu().numpy()
                out2 = (u * F.silu(g)).float().cpu().numpy()
                np.testing.assert_array_equal(out1, ref)
                np.testing.assert_array_equal(out2, ref)

                # Shared consumer of pending silu(g) must remain intact
                s = F.silu(g)
                y_mul = (s * u).float().cpu().numpy()
                y_add = (s + u).float().cpu().numpy()
                ref_add = (s_mat + u).float().cpu().numpy()
                np.testing.assert_array_equal(y_mul, ref)
                np.testing.assert_array_equal(y_add, ref_add)

                # Both operands pending FastSiluOp must be order-invariant bit-for-bit
                y_ab = (F.silu(g) * F.silu(u)).float().cpu().numpy()
                y_ba = (F.silu(u) * F.silu(g)).float().cpu().numpy()
                s_u_mat = F.silu(u)
                jt.sync_all(True)
                ref_both = (s_mat * s_u_mat).float().cpu().numpy()
                np.testing.assert_array_equal(y_ab, ref_both)
                np.testing.assert_array_equal(y_ba, ref_both)

        # Deferred pending linear producers (large >2M shape: 4*512*1536 = 3.1M)
        with torch.no_grad():
            x = torch.randn((4, 512, 128), device="cuda", dtype=dtype)
            wg = torch.randn((1536, 128), device="cuda", dtype=dtype) * 0.05
            wu = torch.randn((1536, 128), device="cuda", dtype=dtype) * 0.05
            jt.sync_all(True)
            out_def = F.silu(F.linear(x, wg)) * F.linear(x, wu)
            assert out_def.placement_backend == 1
            assert not out_def.is_finished
            assert out_def._producer_name() == "fast_silu"
            assert len(out_def._inputs()) == 2
            out_def_np = out_def.float().cpu().numpy()

            g_mat = F.linear(x, wg)
            u_mat = F.linear(x, wu)
            jt.sync_all(True)
            s_mat = F.silu(g_mat)
            jt.sync_all(True)
            ref_def = (s_mat * u_mat).float().cpu().numpy()
            np.testing.assert_array_equal(out_def_np, ref_def)

        # Non-contiguous slices
        with torch.no_grad():
            base = torch.randn((32, 64), device="cuda", dtype=dtype)
            jt.sync_all(True)
            gn = base[:, ::2]
            un = base[:, 1::2]
            out_nc = (F.silu(gn) * un).float().cpu().numpy()
            s_nc = F.silu(gn.contiguous())
            jt.sync_all(True)
            ref_nc = (s_nc * un.contiguous()).float().cpu().numpy()
            np.testing.assert_array_equal(out_nc, ref_nc)


def test_cuda_silu_mul_fp16_overflow_underflow_boundaries():
    """Deterministic FP16 overflow/underflow checks proving intermediate dtype rounding."""
    require_accelerator("cuda")
    if check_accelerator("acl", backend=jt).enabled:
        pytest.skip("CUDA-only FP16 rounding test skipped on ACL backend")

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks(), torch.no_grad():
        # Test both vectorized (2_100_000) and non-vectorizable scalar-tail (2_100_005)
        # shapes above kMaxEagerElementwiseNumel so standalone F.silu stays pending and
        # both eager cuda_eager_silu_mul and deferred FastSiluOp(mode=4) actually fire.
        for total_len in (2_100_000, 2_100_005):
            g_np = np.zeros((total_len,), dtype=np.float16)
            u_np = np.zeros((total_len,), dtype=np.float16)
            # (1.4375, 56416): separate fp16(silu(1.4375))*56416 = 65504 (finite),
            # whereas unrounded fp32 silu(1.4375)*56416 overflows FP16 to +inf.
            g_np[0], u_np[0] = np.float16(1.4375), np.float16(56416.0)
            # (-21.0, 65504): separate fp16(silu(-21.0)) underflows to -0.0,
            # so product is -0.0 rather than ~ -0.001043.
            g_np[1], u_np[1] = np.float16(-21.0), np.float16(65504.0)
            g_np[2], u_np[2] = np.float16(1.4375), np.float16(-56416.0)
            g_np[3], u_np[3] = np.float16(0.0), np.float16(65504.0)
            g_np[4], u_np[4] = np.float16(-21.0), np.float16(-65504.0)

            g = torch.tensor(g_np, device="cuda", dtype=torch.float16)
            u = torch.tensor(u_np, device="cuda", dtype=torch.float16)
            assert g.placement_backend == 1
            jt.sync_all(True)

            # Separate materialized reference
            s_mat = F.silu(g)
            jt.sync_all(True)
            ref = (s_mat * u).cpu().numpy()
            assert np.isfinite(ref[0]) and float(ref[0]) == 65504.0
            assert float(ref[1]) == 0.0 and np.signbit(ref[1])

            # Eager fused path (both finished, F.silu stays pending above 2M cap,
            # then multiplication fuses and materializes eagerly via cuda_eager_silu_mul)
            s_pend = F.silu(g)
            assert not s_pend.is_finished and s_pend._producer_name() == "fast_silu"
            eager_var = s_pend * u
            assert eager_var.is_finished, "Expected cuda_eager_silu_mul direct launch"
            eager_out = eager_var.cpu().numpy()

            s_pend2 = F.silu(g)
            assert not s_pend2.is_finished and s_pend2._producer_name() == "fast_silu"
            eager_rev_var = u * s_pend2
            assert eager_rev_var.is_finished, "Expected cuda_eager_silu_mul direct launch (commuted)"
            eager_rev = eager_rev_var.cpu().numpy()
            np.testing.assert_array_equal(eager_out[:5].view(np.uint16), ref[:5].view(np.uint16))
            np.testing.assert_array_equal(eager_rev[:5].view(np.uint16), ref[:5].view(np.uint16))

            # Deferred fused path (pending producer via add 0 -> FastSiluOp mode=4)
            zero = torch.zeros((1,), device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            g_pend = g + zero
            u_pend = u + zero
            def_var = F.silu(g_pend) * u_pend
            assert not def_var.is_finished and def_var._producer_name() == "fast_silu"
            assert len(def_var._inputs()) == 2
            def_out = def_var.cpu().numpy()
            np.testing.assert_array_equal(def_out[:5].view(np.uint16), ref[:5].view(np.uint16))


def test_cuda_native_two_input_fast_silu_fp16_fwd_bwd_consistency():
    """Native differentiable jt.core.ops.fast_silu(g, u) keeps FP32-opmath fwd/bwd contract."""
    require_accelerator("cuda")
    if check_accelerator("acl", backend=jt).enabled:
        pytest.skip("CUDA-only native fast_silu test skipped on ACL backend")

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        g_np = np.array([1.4375, -21.0, 0.5, -1.25], dtype=np.float16)
        u_np = np.array([56416.0, 65504.0, 2.0, -3.0], dtype=np.float16)
        dout_np = np.array([56416.0, 65504.0, 1.0, 1.0], dtype=np.float16)

        g = jt.array(g_np)
        u = jt.array(u_np)
        dout = jt.array(dout_np)
        out = jt.core.ops.fast_silu(g, u)
        du = jt.grad((out * dout).sum(), u)

        # Native 2-input FastSiluOp(g, u) uses unrounded FP32 opmath in both forward
        # and mode-3 backward: for (1.4375, 56416) -> +inf and (-21, 65504) -> -0.001043.
        g32 = g_np.astype(np.float32)
        u32 = u_np.astype(np.float32)
        d32 = dout_np.astype(np.float32)
        silu32 = g32 / (1.0 + np.exp(-g32))
        with np.errstate(over="ignore"):
            ref_out = (silu32 * u32).astype(np.float16)
            ref_du = (silu32 * d32).astype(np.float16)

        out_np = out.numpy()
        du_np = du.numpy()
        assert np.isposinf(out_np[0]) and np.isposinf(du_np[0])
        np.testing.assert_allclose(out_np[1:], ref_out[1:], rtol=2e-3, atol=1e-4)
        np.testing.assert_allclose(du_np[1:], ref_du[1:], rtol=2e-3, atol=1e-4)


def test_cuda_silu_mul_autograd_and_no_grad_boundary():
    """Verify training autograd, retain_grad, and no_grad->grad boundary on CUDA."""
    require_accelerator("cuda")
    if check_accelerator("acl", backend=jt).enabled:
        pytest.skip("CUDA-only autograd test skipped on ACL backend")

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        g = torch.randn((16, 32), device="cuda", dtype=torch.float32, requires_grad=True)
        u = torch.randn((16, 32), device="cuda", dtype=torch.float32, requires_grad=True)
        assert g.placement_backend == 1
        s = F.silu(g)
        s.retain_grad()
        (s * u).sum().backward()

        gn = g.detach().cpu().numpy()
        un = u.detach().cpu().numpy()
        sig = 1.0 / (1.0 + np.exp(-gn))
        np.testing.assert_allclose(g.grad.cpu().numpy(), un * sig * (1.0 + gn * (1.0 - sig)), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(u.grad.cpu().numpy(), gn * sig, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(s.grad.cpu().numpy(), un, rtol=1e-4, atol=1e-4)

        g2 = torch.randn((16, 32), device="cuda", dtype=torch.float32, requires_grad=True)
        u2 = torch.randn((16, 32), device="cuda", dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            s2 = F.silu(g2)
        (s2 * u2).sum().backward()
        assert g2.grad is None
        g2n = g2.detach().cpu().numpy()
        np.testing.assert_allclose(u2.grad.cpu().numpy(), g2n / (1.0 + np.exp(-g2n)), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Bilinear upsample cache & spatial gradient tests (CPU, CUDA, and ACL)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("align_corners", [False, True])
def test_upsample_bilinear_reference_cache_and_spatial_backward(align_corners):
    """Compare cached bilinear upsample forward & element-wise spatial gradients against NumPy."""
    backend, dev, expected_pb = _active_backend_label()
    use_acc = 1 if backend != "cpu" else 0
    rng = np.random.RandomState(7 if align_corners else 13)
    x_np = rng.randn(2, 3, 5, 6).astype(np.float32)
    go_np = rng.randn(2, 3, 9, 10).astype(np.float32)
    ref_fwd = _numpy_bilinear_2d(x_np, 9, 10, align_corners=align_corners).astype(np.float32)
    ref_bwd = _numpy_bilinear_2d_grad(go_np, 5, 6, align_corners=align_corners).astype(np.float32)

    guard = forbid_backend_fallbacks() if use_acc else torch.enable_grad()
    with jt.flag_scope(use_cuda=use_acc), guard:
        # 1. no_grad repeated calls (exercises cache hit) with same shape (2,3,5,6)->(9,10)
        with torch.no_grad():
            x = torch.tensor(x_np, device=dev, dtype=torch.float32)
            assert x.placement_backend == expected_pb
            y1 = F.interpolate(x, size=(9, 10), mode="bilinear", align_corners=align_corners)
            y2 = F.interpolate(x, size=(9, 10), mode="bilinear", align_corners=align_corners)
            assert y1.placement_backend == expected_pb
            np.testing.assert_allclose(y1.cpu().numpy(), ref_fwd, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(y2.cpu().numpy(), ref_fwd, rtol=1e-4, atol=1e-4)

        # 2. Reuse the EXACT same shape under enable_grad to verify cache distinguishes no_grad
        xb = torch.tensor(x_np, device=dev, dtype=torch.float32, requires_grad=True)
        go = torch.tensor(go_np, device=dev, dtype=torch.float32)
        yb = F.interpolate(xb, size=(9, 10), mode="bilinear", align_corners=align_corners)
        assert yb.placement_backend == expected_pb
        np.testing.assert_allclose(yb.detach().cpu().numpy(), ref_fwd, rtol=1e-4, atol=1e-4)
        (yb * go).sum().backward()
        assert xb.grad is not None and xb.grad.placement_backend == expected_pb
        np.testing.assert_allclose(xb.grad.cpu().numpy(), ref_bwd, rtol=1e-3, atol=1e-3)

        # 3. BF16 forward & backward on accelerators (ACL converts BF16 training via FP32)
        if backend == "cuda" or (backend == "acl" and _acl_supports_bf16()):
            x_bf_np = x_np.astype(np.float32)
            with torch.no_grad():
                x_bf = torch.tensor(x_bf_np, device=dev, dtype=torch.bfloat16)
                y_bf = F.interpolate(x_bf, size=(9, 10), mode="bilinear", align_corners=align_corners)
                assert y_bf.dtype == torch.bfloat16 and y_bf.placement_backend == expected_pb
                np.testing.assert_allclose(y_bf.float().cpu().numpy(), ref_fwd, rtol=3e-2, atol=3e-2)

            xb_bf = torch.tensor(x_bf_np, device=dev, dtype=torch.bfloat16, requires_grad=True)
            go_bf = torch.tensor(go_np, device=dev, dtype=torch.bfloat16)
            yb_bf = F.interpolate(xb_bf, size=(9, 10), mode="bilinear", align_corners=align_corners)
            assert yb_bf.dtype == torch.bfloat16
            (yb_bf * go_bf).sum().backward()
            assert xb_bf.grad is not None and xb_bf.grad.dtype == torch.bfloat16
            np.testing.assert_allclose(xb_bf.grad.float().cpu().numpy(), ref_bwd, rtol=5e-2, atol=5e-2)


# ---------------------------------------------------------------------------
# 4. ScatterAdd dtype, immutability, partial-shape, fallback & ACL SoC tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,np_dtype", [
    (torch.float32, np.float32),
    (torch.float16, np.float16),
    (torch.int32, np.int32),
    (torch.int8, np.int8),
    (torch.uint8, np.uint8),
])
def test_scatter_add_dtypes_immutability_and_partial_src(dtype, np_dtype):
    """Verify scatter_add across all aclnnScatterAdd dtypes, partial shapes, and base immutability."""
    backend, dev, expected_pb = _active_backend_label()
    use_acc = 1 if backend != "cpu" else 0
    if backend == "cpu" and dtype == torch.float16:
        pytest.skip("CPU float16 scatter_add skipped")

    rng = np.random.RandomState(123)
    lo, hi = (0, 5) if np_dtype == np.uint8 else (-5, 6)
    base_np = rng.randint(lo, hi, size=(8, 16)).astype(np_dtype)
    # Partial source/index shape (smaller than base on both dims) with duplicate indices
    src_np = rng.randint(0 if np_dtype == np.uint8 else -3, 4, size=(5, 10)).astype(np_dtype)
    idx_np = rng.randint(0, 16, size=(5, 10)).astype(np.int64)
    ref = _numpy_scatter_add(base_np, 1, idx_np, src_np)

    guard = forbid_backend_fallbacks() if use_acc else torch.no_grad()
    with jt.flag_scope(use_cuda=use_acc), guard, torch.no_grad():
        base = torch.tensor(base_np, device=dev, dtype=dtype)
        src = torch.tensor(src_np, device=dev, dtype=dtype)
        idx = torch.tensor(idx_np, device=dev, dtype=torch.int64)
        assert base.placement_backend == expected_pb
        out = base.scatter_add(1, idx, src)
        assert out.placement_backend == expected_pb
        atol = 1e-2 if dtype == torch.float16 else 1e-5
        np.testing.assert_allclose(out.float().cpu().numpy(), ref.astype(np.float32), rtol=1e-3, atol=atol)
        # Original base tensor must remain unmodified (out-of-place scatter_add)
        np.testing.assert_array_equal(base.cpu().numpy(), base_np)


def test_acl_scatter_add_soc_gate_and_fallback_dtypes():
    """Verify ACL SoC capability predicate (310P rejected, 910B/A3/950 admitted) & fallback dtypes."""
    require_accelerator("acl")

    # 1. Verify C++ SoC capability predicate directly on loaded ACL symbols
    probe = None
    for lib_path in (getattr(jt.core, "__file__", None),):
        if not lib_path:
            continue
        lib = ctypes.CDLL(lib_path)
        fn = getattr(lib, "jt_acl_soc_supports_scatter_add_name", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_char_p]
            fn.restype = ctypes.c_bool
            probe = fn
            break
    assert probe is not None, "jt_acl_soc_supports_scatter_add_name symbol not found"
    assert probe(b"Ascend310P3") is False
    assert probe(b"Ascend310B1") is False
    assert probe(b"Ascend910A") is False
    assert probe(b"") is False
    assert probe(b"Ascend910B3") is True
    assert probe(b"Ascend910_9392") is True
    assert probe(b"Ascend950PR") is True

    # 2. Verify fallback dtypes outside aclnnScatterAdd (int64 & bfloat16) still work via aclnnScatter
    rng = np.random.RandomState(99)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks(), torch.no_grad():
        fallback_dtypes = [(torch.int64, np.int64)]
        if _acl_supports_bf16():
            fallback_dtypes.append((torch.bfloat16, np.float32))
        for dtype, np_dtype in fallback_dtypes:
            base_np = rng.randint(-4, 5, size=(6, 10)).astype(np_dtype)
            src_np = rng.randint(-2, 3, size=(6, 8)).astype(np_dtype)
            idx_np = rng.randint(0, 10, size=(6, 8)).astype(np.int64)
            ref = _numpy_scatter_add(base_np, 1, idx_np, src_np)

            base = torch.tensor(base_np, device="npu", dtype=dtype)
            src = torch.tensor(src_np, device="npu", dtype=dtype)
            idx = torch.tensor(idx_np, device="npu", dtype=torch.int64)
            assert base.placement_backend == 2
            out = base.scatter_add(1, idx, src)
            assert out.placement_backend == 2
            tol = 5e-2 if dtype == torch.bfloat16 else 0
            np.testing.assert_allclose(out.float().cpu().numpy(), ref.astype(np.float32), rtol=tol, atol=tol)
            np.testing.assert_allclose(base.float().cpu().numpy(), base_np.astype(np.float32), rtol=tol, atol=tol)
