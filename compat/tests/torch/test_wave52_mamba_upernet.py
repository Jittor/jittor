"""Wave 52A Mamba SSM & UPerNet/Dense-CV CUDA regression tests:
- General linear-recurrence / selective-scan fusion (`ssm_scan_cuda`):
  * pre-discretized 4-D scan (`_jt_linear_scan_4d_k`) across FP32/FP16/BF16,
    B=1/2, N=4/16/32, L=8/64, dim=-1 and dim=1, non-zero h0, StepCapture + mutation
  * zero-materialization selective scan (`_jt_selective_scan_fused_k`) matching
    `dA = exp(dt * (-exp(A_log)))`, `dB_x = dt * B * x`, sequential recurrence +
    `torch.stack`, strided B/C slices, StepCapture + in-place input mutation
  * autograd fallback guard (`requires_grad=True`)
- Vectorized NCHW bilinear resize (`_jt_resize_bilinear_nchw_vec_k`) with
  precomputed scale + texel cache (including W=1, upsampling, downsampling,
  align_corners True/False, StepCapture + mutation) & NHWC warp4 C%4==2 resize
- Vectorized NHWC AdaptiveAvgPool2d (`_jt_aap2d_nhwc_fwd_k`) for 1x1/2x2/3x3/6x6
  and non-divisible spatial sizes, channels_last preservation, StepCapture + mutation
- Single-pass NHWC channels-first LayerNorm + Affine fusion (`nhwc_channel_norm_cuda`)
  across VEC=2/4/8 register-cached widths (C=96/192/384/768) and 2-pass fallback
  (C=50/1152), FP16/BF16/FP32, StepCapture + in-place input/weight mutation
- cuDNN conv epilogue Split-K starvation guard (16x16x2816 -> 512 3x3 + BN + ReLU)
  and non-8-aligned 1x1 NHWC conv2d (`512 -> 150`) contiguous NCHW fast path,
  StepCapture + in-place input mutation
- Balanced Winograd F(4x4, 3x3) NHWC conv2d + fused epilogue (`winograd_conv2d_cuda`):
  FP16/BF16, scale+bias+relu, bias+silu, residual+relu, pad=0/1, non-multiple-of-4
  spatial sizes (e.g. 37x37), StepCapture + in-place input and weight mutation
"""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import jittor as jt
from _helpers import capability as _test_capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.nn.functional._layout import channels_last_source, channels_last_view


@pytest.fixture(autouse=True)
def _require_cuda_kernel(request):
    if request.node.get_closest_marker("cuda") is not None:
        _test_capability.require_accelerator("cuda")


def _make_nhwc(arr_nchw, dtype, device="cuda"):
    arr_nhwc = np.ascontiguousarray(np.transpose(arr_nchw, (0, 2, 3, 1)))
    nhwc = torch.tensor(arr_nhwc, device=device, dtype=dtype)
    view = channels_last_view(nhwc)
    assert channels_last_source(view) is not None
    return view, nhwc


def _tol_for_dtype(dtype):
    if dtype == torch.bfloat16:
        return dict(atol=3e-2, rtol=2.5e-2)
    if dtype == torch.float16:
        return dict(atol=6e-3, rtol=6e-3)
    return dict(atol=1e-4, rtol=1e-4)


def _ref_linear_scan_np(A, U, C, h0, stack_dim=-1):
    """Exact float64 reference for h_t = A_t * h_{t-1} + U_t; y_t = sum_n h_t * C_t."""
    A64 = A.astype(np.float64)
    U64 = U.astype(np.float64)
    C64 = C.astype(np.float64)
    h = h0.astype(np.float64).copy()
    L = A64.shape[2]
    ys = []
    for t in range(L):
        h = h * A64[:, :, t, :] + U64[:, :, t, :]
        # (B, D, N) @ (B, N, 1) -> (B, D)
        yt = np.einsum("bdn,bn->bd", h, C64[:, t, :])
        ys.append(yt)
    return np.stack(ys, axis=stack_dim)


def _run_selective_scan_torch(x, dt, A_log, B_proj, C_proj, h0=None, stack_dim=-1):
    """HuggingFace Mamba sequential scan formulation (unfused reference pattern)."""
    bsz, d_inner, seq_len = x.shape
    n_state = A_log.shape[1]
    A_param = -torch.exp(A_log.float())
    dA = torch.exp(A_param[None, :, None, :] * dt[:, :, :, None])
    dB_x = dt[:, :, :, None] * B_proj[:, None, :, :] * x[:, :, :, None]
    state = torch.zeros((bsz, d_inner, n_state), device=x.device, dtype=torch.float32) if h0 is None else h0.clone()
    ys = []
    for i in range(seq_len):
        state = state * dA[:, :, i, :] + dB_x[:, :, i, :]
        y = torch.matmul(state.to(x.dtype), C_proj[:, i, :].unsqueeze(-1)).squeeze(-1)
        ys.append(y)
    return torch.stack(ys, dim=stack_dim)


def _run_prediscretized_scan_torch(dA, dB_x, C_proj, h0=None, stack_dim=-1):
    bsz, d_inner, seq_len, n_state = dA.shape
    state = torch.zeros((bsz, d_inner, n_state), device=dA.device, dtype=dA.dtype) if h0 is None else h0.clone()
    ys = []
    for i in range(seq_len):
        state = state * dA[:, :, i, :] + dB_x[:, :, i, :]
        y = torch.matmul(state.to(C_proj.dtype), C_proj[:, i, :].unsqueeze(-1)).squeeze(-1)
        ys.append(y)
    return torch.stack(ys, dim=stack_dim)


# ---------------------------------------------------------------------------
# 1. SSM / Linear-Recurrence Scan Fusion (`ssm_scan_cuda`)
# ---------------------------------------------------------------------------

@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bsz, d_inner, seq_len, n_state, stack_dim", [
    (1, 64, 16, 4, -1),
    (1, 256, 64, 16, -1),
    (2, 128, 32, 32, 1),
])
def test_ssm_prediscretized_scan_parity_and_step_capture(dtype, bsz, d_inner, seq_len, n_state, stack_dim):
    rng = np.random.default_rng(100 + d_inner + n_state)
    A_np = rng.uniform(0.7, 0.98, (bsz, d_inner, seq_len, n_state)).astype(np.float32)
    U_np = (rng.standard_normal((bsz, d_inner, seq_len, n_state)) * 0.25).astype(np.float32)
    C_np = (rng.standard_normal((bsz, seq_len, n_state)) * 0.25).astype(np.float32)
    h0_np = (rng.standard_normal((bsz, d_inner, n_state)) * 0.2).astype(np.float32)

    A_t = torch.tensor(A_np, device="cuda", dtype=torch.float32)
    U_t = torch.tensor(U_np, device="cuda", dtype=torch.float32)
    C_t = torch.tensor(C_np, device="cuda", dtype=dtype)
    h0_t = torch.tensor(h0_np, device="cuda", dtype=torch.float32)

    ref_a = _ref_linear_scan_np(
        A_t.cpu().float().numpy(),
        U_t.cpu().float().numpy(),
        C_t.cpu().float().numpy(),
        h0_t.cpu().float().numpy(),
        stack_dim=stack_dim,
    )

    def step():
        return _run_prediscretized_scan_torch(A_t, U_t, C_t, h0=h0_t, stack_dim=stack_dim)

    with torch.no_grad(), forbid_backend_fallbacks():
        eager_out = step()
        jt.sync_all(True)
        np.testing.assert_allclose(eager_out.cpu().float().numpy(), ref_a, **_tol_for_dtype(dtype))

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, **_tol_for_dtype(dtype))

        # In-place input mutation check (U and h0)
        U_alt = (rng.standard_normal((bsz, d_inner, seq_len, n_state)) * 0.3).astype(np.float32)
        h0_alt = (rng.standard_normal((bsz, d_inner, n_state)) * 0.3).astype(np.float32)
        U_t.copy_(torch.tensor(U_alt, device="cuda", dtype=torch.float32))
        h0_t.copy_(torch.tensor(h0_alt, device="cuda", dtype=torch.float32))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        ref_b = _ref_linear_scan_np(
            A_t.cpu().float().numpy(),
            U_t.cpu().float().numpy(),
            C_t.cpu().float().numpy(),
            h0_t.cpu().float().numpy(),
            stack_dim=stack_dim,
        )
        np.testing.assert_allclose(got_b, ref_b, **_tol_for_dtype(dtype))
        assert np.abs(got_b - got_a).max() > 1e-2


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bsz, d_inner, seq_len, n_state", [
    (1, 256, 64, 16),
    (2, 128, 32, 16),
])
def test_ssm_selective_scan_zero_materialization_and_mutation(dtype, bsz, d_inner, seq_len, n_state):
    rng = np.random.default_rng(200 + d_inner + seq_len)
    x_np = (rng.standard_normal((bsz, d_inner, seq_len)) * 0.3).astype(np.float32)
    dt_np = rng.uniform(0.01, 0.25, (bsz, d_inner, seq_len)).astype(np.float32)
    A_log_np = np.log(rng.uniform(0.5, 4.0, (d_inner, n_state))).astype(np.float32)
    # Use a packed projection tensor and slice strided B/C views like Mamba!
    proj_np = (rng.standard_normal((bsz, seq_len, 2 * n_state)) * 0.3).astype(np.float32)

    x_t = torch.tensor(x_np, device="cuda", dtype=dtype)
    dt_t = torch.tensor(dt_np, device="cuda", dtype=torch.float32)
    A_log_t = torch.tensor(A_log_np, device="cuda", dtype=torch.float32)
    proj_t = torch.tensor(proj_np, device="cuda", dtype=dtype)

    def _np_ref():
        x64 = x_t.cpu().float().numpy().astype(np.float64)
        dt64 = dt_t.cpu().float().numpy().astype(np.float64)
        A64 = -np.exp(A_log_t.cpu().float().numpy().astype(np.float64))
        p64 = proj_t.cpu().float().numpy().astype(np.float64)
        B64 = p64[:, :, :n_state]
        C64 = p64[:, :, n_state:]
        dA = np.exp(A64[None, :, None, :] * dt64[:, :, :, None])
        dBx = dt64[:, :, :, None] * B64[:, None, :, :] * x64[:, :, :, None]
        return _ref_linear_scan_np(dA, dBx, C64, np.zeros((bsz, d_inner, n_state), dtype=np.float64))

    def step():
        B_v = proj_t[:, :, :n_state]
        C_v = proj_t[:, :, n_state:]
        return _run_selective_scan_torch(x_t, dt_t, A_log_t, B_v, C_v, h0=None, stack_dim=-1)

    with torch.no_grad(), forbid_backend_fallbacks():
        with jt.flag_scope(auto_flush_ops=0):
            eager_out = step()
            # Fused zero-materialization selective scan takes 6 inputs: (A, dt, B, x, C, h0)
            assert eager_out._producer_op() == "code" and len(eager_out._inputs()) == 6
            jt.sync_all(True)
        np.testing.assert_allclose(eager_out.cpu().float().numpy(), _np_ref(), **_tol_for_dtype(dtype))

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, _np_ref(), **_tol_for_dtype(dtype))

        # Mutate x, dt, and packed B/C projection in-place!
        x_t.copy_(torch.tensor((rng.standard_normal(x_np.shape) * 0.4).astype(np.float32), device="cuda", dtype=dtype))
        dt_t.copy_(torch.tensor(rng.uniform(0.05, 0.35, dt_np.shape).astype(np.float32), device="cuda", dtype=torch.float32))
        proj_t.copy_(torch.tensor((rng.standard_normal(proj_np.shape) * 0.4).astype(np.float32), device="cuda", dtype=dtype))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        np.testing.assert_allclose(got_b, _np_ref(), **_tol_for_dtype(dtype))
        assert np.abs(got_b - got_a).max() > 1e-2


@pytest.mark.cuda
def test_ssm_scan_grad_guard():
    x = torch.randn(1, 16, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    dt = torch.rand(1, 16, 8, device="cuda", dtype=torch.float32) * 0.1 + 0.01
    A_log = torch.zeros(16, 4, device="cuda", dtype=torch.float32)
    B = torch.randn(1, 8, 4, device="cuda", dtype=torch.float32)
    C = torch.randn(1, 8, 4, device="cuda", dtype=torch.float32)
    y = _run_selective_scan_torch(x, dt, A_log, B, C)
    loss = y.sum()
    loss.backward()
    jt.sync_all(True)
    assert x.grad is not None and np.isfinite(x.grad.cpu().numpy()).all()
    assert float(x.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 2. Vectorized NCHW & NHWC Warp4 Bilinear Resize (`resize_cuda`)
# ---------------------------------------------------------------------------

def _ref_bilinear_nchw_np(x_nchw, out_h, out_w, align_corners=False):
    x64 = x_nchw.astype(np.float64)
    _, _, in_h, in_w = x64.shape

    def _coord(out_size, in_size):
        idx = np.arange(out_size, dtype=np.float64)
        if align_corners:
            v = idx * (in_size - 1.0) / (out_size - 1.0) if out_size > 1 else np.zeros_like(idx)
        else:
            v = (idx + 0.5) * (in_size / float(out_size)) - 0.5
        v = np.clip(v, 0.0, float(in_size - 1))
        lo = np.floor(v).astype(np.int64)
        hi = np.minimum(lo + 1, in_size - 1)
        return lo, hi, v - lo

    y0, y1, wy = _coord(out_h, in_h)
    x0, x1, wx = _coord(out_w, in_w)
    wy = wy[None, None, :, None]
    wx = wx[None, None, None, :]
    top = x64[:, :, y0[:, None], x0[None, :]] * (1.0 - wx) + x64[:, :, y0[:, None], x1[None, :]] * wx
    bot = x64[:, :, y1[:, None], x0[None, :]] * (1.0 - wx) + x64[:, :, y1[:, None], x1[None, :]] * wx
    return top * (1.0 - wy) + bot * wy


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("shape, target_size", [
    ((1, 150, 128, 128), (512, 512)),  # UPerNet 4x upsample (2D tx=64, ty=4 vec16)
    ((1, 32, 1, 1), (16, 16)),         # W=1 boundary edge case
    ((2, 16, 64, 64), (24, 32)),       # Downsampling + texel cache skip
    ((1, 18, 17, 19), (48, 64)),       # Odd input -> 16B-aligned output
])
def test_nchw_vec_bilinear_resize_parity_and_step_capture(dtype, align_corners, shape, target_size):
    rng = np.random.default_rng(300 + shape[1] + target_size[0])
    x_np = rng.standard_normal(shape).astype(np.float32)
    x = torch.tensor(x_np, device="cuda", dtype=dtype)
    ref_a = _ref_bilinear_nchw_np(x.cpu().float().numpy(), target_size[0], target_size[1], align_corners)

    def step():
        return F.interpolate(x, size=target_size, mode="bilinear", align_corners=align_corners)

    with torch.no_grad(), forbid_backend_fallbacks():
        out = step()
        jt.sync_all(True)
        assert out._storage_is_contiguous()
        np.testing.assert_allclose(out.cpu().float().numpy(), ref_a, **_tol_for_dtype(dtype))

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, **_tol_for_dtype(dtype))

        x.copy_(torch.tensor(rng.standard_normal(shape).astype(np.float32) * 1.5, device="cuda", dtype=dtype))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        ref_b = _ref_bilinear_nchw_np(x.cpu().float().numpy(), target_size[0], target_size[1], align_corners)
        np.testing.assert_allclose(got_b, ref_b, **_tol_for_dtype(dtype))
        assert np.abs(got_b - got_a).max() > 1e-1


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape, target_size", [
    ((1, 150, 32, 32), (128, 128)),  # C%4==2 warp4 + smem uint4 coalesced blast
    ((1, 18, 15, 17), (31, 35)),     # C%4==2 odd oW tail handling
])
def test_nhwc_warp4_bilinear_resize_parity_and_mutation(dtype, shape, target_size):
    rng = np.random.default_rng(350 + shape[1])
    x_np = rng.standard_normal(shape).astype(np.float32)
    x_view, x_nhwc = _make_nhwc(x_np, dtype)
    ref_a = _ref_bilinear_nchw_np(x_view.contiguous().cpu().float().numpy(), target_size[0], target_size[1], False)

    def step():
        return F.interpolate(x_view, size=target_size, mode="bilinear", align_corners=False)

    with torch.no_grad(), forbid_backend_fallbacks():
        out = step()
        jt.sync_all(True)
        assert channels_last_source(out) is not None
        np.testing.assert_allclose(out.contiguous().cpu().float().numpy(), ref_a, **_tol_for_dtype(dtype))

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, **_tol_for_dtype(dtype))

        alt_np = rng.standard_normal(shape).astype(np.float32) * 1.3
        x_nhwc.copy_(torch.tensor(np.ascontiguousarray(np.transpose(alt_np, (0, 2, 3, 1))), device="cuda", dtype=dtype))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        ref_b = _ref_bilinear_nchw_np(x_view.contiguous().cpu().float().numpy(), target_size[0], target_size[1], False)
        np.testing.assert_allclose(got_b, ref_b, **_tol_for_dtype(dtype))
        assert np.abs(got_b - got_a).max() > 1e-1


# ---------------------------------------------------------------------------
# 3. NHWC AdaptiveAvgPool2d (`avg_pool_cuda`)
# ---------------------------------------------------------------------------

@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("out_size", [(1, 1), (2, 2), (3, 3), (6, 6), (5, 7)])
def test_nhwc_adaptive_avg_pool2d_parity_and_step_capture(dtype, out_size):
    rng = np.random.default_rng(400 + out_size[0] * 10 + out_size[1])
    shape = (2, 128, 16, 16)
    x_np = rng.standard_normal(shape).astype(np.float32)
    x_view, x_nhwc = _make_nhwc(x_np, dtype)
    x_nchw = x_view.contiguous()

    def step():
        return F.adaptive_avg_pool2d(x_view, out_size)

    with torch.no_grad(), forbid_backend_fallbacks():
        ref_a = F.adaptive_avg_pool2d(x_nchw, out_size).cpu().float().numpy()
        out = step()
        jt.sync_all(True)
        if min(out_size) > 1:
            assert channels_last_source(out) is not None
        np.testing.assert_allclose(out.contiguous().cpu().float().numpy(), ref_a, **_tol_for_dtype(dtype))

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, **_tol_for_dtype(dtype))

        alt_np = rng.standard_normal(shape).astype(np.float32) * 1.4
        x_nhwc.copy_(torch.tensor(np.ascontiguousarray(np.transpose(alt_np, (0, 2, 3, 1))), device="cuda", dtype=dtype))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        ref_b = F.adaptive_avg_pool2d(x_view.contiguous(), out_size).cpu().float().numpy()
        got_b = out_b.cpu().float().numpy()
        np.testing.assert_allclose(got_b, ref_b, **_tol_for_dtype(dtype))
        assert np.abs(got_b - got_a).max() > 1e-1


# ---------------------------------------------------------------------------
# 4. Single-Pass NHWC Channels-First LayerNorm + Affine (`nhwc_channel_norm_cuda`)
# ---------------------------------------------------------------------------

def _ref_channels_first_ln_np(x_nchw, w, b, eps=1e-6, cast_dtype=np.float16):
    x64 = x_nchw.astype(np.float64)
    u = x64.mean(axis=1, keepdims=True)
    s = ((x64 - u) ** 2).mean(axis=1, keepdims=True)
    y = ((x64 - u) / np.sqrt(s + eps)).astype(cast_dtype).astype(np.float64)
    return (w.astype(np.float64)[None, :, None, None] * y + b.astype(np.float64)[None, :, None, None])


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("c", [50, 96, 192, 384, 768, 1152])
def test_nhwc_channels_first_layernorm_1pass_and_step_capture(dtype, c):
    rng = np.random.default_rng(500 + c)
    shape = (1, c, 16, 16)
    x_np = rng.standard_normal(shape).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, (c,)).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, (c,)).astype(np.float32)
    eps = 1e-6

    x_view, x_nhwc = _make_nhwc(x_np, dtype)
    w_t = torch.tensor(w_np, device="cuda", dtype=dtype)
    b_t = torch.tensor(b_np, device="cuda", dtype=dtype)
    np_cast = np.float16 if dtype == torch.float16 else np.float32

    def step():
        input_dtype = x_view.dtype
        xf = x_view.float()
        u = xf.mean(1, keepdim=True)
        s = (xf - u).pow(2).mean(1, keepdim=True)
        y = (xf - u) / torch.sqrt(s + eps)
        y = y.to(dtype=input_dtype)
        return w_t[:, None, None] * y + b_t[:, None, None]

    with torch.no_grad(), forbid_backend_fallbacks():
        out = step()
        assert channels_last_source(out) is not None
        assert out._inputs()[0]._producer_op() == "code"
        jt.sync_all(True)
        ref_a = _ref_channels_first_ln_np(
            x_view.contiguous().cpu().float().numpy(),
            w_t.cpu().float().numpy(),
            b_t.cpu().float().numpy(),
            eps=eps,
            cast_dtype=np_cast,
        )
        np.testing.assert_allclose(out.contiguous().cpu().float().numpy(), ref_a, **_tol_for_dtype(dtype))

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, **_tol_for_dtype(dtype))

        # Mutate both activation and weight in-place!
        alt_np = rng.standard_normal(shape).astype(np.float32) * 1.7
        x_nhwc.copy_(torch.tensor(np.ascontiguousarray(np.transpose(alt_np, (0, 2, 3, 1))), device="cuda", dtype=dtype))
        w_t.copy_(torch.tensor(rng.uniform(0.2, 2.0, (c,)).astype(np.float32), device="cuda", dtype=dtype))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        ref_b = _ref_channels_first_ln_np(
            x_view.contiguous().cpu().float().numpy(),
            w_t.cpu().float().numpy(),
            b_t.cpu().float().numpy(),
            eps=eps,
            cast_dtype=np_cast,
        )
        np.testing.assert_allclose(got_b, ref_b, **_tol_for_dtype(dtype))
        assert np.abs(got_b - got_a).max() > 1e-1


# ---------------------------------------------------------------------------
# 5. Split-K Guard in `cudnn_conv_epilogue` & Non-Mod-8 1x1 NHWC `conv2d`
# ---------------------------------------------------------------------------

@pytest.mark.cuda
def test_cudnn_epilogue_splitk_guard_parity_and_step_capture():
    rng = np.random.default_rng(601)
    x_np = (rng.standard_normal((1, 2816, 16, 16)) * 0.05).astype(np.float32)
    x_view, x_nhwc = _make_nhwc(x_np, torch.float16)

    conv = nn.Conv2d(2816, 512, kernel_size=3, padding=1, bias=False).cuda().half().eval()
    bn = nn.BatchNorm2d(512).cuda().half().eval()
    nn.init.normal_(conv.weight, std=0.02)
    bn.running_mean.uniform_(-0.2, 0.2)
    bn.running_var.uniform_(0.5, 1.5)
    bn.weight.uniform_(0.5, 1.5)
    bn.bias.uniform_(-0.2, 0.2)
    jt.sync_all(True)

    def step():
        return F.relu(bn(conv(x_view)))

    with torch.no_grad(), forbid_backend_fallbacks():
        # Reference via NCHW FP32
        x_f32 = x_view.contiguous().float()
        w_f32 = conv.weight.contiguous().float()
        ref_a = F.relu(
            F.batch_norm(
                F.conv2d(x_f32, w_f32, padding=1),
                bn.running_mean.float(), bn.running_var.float(),
                bn.weight.float(), bn.bias.float(), training=False, eps=bn.eps,
            )
        ).cpu().numpy()

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, atol=2e-2, rtol=2e-2)

        alt_np = (rng.standard_normal((1, 2816, 16, 16)) * 0.05).astype(np.float32)
        x_nhwc.copy_(torch.tensor(np.ascontiguousarray(np.transpose(alt_np, (0, 2, 3, 1))), device="cuda", dtype=torch.float16))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        ref_b = F.relu(
            F.batch_norm(
                F.conv2d(x_view.contiguous().float(), w_f32, padding=1),
                bn.running_mean.float(), bn.running_var.float(),
                bn.weight.float(), bn.bias.float(), training=False, eps=bn.eps,
            )
        ).cpu().numpy()
        np.testing.assert_allclose(got_b, ref_b, atol=2e-2, rtol=2e-2)
        assert np.abs(got_b - got_a).max() > 1e-2


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [True, False])
def test_non_mod8_1x1_nhwc_conv2d_returns_nchw_and_step_capture(dtype, with_bias):
    rng = np.random.default_rng(701 if with_bias else 702)
    shape = (1, 512, 32, 32)
    cout = 150
    x_np = (rng.standard_normal(shape) * 0.1).astype(np.float32)
    x_view, x_nhwc = _make_nhwc(x_np, dtype)
    w = torch.tensor((rng.standard_normal((cout, 512, 1, 1)) * 0.05).astype(np.float32), device="cuda", dtype=dtype)
    b = torch.tensor((rng.standard_normal((cout,)) * 0.1).astype(np.float32), device="cuda", dtype=dtype) if with_bias else None

    def step():
        return F.conv2d(x_view, w, b)

    with torch.no_grad(), forbid_backend_fallbacks():
        out = step()
        assert out._storage_is_contiguous()
        assert channels_last_source(out) is None
        jt.sync_all(True)
        ref_a = F.conv2d(x_view.contiguous().float(), w.float(), None if b is None else b.float()).cpu().numpy()
        np.testing.assert_allclose(out.cpu().float().numpy(), ref_a, atol=2e-2, rtol=2e-2)

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, atol=2e-2, rtol=2e-2)

        alt_np = (rng.standard_normal(shape) * 0.15).astype(np.float32)
        x_nhwc.copy_(torch.tensor(np.ascontiguousarray(np.transpose(alt_np, (0, 2, 3, 1))), device="cuda", dtype=dtype))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        ref_b = F.conv2d(x_view.contiguous().float(), w.float(), None if b is None else b.float()).cpu().numpy()
        np.testing.assert_allclose(got_b, ref_b, atol=2e-2, rtol=2e-2)
        assert np.abs(got_b - got_a).max() > 1e-2


# ---------------------------------------------------------------------------
# 6. Balanced Winograd F(4x4, 3x3) NHWC Conv2d + Fused Epilogue (`winograd_conv2d_cuda`)
# ---------------------------------------------------------------------------

@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape, cout, pad, epilogue", [
    ((1, 512, 64, 64), 512, 1, "bn_relu"),      # UPerNet FPN 3x3 + BN + ReLU
    ((1, 256, 74, 74), 256, 1, "bias_silu"),    # Non-mod-4 spatial size + bias + SiLU
    ((1, 256, 66, 66), 256, 0, "residual_relu"), # pad=0 + residual add + ReLU
])
def test_winograd_f43_conv2d_epilogue_parity_and_step_capture(dtype, shape, cout, pad, epilogue):
    from jittor.backends.cuda.kernels.nn.winograd_conv2d_cuda import try_winograd_f43_conv2d

    rng = np.random.default_rng(800 + shape[1] + shape[2] + pad)
    n, cin, h, w = shape
    oh = h + 2 * pad - 2
    ow = w + 2 * pad - 2

    x_np = (rng.standard_normal(shape) * 0.1).astype(np.float32)
    x_view, x_nhwc = _make_nhwc(x_np, dtype)
    w_oihw = torch.tensor(
        (rng.standard_normal((cout, cin, 3, 3)) * (0.5 / np.sqrt(cin * 9))).astype(np.float32),
        device="cuda", dtype=dtype,
    )
    w_ohwi = w_oihw.permute(0, 2, 3, 1).contiguous()

    scale_t = bias_t = res_nhwc = None
    act = ""
    if epilogue == "bn_relu":
        scale_t = torch.tensor(rng.uniform(0.5, 1.5, (cout,)).astype(np.float32), device="cuda", dtype=torch.float32)
        bias_t = torch.tensor(rng.uniform(-0.2, 0.2, (cout,)).astype(np.float32), device="cuda", dtype=torch.float32)
        act = "relu"
    elif epilogue == "bias_silu":
        bias_t = torch.tensor(rng.uniform(-0.2, 0.2, (cout,)).astype(np.float32), device="cuda", dtype=dtype)
        act = "silu"
    elif epilogue == "residual_relu":
        res_np = (rng.standard_normal((n, cout, oh, ow)) * 0.1).astype(np.float32)
        _, res_nhwc = _make_nhwc(res_np, dtype)
        act = "relu"

    def _ref_np():
        y = F.conv2d(x_view.contiguous().float(), w_ohwi.permute(0, 3, 1, 2).contiguous().float(), padding=pad)
        if scale_t is not None:
            y = y * scale_t.float().view(1, cout, 1, 1)
        if bias_t is not None:
            y = y + bias_t.float().view(1, cout, 1, 1)
        if res_nhwc is not None:
            y = y + res_nhwc.permute(0, 3, 1, 2).contiguous().float()
        if act == "relu":
            y = F.relu(y)
        elif act == "silu":
            y = F.silu(y)
        return y.cpu().numpy()

    def step():
        res = try_winograd_f43_conv2d(
            x_nhwc, w_ohwi,
            x_nchw=False, w_oihw=False,
            stride=(1, 1), padding=(pad, pad), dilation=(1, 1),
            scale=scale_t, bias=bias_t, residual=res_nhwc, act=act,
        )
        assert res is not None, "Expected Winograd F(4x4, 3x3) path to engage"
        return res[0]

    tol = dict(atol=3e-2, rtol=3e-2) if dtype == torch.bfloat16 else dict(atol=1e-2, rtol=2e-2)

    with torch.no_grad(), forbid_backend_fallbacks():
        out = step()
        assert channels_last_source(out) is not None
        jt.sync_all(True)
        ref_a = _ref_np()
        np.testing.assert_allclose(out.contiguous().cpu().float().numpy(), ref_a, **tol)

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_a = compiled()
            jt.sync_all(True)
        got_a = out_a.cpu().float().numpy()
        np.testing.assert_allclose(got_a, ref_a, **tol)

        # In-place input mutation check under StepCapture replay
        alt_x = (rng.standard_normal(shape) * 0.12).astype(np.float32)
        x_nhwc.copy_(torch.tensor(np.ascontiguousarray(np.transpose(alt_x, (0, 2, 3, 1))), device="cuda", dtype=dtype))
        torch.compiler.cudagraph_mark_step_begin()
        out_b = compiled()
        jt.sync_all(True)
        got_b = out_b.cpu().float().numpy()
        ref_b = _ref_np()
        np.testing.assert_allclose(got_b, ref_b, **tol)
        assert np.abs(got_b - got_a).max() > 1e-2

        # In-place weight mutation check (must invalidate cached U filter transform!)
        alt_w = (rng.standard_normal((cout, cin, 3, 3)) * (0.5 / np.sqrt(cin * 9))).astype(np.float32)
        w_ohwi.copy_(torch.tensor(np.ascontiguousarray(np.transpose(alt_w, (0, 2, 3, 1))), device="cuda", dtype=dtype))
        jt.sync_all(True)
        out_c = step()
        jt.sync_all(True)
        got_c = out_c.contiguous().cpu().float().numpy()
        ref_c = _ref_np()
        np.testing.assert_allclose(got_c, ref_c, **tol)
        assert np.abs(got_c - got_b).max() > 1e-2


@pytest.mark.cuda
def test_ssm_scan_fp16_state_rounding_bmm_attrs_and_mul_order():
    from jittor.backends.cuda.kernels.nn.ssm_scan_cuda import try_linear_scan_stack

    bmm = jt.compile_extern.cublas_ops.cublas_batched_matmul

    def _scan_rows(a, u, c, h, trans_a=False, trans_b=False, alpha=1.0):
        rows = []
        for t in range(4):
            h = a[:, :, t, :] * h + u[:, :, t, :]
            rows.append(bmm(h, c[:, t, :].unsqueeze(-1), trans_a, trans_b, alpha)[:, :, 0])
        return rows

    # 1. FP16 recurrent state must round between timesteps.
    with jt.flag_scope(no_grad=1, amp_reg=0, auto_flush_ops=0):
        a = jt.ones((1, 2, 4, 2), dtype="float16")
        u = jt.full((1, 2, 4, 2), 2**-12, dtype="float16")
        c = jt.array(np.array([[[1, 0]] * 4], dtype=np.float16))
        h = jt.ones((1, 2, 2), dtype="float16")
        out = try_linear_scan_stack(_scan_rows(a, u, c, h), 2)
        assert out is not None
        np.testing.assert_array_equal(out.float32().numpy(), np.ones((1, 2, 4), dtype=np.float32))

    # 2. Transposed or scaled BMM projections must decline fusion.
    with jt.flag_scope(no_grad=1, amp_reg=0, auto_flush_ops=0):
        a = jt.ones((1, 2, 4, 2), dtype="float32")
        u = jt.zeros((1, 2, 4, 2), dtype="float32")
        c = jt.array(np.array([[[1, 0]] * 4], dtype=np.float32))
        h = jt.array(np.array([[[1, 2], [3, 4]]], dtype=np.float32))
        assert try_linear_scan_stack(_scan_rows(a, u, c, h, trans_a=True), 2) is None
        assert try_linear_scan_stack(_scan_rows(a, u, c, h, alpha=2.0), 2) is None

    # 3. Discretization multiply tree association must be preserved.
    with jt.flag_scope(no_grad=1, amp_reg=0, auto_flush_ops=0):
        sh = (1, 2, 4, 2)
        ap = jt.array(np.zeros((2, 2), dtype=np.float32))
        dt = jt.array(np.full((1, 2, 4), 2.0**100, dtype=np.float32))
        x = jt.array(np.full((1, 2, 4), 2.0**-100, dtype=np.float32))
        bp = jt.array(np.full((1, 4, 2), 2.0**50, dtype=np.float32))
        dt4 = dt.reshape((1, 2, 4, 1)).broadcast(sh)
        x4 = x.reshape((1, 2, 4, 1)).broadcast(sh)
        b4 = bp.reshape((1, 1, 4, 2)).broadcast(sh)
        a = jt.exp(ap.reshape((1, 2, 1, 2)).broadcast(sh) * dt4)
        u = (dt4 * x4) * b4
        c = jt.ones((1, 4, 2), dtype="float32")
        h = jt.zeros((1, 2, 2), dtype="float32")
        out = try_linear_scan_stack(_scan_rows(a, u, c, h), 2)
        assert out is not None
        np.testing.assert_allclose(out.numpy()[0, :, 0], [2.0**51, 2.0**51], rtol=1e-5)

        # Sibling: (B * x) * dt where B * x cancels before multiplying dt.
        dt_s = jt.array(np.full((1, 2, 4), 2.0**50, dtype=np.float32))
        x_s = jt.array(np.full((1, 2, 4), 2.0**-100, dtype=np.float32))
        bp_s = jt.array(np.full((1, 4, 2), 2.0**100, dtype=np.float32))
        dt4_s = dt_s.reshape((1, 2, 4, 1)).broadcast(sh)
        x4_s = x_s.reshape((1, 2, 4, 1)).broadcast(sh)
        b4_s = bp_s.reshape((1, 1, 4, 2)).broadcast(sh)
        a_s = jt.exp(ap.reshape((1, 2, 1, 2)).broadcast(sh) * dt4_s)
        u_s = (b4_s * x4_s) * dt4_s
        out_s = try_linear_scan_stack(_scan_rows(a_s, u_s, c, h), 2)
        assert out_s is not None
        # A and C were materialized by reading the first result. The second
        # multiplication order must still use the six-input selective kernel.
        assert out_s._producer_op() == "code" and len(out_s._inputs()) == 6
        np.testing.assert_allclose(out_s.numpy()[0, :, 0], [2.0**51, 2.0**51], rtol=1e-5)


@pytest.mark.cuda
def test_ssm_scan_materialized_projection_requires_one_regular_allocation():
    from _helpers.capability import require_accelerator
    from jittor.backends.cuda.kernels.nn.ssm_scan_cuda import try_linear_scan_stack

    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, no_grad=1, amp_reg=0, auto_flush_ops=0), forbid_backend_fallbacks():
        bmm = jt.compile_extern.cublas_ops.cublas_batched_matmul
        packed = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
        c = jt.array(packed).sync()
        other = jt.array(packed + 100).sync()
        a = jt.ones((1, 2, 4, 2))
        u = jt.ones((1, 2, 4, 2))

        def scan(projections):
            h = jt.zeros((1, 2, 2))
            rows = []
            for t, projection in enumerate(projections):
                h = a[:, :, t, :] * h + u[:, :, t, :]
                rows.append(bmm(h, projection.unsqueeze(-1), False, False, 1.)[:, :, 0])
            return try_linear_scan_stack(rows, 2)

        # The two selected columns have a nonzero base and a gap between rows.
        columns = [c[:, t, 1:3] for t in range(4)]
        assert scan([columns[0], other[:, 1, 1:3], *columns[2:]]) is None
        assert scan([columns[0], columns[2], columns[1], columns[3]]) is None
        out = scan(columns)
        assert out is not None
        assert out.sync().location() == "device"
        expected = packed[:, :, 1:3].sum(-1) * np.arange(1, 5)
        np.testing.assert_array_equal(out.numpy(), np.stack([expected, expected], axis=1))


@pytest.mark.cuda
def test_ssm_scan_completed_parameter_needs_dense_state_and_invariant_batch_and_time():
    from _helpers.capability import require_accelerator
    from jittor.backends.cuda.kernels.nn.ssm_scan_cuda import _try_match_discretized

    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, no_grad=1, amp_reg=0, auto_flush_ops=0), forbid_backend_fallbacks():
        shape = (2, 3, 6, 4)
        values = np.arange(12, dtype=np.float32).reshape(1, 3, 1, 4)
        param = jt.array(values).sync()

        def match(expanded):
            dt = jt.ones((2, 3, 6)).reshape(2, 3, 6, 1).broadcast(shape)
            x = jt.full((2, 3, 6), 0.5, dtype="float32").reshape(2, 3, 6, 1).broadcast(shape)
            b = jt.ones((2, 6, 4)).reshape(2, 1, 6, 4).broadcast(shape)
            return _try_match_discretized(jt.exp(expanded * dt), (b * x) * dt, *shape)

        completed = param.broadcast(shape)
        assert completed.is_finished and not completed._producer_op()
        fused = match(completed)
        assert fused is not None and fused["mul_order"] == 2
        assert fused["a_param"]._same_step_storage(param)
        np.testing.assert_array_equal(fused["a_param"].numpy(), values)

        # Neither a varying axis nor an arbitrary slice can be flattened as A[d, n].
        for sizes in ((2, 3, 1, 4), (1, 3, 6, 4), (1, 3, 1, 5)):
            data = np.arange(np.prod(sizes), dtype=np.float32).reshape(sizes)
            operand = jt.array(data).sync()
            assert match(operand[:, :, :, :4].broadcast(shape)) is None
        shifted = jt.array(np.arange(16, dtype=np.float32).reshape(1, 4, 1, 4)).sync()
        assert match(shifted[:, 1:, :, :].broadcast(shape)) is None
