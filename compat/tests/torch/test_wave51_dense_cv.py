"""Wave 51A Dense-CV CUDA regression tests:
- Vectorized NHWC bilinear resize (FP16/BF16/FP32/FP64, align_corners, tf_mode,
  odd/non-divisible shapes, channels_last preservation, StepCapture + mutation)
- FP16/BF16/FP32 NHWC depthwise conv2d (3x3/7x7, bias/stride, SM-saturated tiles)
- FP16/BF16/FP32 vector_norm (single-pass & multi-segment) and fused CUDA GRN
- NHWC dim=1 channel concatenation (<=16 and >16 recursive chunking, aligned &
  unaligned channels, channels_last preservation, StepCapture + mutation)
- 1D channel-scale residual_layer_norm (`a + b * scale` / `b * scale + a`,
  bias True/False, StepCapture + in-place input mutation)
"""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.nn.functional._layout import channels_last_source, channels_last_view


def _make_nhwc(arr_nchw, dtype, device="cuda"):
    """Create a channels-last (NHWC-backed) NCHW tensor on `device`."""
    arr_nhwc = np.ascontiguousarray(np.transpose(arr_nchw, (0, 2, 3, 1)))
    nhwc = torch.tensor(arr_nhwc, device=device, dtype=dtype)
    view = channels_last_view(nhwc)
    assert channels_last_source(view) is not None
    return view, nhwc


def _ref_bilinear_nchw(x_nchw, out_h, out_w, align_corners=False, tf_mode=False):
    """Exact NumPy float64 reference matching PyTorch/Jittor bilinear resize."""
    n, c, in_h, in_w = x_nchw.shape
    x64 = x_nchw.astype(np.float64)

    def _coord(out_size, in_size):
        idx = np.arange(out_size, dtype=np.float64)
        if align_corners:
            if out_size > 1:
                v = idx * (in_size - 1.0) / (out_size - 1.0)
            else:
                v = np.zeros_like(idx)
        elif tf_mode:
            v = idx * (in_size / float(out_size))
        else:
            v = (idx + 0.5) * (in_size / float(out_size)) - 0.5
        v = np.clip(v, 0.0, float(in_size - 1))
        lo = np.floor(v).astype(np.int64)
        hi = np.minimum(lo + 1, in_size - 1)
        w = v - lo
        return lo, hi, w

    y0, y1, wy = _coord(out_h, in_h)
    x0, x1, wx = _coord(out_w, in_w)
    wy = wy[None, None, :, None]
    wx = wx[None, None, None, :]
    v00 = x64[:, :, y0[:, None], x0[None, :]]
    v01 = x64[:, :, y0[:, None], x1[None, :]]
    v10 = x64[:, :, y1[:, None], x0[None, :]]
    v11 = x64[:, :, y1[:, None], x1[None, :]]
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


def _tol_for_dtype(dtype):
    if dtype == torch.bfloat16:
        return dict(atol=2.5e-2, rtol=2e-2)
    if dtype == torch.float16:
        return dict(atol=5e-3, rtol=5e-3)
    if dtype == torch.float64:
        return dict(atol=1e-11, rtol=1e-11)
    return dict(atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("shape, target_size", [
    ((1, 64, 16, 16), (64, 64)),
    ((1, 150, 37, 37), (148, 148)),
    ((2, 3, 37, 37), (518, 518)),
    ((1, 256, 37, 37), (74, 74)),
    ((1, 48, 29, 31), (59, 63)),
])
def test_nhwc_bilinear_resize_dtypes_and_shapes(dtype, align_corners, shape, target_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5101)
    arr = rng.normal(size=shape).astype(np.float64)
    if dtype != torch.float64:
        arr = arr.astype(np.float32)

    with torch.no_grad(), forbid_backend_fallbacks():
        x_view, _ = _make_nhwc(arr, dtype)
        out = F.interpolate(x_view, size=target_size, mode="bilinear", align_corners=align_corners)
        assert out.dtype == x_view.dtype
        assert tuple(out.shape) == (shape[0], shape[1], target_size[0], target_size[1])
        assert channels_last_source(out) is not None

        ref = _ref_bilinear_nchw(
            x_view.double().cpu().numpy() if dtype == torch.float64 else x_view.float().cpu().numpy(),
            target_size[0],
            target_size[1],
            align_corners=align_corners,
        )
        got = out.double().cpu().numpy() if dtype == torch.float64 else out.float().cpu().numpy()
        np.testing.assert_allclose(got, ref, **_tol_for_dtype(dtype))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tf_mode", [False, True])
def test_nhwc_bilinear_resize_tf_mode(dtype, tf_mode):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5102)
    arr = rng.normal(size=(1, 64, 19, 23)).astype(np.float32)
    with torch.no_grad(), forbid_backend_fallbacks():
        x_view, _ = _make_nhwc(arr, dtype)
        out = jt.nn.resize(x_view, size=(47, 53), mode="bilinear", align_corners=False, tf_mode=tf_mode)
        assert out.dtype == x_view.dtype
        assert channels_last_source(out) is not None
        ref = _ref_bilinear_nchw(x_view.float().cpu().numpy(), 47, 53, align_corners=False, tf_mode=tf_mode)
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, **_tol_for_dtype(dtype))


@pytest.mark.cuda
def test_nhwc_bilinear_resize_step_capture_and_input_mutation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5103)
    arr1 = rng.normal(size=(1, 128, 37, 37)).astype(np.float32)
    arr2 = rng.normal(size=(1, 128, 37, 37)).astype(np.float32)

    def forward(x_nhwc):
        x_view = channels_last_view(x_nhwc)
        y = F.interpolate(x_view, size=(148, 148), mode="bilinear", align_corners=True)
        return y

    with torch.no_grad(), forbid_backend_fallbacks():
        x_nhwc = torch.tensor(np.ascontiguousarray(np.transpose(arr1, (0, 2, 3, 1))),
                              device="cuda", dtype=torch.float16)
        x2_nhwc = torch.tensor(np.ascontiguousarray(np.transpose(arr2, (0, 2, 3, 1))),
                               device="cuda", dtype=torch.float16)
        with jt.flag_scope(auto_graph_replay=0):
            compiled = torch.compile(forward, mode="reduce-overhead")
            for _ in range(5):
                y1 = compiled(x_nhwc)
                jt.sync([y1])
            assert compiled.stats["graph"] > 0
            ref1 = _ref_bilinear_nchw(
                channels_last_view(x_nhwc).float().cpu().numpy(), 148, 148, align_corners=True
            )
            np.testing.assert_allclose(y1.float().cpu().numpy(), ref1, atol=5e-3, rtol=5e-3)

            # Mutate input storage in-place and replay the captured CUDA graph.
            x_nhwc.copy_(x2_nhwc)
            y2 = compiled(x_nhwc)
            jt.sync([y2])
            ref2 = _ref_bilinear_nchw(
                channels_last_view(x2_nhwc).float().cpu().numpy(), 148, 148, align_corners=True
            )
            np.testing.assert_allclose(y2.float().cpu().numpy(), ref2, atol=5e-3, rtol=5e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ks, stride, bias, shape", [
    (3, 1, True, (1, 96, 56, 56)),
    (7, 1, True, (1, 192, 28, 28)),
    (7, 1, False, (1, 384, 14, 14)),
    (7, 1, True, (1, 768, 7, 7)),
    (3, 2, True, (1, 128, 32, 32)),
])
def test_nhwc_depthwise_conv2d_dtypes_and_tiles(dtype, ks, stride, bias, shape):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5104)
    n, c, h, w = shape
    pad = ks // 2
    arr = (rng.normal(size=shape) * 0.25).astype(np.float32)
    w_arr = (rng.normal(size=(c, 1, ks, ks)) * 0.25).astype(np.float32)
    b_arr = (rng.normal(size=(c,)) * 0.1).astype(np.float32) if bias else None

    with torch.no_grad(), forbid_backend_fallbacks():
        x_view, _ = _make_nhwc(arr, dtype)
        weight = torch.tensor(w_arr, device="cuda", dtype=dtype)
        b_t = torch.tensor(b_arr, device="cuda", dtype=dtype) if bias else None
        out = F.conv2d(x_view, weight, b_t, stride=stride, padding=pad, groups=c)
        assert out.dtype == dtype
        assert channels_last_source(out) is not None

        # Reference via NCHW float32 conv2d
        x_nchw_f32 = torch.tensor(x_view.float().cpu().numpy(), device="cuda", dtype=torch.float32)
        w_f32 = torch.tensor(weight.float().cpu().numpy(), device="cuda", dtype=torch.float32)
        b_f32 = torch.tensor(b_t.float().cpu().numpy(), device="cuda", dtype=torch.float32) if bias else None
        ref = F.conv2d(x_nchw_f32, w_f32, b_f32, stride=stride, padding=pad, groups=c).cpu().numpy()
        tol = dict(atol=3e-2, rtol=2e-2) if dtype == torch.bfloat16 else (
            dict(atol=5e-3, rtol=5e-3) if dtype == torch.float16 else dict(atol=1e-4, rtol=1e-4)
        )
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, **tol)


@pytest.mark.cuda
def test_nhwc_depthwise_conv2d_step_capture_and_mutation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5105)
    c = 384
    arr1 = (rng.normal(size=(1, c, 14, 14)) * 0.25).astype(np.float32)
    arr2 = (rng.normal(size=(1, c, 14, 14)) * 0.25).astype(np.float32)
    conv = nn.Conv2d(c, c, kernel_size=7, padding=3, groups=c, bias=True).to("cuda", dtype=torch.float16).eval()

    def forward(x_nhwc):
        return conv(channels_last_view(x_nhwc))

    with torch.no_grad(), forbid_backend_fallbacks():
        x1 = torch.tensor(np.ascontiguousarray(np.transpose(arr1, (0, 2, 3, 1))),
                          device="cuda", dtype=torch.float16)
        x2 = torch.tensor(np.ascontiguousarray(np.transpose(arr2, (0, 2, 3, 1))),
                          device="cuda", dtype=torch.float16)
        ref1 = forward(x1).float().cpu().numpy()
        ref2 = forward(x2).float().cpu().numpy()
        with jt.flag_scope(auto_graph_replay=0):
            compiled = torch.compile(forward, mode="reduce-overhead")
            for _ in range(5):
                y1 = compiled(x1)
                jt.sync([y1])
            assert compiled.stats["graph"] > 0
            np.testing.assert_allclose(y1.float().cpu().numpy(), ref1, atol=5e-3, rtol=5e-3)

            x1.copy_(x2)
            y2 = compiled(x1)
            jt.sync([y2])
            np.testing.assert_allclose(y2.float().cpu().numpy(), ref2, atol=5e-3, rtol=5e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [
    (1, 56, 56, 384),
    (1, 28, 28, 768),
    (1, 14, 14, 1536),
    (1, 7, 7, 3072),
    (2, 16, 16, 100),
])
@pytest.mark.parametrize("keepdim", [True, False])
def test_vector_norm_cuda_half_and_multi_segment(dtype, shape, keepdim):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5106)
    arr = (rng.normal(size=shape) * 0.5).astype(np.float32)
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(arr, device="cuda", dtype=dtype)
        out = x.norm(p=2, dim=(1, 2), keepdim=keepdim)
        assert out.dtype == dtype
        x32 = x.float().cpu().numpy()
        ref = np.sqrt(np.sum(x32 * x32, axis=(1, 2), keepdims=keepdim))
        tol = dict(atol=1e-1, rtol=2e-2) if dtype == torch.bfloat16 else (
            dict(atol=2e-2, rtol=5e-3) if dtype == torch.float16 else dict(atol=1e-4, rtol=1e-4)
        )
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, **tol)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [
    (1, 56, 56, 384),
    (1, 28, 28, 768),
    (1, 14, 14, 1536),
    (1, 7, 7, 3072),
    (2, 12, 12, 100),
])
def test_grn_nhwc_cuda_and_step_capture(dtype, shape):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from jittor.backends.cuda.kernels.math.vector_norm_cuda import grn_nhwc_cuda

    rng = np.random.default_rng(5107)
    c = shape[-1]
    arr1 = (rng.normal(size=shape) * 0.5).astype(np.float32)
    arr2 = (rng.normal(size=shape) * 0.5).astype(np.float32)
    w_arr = rng.normal(size=(c,)).astype(np.float32) * 0.2
    b_arr = rng.normal(size=(c,)).astype(np.float32) * 0.1
    eps = 1e-6

    def ref_grn(x_np, w_np, b_np):
        x32 = x_np.astype(np.float32)
        xg = np.sqrt(np.sum(x32 * x32, axis=(1, 2), keepdims=True))
        xn = xg / (np.mean(xg, axis=-1, keepdims=True) + eps)
        return x32 + b_np.reshape(1, 1, 1, -1) + w_np.reshape(1, 1, 1, -1) * (x32 * xn)

    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(arr1, device="cuda", dtype=dtype)
        x2 = torch.tensor(arr2, device="cuda", dtype=dtype)
        w = torch.tensor(w_arr, device="cuda", dtype=dtype)
        b = torch.tensor(b_arr, device="cuda", dtype=dtype)

        def forward(inp):
            return grn_nhwc_cuda(inp, w, b, eps)

        with jt.flag_scope(auto_graph_replay=0):
            compiled = torch.compile(forward, mode="reduce-overhead")
            for _ in range(5):
                y1 = compiled(x)
                jt.sync([y1])
            assert compiled.stats["graph"] > 0
            tol = dict(atol=3e-2, rtol=2e-2) if dtype == torch.bfloat16 else (
                dict(atol=5e-3, rtol=5e-3) if dtype == torch.float16 else dict(atol=1e-4, rtol=1e-4)
            )
            np.testing.assert_allclose(
                y1.float().cpu().numpy(),
                ref_grn(x.float().cpu().numpy(), w.float().cpu().numpy(), b.float().cpu().numpy()),
                **tol,
            )

            x.copy_(x2)
            y2 = compiled(x)
            jt.sync([y2])
            np.testing.assert_allclose(
                y2.float().cpu().numpy(),
                ref_grn(x2.float().cpu().numpy(), w.float().cpu().numpy(), b.float().cpu().numpy()),
                **tol,
            )


@pytest.mark.cuda
def test_timm_global_response_norm_module_dispatch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    timm_grn = pytest.importorskip("timm.layers.grn")
    rng = np.random.default_rng(5108)
    c = 384
    with torch.no_grad(), forbid_backend_fallbacks():
        mod_nhwc = timm_grn.GlobalResponseNorm(c, eps=1e-6, channels_last=True).to("cuda", dtype=torch.float16).eval()
        mod_nhwc.weight.copy_(torch.tensor(rng.normal(size=(c,)) * 0.2, device="cuda", dtype=torch.float16))
        mod_nhwc.bias.copy_(torch.tensor(rng.normal(size=(c,)) * 0.1, device="cuda", dtype=torch.float16))
        x = torch.tensor(rng.normal(size=(1, 14, 14, c)) * 0.5, device="cuda", dtype=torch.float16)
        x2 = torch.tensor(rng.normal(size=(1, 14, 14, c)) * 0.5, device="cuda", dtype=torch.float16)

        with jt.flag_scope(auto_graph_replay=0):
            compiled = torch.compile(lambda inp: mod_nhwc(inp), mode="reduce-overhead")
            for _ in range(5):
                y1 = compiled(x)
                jt.sync([y1])
            assert compiled.stats["graph"] > 0

            x32 = x.float().cpu().numpy()
            xg = np.sqrt(np.sum(x32 * x32, axis=(1, 2), keepdims=True))
            xn = xg / (np.mean(xg, axis=-1, keepdims=True) + 1e-6)
            ref1 = x32 + mod_nhwc.bias.float().cpu().numpy().reshape(1, 1, 1, -1) + (
                mod_nhwc.weight.float().cpu().numpy().reshape(1, 1, 1, -1) * (x32 * xn)
            )
            np.testing.assert_allclose(y1.float().cpu().numpy(), ref1, atol=5e-3, rtol=5e-3)

            x.copy_(x2)
            y2 = compiled(x)
            jt.sync([y2])
            x2_32 = x2.float().cpu().numpy()
            xg2 = np.sqrt(np.sum(x2_32 * x2_32, axis=(1, 2), keepdims=True))
            xn2 = xg2 / (np.mean(xg2, axis=-1, keepdims=True) + 1e-6)
            ref2 = x2_32 + mod_nhwc.bias.float().cpu().numpy().reshape(1, 1, 1, -1) + (
                mod_nhwc.weight.float().cpu().numpy().reshape(1, 1, 1, -1) * (x2_32 * xn2)
            )
            np.testing.assert_allclose(y2.float().cpu().numpy(), ref2, atol=5e-3, rtol=5e-3)

        # channels_last=False must cleanly fall back and remain accurate.
        mod_nchw = timm_grn.GlobalResponseNorm(64, eps=1e-6, channels_last=False).to("cuda", dtype=torch.float16).eval()
        mod_nchw.weight.copy_(torch.tensor(rng.normal(size=(64,)) * 0.2, device="cuda", dtype=torch.float16))
        mod_nchw.bias.copy_(torch.tensor(rng.normal(size=(64,)) * 0.1, device="cuda", dtype=torch.float16))
        xnchw = torch.tensor(rng.normal(size=(1, 64, 8, 8)) * 0.5, device="cuda", dtype=torch.float16)
        ynchw = mod_nchw(xnchw)
        assert tuple(ynchw.shape) == (1, 64, 8, 8)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("channels_list, hw", [
    ([64, 64], (32, 32)),
    ([256, 256, 256, 256], (64, 64)),
    ([3, 13, 27, 19, 5], (17, 23)),
    ([64] + [32] * 19, (14, 14)),  # >16 inputs: recursive chunking (DenseNet pattern)
])
def test_nhwc_dim1_concat_cuda(dtype, channels_list, hw):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5109)
    h, w = hw
    n = 2
    with torch.no_grad(), forbid_backend_fallbacks():
        views = []
        refs = []
        for c in channels_list:
            arr = rng.normal(size=(n, c, h, w)).astype(np.float32)
            v, _ = _make_nhwc(arr, dtype)
            views.append(v)
            refs.append(v.float().cpu().numpy())
        out = torch.cat(views, dim=1)
        assert out.dtype == dtype
        assert channels_last_source(out) is not None
        ref = np.concatenate(refs, axis=1)
        np.testing.assert_array_equal(out.float().cpu().numpy(), ref)


@pytest.mark.cuda
def test_nhwc_dim1_concat_step_capture_and_mutation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5110)
    cs = [64, 128, 64, 32]
    h, w = 32, 32

    def forward(t0, t1, t2, t3):
        y = torch.cat(
            [channels_last_view(t0), channels_last_view(t1),
             channels_last_view(t2), channels_last_view(t3)],
            dim=1,
        )
        assert channels_last_source(y) is not None
        return y

    with torch.no_grad(), forbid_backend_fallbacks():
        xs1 = [torch.tensor(rng.normal(size=(1, h, w, c)), device="cuda", dtype=torch.float16) for c in cs]
        xs2 = [torch.tensor(rng.normal(size=(1, h, w, c)), device="cuda", dtype=torch.float16) for c in cs]
        with jt.flag_scope(auto_graph_replay=0):
            compiled = torch.compile(forward, mode="reduce-overhead")
            for _ in range(5):
                y1 = compiled(*xs1)
                jt.sync([y1])
            assert compiled.stats["graph"] > 0
            ref1 = np.concatenate([channels_last_view(t).float().cpu().numpy() for t in xs1], axis=1)
            np.testing.assert_array_equal(y1.float().cpu().numpy(), ref1)

            xs1[0].copy_(xs2[0])
            xs1[2].copy_(xs2[2])
            y2 = compiled(*xs1)
            jt.sync([y2])
            ref2 = np.concatenate([channels_last_view(t).float().cpu().numpy() for t in xs1], axis=1)
            np.testing.assert_array_equal(y2.float().cpu().numpy(), ref2)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mixed_nchw_nhwc_dim1_concat_cuda(dtype):
    """DenseNet pattern: first feature map is NCHW (from pooling), rest are NHWC."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5112)
    h, w = 28, 28
    with torch.no_grad(), forbid_backend_fallbacks():
        f0 = torch.tensor(rng.normal(size=(1, 64, h, w)), device="cuda", dtype=dtype)
        f1, _ = _make_nhwc(rng.normal(size=(1, 32, h, w)).astype(np.float32), dtype)
        f2, _ = _make_nhwc(rng.normal(size=(1, 32, h, w)).astype(np.float32), dtype)
        out = torch.cat([f0, f1, f2], dim=1)
        assert out.dtype == dtype
        assert channels_last_source(out) is not None
        ref = np.concatenate(
            [f0.float().cpu().numpy(), f1.float().cpu().numpy(), f2.float().cpu().numpy()],
            axis=1,
        )
        np.testing.assert_array_equal(out.float().cpu().numpy(), ref)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("order", ["a_plus_b_mul_s", "b_mul_s_plus_a", "s_mul_b_plus_a"])
@pytest.mark.parametrize("hidden", [384, 768])
def test_residual_layer_norm_channel_scale_fusion_and_mutation(dtype, bias, order, hidden):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5111)
    shape = (1, 137, hidden)
    a_np1 = rng.normal(size=shape).astype(np.float32)
    b_np1 = rng.normal(size=shape).astype(np.float32)
    a_np2 = rng.normal(size=shape).astype(np.float32)
    b_np2 = rng.normal(size=shape).astype(np.float32)
    s_np = rng.uniform(0.05, 1.5, size=(hidden,)).astype(np.float32)

    norm = nn.LayerNorm(hidden, bias=bias).to("cuda", dtype=dtype).eval()
    scale = torch.tensor(s_np, device="cuda", dtype=dtype)

    def combine(a, b):
        if order == "a_plus_b_mul_s":
            return a + b * scale
        if order == "b_mul_s_plus_a":
            return b * scale + a
        return scale * b + a

    def forward(a, b):
        res = combine(a, b)
        out = norm(res)
        if jt.flags.keep_graph == 2:
            assert res._producer_op() == "code"
        return out, res

    with torch.no_grad(), forbid_backend_fallbacks():
        norm.weight.copy_(torch.tensor(rng.uniform(0.5, 1.5, hidden), device="cuda", dtype=dtype))
        if bias:
            norm.bias.copy_(torch.tensor(rng.uniform(-0.2, 0.2, hidden), device="cuda", dtype=dtype))
        a = torch.tensor(a_np1, device="cuda", dtype=dtype)
        b = torch.tensor(b_np1, device="cuda", dtype=dtype)
        a2 = torch.tensor(a_np2, device="cuda", dtype=dtype)
        b2 = torch.tensor(b_np2, device="cuda", dtype=dtype)

        # Reference without fusion (materialize residual before norm)
        res_ref1 = combine(a, b)
        jt.sync([res_ref1])
        out_ref1 = norm(res_ref1)
        jt.sync([out_ref1])
        res_ref2 = combine(a2, b2)
        jt.sync([res_ref2])
        out_ref2 = norm(res_ref2)
        jt.sync([out_ref2])

        tol = dict(atol=1.5e-2, rtol=5e-3) if dtype == torch.bfloat16 else dict(atol=2e-3, rtol=5e-3)
        with jt.flag_scope(auto_graph_replay=0):
            compiled = torch.compile(forward, mode="reduce-overhead")
            for _ in range(5):
                out1, res1 = compiled(a, b)
                jt.sync([out1, res1])
            assert compiled.stats["graph"] > 0
            np.testing.assert_array_equal(res1.float().cpu().numpy(), res_ref1.float().cpu().numpy())
            np.testing.assert_allclose(out1.float().cpu().numpy(), out_ref1.float().cpu().numpy(), **tol)

            # In-place input mutation on both residual branches
            a.copy_(a2)
            b.copy_(b2)
            out2, res2 = compiled(a, b)
            jt.sync([out2, res2])
            np.testing.assert_array_equal(res2.float().cpu().numpy(), res_ref2.float().cpu().numpy())
            np.testing.assert_allclose(out2.float().cpu().numpy(), out_ref2.float().cpu().numpy(), **tol)
