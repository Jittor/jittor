"""Regression tests for Wave 49D Diffusion UNet & GroupNorm/Conv optimizations.

Covers:
1. Vectorized NHWC & NCHW GroupNorm (+ fused SiLU) in float16/bfloat16/float32,
   including split-group channel widths (cpg=10), single-segment fused path,
   multi-segment path, C++ fast-module multi-step invocation (`py_module_call.cc`
   calling `_group_norm_nhwc_source` without dtype), and NCHW backward parity.
2. Inference FP16/BF16 cuDNN Frontend `conv2d + bias` epilogue fusion (including
   benchmarked HeurMode B/A selection under `keep_graph == 2`) and preservation
   of channels-last layout and activation fusion.
3. Vectorized 128-bit NHWC & NCHW `nearest` 2x upsample (forward and
   zero-atomic backward, aligned and unaligned widths).
4. Generalized FP32 FlashAttention-2 (`32 <= D <= 64, D % 4 == 0`) forward and
   backward, including `split_q` cross-attention backward (`Lq >> Lk`).
5. Strict-FP32 `cudnn_conv_backward_w` Winograd Nonfused vs backend autotuning
   under `keep_graph == 2` (and `MODE_B + MODE_A` candidate search).
"""

import contextlib
import unittest

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import jittor as jt

from _helpers import capability
from _helpers.sdpa_reference import reference as sdpa_reference
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.cuda.kernels.nn import fused_attention_f32_cuda as _attn_kernel
from jittor.nn.functional._layout import channels_last_source, channels_last_view

pytestmark = pytest.mark.cuda


def _gn_reference(x, num_groups, weight, bias, eps, silu=False):
    x64 = x.astype(np.float64)
    n, c, h, w = x64.shape
    g = num_groups
    xg = x64.reshape(n, g, c // g, h, w)
    mean = xg.mean(axis=(2, 3, 4), keepdims=True)
    var = ((xg - mean) ** 2).mean(axis=(2, 3, 4), keepdims=True)
    xhat = (xg - mean) / np.sqrt(var + eps)
    y = xhat.reshape(n, c, h, w) * weight.astype(np.float64).reshape(1, c, 1, 1)
    y = y + bias.astype(np.float64).reshape(1, c, 1, 1)
    if silu:
        y = y / (1.0 + np.exp(-y))
    return y


@unittest.skipUnless(
    capability.check_accelerator("cuda", backend=jt).enabled,
    "needs a real CUDA runtime",
)
class TestWave49DiffusionUNet(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.scope.enter_context(forbid_backend_fallbacks())
        self.addCleanup(self.scope.close)
        mask_cache = _attn_kernel._LAST_MASK[:]
        self.addCleanup(lambda: _attn_kernel._LAST_MASK.__setitem__(slice(None), mask_cache))

    def test_group_norm_nhwc_vectorized_all_dtypes_and_cpp_fast_path(self):
        rng = np.random.default_rng(4901)
        configs = [
            # (N, C, H, W, G, dtype, tol, silu)
            (1, 512, 64, 64, 32, torch.float16, 6e-3, True),    # VAE 64x64 cpg=16
            (1, 128, 128, 128, 32, torch.float16, 6e-3, False), # VAE 128x128 cpg=4
            (2, 320, 32, 32, 32, torch.float16, 6e-3, True),    # UNet cpg=10 split-group!
            (2, 1280, 8, 8, 32, torch.float16, 6e-3, True),     # UNet single-segment fused!
            (2, 320, 16, 16, 32, torch.bfloat16, 3e-2, True),   # BF16 split-group
            (2, 256, 32, 32, 32, torch.float32, 1e-4, True),    # FP32 NHWC vec4
        ]
        for n, c, h, w, g, dtype, tol, use_silu in configs:
            xa = rng.normal(0.1, 0.7, (n, c, h, w)).astype(np.float32)
            wa = rng.normal(1.0, 0.2, (c,)).astype(np.float32)
            ba = rng.normal(0.0, 0.2, (c,)).astype(np.float32)
            ref = _gn_reference(xa, g, wa, ba, 1e-5, silu=use_silu)

            gn = torch.nn.GroupNorm(g, c, eps=1e-5).cuda().to(dtype).eval()
            outer = torch.nn.Module()
            outer.gn = gn

            def _run_block(raw_nhwc, _gn=gn, _silu=use_silu):
                x_view = channels_last_view(raw_nhwc)
                y = _gn(x_view)
                if _silu:
                    y = F.silu(y)
                self.assertIsNotNone(
                    channels_last_source(y),
                    f"NHWC layout dropped for {(n, c, h, w, g, dtype, _silu)}",
                )
                return y.contiguous()

            outer.forward = _run_block
            with torch.no_grad():
                gn.weight.copy_(torch.from_numpy(wa).to(device="cuda", dtype=dtype))
                gn.bias.copy_(torch.from_numpy(ba).to(device="cuda", dtype=dtype))
                x_nhwc_raw = torch.from_numpy(
                    np.ascontiguousarray(xa.transpose(0, 2, 3, 1))
                ).to(device="cuda", dtype=dtype)
                # Run 3 iterations: iter 0 runs Python `_group_norm_nhwc`, iter 1
                # runs C++ `py_module_call.cc:group_norm_inference` (`_group_norm_nhwc_source`)
                # during submodule dispatch, and iter 2 verifies replay parity.
                for _ in range(3):
                    y = outer(x_nhwc_raw)
                    got = y.float().cpu().numpy()
                    err = float(np.max(np.abs(got - ref)))
                    self.assertLess(
                        err, tol,
                        f"NHWC GroupNorm mismatch for {(n, c, h, w, g, dtype, use_silu)}: err={err}",
                    )

    def test_group_norm_nchw_vectorized_fwd_and_bwd(self):
        rng = np.random.default_rng(4902)
        for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 6e-3), (torch.bfloat16, 3e-2)):
            n, c, h, w, g = 2, 64, 16, 16, 16
            xa = rng.normal(0.0, 0.8, (n, c, h, w)).astype(np.float32)
            wa = rng.normal(1.0, 0.2, (c,)).astype(np.float32)
            ba = rng.normal(0.0, 0.2, (c,)).astype(np.float32)
            ref = _gn_reference(xa, g, wa, ba, 1e-5, silu=True)
            with torch.no_grad():
                x = torch.from_numpy(xa).to(device="cuda", dtype=dtype)
                wt = torch.from_numpy(wa).to(device="cuda", dtype=dtype)
                bi = torch.from_numpy(ba).to(device="cuda", dtype=dtype)
                y = F.silu(F.group_norm(x, g, wt, bi, 1e-5))
                err = float(np.max(np.abs(y.float().cpu().numpy() - ref)))
                self.assertLess(err, tol, f"NCHW GroupNorm+SiLU mismatch {dtype}: {err}")

        # Verify FP32 NCHW GroupNorm+SiLU backward against autograd reference.
        n, c, h, w, g = 4, 32, 16, 16, 8
        xa = rng.normal(0.0, 0.6, (n, c, h, w)).astype(np.float32)
        wa = rng.normal(1.0, 0.2, (c,)).astype(np.float32)
        ba = rng.normal(0.0, 0.2, (c,)).astype(np.float32)
        gya = rng.normal(0.0, 0.5, (n, c, h, w)).astype(np.float32)

        x = torch.from_numpy(xa).cuda().requires_grad_(True)
        wt = torch.from_numpy(wa).cuda().requires_grad_(True)
        bi = torch.from_numpy(ba).cuda().requires_grad_(True)
        gy = torch.from_numpy(gya).cuda()
        y = F.silu(F.group_norm(x, g, wt, bi, 1e-5))
        y.backward(gy)

        # Pure tensor reference (bypasses fused CUDA kernel via reshape math)
        xr = torch.from_numpy(xa).cuda().requires_grad_(True)
        wtr = torch.from_numpy(wa).cuda().requires_grad_(True)
        bir = torch.from_numpy(ba).cuda().requires_grad_(True)
        xg = xr.reshape(n, g, -1)
        m = xg.mean(dim=2, keepdim=True)
        v = ((xg - m) ** 2).mean(dim=2, keepdim=True)
        xhat = ((xg - m) * torch.rsqrt(v + 1e-5)).reshape(n, c, h, w)
        yr = F.silu(xhat * wtr.reshape(1, c, 1, 1) + bir.reshape(1, c, 1, 1))
        yr.backward(gy)

        self.assertLess(float((x.grad - xr.grad).abs().max().item()), 5e-4)
        self.assertLess(float((wt.grad - wtr.grad).abs().max().item()), 5e-4)
        self.assertLess(float((bi.grad - bir.grad).abs().max().item()), 5e-4)

    def test_cudnn_conv_bias_epilogue_inference_and_keep_graph(self):
        rng = np.random.default_rng(4903)
        for dtype, tol in ((torch.float16, 2e-2), (torch.bfloat16, 6e-2)):
            conv = torch.nn.Conv2d(64, 128, 3, padding=1, bias=True).cuda().to(dtype)
            xa = rng.normal(0.0, 0.5, (2, 64, 32, 32)).astype(np.float32)
            with torch.no_grad():
                x = torch.from_numpy(xa).to(device="cuda", dtype=dtype)
                ref = F.conv2d(
                    x.float(), conv.weight.float(), conv.bias.float(), padding=1
                ).cpu().numpy()
                ref_silu = ref / (1.0 + np.exp(-ref))

                # Plain conv + bias (NHWC epilogue)
                y1 = conv(x)
                self.assertIsNotNone(channels_last_source(y1))
                err1 = float(np.max(np.abs(y1.contiguous().float().cpu().numpy() - ref)))
                self.assertLess(err1, tol, f"conv+bias epilogue mismatch {dtype}: {err1}")

                # Upgraded conv + bias + silu epilogue
                y2 = F.silu(conv(x))
                self.assertIsNotNone(channels_last_source(y2))
                err2 = float(np.max(np.abs(y2.contiguous().float().cpu().numpy() - ref_silu)))
                self.assertLess(err2, tol, f"conv+bias+silu epilogue mismatch {dtype}: {err2}")

                # Benchmarked epilogue path under keep_graph == 2
                with jt.flag_scope(keep_graph=2):
                    y3 = conv(x)
                    err3 = float(np.max(np.abs(y3.contiguous().float().cpu().numpy() - ref)))
                    self.assertLess(err3, tol, f"benchmarked conv+bias mismatch {dtype}: {err3}")

    def test_nearest2x_nhwc_and_nchw_fwd_bwd(self):
        rng = np.random.default_rng(4904)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for shape in ((2, 64, 16, 16), (1, 24, 9, 7)):
                xa = rng.normal(0.0, 1.0, shape).astype(np.float32)
                x = torch.from_numpy(xa).to(device="cuda", dtype=dtype)
                ref = x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

                with torch.no_grad():
                    y_nchw = F.interpolate(x, scale_factor=2, mode="nearest")
                    self.assertEqual(float((y_nchw.float() - ref.float()).abs().max().item()), 0.0)

                    x_nhwc_raw = x.permute(0, 2, 3, 1).contiguous()
                    y_nhwc = F.interpolate(channels_last_view(x_nhwc_raw), scale_factor=2, mode="nearest")
                    self.assertIsNotNone(channels_last_source(y_nhwc))
                    self.assertEqual(
                        float((y_nhwc.contiguous().float() - ref.float()).abs().max().item()),
                        0.0,
                    )

        # NCHW forward + zero-atomic backward for both aligned (W%4==0) and unaligned W
        for shape in ((2, 32, 16, 16), (2, 16, 7, 9)):
            n, c, h, w = shape
            x = torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True)
            dy = torch.randn((n, c, h * 2, w * 2), device="cuda", dtype=torch.float32)
            y = F.interpolate(x, scale_factor=2, mode="nearest")
            y.backward(dy)
            ref_dx = dy.reshape(n, c, h, 2, w, 2).sum(dim=(3, 5))
            self.assertLess(float((x.grad - ref_dx).abs().max().item()), 1e-5)

    def test_fused_attention_f32_d40_and_split_q_parity(self):
        rng = np.random.default_rng(4905)
        cases = [
            (2, 8, 256, 256, 40, False),  # SD1.5 self-attn D=40
            (2, 8, 512, 77, 40, False),   # SD1.5 cross-attn D=40 (split_q > 1)
            (2, 8, 512, 61, 40, False),   # single_k_block + split_q > 1
            (2, 8, 256, 256, 40, True),   # causal D=40
            (2, 8, 256, 256, 48, False),  # D=48
            (2, 8, 512, 77, 64, False),   # D=64 cross-attn (split_q > 1)
            (2, 8, 256, 256, 32, False),  # D=32
        ]
        for b, h, lq, lk, d, causal in cases:
            qa = rng.normal(0.0, 0.25, (b, h, lq, d)).astype(np.float32)
            ka = rng.normal(0.0, 0.25, (b, h, lk, d)).astype(np.float32)
            va = rng.normal(0.0, 0.25, (b, h, lk, d)).astype(np.float32)
            cot = rng.normal(0.0, 0.25, (b, h, lq, d)).astype(np.float32)
            expected = sdpa_reference(qa, ka, va, None, causal, cot)

            q = torch.from_numpy(qa).cuda().requires_grad_(True)
            k = torch.from_numpy(ka).cuda().requires_grad_(True)
            v = torch.from_numpy(va).cuda().requires_grad_(True)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            out.backward(torch.from_numpy(cot).cuda())

            for label, got, want in (
                ("out", out.detach().cpu().numpy(), expected[0]),
                ("dq", q.grad.cpu().numpy(), expected[1]),
                ("dk", k.grad.cpu().numpy(), expected[2]),
                ("dv", v.grad.cpu().numpy(), expected[3]),
            ):
                err = float(np.max(np.abs(got - want)))
                self.assertLess(
                    err, 5e-4,
                    f"F32 SDPA {label} mismatch for {(b, h, lq, lk, d, causal)}: err={err}",
                )

    def test_strict_fp32_conv_bwd_w_winograd_keep_graph_parity(self):
        rng = np.random.default_rng(4906)
        xa = rng.normal(0.0, 0.4, (4, 128, 32, 32)).astype(np.float32)
        wa = rng.normal(0.0, 0.1, (128, 128, 3, 3)).astype(np.float32)
        ba = rng.normal(0.0, 0.1, (128,)).astype(np.float32)
        gya = rng.normal(0.0, 0.3, (4, 128, 32, 32)).astype(np.float32)

        def _run_step(kg):
            x = torch.from_numpy(xa).cuda().requires_grad_(True)
            w = torch.from_numpy(wa).cuda().requires_grad_(True)
            b = torch.from_numpy(ba).cuda().requires_grad_(True)
            gy = torch.from_numpy(gya).cuda()
            with jt.flag_scope(keep_graph=kg):
                y = F.conv2d(x, w, b, stride=1, padding=1)
                y.backward(gy)
                return (
                    y.detach().cpu().numpy(),
                    x.grad.cpu().numpy(),
                    w.grad.cpu().numpy(),
                    b.grad.cpu().numpy(),
                )

        # Compare eager (prefer_winograd) vs keep_graph==2 (benchmarked MODE_B+MODE_A vs Winograd)
        ref_y, ref_dx, ref_dw, ref_db = _run_step(0)
        kg_y, kg_dx, kg_dw, kg_db = _run_step(2)
        self.assertLess(float(np.max(np.abs(kg_y - ref_y))), 5e-4)
        self.assertLess(float(np.max(np.abs(kg_dx - ref_dx))), 5e-4)
        self.assertLess(float(np.max(np.abs(kg_dw - ref_dw))), 5e-3)
        self.assertLess(float(np.max(np.abs(kg_db - ref_db))), 5e-4)

    def test_conv2d_epilogue_not_truncated_by_auto_flush_in_zero_arg_closure(self):
        torch.manual_seed(4907)
        # Build >150 ops (> default auto_flush_ops=128) with residual blocks ending
        # in a channels-last conv2d+bias view so StepCapture's `_dense(output)`
        # creates a ContiguousOp.
        class DeepConvNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cin = torch.nn.Conv2d(4, 32, 3, padding=1, bias=True)
                self.blocks = torch.nn.ModuleList(
                    [torch.nn.Conv2d(32, 32, 3, padding=1, bias=True) for _ in range(36)]
                )
                self.cout = torch.nn.Conv2d(32, 4, 3, padding=1, bias=True)

            def forward(self, x):
                h = self.cin(x)
                for conv in self.blocks:
                    h = h + 0.05 * conv(F.silu(h))
                return self.cout(h)

        net = DeepConvNet().cuda().half().eval()
        x = torch.randn(1, 4, 16, 16, device="cuda", dtype=torch.float16)
        x2 = torch.randn(1, 4, 16, 16, device="cuda", dtype=torch.float16)

        with torch.no_grad():
            ref1 = net(x).clone()
            ref2 = net(x2).clone()
            self.assertGreater(float((ref1 - ref2).abs().max().item()), 1e-1)

            compiled = torch.compile(lambda: net(x), mode="reduce-overhead")
            for _ in range(6):
                out1 = compiled()
            torch.cuda.synchronize()
            out1_snap = out1.clone()
            self.assertLess(float((out1_snap - ref1).abs().max().item()), 5e-2)

            x.copy_(x2)
            out2 = compiled()
            torch.cuda.synchronize()
            self.assertGreater(float((out1_snap - out2).abs().max().item()), 1e-1)
            self.assertLess(float((out2 - ref2).abs().max().item()), 5e-2)


if __name__ == "__main__":
    unittest.main()
