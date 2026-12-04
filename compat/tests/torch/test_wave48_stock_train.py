"""Regression tests for Wave 48C stock training CUDA optimizations.

Covers:
1. Specialized D==64 FP32 FlashAttention-2 forward (`forward_d64`), fused
   `row_delta_fused`, backward (`backward_d64`), and capture-time pending
   contiguous unwrap of transposed QKV views.
2. L2-resident single-kernel NCHW BatchNorm2d statistics and backward across
   aligned (float4) and unaligned (scalar, e.g. 7x7) spatial planes, plain /
   ReLU / residual+ReLU modes, and CUDA-graph capture.
3. Capture-time (`keep_graph == 2`) cuDNN conv2d fwd/bwd_x/bwd_w plan
   autotuning under strict FP32 (`float32_cudnn_precision="highest"`).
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

pytestmark = pytest.mark.cuda


def _bn_reference(x, weight, bias, eps, grad_y, act="", residual=None):
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64).reshape(1, -1, 1, 1)
    b64 = bias.astype(np.float64).reshape(1, -1, 1, 1)
    gy64 = grad_y.astype(np.float64)
    mean = x64.mean(axis=(0, 2, 3), keepdims=True)
    var = ((x64 - mean) ** 2).mean(axis=(0, 2, 3), keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (x64 - mean) * rstd
    z = xhat * w64 + b64
    if residual is not None:
        z = z + residual.astype(np.float64)
    if act == "relu":
        y = np.maximum(z, 0.0)
        dy = np.where(z > 0.0, gy64, 0.0)
    else:
        y = z
        dy = gy64
    n = x64.shape[0] * x64.shape[2] * x64.shape[3]
    db = dy.sum(axis=(0, 2, 3))
    dw = (dy * xhat).sum(axis=(0, 2, 3))
    dxhat = dy * w64
    dx = (rstd / n) * (
        n * dxhat
        - dxhat.sum(axis=(0, 2, 3), keepdims=True)
        - xhat * (dxhat * xhat).sum(axis=(0, 2, 3), keepdims=True)
    )
    dr = dy if residual is not None else None
    return y, mean.reshape(-1), var.reshape(-1), dx, dw, db, dr


@unittest.skipUnless(
    capability.check_accelerator("cuda", backend=jt).enabled,
    "needs a real CUDA runtime",
)
class TestWave48StockTrain(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.scope.enter_context(forbid_backend_fallbacks())
        self.addCleanup(self.scope.close)
        mask_cache = _attn_kernel._LAST_MASK[:]
        self.addCleanup(lambda: _attn_kernel._LAST_MASK.__setitem__(slice(None), mask_cache))

    def test_attention_d64_vit_capture_and_pending_contiguous_unwrap(self):
        rng = np.random.default_rng(4801)
        b, lq, h, d = 4, 197, 12, 64
        qa = rng.normal(0.0, 0.25, (b, lq, h, d)).astype(np.float32)
        ka = rng.normal(0.0, 0.25, (b, lq, h, d)).astype(np.float32)
        va = rng.normal(0.0, 0.25, (b, lq, h, d)).astype(np.float32)
        cot = rng.normal(0.0, 0.25, (b, lq, h, d)).astype(np.float32)

        expected = sdpa_reference(
            qa.transpose(0, 2, 1, 3),
            ka.transpose(0, 2, 1, 3),
            va.transpose(0, 2, 1, 3),
            None,
            False,
            cot.transpose(0, 2, 1, 3),
        )
        expected = [arr.transpose(0, 2, 1, 3) for arr in expected]

        def step(q_in, k_in, v_in, dout):
            # Matches HuggingFace sdpa_attention_forward calling .contiguous()
            # on transposed Q/K/V and on the output after transpose(1, 2).
            qh = q_in.transpose(1, 2).contiguous()
            kh = k_in.transpose(1, 2).contiguous()
            vh = v_in.transpose(1, 2).contiguous()
            out = F.scaled_dot_product_attention(qh, kh, vh)
            out = out.transpose(1, 2).contiguous()
            dq, dk, dv = jt.grad((out * dout).sum(), [q_in, k_in, v_in])
            return [out, dq, dk, dv]

        runner = jt.capture_step(step)
        self.addCleanup(runner.invalidate)
        inputs = [
            torch.tensor(a, device="cuda", requires_grad=(i < 3))
            for i, a in enumerate((qa, ka, va, cot))
        ]
        for _ in range(5):
            results = runner(*inputs)
            jt.sync(results, device_sync=True)
        self.assertGreater(runner.stats["graph"], 0, runner._graph_refused)
        for got, want in zip(jt.fetch_sync(results), expected):
            np.testing.assert_allclose(got, want, rtol=3e-4, atol=3e-5)

    def test_attention_d64_bert_broadcast_mask_and_causal_shapes(self):
        rng = np.random.default_rng(4802)
        cases = [
            # BERT-like broadcast additive padding mask (row_stride == 0)
            (4, 12, 128, 128, False, "pad_row0"),
            # Single K-block direct dQ store (lk <= 64)
            (2, 4, 64, 64, False, "none"),
            (2, 4, 37, 53, True, "none"),
            # Multi K-block partial tiles + causal + boolean mask
            (2, 4, 131, 131, True, "bool"),
        ]
        for b, h, lq, lk, causal, mask_kind in cases:
            with self.subTest(b=b, h=h, lq=lq, lk=lk, causal=causal, mask=mask_kind):
                qa = rng.normal(0.0, 0.25, (b, h, lq, 64)).astype(np.float32)
                ka = rng.normal(0.0, 0.25, (b, h, lk, 64)).astype(np.float32)
                va = rng.normal(0.0, 0.25, (b, h, lk, 64)).astype(np.float32)
                cot = rng.normal(0.0, 0.25, (b, h, lq, 64)).astype(np.float32)
                mask_np = None
                if mask_kind == "pad_row0":
                    mask_np = np.zeros((b, 1, 1, lk), dtype=np.float32)
                    mask_np[0, 0, 0, lk - 19 :] = -1e38
                    mask_np[1, 0, 0, lk - 7 :] = -np.inf
                elif mask_kind == "bool":
                    mask_np = rng.random((b, 1, lq, lk)) > 0.15
                    mask_np[..., 0, 0] = True
                expected = sdpa_reference(qa, ka, va, mask_np, causal, cot)
                jq = torch.tensor(qa, device="cuda", requires_grad=True)
                jk = torch.tensor(ka, device="cuda", requires_grad=True)
                jv = torch.tensor(va, device="cuda", requires_grad=True)
                jm = None if mask_np is None else torch.tensor(mask_np, device="cuda")
                out = F.scaled_dot_product_attention(
                    jq, jk, jv, attn_mask=jm, is_causal=causal
                )
                dq, dk, dv = jt.grad((out * torch.tensor(cot, device="cuda")).sum(), [jq, jk, jv])
                actual = jt.fetch_sync([out, dq, dk, dv])
                for got, want in zip(actual, expected):
                    np.testing.assert_allclose(got, want, rtol=4e-4, atol=4e-5)

    def test_attention_d64_gqa_and_peaked_rows_parity(self):
        rng = np.random.default_rng(4803)
        b, hq, hkv, l, d = 2, 8, 2, 96, 64
        qa = rng.normal(0.0, 0.25, (b, hq, l, d)).astype(np.float32)
        ka = rng.normal(0.0, 0.25, (b, hkv, l, d)).astype(np.float32)
        va = rng.normal(0.0, 0.25, (b, hkv, l, d)).astype(np.float32)
        qa[:, :, (0, 17, 65), :] *= 20.0
        cot = rng.normal(0.0, 0.25, (b, hq, l, d)).astype(np.float32)

        k_exp = np.repeat(ka, hq // hkv, axis=1)
        v_exp = np.repeat(va, hq // hkv, axis=1)
        want_o, want_dq, want_dk_full, want_dv_full = sdpa_reference(
            qa, k_exp, v_exp, None, False, cot
        )
        want_dk = want_dk_full.reshape(b, hkv, hq // hkv, l, d).sum(axis=2)
        want_dv = want_dv_full.reshape(b, hkv, hq // hkv, l, d).sum(axis=2)

        jq = torch.tensor(qa, device="cuda", requires_grad=True)
        jk = torch.tensor(ka, device="cuda", requires_grad=True)
        jv = torch.tensor(va, device="cuda", requires_grad=True)
        out = F.scaled_dot_product_attention(jq, jk, jv, enable_gqa=True)
        dq, dk, dv = jt.grad((out * torch.tensor(cot, device="cuda")).sum(), [jq, jk, jv])
        for got, want in zip(
            jt.fetch_sync([out, dq, dk, dv]), (want_o, want_dq, want_dk, want_dv)
        ):
            np.testing.assert_allclose(got, want, rtol=5e-4, atol=5e-5)

    def test_batch_norm_l2_single_kernel_forward_backward_parity(self):
        rng = np.random.default_rng(4804)
        eps = 1e-5
        configs = [
            # Aligned float4 spatial planes + plain / relu / residual+relu
            ((4, 64, 56, 56), "", False),
            ((4, 64, 56, 56), "relu", False),
            ((4, 128, 28, 28), "relu", True),
            ((4, 256, 14, 14), "relu", False),
            # Unaligned scalar fallback (7 * 7 = 49, not divisible by 4)
            ((4, 512, 7, 7), "relu", False),
            ((4, 512, 7, 7), "relu", True),
        ]
        for shape, act, use_residual in configs:
            with self.subTest(shape=shape, act=act, residual=use_residual):
                c = shape[1]
                xa = rng.normal(0.3, 1.2, shape).astype(np.float32)
                wa = rng.uniform(0.5, 1.5, (c,)).astype(np.float32)
                ba = rng.normal(0.0, 0.3, (c,)).astype(np.float32)
                ra = rng.normal(0.0, 0.5, shape).astype(np.float32) if use_residual else None
                gya = rng.normal(0.0, 0.4, shape).astype(np.float32)
                want_y, want_m, want_v, want_dx, want_dw, want_db, want_dr = _bn_reference(
                    xa, wa, ba, eps, gya, act=act, residual=ra
                )

                bn = torch.nn.BatchNorm2d(c, eps=eps, momentum=1.0).cuda()
                bn.train()
                with torch.no_grad():
                    bn.weight.copy_(torch.tensor(wa, device="cuda"))
                    bn.bias.copy_(torch.tensor(ba, device="cuda"))
                    bn.running_mean.zero_()
                    bn.running_var.zero_()
                x = torch.tensor(xa, device="cuda", requires_grad=True)
                y = bn(x)
                r = None
                if use_residual:
                    r = torch.tensor(ra, device="cuda", requires_grad=True)
                    y = F.relu(y + r)
                elif act == "relu":
                    y = F.relu(y)
                targets = [x, bn.weight, bn.bias] + ([r] if use_residual else [])
                grads = jt.grad((y * torch.tensor(gya, device="cuda")).sum(), targets)
                fetched = jt.fetch_sync([y, bn.running_mean, *grads])
                np.testing.assert_allclose(fetched[0], want_y, rtol=3e-4, atol=3e-5)
                np.testing.assert_allclose(fetched[1], want_m, rtol=3e-4, atol=3e-5)
                np.testing.assert_allclose(fetched[2], want_dx, rtol=5e-4, atol=5e-5)
                np.testing.assert_allclose(fetched[3], want_dw, rtol=5e-4, atol=5e-4)
                np.testing.assert_allclose(fetched[4], want_db, rtol=5e-4, atol=5e-4)
                if use_residual:
                    np.testing.assert_allclose(fetched[5], want_dr, rtol=3e-4, atol=3e-5)

    def test_cudnn_strict_fp32_capture_autotune_and_bn_graph_replay(self):
        rng = np.random.default_rng(4805)
        xa = rng.normal(0.0, 0.5, (4, 64, 28, 28)).astype(np.float32)
        wa = rng.normal(0.0, 0.1, (64, 64, 3, 3)).astype(np.float32)
        cot = rng.normal(0.0, 0.5, (4, 64, 28, 28)).astype(np.float32)

        import jittor.compile_extern as ce
        cudnn_lib = ce.cudnn
        saved_bench = cudnn_lib.get_benchmark()
        self.addCleanup(cudnn_lib.set_benchmark, saved_bench)

        with jt.flag_scope(float32_cudnn_precision="highest"):
            cudnn_lib.set_benchmark(0)

            # Eager reference (keep_graph == 0)
            x_ref = torch.tensor(xa, device="cuda", requires_grad=True)
            w_ref = torch.tensor(wa, device="cuda", requires_grad=True)
            y_ref = F.conv2d(x_ref, w_ref, padding=1)
            dx_ref, dw_ref = jt.grad(
                (y_ref * torch.tensor(cot, device="cuda")).sum(), [x_ref, w_ref]
            )
            expected = jt.fetch_sync([y_ref, dx_ref, dw_ref])

            def step(x_in, w_in, dout):
                y = F.conv2d(x_in, w_in, padding=1)
                dx, dw = jt.grad((y * dout).sum(), [x_in, w_in])
                return [y, dx, dw]

            runner = jt.capture_step(step)
            self.addCleanup(runner.invalidate)
            x_cap = torch.tensor(xa, device="cuda", requires_grad=True)
            w_cap = torch.tensor(wa, device="cuda", requires_grad=True)
            dout_cap = torch.tensor(cot, device="cuda")
            for _ in range(5):
                out = runner(x_cap, w_cap, dout_cap)
                jt.sync(out, device_sync=True)
            self.assertGreater(runner.stats["graph"], 0, runner._graph_refused)
            self.assertEqual(cudnn_lib.get_benchmark(), 0)
            got_list = jt.fetch_sync(out)
            # Eager keep_graph==0 uses prefer_winograd for 3x3 FP32 bwd-filter,
            # whose FP32 Winograd rounding differs from implicit-GEMM by ~1.7e-2
            # (~3e-4 of max |dw| ~61) when capture autotuning picks a different
            # strict-FP32 plan. Keep tight bounds on y/dx and Winograd-safe atol on dw.
            for idx, (got, want) in enumerate(zip(got_list, expected)):
                if idx == 2:
                    np.testing.assert_allclose(got, want, rtol=1e-3, atol=2.5e-2)
                else:
                    np.testing.assert_allclose(got, want, rtol=5e-4, atol=5e-5)


if __name__ == "__main__":
    unittest.main()
