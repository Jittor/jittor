"""Regression tests for PR-6 CUDA factory and autograd fast paths:
- CUDA ``torch.empty_like`` / ``torch.zeros_like`` with safe kwargs, non-canonical
  singleton-axis stride preservation, step capture, and cross-device fallbacks.
- ``torch.autograd.Function`` / ``autograd.grad`` fast paths including
  ``_VJPSeedDirect``, device validation, ``needs_input_grad`` under ``no_grad()``,
  ``create_graph=True``, callbacks, and ``allow_unused``/``materialize_grads``.
"""
import contextlib
import unittest

import numpy as np
import torch
import jittor as jt

from _helpers import capability


def _cuda_ready():
    return capability.check_accelerator("cuda", backend=jt).enabled


def _assert_like_stride_parity(tc, device):
    cases = [
        (torch.ones((2, 1, 3), device=device).transpose(0, 1), (1, 2, 3), (3, 3, 1)),
        (torch.ones((5,), device=device)[::6], (1,), (6,)),
        (torch.ones((5,), device=device)[::2], (3,), (1,)),
        (torch.ones((1, 3, 1), device=device).transpose(0, 2), (1, 3, 1), (1, 1, 3)),
        (torch.ones((2, 3, 4), device=device).transpose(1, 2), (2, 4, 3), (12, 1, 4)),
        (torch.ones((2, 3, 4), device=device)[:1, :2, :3], (1, 2, 3), (6, 3, 1)),
        (torch.ones((2, 3, 4), device=device).transpose(1, 2)[:1, :2, :3], (1, 2, 3), (6, 1, 2)),
    ]
    for src, exp_shape, exp_stride in cases:
        for out in (
            torch.empty_like(src),
            torch.zeros_like(src),
            torch.ones_like(src),
            torch.full_like(src, 2.0),
            torch.empty_like(src, dtype=torch.float32),
            torch.zeros_like(src, dtype=torch.float32),
            torch.ones_like(src, dtype=torch.float32),
            torch.full_like(src, 2.0, dtype=torch.float32),
        ):
            tc.assertEqual(tuple(out.shape), exp_shape)
            tc.assertEqual(tuple(out.stride()), exp_stride)
            tc.assertEqual(out.device.type, device)


class TestFactoriesAndAutogradFastPathsCpu(unittest.TestCase):
    def test_like_factories_singleton_and_1d_stride_parity_cpu(self):
        _assert_like_stride_parity(self, "cpu")


@unittest.skipUnless(_cuda_ready(), "needs a real CUDA runtime")
class TestEmptyLikeAndZerosLikeFastPathsCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.addCleanup(self.scope.close)

    def test_empty_like_and_zeros_like_kwargs_materialize_on_cuda(self):
        base = torch.randn((4, 8, 16), device="cuda", dtype=torch.bfloat16)
        base.sync()

        for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int64, None):
            expected_dt = base.dtype if dt is None else dt
            e = torch.empty_like(base, dtype=dt)
            z = torch.zeros_like(base, dtype=dt)
            for t in (e, z):
                self.assertEqual(tuple(t.shape), (4, 8, 16))
                self.assertEqual(t.dtype, expected_dt)
                self.assertEqual(t.device.type, "cuda")
                self.assertFalse(t.requires_grad)
                self.assertTrue(t.is_contiguous())
                # Fast CUDA path allocates directly rather than creating a lazy op.
                self.assertTrue(t.is_finished)
                self.assertEqual(t.location(), "device")
            self.assertEqual(float(z.float().abs().max().item()), 0.0)

        # Pending/unfinished CUDA tensor inside a graph also hits the fast path.
        pending = base + 1.0
        e_pend = torch.empty_like(pending, dtype=torch.float32)
        self.assertTrue(e_pend.is_finished)
        self.assertEqual(e_pend.dtype, torch.float32)
        self.assertEqual(e_pend.location(), "device")

    def test_empty_like_device_memory_format_requires_grad_and_edge_cases(self):
        x = torch.randn((2, 3, 4), device="cuda", dtype=torch.float16)
        x.sync()

        # Same-device string and torch.device spellings.
        for dev in (None, "cuda", "cuda:0", torch.device("cuda"), torch.device("cuda", 0)):
            e = torch.empty_like(x, dtype=torch.float32, device=dev,
                                 requires_grad=False, pin_memory=False,
                                 memory_format=torch.preserve_format)
            self.assertTrue(e.is_finished)
            self.assertEqual(e.device.type, "cuda")
            self.assertEqual(e.dtype, torch.float32)
            self.assertEqual(tuple(e.shape), (2, 3, 4))

        # Cross-device fallbacks: CUDA -> CPU and CPU -> CUDA.
        e_cpu = torch.empty_like(x, device="cpu", dtype=torch.float32)
        self.assertEqual(e_cpu.device.type, "cpu")
        self.assertEqual(e_cpu.dtype, torch.float32)

        x_cpu = torch.randn((3, 5), device="cpu", dtype=torch.float32)
        e_gpu = torch.empty_like(x_cpu, device="cuda", dtype=torch.bfloat16)
        self.assertEqual(e_gpu.device.type, "cuda")
        self.assertEqual(e_gpu.dtype, torch.bfloat16)

        # requires_grad=True must fall back and preserve autograd.
        e_rg = torch.empty_like(x, dtype=torch.float32, requires_grad=True)
        self.assertTrue(e_rg.requires_grad)
        z_rg = torch.zeros_like(x, dtype=torch.float32, requires_grad=True)
        self.assertTrue(z_rg.requires_grad)
        (g,) = torch.autograd.grad((z_rg * 2.0).sum(), (z_rg,))
        np.testing.assert_allclose(g.cpu().numpy(), np.full((2, 3, 4), 2.0, dtype=np.float32))

        # Strided input with preserve_format vs contiguous_format.
        strided = x.transpose(1, 2)
        self.assertFalse(strided.is_contiguous())
        e_contig = torch.empty_like(strided, dtype=torch.float32,
                                    memory_format=torch.contiguous_format)
        self.assertTrue(e_contig.is_contiguous())
        self.assertEqual(tuple(e_contig.shape), (2, 4, 3))
        e_pres = torch.empty_like(strided, memory_format=torch.preserve_format)
        self.assertEqual(tuple(e_pres.shape), (2, 4, 3))

        # 0-d scalar and 0-element tensors.
        scalar = torch.tensor(3.5, device="cuda", dtype=torch.float32)
        z_scalar = torch.zeros_like(scalar, dtype=torch.bfloat16)
        self.assertEqual(tuple(z_scalar.shape), ())
        self.assertEqual(z_scalar.dtype, torch.bfloat16)
        self.assertEqual(float(z_scalar.item()), 0.0)

        empty_t = torch.empty((2, 0, 4), device="cuda", dtype=torch.float32)
        z_empty = torch.zeros_like(empty_t, dtype=torch.float16)
        self.assertEqual(tuple(z_empty.shape), (2, 0, 4))
        self.assertEqual(z_empty.dtype, torch.float16)

        # Meta tensor fallback.
        meta_x = torch.empty((2, 3), device="meta", dtype=torch.float32)
        meta_y = torch.empty_like(meta_x, dtype=torch.bfloat16)
        self.assertEqual(meta_y.device.type, "meta")
        self.assertEqual(meta_y.dtype, torch.bfloat16)
        self.assertEqual(tuple(meta_y.shape), (2, 3))

    def test_like_factories_singleton_and_1d_stride_parity_cuda(self):
        _assert_like_stride_parity(self, "cuda")

    def test_empty_like_and_vjp_respect_real_step_capture(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda", dtype=torch.float32, requires_grad=True)
        w = torch.tensor([[0.5, 1.0], [1.5, 2.0]], device="cuda", dtype=torch.float32)
        x.sync()
        w.sync()

        def step_fn(inp, seed):
            z = torch.zeros_like(inp, dtype=torch.float32)
            e = torch.empty_like(inp, dtype=torch.float32)
            e.zero_()
            out = (inp * inp) + z + e
            (gx,) = torch.autograd.grad(out, (inp,), grad_outputs=seed)
            return gx

        traced = jt.capture_step(step_fn, record=False)
        for _ in range(3):
            g_tr = traced(x, w)
            np.testing.assert_allclose(g_tr.cpu().numpy(), (2.0 * x.detach() * w).cpu().numpy(), rtol=1e-5, atol=1e-5)

        if getattr(jt.core, "graph_capture_supported", lambda: False)():
            captured = jt.capture_step(step_fn)
            for step_idx in range(7):
                scale_x = float(step_idx + 1)
                scale_w = float(step_idx + 2) * 0.5
                xi = (x.detach() * scale_x).clone().requires_grad_(True)
                wi = (w * scale_w).clone()
                xi.sync()
                wi.sync()
                g_cap = captured(xi, wi)
                expected = (2.0 * xi.detach() * wi).cpu().numpy()
                np.testing.assert_allclose(g_cap.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)
            self.assertGreater(captured.stats["replayed"], 0, captured.stats)
            self.assertGreater(captured.stats["graph"], 0, getattr(captured, "_graph_refused", captured.stats))


@unittest.skipUnless(_cuda_ready(), "needs a real CUDA runtime")
class TestAutogradAndVjpFastPathsCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.addCleanup(self.scope.close)

    def test_autograd_grad_vjp_direct_create_graph_callbacks_and_unused(self):
        x = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32, requires_grad=True)
        u = torch.tensor([4.0, 5.0], device="cuda", dtype=torch.float32, requires_grad=True)
        y = x * x * x
        w = torch.tensor([1.0, 0.5, 2.0], device="cuda", dtype=torch.float32)

        # Normal VJP with retain_graph, allow_unused, materialize_grads, and queue_callback.
        cb_fired = []
        class _CbFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp * 1.0
            @staticmethod
            def backward(ctx, go):
                torch.autograd.Variable._execution_engine.queue_callback(lambda: cb_fired.append(True))
                return go

        y_cb = _CbFn.apply(y)
        gx, gu = torch.autograd.grad(y_cb, (x, u), w, retain_graph=True,
                                     allow_unused=True, materialize_grads=True)
        self.assertEqual(cb_fired, [True])
        self.assertFalse(gx.requires_grad)
        self.assertFalse(gu.requires_grad)
        np.testing.assert_allclose(gx.cpu().numpy(), np.array([3.0, 6.0, 54.0], dtype=np.float32))
        np.testing.assert_allclose(gu.cpu().numpy(), np.zeros(2, dtype=np.float32))

        # Higher-order (create_graph=True) must NOT use _VJPSeedDirect and must preserve 2nd deriv.
        (g1,) = torch.autograd.grad(y, (x,), w, create_graph=True)
        self.assertTrue(g1.requires_grad)
        (g2,) = torch.autograd.grad(g1.sum(), (x,))
        np.testing.assert_allclose(g2.cpu().numpy(), np.array([6.0, 6.0, 36.0], dtype=np.float32))

        # Dtype-mismatched grad_outputs must still cast and produce exact input-dtype grad.
        x_bf = torch.tensor([2.0, 3.0], device="cuda", dtype=torch.bfloat16, requires_grad=True)
        (g_bf,) = torch.autograd.grad(x_bf * 4.0, (x_bf,), torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32))
        self.assertEqual(g_bf.dtype, torch.bfloat16)
        np.testing.assert_allclose(g_bf.float().cpu().numpy(), np.array([4.0, 8.0], dtype=np.float32))


    def test_autograd_needs_input_grad_under_no_grad_and_vjp_device_check_and_preserve_strides(self):
        # P1-3: ctx.needs_input_grad reflects input requires_grad even inside torch.no_grad().
        seen = []

        class _NeedsGradProbe(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                seen.append(ctx.needs_input_grad)
                return a + 3.0 if ctx.needs_input_grad[0] else a + 7.0

            @staticmethod
            def backward(ctx, g):
                return g, None

        xa = torch.tensor([2.0], device="cuda", requires_grad=True)
        xb = torch.tensor([1.0], device="cuda", requires_grad=False)
        with torch.no_grad():
            out_ng = _NeedsGradProbe.apply(xa, xb)
        self.assertEqual(seen, [(True, False)])
        self.assertFalse(out_ng.requires_grad)
        np.testing.assert_allclose(out_ng.cpu().numpy(), np.array([5.0], dtype=np.float32))

        # P1-4: _VJPSeedDirect must reject CPU grad_outputs for CUDA outputs (including identity & views).
        xc = torch.tensor([2.0, 3.0], device="cuda", requires_grad=True)
        cpu_seed = torch.ones(2, device="cpu")
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(xc, xc, grad_outputs=cpu_seed)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(xc.reshape(2), xc, grad_outputs=cpu_seed)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(xc * xc, xc, grad_outputs=cpu_seed)

        # P2-2: empty_like / zeros_like with preserve_format must keep non-canonical singleton-axis strides.
        xt = torch.ones((2, 1, 3), device="cuda").transpose(0, 1)
        self.assertEqual(tuple(xt.stride()), (3, 3, 1))
        ye = torch.empty_like(xt, dtype=torch.float16, memory_format=torch.preserve_format)
        yz = torch.zeros_like(xt, dtype=torch.float16, memory_format=torch.preserve_format)
        self.assertEqual(tuple(ye.stride()), (3, 3, 1))
        self.assertEqual(tuple(yz.stride()), (3, 3, 1))
        # Explicit contiguous_format still produces canonical strides (6, 3, 1).
        yc = torch.empty_like(xt, dtype=torch.float16, memory_format=torch.contiguous_format)
        self.assertEqual(tuple(yc.stride()), (6, 3, 1))


if __name__ == "__main__":
    unittest.main()
