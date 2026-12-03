"""Focused CUDA foundation tests covering modular fast_ops, native CUDA linalg
(forward + backward autograd), BinaryOp compare, FastSiluOp SwiGLU, FastSliceFillOp,
cuBLAS tiny matmul/bmm, cuDNN batch-1 conv epilogue threshold, and SFRL fast-bin.
"""

import unittest
import numpy as np
import jittor as jt
import torch
import torch.nn.functional as F


class TestCudaFoundation(unittest.TestCase):
    def setUp(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")

    def test_native_cuda_linalg_forward_and_backward(self):
        rng = np.random.default_rng(20261201)
        with jt.flag_scope(use_cuda=1):
            # 1. Shared-memory fast path (N <= 64) + cuSOLVER fallback (N = 160)
            for shape in ((8, 8), (4, 16, 16), (160, 160)):
                n = shape[-1]
                a_np = rng.standard_normal(shape).astype(np.float32) * 0.25
                a_np = a_np + np.eye(n, dtype=np.float32) * 3.0
                spd_np = np.matmul(a_np, np.swapaxes(a_np, -1, -2)) + np.eye(n, dtype=np.float32) * 2.0
                b_np = rng.standard_normal(shape[:-1] + (5,)).astype(np.float32)

                with torch.no_grad():
                    a = torch.tensor(a_np, device="cuda")
                    spd = torch.tensor(spd_np, device="cuda")
                    b = torch.tensor(b_np, device="cuda")

                    sol = torch.linalg.solve(a, b)
                    np.testing.assert_allclose(sol.cpu().numpy(), np.linalg.solve(a_np, b_np), rtol=2e-3, atol=2e-3)

                    inv_a = torch.linalg.inv(a)
                    np.testing.assert_allclose(inv_a.cpu().numpy(), np.linalg.inv(a_np), rtol=2e-3, atol=2e-3)

                    det_a = torch.linalg.det(a)
                    sign_ref, logabs_ref = np.linalg.slogdet(a_np)
                    s_a, l_a = torch.linalg.slogdet(a)
                    np.testing.assert_allclose(s_a.cpu().numpy(), sign_ref, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(l_a.cpu().numpy(), logabs_ref, rtol=2e-3, atol=2e-3)
                    if n <= 16:
                        np.testing.assert_allclose(det_a.cpu().numpy(), np.linalg.det(a_np), rtol=2e-3, atol=2e-3)

                    chol = torch.linalg.cholesky(spd)
                    np.testing.assert_allclose(chol.cpu().numpy(), np.linalg.cholesky(spd_np), rtol=2e-3, atol=2e-3)

                    q, r = torch.linalg.qr(a)
                    recon = torch.matmul(q, r)
                    np.testing.assert_allclose(recon.cpu().numpy(), a_np, rtol=2e-3, atol=2e-3)

                    u, s, vh = torch.linalg.svd(a, full_matrices=False)
                    _, s_ref, _ = np.linalg.svd(a_np, full_matrices=False)
                    np.testing.assert_allclose(s.cpu().numpy(), s_ref, rtol=2e-3, atol=2e-3)
                    svd_recon = torch.matmul(u * s.unsqueeze(-2), vh)
                    np.testing.assert_allclose(svd_recon.cpu().numpy(), a_np, rtol=3e-3, atol=3e-3)

            # 2. Autograd backward passes through Function.execute() on CUDA
            a_np = rng.standard_normal((6, 6)).astype(np.float32) * 0.2 + np.eye(6, dtype=np.float32) * 2.5
            spd_np = a_np @ a_np.T + np.eye(6, dtype=np.float32) * 1.5
            b_np = rng.standard_normal((6, 3)).astype(np.float32)

            a_t = torch.tensor(a_np, device="cuda", requires_grad=True)
            b_t = torch.tensor(b_np, device="cuda", requires_grad=True)
            loss_solve = (torch.linalg.solve(a_t, b_t) ** 2).sum()
            loss_solve.backward()
            self.assertIsNotNone(a_t.grad)
            self.assertIsNotNone(b_t.grad)
            self.assertTrue(np.all(np.isfinite(a_t.grad.cpu().numpy())))
            self.assertTrue(np.all(np.isfinite(b_t.grad.cpu().numpy())))

            a_inv = torch.tensor(a_np, device="cuda", requires_grad=True)
            loss_inv = (torch.linalg.inv(a_inv) ** 2).sum()
            loss_inv.backward()
            self.assertTrue(np.all(np.isfinite(a_inv.grad.cpu().numpy())))

            spd_t = torch.tensor(spd_np, device="cuda", requires_grad=True)
            loss_chol = (torch.linalg.cholesky(spd_t) ** 2).sum()
            loss_chol.backward()
            self.assertTrue(np.all(np.isfinite(spd_t.grad.cpu().numpy())))

            a_qr = torch.tensor(a_np, device="cuda", requires_grad=True)
            q, r = torch.linalg.qr(a_qr)
            (q.sum() + r.sum()).backward()
            self.assertTrue(np.all(np.isfinite(a_qr.grad.cpu().numpy())))

            a_svd = torch.tensor(a_np, device="cuda", requires_grad=True)
            u, s, vh = torch.linalg.svd(a_svd, full_matrices=False)
            (s ** 2).sum().backward()
            np.testing.assert_allclose(a_svd.grad.cpu().numpy(), 2.0 * a_np, rtol=2e-3, atol=2e-3)

            # 3. Rectangular QR/SVD via cuSOLVER fallback
            rect_np = rng.standard_normal((40, 24)).astype(np.float32)
            with torch.no_grad():
                rect = torch.tensor(rect_np, device="cuda")
                q, r = torch.linalg.qr(rect)
                np.testing.assert_allclose(torch.matmul(q, r).cpu().numpy(), rect_np, rtol=2e-3, atol=2e-3)
                u, s, vh = torch.linalg.svd(rect, full_matrices=False)
                np.testing.assert_allclose(
                    torch.matmul(u * s.unsqueeze(-2), vh).cpu().numpy(),
                    rect_np, rtol=3e-3, atol=3e-3,
                )

    def test_binary_compare_and_slice_fill_and_tiny_matmul_cuda(self):
        rng = np.random.default_rng(77)
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            # BinaryOp CUDA compare & compare_scalar
            x_np = rng.standard_normal((256, 32)).astype(np.float32)
            y_np = rng.standard_normal((256, 32)).astype(np.float32)
            x = torch.tensor(x_np, device="cuda")
            y = torch.tensor(y_np, device="cuda")
            np.testing.assert_array_equal((x > 0.0).cpu().numpy(), x_np > 0.0)
            np.testing.assert_array_equal((x <= y).cpu().numpy(), x_np <= y_np)
            np.testing.assert_array_equal((x == y).cpu().numpy(), x_np == y_np)

            # FastSliceFillOp via torch setitem
            buf = torch.zeros((4, 8, 8), device="cuda", dtype=torch.float32)
            buf[1:3, ::2, 2:6] = -100.0
            ref = np.zeros((4, 8, 8), dtype=np.float32)
            ref[1:3, ::2, 2:6] = -100.0
            np.testing.assert_array_equal(buf.cpu().numpy(), ref)

            # cuBLAS tiny matmul & tiny bmm
            a_np = rng.standard_normal((512, 4)).astype(np.float32)
            b_np = rng.standard_normal((4, 3)).astype(np.float32)
            out = torch.matmul(torch.tensor(a_np, device="cuda"), torch.tensor(b_np, device="cuda"))
            np.testing.assert_allclose(out.cpu().numpy(), a_np @ b_np, rtol=1e-4, atol=1e-4)

            ba_np = rng.standard_normal((128, 3, 3)).astype(np.float32)
            bb_np = rng.standard_normal((128, 3, 3)).astype(np.float32)
            bout = torch.bmm(torch.tensor(ba_np, device="cuda"), torch.tensor(bb_np, device="cuda"))
            np.testing.assert_allclose(bout.cpu().numpy(), ba_np @ bb_np, rtol=1e-4, atol=1e-4)

            # FastSiluOp fused SwiGLU (inference)
            g_np = rng.standard_normal((64, 128)).astype(np.float32)
            v_np = rng.standard_normal((64, 128)).astype(np.float32)
            g = torch.tensor(g_np, device="cuda")
            v = torch.tensor(v_np, device="cuda")
            swiglu = F.silu(g) * v
            ref_swiglu = (g_np / (1.0 + np.exp(-g_np))) * v_np
            np.testing.assert_allclose(swiglu.cpu().numpy(), ref_swiglu, rtol=1e-4, atol=1e-4)

    def test_fast_silu_and_slice_fill_training_unification(self):
        rng = np.random.default_rng(20261202)
        with jt.flag_scope(use_cuda=1):
            for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 1e-2), (torch.bfloat16, 3e-2)):
                x_np = rng.standard_normal((32, 64)).astype(np.float32)
                y_np = rng.standard_normal((32, 64)).astype(np.float32)
                dy_np = rng.standard_normal((32, 64)).astype(np.float32)

                # 1-arg F.silu training forward + backward through FastSiluOp
                x = torch.tensor(x_np, device="cuda").to(dtype).detach().requires_grad_(True)
                dy = torch.tensor(dy_np, device="cuda").to(dtype)
                out = F.silu(x)
                self.assertTrue(out.requires_grad)
                out.backward(dy)
                xq = x.detach().float().cpu().numpy()
                dyq = dy.detach().float().cpu().numpy()
                sig = 1.0 / (1.0 + np.exp(-xq))
                ref_out = xq * sig
                ref_dx = dyq * sig * (1.0 + xq * (1.0 - sig))
                np.testing.assert_allclose(out.detach().float().cpu().numpy(), ref_out, rtol=tol, atol=tol)
                np.testing.assert_allclose(x.grad.detach().float().cpu().numpy(), ref_dx, rtol=tol, atol=tol)

                # 2-arg FastSiluOp (SwiGLU) training forward + backward
                g = torch.tensor(x_np, device="cuda").to(dtype).detach().requires_grad_(True)
                u = torch.tensor(y_np, device="cuda").to(dtype).detach().requires_grad_(True)
                out2 = jt.core.ops.fast_silu(g, u)
                g_grad, u_grad = jt.grad(out2, [g, u], retain_graph=False)
                gq = g.detach().float().cpu().numpy()
                uq = u.detach().float().cpu().numpy()
                sig2 = 1.0 / (1.0 + np.exp(-gq))
                s2 = gq * sig2
                ref_out2 = s2 * uq
                ref_dg = uq * sig2 * (1.0 + gq * (1.0 - sig2))
                ref_du = s2
                np.testing.assert_allclose(out2.float32().numpy(), ref_out2, rtol=tol, atol=tol)
                np.testing.assert_allclose(g_grad.float32().numpy(), ref_dg, rtol=tol, atol=tol)
                np.testing.assert_allclose(u_grad.float32().numpy(), ref_du, rtol=tol, atol=tol)

            # FastSliceFillOp on non-grad buffer inside training (no torch.no_grad())
            mask = torch.zeros((4, 8, 8), device="cuda", dtype=torch.float32, requires_grad=False)
            mask[1:3, ::2, 2:6] = -1e9
            ref_m = np.zeros((4, 8, 8), dtype=np.float32)
            ref_m[1:3, ::2, 2:6] = -1e9
            np.testing.assert_array_equal(mask.cpu().numpy(), ref_m)

    def test_cudnn_conv_epilogue_compact_batch1_routing(self):
        from jittor.backends.cuda.kernels.nn import cudnn_conv_epilogue_cuda as ep
        if ep._library() is None:
            self.skipTest("cuDNN Frontend conv epilogue unavailable")
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            x1 = torch.randn((1, 56, 56, 64), device="cuda", dtype=torch.bfloat16)
            x4 = torch.randn((4, 56, 56, 64), device="cuda", dtype=torch.bfloat16)
            w_nhwc = torch.randn((64, 3, 3, 64), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((64,), device="cuda", dtype=torch.bfloat16)
            y1 = ep.try_conv2d_epilogue(
                x1, w_nhwc, x_nchw=False, w_oihw=False,
                stride=(1, 1), padding=(1, 1), dilation=(1, 1), bias=b, act="relu")
            self.assertIsNone(y1)
            y4 = ep.try_conv2d_epilogue(
                x4, w_nhwc, x_nchw=False, w_oihw=False,
                stride=(1, 1), padding=(1, 1), dilation=(1, 1), bias=b, act="relu")
            self.assertIsNotNone(y4)
            y4_nchw, _ = y4
            ref4 = F.relu(F.conv2d(
                x4.permute(0, 3, 1, 2).contiguous(),
                w_nhwc.permute(0, 3, 1, 2).contiguous(), b, padding=1))
            np.testing.assert_allclose(
                y4_nchw.float().cpu().numpy(), ref4.float().cpu().numpy(),
                rtol=2e-2, atol=2e-2)

    def test_sfrl_fast_bin_memory_stats_consistency(self):
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for _ in range(12):
                a = torch.empty((1024, 256), device="cuda", dtype=torch.float32)
                b = a + 1.0
                jt.sync([b])
                del a, b
            stats = torch.cuda.memory_stats()
            self.assertGreaterEqual(stats["reserved_bytes.all.current"], stats["allocated_bytes.all.current"])


if __name__ == "__main__":
    unittest.main()
