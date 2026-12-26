"""Unified training + inference CUDA operator regression tests (Stages A, B, C).

Verifies that every accelerated CUDA operator:
1. Executes on real CUDA hardware (`placement_backend == 1`) via its unified
   differentiable C++ `fast_*` op in BOTH grad-enabled training and `no_grad()`
   inference (zero `no_grad`-only silos, identical forward outputs).
2. Produces accurate gradients (1st-order and 2nd-order where applicable)
   across FP32, FP16, and BF16 without CPU fallback.
"""

import unittest
import numpy as np
import jittor as jt
import torch
import torch.nn.functional as F


def _to_f64(t):
    return t.detach().float().cpu().numpy().astype(np.float64)


def _finite_diff_grad(fn, x_np, eps=1e-3):
    """Central finite difference gradient of scalar fn(tensor_f32_cuda)."""
    grad = np.zeros_like(x_np, dtype=np.float64)
    flat_x = x_np.reshape(-1)
    flat_g = grad.reshape(-1)
    with torch.no_grad():
        for i in range(flat_x.size):
            p = x_np.copy().reshape(-1)
            m = x_np.copy().reshape(-1)
            p[i] += eps
            m[i] -= eps
            vp = float(fn(torch.tensor(p.reshape(x_np.shape), device="cuda", dtype=torch.float32)).float().cpu().item())
            vm = float(fn(torch.tensor(m.reshape(x_np.shape), device="cuda", dtype=torch.float32)).float().cpu().item())
            flat_g[i] = (vp - vm) / (2.0 * eps)
    return grad


class TestCudaUnifiedOps(unittest.TestCase):
    def setUp(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")

    def test_unified_routing_and_train_infer_parity(self):
        rng = np.random.default_rng(101)
        with jt.flag_scope(use_cuda=1):
            x = torch.tensor(rng.standard_normal((16, 128)).astype(np.float32), device="cuda", requires_grad=True)
            x_bf = torch.tensor((np.abs(rng.standard_normal((16, 128))) + 1.0).astype(np.float32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            im = torch.tensor(rng.standard_normal((2, 8, 12, 12)).astype(np.float32), device="cuda", requires_grad=True)
            im_bf = torch.tensor(rng.standard_normal((2, 8, 12, 12)).astype(np.float32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            th = torch.tensor(rng.standard_normal((2, 2, 3)).astype(np.float32) * 0.5, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            gr = torch.tensor(rng.uniform(-0.8, 0.8, (2, 8, 8, 2)).astype(np.float32), device="cuda", requires_grad=True)

            cases = [
                ("softmax", lambda: F.softmax(x, dim=-1), "fast_softmax"),
                ("log_softmax", lambda: F.log_softmax(x, dim=-1), "fast_softmax"),
                ("logsumexp", lambda: torch.logsumexp(x, dim=-1), "fast_reduce_ext"),
                ("lgamma_bf16", lambda: torch.lgamma(x_bf), "fast_unary_ext"),
                ("digamma_bf16", lambda: torch.digamma(x_bf), "fast_unary_ext"),
                ("cumsum", lambda: torch.cumsum(x, dim=-1), "fast_scan"),
                ("topk", lambda: torch.topk(x, 8, dim=-1)[0], "fast_order"),
                ("sort", lambda: torch.sort(x, dim=-1)[0], "fast_order"),
                ("max_pool2d", lambda: F.max_pool2d(im, 3, stride=2, padding=1), "fast_max_pool"),
                ("avg_pool2d_bf16", lambda: F.avg_pool2d(im_bf, 3, stride=2, padding=1), "fast_avg_pool"),
                ("adaptive_avg_pool2d", lambda: F.adaptive_avg_pool2d(im, (4, 5)), "fast_avg_pool"),
                ("interpolate_bilin", lambda: F.interpolate(im, size=(20, 20), mode="bilinear", align_corners=False), "fast_resize"),
                ("affine_grid_bf16", lambda: F.affine_grid(th, (2, 8, 12, 12), align_corners=False), "fast_affine_grid"),
                ("grid_sample", lambda: F.grid_sample(im, gr, mode="bilinear", align_corners=False), "fast_grid_sample"),
                ("pad_reflect", lambda: F.pad(im, (2, 2, 1, 1), mode="reflect"), "fast_pad4d"),
            ]
            for name, fn, expected_op in cases:
                out_train = fn()
                self.assertEqual(out_train.placement_backend, 1, msg=f"{name} must run on CUDA")
                self.assertEqual(out_train._producer_op(), expected_op, msg=f"{name} route mismatch")
                with torch.no_grad():
                    out_infer = fn()
                    self.assertEqual(out_infer.placement_backend, 1, msg=f"{name} no_grad must run on CUDA")
                np.testing.assert_allclose(
                    _to_f64(out_train), _to_f64(out_infer), rtol=1e-5, atol=1e-5,
                    err_msg=f"train vs infer mismatch for {name}",
                )

    def test_stageB_losses_softmax_2nd_order_gamma_cumprod(self):
        rng = np.random.default_rng(202)
        with jt.flag_scope(use_cuda=1):
            # 1. Softmax 2nd-order gradient (create_graph=True)
            x_np = rng.standard_normal((4, 8)).astype(np.float32)
            w_np = rng.standard_normal((4, 8)).astype(np.float32)
            v_np = rng.standard_normal((4, 8)).astype(np.float32)
            x = torch.tensor(x_np, device="cuda", requires_grad=True)
            w = torch.tensor(w_np, device="cuda")
            v = torch.tensor(v_np, device="cuda")
            loss = (F.softmax(x, dim=-1) * w).sum()
            g1 = torch.autograd.grad(loss, [x], create_graph=True)[0]
            g2 = torch.autograd.grad((g1 * v).sum(), [x])[0]
            self.assertTrue(np.all(np.isfinite(_to_f64(g2))))

            # 2. Pointwise losses + cross_entropy across fp32/fp16/bf16
            for dt in (torch.float32, torch.float16, torch.bfloat16):
                a = torch.tensor(rng.standard_normal((8, 16)).astype(np.float32), device="cuda", dtype=dt, requires_grad=True)
                b = torch.tensor(rng.standard_normal((8, 16)).astype(np.float32), device="cuda", dtype=dt)
                p = torch.tensor(rng.uniform(0.1, 0.9, (8, 16)).astype(np.float32), device="cuda", dtype=dt, requires_grad=True)
                tgt_p = torch.tensor(rng.uniform(0.0, 1.0, (8, 16)).astype(np.float32), device="cuda", dtype=dt)
                tgt_cls = torch.tensor(rng.integers(0, 16, (8,)).astype(np.int64), device="cuda")
                for lfn in (
                    lambda: F.mse_loss(a, b),
                    lambda: F.l1_loss(a, b),
                    lambda: F.smooth_l1_loss(a, b, beta=0.5),
                    lambda: F.huber_loss(a, b, delta=1.2),
                    lambda: F.binary_cross_entropy_with_logits(a, tgt_p),
                    lambda: F.cross_entropy(a, tgt_cls),
                ):
                    g = torch.autograd.grad(lfn(), [a])[0]
                    self.assertTrue(np.all(np.isfinite(_to_f64(g))))
                gb = torch.autograd.grad(F.binary_cross_entropy(p, tgt_p), [p])[0]
                self.assertTrue(np.all(np.isfinite(_to_f64(gb))))

            # 3. Digamma backward (native trigamma) checked against finite differences
            xp_np = rng.uniform(1.5, 5.0, (3, 4)).astype(np.float32)
            xp = torch.tensor(xp_np, device="cuda", requires_grad=True)
            g_dig = torch.autograd.grad(torch.digamma(xp).sum(), [xp])[0]
            fd_dig = _finite_diff_grad(lambda z: torch.digamma(z).sum(), xp_np)
            np.testing.assert_allclose(_to_f64(g_dig), fd_dig, rtol=3e-3, atol=3e-3)

            # 4. Zero-safe cumprod backward (0, 1, 2, all zeros)
            cp_np = np.array([
                [1.5, 2.0, -0.5, 3.0],
                [1.5, 0.0, 2.0, 3.0],
                [1.5, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ], dtype=np.float32)
            wc_np = rng.standard_normal((4, 4)).astype(np.float32)
            xcp = torch.tensor(cp_np, device="cuda", requires_grad=True)
            wc = torch.tensor(wc_np, device="cuda")
            g_cp = torch.autograd.grad((torch.cumprod(xcp, dim=-1) * wc).sum(), [xcp])[0]
            fd_cp = _finite_diff_grad(lambda z: (torch.cumprod(z, dim=-1) * wc).sum(), cp_np)
            np.testing.assert_allclose(_to_f64(g_cp), fd_cp, rtol=2e-3, atol=2e-3)

    def test_stageC_ordering_indexing_shape_linalg_autograd(self):
        rng = np.random.default_rng(303)
        with jt.flag_scope(use_cuda=1):
            # 1. Ordering (topk, sort, kthvalue, median) + masked_select + unique + nonzero + searchsorted
            arr = (np.arange(3 * 16, dtype=np.float32).reshape(3, 16) * 0.25 - 4.0)
            for r in range(3):
                rng.shuffle(arr[r])
            x = torch.tensor(arr, device="cuda", requires_grad=True)
            vals, _ = torch.topk(x, 4, dim=-1)
            g_top = torch.autograd.grad(vals.sum(), [x])[0]
            np.testing.assert_allclose(_to_f64(g_top).sum(), 12.0, atol=1e-4)

            msk = torch.tensor(arr > 0.0, device="cuda")
            ms = torch.masked_select(x, msk)
            g_ms = torch.autograd.grad(ms.sum(), [x])[0]
            np.testing.assert_allclose(_to_f64(g_ms), (arr > 0.0).astype(np.float64), atol=1e-5)

            u = torch.unique(torch.tensor(np.array([3, 1, 2, 1, 3], dtype=np.int32), device="cuda"))
            np.testing.assert_array_equal(u.cpu().numpy(), np.array([1, 2, 3], dtype=np.int32))
            nz = torch.nonzero(torch.tensor(np.array([[0, 1], [1, 0]], dtype=np.int32), device="cuda"), as_tuple=False)
            np.testing.assert_array_equal(nz.cpu().numpy(), np.array([[0, 1], [1, 0]], dtype=np.int64))
            ss = torch.searchsorted(
                torch.tensor(np.array([1.0, 2.0, 4.0], dtype=np.float32), device="cuda"),
                torch.tensor(np.array([0.5, 2.0, 5.0], dtype=np.float32), device="cuda"),
                right=False,
            )
            np.testing.assert_array_equal(ss.cpu().numpy(), np.array([0, 1, 3], dtype=np.int64))

            # 2. Embedding (plain & padding_idx=0) + gather/scatter/scatter_add/index_add/index_select/take/masked_fill
            ew_np = rng.standard_normal((10, 6)).astype(np.float32)
            ei_np = np.array([[0, 2, 2, 5], [1, 0, 7, 2]], dtype=np.int64)
            ew = torch.tensor(ew_np, device="cuda", requires_grad=True)
            ei = torch.tensor(ei_np, device="cuda")
            eo = F.embedding(ei, ew, padding_idx=0)
            gew = torch.autograd.grad(eo.sum(), [ew])[0]
            np.testing.assert_allclose(_to_f64(gew)[0], 0.0, atol=1e-5)
            np.testing.assert_allclose(_to_f64(gew)[2], 3.0, atol=1e-5)

            sx_np = rng.standard_normal((2, 5, 3)).astype(np.float32)
            src_np = rng.standard_normal((2, 4, 3)).astype(np.float32)
            w_out = torch.tensor(rng.standard_normal((2, 5, 3)).astype(np.float32), device="cuda")
            ia_idx = torch.tensor(np.array([0, 2, 2, 4], dtype=np.int64), device="cuda")
            sx = torch.tensor(sx_np, device="cuda", requires_grad=True)
            ssrc = torch.tensor(src_np, device="cuda", requires_grad=True)
            iao = sx.index_add(1, ia_idx, ssrc, alpha=0.5)
            g_sx, g_src = torch.autograd.grad((iao * w_out).sum(), [sx, ssrc])
            fd_src = _finite_diff_grad(lambda z: (sx.detach().index_add(1, ia_idx, z, alpha=0.5) * w_out).sum(), src_np)
            np.testing.assert_allclose(_to_f64(g_sx), _to_f64(w_out), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(_to_f64(g_src), fd_src, rtol=3e-3, atol=3e-3)

            # 3. Shape & pairwise linalg (flip, roll, triu, tril, trace, diag, repeat, outer, kron, mv, cross)
            ca_np = rng.standard_normal((2, 3, 2)).astype(np.float32)
            cb_np = rng.standard_normal((2, 3, 2)).astype(np.float32)
            cw = torch.tensor(rng.standard_normal((2, 3, 2)).astype(np.float32), device="cuda")
            ca = torch.tensor(ca_np, device="cuda", requires_grad=True)
            cb = torch.tensor(cb_np, device="cuda", requires_grad=True)
            g_ca, g_cb = torch.autograd.grad((torch.linalg.cross(ca, cb, dim=1) * cw).sum(), [ca, cb])
            fd_ca = _finite_diff_grad(lambda z: (torch.linalg.cross(z, cb.detach(), dim=1) * cw).sum(), ca_np)
            np.testing.assert_allclose(_to_f64(g_ca), fd_ca, rtol=3e-3, atol=3e-3)
            self.assertTrue(np.all(np.isfinite(_to_f64(g_cb))))

            ka_np = rng.standard_normal((2, 3)).astype(np.float32)
            kb_np = rng.standard_normal((2, 2)).astype(np.float32)
            kw = torch.tensor(rng.standard_normal((4, 6)).astype(np.float32), device="cuda")
            ka = torch.tensor(ka_np, device="cuda", requires_grad=True)
            kb = torch.tensor(kb_np, device="cuda", requires_grad=True)
            g_ka, _ = torch.autograd.grad((torch.kron(ka, kb) * kw).sum(), [ka, kb])
            fd_ka = _finite_diff_grad(lambda z: (torch.kron(z, kb.detach()) * kw).sum(), ka_np)
            np.testing.assert_allclose(_to_f64(g_ka), fd_ka, rtol=3e-3, atol=3e-3)

    def test_stageC_vision_pooling_pad_autograd(self):
        rng = np.random.default_rng(404)
        with jt.flag_scope(use_cuda=1):
            # 1. AvgPool2d, AdaptiveAvgPool2d, MaxPool2d (with & without indices)
            x_np = rng.standard_normal((1, 2, 6, 6)).astype(np.float32)
            w_ap = torch.tensor(rng.standard_normal((1, 2, 3, 3)).astype(np.float32), device="cuda")
            x = torch.tensor(x_np, device="cuda", requires_grad=True)
            g_ap = torch.autograd.grad((F.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=False) * w_ap).sum(), [x])[0]
            fd_ap = _finite_diff_grad(
                lambda z: (F.avg_pool2d(z, 3, stride=2, padding=1, count_include_pad=False) * w_ap).sum(), x_np
            )
            np.testing.assert_allclose(_to_f64(g_ap), fd_ap, rtol=3e-3, atol=3e-3)

            w_aap = torch.tensor(rng.standard_normal((1, 2, 4, 5)).astype(np.float32), device="cuda")
            g_aap = torch.autograd.grad((F.adaptive_avg_pool2d(x, (4, 5)) * w_aap).sum(), [x])[0]
            fd_aap = _finite_diff_grad(lambda z: (F.adaptive_avg_pool2d(z, (4, 5)) * w_aap).sum(), x_np)
            np.testing.assert_allclose(_to_f64(g_aap), fd_aap, rtol=3e-3, atol=3e-3)

            mp_out, mp_idx = F.max_pool2d(x, 2, stride=2, return_indices=True)
            g_mp = torch.autograd.grad((mp_out * w_ap).sum(), [x])[0]
            self.assertEqual(mp_idx.shape, (1, 2, 3, 3))
            self.assertTrue(np.all(np.isfinite(_to_f64(g_mp))))

            # 2. GridSample 2D (dx + dgrid) checked against finite differences
            gs_x_np = rng.standard_normal((1, 2, 5, 5)).astype(np.float32)
            gs_g_np = rng.uniform(-0.7, 0.7, (1, 3, 3, 2)).astype(np.float32) + 0.031
            gs_w = torch.tensor(rng.standard_normal((1, 2, 3, 3)).astype(np.float32), device="cuda")
            gx = torch.tensor(gs_x_np, device="cuda", requires_grad=True)
            gg = torch.tensor(gs_g_np, device="cuda", requires_grad=True)
            for pmode in ("zeros", "border", "reflection"):
                g_x, g_g = torch.autograd.grad(
                    (F.grid_sample(gx, gg, mode="bilinear", padding_mode=pmode, align_corners=False) * gs_w).sum(),
                    [gx, gg],
                )
                fd_x = _finite_diff_grad(
                    lambda z: (F.grid_sample(z, gg.detach(), mode="bilinear", padding_mode=pmode, align_corners=False) * gs_w).sum(),
                    gs_x_np,
                )
                fd_g = _finite_diff_grad(
                    lambda z: (F.grid_sample(gx.detach(), z, mode="bilinear", padding_mode=pmode, align_corners=False) * gs_w).sum(),
                    gs_g_np,
                    eps=2e-3,
                )
                np.testing.assert_allclose(_to_f64(g_x), fd_x, rtol=4e-3, atol=4e-3, err_msg=f"grid_sample dx {pmode}")
                np.testing.assert_allclose(_to_f64(g_g), fd_g, rtol=6e-3, atol=6e-3, err_msg=f"grid_sample dgrid {pmode}")

            # 3. Interpolate (bilinear, nearest, nearest-exact) + AffineGrid (bf16/fp32) + Pad (all 4 modes)
            w_rs = torch.tensor(rng.standard_normal((1, 2, 8, 9)).astype(np.float32), device="cuda")
            g_rs = torch.autograd.grad((F.interpolate(x, size=(8, 9), mode="bilinear", align_corners=False) * w_rs).sum(), [x])[0]
            fd_rs = _finite_diff_grad(
                lambda z: (F.interpolate(z, size=(8, 9), mode="bilinear", align_corners=False) * w_rs).sum(), x_np
            )
            np.testing.assert_allclose(_to_f64(g_rs), fd_rs, rtol=3e-3, atol=3e-3)

            th_np = rng.standard_normal((1, 2, 3)).astype(np.float32) * 0.5
            w_ag = torch.tensor(rng.standard_normal((1, 4, 5, 2)).astype(np.float32), device="cuda")
            th = torch.tensor(th_np, device="cuda", requires_grad=True)
            g_ag = torch.autograd.grad((F.affine_grid(th, (1, 2, 4, 5), align_corners=False) * w_ag).sum(), [th])[0]
            fd_ag = _finite_diff_grad(lambda z: (F.affine_grid(z, (1, 2, 4, 5), align_corners=False) * w_ag).sum(), th_np)
            np.testing.assert_allclose(_to_f64(g_ag), fd_ag, rtol=3e-3, atol=3e-3)

            for pmode in ("constant", "replicate", "reflect", "circular"):
                po = F.pad(x, (1, 2, 2, 1), mode=pmode)
                w_p = torch.tensor(rng.standard_normal(tuple(po.shape)).astype(np.float32), device="cuda")
                g_p = torch.autograd.grad((po * w_p).sum(), [x])[0]
                fd_p = _finite_diff_grad(lambda z: (F.pad(z, (1, 2, 2, 1), mode=pmode) * w_p).sum(), x_np)
                np.testing.assert_allclose(_to_f64(g_p), fd_p, rtol=3e-3, atol=3e-3, err_msg=f"pad {pmode}")

    def test_multi_output_async_sibling_hold(self):
        """Regression test for async worker race when a multi-output op is
        submitted through only one output (e.g. `idxs` in backward) while its
        unreached sibling (`vals`) is dropped concurrently on the main thread.
        """
        with jt.flag_scope(use_cuda=1, async_execution=1, async_min_caller_us=0):
            y = torch.randn(16, 16, device="cuda", dtype=torch.float32)
            for dt in (torch.bfloat16, torch.float32):
                x = torch.randn(32, 256, device="cuda", dtype=dt, requires_grad=True)
                im = torch.randn(2, 8, 12, 12, device="cuda", dtype=dt, requires_grad=True)
                cases = [
                    ("topk", lambda: torch.topk(x, 16, dim=-1)[0].sum(), x, 32 * 16),
                    ("sort", lambda: torch.sort(x, dim=-1)[0].sum(), x, 32 * 256),
                    ("max_dim", lambda: torch.max(x, dim=-1)[0].sum(), x, 32),
                    ("cummax", lambda: torch.cummax(x, dim=-1)[0].sum(), x, 32 * 256),
                    ("max_pool2d", lambda: F.max_pool2d(im, 2, stride=2).sum(), im, 2 * 8 * 6 * 6),
                ]
                for name, fn, inp, expected_sum in cases:
                    last_g = None
                    for _ in range(120):
                        with jt.flag_scope(auto_flush_ops=0):
                            out = fn()
                            g = torch.autograd.grad(out, [inp])[0]
                        with jt.flag_scope(auto_flush_ops=1):
                            _t = y + 1.0
                        del out
                        last_g = g
                        del _t
                    jt.sync_all(True)
                    g_val = _to_f64(last_g)
                    self.assertTrue(np.all(np.isfinite(g_val)), msg=f"{name} ({dt}) non-finite grad")
                    np.testing.assert_allclose(
                        g_val.sum(), float(expected_sum), rtol=2e-2, atol=1.0,
                        err_msg=f"{name} ({dt}) grad sum mismatch",
                    )

    def test_backend_dispatcher_and_remaining_op_grads(self):
        """Verify lock-free BackendOpDispatcher metadata and remaining CUDA op grads."""
        dispatched = set(jt.core.backend_dispatched_ops("cuda"))
        self.assertGreaterEqual(len(dispatched), 38)
        self.assertIn("softmax", dispatched)
        self.assertEqual(jt.core.backend_op_impl_name("cuda", "softmax"), "fast_softmax")
        self.assertEqual(set(jt.core.backend_op_dtypes("cuda", "softmax")), {"float32", "float16", "bfloat16"})
        self.assertEqual(jt.core.backend_dispatched_ops("cpu"), [])

        rng = np.random.default_rng(505)
        with jt.flag_scope(use_cuda=1):
            a_np = rng.standard_normal((4, 8)).astype(np.float32)
            b_np = rng.standard_normal((4, 8)).astype(np.float32) + 0.5
            w_np = rng.standard_normal((4, 8)).astype(np.float32)
            a = torch.tensor(a_np, device="cuda", requires_grad=True)
            b = torch.tensor(b_np, device="cuda", requires_grad=True)
            w = torch.tensor(w_np, device="cuda")

            # binary_ext (atan2), silu, glu, prelu, cosine_sim, dot, masked_fill, repeat, shape, gather
            g_a, g_b = torch.autograd.grad((torch.atan2(a, b) * w).sum(), [a, b])
            fd_a = _finite_diff_grad(lambda z: (torch.atan2(z, b.detach()) * w).sum(), a_np)
            np.testing.assert_allclose(_to_f64(g_a), fd_a, rtol=3e-3, atol=3e-3)
            self.assertTrue(np.all(np.isfinite(_to_f64(g_b))))

            g_silu = torch.autograd.grad((F.silu(a) * w).sum(), [a])[0]
            fd_silu = _finite_diff_grad(lambda z: (F.silu(z) * w).sum(), a_np)
            np.testing.assert_allclose(_to_f64(g_silu), fd_silu, rtol=3e-3, atol=3e-3)

            w_half = torch.tensor(rng.standard_normal((4, 4)).astype(np.float32), device="cuda")
            g_glu = torch.autograd.grad((F.glu(a, dim=-1) * w_half).sum(), [a])[0]
            fd_glu = _finite_diff_grad(lambda z: (F.glu(z, dim=-1) * w_half).sum(), a_np)
            np.testing.assert_allclose(_to_f64(g_glu), fd_glu, rtol=3e-3, atol=3e-3)

            pw = torch.tensor(np.array([0.25], dtype=np.float32), device="cuda", requires_grad=True)
            g_pa, g_pw = torch.autograd.grad((F.prelu(a, pw) * w).sum(), [a, pw])
            self.assertTrue(np.all(np.isfinite(_to_f64(g_pa))) and np.all(np.isfinite(_to_f64(g_pw))))

            g_cs1, g_cs2 = torch.autograd.grad(F.cosine_similarity(a, b, dim=-1).sum(), [a, b])
            self.assertTrue(np.all(np.isfinite(_to_f64(g_cs1))) and np.all(np.isfinite(_to_f64(g_cs2))))

            v1 = torch.tensor(a_np.reshape(-1), device="cuda", requires_grad=True)
            v2 = torch.tensor(b_np.reshape(-1), device="cuda", requires_grad=True)
            g_d1, g_d2 = torch.autograd.grad(torch.dot(v1, v2), [v1, v2])
            np.testing.assert_allclose(_to_f64(g_d1), b_np.reshape(-1), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(_to_f64(g_d2), a_np.reshape(-1), rtol=1e-4, atol=1e-4)

            msk = torch.tensor(a_np > 0.0, device="cuda")
            g_mf = torch.autograd.grad((a.masked_fill(msk, 0.0) * w).sum(), [a])[0]
            np.testing.assert_allclose(_to_f64(g_mf), np.where(a_np > 0.0, 0.0, w_np), rtol=1e-4, atol=1e-4)

            g_rep = torch.autograd.grad(a.repeat(2, 1).sum(), [a])[0]
            np.testing.assert_allclose(_to_f64(g_rep), np.full_like(a_np, 2.0), rtol=1e-4, atol=1e-4)

            g_sh = torch.autograd.grad((torch.flip(a, [1]) * w).sum(), [a])[0]
            np.testing.assert_allclose(_to_f64(g_sh), np.flip(w_np, axis=1), rtol=1e-4, atol=1e-4)

            idx = torch.tensor(np.array([[0, 2, 1, 3]] * 4, dtype=np.int64), device="cuda")
            g_ga = torch.autograd.grad(torch.gather(a, 1, idx).sum(), [a])[0]
            self.assertAlmostEqual(float(_to_f64(g_ga).sum()), 16.0, places=3)

            # cat2, cat_n, nll_loss, arg_reduce, cumminmax, reduce_ext
            c_out2 = torch.cat([a, b], dim=1)
            g_c2a, g_c2b = torch.autograd.grad(c_out2.sum(), [a, b])
            np.testing.assert_allclose(_to_f64(g_c2a), np.ones_like(a_np), atol=1e-5)
            np.testing.assert_allclose(_to_f64(g_c2b), np.ones_like(b_np), atol=1e-5)

            c_out3 = torch.stack([a, b, a], dim=0)
            g_c3 = torch.autograd.grad(c_out3.sum(), [a])[0]
            np.testing.assert_allclose(_to_f64(g_c3), np.full_like(a_np, 2.0), atol=1e-5)

            tgt = torch.tensor(np.array([0, 3, 5, 7], dtype=np.int64), device="cuda")
            g_nll = torch.autograd.grad(F.nll_loss(F.log_softmax(a, dim=-1), tgt), [a])[0]
            self.assertTrue(np.all(np.isfinite(_to_f64(g_nll))))

            g_ar = torch.autograd.grad(torch.max(a, dim=-1)[0].sum(), [a])[0]
            self.assertAlmostEqual(float(_to_f64(g_ar).sum()), 4.0, places=3)

            g_cm = torch.autograd.grad(torch.cummax(a, dim=-1)[0].sum(), [a])[0]
            self.assertAlmostEqual(float(_to_f64(g_cm).sum()), 32.0, places=3)

            g_re = torch.autograd.grad(torch.logsumexp(a, dim=-1).sum(), [a])[0]
            self.assertAlmostEqual(float(_to_f64(g_re).sum()), 4.0, places=3)

            # 2nd-order checks for native bwd ops (avg_pool_bwd, max_pool_bwd, pad4d_bwd, resize_bwd)
            im = torch.tensor(rng.standard_normal((1, 2, 6, 6)).astype(np.float32), device="cuda", requires_grad=True)
            v_im = torch.tensor(rng.standard_normal((1, 2, 6, 6)).astype(np.float32), device="cuda")
            for fn_2nd in (
                lambda z: (F.avg_pool2d(z, 2, stride=2) ** 2).sum(),
                lambda z: (F.max_pool2d(z, 2, stride=2) ** 2).sum(),
                lambda z: (F.pad(z, (1, 1, 1, 1), mode="reflect") ** 2).sum(),
                lambda z: (F.interpolate(z, size=(8, 8), mode="bilinear", align_corners=False) ** 2).sum(),
            ):
                g1 = torch.autograd.grad(fn_2nd(im), [im], create_graph=True)[0]
                g2 = torch.autograd.grad((g1 * v_im).sum(), [im])[0]
                self.assertTrue(np.all(np.isfinite(_to_f64(g2))))

    def test_phase2_no_grad_dispatch_priority(self):
        """Plain gather/index_add/grid_sample route to precompiled ops even under no_grad."""
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            x2d = torch.randn((16, 64), device="cuda", dtype=torch.float32)
            idx2d = torch.randint(0, 64, (16, 32), device="cuda", dtype=torch.int64)
            g_out = torch.gather(x2d, 1, idx2d)
            self.assertEqual(g_out._producer_name(), "fast_gather")

            src2d = torch.randn((8, 64), device="cuda", dtype=torch.float32)
            idx1d = torch.randint(0, 16, (8,), device="cuda", dtype=torch.int64)
            ia_out = x2d.index_add(0, idx1d, src2d, alpha=0.5)
            self.assertEqual(ia_out._producer_name(), "fast_scatter")

            # Fused row-scaled MoE source still routes to the specialized kernel.
            scale = torch.randn((8, 1), device="cuda", dtype=torch.float32)
            ia_scaled = x2d.index_add(0, idx1d, src2d * scale)
            self.assertEqual(ia_scaled._producer_name(), "code")

            # Spatial grid_sample (W_out > 8) routes to precompiled fast_grid_sample.
            im = torch.randn((2, 8, 16, 16), device="cuda", dtype=torch.float32)
            grid = torch.zeros((2, 16, 16, 2), device="cuda", dtype=torch.float32)
            gs_out = F.grid_sample(im, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            self.assertEqual(gs_out._producer_name(), "fast_grid_sample")

    def test_embedding_max_norm_tracks_inplace_mutation_and_version(self):
        with jt.flag_scope(use_cuda=1):
            w = torch.tensor([[3.0, 4.0], [0.5, 0.0]], device="cuda", dtype=torch.float32)
            idx = torch.tensor([0], device="cuda", dtype=torch.int64)
            v_before = w._version
            # Even if the returned embedding output is dropped before sync,
            # the tracked in-place renorm must mutate weight and bump _version.
            _ = F.embedding(idx, w, max_norm=1.0)
            del _
            self.assertGreater(w._version, v_before)
            w_np = _to_f64(w)
            np.testing.assert_allclose(np.linalg.norm(w_np[0]), 1.0, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(w_np[1], [0.5, 0.0], rtol=1e-5, atol=1e-5)

            # Trainable leaf weight in grad mode must also renorm cleanly and stay differentiable.
            wt = torch.tensor([[3.0, 4.0], [0.5, 0.0]], device="cuda", dtype=torch.float32, requires_grad=True)
            vt_before = wt._version
            out_t = F.embedding(idx, wt, max_norm=1.0)
            self.assertGreater(wt._version, vt_before)
            np.testing.assert_allclose(_to_f64(out_t), [[0.6, 0.8]], rtol=1e-4, atol=1e-4)
            gw = torch.autograd.grad(out_t.sum(), [wt])[0]
            np.testing.assert_allclose(_to_f64(gw), [[1.0, 1.0], [0.0, 0.0]], rtol=1e-5, atol=1e-5)

    def test_gather_float64_autograd_fallback(self):
        with jt.flag_scope(use_cuda=1):
            x_np = np.arange(12, dtype=np.float64).reshape(3, 4)
            x = torch.tensor(x_np, device="cuda", dtype=torch.float64, requires_grad=True)
            idx_g = torch.tensor([[0, 2], [1, 3], [2, 0]], device="cuda", dtype=torch.int64)
            out_g = torch.gather(x, 1, idx_g)
            g_g = torch.autograd.grad(out_g.sum(), [x])[0]
            self.assertEqual(g_g.dtype, torch.float64)
            self.assertAlmostEqual(float(_to_f64(g_g).sum()), 6.0, places=5)

            idx_sel = torch.tensor([0, 2, 0], device="cuda", dtype=torch.int64)
            out_sel = torch.index_select(x, 0, idx_sel)
            g_sel = torch.autograd.grad(out_sel.sum(), [x])[0]
            np.testing.assert_allclose(_to_f64(g_sel).sum(axis=1), [8.0, 0.0, 4.0], rtol=1e-5, atol=1e-5)

            idx_tk = torch.tensor([1, 5, 1], device="cuda", dtype=torch.int64)
            out_tk = torch.take(x, idx_tk)
            g_tk = torch.autograd.grad(out_tk.sum(), [x])[0]
            expected_tk = np.zeros(12, dtype=np.float64)
            expected_tk[1] = 2.0
            expected_tk[5] = 1.0
            np.testing.assert_allclose(_to_f64(g_tk).reshape(-1), expected_tk, rtol=1e-5, atol=1e-5)

            # Direct jt.core.ops.fast_gather on FP64 with negative indices must wrap in backward.
            neg_idx = torch.tensor([[-1, 0], [-2, 1], [0, -1]], device="cuda", dtype=torch.int64)
            direct_g = jt.core.ops.fast_gather(x, neg_idx, 1, 0)
            g_direct = jt.grad(direct_g.sum(), x)
            expected_direct = np.array(
                [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            np.testing.assert_allclose(g_direct.numpy(), expected_direct, rtol=1e-5, atol=1e-5)

    def test_int32_scatter_add_and_index_add_exact_precision(self):
        with jt.flag_scope(use_cuda=1):
            big = 16777217  # 2^24 + 1, loses precision if rounded through float32
            base = torch.zeros((4,), device="cuda", dtype=torch.int32)
            idx = torch.tensor([1], device="cuda", dtype=torch.int64)
            src = torch.tensor([big], device="cuda", dtype=torch.int32)

            out_sa = base.scatter_add(0, idx, src)
            np.testing.assert_array_equal(out_sa.cpu().numpy(), np.array([0, big, 0, 0], dtype=np.int32))

            out_ia1 = base.index_add(0, idx, src, alpha=1)
            np.testing.assert_array_equal(out_ia1.cpu().numpy(), np.array([0, big, 0, 0], dtype=np.int32))

            out_ia2 = base.index_add(0, idx, src, alpha=2)
            np.testing.assert_array_equal(out_ia2.cpu().numpy(), np.array([0, big * 2, 0, 0], dtype=np.int32))

            one_src = torch.tensor([1], device="cuda", dtype=torch.int32)
            out_ia_big_alpha = base.index_add(0, idx, one_src, alpha=big)
            np.testing.assert_array_equal(out_ia_big_alpha.cpu().numpy(), np.array([0, big, 0, 0], dtype=np.int32))

    def test_nll_loss_all_ignored_mean_grad_and_empty_classes(self):
        with jt.flag_scope(use_cuda=1):
            logits = torch.randn((4, 5), device="cuda", dtype=torch.float32, requires_grad=True)
            all_ign = torch.full((4,), -100, device="cuda", dtype=torch.int64)
            loss = F.nll_loss(logits, all_ign, ignore_index=-100, reduction="mean")
            g = torch.autograd.grad(loss, [logits])[0]
            g_np = _to_f64(g)
            self.assertTrue(np.all(np.isfinite(g_np)), msg=f"non-finite grad on all-ignored nll_loss: {g_np}")
            np.testing.assert_allclose(g_np, np.zeros((4, 5), dtype=np.float64), atol=1e-6)

            # [N, 0] empty-class input with all-ignored targets must preserve autograd edge.
            empty_logits = torch.zeros((3, 0), device="cuda", dtype=torch.float32, requires_grad=True)
            empty_tgt = torch.full((3,), -100, device="cuda", dtype=torch.int64)
            out_sum = F.nll_loss(empty_logits, empty_tgt, ignore_index=-100, reduction="sum")
            np.testing.assert_allclose(_to_f64(out_sum), 0.0, atol=1e-6)
            g_empty = torch.autograd.grad(out_sum, [empty_logits])[0]
            self.assertEqual(tuple(g_empty.shape), (3, 0))

            # [N, 0] with non-ignored targets must raise IndexError instead of silent zero read.
            bad_tgt = torch.zeros((3,), device="cuda", dtype=torch.int64)
            with self.assertRaises(IndexError):
                F.nll_loss(empty_logits, bad_tgt, ignore_index=-100, reduction="sum")

            # Active targets whose class weights [1, -1, 0] cancel to 0 preserve divide-by-zero
            # on non-zero-weight active rows while keeping zero-weight and ignored rows strictly 0.
            logits_w = torch.randn((4, 3), device="cuda", dtype=torch.float32, requires_grad=True)
            tgt_w = torch.tensor([0, 1, 2, -100], device="cuda", dtype=torch.int64)
            cls_w = torch.tensor([1.0, -1.0, 0.0], device="cuda", dtype=torch.float32)
            loss_w = F.nll_loss(logits_w, tgt_w, weight=cls_w, ignore_index=-100, reduction="mean")
            gw = _to_f64(torch.autograd.grad(loss_w, [logits_w])[0])
            np.testing.assert_allclose(gw[2], [0.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(gw[3], [0.0, 0.0, 0.0], atol=1e-6)
            self.assertFalse(np.isfinite(gw[0, 0]))
            self.assertFalse(np.isfinite(gw[1, 1]))

    def test_scalar_slice_fill_updates_version_immediately_without_double_bump(self):
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            x = torch.zeros((4, 4), device="cuda", dtype=torch.float32)
            v0 = x._version
            x[:] = 1.0
            # Must bump immediately before sync/materialization.
            self.assertEqual(x._version, v0 + 1)
            np.testing.assert_allclose(_to_f64(x), np.ones((4, 4), dtype=np.float64), atol=1e-6)
            # First run must not double-increment _version.
            self.assertEqual(x._version, v0 + 1)

            x[1:3, 0:2] = 5.0
            self.assertEqual(x._version, v0 + 2)
            expected = np.ones((4, 4), dtype=np.float64)
            expected[1:3, 0:2] = 5.0
            np.testing.assert_allclose(_to_f64(x), expected, atol=1e-6)
            self.assertEqual(x._version, v0 + 2)

        # Verify storage version is not double-incremented on first execution after a pending slice fill:
        # a differentiable consumer built right after the fill and synced before backward must succeed.
        with jt.flag_scope(use_cuda=1):
            y = torch.zeros((4, 4), device="cuda", dtype=torch.float32)
            with torch.no_grad():
                y[0:2, :] = 3.0
            w = torch.ones((4, 4), device="cuda", dtype=torch.float32, requires_grad=True)
            out = (y * w).sum()
            out.sync()
            gw = torch.autograd.grad(out, [w])[0]
            expected_y = np.zeros((4, 4), dtype=np.float64)
            expected_y[0:2, :] = 3.0
            np.testing.assert_allclose(_to_f64(gw), expected_y, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
