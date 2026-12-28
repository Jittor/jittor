"""Targeted CUDA regressions for Track B training-loop core fast paths."""

import collections
import math
import unittest

import numpy as np
import torch

import jittor as jt
from _helpers import capability as _test_capability


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestTrainingLoopFastPathsCuda(unittest.TestCase):
    def test_large_1d_vector_norm_and_widen_provenance(self):
        rng = np.random.default_rng(101)
        arr = rng.standard_normal(131072).astype(np.float32)

        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()
            for dtype, np_dt, rtol, atol in (
                (torch.float32, np.float32, 1e-5, 1e-5),
                (torch.float64, np.float64, 1e-10, 1e-10),
                (torch.float16, np.float16, 2e-2, 2e-2),
                (torch.bfloat16, np.float32, 2e-2, 2e-2),
            ):
                scale = 0.1 if dtype is torch.float16 else 1.0
                x = torch.tensor(arr * scale, device="cuda", dtype=dtype)
                x_np = x.detach().double().cpu().numpy()
                jt.sync_all(True)

                for ord_val in (1, 2, math.inf):
                    if ord_val == 1:
                        want = float(np.sum(np.abs(x_np)))
                    elif ord_val == 2:
                        want = float(np.sqrt(np.sum(x_np * x_np)))
                    else:
                        want = float(np.max(np.abs(x_np)))

                    for dim in (None, 0):
                        for keepdim in (False, True):
                            got = torch.linalg.vector_norm(x, ord=ord_val, dim=dim, keepdim=keepdim)
                            self.assertEqual(got.dtype, dtype)
                            expected_shape = (1,) if keepdim else ()
                            self.assertEqual(tuple(got.shape), expected_shape)
                            got_val = float(got.detach().double().cpu().item())
                            np.testing.assert_allclose(got_val, want, rtol=rtol, atol=atol)

                # Pending (unfinished) large 1D tensor hits lazy multi_tensor_l2_norm.
                pend = x * 0.5
                got_pend = torch.linalg.vector_norm(pend, ord=2)
                want_pend = float(np.sqrt(np.sum((x_np * 0.5) ** 2)))
                self.assertEqual(got_pend.dtype, dtype)
                np.testing.assert_allclose(
                    float(got_pend.detach().double().cpu().item()),
                    want_pend, rtol=rtol, atol=atol,
                )

            # Explicit float16 L1 overflow parity (> 65504 -> +inf in float16).
            f16_big = torch.ones((131072,), device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            f16_l1 = torch.linalg.vector_norm(f16_big, ord=1)
            self.assertEqual(f16_l1.dtype, torch.float16)
            self.assertTrue(math.isinf(float(f16_l1.detach().double().cpu().item())))

            # Zero-copy .to(torch.float64).detach() widening parity AND
            # mutation invalidation check when source is modified afterwards.
            src = torch.tensor(arr, device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            widened = src.data.to(torch.float64).detach()
            want_f64 = float(np.sqrt(np.sum(arr.astype(np.float64) ** 2)))
            got_f64 = torch.linalg.vector_norm(widened, ord=2.0)
            self.assertEqual(got_f64.dtype, torch.float64)
            np.testing.assert_allclose(float(got_f64.cpu().item()), want_f64, rtol=1e-10, atol=1e-10)

            widened2 = src.to(torch.float64).detach()
            src.mul_(3.0)  # Mutate original after lazy float64 cast was built.
            got_after_mut = torch.linalg.vector_norm(widened2, ord=2.0)
            self.assertEqual(got_after_mut.dtype, torch.float64)
            np.testing.assert_allclose(
                float(got_after_mut.cpu().item()), want_f64, rtol=1e-10, atol=1e-10,
            )

            # Autograd parity: differentiable vector_norm must keep gradients.
            x_grad = torch.tensor(arr[:1024], device="cuda", dtype=torch.float32, requires_grad=True)
            y = torch.linalg.vector_norm(x_grad, ord=2.0)
            y.backward()
            want_g = arr[:1024] / np.linalg.norm(arr[:1024])
            np.testing.assert_allclose(x_grad.grad.detach().cpu().numpy(), want_g, rtol=1e-5, atol=1e-5)
            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_foreach_norm_cuda_parity(self):
        rng = np.random.default_rng(102)
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()
            with self.assertRaises(RuntimeError):
                torch._foreach_norm([])

            a = torch.tensor(rng.standard_normal((16,)), device="cuda", dtype=torch.float32)
            b = torch.tensor(rng.standard_normal((64, 32)), device="cuda", dtype=torch.float16)
            c = torch.tensor(rng.standard_normal((131072,)), device="cuda", dtype=torch.bfloat16)
            d = torch.tensor(rng.standard_normal((32, 16)), device="cuda", dtype=torch.float64).t()
            empty = torch.empty((0,), device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            # Empty tensor infinity norm and narrowing dtype requests match PyTorch 2.11 errors.
            with self.assertRaises(RuntimeError):
                torch._foreach_norm([empty], ord=float("inf"))
            for tensors, order, dtype in (([empty], -1, None), ([a], True, None),
                                          ([a], 2, torch.int32), ([a.long()], 2, None)):
                with self.assertRaises(RuntimeError):
                    torch._foreach_norm(tensors, ord=order, dtype=dtype)
            with self.assertRaises(RuntimeError):
                torch._foreach_norm([a], ord=2, dtype=torch.float16)
            with self.assertRaises(RuntimeError):
                torch._foreach_norm([d], ord=2, dtype=torch.float32)

            for ord_val in (1, 2, float("inf")):
                base_tensors = [a, b, c, d] if ord_val == float("inf") else [a, b, c, d, empty]
                f32_tensors = [a, b, c] if ord_val == float("inf") else [a, b, c, empty]
                for tensors, req_dtype in (
                    (base_tensors, None),
                    (f32_tensors, torch.float32),
                    (base_tensors, torch.float64),
                ):
                    out = torch._foreach_norm(tensors, ord=ord_val, dtype=req_dtype)
                    self.assertEqual(len(out), len(tensors))
                    for src, got in zip(tensors, out):
                        expected_dt = req_dtype if req_dtype is not None else src.dtype
                        self.assertEqual(got.dtype, expected_dt)
                        if src.numel() == 0:
                            self.assertEqual(float(got.detach().double().cpu().item()), 0.0)
                            continue
                        ref = torch.linalg.vector_norm(
                            (src.to(req_dtype) if req_dtype is not None else src).reshape(-1),
                            ord=ord_val,
                        )
                        rtol = 2e-2 if expected_dt in (torch.float16, torch.bfloat16) else 1e-5
                        np.testing.assert_allclose(
                            float(got.detach().double().cpu().item()),
                            float(ref.detach().double().cpu().item()),
                            rtol=rtol, atol=rtol,
                        )

            # Narrowing cast dtype=float16 from float32 must raise RuntimeError (matching PyTorch 2.11).
            narrow_in = [torch.tensor(rng.standard_normal((1024,)), device="cuda", dtype=torch.float32)]
            with self.assertRaises(RuntimeError):
                torch._foreach_norm(narrow_in, ord=2, dtype=torch.float16)

            # Autograd parity when requires_grad=True.
            xg = torch.tensor(rng.standard_normal((64,)).astype(np.float32), device="cuda", requires_grad=True)
            res_g = torch._foreach_norm([xg], ord=2)[0]
            res_g.backward()
            xnp = xg.detach().cpu().numpy()
            np.testing.assert_allclose(xg.grad.detach().cpu().numpy(), xnp / np.linalg.norm(xnp), rtol=1e-5, atol=1e-5)
            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_clip_grad_norm_pending_views_overlap_and_nonfinite(self):
        rng = np.random.default_rng(103)
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()

            # 1) Pending (unmaterialized) grads + clipping & non-clipping.
            a = torch.tensor(rng.standard_normal((64, 32)).astype(np.float32), device="cuda")
            b = torch.tensor(rng.standard_normal((128,)).astype(np.float32), device="cuda")
            jt.sync_all(True)
            p1 = torch.nn.Parameter(torch.zeros((64, 32), device="cuda"))
            p2 = torch.nn.Parameter(torch.zeros((128,), device="cuda"))
            p1.grad = a * 2.0 + 0.5  # pending!
            p2.grad = b * 3.0 - 0.25  # pending!
            g1_ref = (a.detach().cpu().numpy() * 2.0 + 0.5).astype(np.float32)
            g2_ref = (b.detach().cpu().numpy() * 3.0 - 0.25).astype(np.float32)
            want_norm = float(np.sqrt(np.sum(g1_ref.astype(np.float64) ** 2) + np.sum(g2_ref.astype(np.float64) ** 2)))
            got_norm = torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=1.0, norm_type=2.0)
            np.testing.assert_allclose(float(got_norm.cpu().item()), want_norm, rtol=1e-5, atol=1e-5)
            coef = min(1.0 / (want_norm + 1e-6), 1.0)
            np.testing.assert_allclose(p1.grad.detach().cpu().numpy(), g1_ref * coef, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(p2.grad.detach().cpu().numpy(), g2_ref * coef, rtol=1e-5, atol=1e-5)

            # Unclipped (max_norm large) leaves grads unchanged.
            snap1 = p1.grad.detach().cpu().numpy().copy()
            got_unclipped = torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=1e6, norm_type=2.0)
            np.testing.assert_allclose(float(got_unclipped.cpu().item()), 1.0, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(p1.grad.detach().cpu().numpy(), snap1, rtol=1e-6, atol=1e-6)

            # 2) Contiguous offset views (ZeRO flat gradient bucket).
            flat = torch.tensor(rng.standard_normal(512).astype(np.float32), device="cuda")
            jt.sync_all(True)
            flat_ptr = flat.data_ptr()
            flat_orig = flat.detach().cpu().numpy().copy()
            v1 = flat[:256].view(16, 16)
            v2 = flat[256:].view(8, 32)
            q1 = torch.nn.Parameter(torch.zeros((16, 16), device="cuda"))
            q2 = torch.nn.Parameter(torch.zeros((8, 32), device="cuda"))
            q1.grad = v1
            q2.grad = v2
            want_n2 = float(np.linalg.norm(flat_orig.astype(np.float64)))
            got_n2 = torch.nn.utils.clip_grad_norm_([q1, q2], max_norm=2.0, norm_type=2.0)
            self.assertEqual(flat.data_ptr(), flat_ptr)
            coef2 = min(2.0 / (want_n2 + 1e-6), 1.0)
            np.testing.assert_allclose(float(got_n2.cpu().item()), want_n2, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(flat.detach().cpu().numpy(), flat_orig * coef2, rtol=1e-5, atol=1e-5)

            # 3) Overlapping views must fall back safely without corrupting.
            ov_flat = torch.ones((128,), device="cuda", dtype=torch.float32) * 4.0
            jt.sync_all(True)
            o1 = torch.nn.Parameter(torch.zeros((96,), device="cuda"))
            o2 = torch.nn.Parameter(torch.zeros((96,), device="cuda"))
            o1.grad = ov_flat[:96]
            o2.grad = ov_flat[32:]
            ov_norm = torch.nn.utils.clip_grad_norm_([o1, o2], max_norm=1.0, norm_type=2.0)
            expected_ov_norm = math.sqrt(2.0 * 96.0 * 16.0)
            np.testing.assert_allclose(float(ov_norm.cpu().item()), expected_ov_norm, rtol=1e-4, atol=1e-4)

            # 4) error_if_nonfinite=True raises on NaN and Inf.
            for bad_val in (float("nan"), float("inf")):
                bp = torch.nn.Parameter(torch.zeros((8,), device="cuda"))
                bp.grad = torch.full((8,), bad_val, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                with self.assertRaises(RuntimeError):
                    torch.nn.utils.clip_grad_norm_([bp], max_norm=1.0, error_if_nonfinite=True)

            # 5) L1 and Inf norms + uniform float16 L1 overflow.
            for norm_type in (1.0, float("inf")):
                gp = torch.nn.Parameter(torch.zeros((64,), device="cuda"))
                arr64 = rng.standard_normal(64).astype(np.float32) * 5.0
                gp.grad = torch.tensor(arr64, device="cuda")
                jt.sync_all(True)
                got_nt = torch.nn.utils.clip_grad_norm_([gp], max_norm=1.0, norm_type=norm_type)
                want_nt = float(np.sum(np.abs(arr64))) if norm_type == 1.0 else float(np.max(np.abs(arr64)))
                np.testing.assert_allclose(float(got_nt.cpu().item()), want_nt, rtol=1e-5, atol=1e-5)

            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_copy_views_zero_pattern_overlap_and_mul_clone_alias(self):
        rng = np.random.default_rng(104)
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()

            # 1) Contiguous offset view copy_ + storage pointer preservation.
            buf = torch.zeros((256,), device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            ptr0 = buf.data_ptr()
            sub = buf[64:192].view(8, 16)
            src = torch.tensor(rng.standard_normal((8, 16)).astype(np.float32), device="cuda")
            sub.copy_(src * 2.0 + 1.0)  # pending expression into offset view!
            self.assertEqual(buf.data_ptr(), ptr0)
            want = np.zeros((256,), dtype=np.float32)
            want[64:192] = (src.detach().cpu().numpy() * 2.0 + 1.0).reshape(-1)
            np.testing.assert_allclose(buf.detach().cpu().numpy(), want, rtol=1e-6, atol=1e-6)

            # 2) ZeRO bit16_flat.data.copy_(fp32_flat.data) with persistent reshape->getitem param views.
            for target_dt in (torch.float16, torch.bfloat16, torch.float32):
                b16_flat = torch.zeros((256,), device="cuda", dtype=target_dt)
                jt.sync_all(True)
                p_view1 = b16_flat[:128].view(8, 16)
                p_view2 = b16_flat[128:].view(16, 8)
                v1_ptr = p_view1.data_ptr()
                fp32_flat = torch.tensor(rng.standard_normal(256).astype(np.float32), device="cuda")
                jt.sync_all(True)
                b16_flat.data.copy_(fp32_flat.data)
                self.assertEqual(p_view1.data_ptr(), v1_ptr)
                expected = fp32_flat.to(target_dt).detach().float().cpu().numpy()
                np.testing.assert_allclose(p_view1.detach().float().cpu().numpy().reshape(-1), expected[:128], rtol=1e-3, atol=1e-3)
                np.testing.assert_allclose(p_view2.detach().float().cpu().numpy().reshape(-1), expected[128:], rtol=1e-3, atol=1e-3)

            # 3) Self-copy succeeds while partially overlapping slice copy_ is rejected before writing.
            x_self = torch.arange(16, device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            x_ptr = x_self.data_ptr()
            x_self[2:10].copy_(x_self[2:10])
            self.assertEqual(x_self.data_ptr(), x_ptr)
            np.testing.assert_array_equal(x_self.detach().cpu().numpy(), np.arange(16, dtype=np.float32))

            with self.assertRaises(Exception):
                x_self[1:10].copy_(x_self[0:9])
            np.testing.assert_array_equal(x_self.detach().cpu().numpy(), np.arange(16, dtype=np.float32))

            # DLPack exported storage preserves pointer identity across copy_.
            dlp_t = torch.zeros((32,), device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            dlp_cap = torch.utils.dlpack.to_dlpack(dlp_t)
            dlp_alias = torch.utils.dlpack.from_dlpack(dlp_cap)
            dlp_ptr = dlp_t.data_ptr()
            dlp_t.copy_(torch.arange(32, device="cuda", dtype=torch.float32))
            self.assertEqual(dlp_t.data_ptr(), dlp_ptr)
            self.assertEqual(dlp_alias.data_ptr(), dlp_ptr)
            np.testing.assert_array_equal(dlp_alias.detach().cpu().numpy(), np.arange(32, dtype=np.float32))

            # 4) Pending CloneOp .data alias + sibling .grad alias mul_(pending scalar).
            grad_buf = torch.tensor(rng.standard_normal(1024).astype(np.float32), device="cuda")
            jt.sync_all(True)
            orig_g = grad_buf.detach().cpu().numpy().copy()
            holder_p = torch.nn.Parameter(torch.zeros((1024,), device="cuda"))
            holder_p.grad = grad_buf  # creates sibling CloneOp on grad_buf!
            scale_t = torch.tensor(2.0, device="cuda", dtype=torch.float64) * 0.25  # pending f64 scalar
            grad_buf.data.mul_(scale_t)
            np.testing.assert_allclose(grad_buf.detach().cpu().numpy(), orig_g * 0.5, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(holder_p.grad.detach().cpu().numpy(), orig_g * 0.5, rtol=1e-6, atol=1e-6)

            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_new_empty_fast_cuda_path(self):
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()
            base = torch.zeros((4, 4), device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            e1 = base.new_empty((8, 16))
            self.assertEqual(tuple(e1.shape), (8, 16))
            self.assertEqual(e1.dtype, torch.float32)
            self.assertEqual(e1.device.type, "cuda")
            self.assertFalse(e1.requires_grad)

            e2 = base.new_empty(3, 5, dtype=torch.bfloat16)
            self.assertEqual(tuple(e2.shape), (3, 5))
            self.assertEqual(e2.dtype, torch.bfloat16)
            self.assertEqual(e2.device.type, "cuda")

            e3 = base.new_empty((2, 2), requires_grad=True)
            self.assertTrue(e3.requires_grad)
            self.assertEqual(e3.device.type, "cuda")

            e_cpu = base.new_empty((2, 3), device="cpu")
            self.assertEqual(e_cpu.device.type, "cpu")
            self.assertEqual(tuple(e_cpu.shape), (2, 3))

            meta_base = torch.empty((2, 2), device="meta", dtype=torch.float16)
            e_meta = meta_base.new_empty((4, 5))
            self.assertTrue(getattr(e_meta, "is_meta", False))
            self.assertEqual(tuple(e_meta.shape), (4, 5))
            self.assertEqual(e_meta.dtype, torch.float16)
            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_scalar_setitem_eager_dag_verl_grpo_and_view_safety(self):
        from jittor.compat.torch.installers.tensor import method_api

        rng = np.random.default_rng(105)
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()

            # 1) Full verl.grpo-style loop with 32 views in id2score:
            #    must have ZERO _copy_detached_storage fallbacks, exact parity,
            #    and preserve scores.data_ptr() + view visibility.
            r_np = rng.standard_normal((32, 512)).astype(np.float32)
            groups = np.arange(32) // 4
            r = torch.tensor(r_np, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            orig_cds = method_api._copy_detached_storage
            cds_calls = [0]

            def counted_cds(*args, **kwargs):
                cds_calls[0] += 1
                return orig_cds(*args, **kwargs)

            method_api._copy_detached_storage = counted_cds
            try:
                with torch.no_grad():
                    scores = r.sum(dim=-1)
                    id2score = collections.defaultdict(list)
                    views = []
                    for i in range(32):
                        v = scores[i]
                        views.append(v)
                        id2score[groups[i]].append(v)
                    ptr_before = scores.data_ptr()
                    id2mean, id2std = {}, {}
                    for idx in id2score:
                        st = torch.stack(id2score[idx])
                        id2mean[idx] = torch.mean(st)
                        id2std[idx] = torch.std(st)
                    for i in range(32):
                        scores[i] = (scores[i] - id2mean[groups[i]]) / (id2std[groups[i]] + 1e-6)
                jt.sync_all(True)
            finally:
                method_api._copy_detached_storage = orig_cds

            self.assertEqual(cds_calls[0], 0)
            self.assertEqual(scores.data_ptr(), ptr_before)

            scores_ref = r_np.sum(axis=-1).astype(np.float64)
            want = np.empty(32, dtype=np.float64)
            for g in range(8):
                sl = scores_ref[g * 4:(g + 1) * 4]
                m = sl.mean()
                s = sl.std(ddof=1)
                want[g * 4:(g + 1) * 4] = (sl - m) / (s + 1e-6)
            got = scores.detach().cpu().numpy()
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
            # Every retained 0D view must reflect the in-place write!
            for i in range(32):
                np.testing.assert_allclose(float(views[i].cpu().item()), want[i], rtol=1e-5, atol=1e-5)

            # 2) Self-referencing and commutative constant DAGs across f32/f16/bf16.
            for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 2e-2), (torch.bfloat16, 2e-2)):
                x = torch.tensor([2.0, 3.0, 4.0, 5.0], device="cuda", dtype=dtype)
                y = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=dtype)
                jt.sync_all(True)
                x_ptr = x.data_ptr()
                pending_leaf = y.sum() * 0.25  # unfinished leaf (value = 2.5)
                with torch.no_grad():
                    x[0] = x[0] * x[0]
                    x[1] = (x[1] + 1.0) / (x[1] + 2.0)
                    x[2] = 3.0 + x[2]
                    x[3] = 2.0 * (x[3] - pending_leaf)
                self.assertEqual(x.data_ptr(), x_ptr)
                np.testing.assert_allclose(
                    x.detach().float().cpu().numpy(),
                    np.array([4.0, 0.8, 7.0, 5.0], dtype=np.float32),
                    rtol=tol, atol=tol,
                )

            # 3) Viewless tensor with .data alias preserves storage identity on setitem.
            z = torch.zeros((8,), device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            z_alias = z.data
            z_ptr = z.data_ptr()
            with torch.no_grad():
                for i in range(8):
                    z[i] = (z[i] + float(i + 1)) * 2.0
            self.assertEqual(z.data_ptr(), z_ptr)
            self.assertEqual(z_alias.data_ptr(), z_ptr)
            np.testing.assert_allclose(
                z_alias.detach().cpu().numpy(),
                np.arange(1, 9, dtype=np.float32) * 2.0,
                rtol=1e-6, atol=1e-6,
            )

            # 4) Differentiable setitem under grad enabled preserves autograd.
            w = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32, requires_grad=True)
            out = w.clone()
            out[1] = w[2] * 5.0
            out.sum().backward()
            np.testing.assert_allclose(
                w.grad.detach().cpu().numpy(),
                np.array([1.0, 0.0, 6.0, 1.0], dtype=np.float32),
                rtol=1e-6, atol=1e-6,
            )
            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_adamw_flat_partition_views_and_grad_accum(self):
        rng = np.random.default_rng(106)
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()

            # 1) ZeRO fp32_partition pattern: flat buffer with finished views + pending grad.
            init = rng.standard_normal(512).astype(np.float32)
            g_arr = rng.standard_normal(512).astype(np.float32)

            p_fast = torch.nn.Parameter(torch.tensor(init, device="cuda"))
            p_ref = torch.nn.Parameter(torch.tensor(init, device="cuda"))
            jt.sync_all(True)
            # Create persistent finished views on p_fast (triggers saved_storage_versions check).
            slice_view = p_fast[:256].view(16, 16)
            _ = (slice_view * 1.0).sum().item()
            ptr_fast = p_fast.data_ptr()

            opt_fast = torch.optim.AdamW([p_fast], lr=1e-2, weight_decay=0.01, foreach=False)
            opt_ref = torch.optim.AdamW([p_ref], lr=1e-2, weight_decay=0.01, foreach=False, fused=False)
            g_src = torch.tensor(g_arr, device="cuda")
            jt.sync_all(True)
            for _ in range(3):
                p_fast.grad = g_src * 0.5  # pending!
                p_ref.grad = g_src * 0.5
                opt_fast.step()
                opt_ref.step()
            jt.sync_all(True)
            self.assertEqual(p_fast.data_ptr(), ptr_fast)
            np.testing.assert_allclose(
                p_fast.detach().cpu().numpy(),
                p_ref.detach().cpu().numpy(),
                rtol=1e-5, atol=1e-6,
            )
            np.testing.assert_allclose(
                slice_view.detach().cpu().numpy().reshape(-1),
                p_ref.detach().cpu().numpy()[:256],
                rtol=1e-5, atol=1e-6,
            )

            # 2) Multi-microbatch gradient accumulation (_fill_opt_grads fast inplace add).
            torch.manual_seed(17)
            m_accum = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16)).cuda()
            m_full = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16)).cuda()
            m_full.load_state_dict(m_accum.state_dict())
            x_all = torch.tensor(rng.standard_normal((16, 32)).astype(np.float32), device="cuda")
            jt.sync_all(True)

            for i in range(4):
                loss = (m_accum(x_all[i * 4:(i + 1) * 4]) ** 2).mean() / 4.0
                loss.backward()
            (m_full(x_all) ** 2).mean().backward()
            jt.sync_all(True)
            for pa, pf in zip(m_accum.parameters(), m_full.parameters()):
                np.testing.assert_allclose(
                    pa.grad.detach().cpu().numpy(),
                    pf.grad.detach().cpu().numpy(),
                    rtol=1e-5, atol=1e-5,
                )
            self.assertEqual(jt.core.backend_fallback_count(), fb0)


    def test_scalar_expr_setitem_capacity_and_retained_rhs_safety(self):
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()
            # P0-1: Asymmetric and balanced scalar expression trees at and beyond the 16-node cap.
            with torch.no_grad():
                leaves = [torch.tensor([float(i + 1)], device="cuda", dtype=torch.float32) for i in range(12)]
                jt.sync(leaves)
                x = torch.zeros((4,), device="cuda", dtype=torch.float32)
                jt.sync([x])

                # Balanced 16-leaf expression (31 nodes > 16 cap, depth=4 <= 6).
                def _bal(arr):
                    while len(arr) > 1:
                        nxt = []
                        for i in range(0, len(arr), 2):
                            nxt.append(arr[i] + arr[i + 1] if i + 1 < len(arr) else arr[i])
                        arr = nxt
                    return arr[0]

                bal16 = [leaves[i % 12][0] for i in range(16)]
                expected_bal = sum(float((i % 12) + 1) for i in range(16))
                x[0] = _bal(bal16)

                # Asymmetric tree crossing node_count == 15..21 (depth <= 6).
                left8 = _bal([leaves[i % 8][0] for i in range(8)])
                right6 = ((leaves[0][0] + leaves[1][0]) + (leaves[2][0] + leaves[3][0])) + (leaves[4][0] + leaves[5][0])
                x[1] = left8 + right6
                expected_asym = sum(float(i + 1) for i in range(8)) + sum(float(i + 1) for i in range(6))

                # Boundary just inside capacity (8 leaves -> 15 nodes).
                x[2] = _bal([leaves[i][0] for i in range(8)])
                expected_in = sum(float(i + 1) for i in range(8))

                jt.sync([x])
                np.testing.assert_allclose(x[0].item(), expected_bal, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(x[1].item(), expected_asym, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(x[2].item(), expected_in, rtol=1e-5, atol=1e-5)

            # P0-2: Retaining rhs or an intermediate reading overwritten dst must preserve pre-write values.
            for dt in (torch.float32, torch.float16, torch.bfloat16):
                for pre_sync in (True, False):
                    with torch.no_grad():
                        x = torch.tensor([2.0, 4.0], device="cuda", dtype=dt)
                        v = x[0]
                        if pre_sync:
                            jt.sync([x, v])
                        rhs = x[0] + 1.0
                        x[0] = rhs
                        jt.sync([x, rhs])
                        np.testing.assert_allclose(float(x[0].float().item()), 3.0, rtol=1e-3, atol=1e-3)
                        np.testing.assert_allclose(float(rhs.float().item()), 3.0, rtol=1e-3, atol=1e-3)

                        x2 = torch.tensor([2.0, 4.0], device="cuda", dtype=dt)
                        v2 = x2[0]
                        if pre_sync:
                            jt.sync([x2, v2])
                        rhs2 = 2.0 * v2
                        x2[0] = rhs2
                        jt.sync([x2, rhs2])
                        np.testing.assert_allclose(float(x2[0].float().item()), 4.0, rtol=1e-3, atol=1e-3)
                        np.testing.assert_allclose(float(rhs2.float().item()), 4.0, rtol=1e-3, atol=1e-3)

                        # Retained intermediate node with unretained outer RHS.
                        x3 = torch.tensor([2.0, 4.0], device="cuda", dtype=dt)
                        v3 = x3[0]
                        if pre_sync:
                            jt.sync([x3, v3])
                        tmp = v3 + 1.0
                        x3[0] = tmp * 2.0
                        jt.sync([x3, tmp])
                        np.testing.assert_allclose(float(x3[0].float().item()), 6.0, rtol=1e-3, atol=1e-3)
                        np.testing.assert_allclose(float(tmp.float().item()), 3.0, rtol=1e-3, atol=1e-3)

                        # No-view destination with retained RHS.
                        x4 = torch.tensor([2.0, 4.0], device="cuda", dtype=dt)
                        if pre_sync:
                            jt.sync([x4])
                        rhs4 = x4[0] + 1.0
                        x4[0] = rhs4
                        jt.sync([x4, rhs4])
                        np.testing.assert_allclose(float(x4[0].float().item()), 3.0, rtol=1e-3, atol=1e-3)
                        np.testing.assert_allclose(float(rhs4.float().item()), 3.0, rtol=1e-3, atol=1e-3)
            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_widen_f64_destination_mutation_and_vector_norm_shapes_and_dims(self):
        with jt.flag_scope(use_cuda=1):
            fb0 = jt.core.backend_fallback_count()
            # P0-3: Mutating widened destination (pending lazy setitem & detached destination) must invalidate provenance.
            x = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float32)
            jt.sync([x])
            y = x.to(torch.float64)
            z = torch.tensor([5.0, 12.0], device="cuda", dtype=torch.float64)
            y[0] = z.sum()
            expected = math.sqrt(17.0 ** 2 + 4.0 ** 2)
            n1 = torch.linalg.vector_norm(y)
            n2 = torch._foreach_norm([y])[0]
            np.testing.assert_allclose(float(n1.cpu().item()), expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(float(n2.cpu().item()), expected, rtol=1e-12, atol=1e-12)

            # Detached widened copy mutated via lazy setitem must also not read stale source.
            yd = x.to(torch.float64).detach()
            yd[1] = z.sum()
            expected_d = math.sqrt(3.0 ** 2 + 17.0 ** 2)
            np.testing.assert_allclose(float(torch.linalg.vector_norm(yd).cpu().item()), expected_d, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(float(torch._foreach_norm([yd])[0].cpu().item()), expected_d, rtol=1e-12, atol=1e-12)

            # P1-1: Single-row vector_norm preserves unreduced singleton dimensions.
            for shape, dt, ord_val, dim, want_shape in (
                ((1, 7), torch.float32, 1, -1, (1,)),
                ((1, 1, 7), torch.float32, float("inf"), -1, (1, 1)),
                ((1, 1, 70000), torch.float32, 2, 2, (1, 1)),
                ((1, 7), torch.float64, 2, 1, (1,)),
                ((1, 7), torch.float32, 1, -1, (1,)),
            ):
                t = torch.ones(shape, device="cuda", dtype=dt)
                out = torch.linalg.vector_norm(t, ord=ord_val, dim=dim)
                self.assertEqual(tuple(out.shape), want_shape)
                out_kd = torch.linalg.vector_norm(t, ord=ord_val, dim=dim, keepdim=True)
                self.assertEqual(tuple(out_kd.shape), tuple(1 if i == (dim % len(shape)) else s for i, s in enumerate(shape)))

            # P1-2: Multi-axis vector_norm rejects out-of-range and duplicate axes.
            m = torch.ones((2, 4), device="cuda", dtype=torch.float32)
            with self.assertRaises(IndexError):
                torch.linalg.vector_norm(m, dim=(0, 3))
            with self.assertRaises(IndexError):
                torch.linalg.vector_norm(m, dim=(0, -3))
            with self.assertRaises(RuntimeError):
                torch.linalg.vector_norm(m, dim=(0, 0))
            with self.assertRaises(RuntimeError):
                torch.linalg.vector_norm(m, dim=(1, -1))
            self.assertEqual(jt.core.backend_fallback_count(), fb0)

if __name__ == "__main__":
    unittest.main()
