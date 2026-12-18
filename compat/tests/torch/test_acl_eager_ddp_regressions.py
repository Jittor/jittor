"""Torch-mode ACL eager, DDP, optimizer, and code-review regression tests.

Run under JITTOR_TORCH_SHIM=1 (never imported from native tests/backends/acl/).
"""

import unittest

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F

from jittor.backends.acl.kernels._soc import supports_bfloat16


def _acl_available():
    return bool(getattr(jt.compiler, "has_acl", False))


@unittest.skipUnless(_acl_available(), "ACL backend required")
class TestAclEagerDdpTorchRegressions(unittest.TestCase):
    def setUp(self):
        self._saved_use_cuda = jt.flags.use_cuda
        self._saved_hf32 = getattr(jt.flags, "acl_allow_hf32", 0)
        jt.flags.use_cuda = 1

    def tearDown(self):
        from jittor.backends.acl.kernels import normalization as _acl_norm
        from jittor.backends.acl.kernels.ops import setitem_op as _acl_setitem
        _acl_norm._BN_DUMMY_STATS_CACHE.clear()
        _acl_norm._AFFINE_UNIT_CACHE.clear()
        _acl_setitem._SINGLE_AXIS_NORM_CACHE.clear()
        jt.flags.use_cuda = self._saved_use_cuda
        if hasattr(jt.flags, "acl_allow_hf32"):
            jt.flags.acl_allow_hf32 = self._saved_hf32
        jt.gc()

    def test_reg1_chained_inplace_add_sub_no_uaf_zero_sync(self):
        """Regression for #1: fresh_result chained +=/-= holds VarPtr keep_a and stays zero-sync."""
        rng = np.random.default_rng(501)
        x_np = rng.standard_normal((16, 32)).astype(np.float32)
        y_np = rng.standard_normal((16, 32)).astype(np.float32)
        z_np = rng.standard_normal((16, 32)).astype(np.float32)
        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda")
            y = torch.tensor(y_np, device="cuda")
            z = torch.tensor(z_np, device="cuda")
            jt.sync_all()
            sync_before = jt.flags.stat_sync_count if hasattr(jt.flags, "stat_sync_count") else None
            for _ in range(10):
                x += y
                x -= z
            if sync_before is not None:
                self.assertEqual(jt.flags.stat_sync_count, sync_before)
            expected = x_np + 10.0 * (y_np - z_np)
            np.testing.assert_allclose(x.cpu().numpy(), expected, rtol=1e-4, atol=1e-4)

    def test_reg2_indexed_store_preserves_value_autograd_and_prechecks(self):
        """Regression for #2: stop-grad self + value.requires_grad=True must NOT bypass autograd."""
        cache = torch.zeros((1, 2, 8, 4), dtype=torch.float32, device="cuda", requires_grad=False)
        idx = torch.tensor([3, 5], dtype=torch.long, device="cuda")
        val = torch.randn((1, 2, 2, 4), dtype=torch.float32, device="cuda", requires_grad=True)
        cache[:, :, idx, :] = val
        loss = (cache * 2.0).sum()
        loss.backward()
        self.assertIsNotNone(val.grad)
        np.testing.assert_allclose(
            val.grad.detach().cpu().numpy(),
            np.full((1, 2, 2, 4), 2.0, dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )

        # StaticCache no_grad indexed write + non-contiguous view / dtype mismatch fallback safety
        with torch.no_grad():
            c2 = torch.zeros((1, 2, 8, 4), dtype=torch.float32, device="cuda")
            idx_neg = torch.tensor([-2], dtype=torch.long, device="cuda")
            v2 = torch.full((1, 2, 1, 4), 7.5, dtype=torch.float32, device="cuda")
            c2[:, :, idx_neg, :] = v2
            np.testing.assert_allclose(c2[:, :, 6, :].cpu().numpy(), np.full((1, 2, 4), 7.5, dtype=np.float32))
            # Non-contiguous destination view must fall back cleanly instead of writing wrong storage
            c_nc = torch.zeros((2, 8, 4), dtype=torch.float32, device="cuda").transpose(0, 1)
            idx0 = torch.tensor([1], dtype=torch.long, device="cuda")
            c_nc[idx0, :, :] = torch.full((1, 2, 4), 3.0, dtype=torch.float32, device="cuda")
            np.testing.assert_allclose(c_nc[1].cpu().numpy(), np.full((2, 4), 3.0, dtype=np.float32))

    def test_reg8_multi_optimizer_zero_grad_preserves_sibling_grad_map(self):
        """Regression for #8: opt1.zero_grad preserves opt2's unshared param grad & n_step flag."""
        # Case A: Torch-style loss.backward() + partial overlap -> opt2._grad_map keeps p2 and opt2.step() updates p2
        p1 = nn.Parameter(torch.randn(4, 4, device="cuda"))
        p2 = nn.Parameter(torch.randn(4, 4, device="cuda"))
        opt1 = torch.optim.AdamW([p1], lr=1e-2)
        opt2 = torch.optim.AdamW([p1, p2], lr=1e-2)

        loss = (p1 * p1).sum() + (p2 * p2).sum()
        loss.backward()
        opt2._build_grad_map()
        self.assertIn(id(p1), opt2._grad_map)
        self.assertIn(id(p2), opt2._grad_map)

        opt1.zero_grad(set_to_none=True)
        self.assertIsNone(p1.grad)
        self.assertIsNotNone(p2.grad)
        self.assertNotIn(id(p1), opt2._grad_map)
        self.assertIn(id(p2), opt2._grad_map)

        p1_before = p1.detach().cpu().numpy().copy()
        p2_before = p2.detach().cpu().numpy().copy()
        opt2.step()
        np.testing.assert_allclose(p1.detach().cpu().numpy(), p1_before, rtol=0.0, atol=0.0)
        self.assertGreater(float(np.abs(p2.detach().cpu().numpy() - p2_before).max()), 1e-6)

        # Case B: Jittor-style opt.backward(loss) sets _torch_backward_advanced_n_step=True.
        # Partial overlap MUST preserve _torch_backward_advanced_n_step on opt_partial;
        # full overlap MUST reset it to False on opt_full.
        q1 = nn.Parameter(torch.randn(4, 4, device="cuda"))
        q2 = nn.Parameter(torch.randn(4, 4, device="cuda"))
        opt_q1 = torch.optim.AdamW([q1], lr=1e-2)
        opt_partial = torch.optim.AdamW([q1, q2], lr=1e-2)
        opt_full = torch.optim.AdamW([q1], lr=1e-2)
        opt_partial.backward((q1 * q1).sum() + (q2 * q2).sum())
        opt_full.backward((q1 * q1).sum())
        self.assertTrue(getattr(opt_partial, "_torch_backward_advanced_n_step", False))
        self.assertTrue(getattr(opt_full, "_torch_backward_advanced_n_step", False))

        opt_q1.zero_grad(set_to_none=True)
        self.assertIsNone(q1.grad)
        self.assertTrue(getattr(opt_partial, "_torch_backward_advanced_n_step", False))
        self.assertFalse(getattr(opt_full, "_torch_backward_advanced_n_step", False))

    def test_reg10_scalar_tensor_invalid_dtype_raises_and_fast_path(self):
        """Regression for #10: invalid dtype is never swallowed; valid scalars work cleanly."""
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            torch.tensor(1, dtype="not_a_real_dtype")
        t_int = torch.tensor(42, device="cuda")
        self.assertEqual(t_int.dtype, torch.int64)
        self.assertEqual(int(t_int.item()), 42)
        t_flt = torch.tensor(3.25, device="cuda")
        self.assertEqual(t_flt.dtype, torch.float32)
        self.assertAlmostEqual(float(t_flt.item()), 3.25, places=5)
        t_bool = torch.tensor(True, device="cuda")
        self.assertEqual(t_bool.dtype, torch.bool)
        self.assertTrue(bool(t_bool.item()))

    def test_reg10_hccl_ddp_bucketing_fp32_fp16_bf16_and_coalesced_caps(self):
        """Regression for #10: shared raw-Var bucketing across fp32/fp16/bf16 & NCCL vs HCCL caps."""
        from jittor.compat.torch.installers.tensor import distributed as ddp_mod
        from jittor.compat.torch.installers import tensor as tensor_pkg
        from jittor.compat import collectives as coll_mod

        class _FakeHcclOps:
            def __init__(self):
                self.calls = []

            def hccl_all_reduce(self, flat, op="sum"):
                self.calls.append((tuple(flat.shape), str(flat.dtype), op))
                return flat * 2.0

        rng = np.random.default_rng(505)
        dtypes = [torch.float32, torch.float16]
        if supports_bfloat16():
            dtypes.append(torch.bfloat16)
        pending = []
        expected = []
        order = 0
        for dt in dtypes:
            for k in range(8):
                arr = rng.standard_normal((4, 8)).astype(np.float32)
                g = torch.tensor(arr, device="cuda").to(dt)
                pending.append((order, g, None))
                expected.append((g, g.detach().float().cpu().numpy() * 0.5))
                order += 1
        fake = _FakeHcclOps()
        ddp_mod._ddp_all_reduce_hccl_bucketed(tensor_pkg, pending, fake, world_size=4)
        # One bucket per dtype (<= 256 tensors, << 128 MiB)
        self.assertEqual(len(fake.calls), len(dtypes))
        for g, exp in expected:
            atol = 2e-2 if g.dtype != torch.float32 else 1e-4
            np.testing.assert_allclose(g.detach().float().cpu().numpy(), exp, rtol=atol, atol=atol)

        # Verify _coalesced_broadcast preserves 64-tensor cap for NCCL (is_hccl=False) vs 256 for HCCL
        with torch.no_grad():
            tiny_vars = [torch.ones((2,), dtype=torch.float32, device="cuda") for _ in range(80)]
            nccl_buckets = []
            coll_mod._coalesced_broadcast(tiny_vars, lambda pk: (nccl_buckets.append(len(pk)), pk)[1], is_hccl=False)
            hccl_buckets = []
            coll_mod._coalesced_broadcast(tiny_vars, lambda pk: (hccl_buckets.append(len(pk)), pk)[1], is_hccl=True)
        self.assertEqual(nccl_buckets, [2])
        self.assertEqual(hccl_buckets, [1])

    def test_unfold_stack_addmm_and_host_cache_acl_limit(self):
        """Compat Torch unfold, stack, addmm, SDPA dropout, and backend-neutral host_cache."""
        from jittor._runtime import host_cache

        rng = np.random.default_rng(506)
        x_np = rng.standard_normal((2, 3, 12)).astype(np.float32)
        xc = torch.tensor(x_np, device="cpu", requires_grad=True)
        yc = xc.unfold(2, 4, 2)
        (yc * yc).sum().backward()
        xa = torch.tensor(x_np, device="cuda", requires_grad=True)
        ya = xa.unfold(2, 4, 2)
        (ya * ya).sum().backward()
        np.testing.assert_allclose(ya.detach().cpu().numpy(), yc.detach().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xa.grad.detach().cpu().numpy(), xc.grad.detach().numpy(), rtol=1e-5, atol=1e-5)

        # Backend-neutral host_cache: ACL accepts up to 1024 elements
        self.assertEqual(host_cache._MAX_ITER_ELEMS_CUDA, 512)
        self.assertEqual(host_cache._MAX_ITER_ELEMS_ACL, 1024)
        with torch.no_grad():
            t600 = torch.arange(600, dtype=torch.int64, device="cuda")
            vals = [int(v.item()) for v in t600]
            self.assertEqual(vals, list(range(600)))

        # torch.addmm with beta/alpha parity
        b_np = rng.standard_normal((16,)).astype(np.float32)
        m1_np = rng.standard_normal((8, 32)).astype(np.float32)
        m2_np = rng.standard_normal((32, 16)).astype(np.float32)
        for beta, alpha in ((1.0, 1.0), (0.5, 0.25)):
            y_addmm = torch.addmm(
                torch.tensor(b_np, device="cuda"),
                torch.tensor(m1_np, device="cuda"),
                torch.tensor(m2_np, device="cuda"),
                beta=beta,
                alpha=alpha,
            )
            np.testing.assert_allclose(
                y_addmm.detach().cpu().numpy(),
                beta * b_np + alpha * (m1_np @ m2_np),
                rtol=1e-4,
                atol=1e-4,
            )

        # SDPA dropout fwd+bwd in Torch mode
        dt = torch.bfloat16 if supports_bfloat16() else torch.float16
        q = torch.randn((2, 4, 32, 64), dtype=dt, device="cuda", requires_grad=True)
        k = torch.randn((2, 4, 32, 64), dtype=dt, device="cuda", requires_grad=True)
        v = torch.randn((2, 4, 32, 64), dtype=dt, device="cuda", requires_grad=True)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
        out.float().pow(2).mean().backward()
        for g in (q.grad, k.grad, v.grad):
            self.assertIsNotNone(g)
            self.assertTrue(np.all(np.isfinite(g.detach().float().cpu().numpy())))

    def test_d1_eager_fast_paths_stack_int64_and_cpu_scalar_fold(self):
        import math

        rng = np.random.default_rng(601)
        with torch.no_grad():
            # Eager empty / zeros / copy_ / clone / _to no-op / D2H + cpu[i].item()
            z = torch.zeros((4, 8), device="cuda")
            self.assertEqual(float(z.abs().max().item()), 0.0)
            src_np = rng.standard_normal((4, 8)).astype(np.float32)
            src = torch.tensor(src_np, device="cuda")
            dst = torch.empty((4, 8), device="cuda")
            dst.copy_(src)
            np.testing.assert_allclose(dst.cpu().numpy(), src_np, atol=0)
            cl = src.clone()
            np.testing.assert_allclose(cl.cpu().numpy(), src_np, atol=0)
            self.assertIs(src.to(device=src.device), src)
            self.assertIs(src.to(device=src.device, dtype=src.dtype), src)
            cpu_t = src.cpu()
            self.assertAlmostEqual(float(cpu_t[2, 5].item()), float(src_np[2, 5]), places=6)

            # Eager gather + scatter_add_ + torch.stack
            idx_np = rng.integers(0, 8, size=(4, 8), dtype=np.int64)
            idx = torch.tensor(idx_np, device="cuda")
            g = torch.gather(src, 1, idx)
            np.testing.assert_allclose(g.cpu().numpy(), np.take_along_axis(src_np, idx_np, axis=1), atol=1e-6)
            sc = torch.zeros((4, 8), device="cuda")
            sc.scatter_add_(1, idx, src)
            ref_sc = np.zeros((4, 8), dtype=np.float32)
            np.add.at(ref_sc, (np.arange(4)[:, None], idx_np), src_np)
            np.testing.assert_allclose(sc.cpu().numpy(), ref_sc, rtol=1e-5, atol=1e-5)

            parts = [torch.tensor(rng.standard_normal((4, 8)).astype(np.float32), device="cuda") for _ in range(4)]
            stacked = torch.stack(parts, dim=1)
            self.assertEqual(tuple(stacked.shape), (4, 4, 8))
            np.testing.assert_allclose(
                stacked.cpu().numpy(),
                np.stack([p.cpu().numpy() for p in parts], axis=1),
                atol=0,
            )

            # int64 > 2^31 scalar multiply & mod (no int32 truncation)
            iv_np = np.array([1, 2, 7, 10000000000], dtype=np.int64)
            iv = torch.tensor(iv_np, dtype=torch.int64, device="cuda")
            r_mul = iv * 2654435761
            r_mod = r_mul % 524288
            ref_mul = iv_np * np.int64(2654435761)
            np.testing.assert_array_equal(r_mul.cpu().numpy(), ref_mul)
            np.testing.assert_array_equal(r_mod.cpu().numpy(), np.mod(ref_mul, np.int64(524288)))

            # CPU 0-D constant scalar fold (DeBERTa scaled_size_sqrt pattern)
            scale = torch.sqrt(torch.tensor(64, dtype=torch.float) * 3)
            div_y = src / scale.to(dtype=src.dtype)
            np.testing.assert_allclose(div_y.cpu().numpy(), src_np / math.sqrt(192.0), rtol=1e-5, atol=1e-5)

            # NewGELU + transposed 3-D nn.Linear fused bias parity
            k = math.sqrt(2.0 / math.pi)
            gelu = 0.5 * src * (1.0 + torch.tanh(k * (src + 0.044715 * torch.pow(src, 3.0))))
            ref_gelu = 0.5 * src_np * (1.0 + np.tanh(k * (src_np + 0.044715 * (src_np ** 3))))
            np.testing.assert_allclose(gelu.cpu().numpy(), ref_gelu, rtol=2e-5, atol=2e-5)

            lin = torch.nn.Linear(4, 12).cuda().eval()
            x3_np = rng.standard_normal((2, 4, 6)).astype(np.float32)
            x3_t = torch.tensor(x3_np, device="cuda").transpose(1, 2)
            y3 = lin(x3_t)
            ref_y3 = x3_np.transpose(0, 2, 1) @ lin.weight.detach().cpu().numpy().T + lin.bias.detach().cpu().numpy()
            np.testing.assert_allclose(y3.cpu().numpy(), ref_y3, rtol=1e-4, atol=1e-4)


    def test_batch_d2_eager_groupnorm_sdpa_matmul_zeros_scatter_parity(self):
        """Verify Batch D2 eager ops and factory/scatter fast paths match references."""
        import jittor as jt
        if not getattr(jt.compiler, "has_acl", False):
            self.skipTest("requires ACL device")
        import math
        import numpy as np
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(2026)
        with torch.no_grad():
            # 1. zeros_like / empty_like / scatter_add_ all eager on ACL
            x_np = rng.standard_normal((32, 128)).astype(np.float32)
            idx_np = rng.integers(0, 128, size=(32, 128), dtype=np.int64)
            x = torch.tensor(x_np, device="cuda")
            idx = torch.tensor(idx_np, dtype=torch.int64, device="cuda")
            torch.cuda.synchronize()
            g = torch.gather(x, 1, idx)
            z = torch.zeros_like(x)
            e = torch.empty_like(x)
            self.assertTrue(g.is_finished)
            self.assertTrue(z.is_finished)
            self.assertTrue(e.is_finished)
            z.scatter_add_(1, idx, g)
            self.assertTrue(z.is_finished)
            ref_g = np.take_along_axis(x_np, idx_np, axis=1)
            ref_z = np.zeros_like(x_np)
            for r in range(x_np.shape[0]):
                np.add.at(ref_z[r], idx_np[r], ref_g[r])
            np.testing.assert_allclose(z.cpu().numpy(), ref_z, rtol=1e-4, atol=1e-4)

            # 2. F.group_norm eager fp16
            gn_x_np = rng.standard_normal((4, 32, 8, 8)).astype(np.float16)
            gn_w_np = rng.standard_normal((32,)).astype(np.float16)
            gn_b_np = rng.standard_normal((32,)).astype(np.float16)
            gn_x = torch.tensor(gn_x_np, device="cuda")
            gn_w = torch.tensor(gn_w_np, device="cuda")
            gn_b = torch.tensor(gn_b_np, device="cuda")
            torch.cuda.synchronize()
            gn_y = F.group_norm(gn_x, 8, gn_w, gn_b, eps=1e-5)
            self.assertTrue(gn_y.is_finished)
            xg = gn_x_np.astype(np.float32).reshape(4, 8, 4, 64)
            ref_gn = ((xg - xg.mean(axis=(2, 3), keepdims=True))
                      / np.sqrt(xg.var(axis=(2, 3), keepdims=True) + 1e-5)).reshape(4, 32, 8, 8)
            ref_gn = ref_gn * gn_w_np.astype(np.float32)[None, :, None, None] + gn_b_np.astype(np.float32)[None, :, None, None]
            np.testing.assert_allclose(gn_y.float().cpu().numpy(), ref_gn, atol=2e-2, rtol=2e-2)

            # 3. F.scaled_dot_product_attention eager FA_V1 causal
            sdpa_dt = torch.bfloat16 if supports_bfloat16() else torch.float16
            sdpa_tol = 3e-2 if supports_bfloat16() else 1e-2
            q_np = (rng.standard_normal((2, 8, 128, 64)) * 0.4).astype(np.float32)
            k_np = (rng.standard_normal((2, 8, 128, 64)) * 0.4).astype(np.float32)
            v_np = (rng.standard_normal((2, 8, 128, 64)) * 0.4).astype(np.float32)
            q = torch.tensor(q_np, device="cuda", dtype=sdpa_dt)
            k = torch.tensor(k_np, device="cuda", dtype=sdpa_dt)
            v = torch.tensor(v_np, device="cuda", dtype=sdpa_dt)
            torch.cuda.synchronize()
            sdpa_y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            self.assertTrue(sdpa_y.is_finished)
            qf, kf, vf = q.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy()
            sc = np.matmul(qf, kf.transpose(0, 1, 3, 2)) / math.sqrt(64)
            sc = np.where(np.triu(np.ones((128, 128), dtype=bool), k=1), -1e9, sc)
            sc = sc - sc.max(axis=-1, keepdims=True)
            ref_sdpa = np.matmul(np.exp(sc) / np.exp(sc).sum(axis=-1, keepdims=True), vf)
            np.testing.assert_allclose(sdpa_y.float().cpu().numpy(), ref_sdpa, atol=sdpa_tol, rtol=sdpa_tol)

            # 4. torch.matmul / a @ b / a @ b.T / torch.bmm eager
            a2_np = (rng.standard_normal((32, 64)) * 0.3).astype(np.float32)
            b2_np = (rng.standard_normal((48, 64)) * 0.3).astype(np.float32)
            a2 = torch.tensor(a2_np, device="cuda") + 0.0
            b2 = torch.tensor(b2_np, device="cuda") + 0.0
            a3_np = (rng.standard_normal((4, 16, 32)) * 0.3).astype(np.float32)
            b3_np = (rng.standard_normal((4, 32, 24)) * 0.3).astype(np.float32)
            a3 = torch.tensor(a3_np, device="cuda") + 0.0
            b3 = torch.tensor(b3_np, device="cuda") + 0.0
            jt.sync_all(True)
            c_mm = a2 @ b2.T
            c_bmm = torch.bmm(a3, b3)
            self.assertTrue(c_mm.is_finished)
            self.assertTrue(c_bmm.is_finished)
            np.testing.assert_allclose(c_mm.cpu().numpy(), a2_np @ b2_np.T, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(c_bmm.cpu().numpy(), np.matmul(a3_np, b3_np), rtol=1e-4, atol=1e-4)

    def test_reg_d2_bmod_negatives_and_int32_overflow(self):
        """B_MOD must match PyTorch floored remainder on negatives and reject int32 overflow."""
        with torch.no_grad():
            for dev in ("cuda", "cpu"):
                a = torch.tensor([-7, 7, -7, 7], dtype=torch.int32, device=dev)
                b = torch.tensor([3, -3, -3, 3], dtype=torch.int32, device=dev)
                np.testing.assert_array_equal((a % b).cpu().numpy(), np.array([2, -2, -1, 1], dtype=np.int32))
                np.testing.assert_array_equal((a % 3).cpu().numpy(), np.array([2, 1, 2, 1], dtype=np.int32))
                np.testing.assert_array_equal((a % -3).cpu().numpy(), np.array([-1, -2, -1, -2], dtype=np.int32))

                af = torch.tensor([-1.5, 1.5, -1.5, 1.5], dtype=torch.float32, device=dev)
                bf = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float32, device=dev)
                np.testing.assert_allclose(
                    (af % bf).cpu().numpy(), np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float32), atol=1e-6
                )
                np.testing.assert_allclose(
                    (af % 1.0).cpu().numpy(), np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32), atol=1e-6
                )
                np.testing.assert_allclose(
                    (af % -1.0).cpu().numpy(), np.array([-0.5, -0.5, -0.5, -0.5], dtype=np.float32), atol=1e-6
                )

                # int32 % (1 << 32) must NOT hit fast_binary (never truncate 1 << 32 to int32(0))
                big = 1 << 32
                x32 = torch.tensor([5, -5, 0], dtype=torch.int32, device=dev)
                if hasattr(jt.core, "_fast_binary"):
                    self.assertIsNone(jt.core._fast_binary(x32, big, 8))
                rem_big32 = (x32 % big).cpu().numpy()
                np.testing.assert_array_equal(rem_big32, np.array([5, -5, 0], dtype=np.int32))
                # int64 % (1 << 32) must be exact 64-bit floored remainder
                x64 = torch.tensor([5, -5, 0], dtype=torch.int64, device=dev)
                rem_big64 = (x64 % big).cpu().numpy()
                expected_big64 = np.remainder(np.array([5, -5, 0], dtype=np.int64), big)
                np.testing.assert_array_equal(rem_big64, expected_big64)

    def test_reg_d2_noncontig_linear_bias_backward(self):
        """3D non-contiguous input to Linear+Bias must produce exact forward and backward grads."""
        rng = np.random.default_rng(702)
        base_np = rng.standard_normal((2, 16, 8)).astype(np.float32)
        base = torch.tensor(base_np, device="cuda", requires_grad=True)
        x = base.transpose(1, 2)  # (2, 8, 16), non-contiguous
        self.assertFalse(x.is_contiguous())
        lin = nn.Linear(16, 12, bias=True).to("cuda")
        w_np = lin.weight.detach().cpu().numpy()
        b_np = lin.bias.detach().cpu().numpy()
        y = lin(x)
        ref_x = base_np.transpose(0, 2, 1)
        ref_y = ref_x @ w_np.T + b_np
        np.testing.assert_allclose(y.detach().cpu().numpy(), ref_y, rtol=1e-4, atol=1e-4)

        dout_np = rng.standard_normal((2, 8, 12)).astype(np.float32)
        dout = torch.tensor(dout_np, device="cuda")
        (y * dout).sum().backward()
        ref_db = dout_np.sum(axis=(0, 1))
        ref_dw = dout_np.reshape(-1, 12).T @ ref_x.reshape(-1, 16)
        ref_dx = (dout_np @ w_np).transpose(0, 2, 1)
        np.testing.assert_allclose(lin.bias.grad.cpu().numpy(), ref_db, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(lin.weight.grad.cpu().numpy(), ref_dw, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(base.grad.cpu().numpy(), ref_dx, rtol=1e-4, atol=1e-4)

    def test_reg_d2_acl_allow_hf32_zero_enforced_on_eager_matmul(self):
        """jt.flags.acl_allow_hf32 == 0 must NOT be overridden by a stray jt.acl_allow_hf32 attr."""
        prev_attr = getattr(jt, "acl_allow_hf32", False)
        prev_flag = getattr(jt.flags, "acl_allow_hf32", 0)
        try:
            jt.acl_allow_hf32 = True
            jt.flags.acl_allow_hf32 = 0
            # Values with precision beyond HF32's 10-bit mantissa (~1e-3 ULP)
            a_np = np.full((16, 64), 1.0 + 3e-4, dtype=np.float32)
            b_np = np.full((64, 16), 1.0 + 7e-4, dtype=np.float32)
            with torch.no_grad():
                a = torch.tensor(a_np, device="cuda") + 0.0
                b = torch.tensor(b_np, device="cuda") + 0.0
                torch.cuda.synchronize()
                out = a @ b
                self.assertTrue(out.is_finished)
                ref = a_np @ b_np
                # Under HF32, relative error on (1+3e-4)*(1+7e-4)*64 is ~5e-4; exact FP32 is < 1e-5
                np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-5, atol=1e-4)
        finally:
            jt.acl_allow_hf32 = prev_attr
            jt.flags.acl_allow_hf32 = prev_flag

    def test_reg_d2_sdpa_head_dim_zero_no_zerodiv(self):
        """head_dim == 0 empty SDPA must not raise ZeroDivisionError."""
        with torch.no_grad():
            q = torch.empty((1, 2, 4, 0), dtype=torch.float16, device="cuda")
            k = torch.empty((1, 2, 4, 0), dtype=torch.float16, device="cuda")
            v = torch.empty((1, 2, 4, 0), dtype=torch.float16, device="cuda")
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            self.assertEqual(tuple(out.shape), (1, 2, 4, 0))

    def test_reg_d2_copy_invalidates_nz_weight_cache(self):
        """In-place copy_ (D2D and H2D) onto a cached matmul weight must invalidate ACL NZ cache."""
        rng = np.random.default_rng(705)
        x_np = (rng.standard_normal((8, 64)) * 0.25).astype(np.float16)
        w1_np = (rng.standard_normal((64, 64)) * 0.25).astype(np.float16)
        w2_np = (rng.standard_normal((64, 64)) * 0.25).astype(np.float16)
        w3_np = (rng.standard_normal((64, 64)) * 0.25).astype(np.float16)
        with torch.no_grad():
            x = torch.tensor(x_np, device="cuda")
            w = torch.tensor(w1_np, device="cuda")
            w2_dev = torch.tensor(w2_np, device="cuda")
            w3_cpu = torch.tensor(w3_np, device="cpu")
            # Warm NZ cache on w (repeated mapped matmul uses NZ cache after hit threshold)
            for _ in range(4):
                y1 = F.linear(x, w)
            np.testing.assert_allclose(
                y1.float().cpu().numpy(),
                x_np.astype(np.float32) @ w1_np.astype(np.float32).T,
                rtol=2e-2, atol=2e-2,
            )
            # D2D copy_ must invalidate NZ cache
            w.copy_(w2_dev)
            y2 = F.linear(x, w)
            np.testing.assert_allclose(
                y2.float().cpu().numpy(),
                x_np.astype(np.float32) @ w2_np.astype(np.float32).T,
                rtol=2e-2, atol=2e-2,
            )
            # H2D copy_ must also invalidate NZ cache
            w.copy_(w3_cpu)
            y3 = F.linear(x, w)
            np.testing.assert_allclose(
                y3.float().cpu().numpy(),
                x_np.astype(np.float32) @ w3_np.astype(np.float32).T,
                rtol=2e-2, atol=2e-2,
            )
