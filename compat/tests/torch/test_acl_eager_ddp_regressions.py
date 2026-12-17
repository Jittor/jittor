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
