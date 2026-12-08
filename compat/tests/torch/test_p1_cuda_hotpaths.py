"""Regression tests for P1 CUDA hotpaths:
- Fused online CUDA cross_entropy forward + 1-pass backward (and 2nd-order grad)
- Precompiled multi-tensor CUDA clip_grad_norm_ (L2 norm + in-place clip-scale)
- Direct C++ stream-ordered CUDA inplace add_/sub_/mul_/div_ fast paths
"""

import os
import subprocess
import sys
import unittest
import numpy as np

import jittor as jt
import torch
import torch.nn.functional as F


def _require_cuda():
    if not jt.has_cuda:
        raise unittest.SkipTest("CUDA not available")
    return jt.flag_scope(use_cuda=1)


def _to_np(t):
    return np.asarray(t.detach().float().cpu().numpy(), dtype=np.float32)


def _cpu_ce_ref(x_np, t_np, w_np=None, ignore_index=-100, reduction="mean"):
    """Reference cross_entropy on CPU in float64."""
    x = x_np.astype(np.float64)
    N, C = x.shape
    t = t_np.astype(np.int64)
    losses = np.zeros(N, dtype=np.float64)
    rw = np.zeros(N, dtype=np.float64)
    dx = np.zeros_like(x, dtype=np.float64)
    for r in range(N):
        ti = t[r]
        if ignore_index is not None and ti == ignore_index:
            continue
        w = 1.0 if w_np is None else float(w_np[ti])
        rw[r] = w
        row = x[r]
        m = np.max(row)
        ex = np.exp(row - m)
        s = np.sum(ex)
        log_s = np.log(s)
        losses[r] = (log_s - (row[ti] - m)) * w
        if w != 0.0:
            p = ex / s
            p[ti] -= 1.0
            dx[r] = p * w
    if reduction == "none":
        return losses.astype(np.float32), dx.astype(np.float32)
    if reduction == "sum":
        return np.array(np.sum(losses), dtype=np.float32), dx.astype(np.float32)
    wsum = np.sum(rw)
    if wsum == 0.0:
        return np.array(np.nan, dtype=np.float32), np.zeros_like(x, dtype=np.float32)
    return np.array(np.sum(losses) / wsum, dtype=np.float32), (dx / wsum).astype(np.float32)


class TestP1CrossEntropyCuda(unittest.TestCase):
    def test_fused_cross_entropy_forward_backward_and_2nd_order(self):
        with _require_cuda():
            self._run_fused_cross_entropy_forward_backward_and_2nd_order()

    def _run_fused_cross_entropy_forward_backward_and_2nd_order(self):
        rng = np.random.default_rng(202601)
        configs = [
            ((16, 128), torch.float32, torch.int64, "mean", -100, False),
            ((16, 256), torch.float16, torch.int32, "sum", 3, True),
            ((16, 512), torch.bfloat16, torch.int64, "none", 0, True),
            ((17, 513), torch.float32, torch.int64, "mean", -100, True),
            ((11, 13), torch.bfloat16, torch.int64, "sum", -100, True),
            ((32, 4099), torch.float32, torch.int64, "mean", -100, False),
            ((32, 4096), torch.bfloat16, torch.int64, "mean", -100, False),
            ((8, 1), torch.float32, torch.int64, "mean", -100, False),
        ]
        for (N, C), dt, tdt, red, ign, use_w in configs:
            x_np = rng.standard_normal((N, C)).astype(np.float32)
            t_np = rng.integers(0, C, size=(N,), dtype=np.int64)
            if N > 2:
                t_np[1] = ign
            w_np = rng.uniform(0.1, 2.0, size=(C,)).astype(np.float32) if use_w else None
            if use_w and C > 2:
                w_np[0] = 0.0

            x = torch.tensor(x_np, dtype=dt, device="cuda", requires_grad=True)
            t = torch.tensor(t_np, dtype=tdt, device="cuda")
            w = torch.tensor(w_np, dtype=dt, device="cuda") if w_np is not None else None
            loss = F.cross_entropy(x, t, weight=w, ignore_index=ign, reduction=red)
            self.assertEqual(loss.dtype, dt)
            if red == "none":
                loss.backward(torch.ones((N,), dtype=dt, device="cuda"))
            else:
                loss.backward()

            ref_loss, ref_dx = _cpu_ce_ref(
                _to_np(x), t_np, _to_np(w) if w is not None else None, ign, red
            )
            tol = 2e-2 if dt == torch.bfloat16 else (5e-3 if dt == torch.float16 else 1e-4)
            np.testing.assert_allclose(_to_np(loss), ref_loss, rtol=tol, atol=tol)
            np.testing.assert_allclose(_to_np(x.grad), ref_dx, rtol=tol, atol=tol)

        # All-ignored rows: mean -> NaN loss and exact zero gradient
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            xi = torch.randn((4, 16), dtype=dt, device="cuda", requires_grad=True)
            ti = torch.full((4,), -100, dtype=torch.int64, device="cuda")
            li = F.cross_entropy(xi, ti, reduction="mean")
            li.backward()
            self.assertTrue(np.isnan(float(li.item())))
            np.testing.assert_array_equal(_to_np(xi.grad), np.zeros((4, 16), dtype=np.float32))

        # Large common offset & -inf masked logits
        xo_np = rng.standard_normal((8, 64)).astype(np.float32) + 1e6
        to_np = rng.integers(0, 64, size=(8,), dtype=np.int64)
        xo = torch.tensor(xo_np, dtype=torch.float32, device="cuda", requires_grad=True)
        lo = F.cross_entropy(xo, torch.tensor(to_np, dtype=torch.int64, device="cuda"))
        lo.backward()
        ref_lo, ref_dxo = _cpu_ce_ref(xo_np, to_np)
        np.testing.assert_allclose(_to_np(lo), ref_lo, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(_to_np(xo.grad), ref_dxo, rtol=1e-4, atol=1e-4)

        xm_np = rng.standard_normal((4, 32)).astype(np.float32)
        xm_np[:, 16:] = -np.inf
        tm_np = rng.integers(0, 16, size=(4,), dtype=np.int64)
        xm = torch.tensor(xm_np, dtype=torch.float32, device="cuda", requires_grad=True)
        lm = F.cross_entropy(xm, torch.tensor(tm_np, dtype=torch.int64, device="cuda"))
        lm.backward()
        self.assertTrue(np.isfinite(float(lm.item())))
        self.assertTrue(np.all(np.isfinite(_to_np(xm.grad))))
        np.testing.assert_allclose(_to_np(xm.grad)[:, 16:], 0.0, atol=1e-6)

        # Non-contiguous logits & 4D spatial cross_entropy
        x_nc = torch.randn((12, 8), dtype=torch.float32, device="cuda").t().requires_grad_(True)
        t_nc = torch.randint(0, 12, (8,), dtype=torch.int64, device="cuda")
        l_nc = F.cross_entropy(x_nc, t_nc)
        l_nc.backward()
        ref_l_nc, ref_dx_nc = _cpu_ce_ref(_to_np(x_nc), t_nc.cpu().numpy())
        np.testing.assert_allclose(_to_np(l_nc), ref_l_nc, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(_to_np(x_nc.grad), ref_dx_nc, rtol=1e-4, atol=1e-4)

        # 2nd-order gradient (Hessian-vector product) matches finite difference
        for red in ("mean", "sum", "none"):
            x2_np = rng.standard_normal((6, 11)).astype(np.float32)
            t2_np = rng.integers(0, 11, size=(6,), dtype=np.int64)
            t2_np[2] = -100
            v2_np = rng.standard_normal((6, 11)).astype(np.float32)

            x2 = torch.tensor(x2_np, dtype=torch.float32, device="cuda", requires_grad=True)
            t2 = torch.tensor(t2_np, dtype=torch.int64, device="cuda")
            v2 = torch.tensor(v2_np, dtype=torch.float32, device="cuda")
            l2 = F.cross_entropy(x2, t2, reduction=red)
            go = torch.ones((6,), dtype=torch.float32, device="cuda") if red == "none" else None
            (gx2,) = torch.autograd.grad(l2, x2, grad_outputs=go, create_graph=True)
            (hvp,) = torch.autograd.grad((gx2 * v2).sum(), x2)

            # Compare HVP against directional finite difference of 1st-order grad
            eps = 1e-3
            _, gx_p = _cpu_ce_ref(x2_np + eps * v2_np, t2_np, reduction=red)
            _, gx_m = _cpu_ce_ref(x2_np - eps * v2_np, t2_np, reduction=red)
            # Check dot(hvp, u) == (dot(gx_p, u) - dot(gx_m, u)) / (2*eps) for random u
            # Actually H is symmetric, so H @ v == (grad(x + eps*v) - grad(x - eps*v)) / (2*eps)!
            fd_hvp = (gx_p - gx_m) / (2.0 * eps)
            np.testing.assert_allclose(_to_np(hvp), fd_hvp, rtol=5e-3, atol=5e-3)

    def test_fused_cross_entropy_memory_does_not_materialize_log_softmax(self):
        with _require_cuda():
            N, C = 1024, 32000
            x = torch.randn((N, C), dtype=torch.bfloat16, device="cuda", requires_grad=True)
            t = torch.randint(0, C, (N,), dtype=torch.int64, device="cuda")
            jt.sync_all(True)
            # Input is ~62.5 MiB; without materializing (N, C) log_p & d_log_p, peak
            # allocated should stay near 2x input (~125 MiB) instead of 4-5x (>250 MiB).
            with jt.profile(device=False, memory=True) as prof:
                loss = F.cross_entropy(x, t)
                loss.backward()
                x.grad.sync()
                jt.sync_all(True)
            peak_bytes = prof.to_dict()["memory"]["peak_allocated"]
            input_bytes = N * C * 2
            self.assertLess(
                peak_bytes, int(input_bytes * 2.5),
                f"Fused cross_entropy allocated too much peak VRAM: {peak_bytes / (1024**2):.1f} MiB "
                f"(expected < {input_bytes * 2.5 / (1024**2):.1f} MiB)",
            )


class TestP1ClipGradNormCuda(unittest.TestCase):
    def test_multi_tensor_clip_grad_norm_parity_and_edge_cases(self):
        with _require_cuda():
            self._run_multi_tensor_clip_grad_norm_parity_and_edge_cases()

    def _run_multi_tensor_clip_grad_norm_parity_and_edge_cases(self):
        rng = np.random.default_rng(202602)

        # 1. Mixed dtypes + >64 tensors + odd sizes + empty tensor
        shapes = [(1,), (3,), (7,), (15,), (64, 17), (0,), (32, 33)] * 12  # 84 tensors
        dtypes = [torch.float32, torch.bfloat16, torch.float16, torch.float32]
        params = []
        raw_grads = []
        for idx, sh in enumerate(shapes):
            dt = dtypes[idx % len(dtypes)]
            p = torch.zeros(sh, dtype=dt, device="cuda", requires_grad=True)
            g_np = rng.standard_normal(sh).astype(np.float32) * 2.0
            g_t = torch.tensor(g_np, dtype=dt, device="cuda")
            p.grad = g_t
            params.append(p)
            raw_grads.append(_to_np(g_t).astype(np.float64))

        ref_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in raw_grads)))
        max_norm = 1.5
        ref_coef = min(max_norm / (ref_norm + 1e-6), 1.0)

        norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
        np.testing.assert_allclose(float(norm.item()), ref_norm, rtol=1e-3, atol=1e-3)
        for p, g_ref in zip(params, raw_grads):
            if g_ref.size == 0:
                continue
            tol = 2e-2 if p.dtype == torch.bfloat16 else (5e-3 if p.dtype == torch.float16 else 1e-4)
            np.testing.assert_allclose(_to_np(p.grad), (g_ref * ref_coef).astype(np.float32), rtol=tol, atol=tol)

        # 2. Early exit when total_norm < max_norm (bit-identical preservation)
        p_noop = torch.zeros((32, 32), dtype=torch.float32, device="cuda", requires_grad=True)
        g_init = rng.standard_normal((32, 32)).astype(np.float32) * 0.01
        p_noop.grad = torch.tensor(g_init, dtype=torch.float32, device="cuda")
        n_noop = torch.nn.utils.clip_grad_norm_([p_noop], 100.0)
        np.testing.assert_allclose(float(n_noop.item()), float(np.linalg.norm(g_init)), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(_to_np(p_noop.grad), g_init)

        # 3. float64 support
        p64 = torch.zeros((16, 16), dtype=torch.float64, device="cuda", requires_grad=True)
        g64_np = rng.standard_normal((16, 16)).astype(np.float64) * 5.0
        p64.grad = torch.tensor(g64_np, dtype=torch.float64, device="cuda")
        n64 = torch.nn.utils.clip_grad_norm_([p64], 1.0)
        ref64 = float(np.linalg.norm(g64_np))
        np.testing.assert_allclose(float(n64.item()), ref64, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            np.asarray(p64.grad.cpu().numpy(), dtype=np.float64),
            g64_np * (1.0 / (ref64 + 1e-6)),
            rtol=1e-10, atol=1e-10,
        )

        # 4. NaN / Inf / max_norm=0 with error_if_nonfinite=False and True
        p_nan = torch.ones(4, dtype=torch.float32, device="cuda", requires_grad=True)
        p_nan.grad = torch.tensor([float("nan"), 1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")
        n_nan = torch.nn.utils.clip_grad_norm_([p_nan], 1.0, error_if_nonfinite=False)
        self.assertTrue(np.isnan(float(n_nan.item())))
        self.assertTrue(np.all(np.isnan(_to_np(p_nan.grad))))

        p_nan2 = torch.ones(4, dtype=torch.float32, device="cuda", requires_grad=True)
        p_nan2.grad = torch.tensor([float("nan"), 1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")
        with self.assertRaises(RuntimeError):
            torch.nn.utils.clip_grad_norm_([p_nan2], 1.0, error_if_nonfinite=True)

        p_inf = torch.ones(4, dtype=torch.float32, device="cuda", requires_grad=True)
        p_inf.grad = torch.tensor([float("inf"), 1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")
        n_inf = torch.nn.utils.clip_grad_norm_([p_inf], 1.0, error_if_nonfinite=False)
        self.assertTrue(np.isinf(float(n_inf.item())))
        g_inf_out = _to_np(p_inf.grad)
        self.assertTrue(np.isnan(g_inf_out[0]))
        np.testing.assert_array_equal(g_inf_out[1:], np.zeros(3, dtype=np.float32))

        p_zero = torch.ones(4, dtype=torch.float32, device="cuda", requires_grad=True)
        p_zero.grad = torch.tensor([3.0, 4.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
        n_zero = torch.nn.utils.clip_grad_norm_([p_zero], 0.0)
        np.testing.assert_allclose(float(n_zero.item()), 5.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(_to_np(p_zero.grad), np.zeros(4, dtype=np.float32))

        # 5. Native jt.optim.SGD.clip_grad_norm
        w = jt.ones((32, 32), dtype="float32")
        opt = jt.optim.SGD([w], lr=0.1)
        loss = (w * w).sum()
        opt.zero_grad()
        opt.backward(loss)
        opt.clip_grad_norm(1.0, 2)
        g_after = np.asarray(opt.param_groups[0]["grads"][0].numpy(), dtype=np.float32)
        np.testing.assert_allclose(float(np.linalg.norm(g_after)), 1.0, rtol=1e-4, atol=1e-4)

        # 6. StepCapture / CUDA Graph replay compatibility
        ps = [torch.zeros((32, 32), dtype=torch.float32, device="cuda", requires_grad=True) for _ in range(4)]
        for p in ps:
            p.grad = torch.full((32, 32), 2.0, dtype=torch.float32, device="cuda")
        jt.sync_all(True)

        def clip_step():
            for p in ps:
                p.grad.fill_(2.0)
            return torch.nn.utils.clip_grad_norm_(ps, 1.0)

        with torch.no_grad():
            compiled_clip = torch.compile(clip_step, mode="reduce-overhead")
            for _ in range(4):
                n_cap = compiled_clip()
                np.testing.assert_allclose(float(n_cap.item()), 128.0, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(
                    float(np.sqrt(sum(float(np.sum(_to_np(p.grad) ** 2)) for p in ps))),
                    1.0, rtol=1e-3, atol=1e-3,
                )


class TestP1DirectInplaceCuda(unittest.TestCase):
    def test_direct_inplace_arithmetic_parity_and_zero_alloc(self):
        with _require_cuda():
            self._run_direct_inplace_arithmetic_parity_and_zero_alloc()

    def _run_direct_inplace_arithmetic_parity_and_zero_alloc(self):
        rng = np.random.default_rng(202603)

        for dt in (torch.float32, torch.float16, torch.bfloat16):
            for n in (7, 1025):
                a_np = rng.uniform(1.0, 4.0, size=(n,)).astype(np.float32)
                b_np = rng.uniform(0.5, 2.0, size=(n,)).astype(np.float32)
                a = torch.tensor(a_np, dtype=dt, device="cuda")
                b = torch.tensor(b_np, dtype=dt, device="cuda")
                jt.sync_all(True)
                ref = _to_np(a).astype(np.float64)
                bref = _to_np(b).astype(np.float64)

                with torch.no_grad():
                    a.add_(1.25); ref = ref + 1.25
                    a.sub_(0.5); ref = ref - 0.5
                    a.mul_(1.5); ref = ref * 1.5
                    a.div_(2.0); ref = ref / 2.0
                    a.add_(b); ref = ref + bref
                    a.add_(b, alpha=0.25); ref = ref + 0.25 * bref
                    a.sub_(b, alpha=0.5); ref = ref - 0.5 * bref
                    a.mul_(b); ref = ref * bref
                    a.div_(b); ref = ref / bref
                    a.add_(a, alpha=0.5); ref = ref + 0.5 * ref
                    a += 0.25; ref = ref + 0.25
                    a -= 0.125; ref = ref - 0.125
                    a *= 2.0; ref = ref * 2.0
                    a /= 2.0; ref = ref / 2.0
                tol = 3e-2 if dt == torch.bfloat16 else (1e-2 if dt == torch.float16 else 1e-4)
                np.testing.assert_allclose(_to_np(a), ref.astype(np.float32), rtol=tol, atol=tol)

        # Integer inplace (int32 & int64) + float/div rejection
        for dt in (torch.int32, torch.int64):
            a = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=dt, device="cuda")
            b = torch.tensor([10, 20, 30, 40, 50, 60, 70], dtype=dt, device="cuda")
            jt.sync_all(True)
            with torch.no_grad():
                a.add_(3).sub_(1).mul_(2).add_(b, alpha=2).sub_(b).add_(a)
            expected = np.array([32, 56, 80, 104, 128, 152, 176], dtype=np.int64)
            np.testing.assert_array_equal(a.cpu().numpy(), expected)
            with self.assertRaises(RuntimeError):
                a.add_(1.5)

        # Zero temp allocations on repeated inplace ops under jt.profile
        buf = torch.ones((512, 512), dtype=torch.float32, device="cuda")
        other = torch.full((512, 512), 0.5, dtype=torch.float32, device="cuda")
        jt.sync_all(True)
        with jt.profile(device=False, memory=True) as prof:
            with torch.no_grad():
                for _ in range(20):
                    buf.add_(1.0)
                    buf.add_(other, alpha=0.5)
            jt.sync_all(True)
        mem = prof.to_dict()["memory"]
        self.assertEqual(mem["allocations"], 0, f"Expected 0 allocations, got {mem['allocations']}")
        np.testing.assert_allclose(float(buf[0, 0].item()), 26.0, atol=1e-5)

    def test_direct_inplace_safety_guards_autograd_views_and_readers(self):
        with _require_cuda():
            self._run_direct_inplace_safety_guards()

    def _run_direct_inplace_safety_guards(self):

        # 1. Leaf with requires_grad=True outside no_grad must still raise
        leaf = torch.ones(8, dtype=torch.float32, device="cuda", requires_grad=True)
        jt.sync_all(True)
        with self.assertRaises(RuntimeError):
            leaf.add_(1.0)

        # 2. Non-leaf with requires_grad=True outside no_grad still differentiates
        x = torch.ones(8, dtype=torch.float32, device="cuda", requires_grad=True)
        y = x * 2.0
        y.add_(3.0)
        y.mul_(4.0)
        y.sum().backward()
        np.testing.assert_allclose(_to_np(x.grad), np.full(8, 8.0, dtype=np.float32), atol=1e-5)

        # 3. Pending unsynced reader must observe the pre-mutation value
        a = torch.full((16,), 2.0, dtype=torch.float32, device="cuda")
        jt.sync_all(True)
        pending = a * 3.0  # intentionally NOT synced before inplace mutation
        with torch.no_grad():
            a.add_(10.0)
        np.testing.assert_allclose(_to_np(pending), np.full(16, 6.0, dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(_to_np(a), np.full(16, 12.0, dtype=np.float32), atol=1e-5)

        # 4. View aliasing: mutating base or view updates both
        base = torch.arange(8, dtype=torch.float32, device="cuda")
        jt.sync_all(True)
        view = base[2:6]
        with torch.no_grad():
            base.add_(10.0)
        np.testing.assert_allclose(_to_np(view), np.array([12, 13, 14, 15], dtype=np.float32), atol=1e-5)
        with torch.no_grad():
            view.mul_(2.0)
        np.testing.assert_allclose(_to_np(base[2:6]), np.array([24, 26, 28, 30], dtype=np.float32), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
