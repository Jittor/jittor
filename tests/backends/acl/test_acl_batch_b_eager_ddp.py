import types
import unittest
from types import SimpleNamespace

import numpy as np

import jittor as jt

_TORCH_COMPAT = None


def _get_torch_compat():
    global _TORCH_COMPAT
    if _TORCH_COMPAT is None:
        from jittor.compat import shim
        shim.activate()
        import torch
        _TORCH_COMPAT = torch
    return _TORCH_COMPAT


@unittest.skipUnless(
    getattr(jt.flags, "use_acl", 0) or jt.has_cuda,
    "ACL/accelerator backend required",
)
class TestAclBatchBEagerDdp(unittest.TestCase):
    def setUp(self):
        self._prev_acl = int(getattr(jt.flags, "use_acl", 0))
        self._prev_hf32 = int(getattr(jt.flags, "acl_allow_hf32", 0))
        jt.flags.use_acl = 1
        jt.flags.acl_allow_hf32 = 0

    def tearDown(self):
        jt.flags.use_acl = self._prev_acl
        jt.flags.acl_allow_hf32 = self._prev_hf32
        jt.sync_all(True)

    def test_batch_norm_training_fwd_bwd_and_running_stats(self):
        from jittor.backends.acl.kernels._soc import supports_bfloat16
        from jittor.nn.functional import batch_norm

        dtypes = [
            ("float32", 1e-4, 1e-4),
            ("float16", 5e-3, 2e-2),
        ]
        if supports_bfloat16():
            dtypes.append(("bfloat16", 3e-2, 8e-2))

        rng = np.random.default_rng(2026)
        for dt, y_tol, g_tol in dtypes:
            for shape in [(4, 8, 6, 6), (4, 8, 12), (4, 8)]:
                x_np = rng.standard_normal(shape).astype(np.float32)
                w_np = rng.uniform(0.5, 1.5, (shape[1],)).astype(np.float32)
                b_np = rng.uniform(-0.5, 0.5, (shape[1],)).astype(np.float32)
                dy_np = rng.standard_normal(shape).astype(np.float32)

                x = jt.array(x_np).cast(dt).start_grad()
                w = jt.array(w_np).cast(dt).start_grad()
                b = jt.array(b_np).cast(dt).start_grad()
                rm = jt.zeros((shape[1],), dtype=dt).stop_grad()
                rv = jt.ones((shape[1],), dtype=dt).stop_grad()
                dy = jt.array(dy_np).cast(dt)

                y = batch_norm(x, rm, rv, w, b, training=True, momentum=0.1, eps=1e-5)
                loss = (y * dy).mean()
                dx, dw, db = jt.grad(loss, [x, w, b])
                jt.sync_all(True)

                # Independent FP32 NumPy reference
                x_r = x.float32().numpy()
                w_r = w.float32().numpy()
                b_r = b.float32().numpy()
                dy_r = dy.float32().numpy() / x_r.size
                axes = tuple([0] + list(range(2, len(shape))))
                bcast = (1, shape[1]) + (1,) * (len(shape) - 2)
                mean_r = x_r.mean(axis=axes)
                var_r = ((x_r - mean_r.reshape(bcast)) ** 2).mean(axis=axes)
                invstd_r = 1.0 / np.sqrt(var_r + 1e-5)
                xhat_r = (x_r - mean_r.reshape(bcast)) * invstd_r.reshape(bcast)
                y_r = xhat_r * w_r.reshape(bcast) + b_r.reshape(bcast)
                n_s = x_r.size // shape[1]
                db_r = dy_r.sum(axis=axes)
                dw_r = (dy_r * xhat_r).sum(axis=axes)
                dx_r = (w_r.reshape(bcast) * invstd_r.reshape(bcast) / n_s) * (
                    n_s * dy_r - db_r.reshape(bcast) - xhat_r * dw_r.reshape(bcast)
                )
                rm_r = 0.1 * mean_r
                rv_r = 0.9 + 0.1 * (var_r * n_s / (n_s - 1))

                np.testing.assert_allclose(y.float32().numpy(), y_r, atol=y_tol, rtol=y_tol)
                np.testing.assert_allclose(dx.float32().numpy(), dx_r, atol=g_tol, rtol=g_tol)
                np.testing.assert_allclose(dw.float32().numpy(), dw_r, atol=g_tol, rtol=g_tol)
                np.testing.assert_allclose(db.float32().numpy(), db_r, atol=g_tol, rtol=g_tol)
                np.testing.assert_allclose(rm.float32().numpy(), rm_r, atol=y_tol, rtol=y_tol)
                np.testing.assert_allclose(rv.float32().numpy(), rv_r, atol=y_tol, rtol=y_tol)

        # Affine=False (scalar weight/bias)
        x_np = rng.standard_normal((4, 8, 6, 6)).astype(np.float32)
        x = jt.array(x_np).start_grad()
        rm = jt.zeros((8,), dtype="float32").stop_grad()
        rv = jt.ones((8,), dtype="float32").stop_grad()
        y = batch_norm(x, rm, rv, None, None, training=True, momentum=0.1, eps=1e-5)
        (dx,) = jt.grad((y * y).mean(), [x])
        jt.sync_all(True)
        self.assertTrue(np.all(np.isfinite(y.numpy())))
        self.assertTrue(np.all(np.isfinite(dx.numpy())))

    def test_unfold_acl_fwd_bwd_zero_fallback(self):
        torch = _get_torch_compat()

        rng = np.random.default_rng(7)
        for shape, dim, size, step in [
            ((2, 32, 8), 1, 8, 4),
            ((2, 16, 12), 2, 4, 4),
            ((2, 10, 6), -1, 3, 2),
        ]:
            x_np = rng.standard_normal(shape).astype(np.float32)
            x = torch.tensor(x_np, device="npu", requires_grad=True)
            y = x.unfold(dim, size, step)
            dy_np = rng.standard_normal(tuple(y.shape)).astype(np.float32)
            dy = torch.tensor(dy_np, device="npu")
            loss = (y * dy).sum()
            loss.backward()
            jt.sync_all(True)

            # Independent NumPy reference
            axis = dim if dim >= 0 else dim + len(shape)
            count = (shape[axis] - size) // step + 1
            ref_slices = []
            for i in range(count):
                sl = [slice(None)] * len(shape)
                sl[axis] = slice(i * step, i * step + size)
                ref_slices.append(x_np[tuple(sl)])
            # stack along axis, then move window dim to last
            ref = np.stack(ref_slices, axis=axis)
            ref = np.moveaxis(ref, axis + 1, -1)
            np.testing.assert_allclose(y.detach().cpu().numpy(), ref, atol=1e-5, rtol=1e-5)

            dx_ref = np.zeros_like(x_np)
            for i in range(count):
                sl_in = [slice(None)] * len(shape)
                sl_in[axis] = slice(i * step, i * step + size)
                sl_dy = [slice(None)] * (len(shape) + 1)
                sl_dy[axis] = i
                # dy[sl_dy] has shape without `axis`, trailing dim = size; move trailing back to `axis`
                piece = np.moveaxis(dy_np[tuple(sl_dy)], -1, axis)
                dx_ref[tuple(sl_in)] += piece
            np.testing.assert_allclose(x.grad.detach().cpu().numpy(), dx_ref, atol=1e-5, rtol=1e-5)

    def test_stack_cat_and_deferred_empty_copy(self):
        torch = _get_torch_compat()

        rng = np.random.default_rng(11)
        arrs = [rng.standard_normal((4, 16, 16)).astype(np.float32) for _ in range(8)]
        tensors = [torch.tensor(a, device="npu", requires_grad=True) for a in arrs]
        c = torch.cat(tensors, dim=1)
        s = torch.stack(tensors, dim=0)
        loss = c.mean() + s.mean()
        loss.backward()
        jt.sync_all(True)

        np.testing.assert_allclose(
            c.detach().cpu().numpy(), np.concatenate(arrs, axis=1), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            s.detach().cpu().numpy(), np.stack(arrs, axis=0), atol=1e-5, rtol=1e-5
        )
        for t in tensors:
            self.assertIsNotNone(t.grad)
            self.assertTrue(np.all(np.isfinite(t.grad.detach().cpu().numpy())))

        # Verify deferred empty().copy_(src[:n]) preserves storage independence
        with torch.no_grad():
            src = torch.arange(64, dtype=torch.float32, device="npu")
            buf = torch.empty((32,), dtype=torch.float32, device="npu")
            buf.copy_(src[:32])
            src[:32].fill_(999.0)
            out = buf * 2.0 + 1.0
            jt.sync_all(True)
            expected = np.arange(32, dtype=np.float32) * 2.0 + 1.0
            np.testing.assert_allclose(out.cpu().numpy(), expected, atol=1e-5, rtol=1e-5)

    def test_hccl_ddp_bucketing_logic(self):
        from jittor.compat.torch.installers.tensor import distributed as ddp_dist
        from jittor.compat.torch.installers import tensor as tensor_owner

        calls = []

        def fake_all_reduce(flat, op="sum"):
            calls.append((str(flat.dtype), tuple(flat.shape), op))
            return flat * 2.0  # Simulate 2 ranks summing identical gradients

        fake_ops = SimpleNamespace(hccl_all_reduce=fake_all_reduce)
        g1 = jt.ones((4, 4), dtype="float32").stop_grad()
        g2 = jt.full((8,), 3.0, dtype="float32").stop_grad()
        g3 = jt.full((6,), 2.0, dtype="float16").stop_grad()
        pending = [(0, g1, None), (1, g2, None), (2, g3, None)]
        ddp_dist._ddp_all_reduce_hccl_bucketed(tensor_owner, pending, fake_ops, world_size=2)
        jt.sync_all(True)

        # Packed into 2 buckets (1 float32 of 24 elems + 1 float16 of 6 elems)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ("float32", (24,), "sum"))
        self.assertEqual(calls[1], ("float16", (6,), "sum"))
        np.testing.assert_allclose(g1.numpy(), np.ones((4, 4), dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(g2.numpy(), np.full((8,), 3.0, dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(g3.float32().numpy(), np.full((6,), 2.0, dtype=np.float32), atol=1e-3)


if __name__ == "__main__":
    unittest.main()
