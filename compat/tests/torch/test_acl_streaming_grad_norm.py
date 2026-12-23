"""ACL-only bounded-workspace gradient norm regressions."""
import math
import importlib
import unittest
from unittest import mock

import numpy as np
import jittor as jt
from _helpers import capability
grad_api = importlib.import_module("jittor.compat.torch.grad")


class TestAclStreamingGradNorm(unittest.TestCase):
    def setUp(self):
        if not capability.any_accelerator_enabled(backend=jt):
            self.skipTest("requires an accelerator build")
        self.scope = jt.flag_scope(use_cuda=1)
        self.scope.__enter__()
        self.addCleanup(self.scope.__exit__, None, None, None)
        probe = jt.array(np.zeros(1, dtype=np.float32))
        if tuple(jt.core.dispatch_context([probe]))[0] != "acl":
            self.skipTest("requires the ACL backend")

    def test_chunk_order_bounds_dtype_and_strong_materialization(self):
        arrays = [np.arange(17, dtype=np.float32) / 8,
                  np.array([-3, 0, 4, 1], dtype=np.float32)]
        for dtype in ("float32", "float16", "bfloat16"):
            grads = [jt.array(a).cast(dtype) for a in arrays]
            original_cast, original_sync = jt.Var.cast, jt.Var.sync
            cast_sizes, syncs = [], []

            def cast(var, target, *args, **kwargs):
                cast_sizes.append(int(var.numel()))
                return original_cast(var, target, *args, **kwargs)

            def sync(var, *args, **kwargs):
                syncs.append((int(var.numel()), kwargs.copy()))
                return original_sync(var, *args, **kwargs)

            with mock.patch.object(jt.Var, "cast", cast), \
                    mock.patch.object(jt.Var, "sync", sync):
                actual = grad_api._acl_sum_squares(grads, "float32", chunk_elements=5)
            expected = sum(float(np.square(a.astype(np.float64)).sum()) for a in arrays)
            self.assertAlmostEqual(float(actual.item()), expected, places=5)
            self.assertEqual(str(actual.dtype), "float32")
            self.assertEqual(len(syncs), 5)
            self.assertTrue(all(n <= 5 for n in cast_sizes))
            self.assertTrue(all(n == 1 and kw == dict(device_sync=True, weak_sync=False)
                                for n, kw in syncs))

    def test_norm_coefficient_grad_dtype_empty_and_nonfinite(self):
        # A single gradient dtype determines the public total's dtype.
        # Reference clip_grad_norm_ returns the rounded norm, then rounds
        # the coefficient and both products. Keep these independent of jt.cast.
        coef = 1 / (math.sqrt(34) + 1e-6)
        cases = (
            ("float32", math.sqrt(34), 3 * coef, 4 * coef),
            ("float16", 5.83203125, 0.5146484375, 0.68603515625),
            ("bfloat16", 5.84375, 0.51171875, 0.68359375),
        )
        for dtype, norm, first, second in cases:
            with self.subTest(dtype=dtype):
                grads = [jt.array([3., 4.]).cast(dtype), jt.array([0., -3.]).cast(dtype)]
                total = grad_api._clip_grad_norm_device(grads, 1.0)
                values = jt.fetch_sync([total] + grads)
                self.assertTrue(all(str(g.dtype) == dtype for g in [total] + grads))
                self.assertTrue(all(g.location() == "device" for g in grads))
                rtol = 2e-6 if dtype == "float32" else 0
                np.testing.assert_allclose(values[0], norm, rtol=rtol)
                np.testing.assert_allclose(values[1], [first, second], rtol=rtol)
                np.testing.assert_allclose(values[2], [0., -first], rtol=rtol)
        empty = jt.array(np.empty(0, dtype=np.float32))
        self.assertEqual(float(grad_api._get_total_norm_device([empty]).item()), 0.)
        self.assertEqual(float(grad_api._get_total_norm_device([jt.array([0.])]).item()), 0.)
        for bad in (float("nan"), float("inf")):
            grad = jt.array([1., bad])
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                grad_api._get_total_norm_device([grad], error_if_nonfinite=True)
            grad = jt.array([1., bad])
            total = grad_api._clip_grad_norm_device([grad], 1.)
            total_value, clipped = jt.fetch_sync([total, grad])
            self.assertFalse(np.isfinite(total_value).all())
            self.assertTrue(np.isnan(clipped[-1]))

    def test_shard_sum_precedes_sqrt_and_ddp_does_not_reduce(self):
        calls = []

        def reduce(value, how):
            calls.append((float(value.item()), how))
            return value * 2

        with mock.patch.object(grad_api._collectives, "_reduce_scalar", reduce):
            shard = grad_api._get_total_norm_device([jt.array([3., 4.])], shard_reduce=True)
            self.assertAlmostEqual(float(shard.item()), math.sqrt(50), places=5)
            self.assertEqual(calls, [(25., "sum")])
            calls.clear()
            replica = grad_api._get_total_norm_device([jt.array([3., 4.])], shard_reduce=False)
            self.assertEqual(float(replica.item()), 5.)
            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
