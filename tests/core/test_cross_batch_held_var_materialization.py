"""Regression tests for cross-batch materialization of held pending Vars."""

import unittest

import numpy as np

import jittor as jt


class TestCrossBatchHeldVarMaterialization(unittest.TestCase):
    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 0

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def test_outer_pending_var_does_not_trigger_profile_recompilation(self):
        # Mirrors the PPO update pattern: an outer-scope pending Var (`returns`
        # and `mask`) is built once before the training loop, consumed by a
        # loss and an auxiliary metric inside each step, and followed by an
        # inter-step `jt.profile(sync=True)`.
        rng = np.random.default_rng(7)
        base_a = jt.array(rng.standard_normal((4, 31)).astype(np.float32))
        base_b = jt.array(rng.standard_normal((4, 31)).astype(np.float32))
        labels = jt.array(rng.integers(0, 10, size=(4, 31), dtype=np.int64))
        jt.sync_all(True)

        # Intentionally left pending (no explicit sync) before the step loop.
        returns = base_a + base_b
        mask = labels != 0
        weight = jt.array(rng.standard_normal((4, 31)).astype(np.float32))
        weight.start_grad()

        def step():
            pred = weight * 1.1
            diff = pred - returns
            vf_loss = ((diff * diff) * mask.float32()).sum() / mask.float32().sum()
            aux = ((diff > 0).float32() * mask.float32()).sum() / mask.float32().sum()
            g = jt.grad(vf_loss, weight)
            weight.update(weight - 0.01 * g)
            jt.sync_all(True)
            _ = aux
            return vf_loss

        for _ in range(3):
            val = step()
            self.assertTrue(np.isfinite(float(val.item())))

        # Both held outer Vars must already be materialized during warmup.
        self.assertTrue(returns.is_finished)
        self.assertTrue(mask.is_finished)

        with jt.profile(device=False, memory=True, python=False, shapes=True, sync=True, nvml=False) as prof:
            val = step()
        self.assertTrue(np.isfinite(float(val.item())))
        self.assertEqual(sum(r["compile_ns"] for r in prof.op_records), 0)


if __name__ == "__main__":
    unittest.main()
