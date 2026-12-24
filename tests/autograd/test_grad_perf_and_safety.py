# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for src/core/grad.cc (GA-8 and GA-11b/c):
- GA-8a: slice-partition `make_empty` propagates implicit `var->device_id` on multi-GPU.
- GA-8b: `GetitemOp::grad_into` records `saved_state_ops` so repeated backward
  with `retain_graph=False` raises even when all outputs are held.
- GA-8c: `batch_slice_grads` enforces uniform backend/placement/precision/AMP
  across members before batching under `members[0]`'s scopes.
- GA-11b: `retain_graph=False` teardown uses O(|gvars|) `Var::holder` ring
  membership instead of scanning all process `holders()`.
- GA-11c: incomplete single-axis slice partition groups are marked visited
  instead of triggering O(K^2 log K) rescans.
"""

import unittest

import numpy as np

from _helpers import capability as _test_capability
from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
import jittor as jt


def _has_cuda():
    return bool(_test_capability.check_accelerator("cuda", backend=jt).enabled)


def _cuda_device_count():
    if not _has_cuda():
        return 0
    return int(_test_capability.device_count("cuda", backend=jt))


class _GradSafetyContract:
    use_cuda = 0

    def test_getitem_grad_into_records_saved_state_for_repeat_backward(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            x = jt.arange(24, dtype="float32").reshape((6, 4))
            idx = jt.array([0, 2, 4], dtype="int32")
            # Hold every intermediate var so teardown relies on
            # `op->saved_state_released` for the non-view advanced-index
            # GetitemOp accumulated via `grad_into`.
            a = x + 1.0
            b = x[idx]
            sa = a.sum()
            sb = b.sum()
            loss = sa + sb
            g1 = jt.grad(loss, x, retain_graph=False)
            with self.assertRaisesRegex(RuntimeError, "second time"):
                jt.grad(loss, x, retain_graph=False)
            expected = np.ones((6, 4), dtype="float32")
            expected[[0, 2, 4]] += 1.0
            np.testing.assert_allclose(g1.numpy(), expected)

    def test_getitem_grad_into_retain_graph_true_allows_repeat(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            x = jt.arange(24, dtype="float32").reshape((6, 4))
            idx = jt.array([0, 2, 4], dtype="int32")
            a = x + 1.0
            b = x[idx]
            loss = a.sum() + b.sum()
            g1 = jt.grad(loss, x, retain_graph=True).numpy()
            g2 = jt.grad(loss, x, retain_graph=False).numpy()
            expected = np.ones((6, 4), dtype="float32")
            expected[[0, 2, 4]] += 1.0
            np.testing.assert_allclose(g1, expected)
            np.testing.assert_allclose(g2, expected)

    def test_batch_slice_grads_mixed_amp_scope_skips_batching_and_matches_ref(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            a_np = np.arange(1, 9, dtype="float32")
            expected = np.arange(1, 9, dtype="float32")

            # Positive control: uniform AMP metadata MUST batch via stack_scalars.
            p_uni = jt.array(a_np)
            terms_uni = [p_uni[k] * float(k + 1) for k in range(8)]
            loss_uni = terms_uni[0]
            for t in terms_uni[1:]:
                loss_uni = loss_uni + t
            g_uni = jt.grad(loss_uni, p_uni)
            uni_nodes = jt.dump_all_graphs().nodes_info
            self.assertTrue(
                any("stack_scalars" in info for info in uni_nodes),
                "expected stack_scalars in uniform-AMP batched slice grad",
            )
            np.testing.assert_allclose(g_uni.numpy(), expected)

            # Mixed AMP metadata: must decline batching (no stack_scalars) and
            # match batch_slice_grads=0 numerically.
            jt.sync_all(True)
            p_mix = jt.array(a_np)
            terms_mix = []
            for k in range(8):
                with jt.flag_scope(amp_level=3 if k >= 4 else 0):
                    terms_mix.append(p_mix[k] * float(k + 1))
            loss_mix = terms_mix[0]
            for t in terms_mix[1:]:
                loss_mix = loss_mix + t
            g_mix = jt.grad(loss_mix, p_mix)
            mix_nodes = jt.dump_all_graphs().nodes_info
            self.assertFalse(
                any("stack_scalars" in info for info in mix_nodes),
                "mixed-AMP scalar slices must not be batched under members[0] AMP scope",
            )
            np.testing.assert_allclose(g_mix.numpy(), expected)

    def test_retain_graph_false_respects_holder_ring_and_unrelated_vars(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            unrelated = [jt.array(float(i)) for i in range(512)]
            x = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
            # `h = x + x` has constant derivative without reading saved forward
            # operands, so holding `h` preserves its backward graph while the
            # unheld `h + 1.0` intermediate is released by `retain_graph=False`.
            h = x + x
            loss = (h + 1.0).sum()
            g1 = jt.grad(loss, x, retain_graph=False)
            # Check second backward before materializing `g1` (materializing
            # tears down finished forward ops completely).
            with self.assertRaisesRegex(RuntimeError, "second time"):
                jt.grad(loss, x, retain_graph=False)
            np.testing.assert_allclose(g1.numpy(), [2.0, 2.0, 2.0, 2.0])
            # `h` stayed held across teardown, so differentiating through `h`
            # still works cleanly.
            g_h = jt.grad(h.sum(), x, retain_graph=False)
            np.testing.assert_allclose(g_h.numpy(), [2.0, 2.0, 2.0, 2.0])
            self.assertEqual(len(unrelated), 512)

    def test_incomplete_single_axis_slices_exact_grad(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            n = 257
            p = jt.ones((n, 4), dtype="float32")
            loss = p[0].sum()
            for k in range(1, n - 1):
                loss = loss + p[k].sum() * float(k + 1)
            g = jt.grad(loss, p).numpy()
            expected = np.zeros((n, 4), dtype="float32")
            for k in range(n - 1):
                expected[k] = float(k + 1)
            np.testing.assert_allclose(g, expected, rtol=1e-5)

            q = jt.ones((4, 6), dtype="float32")
            loss2 = (
                q[0].sum() * 2.0
                + q[1].sum() * 3.0
                + q[:, 0:3].sum() * 5.0
                + q[:, 3:6].sum() * 7.0
            )
            gq = jt.grad(loss2, q).numpy()
            expected2 = np.zeros((4, 6), dtype="float32")
            expected2[0] += 2.0
            expected2[1] += 3.0
            expected2[:, 0:3] += 5.0
            expected2[:, 3:6] += 7.0
            np.testing.assert_allclose(gq, expected2, rtol=1e-5)


class TestGradSafetyCpu(_GradSafetyContract, unittest.TestCase):
    use_cuda = 0


class TestGradSafetyCuda(_GradSafetyContract, unittest.TestCase):
    use_cuda = 1

    @classmethod
    def setUpClass(cls):
        if not _has_cuda():
            raise unittest.SkipTest("a CUDA device is required")


@_test_preserve_policy(jt, "use_cuda")
class TestGradSlicePartitionMultiDeviceCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _cuda_device_count() < 2:
            raise unittest.SkipTest("requires at least 2 visible CUDA devices")

    def setUp(self):
        self._saved_dev = jt.current_device()
        jt.flags.use_cuda = 1
        jt.set_device(0)

    def tearDown(self):
        jt.sync_all(True)
        if self._saved_dev >= 0:
            jt.set_device(self._saved_dev)

    def test_slice_partition_make_empty_propagates_implicit_device_id(self):
        jt.set_device(1)
        x = jt.arange(24, dtype="float32").reshape((4, 6))
        x.sync()
        self.assertEqual(x.device_id, 1)

        loss_a0 = (x[0:2] * 2.0).sum() + (x[2:4] * 5.0).sum()
        x2 = jt.ones((2, 34), dtype="float32")
        x2.sync()
        self.assertEqual(x2.device_id, 1)
        loss_a1 = (x2[:, 0:1] * 1.0).sum()
        for c in range(1, 34):
            loss_a1 = loss_a1 + (x2[:, c:c + 1] * float(c + 1)).sum()

        jt.set_device(0)
        gx = jt.grad(loss_a0, x)
        gx2 = jt.grad(loss_a1, x2)
        jt.sync([gx, gx2])
        self.assertEqual(gx.device_id, 1)
        self.assertEqual(gx2.device_id, 1)

        expected_a0 = np.empty((4, 6), dtype="float32")
        expected_a0[0:2] = 2.0
        expected_a0[2:4] = 5.0
        np.testing.assert_allclose(gx.numpy(), expected_a0)

        expected_a1 = np.broadcast_to(
            np.arange(1, 35, dtype="float32").reshape((1, 34)), (2, 34)
        )
        np.testing.assert_allclose(gx2.numpy(), expected_a1)


if __name__ == "__main__":
    unittest.main()
