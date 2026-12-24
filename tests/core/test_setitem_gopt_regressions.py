# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for setitem_gopt.cc:
- GA-3: CUDA `getitem_to_fusable_reindex` must preserve `.detach()`,
  intermediate tensor `grad_hook`s, frozen `requires_grad` edge snapshots,
  `saved_storage_versions` in-place autograd checks, and explicit control deps.
- GA-4: `setitem_inplace` must never overwrite pending storage-view inputs
  (`GetitemOp` views, expanded `BroadcastToOp` views), caller-retained pending
  RHS values, finished held inputs, live share-ring aliases, or externally
  pinned `VarStorage` buffers (`.data` / DLPack), while keeping single-buffer
  reuse for long chained setitems (including 400+ links).
"""

import unittest

import numpy as np

from _helpers import capability as _test_capability
import jittor as jt


def _has_cuda():
    return bool(_test_capability.check_accelerator("cuda", backend=jt).enabled)


class _SetitemInplaceAliasSafety:
    use_cuda = 0

    def test_pending_getitem_view_not_clobbered(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            a = jt.ones((4, 2), dtype="float32")
            z = a + 1.0
            y = z[0:2].setitem(0, 99.0)
            jt.sync([z, y])
            np.testing.assert_allclose(z.numpy(), np.full((4, 2), 2.0, "float32"))
            expected_y = np.full((2, 2), 2.0, "float32")
            expected_y[0] = 99.0
            np.testing.assert_allclose(y.numpy(), expected_y)

    def test_pending_setitem_grad_on_sliced_dout_preserves_retained_dout(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            x = jt.ones((4, 2), dtype="float32")
            y = x.setitem(0, 5.0)
            dz = jt.arange(16, dtype="float32").reshape((8, 2)) + 1.0
            loss = (y * dz[0:4]).sum()
            gx = jt.grad(loss, x)
            jt.sync([dz, gx])
            expected_dz = np.arange(16, dtype="float32").reshape((8, 2)) + 1.0
            np.testing.assert_allclose(dz.numpy(), expected_dz)
            expected_gx = expected_dz[0:4].copy()
            expected_gx[0] = 0.0
            np.testing.assert_allclose(gx.numpy(), expected_gx)

    def test_pending_broadcast_expand_view_not_clobbered(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            a = jt.array([[1.0, 2.0, 3.0]], dtype="float32")
            z = a + 1.0
            y = z.expand((3, 3)).setitem(0, 99.0)
            jt.sync([z, y])
            np.testing.assert_allclose(z.numpy(), [[2.0, 3.0, 4.0]])
            expected_y = np.array([[99.0, 99.0, 99.0],
                                   [2.0, 3.0, 4.0],
                                   [2.0, 3.0, 4.0]], dtype="float32")
            np.testing.assert_allclose(y.numpy(), expected_y)

    def test_pending_retained_rhs_not_clobbered_by_subsequent_setitem(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            rhs = jt.ones((4,), dtype="float32") + 1.0
            y = jt.zeros((2, 4), dtype="float32").setitem(0, rhs).setitem(0, 99.0)
            jt.sync([rhs, y])
            np.testing.assert_allclose(rhs.numpy(), [2.0, 2.0, 2.0, 2.0])
            expected_y = np.array([[99.0, 99.0, 99.0, 99.0],
                                   [0.0, 0.0, 0.0, 0.0]], dtype="float32")
            np.testing.assert_allclose(y.numpy(), expected_y)

    def test_finished_view_and_detach_alias_not_clobbered(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            z = jt.ones((4,), dtype="float32")
            z.sync()
            y = z[0:2].setitem(0, 99.0)
            y.sync()
            np.testing.assert_allclose(z.numpy(), [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(y.numpy(), [99.0, 1.0])

            z2 = jt.ones((4,), dtype="float32")
            z2.sync()
            y2 = z2.detach().setitem(1, 77.0)
            y2.sync()
            np.testing.assert_allclose(z2.numpy(), [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(y2.numpy(), [1.0, 77.0, 1.0, 1.0])

    def test_finished_held_out_of_place_setitem_preserves_input(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            z = jt.ones((4,), dtype="float32")
            z.sync()
            y = z.setitem(0, 99.0)
            y.sync()
            np.testing.assert_allclose(z.numpy(), [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(y.numpy(), [99.0, 1.0, 1.0, 1.0])

    def test_finished_external_storage_pin_preserves_exported_buffer(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            z = jt.ones((4,), dtype="float32")
            z.sync()
            arr = z.data
            z[0] = 99.0
            z.sync()
            np.testing.assert_allclose(arr, [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(z.numpy(), [99.0, 1.0, 1.0, 1.0])

            z2 = jt.ones((4,), dtype="float32")
            z2.sync()
            cap = z2.__dlpack__()
            exported = jt.from_dlpack(cap)
            z2[1] = 42.0
            jt.sync([z2, exported])
            np.testing.assert_allclose(exported.numpy(), [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(z2.numpy(), [1.0, 42.0, 1.0, 1.0])

    def test_long_chained_setitem_reuses_single_buffer(self):
        # 512-byte aligned buffer (`32*32*96*4 = 393216` bytes) for 3-slice QKV
        # backward, plus a 400-link chained SetitemOp verifying O(1) validation
        # keeps single-buffer reuse well past 256 hops.
        with jt.flag_scope(use_cuda=self.use_cuda):
            rng = np.random.default_rng(17)
            x_np = rng.standard_normal((32, 32, 96)).astype(np.float32)
            x = jt.array(x_np)
            x.sync()
            with jt.profile(device=False, memory=True) as prof:
                q = x[:, :, 0:32]
                k = x[:, :, 32:64]
                v = x[:, :, 64:96]
                loss = (q * q * 0.5).sum() + (k * k * -1.0).sum() + (v * v * 0.25).sum()
                gx = jt.grad(loss, x)
                jt.sync([gx])
            expected = np.concatenate(
                [x_np[:, :, 0:32], -2.0 * x_np[:, :, 32:64], 0.5 * x_np[:, :, 64:96]],
                axis=2,
            )
            np.testing.assert_allclose(gx.numpy(), expected, rtol=1e-5, atol=1e-5)
            full_allocs = [
                ev for ev in prof.result.memory.events
                if ev.get("kind") == 0 and ev.get("bytes", 0) == x_np.nbytes
            ]
            self.assertEqual(len(full_allocs), 1)

            # 400-link chained setitem on a 512B-aligned (400, 128) float32 tensor
            n_links = 400
            width = 128
            chain_bytes = n_links * width * 4
            with jt.profile(device=False, memory=True) as prof2:
                out = jt.zeros((n_links, width), dtype="float32")
                for i in range(n_links):
                    out = out.setitem(i, float(i + 1))
                out.sync()
            expected_chain = np.broadcast_to(
                np.arange(1, n_links + 1, dtype="float32")[:, None], (n_links, width)
            )
            np.testing.assert_allclose(out.numpy(), expected_chain)
            chain_allocs = [
                ev for ev in prof2.result.memory.events
                if ev.get("kind") == 0 and ev.get("bytes", 0) == chain_bytes
            ]
            self.assertEqual(len(chain_allocs), 1)


class TestSetitemInplaceAliasSafetyCpu(_SetitemInplaceAliasSafety, unittest.TestCase):
    use_cuda = 0


class TestSetitemInplaceAliasSafetyCuda(_SetitemInplaceAliasSafety, unittest.TestCase):
    use_cuda = 1

    @classmethod
    def setUpClass(cls):
        if not _has_cuda():
            raise unittest.SkipTest("a CUDA device is required")


class TestGetitemToFusableReindexAutogradCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _has_cuda():
            raise unittest.SkipTest("a CUDA device is required")

    def test_detach_after_dim0_gather_is_not_erased(self):
        with jt.flag_scope(use_cuda=1):
            x_np = np.arange(32, dtype="float32").reshape((8, 4))
            idx_np = np.array([1, 3], dtype="int32")

            x = jt.array(x_np)
            idx = jt.array(idx_np)
            y = (x[idx].detach() * 2.0).sum()
            y.sync()
            gx = jt.grad(y, x).numpy()

            with jt.flag_scope(gopt_disable=1):
                x_ref = jt.array(x_np)
                idx_ref = jt.array(idx_np)
                y_ref = (x_ref[idx_ref].detach() * 2.0).sum()
                y_ref.sync()
                gx_ref = jt.grad(y_ref, x_ref).numpy()

            np.testing.assert_allclose(gx, np.zeros_like(x_np))
            np.testing.assert_allclose(gx, gx_ref)

    def test_detach_after_reshape_chain_is_not_erased(self):
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((8, 4))
            idx = jt.array([0, 2, 5, 7], dtype="int32")
            y = (x[idx].reshape((2, 2, 4)).detach() * 3.0).sum()
            y.sync()
            gx = jt.grad(y, x).numpy()
            np.testing.assert_allclose(gx, np.zeros((8, 4), dtype="float32"))

    def test_intermediate_grad_hook_is_preserved(self):
        with jt.flag_scope(use_cuda=1):
            calls = []
            x = jt.ones((8, 4), dtype="float32")
            idx = jt.array([1, 3], dtype="int32")
            v = x[idx]
            v.register_hook(lambda g: (calls.append(g.shape), g * 3.0)[1])
            y = (v.reshape((2, 1, 4)) * 2.0).sum()
            del v
            y.sync()
            gx = jt.grad(y, x).numpy()
            self.assertEqual(len(calls), 1)
            expected = np.zeros((8, 4), dtype="float32")
            expected[[1, 3]] = 6.0
            np.testing.assert_allclose(gx, expected)

    def test_requires_grad_disabled_snapshots_are_preserved(self):
        with jt.flag_scope(use_cuda=1), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            # Case 1: leaf frozen at gather construction, thawed before sync/grad.
            x = jt.array(np.ones((8, 4), dtype=np.float32))
            self.assertTrue(x.is_backward_leaf)
            x.requires_grad = False
            idx = jt.array([1, 3], dtype="int32")
            y = (x[idx] * 2.0).sum()
            x.requires_grad = True
            y.sync()
            gx = jt.grad(y, x).numpy()
            np.testing.assert_allclose(gx, np.zeros((8, 4), dtype="float32"))

            # Case 2: leaf enabled at gather construction, reversibly frozen before sync.
            x2 = jt.array(np.ones((8, 4), dtype=np.float32))
            self.assertTrue(x2.is_backward_leaf)
            x2.requires_grad = True
            y2 = (x2[idx] * 2.0).sum()
            x2.requires_grad = False
            y2.sync()
            x2.requires_grad = True
            gx2 = jt.grad(y2, x2).numpy()
            expected = np.zeros((8, 4), dtype="float32")
            expected[[1, 3]] = 2.0
            np.testing.assert_allclose(gx2, expected)

    def test_saved_storage_version_inplace_check_is_preserved(self):
        with jt.flag_scope(use_cuda=1), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            x = jt.array(np.ones((8, 4), dtype=np.float32))
            x.requires_grad = True
            idx = jt.array([1, 3], dtype="int32")
            idx.sync()
            y = (x[idx] * 2.0).sum()
            y.sync()
            idx._copy_into(jt.array([2, 4], dtype="int32"), True)
            with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                jt.grad(y, x)

    def test_control_dependency_on_gather_is_preserved(self):
        with jt.flag_scope(use_cuda=1):
            dep = jt.array(np.ones((4,), dtype="float32")) + 1.0
            self.assertFalse(dep.is_finished)
            x = jt.arange(32, dtype="float32").reshape((8, 4))
            idx = jt.array([1, 3], dtype="int32")
            g = x[idx]
            g._add_dependency([dep])
            y = (g * 2.0).sum()
            del g
            y.sync(device_sync=True, weak_sync=False)
            self.assertTrue(dep.is_finished)
            np.testing.assert_allclose(dep.numpy(), np.full((4,), 2.0, "float32"))

    def test_differentiable_gather_reshape_fuse_still_correct(self):
        with jt.flag_scope(use_cuda=1):
            x = jt.arange(32, dtype="float32").reshape((8, 4))
            idx = jt.array([1, 3, 1, 5], dtype="int32")
            y = (x[idx].reshape((2, 2, 4)) * 2.0).sum()
            y.sync()
            gx = jt.grad(y, x).numpy()
            expected = np.zeros((8, 4), dtype="float32")
            expected[1] = 4.0
            expected[3] = 2.0
            expected[5] = 2.0
            np.testing.assert_allclose(gx, expected)


if __name__ == "__main__":
    unittest.main()
