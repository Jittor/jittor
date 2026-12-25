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

    def test_rhs_needed_by_backward_not_clobbered_by_overlapping_setitem(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            x_np = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32)
            x = jt.array(x_np)
            x.requires_grad = True
            y = jt.zeros((2, 4), dtype="float32").setitem(0, jt.exp(x)).setitem(0, 1.0, "add")
            y.sync()
            gx = jt.grad(y.sum(), x).numpy()
            np.testing.assert_allclose(gx, np.exp(x_np), rtol=1e-5, atol=1e-5)

    def test_rhs_divide_trainable_denom_not_clobbered_by_overlapping_setitem(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            num_np = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            den_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            num = jt.array(num_np)
            den = jt.array(den_np)
            den.requires_grad = True
            y = jt.zeros((2, 4), dtype="float32").setitem(0, num / den).setitem(0, 5.0, "add")
            y.sync()
            gden = jt.grad(y.sum(), den).numpy()
            np.testing.assert_allclose(gden, -num_np / (den_np ** 2), rtol=1e-5, atol=1e-5)

    def test_rhs_direct_alias_preserves_saved_input_version_check(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            dim = 64
            slice_bytes = dim * dim * 4
            full_bytes = 2 * slice_bytes
            a = jt.ones((dim, dim), dtype="float32")
            b = jt.ones((dim, dim), dtype="float32")
            a.requires_grad = True
            b.requires_grad = True
            jt.sync([a, b])
            with jt.profile(device=False, memory=True) as prof:
                y = jt.zeros((2, dim, dim), dtype="float32").setitem(0, jt.matmul(a, b))
                y.sync()
            full_allocs = [
                ev for ev in prof.result.memory.events
                if ev.get("kind") == 0 and ev.get("bytes", 0) == full_bytes
            ]
            slice_allocs = [
                ev for ev in prof.result.memory.events
                if ev.get("kind") == 0 and ev.get("bytes", 0) == slice_bytes
            ]
            self.assertEqual(len(full_allocs), 1)
            self.assertEqual(len(slice_allocs), 0)
            with jt.no_grad():
                a._copy_into(jt.ones((dim, dim), dtype="float32") * 2.0, True)
            with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                jt.grad(y.sum(), b)

    def test_rhs_direct_alias_destination_copy_into_preserves_matmul_grad(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            rng = np.random.default_rng(31)
            a_np = rng.standard_normal((16, 16)).astype(np.float32)
            b_np = rng.standard_normal((16, 16)).astype(np.float32)
            a = jt.array(a_np)
            b = jt.array(b_np)
            a.requires_grad = True
            b.requires_grad = True
            jt.sync([a, b])
            y = jt.zeros((2, 16, 16), dtype="float32").setitem(0, jt.matmul(a, b))
            y.sync()
            with jt.no_grad():
                y._copy_into(jt.ones((2, 16, 16), dtype="float32") * 3.0, True)
            ga, gb = jt.grad(y.sum(), [a, b])
            ones = np.ones((16, 16), dtype=np.float32)
            np.testing.assert_allclose(ga.numpy(), ones @ b_np.T, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gb.numpy(), a_np.T @ ones, rtol=1e-4, atol=1e-4)

    def test_rhs_direct_alias_double_backward_matches_unoptimized(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            rng = np.random.default_rng(37)
            a_np = rng.standard_normal((8, 8)).astype(np.float32)
            b_np = rng.standard_normal((8, 8)).astype(np.float32)

            def run_once(disable_gopt):
                with jt.flag_scope(gopt_disable=disable_gopt):
                    a = jt.array(a_np)
                    b = jt.array(b_np)
                    a.requires_grad = True
                    b.requires_grad = True
                    jt.sync([a, b])
                    y = jt.zeros((2, 8, 8), dtype="float32").setitem(0, jt.matmul(a, b))
                    y.sync()
                    ga, gb = jt.grad((y * y).sum(), [a, b], retain_graph=True)
                    h_a, h_b = jt.grad((ga * ga).sum() + (gb * gb).sum(), [a, b])
                    return h_a.numpy(), h_b.numpy()

            got_a, got_b = run_once(0)
            ref_a, ref_b = run_once(1)
            np.testing.assert_allclose(got_a, ref_a, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(got_b, ref_b, rtol=1e-4, atol=1e-4)

    def test_rhs_grad_hook_returning_destination_alias_avoids_false_version_error(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            a = jt.ones((8, 8), dtype="float32")
            b = jt.ones((8, 8), dtype="float32")
            a.requires_grad = True
            b.requires_grad = True
            jt.sync([a, b])
            rhs = a + b
            replacement = []
            rhs.register_hook(lambda g: replacement[0])
            y = jt.zeros((2, 8, 8), dtype="float32").setitem(0, rhs)
            del rhs
            y.sync()
            with jt.no_grad():
                y._copy_into(jt.ones((2, 8, 8), dtype="float32") * 3.0, True)
            replacement.append(y[0].detach())
            ga = jt.grad(y.sum(), a)
            np.testing.assert_allclose(ga.numpy(), np.full((8, 8), 3.0, dtype=np.float32))

    def test_chained_intermediate_grad_hook_returning_destination_alias_avoids_false_version_error(self):
        for disable_gopt in (0, 1):
            with jt.flag_scope(use_cuda=self.use_cuda, gopt_disable=disable_gopt), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
                a = jt.ones((4,), dtype="float32")
                a.requires_grad = True
                a.sync()
                replacement = []
                mid = a.setitem(0, 2.0)
                mid.register_hook(lambda g: replacement[0])
                y = mid.setitem(1, 3.0)
                del mid
                replacement.append(y.detach())
                jt.sync([y, replacement[0]])
                with jt.no_grad():
                    y._copy_into(jt.ones((4,), dtype="float32") * 3.0, True)
                ga = jt.grad(y.sum(), a)
                np.testing.assert_allclose(ga.numpy(), [0.0, 3.0, 3.0, 3.0])

    def test_pending_detach_alias_tracks_adopted_setitem_storage_version(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            a = jt.ones((8, 8), dtype="float32")
            b = jt.ones((8, 8), dtype="float32")
            w = jt.ones((2, 8, 8), dtype="float32")
            w.requires_grad = True
            jt.sync([a, b, w])
            y = jt.zeros((2, 8, 8), dtype="float32").setitem(0, jt.matmul(a, b))
            alias = y.detach()
            loss = (alias * w).sum()
            jt.sync([y, alias, loss])
            self.assertEqual(y._saved_storage_version()[1], alias._saved_storage_version()[1])
            with jt.no_grad():
                y._copy_into(jt.ones((2, 8, 8), dtype="float32") * 5.0, True)
            with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                jt.grad(loss, w)

    def test_pending_detach_preserves_saved_storage_version_tuple_identity(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            a = jt.ones((8, 8), dtype="float32")
            b = jt.ones((8, 8), dtype="float32")
            jt.sync([a, b])
            # Single setitem -> pending detach (transfers dst token onto unobserved src).
            y1 = jt.zeros((2, 8, 8), dtype="float32").setitem(0, jt.matmul(a, b))
            alias1 = y1.detach()
            before1 = tuple(alias1._saved_storage_version())
            jt.sync([y1, alias1])
            after1 = tuple(alias1._saved_storage_version())
            self.assertEqual(after1, before1)
            self.assertEqual(tuple(y1._saved_storage_version())[1:], after1[1:])
            with jt.no_grad():
                y1._copy_into(jt.ones((2, 8, 8), dtype="float32") * 4.0, True)
            self.assertNotEqual(tuple(alias1._saved_storage_version()), before1)

            # Chained setitem -> pending detach (conflicting src token declines adoption).
            y2 = (jt.zeros((2, 8, 8), dtype="float32")
                    .setitem(0, jt.matmul(a, b))
                    .setitem(1, jt.matmul(a, b)))
            alias2 = y2.detach()
            before2 = tuple(alias2._saved_storage_version())
            jt.sync([y2, alias2])
            after2 = tuple(alias2._saved_storage_version())
            self.assertEqual(after2, before2)
            self.assertEqual(tuple(y2._saved_storage_version())[1:], after2[1:])
            with jt.no_grad():
                y2._copy_into(jt.ones((2, 8, 8), dtype="float32") * 5.0, True)
            self.assertNotEqual(tuple(alias2._saved_storage_version()), before2)

    def test_pending_setitem_detach_storage_data_alias_keeps_scalar_cache_uncacheable(self):
        with jt.flag_scope(use_cuda=self.use_cuda), jt.no_grad():
            for chained in (False, True):
                y = jt.zeros((2, 4), dtype="float32").setitem(0, jt.ones((4,), dtype="float32") + 1.0)
                if chained:
                    y = y.setitem(1, jt.ones((4,), dtype="float32") + 2.0)
                alias = y.detach()
                data_alias = alias._storage_data_alias()
                jt.sync([y, alias, data_alias])
                # Prime any scalar read cache if externally_visible were lost.
                self.assertAlmostEqual(float(alias[0, 0].item()), 2.0, places=5)
                data_alias._copy_into(jt.full((2, 4), 7.0, dtype="float32"), True)
                self.assertAlmostEqual(float(alias[0, 0].item()), 7.0, places=5)

    def test_zero_copy_dlpack_foreign_storage_not_clobbered_by_setitem(self):
        if self.use_cuda == 0:
            arr = np.ones((4,), dtype=np.float32)
            y = jt.from_dlpack(arr, copy=False).setitem(0, 99.0)
            y.sync()
            np.testing.assert_array_equal(arr, np.ones(4, dtype=np.float32))
            np.testing.assert_array_equal(y.numpy(), np.array([99.0, 1.0, 1.0, 1.0], dtype=np.float32))
        else:
            with jt.flag_scope(use_cuda=1):
                src = jt.ones((4,), dtype="float32")
                src.sync()
                y = jt.from_dlpack(src.__dlpack__(), copy=False).setitem(0, 99.0)
                jt.sync([src, y])
                np.testing.assert_allclose(src.numpy(), [1.0, 1.0, 1.0, 1.0])
                np.testing.assert_allclose(y.numpy(), [99.0, 1.0, 1.0, 1.0])

    def test_pre_materialization_assign_preserves_saved_storage_version_mismatch(self):
        # Logical in-place mutation (`assign`) before `sync()` bumps the pending
        # output's storage-version counter; `setitem_inplace` and `getitem_inplace`
        # must preserve that mismatch instead of rebasing it away (matching
        # `gopt_disable=1`).
        for disable_gopt in (0, 1):
            with jt.flag_scope(use_cuda=self.use_cuda, gopt_disable=disable_gopt), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
                # 1. With pending detach alias, mutating `y` before `loss.sync()`.
                w = jt.ones((2, 4), dtype="float32")
                w.requires_grad = True
                y = jt.zeros((2, 4), dtype="float32").setitem(0, 2.0)
                alias = y.detach()
                loss = (y * w).sum()
                with jt.no_grad():
                    y.assign(jt.ones((2, 4), dtype="float32"))
                loss.sync()
                with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                    jt.grad(loss, w)
                del alias

                # 2. Without any detach alias, mutating unobserved pending `y`
                # before `loss.sync()`.
                w2 = jt.ones((2, 4), dtype="float32")
                w2.requires_grad = True
                y2 = jt.zeros((2, 4), dtype="float32").setitem(0, 2.0)
                loss2 = (y2 * w2).sum()
                with jt.no_grad():
                    y2.assign(jt.ones((2, 4), dtype="float32"))
                loss2.sync()
                with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                    jt.grad(loss2, w2)

                # 3. Loss reading pending detach `alias` while `y` or `alias` is
                # mutated before `loss.sync()`.
                for mutate_alias in (False, True):
                    w3 = jt.ones((2, 4), dtype="float32")
                    w3.requires_grad = True
                    y3 = jt.zeros((2, 4), dtype="float32").setitem(0, 2.0)
                    alias3 = y3.detach()
                    loss3 = (alias3 * w3).sum()
                    with jt.no_grad():
                        if mutate_alias:
                            alias3.assign(jt.ones((2, 4), dtype="float32"))
                        else:
                            y3.assign(jt.ones((2, 4), dtype="float32"))
                    loss3.sync()
                    with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                        jt.grad(loss3, w3)

                # 4. Pending slice (`getitem`) mutated before `loss.sync()`.
                w4 = jt.ones((4,), dtype="float32")
                w4.requires_grad = True
                x4 = jt.zeros((2, 4), dtype="float32") + 1.0
                v4 = x4[0]
                loss4 = (v4 * w4).sum()
                with jt.no_grad():
                    v4.assign(jt.ones((4,), dtype="float32"))
                loss4.sync()
                with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                    jt.grad(loss4, w4)

    def test_axis0_slice_grad_direct_alias_under_explicit_requires_grad(self):
        # Mirrors sparse MoE per-expert weight gradients: under Torch-style
        # autograd (`EXPLICIT_REQUIRES_GRAD`), backward matmuls carry non-empty
        # `saved_storage_versions` yet their outputs are not `_needed_by_backward`,
        # so direct-to-destination RHS aliasing must still write straight into
        # the single (E, H, H) gradient buffer with zero per-slice temporaries.
        with jt.flag_scope(use_cuda=self.use_cuda), jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
            rng = np.random.default_rng(23)
            e_cnt, rows, dim = 8, 32, 128
            w_np = rng.standard_normal((e_cnt, dim, dim)).astype(np.float32)
            x_np = rng.standard_normal((rows, dim)).astype(np.float32)
            scales = np.arange(1, e_cnt + 1, dtype=np.float32)
            w = jt.array(w_np)
            x = jt.array(x_np)
            w.requires_grad = True
            jt.sync([w, x])
            loss = jt.zeros((1,), dtype="float32")
            for e in range(e_cnt):
                loss = loss + jt.matmul(x, w[e]).sum() * float(scales[e])
            loss.sync()
            slice_bytes = dim * dim * 4
            full_bytes = e_cnt * slice_bytes
            with jt.profile(device=False, memory=True) as prof:
                gw = jt.grad(loss, w)
                jt.sync([gw])
            ones_sum = x_np.T @ np.ones((rows, dim), dtype=np.float32)
            expected = np.stack([ones_sum * scales[e] for e in range(e_cnt)], axis=0)
            np.testing.assert_allclose(gw.numpy(), expected, rtol=1e-4, atol=1e-4)
            full_allocs = [
                ev for ev in prof.result.memory.events
                if ev.get("kind") == 0 and ev.get("bytes", 0) == full_bytes
            ]
            slice_allocs = [
                ev for ev in prof.result.memory.events
                if ev.get("kind") == 0 and ev.get("bytes", 0) == slice_bytes
            ]
            self.assertEqual(len(full_allocs), 1)
            self.assertEqual(len(slice_allocs), 0)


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
