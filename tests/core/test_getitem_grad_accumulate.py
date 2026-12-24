# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Gradients of many slices of one var accumulate in place.

Each slice's gradient used to be a zero-filled buffer the size of the sliced
var, a setitem into it, and a full-size add onto the running sum: 400 scalar
slices of a [10, 2, 20] parameter took 3,186 kernels. The running sum now takes
each slice's gradient by one setitem-add. These check the values on every kind
of slice and mix, and the kernel count on CUDA.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
from _helpers import capability as _test_capability
import unittest

import numpy as np

import jittor as jt
from _helpers.common import kernel_launches


@_test_preserve_policy(jt, "use_cuda")
class TestGetitemGradAccumulate(unittest.TestCase):
    use_cuda = 0

    def setUp(self):
        jt.flags.use_cuda = self.use_cuda

    def test_scalar_slices(self):
        a = np.random.RandomState(0).randn(10, 2, 20).astype("float32")
        p = jt.array(a)
        loss = 0
        for i in range(10):
            for j in range(2):
                for k in range(0, 20, 3):
                    loss = loss + p[i, j, k] * p[i, j, k]
        want = np.zeros_like(a)
        want[:, :, ::3] = 2 * a[:, :, ::3]
        np.testing.assert_allclose(jt.grad(loss, p).numpy(), want, rtol=1e-6)

    def test_mixed_slices_and_other_uses(self):
        rs = np.random.RandomState(1)
        a = rs.randn(6, 5).astype("float32")
        w = rs.randn(6, 5).astype("float32")
        p = jt.array(a)
        idx = jt.array(np.array([0, 2, 2, 5], "int32"))
        loss = (p * jt.array(w)).sum()          # a whole-tensor gradient first
        loss = loss + p[1].sum() * 3            # a row
        loss = loss + (p[:, 1:4] ** 2).sum()    # a range
        loss = loss + p[idx].sum()              # an index var, with a repeat
        loss = loss + p[4, 3] * 7               # a scalar
        want = w.copy()
        want[1] += 3
        want[:, 1:4] += 2 * a[:, 1:4]
        for r in (0, 2, 2, 5):
            want[r] += 1
        want[4, 3] += 7
        np.testing.assert_allclose(jt.grad(loss, p).numpy(), want, rtol=1e-5)

    def test_slices_first_then_whole(self):
        a = np.arange(12, dtype="float32").reshape(3, 4)
        p = jt.array(a)
        loss = p[0, 0] * 2 + p[2, 3] * 5 + p.sum()
        want = np.ones_like(a)
        want[0, 0] += 2
        want[2, 3] += 5
        np.testing.assert_allclose(jt.grad(loss, p).numpy(), want)

    def test_many_integer_slices_are_batched(self):
        # Enough one-element slices to take the stacked scatter: negative and
        # repeated indices, mixed with a whole-tensor and a range contribution.
        rs = np.random.RandomState(4)
        a = rs.randn(3, 4, 5).astype("float32")
        p = jt.array(a)
        picks = [(0, 1, 2), (-1, -1, -1), (0, 1, 2), (2, 0, 4), (1, 3, 0), (1, -2, 3)]
        loss = (p * 0.5).sum() + (p[1:, :2] ** 2).sum()
        want = np.full_like(a, 0.5)
        want[1:, :2] += 2 * a[1:, :2]
        for i, (x, y, z) in enumerate(picks):
            loss = loss + p[x, y, z] * (i + 1)
            want[x, y, z] += i + 1
        np.testing.assert_allclose(jt.grad(loss, p).numpy(), want, rtol=1e-5)

    def test_batched_slices_have_a_second_derivative(self):
        a = np.arange(1, 9, dtype="float32")
        p = jt.array(a)
        loss = 0
        for k in range(8):
            loss = loss + p[k] ** 3
        g = jt.grad(loss, p)
        np.testing.assert_allclose(g.numpy(), 3 * a ** 2, rtol=1e-5)
        np.testing.assert_allclose(jt.grad(g.sum(), p).numpy(), 6 * a, rtol=1e-5)

    def test_bijective_full_slice_grad_and_fallbacks(self):
        rs = np.random.RandomState(7)
        a = rs.randn(1, 4, 6).astype("float32")
        w = rs.randn(4, 6).astype("float32")
        p = jt.array(a)
        # Unit-leading int slice, negative index on unit axis, full slice, None unsqueeze, ellipsis
        for fn in (
            lambda t: t[0],
            lambda t: t[-1],
            lambda t: t[0, :, :],
            lambda t: t[0:1, 0:4:1, :].reshape(4, 6),
            lambda t: t[None, 0, :, None, :].reshape(4, 6),
            lambda t: t[0, ...],
        ):
            g = jt.grad((fn(p) * jt.array(w)).sum(), p)
            np.testing.assert_allclose(g.numpy(), w.reshape(1, 4, 6), rtol=1e-6)
        # Non-contiguous dout (broadcast from sum, and transposed weighting)
        g_sum = jt.grad(p[0].sum(), p)
        np.testing.assert_allclose(g_sum.numpy(), np.ones((1, 4, 6), dtype="float32"), rtol=1e-6)
        # Second-order derivative through bijective full-slice grad
        g1 = jt.grad((p[0] ** 3).sum(), p)
        g2 = jt.grad(g1.sum(), p)
        np.testing.assert_allclose(g1.numpy(), 3 * a ** 2, rtol=1e-5)
        np.testing.assert_allclose(g2.numpy(), 6 * a, rtol=1e-5)
        # Negative cases that MUST NOT take reshape fast path:
        # reversed slice, non-unit dim0 int slice, repeated tensor index
        g_rev = jt.grad((p[:, ::-1, :] * jt.array(w.reshape(1, 4, 6))).sum(), p)
        np.testing.assert_allclose(g_rev.numpy(), w.reshape(1, 4, 6)[:, ::-1, :], rtol=1e-6)
        a2 = rs.randn(2, 4, 6).astype("float32")
        p2 = jt.array(a2)
        g_part = jt.grad((p2[0] * jt.array(w)).sum(), p2)
        want_part = np.zeros_like(a2)
        want_part[0] = w
        np.testing.assert_allclose(g_part.numpy(), want_part, rtol=1e-6)
        idx_rep = jt.array(np.array([0, 0, 2, 2], "int32"))
        g_rep = jt.grad((p[0, idx_rep, :] * jt.array(w)).sum(), p)
        want_rep = np.zeros_like(a)
        want_rep[0, 0] = w[0] + w[1]
        want_rep[0, 2] = w[2] + w[3]
        np.testing.assert_allclose(g_rep.numpy(), want_rep, rtol=1e-6)

    def test_native_grad_full_slice_and_add_storage_isolation(self):
        w_np = np.arange(1, 13, dtype="float32").reshape(3, 4)
        for retain in (True, False):
            for expr in (
                lambda a, b, w: ((a[0] + b[0]) * w).sum(),
                lambda a, b, w: ((a + b) * w.reshape(1, 3, 4)).sum(),
            ):
                x = jt.array(np.full((1, 3, 4), 3.0, dtype="float32")).start_grad()
                y = jt.array(np.full((1, 3, 4), 7.0, dtype="float32")).start_grad()
                w = jt.array(w_np).stop_grad()
                gx, gy = jt.grad(expr(x, y, w), [x, y], retain_graph=retain)
                jt.sync([gx, gy])
                with jt.no_grad():
                    gx[...] = 0
                jt.sync_all(True)
                np.testing.assert_allclose(gx.numpy(), np.zeros((1, 3, 4), dtype="float32"), atol=1e-6)
                np.testing.assert_allclose(gy.numpy().reshape(3, 4), w_np, atol=1e-6)
                np.testing.assert_allclose(w.numpy(), w_np, atol=1e-6)

        # Hook-returned external tensor must not be mutated through gx[...] = 0
        x_h = jt.array(np.full((1, 3, 4), 3.0, dtype="float32")).start_grad()
        ext = jt.array(w_np.reshape(1, 3, 4)).stop_grad()
        handle = x_h.register_hook(lambda g: ext)
        try:
            (gx_h,) = jt.grad(x_h[0].sum(), [x_h])
            jt.sync([gx_h])
            with jt.no_grad():
                gx_h[...] = 0
            jt.sync_all(True)
            np.testing.assert_allclose(ext.numpy().reshape(3, 4), w_np, atol=1e-6)
        finally:
            handle.remove()

        # Higher-order native jt.grad through shared full-slice upstream gradient
        x2 = jt.array(np.full((1, 3, 4), 3.0, dtype="float32")).start_grad()
        y2 = jt.array(np.full((1, 3, 4), 7.0, dtype="float32")).start_grad()
        w2 = jt.array(w_np).stop_grad()
        gx2, gy2 = jt.grad((((x2[0] * x2[0]) + y2[0]) * w2).sum(), [x2, y2])
        (g2x,) = jt.grad(gx2.sum(), [x2])
        np.testing.assert_allclose(g2x.numpy().reshape(3, 4), 2.0 * w_np, atol=1e-5)
        np.testing.assert_allclose(gy2.numpy().reshape(3, 4), w_np, atol=1e-5)

    def test_complex_slices(self):
        rs = np.random.RandomState(2)
        a = (rs.randn(4, 3) + 1j * rs.randn(4, 3)).astype("complex64")
        p = jt.array(a)
        loss = 0
        for i in range(4):
            loss = loss + (p[i, 1] * p[i, 1].conj()).real
        g = jt.grad(loss, p).numpy()
        want = np.zeros_like(a)
        want[:, 1] = 2 * a[:, 1]
        np.testing.assert_allclose(g, want, rtol=1e-5, atol=1e-6)


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestGetitemGradAccumulateCuda(TestGetitemGradAccumulate):
    use_cuda = 1

    def test_scalar_slices_do_not_build_full_size_buffers(self):
        p = jt.full((10, 2, 20), 0.1, dtype="float32")
        p.sync()

        def step():
            loss = 0
            for i in range(10):
                for j in range(2):
                    for k in range(20):
                        loss = loss + p[i, j, k] * p[i, j, k]
            return jt.grad(loss, p)
        count, g = kernel_launches(lambda: step().numpy())
        np.testing.assert_allclose(g, np.full((10, 2, 20), 0.2, "float32"), rtol=1e-6)
        # 800 slice reads: their gradients are stacked and scattered once, and
        # the per-slice products share kernels (3,186 kernels before).
        self.assertLess(count, 300)


if __name__ == "__main__":
    unittest.main()
