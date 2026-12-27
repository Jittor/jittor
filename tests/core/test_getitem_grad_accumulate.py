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

    def test_pure_range_slice_in_place_zeros_grad_edge_cases(self):
        rs = np.random.RandomState(11)
        # Non-contiguous inner range slice (like LLM response logits [:, P-1:S-1, :]),
        # strided/reversed slices, empty slices, overlapping slices, mixed dtypes,
        # retain_graph=True twice, and higher-order derivatives.
        for dtype in ("float32", "bfloat16"):
            a = rs.randn(2, 10, 8).astype("float32")
            w = rs.randn(2, 6, 8).astype("float32")
            p = jt.array(a).cast(dtype).start_grad()
            wt = jt.array(w).cast(dtype).stop_grad()
            # Trigger non-trivial differentiable dout (forces SetitemOp path even on CUDA)
            s = p[:, 3:9, :]
            loss = ((s * s) * wt).sum()
            g = jt.grad(loss, p, retain_graph=True)
            g_repeat = jt.grad(loss, p, retain_graph=False)
            want = np.zeros_like(a)
            want[:, 3:9, :] = 2.0 * a[:, 3:9, :] * w
            atol = 5e-2 if dtype == "bfloat16" else 1e-5
            rtol = 2e-2 if dtype == "bfloat16" else 1e-5
            np.testing.assert_allclose(g.float32().numpy(), want, rtol=rtol, atol=atol)
            np.testing.assert_allclose(g_repeat.float32().numpy(), want, rtol=rtol, atol=atol)
            # Mutating returned gradient in place must not corrupt wt or repeat grad
            with jt.no_grad():
                g[...] = 0
            g.sync()
            np.testing.assert_allclose(g_repeat.float32().numpy(), want, rtol=rtol, atol=atol)
            np.testing.assert_allclose(wt.float32().numpy(), w, rtol=rtol, atol=atol)

        # Overlapping slices, strided, reversed, empty slice, and 2nd-order grad
        a3 = rs.randn(2, 8, 4).astype("float32")
        p3 = jt.array(a3).start_grad()
        loss_ov = (p3[:, 1:5, :] ** 2).sum() + (p3[:, 3:7, :] * 3.0).sum() + (p3[:, 5:2, :]).sum()
        g_ov = jt.grad(loss_ov, p3)
        want_ov = np.zeros_like(a3)
        want_ov[:, 1:5, :] += 2.0 * a3[:, 1:5, :]
        want_ov[:, 3:7, :] += 3.0
        np.testing.assert_allclose(g_ov.numpy(), want_ov, rtol=1e-5)

        # 2nd-order derivative through pure range slice setitem(zeros, ..., ns_void)
        p4 = jt.array(a3).start_grad()
        g1 = jt.grad((p4[:, 2:5, :] ** 3).sum(), p4)
        g2 = jt.grad(g1.sum(), p4)
        want_g1 = np.zeros_like(a3)
        want_g1[:, 2:5, :] = 3.0 * a3[:, 2:5, :] ** 2
        want_g2 = np.zeros_like(a3)
        want_g2[:, 2:5, :] = 6.0 * a3[:, 2:5, :]
        np.testing.assert_allclose(g1.numpy(), want_g1, rtol=1e-5)
        np.testing.assert_allclose(g2.numpy(), want_g2, rtol=1e-5)

        # Strided and reversed slices with non-contiguous transposed dout
        p5 = jt.array(a3).start_grad()
        w5 = rs.randn(4, 4, 2).astype("float32")
        wt5 = jt.array(w5).transpose(2, 1, 0).stop_grad()
        g_st = jt.grad((p5[:, ::2, :] * wt5).sum(), p5)
        want_st = np.zeros_like(a3)
        want_st[:, ::2, :] = w5.transpose(2, 1, 0)
        np.testing.assert_allclose(g_st.numpy(), want_st, rtol=1e-5)

        # Non-contiguous transposed base tensor sliced on inner axis
        base = jt.array(a3).start_grad()
        tv = base.transpose(0, 2, 1)  # (2, 4, 8)
        g_tv = jt.grad((tv[:, :, 2:6] ** 2).sum(), base)
        want_tv = np.zeros_like(a3)
        want_tv[:, 2:6, :] = 2.0 * a3[:, 2:6, :]
        np.testing.assert_allclose(g_tv.numpy(), want_tv, rtol=1e-5)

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

    def test_pending_hook_seed_during_async_execution(self):
        import jittor_utils

        probe = jittor_utils.compile_module(r'''
#include "bindings/pyjt/py_converter.h"
#include "runtime/async_exec.h"
#include <future>
namespace jittor {
// @pyjt(during_async_batch)
bool during_async_batch(PyObject* callback) {
    async_exec_wait();
    if (!async_exec_placed()) return false;
    std::promise<void> started, done;
    auto resume = done.get_future();
    if (!async_exec_try_submit([&] {
        GraphLockSuspend suspend;
        started.set_value();
        if (resume.wait_for(std::chrono::seconds(30)) != std::future_status::ready)
            throw std::runtime_error("backward waited for the worker");
    })) return false;
    started.get_future().wait();
    PyObjHolder result(PyObject_CallObject(callback, nullptr));
    done.set_value();
    async_exec_wait();
    if (!result.obj) throw std::runtime_error("backward callback failed");
    return true;
}
}
''', jt.compiler.cc_flags)
        with jt.flag_scope(auto_flush_ops=0, async_flush_ops=0, backend_fallback="error"):
            source = jt.ones((1, 4, 6)).start_grad()
            sliced = source[0]
            seed = jt.ones((4, 6)) + 2.0
            sliced.register_hook(lambda _: seed)
            loss = sliced.sum()
            gradients = []
            self.assertFalse(seed.is_finished)
            if not probe.during_async_batch(lambda: gradients.append(jt.grad(loss, source))):
                self.skipTest("requires two permitted CPUs in one cache domain")
            gradient, = gradients
            self.assertEqual(gradient._producer_op(), "setitem")
            jt.sync([gradient, seed], True)
            self.assertEqual(gradient.location(), "device" if self.use_cuda else "cpu")
            self.assertNotEqual(gradient.raw_ptr, seed.raw_ptr)
            np.testing.assert_array_equal(gradient.numpy(), np.full((1, 4, 6), 3.0))

    def test_bijective_full_slice_grad_preserves_independent_storage_for_external_dout(self):
        # Hook-returned finished & pending gradients, sibling fan-out, and
        # multi-target grad outputs must never alias the returned gradient's
        # storage (in-place mutation on `g` must not corrupt `seed` / sibling).
        for dtype in ("float32", "float16", "bfloat16"):
            x = jt.ones((1, 4, 6), dtype=dtype).start_grad()
            y = x[0]
            seed = jt.full((4, 6), 2.0, dtype=dtype)
            seed.sync(device_sync=True)
            y.register_hook(lambda _g, s=seed: s)
            g = jt.grad(y.sum(), x)
            jt.sync([g, seed], True)
            self.assertNotEqual(int(g.raw_ptr), int(seed.raw_ptr))
            g.assign(jt.full((1, 4, 6), 13.0, dtype=dtype))
            jt.sync([g, seed], True)
            np.testing.assert_allclose(seed.float32().sum().item(), 48.0, rtol=1e-5, atol=1e-5)

        # Unfinished (pending) hook-returned gradient still held in Python
        x_p = jt.ones((1, 4, 6), dtype="float32").start_grad()
        y_p = x_p[0]
        a = jt.ones((4, 6), dtype="float32")
        b = jt.ones((4, 6), dtype="float32")
        seed_pending = a + b
        y_p.register_hook(lambda _g, s=seed_pending: s)
        g_p = jt.grad(y_p.sum(), x_p)
        jt.sync([g_p, seed_pending], True)
        self.assertNotEqual(int(g_p.raw_ptr), int(seed_pending.raw_ptr))
        g_p.assign(jt.full((1, 4, 6), 13.0, dtype="float32"))
        jt.sync([g_p, seed_pending], True)
        np.testing.assert_allclose(seed_pending.sum().item(), 48.0, rtol=1e-5, atol=1e-5)

        # Sibling fan-out: x1[0] + x2 shares upstream dout across both branches
        x1 = jt.ones((1, 4, 6), dtype="float32").start_grad()
        x2 = jt.ones((4, 6), dtype="float32").start_grad()
        g1, g2 = jt.grad((x1[0] + x2).sum(), [x1, x2])
        jt.sync([g1, g2], True)
        self.assertNotEqual(int(g1.raw_ptr), int(g2.raw_ptr))
        g1.assign(jt.full((1, 4, 6), 13.0, dtype="float32"))
        jt.sync([g1, g2], True)
        np.testing.assert_allclose(g2.sum().item(), 24.0, rtol=1e-5, atol=1e-5)

        # Multi-target: requesting grad wrt both x and y = x[0]
        xm = jt.ones((1, 4, 6), dtype="float32").start_grad()
        ym = xm[0]
        gx, gy = jt.grad(ym.sum(), [xm, ym])
        jt.sync([gx, gy], True)
        self.assertNotEqual(int(gx.raw_ptr), int(gy.raw_ptr))
        gx.assign(jt.full((1, 4, 6), 13.0, dtype="float32"))
        jt.sync([gx, gy], True)
        np.testing.assert_allclose(gy.sum().item(), 24.0, rtol=1e-5, atol=1e-5)

        # Fresh unexposed pending dout (no hook, single consumer) keeps zero-alloc reshape
        xf = jt.ones((1, 4, 6), dtype="float32").start_grad()
        wf = jt.full((4, 6), 3.0, dtype="float32").stop_grad()
        gf = jt.grad((xf[0] * wf).sum(), xf)
        self.assertEqual(gf._producer_op(), "reshape")
        self.assertNotEqual(gf._inputs()[0]._producer_op(), "copy")
        np.testing.assert_allclose(gf.numpy(), np.full((1, 4, 6), 3.0, dtype=np.float32), rtol=1e-5)

        # Double backward (create_graph-style) through hooked bijective slice
        xh = jt.full((1, 4, 6), 2.0, dtype="float32").start_grad()
        yh = xh[0]
        gh = jt.grad((yh * yh).sum(), xh, retain_graph=True)
        g2h = jt.grad(gh.sum(), xh)
        np.testing.assert_allclose(g2h.numpy(), np.full((1, 4, 6), 2.0, dtype=np.float32), rtol=1e-5)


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

    def test_pure_range_slice_setitem_grad_avoids_duplicate_full_buffer_cuda(self):
        # Verify pure-range SetitemOp backward shares its freshly allocated zeros
        # buffer (`op == ip`), avoiding a second full-tensor allocation and D2D copy.
        rows, seq, vocab = 2, 64, 16384  # 4 MiB BF16 full tensor
        x = jt.ones((rows, seq, vocab), dtype="bfloat16").start_grad()
        w = jt.full((rows, 16, vocab), 0.5, dtype="bfloat16").stop_grad()
        x.sync(device_sync=True)
        w.sync(device_sync=True)
        # 16/64 = 25% (<50% reindex cutoff) + non-constant dout -> exercises SetitemOp path.
        y = (x[:, 8:24, :] * w).sum()
        dx = jt.grad(y, x)
        self.assertEqual(dx._producer_op(), "setitem")
        inp_zeros = dx._inputs()[0]
        jt.sync([dx, inp_zeros], True)
        self.assertNotEqual(int(dx.raw_ptr), 0)
        self.assertEqual(int(dx.raw_ptr), int(inp_zeros.raw_ptr))
        out_np = dx.float32().numpy()
        np.testing.assert_allclose(out_np[:, :8, :], 0.0)
        np.testing.assert_allclose(out_np[:, 8:24, :], 0.5)
        np.testing.assert_allclose(out_np[:, 24:, :], 0.0)

        # Peak VRAM test on a 32 MiB BF16 tensor: sharing zeros keeps extra
        # peak near 1x output_bytes (+small dout slice) instead of 2x output_bytes.
        x2 = jt.ones((2, 128, 65536), dtype="bfloat16").start_grad()  # 32 MiB
        s2 = jt.full((2, 32, 65536), 0.25, dtype="bfloat16").stop_grad()  # 8 MiB
        x2.sync(device_sync=True)
        s2.sync(device_sync=True)
        dev = x2.device_id
        base = jt.core.device_memory_used(dev)
        jt.core.reset_device_memory_peak(dev)
        with jt.flag_scope(profile_memory_enable=2):
            dx2 = jt.grad((x2[:, 16:48, :] * s2).sum(), x2)
            self.assertEqual(dx2._producer_op(), "setitem")
            dx2.sync(device_sync=True)
            peak = max(jt.core.get_peak_device_used_memory(dev), jt.core.device_memory_peak(dev))
        extra = peak - base
        full_bytes = 2 * 128 * 65536 * 2  # 32 MiB
        # Without share_with(zeros), extra >= 2 * full_bytes (64 MiB).
        self.assertLess(extra, full_bytes + (16 << 20))


if __name__ == "__main__":
    unittest.main()
